"""Sending a card (aura.answer_card / aura.cards) to Discord, in the configured style (P5).

Three ways a card reaches a reader, each in ANSWER_CARD_STYLE: posted in a
channel (the digest, onboarding), as a reply to a command, and as the edit of a
command's earlier message (the /aura-pending buttons). Every send disables
mentions: a card can carry a fact's or a server's text, and "@everyone" in one
must never notify anyone, whichever style draws it.

When the container style is configured but cannot be used -- the installed
discord.py has no Components V2, or Discord refuses the container with a 400 --
the same card goes out as a classic embed instead, once. An edit always uses
the embed: a message cannot gain the Components V2 flag after it was sent.

Imports Discord and the renderer only: no model, no database.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Final

import discord

from aura.answer_card import (
    AnswerCard,
    card_actions_view,
    card_to_embed,
    card_to_layout_view,
    components_v2_available,
    fit_section_layout,
)
from aura.config import CardStyle

logger = logging.getLogger(__name__)

_BAD_REQUEST = 400

# One minute per Discord step accommodates normal route waits while a stuck
# route cannot monopolize an entire queue. This is a deadline, not a retry.
SUMMARY_TIMEOUT_SECONDS: Final = 60.0


async def wait_for_summary_step[T](operation: Awaitable[T]) -> T:
    """Bound a lookup, a send or an interaction's wait for its turn.

    Notes
    -----
    An expired lookup leaves capacity available. An expired send has already
    consumed its reservation because the recipient may have received it.
    External cancellation must still reach the owner of the task.
    """
    async with asyncio.timeout(SUMMARY_TIMEOUT_SECONDS):
        return await operation


def summary_refused(error: Exception) -> bool:
    """Distinguish a known refusal from an ambiguous timeout or server error."""
    return isinstance(error, discord.RateLimited) or (
        isinstance(error, discord.HTTPException)
        and HTTPStatus.BAD_REQUEST <= error.status < HTTPStatus.INTERNAL_SERVER_ERROR
        and error.status != HTTPStatus.REQUEST_TIMEOUT
    )


def _use_container(style: CardStyle) -> bool:
    return style is CardStyle.CONTAINER and components_v2_available()


@dataclass(frozen=True, slots=True)
class PreparedMessage:
    """A complete message and its optional Components V2 presentation.

    Notes
    -----
    Finish all rendering before a durable handoff. A preview uses these
    exact objects, including line omissions and the footer.
    """

    embed: discord.Embed
    container: discord.ui.LayoutView | None = None
    actions: discord.ui.View | None = None

    @classmethod
    def _with_views(
        cls, embed: discord.Embed, card: AnswerCard, *, container: bool
    ) -> PreparedMessage:
        """Create Discord UI objects only on the gateway loop."""
        return cls(
            embed,
            card_to_layout_view(card) if container else None,
            card_actions_view(card),
        )

    @classmethod
    def from_card(cls, card: AnswerCard, style: CardStyle) -> PreparedMessage:
        """Prepare an already assembled short reply synchronously."""
        return cls._with_views(card_to_embed(card), card, container=_use_container(style))

    @classmethod
    async def from_summary_card(
        cls, build: Callable[[], AnswerCard], style: CardStyle
    ) -> PreparedMessage:
        """Prepare a potentially large summary without blocking the gateway.

        Notes
        -----
        Resolve guild names on the caller's loop. One worker then formats the
        text and fits both representations before the delivery reservation.
        The fallback embed has its own limits and may show more lines.
        """
        container = _use_container(style)

        def render() -> tuple[discord.Embed, AnswerCard]:
            card = build()
            return card_to_embed(card), fit_section_layout(card) if container else card

        embed, layout = await asyncio.to_thread(render)
        return cls._with_views(embed, layout, container=container)

    async def send(
        self,
        channel: discord.abc.Messageable,
        *,
        can_fallback: Callable[[], Awaitable[bool]] | None = None,
    ) -> bool:
        """Return False if a rejected container's fallback is no longer valid."""
        mentions = discord.AllowedMentions.none()
        if self.container is not None:
            try:
                await channel.send(view=self.container, allowed_mentions=mentions)
                return True
            except discord.HTTPException as exc:
                if exc.status != _BAD_REQUEST:
                    raise
            if can_fallback is not None and not await can_fallback():
                return False
            logger.warning("Discord refused a container. Sending the prepared embed.")
        if self.actions is None:
            await channel.send(embed=self.embed, allowed_mentions=mentions)
        else:
            await channel.send(embed=self.embed, allowed_mentions=mentions, view=self.actions)
        return True


async def send_card_to_channel(
    channel: discord.abc.Messageable,
    card: AnswerCard,
    *,
    style: CardStyle,
    can_fallback: Callable[[], Awaitable[bool]] | None = None,
) -> None:
    """Post `card` in `channel`, mentions disabled.

    Parameters
    ----------
    channel
        Where to post.
    card
        The card.
    style
        ANSWER_CARD_STYLE.
    can_fallback
        Revalidate a time-sensitive card after a refusal. False stops delivery.

    Returns
    -------
    None

    Raises
    ------
    discord.HTTPException
        When the send fails for any reason other than a refused container (the
        caller's own failure path handles it, exactly as for the classic embed).
    """
    await PreparedMessage.from_card(card, style).send(channel, can_fallback=can_fallback)


async def reply_with_card(
    interaction: discord.Interaction[Any],
    card: AnswerCard,
    *,
    style: CardStyle,
    ephemeral: bool = True,
) -> None:
    """Answer a command with `card`: the first response, or a followup when one was sent.

    Parameters
    ----------
    interaction
        The command invocation.
    card
        The card.
    style
        ANSWER_CARD_STYLE.
    ephemeral
        Only the invoker sees it (every command reply that has a card is).

    Returns
    -------
    None
    """
    mentions = discord.AllowedMentions.none()

    async def send(**kwargs: Any) -> None:
        if interaction.response.is_done():
            await interaction.followup.send(
                ephemeral=ephemeral, allowed_mentions=mentions, **kwargs
            )
        else:
            await interaction.response.send_message(
                ephemeral=ephemeral, allowed_mentions=mentions, **kwargs
            )

    if _use_container(style):
        try:
            await send(view=card_to_layout_view(card))
            return
        except discord.HTTPException as exc:
            if exc.status != _BAD_REQUEST:
                raise
            logger.warning(
                "Discord refused a %s card as a container; sending it as an embed", card.kind.value
            )
    actions = card_actions_view(card)
    if actions is None:
        await send(embed=card_to_embed(card))
        return
    await send(embed=card_to_embed(card), view=actions)


async def edit_with_card(
    interaction: discord.Interaction[Any],
    card: AnswerCard,
    *,
    view: discord.ui.View | None = None,
) -> None:
    """Replace the message a component belongs to with `card`, drawn as an embed.

    Parameters
    ----------
    interaction
        A button press on the message to replace.
    card
        The card.
    view
        Components to leave on the message; None removes them all, as before.

    Returns
    -------
    None
    """
    await interaction.response.edit_message(content=None, embed=card_to_embed(card), view=view)
