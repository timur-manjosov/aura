"""The knowledge-care review screens inside /lyvure-pending (Stufe 6h).

One suggestion at a time, the same shape as a candidate's review: what Lyvure
noticed in one sentence (a template per kind, never model prose about the
record), both facts with their date and a link to their source message, the
judge's own reason where there is one, and one button per decision. Every
decision is one press and takes effect at once: the retired fact leaves
retrieval in the same transaction, so the next question is already answered
without it. An accepted suggestion leaves an Undo button.

Permissions are checked on EVERY press, not only when the command ran: the
moderator who ran it, in the same server, still holding Manage Server
(`interaction.permissions` is resolved by Discord per interaction, so a role
removed in between is seen). Nothing here is ever shown in a channel; every
message is the moderator's ephemeral one.

Imports: Discord, the care storage and the fact repository. No model call.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC
from typing import Any, Final, NamedTuple

import aiosqlite
import discord

from lyvure.care.dates import last_event_date
from lyvure.commands.review import ReviewView
from lyvure.db.care import (
    CareSuggestion,
    Resolution,
    ScanOutcome,
    ScanState,
    SuggestionDecisionError,
    SuggestionKind,
    accept_suggestion,
    dismiss_suggestion,
    undo_accepted_suggestion,
)
from lyvure.db.connection import utc_now
from lyvure.db.models import Fact
from lyvure.db.repository import get_fact_by_id
from lyvure.db.source_guard import watch_snapshot
from lyvure.display_safety import safe_inline
from lyvure.fact_time import fact_written_at
from lyvure.i18n import t

logger = logging.getLogger(__name__)

_REVIEW_TIMEOUT_SECONDS: Final = 120.0
_FACT_DISPLAY_LIMIT: Final = 900
_REASONING_DISPLAY_LIMIT: Final = 600
_CONFLICT_COLOUR: Final = discord.Colour.red()
_CARE_COLOUR: Final = discord.Colour.blurple()

# The stops that leave something for a moderator to know; COMPLETE says nothing.
_STATUS_KEYS: Final[dict[ScanOutcome, str]] = {
    ScanOutcome.CAP_REACHED: "care_status_cap_reached",
    ScanOutcome.BUDGET_REFUSED: "care_status_budget_refused",
    ScanOutcome.JUDGE_FAILED: "care_status_judge_failed",
    ScanOutcome.NO_MODEL: "care_status_no_model",
    ScanOutcome.NOT_ALLOWED: "care_status_not_allowed",
    ScanOutcome.SUGGESTION_LIMIT: "care_status_suggestion_limit",
}


def scan_status_line(state: ScanState | None, locale: str) -> str | None:
    """Return the moderator-facing sentence for how the last scan stopped, or None.

    Parameters
    ----------
    state
        The guild's last scan, or None.
    locale
        The moderator's language.

    Returns
    -------
    str or None
        None when the scan completed (or never ran); otherwise one sentence
        naming the cause, content-free (a count and a failure label only).
    """
    if state is None:
        return None
    key = _STATUS_KEYS.get(state.outcome)
    if key is None:
        return None
    if state.outcome is ScanOutcome.NO_MODEL and state.pairs_waiting == 0:
        return None
    return t(key, locale, waiting=state.pairs_waiting, kind=state.failure_kind or "?")


def _source_link(fact: Fact) -> str | None:
    if fact.message_id <= 0 or fact.channel_id <= 0:
        return None
    return f"https://discord.com/channels/{fact.guild_id}/{fact.channel_id}/{fact.message_id}"


def _fact_field(fact: Fact, locale: str) -> tuple[str, str]:
    written = fact_written_at(fact).astimezone(UTC)
    name = t("care_fact_label", locale, fact_id=fact.id, date=f"<t:{int(written.timestamp())}:d>")
    value = safe_inline(fact.content, _FACT_DISPLAY_LIMIT)
    link = _source_link(fact)
    if link is not None:
        value = f"{value}\n[{t('care_source_link', locale)}]({link})"
    return name, value


def build_suggestion_embed(
    suggestion: CareSuggestion,
    older: Fact,
    newer: Fact | None,
    *,
    remaining: int,
    status_line: str | None,
    locale: str,
) -> discord.Embed:
    """Render one suggestion for review.

    Parameters
    ----------
    suggestion
        The open suggestion.
    older, newer
        Its fact(s), both active; `newer` is None exactly for PAST.
    remaining
        Items waiting in /lyvure-pending, this one included.
    status_line
        `scan_status_line`, shown in the footer when set.
    locale
        The moderator's language.

    Returns
    -------
    discord.Embed
        Fact texts pass through `safe_inline` exactly once; the judge's reason
        is labelled as the model's own words.
    """
    kind = suggestion.kind
    if kind is SuggestionKind.PAST:
        event = last_event_date(older.content, written_at=fact_written_at(older))
        reason = t("care_reason_past", locale, date=event.isoformat() if event else "?")
    else:
        assert newer is not None  # every other kind names two facts
        reason = t(f"care_reason_{kind.value}", locale, older=older.id, newer=newer.id)
    embed = discord.Embed(
        title=t(f"care_review_title_{kind.value}", locale),
        description=reason,
        colour=_CONFLICT_COLOUR if kind is SuggestionKind.CONFLICT else _CARE_COLOUR,
    )
    for fact in (older, newer):
        if fact is not None:
            name, value = _fact_field(fact, locale)
            embed.add_field(name=name, value=value, inline=False)
    if suggestion.reasoning:
        embed.add_field(
            name=t("pending_relationship_reasoning_label", locale),
            value=safe_inline(suggestion.reasoning, _REASONING_DISPLAY_LIMIT),
            inline=False,
        )
    footer = t("care_footer", locale, remaining=remaining)
    if status_line:
        footer = f"{footer}\n{status_line}"
    embed.set_footer(text=footer)
    return embed


NextViewFactory = Callable[[], Awaitable[discord.ui.View | None]]
"""Returns /lyvure-pending's "next" button view when more waits, else None."""

ShowNext = Callable[[discord.Interaction], Awaitable[None]]
"""Edits the pressed message into the next item's review (or "nothing left")."""

CountRemaining = Callable[[], Awaitable[int]]
"""Counts what still waits in /lyvure-pending."""


class _ModeratorOnlyView(ReviewView):
    """A view whose every press is re-authorised: invoker, server, Manage Server now."""

    def __init__(self, *, guild_id: int, invoker_id: int, locale: str, timeout: float) -> None:
        super().__init__(timeout=timeout)
        self._guild_id = guild_id
        self._invoker_id = invoker_id
        self._locale = locale
        self._done = False

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        """Let only the moderator who ran the command, still holding Manage Server, press.

        Parameters
        ----------
        interaction
            The press.

        Returns
        -------
        bool
            True only for the invoker, in the same server, with Manage Server
            now; everyone else gets a private refusal.
        """
        if interaction.user.id != self._invoker_id or interaction.guild_id != self._guild_id:
            await interaction.response.send_message(
                t("pending_wrong_user_error", self._locale), ephemeral=True
            )
            return False
        permissions = getattr(interaction, "permissions", None)
        if permissions is None or not permissions.manage_guild:
            await interaction.response.send_message(
                t("pending_permission_error", self._locale), ephemeral=True
            )
            return False
        return True

    def _claim(self) -> bool:
        """Take this view's one decision; False on a double press."""
        if self._done:
            return False
        self._done = True
        self.stop()
        return True

    async def on_timeout(self) -> None:
        """Remove the buttons once they no longer answer; the text stays."""
        if self._done or self.message is None:
            return
        with contextlib.suppress(discord.HTTPException):
            await self.message.edit(view=None)

    async def on_error(
        self, interaction: discord.Interaction[Any], error: Exception, item: discord.ui.Item[Any]
    ) -> None:
        """Answer a failure privately; log only its type.

        Parameters
        ----------
        interaction
            The press.
        error
            What was raised.
        item
            The button.

        Returns
        -------
        None
        """
        logger.error("A knowledge-care button failed: %s", type(error).__name__)
        with contextlib.suppress(discord.HTTPException):
            if interaction.response.is_done():
                await interaction.followup.send(t("pending_error", self._locale), ephemeral=True)
            else:
                await interaction.response.send_message(
                    t("pending_error", self._locale), ephemeral=True
                )


class _Choice(NamedTuple):
    """IDs required to describe a decision without retaining the review text."""

    id: int
    kind: SuggestionKind
    older_fact_id: int
    newer_fact_id: int | None


class CareReviewView(_ModeratorOnlyView):
    """The decision buttons for one suggestion.

    REPLACE: replace the older with the newer, or keep both. CONFLICT and
    DUPLICATE: keep only one (either), or keep both. PAST: retire, or keep.
    The decision is settled in the database (`accept_suggestion` /
    `dismiss_suggestion`, guarded UPDATEs), so two moderators pressing at
    once decide once; the loser is told nothing was changed.
    """

    def __init__(
        self,
        *,
        db: aiosqlite.Connection,
        guild_id: int,
        suggestion: CareSuggestion,
        locale: str,
        invoker_id: int,
        next_view: NextViewFactory,
        show_next: ShowNext,
        count_remaining: CountRemaining,
    ) -> None:
        super().__init__(
            guild_id=guild_id,
            invoker_id=invoker_id,
            locale=locale,
            timeout=_REVIEW_TIMEOUT_SECONDS,
        )
        self._db = db
        watch_snapshot(db, self)
        self._suggestion = _Choice(
            suggestion.id, suggestion.kind, suggestion.older_fact_id, suggestion.newer_fact_id
        )
        self._next_view = next_view
        self._show_next = show_next
        self._count_remaining = count_remaining
        older, newer = suggestion.older_fact_id, suggestion.newer_fact_id
        kind = suggestion.kind
        if kind is SuggestionKind.REPLACE:
            assert newer is not None
            self._button(
                t("care_button_replace", locale, older=older, newer=newer),
                discord.ButtonStyle.success,
                Resolution.RETIRE_OLDER,
            )
            self._button(t("care_button_keep_both", locale), discord.ButtonStyle.secondary, None)
        elif kind is SuggestionKind.PAST:
            self._button(
                t("care_button_retire", locale),
                discord.ButtonStyle.success,
                Resolution.RETIRE_OLDER,
            )
            self._button(t("care_button_keep", locale), discord.ButtonStyle.secondary, None)
        else:
            assert newer is not None
            self._button(
                t("care_button_keep_only", locale, fact_id=newer),
                discord.ButtonStyle.primary,
                Resolution.RETIRE_OLDER,
            )
            self._button(
                t("care_button_keep_only", locale, fact_id=older),
                discord.ButtonStyle.primary,
                Resolution.RETIRE_NEWER,
            )
            self._button(t("care_button_keep_both", locale), discord.ButtonStyle.secondary, None)

    def _button(
        self, label: str, style: discord.ButtonStyle, resolution: Resolution | None
    ) -> None:
        button: discord.ui.Button[CareReviewView] = discord.ui.Button(label=label[:80], style=style)

        async def pressed(interaction: discord.Interaction) -> None:
            await self._decide(interaction, resolution)

        button.callback = pressed  # type: ignore[method-assign,assignment]
        self.add_item(button)

    async def _decide(
        self, interaction: discord.Interaction, resolution: Resolution | None
    ) -> None:
        if not self._claim():
            if not interaction.response.is_done():
                await interaction.response.defer()
            return
        suggestion = self._suggestion
        undo: UndoView | None = None
        try:
            if resolution is None:
                await dismiss_suggestion(
                    self._db,
                    guild_id=self._guild_id,
                    suggestion_id=suggestion.id,
                    resolved_by_id=interaction.user.id,
                    now=utc_now(),
                )
                text = t("care_dismissed", self._locale)
            else:
                await accept_suggestion(
                    self._db,
                    guild_id=self._guild_id,
                    suggestion_id=suggestion.id,
                    resolution=resolution,
                    resolved_by_id=interaction.user.id,
                )
                text = _accepted_text(suggestion, resolution, self._locale)
                undo = UndoView(
                    db=self._db,
                    guild_id=self._guild_id,
                    suggestion_id=suggestion.id,
                    retired_fact_id=_retired_fact(suggestion, resolution),
                    locale=self._locale,
                    invoker_id=self._invoker_id,
                    remaining=await self._count_remaining(),
                    next_view=self._next_view,
                    show_next=self._show_next,
                )
        except SuggestionDecisionError as error:
            key = "care_facts_changed" if error.reason == "facts_changed" else "care_race_error"
            fallback = await self._next_view()
            await interaction.response.edit_message(
                content=t(key, self._locale), embed=None, view=fallback
            )
            _attach(fallback, interaction)
            return
        shown: discord.ui.View | None = undo if undo is not None else await self._next_view()
        await interaction.response.edit_message(content=text, embed=None, view=shown)
        _attach(shown, interaction)


def _attach(view: discord.ui.View | None, interaction: discord.Interaction) -> None:
    """Give a freshly shown view its message, so its timeout can tidy it up."""
    if view is not None and hasattr(view, "message"):
        view.message = interaction.message


def _retired_fact(suggestion: _Choice, resolution: Resolution) -> int:
    if resolution is Resolution.RETIRE_NEWER:
        assert suggestion.newer_fact_id is not None
        return suggestion.newer_fact_id
    return suggestion.older_fact_id


def _accepted_text(suggestion: _Choice, resolution: Resolution, locale: str) -> str:
    if suggestion.kind is SuggestionKind.PAST:
        return t("care_accepted_past", locale, retired=suggestion.older_fact_id)
    assert suggestion.newer_fact_id is not None
    retired = _retired_fact(suggestion, resolution)
    kept = (
        suggestion.older_fact_id
        if retired == suggestion.newer_fact_id
        else suggestion.newer_fact_id
    )
    return t("care_accepted_replace", locale, retired=retired, kept=kept)


class UndoView(_ModeratorOnlyView):
    """Undo, and "next" when more waits, left on an accepted suggestion."""

    def __init__(
        self,
        *,
        db: aiosqlite.Connection,
        guild_id: int,
        suggestion_id: int,
        retired_fact_id: int,
        locale: str,
        invoker_id: int,
        remaining: int,
        next_view: NextViewFactory,
        show_next: ShowNext,
    ) -> None:
        super().__init__(
            guild_id=guild_id,
            invoker_id=invoker_id,
            locale=locale,
            timeout=_REVIEW_TIMEOUT_SECONDS,
        )
        self._db = db
        watch_snapshot(db, self)
        self._suggestion_id = suggestion_id
        self._retired_fact_id = retired_fact_id
        self._next_view = next_view
        self._show_next = show_next
        undo: discord.ui.Button[UndoView] = discord.ui.Button(
            label=t("care_undo_button", locale), style=discord.ButtonStyle.danger
        )
        undo.callback = self._undo  # type: ignore[method-assign,assignment]
        self.add_item(undo)
        if remaining > 0:
            forward: discord.ui.Button[UndoView] = discord.ui.Button(
                label=t("pending_next_button", locale, count=remaining),
                style=discord.ButtonStyle.primary,
            )
            forward.callback = self._forward  # type: ignore[method-assign,assignment]
            self.add_item(forward)

    async def _undo(self, interaction: discord.Interaction) -> None:
        if not self._claim():
            if not interaction.response.is_done():
                await interaction.response.defer()
            return
        try:
            fact_id = await undo_accepted_suggestion(
                self._db,
                guild_id=self._guild_id,
                suggestion_id=self._suggestion_id,
                resolved_by_id=interaction.user.id,
                now=utc_now(),
            )
            text = t("care_undone", self._locale, fact_id=fact_id)
        except SuggestionDecisionError:
            text = t("care_undo_failed", self._locale, fact_id=self._retired_fact_id)
        view = await self._next_view()
        await interaction.response.edit_message(content=text, embed=None, view=view)
        _attach(view, interaction)

    async def _forward(self, interaction: discord.Interaction) -> None:
        if not self._claim():
            if not interaction.response.is_done():
                await interaction.response.defer()
            return
        await self._show_next(interaction)


async def load_suggestion_facts(
    db: aiosqlite.Connection, suggestion: CareSuggestion
) -> tuple[Fact, Fact | None] | None:
    """Return the suggestion's facts, or None when one is gone or no longer active.

    Parameters
    ----------
    db
        Open database connection.
    suggestion
        The suggestion.

    Returns
    -------
    tuple[Fact, Fact | None] or None
    """
    older = await get_fact_by_id(db, guild_id=suggestion.guild_id, fact_id=suggestion.older_fact_id)
    if older is None or older.status.value != "active":
        return None
    if suggestion.newer_fact_id is None:
        return older, None
    newer = await get_fact_by_id(db, guild_id=suggestion.guild_id, fact_id=suggestion.newer_fact_id)
    if newer is None or newer.status.value != "active":
        return None
    return older, newer
