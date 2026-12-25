"""Stand-ins for the few Discord objects Lyvure's answering paths read, for the harnesses.

The acceptance run (scripts/game_night_acceptance.py), the funnel
(scripts/proactive_funnel.py) and the day simulation
(scripts/simulate_guild_day.py) drive the SHIPPED handlers -- the proactive
listener and `/lyvure-ask` -- with no gateway. These classes carry exactly the
attributes those handlers read, and record everything Lyvure sends, so a harness
can read what a member would have seen.

Nothing here talks to Discord. Never imported by the bot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord


@dataclass
class SentMessage:
    """One message Lyvure sent, as the harness saw it.

    Attributes
    ----------
    content
        Plain text content, if any.
    embeds
        Every embed sent with it.
    view
        The view (buttons or a Components V2 layout), if any.
    ephemeral
        Whether only the asker would see it.
    """

    content: str | None
    embeds: list[discord.Embed]
    view: Any
    ephemeral: bool

    def visible_text(self) -> str:
        """Return every text a reader sees: content, embed titles, descriptions and fields."""
        parts: list[str] = [self.content or ""]
        for embed in self.embeds:
            parts.extend(
                [
                    embed.title or "",
                    embed.description or "",
                    embed.author.name or "" if embed.author else "",
                    embed.footer.text or "" if embed.footer else "",
                ]
            )
            for embed_field in embed.fields:
                parts.extend([embed_field.name or "", embed_field.value or ""])
        if self.view is not None:
            parts.append(_view_text(self.view))
        return "\n".join(part for part in parts if part)


def _view_text(view: Any) -> str:
    """Return the text of a Components V2 layout, best effort."""
    texts: list[str] = []

    def walk(item: Any) -> None:
        content = getattr(item, "content", None)
        if isinstance(content, str):
            texts.append(content)
        for child in getattr(item, "children", []) or []:
            walk(child)

    for item in getattr(view, "children", []) or []:
        walk(item)
    return "\n".join(texts)


def _sent(kwargs: dict[str, Any], content: Any = None) -> SentMessage:
    embeds = list(kwargs.get("embeds") or [])
    if kwargs.get("embed") is not None:
        embeds.append(kwargs["embed"])
    return SentMessage(
        content=content if isinstance(content, str) else kwargs.get("content"),
        embeds=embeds,
        view=kwargs.get("view"),
        ephemeral=bool(kwargs.get("ephemeral", False)),
    )


@dataclass
class FakeChannel:
    """A guild text channel that records what is sent to it.

    Attributes
    ----------
    id
        The channel ID.
    name
        Its name, shown by the legacy prompt and the cards.
    guild
        The guild it belongs to (set by `FakeGuild.add_channel`).
    sent
        Every message sent here, in order.
    """

    id: int
    name: str
    guild: FakeGuild | None = None
    sent: list[SentMessage] = field(default_factory=list)

    async def send(self, content: Any = None, **kwargs: Any) -> MagicMock:
        """Record a message and return a stand-in for it."""
        self.sent.append(_sent(kwargs, content))
        return MagicMock()

    @property
    def mention(self) -> str:
        """The channel's mention, as Discord writes it."""
        return f"<#{self.id}>"


@dataclass
class FakeGuild:
    """A guild with a locale and channels.

    Attributes
    ----------
    id
        The guild ID.
    preferred_locale
        Its locale code (the language of a proactive answer).
    channels
        Channel ID -> channel.
    """

    id: int
    preferred_locale: str
    channels: dict[int, FakeChannel] = field(default_factory=dict)

    def add_channel(self, channel_id: int, name: str) -> FakeChannel:
        """Create (or return) a channel of this guild."""
        if channel_id not in self.channels:
            self.channels[channel_id] = FakeChannel(channel_id, name, self)
        return self.channels[channel_id]

    def get_channel(self, channel_id: int) -> FakeChannel | None:
        """Return a channel by ID, as discord.Guild.get_channel does."""
        return self.channels.get(channel_id)

    @property
    def name(self) -> str:
        """A fixed name; no harness shows it."""
        return "invented server"


@dataclass
class FakeAuthor:
    """A human member."""

    id: int
    bot: bool = False
    display_name: str = "member"


@dataclass
class FakeMessage:
    """A member's message, with the attributes the proactive listener reads."""

    id: int
    content: str
    author: FakeAuthor
    channel: FakeChannel
    guild: FakeGuild
    created_at: datetime
    webhook_id: int | None = None
    interaction_metadata: Any = None
    type: discord.MessageType = discord.MessageType.default
    reference: Any = None


def fake_interaction(
    *,
    client: Any,
    guild: FakeGuild,
    channel: FakeChannel,
    user_id: int,
    locale: str,
    created_at: datetime,
) -> tuple[MagicMock, list[SentMessage]]:
    """Return a slash-command interaction stand-in and the list its replies land in.

    Parameters
    ----------
    client
        What `interaction.client` returns (settings, db, embedding model, plan gate).
    guild, channel
        Where the command was run.
    user_id
        Who ran it.
    locale
        The invoker's client locale.
    created_at
        When it was run.

    Returns
    -------
    tuple[MagicMock, list[SentMessage]]
        The interaction, and the list every followup is appended to.
    """
    replies: list[SentMessage] = []

    async def followup_send(content: Any = None, **kwargs: Any) -> MagicMock:
        replies.append(_sent(kwargs, content))
        return MagicMock()

    async def response_send(content: Any = None, **kwargs: Any) -> None:
        replies.append(_sent(kwargs, content))

    interaction = MagicMock()
    interaction.client = client
    interaction.guild = guild
    interaction.guild_id = guild.id
    interaction.channel = channel
    interaction.channel_id = channel.id
    interaction.locale = discord.Locale(locale) if locale != "de" else discord.Locale.german
    interaction.created_at = created_at
    interaction.user = MagicMock()
    interaction.user.id = user_id
    interaction.response = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.response.is_done = MagicMock(return_value=True)
    interaction.response.send_message = response_send
    interaction.followup = MagicMock()
    interaction.followup.send = followup_send
    interaction.delete_original_response = AsyncMock()
    interaction.edit_original_response = AsyncMock()
    return interaction, replies
