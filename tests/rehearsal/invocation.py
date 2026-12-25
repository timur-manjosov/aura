"""Bounded local replies without per-request mock method graphs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Self

import discord

from discord_fakes import FakeAuthor, FakeChannel, FakeGuild, SentMessage, _sent
from lyvure.main import LyvureClient


@dataclass(slots=True)
class Invocation:
    """Record the delivery and enforce Discord's first-followup visibility.

    Notes
    -----
    Both high-volume commands defer before sending. Discord inherits that
    visibility until the public deferral has been removed. Avoid creating
    thousands of Mock classes and cycles while measuring the application.
    """

    client: LyvureClient
    guild: FakeGuild
    channel: FakeChannel
    user: FakeAuthor | discord.Member
    created_at: datetime
    replies: list[SentMessage] = field(default_factory=list)
    _private: bool | None = None
    _removed: bool = False

    @property
    def guild_id(self) -> int:
        return self.guild.id

    @property
    def channel_id(self) -> int:
        return self.channel.id

    @property
    def locale(self) -> str:
        return self.guild.preferred_locale

    @property
    def response(self) -> Self:
        return self

    @property
    def followup(self) -> Self:
        return self

    async def defer(self, *, ephemeral: bool = False, thinking: bool = False) -> None:
        assert self._private is None
        self._private = ephemeral

    def is_done(self) -> bool:
        return self._private is not None

    async def delete_original_response(self) -> None:
        assert self.is_done() and not self.replies and not self._removed
        self._removed = True

    async def send_message(self, content: str | None = None, **kwargs: object) -> None:
        assert not self.is_done() and not self.replies
        reply = _sent(kwargs, content)
        self._private = reply.ephemeral
        self.replies.append(reply)

    async def original_response(self) -> SentMessage:
        (reply,) = self.replies
        return reply

    async def edit_original_response(self, **kwargs: object) -> None:
        assert self.is_done() and not self.replies and not self._removed
        self.replies.append(_sent(kwargs))

    async def send(self, content: str | None = None, **kwargs: object) -> None:
        assert self.is_done() and not self.replies
        reply = _sent(kwargs, content)
        assert self._removed or reply.ephemeral is self._private
        self.replies.append(reply)
