"""Short-lived controls for server facts, candidates and requests."""

from __future__ import annotations

import discord


class ReviewView(discord.ui.View):
    """Retain a timeout edit handle only while its snapshot is current.

    Notes
    -----
    A Discord message object includes its full embed and interaction. A
    deletion can finish between send and attachment. Discard both existing
    and late handles. Buttons re-read the database by ID on each decision.
    """

    _guild_id: int
    _invoker_id: int
    _timeout_message: discord.Message | None = None
    _withdrawn: bool = False

    @property
    def message(self) -> discord.Message | None:
        """Return the message to edit when this view times out."""
        return self._timeout_message

    @message.setter
    def message(self, value: discord.Message | None) -> None:
        if not self._withdrawn:
            self._timeout_message = value

    def discard_snapshot(self, guild_id: int | None, user_id: int | None) -> None:
        """Drop all potentially affected copies without network I/O."""
        if guild_id is None or self._guild_id == guild_id:
            self._withdrawn = True
            self._timeout_message = None
            if user_id == self._invoker_id:
                self._invoker_id = 0
                self.stop()
