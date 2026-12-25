"""The one-time notice in a channel whose messages Lyvure starts reading (P7a, R7).

When a moderator switches automatic fact capture on for a channel and
PRIVACY_INFO_ENABLED is on, Lyvure posts one short public message there: from now
on it reads new messages in this channel to suggest facts, moderators confirm
each one, and /lyvure-privacy says what is stored and how to delete it. Once per
channel, ever: the moment is recorded in `extraction_channel_config` and the
notice is not repeated when capture is switched off and on again.

The mark is claimed BEFORE the post (a guarded UPDATE), so two moderators
switching the same channel on at once post one notice, not two; a post that
fails gives the mark back so the next switch tries again.

Imports `lyvure.db.connection` and `lyvure.i18n`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

import aiosqlite
import discord

from lyvure.db.connection import utc_now_iso, write_through, write_transaction
from lyvure.discord_transport import discord_step
from lyvure.i18n import t

logger = logging.getLogger(__name__)


class NoticeChannel(Protocol):
    """The part of a Discord channel the notice needs."""

    id: int

    async def send(self, content: str, *, allowed_mentions: discord.AllowedMentions) -> object:
        """Post a message."""
        ...


async def _claim(conn: aiosqlite.Connection, channel_id: int, stamp: str) -> bool:
    async with write_transaction(conn):
        cursor = await conn.execute(
            """
            UPDATE extraction_channel_config SET privacy_notice_posted_at = ?
            WHERE channel_id = ? AND extraction_enabled = 1 AND privacy_notice_posted_at IS NULL
            """,
            (stamp, channel_id),
        )
    return cursor.rowcount == 1


async def _release(conn: aiosqlite.Connection, channel_id: int, stamp: str) -> None:
    """Return only our claim. A new configuration may have replaced it."""
    async with write_transaction(conn):
        await conn.execute(
            "UPDATE extraction_channel_config SET privacy_notice_posted_at = NULL "
            "WHERE channel_id = ? AND privacy_notice_posted_at = ?",
            (channel_id, stamp),
        )


async def post_capture_notice_once(
    conn: aiosqlite.Connection, channel: NoticeChannel, *, locale: str
) -> bool:
    """Post the capture notice in a channel unless it was posted there before.

    Parameters
    ----------
    conn
        The main database; the channel's capture switch must already be on.
    channel
        Where to post.
    locale
        The server's language (the notice is public).

    Returns
    -------
    bool
        True if the notice was posted now.

    Notes
    -----
    Never raises for a failed post: the switch the moderator asked for is
    already saved, and a missing notice must not turn that into an error. The
    failure is logged (no content) and the mark released for the next attempt.
    """
    stamp = utc_now_iso()
    try:
        if not await _claim(conn, channel.id, stamp):
            return False
        await discord_step(
            channel.send(
                t("privacy_capture_notice", locale), allowed_mentions=discord.AllowedMentions.none()
            )
        )
    except asyncio.CancelledError:
        await write_through(_release(conn, channel.id, stamp))
        raise
    except Exception as exc:
        logger.warning("Capture notice pending until the next activation (%s)", type(exc).__name__)
        await _release(conn, channel.id, stamp)
        return False
    return True
