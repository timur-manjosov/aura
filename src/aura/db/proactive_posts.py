"""The record of proactive answers actually posted (Stufe 6a): the quota's second half.

The monthly answer quota counts /aura-ask answers (aura.db.ask_state) and
proactive answers that were POSTED. Neither existing proactive table records a
post in a way the quota can rely on: proactive_escalations counts slots claimed,
most of which are never posted, and proactive_signals is a diagnostic table
with a retention of its own. So one row is written here, by the listener, right
after a post succeeded, and only while PLAN_TIERS_ENABLED is on.

A row holds a guild ID and the moment -- no message, channel or member -- so it
is not personal data; purge_guild removes it with the rest of a server's rows.

Imports only aura.db.connection.
"""

from __future__ import annotations

from datetime import datetime
from typing import Final

import aiosqlite

from aura.db.connection import connection_lock, utc_day, utc_iso

_RECORD_POST_SQL: Final = (
    "INSERT INTO proactive_posts (guild_id, posted_at, post_day) VALUES (?, ?, ?)"
)
_COUNT_POSTS_SQL: Final = (
    "SELECT COUNT(*) FROM proactive_posts WHERE guild_id = ? AND post_day BETWEEN ? AND ?"
)


async def record_proactive_post(
    conn: aiosqlite.Connection, *, guild_id: int, now: datetime
) -> None:
    """Record that a proactive answer was posted in a guild.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild the answer was posted in.
    now
        Timezone-aware moment of the post; supplies the timestamp and the UTC
        day key from one reading.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If `now` is naive.
    """
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")
    async with connection_lock(conn):
        try:
            await conn.execute(_RECORD_POST_SQL, (guild_id, utc_iso(now), utc_day(now)))
            await conn.commit()
        except BaseException:
            await conn.rollback()
            raise


async def count_proactive_posts(
    conn: aiosqlite.Connection, *, guild_id: int, first_day: str, last_day: str
) -> int:
    """Return how many proactive answers were posted in a guild between two UTC days.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to count.
    first_day, last_day
        UTC day keys, inclusive.

    Returns
    -------
    int
        Matching rows; 0 when there are none.
    """
    async with connection_lock(conn):
        async with conn.execute(_COUNT_POSTS_SQL, (guild_id, first_day, last_day)) as cursor:
            row = await cursor.fetchone()
    return int(row[0]) if row else 0
