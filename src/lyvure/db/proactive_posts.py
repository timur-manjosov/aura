"""Reserve a proactive answer before handoff and settle it without holding a lock over I/O.

The UTC handoff day owns the reservation. Capacity includes in-flight sends
and confirmed posts. A process loss during transport cannot be distinguished
from a successful send. Leave uncertain capacity reserved until month reset.
The row contains no message, channel or member and follows guild erasure.
"""

from __future__ import annotations

from datetime import datetime
from typing import Final

import aiosqlite

from lyvure.db.connection import (
    connection_lock,
    settle_delivery,
    utc_day,
    utc_iso,
    write_transaction,
)

_RECORD_POST_SQL: Final = (
    "INSERT INTO proactive_posts (guild_id, posted_at, post_day) VALUES (?, ?, ?)"
)
_COUNT_POSTS_SQL: Final = "SELECT COUNT(*) FROM proactive_posts WHERE guild_id = ? AND pending = 0 AND post_day BETWEEN ? AND ?"


async def install_post_reservations(conn: aiosqlite.Connection) -> None:
    """Migrate older databases. Every existing row is a confirmed post."""
    async with write_transaction(conn, immediate=True):
        columns = await conn.execute_fetchall("PRAGMA table_info(proactive_posts)")
        if "pending" not in {row[1] for row in columns}:
            await conn.execute(
                "ALTER TABLE proactive_posts ADD COLUMN pending INTEGER NOT NULL "
                "DEFAULT 0 CHECK (pending IN (0, 1))"
            )


async def hold_post_locked(conn: aiosqlite.Connection, *, guild_id: int, now: datetime) -> int:
    """Insert under the same immediate transaction that checked capacity."""
    async with conn.execute(
        "INSERT INTO proactive_posts (guild_id, posted_at, post_day, pending) VALUES (?, ?, ?, 1)",
        (guild_id, utc_iso(now), utc_day(now)),
    ) as cursor:
        assert cursor.lastrowid is not None
        return cursor.lastrowid


async def settle_post(
    conn: aiosqlite.Connection, *, guild_id: int, reservation: int, posted: bool
) -> None:
    """Settle only this pending handoff. Repeated settlement is harmless."""
    query = "UPDATE proactive_posts SET pending = 0" if posted else "DELETE FROM proactive_posts"
    await settle_delivery(
        conn, query + " WHERE guild_id = ? AND id = ? AND pending = 1", (guild_id, reservation)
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
    async with write_transaction(conn):
        await conn.execute(_RECORD_POST_SQL, (guild_id, utc_iso(now), utc_day(now)))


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
