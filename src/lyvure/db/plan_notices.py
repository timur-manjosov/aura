"""One opt-in and at most one announcement per threshold and UTC month."""

from __future__ import annotations

from datetime import datetime
from typing import Final

import aiosqlite

from lyvure.db.ask_state import count_month_locked
from lyvure.db.connection import connection_lock, utc_iso, write_transaction

_WARNING: Final = 80
_FULL: Final = 100


async def configure_notices(
    conn: aiosqlite.Connection, guild_id: int, channel_id: int | None, *, now: datetime
) -> None:
    """Change the target without resetting prior notifications."""
    async with write_transaction(conn):
        await conn.execute(
            """INSERT INTO plan_notices (guild_id, channel_id, updated_at)
               VALUES (?, ?, ?)
               ON CONFLICT(guild_id) DO UPDATE SET
                 channel_id = excluded.channel_id, updated_at = excluded.updated_at""",
            (guild_id, channel_id, utc_iso(now)),
        )


async def notice_channel(conn: aiosqlite.Connection, guild_id: int) -> int | None:
    """Read the opt-in before doing any work on a delivery."""
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(
            "SELECT channel_id FROM plan_notices WHERE guild_id = ?", (guild_id,)
        )
    row = next(iter(rows), None)
    return int(row[0]) if row and row[0] is not None else None


async def claim_notice(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    first_day: str,
    last_day: str,
    cap: int,
) -> tuple[int, int] | None:
    """Return the highest newly crossed threshold and the confirmed count.

    Notes
    -----
    Integer arithmetic also works for small custom limits. A late December
    completion must never rewind January. Claim before dispatch so even a
    restart following an uncertain send cannot duplicate an announcement.
    """
    if cap <= 0:
        return None
    async with write_transaction(conn, immediate=True):
        used = await count_month_locked(conn, guild_id, first_day, last_day, confirmed_only=True)
        if used * _FULL < cap * _WARNING:
            return None
        threshold = _FULL if used >= cap else _WARNING
        async with conn.execute(
            """UPDATE plan_notices SET month = ?, threshold = ?
               WHERE guild_id = ? AND channel_id = ?
               AND (month < ? OR (month = ? AND threshold < ?))""",
            (first_day, threshold, guild_id, channel_id, first_day, first_day, threshold),
        ) as cursor:
            return (threshold, used) if cursor.rowcount == 1 else None
