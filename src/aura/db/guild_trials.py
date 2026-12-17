"""The 14-day trial's one row per server (Stufe 6a), never deleted.

A guild gets the trial once per guild ID, and only while its knowledge base is
empty (aura.plans.trials decides when). This module owns the table: one
`INSERT OR IGNORE` keyed on the guild ID, so a doubled join event, a join and
the start-up pass racing each other, or a second process cannot create a second
trial or move an existing one.

THE ROWS OUTLIVE purge_guild ON PURPOSE. They hold a guild ID and two
timestamps -- no member, no message, nothing about the server's content -- and
they exist to stop abuse: deleting them with the rest of a server's data would
let anyone earn a fresh trial by removing Aura, waiting out the purge period
and inviting it back. aura.db.deletion leaves the table alone, as it does the
billing tables, and CLAUDE.md lists it among the legal texts' open points.

Imports only aura.db.connection.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Final

import aiosqlite

from aura.db.connection import connection_lock, utc_iso

# Discord snowflakes are positive and fit SQLite's signed 64-bit integer.
_MAX_GUILD_ID: Final = 2**63 - 1

_START_TRIAL_SQL: Final = """
INSERT OR IGNORE INTO guild_trials (guild_id, started_at, ends_at) VALUES (?, ?, ?)
"""


def _parse(text: str) -> datetime:
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        raise ValueError("a stored trial time has no offset")
    return moment


async def load_trials(conn: aiosqlite.Connection) -> dict[int, datetime]:
    """Return every stored trial, for the plan gate's in-memory view.

    Parameters
    ----------
    conn
        Open database connection.

    Returns
    -------
    dict[int, datetime]
        Guild ID to the moment its trial ends (timezone-aware).

    Raises
    ------
    ValueError
        If a stored time cannot be read -- a hand-edited row is refused at
        start rather than read as some other moment.
    """
    async with connection_lock(conn):
        async with conn.execute("SELECT guild_id, ends_at FROM guild_trials") as cursor:
            rows = await cursor.fetchall()
    return {int(row[0]): _parse(str(row[1])) for row in rows}


async def has_trial_record(conn: aiosqlite.Connection, *, guild_id: int) -> bool:
    """Report whether a guild has ever had its trial.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to look up.

    Returns
    -------
    bool
        Whether a row exists, whatever its dates.
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT 1 FROM guild_trials WHERE guild_id = ?", (guild_id,)
        ) as cursor:
            return await cursor.fetchone() is not None


async def start_trial(
    conn: aiosqlite.Connection, *, guild_id: int, now: datetime, days: int
) -> datetime | None:
    """Create a guild's trial unless it has one already.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild. Must be a real Discord ID (positive, fits SQLite).
    now
        Timezone-aware start of the trial.
    days
        Its length, at least 1.

    Returns
    -------
    datetime or None
        When the new trial ends, or None when the guild already had one (the
        stored row is never changed).

    Raises
    ------
    ValueError
        If `guild_id` is not a real ID, `days` is below 1, or `now` is naive.

    Notes
    -----
    Atomic: `INSERT OR IGNORE` on the primary key, so concurrent callers
    create at most one row and exactly one of them is told the end date.
    """
    if not 0 < guild_id <= _MAX_GUILD_ID:
        raise ValueError("guild_id must be a real Discord ID")
    if days < 1:
        raise ValueError(f"days must be at least 1, got {days}")
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")
    ends_at = now + timedelta(days=days)
    async with connection_lock(conn):
        try:
            cursor = await conn.execute(
                _START_TRIAL_SQL, (guild_id, utc_iso(now), utc_iso(ends_at))
            )
            created = cursor.rowcount == 1
            await conn.commit()
        except BaseException:
            await conn.rollback()
            raise
    return ends_at if created else None
