"""The 14-day trial's one row per server (Stufe 6a), never deleted.

A guild gets the trial once per guild ID, and only while its knowledge base is
empty. A conditional insert keyed on the guild ID orders concurrent joins
against the first fact or candidate. Repeated joins and the startup pass
cannot start a second trial or move an existing one.

THE ROWS OUTLIVE purge_guild ON PURPOSE. They hold a guild ID and two
timestamps -- no member, no message, nothing about the server's content -- and
they exist to stop abuse: deleting them with the rest of a server's data would
let anyone earn a fresh trial by removing Lyvure, waiting out the purge period
and inviting it back. lyvure.db.deletion leaves the table alone, as it does the
billing tables, and CLAUDE.md lists it among the legal texts' open points.

Imports only lyvure.db.connection.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Final

import aiosqlite

from lyvure.db.connection import connection_lock, utc_iso, write_transaction

# Discord snowflakes are positive and fit SQLite's signed 64-bit integer.
_MAX_GUILD_ID: Final = 2**63 - 1

_KNOWLEDGE_ROWS_SQL: Final = """
SELECT EXISTS (SELECT 1 FROM facts WHERE guild_id = ?)
    OR EXISTS (SELECT 1 FROM pending_facts WHERE guild_id = ?)
"""


async def knowledge_base_is_empty(conn: aiosqlite.Connection, *, guild_id: int) -> bool:
    """Report whether a guild has no fact and no candidate at all.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.

    Returns
    -------
    bool
        True only when neither table holds a row for it, whatever its status:
        a superseded fact or a discarded candidate is still knowledge Lyvure
        gathered for this server.
    """
    async with connection_lock(conn):
        async with conn.execute(_KNOWLEDGE_ROWS_SQL, (guild_id, guild_id)) as cursor:
            row = await cursor.fetchone()
    return not (row is not None and bool(row[0]))


_START_TRIAL_SQL: Final = f"""
INSERT INTO guild_trials (guild_id, started_at, ends_at)
SELECT ?, ?, ? WHERE NOT ({_KNOWLEDGE_ROWS_SQL})
ON CONFLICT(guild_id) DO NOTHING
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
    """Give an empty guild its first trial.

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
        End of the new trial, or None if knowledge or a trial already exists.

    Raises
    ------
    ValueError
        If `guild_id` is not a real ID, `days` is below 1, or `now` is naive.

    Notes
    -----
    One statement orders the trial against both the first fact and other
    joins. A day always means 24 hours even if the caller uses local time.
    """
    if not 0 < guild_id <= _MAX_GUILD_ID:
        raise ValueError("guild_id must be a real Discord ID")
    if days < 1:
        raise ValueError(f"days must be at least 1, got {days}")
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")
    ends_at = now.astimezone(UTC) + timedelta(days=days)
    async with write_transaction(conn):
        async with conn.execute(
            _START_TRIAL_SQL, (guild_id, utc_iso(now), utc_iso(ends_at), guild_id, guild_id)
        ) as cursor:
            created = cursor.rowcount == 1
    return ends_at if created else None
