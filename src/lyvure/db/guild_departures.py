"""Which servers Lyvure has left and when their data becomes due for purging (P7a, R3).

A departure is marked when Discord reports that Lyvure was removed from a
server, or when the reconciliation at start-up finds a server with data that
Lyvure is no longer in (removed while the bot was offline). It is cleared when
Lyvure comes back to that server before the period ends -- nothing is lost then.
The purge itself is `lyvure.db.deletion.purge_guild`, run by the purge job.

The period is stored with the mark (`purge_after`), never recomputed: a later,
shorter setting must not shorten a period that already started.

Imports only `lyvure.db.connection`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

import aiosqlite

from lyvure.db.connection import connection_lock, utc_iso, write_transaction


@dataclass(frozen=True)
class GuildDeparture:
    """One server Lyvure has left, with the moment its data may be purged.

    Attributes
    ----------
    guild_id
        The server.
    left_at, purge_after
        Fixed-width UTC ISO-8601 strings.
    """

    guild_id: int
    left_at: str
    purge_after: str


async def mark_departed(
    conn: aiosqlite.Connection, *, guild_id: int, now: datetime, grace_days: int
) -> bool:
    """Record that Lyvure left a server, unless that is already recorded.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    now
        When the departure was noticed.
    grace_days
        The period before its data may be purged (at least 1).

    Returns
    -------
    bool
        True if a new mark was written; False if one already existed (the
        earlier mark, and its period, are kept).

    Raises
    ------
    ValueError
        If `grace_days` is below 1.
    """
    if grace_days < 1:
        raise ValueError("grace_days must be at least 1")
    async with write_transaction(conn):
        cursor = await conn.execute(
            """
            INSERT INTO guild_departures (guild_id, left_at, purge_after)
            VALUES (?, ?, ?)
            ON CONFLICT (guild_id) DO NOTHING
            """,
            (guild_id, utc_iso(now), utc_iso(now + timedelta(days=grace_days))),
        )
    return cursor.rowcount == 1


async def clear_departure(
    conn: aiosqlite.Connection, *, guild_id: int, expected: GuildDeparture | None = None
) -> bool:
    """Forget a departure because Lyvure is back in that server.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    expected
        A sweep must not clear a newer departure observed since its snapshot.

    Returns
    -------
    bool
        True if a mark was removed.
    """
    async with write_transaction(conn):
        if expected is None:
            cursor = await conn.execute(
                "DELETE FROM guild_departures WHERE guild_id = ?", (guild_id,)
            )
        else:
            cursor = await conn.execute(
                "DELETE FROM guild_departures WHERE guild_id=? AND left_at=? AND purge_after=?",
                (guild_id, expected.left_at, expected.purge_after),
            )
    return cursor.rowcount == 1


async def get_departures(conn: aiosqlite.Connection) -> list[GuildDeparture]:
    """Return every marked departure, oldest period end first.

    Parameters
    ----------
    conn
        Open database connection.

    Returns
    -------
    list[GuildDeparture]
        All marks.
    """
    async with (
        connection_lock(conn),
        conn.execute(
            "SELECT guild_id, left_at, purge_after FROM guild_departures ORDER BY purge_after, guild_id"
        ) as cursor,
    ):
        rows = await cursor.fetchall()
    return [GuildDeparture(guild_id=row[0], left_at=row[1], purge_after=row[2]) for row in rows]


async def due_departures(conn: aiosqlite.Connection, *, now: datetime) -> list[GuildDeparture]:
    """Return the departures whose period has ended.

    Parameters
    ----------
    conn
        Open database connection.
    now
        The current moment.

    Returns
    -------
    list[GuildDeparture]
        Marks with `purge_after` at or before `now`.
    """
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(
            "SELECT guild_id,left_at,purge_after FROM guild_departures WHERE purge_after<=? "
            "ORDER BY purge_after,guild_id",
            (utc_iso(now),),
        )
    return [GuildDeparture(*row) for row in rows]


async def reconcile_departures(
    conn: aiosqlite.Connection,
    *,
    guilds_with_data: Iterable[int],
    present_guild_ids: Iterable[int],
    now: datetime,
    grace_days: int,
) -> tuple[int, int]:
    """Bring the marks in line with the servers Lyvure is actually in.

    Parameters
    ----------
    conn
        Open database connection.
    guilds_with_data
        Servers that have any non-billing row.
    present_guild_ids
        Servers Discord says Lyvure is in right now (including temporarily
        unavailable ones).
    now
        When this runs.
    grace_days
        The period for newly found departures.

    Returns
    -------
    tuple[int, int]
        (marks written, marks cleared).

    Notes
    -----
    A server Lyvure left while offline gets its period starting now, not at the
    unknown moment it actually left -- the later, conservative end.
    """
    if grace_days < 1:
        raise ValueError("grace_days must be at least 1")
    present = set(present_guild_ids)
    missing = set(guilds_with_data) - present
    left, due = utc_iso(now), utc_iso(now + timedelta(days=grace_days))
    async with write_transaction(conn, immediate=True):
        prior = {
            row[0] for row in await conn.execute_fetchall("SELECT guild_id FROM guild_departures")
        }
        new, returned = missing - prior, prior & present
        if new:
            await conn.executemany(
                "INSERT INTO guild_departures(guild_id,left_at,purge_after) VALUES(?,?,?)",
                ((guild, left, due) for guild in new),
            )
        if returned:
            await conn.executemany(
                "DELETE FROM guild_departures WHERE guild_id=?", ((guild,) for guild in returned)
            )
    return len(new), len(returned)
