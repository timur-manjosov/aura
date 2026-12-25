"""How many import batches a server has spent over its whole life (Stufe 6a).

Free's import of older messages is once per guild ID: a fixed number of
batches, ever. The backfill ledger (lyvure.db.backfill_state) cannot answer
"ever", because purge_guild deletes it with the rest of a server's data, and a
server could then import again after removing and re-inviting Lyvure. This one
row per guild is that answer, and like guild_trials it outlives purge_guild: a
guild ID, a number and two timestamps, kept to stop that abuse.

Imports only lyvure.db.connection.
"""

from __future__ import annotations

from datetime import datetime
from typing import Final

import aiosqlite

from lyvure.db.connection import connection_lock, utc_iso, write_transaction

_RECORD_SQL: Final = """
INSERT INTO guild_import_allowance (guild_id, batches_used, first_used_at, last_used_at)
VALUES (?, 1, ?, ?)
ON CONFLICT (guild_id) DO UPDATE SET
    batches_used = batches_used + 1,
    last_used_at = excluded.last_used_at
"""


async def import_batches_used(conn: aiosqlite.Connection, *, guild_id: int) -> int:
    """Return how many import batches a guild has spent since plans were switched on.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to look up.

    Returns
    -------
    int
        0 for a guild with no row.
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT batches_used FROM guild_import_allowance WHERE guild_id = ?", (guild_id,)
        ) as cursor:
            row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def record_import_batch(conn: aiosqlite.Connection, *, guild_id: int, now: datetime) -> None:
    """Count one import batch against a guild's lifetime total.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.
    now
        Timezone-aware moment of the batch.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If `now` is naive.

    Notes
    -----
    For a standalone write only. Backfill calls the transaction helper
    with the same connection and timestamp as its granted slot.
    """
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")
    async with write_transaction(conn):
        await record_import_within_transaction(conn, guild_id=guild_id, moment=utc_iso(now))


async def record_import_within_transaction(
    conn: aiosqlite.Connection, *, guild_id: int, moment: str
) -> None:
    """Debit a granted import. The caller owns the transaction and UTC timestamp."""
    await conn.execute(_RECORD_SQL, (guild_id, moment, moment))
