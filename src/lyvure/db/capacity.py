"""Per-guild admission for high-volume diagnostic trails and capture references."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from typing import Final

import aiosqlite

from lyvure.db.connection import connection_lock, write_on_worker_locked
from lyvure.db.source_guard import source_allowed
from lyvure.operations import Incident, alarms_for

MAX_SIGNALS: Final = 1_000_000
MAX_REFERENCES: Final = 65_536
_TABLES: Final = ("proactive_signals", "extraction_queue")


async def install(conn: aiosqlite.Connection) -> None:
    """Track only occupied counters in the writer's memory.

    Notes
    -----
    Count lazily on the first write to an existing server. Within a
    transaction the triggers follow inserts, withdrawals, retention and
    rollback. A different writer changes data_version, requiring a recount.
    """
    await conn.execute("""
        CREATE TEMP TABLE IF NOT EXISTS activity_counts (
          kind TEXT NOT NULL, guild_id INTEGER NOT NULL, volume INTEGER NOT NULL,
          version INTEGER NOT NULL, PRIMARY KEY(kind,guild_id)
        ) WITHOUT ROWID
    """)
    for table in _TABLES:
        await conn.executescript(f"""
           CREATE TEMP TRIGGER IF NOT EXISTS count_{table} AFTER INSERT ON main.{table}
           BEGIN
             UPDATE activity_counts SET volume=volume+1
             WHERE kind='{table}' AND guild_id=NEW.guild_id;
           END;
           CREATE TEMP TRIGGER IF NOT EXISTS release_{table} AFTER DELETE ON main.{table}
           BEGIN
             UPDATE activity_counts SET volume=volume-1
             WHERE kind='{table}' AND guild_id=OLD.guild_id;
             DELETE FROM activity_counts WHERE kind='{table}' AND guild_id=OLD.guild_id AND volume<=0;
           END;
        """)


async def append_source(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    message_id: int,
    author_id: int | None,
    capture: bool,
    prepare: Callable[[], Callable[[sqlite3.Connection], bool] | None],
    withdrawn: asyncio.Event | None = None,
) -> bool:
    """Append one signal or capture under the same lock as source withdrawal.

    Notes
    -----
    Resolve the current plan on the event loop before reserving a writer. Erasures
    use the same lock to record intent. Run admission, insertion, optional
    volatile storage and commit in one worker request. A later withdrawal
    waits for the entire transaction, even if its caller is cancelled.
    """

    def append(db: sqlite3.Connection) -> bool | None:
        if not _admitted(db, guild_id, capture=capture):
            return None
        return insert(db)

    async with connection_lock(conn):
        if not await source_allowed(conn, guild_id, message_id, author_id):
            return False
        if withdrawn is not None and withdrawn.is_set():
            return False
        action = prepare()
        if action is None:
            return False
        insert = action
        result = await write_on_worker_locked(conn, append)
    if result is None:
        alarms_for(conn).failed(Incident.CAPTURE if capture else Incident.DIAGNOSTICS)
        return False
    return result


def _admitted(conn: sqlite3.Connection, guild_id: int, *, capture: bool) -> bool:
    """Check inside BEGIN IMMEDIATE. Never evict existing data to make room.

    Notes
    -----
    The ordinary path is one indexed lookup. At capacity refuse *only* the
    new diagnostic or queue entry. Never change a paid quota or a decision.
    """
    limit = MAX_REFERENCES if capture else MAX_SIGNALS
    return volume_locked(conn, guild_id, capture=capture) < limit


def volume_locked(conn: sqlite3.Connection, guild_id: int, *, capture: bool) -> int:
    """Read the exact transaction-local count, refreshing only after external writes.

    Notes
    -----
    Warm reads are indexed. Local mutations change the count in the same
    transaction. A different writer invalidates it through data_version.
    """
    table = _TABLES[int(capture)]
    version, volume = conn.execute(
        "SELECT data_version,(SELECT volume FROM activity_counts WHERE kind=? AND guild_id=? AND version=data_version) FROM pragma_data_version",
        (table, guild_id),
    ).fetchone()
    if volume is None:
        (volume,) = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE guild_id=?", (guild_id,)
        ).fetchone()
        conn.execute(
            "INSERT OR REPLACE INTO activity_counts VALUES(?,?,?,?)",
            (table, guild_id, volume, version),
        )
    return int(volume)
