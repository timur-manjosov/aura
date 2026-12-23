"""Per-guild admission for high-volume diagnostic trails and capture references."""

from __future__ import annotations

from typing import Final

import aiosqlite

from aura.operations import Incident, alarms_for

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


async def admitted(conn: aiosqlite.Connection, guild_id: int, *, capture: bool) -> bool:
    """Check inside BEGIN IMMEDIATE. Never evict existing data to make room.

    Notes
    -----
    The ordinary path is one indexed lookup. At capacity refuse *only* the
    new diagnostic or queue entry. Never change a paid quota or a decision.
    """
    table = _TABLES[int(capture)]
    limit = MAX_REFERENCES if capture else MAX_SIGNALS
    [
        (
            version,
            volume,
        )
    ] = await conn.execute_fetchall(
        "SELECT data_version,(SELECT volume FROM activity_counts WHERE kind=? AND guild_id=? AND version=data_version) FROM pragma_data_version",
        (table, guild_id),
    )
    if volume is None:
        [(volume,)] = await conn.execute_fetchall(
            f"SELECT COUNT(*) FROM {table} WHERE guild_id=?", (guild_id,)
        )
        await conn.execute(
            "INSERT OR REPLACE INTO activity_counts VALUES(?,?,?,?)",
            (table, guild_id, volume, version),
        )
    if volume < limit:
        return True
    alarms_for(conn).failed(Incident.CAPTURE if capture else Incident.DIAGNOSTICS)
    return False
