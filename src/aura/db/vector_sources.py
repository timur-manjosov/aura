"""Connection-local notifications for the semantic index. No persistent metadata."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Final
from weakref import WeakKeyDictionary

import aiosqlite

from aura.db.connection import connection_lock


class _Listener:
    """Hold only an invalidation callback, never the owning connection."""

    invalidate: Callable[[int], None] | None = None

    def __call__(self, guild_id: int) -> None:
        if self.invalidate is not None:
            self.invalidate(guild_id)


_LISTENERS: Final[WeakKeyDictionary[aiosqlite.Connection, _Listener]] = WeakKeyDictionary()


def watch_vectors(conn: aiosqlite.Connection, invalidate: Callable[[int], None]) -> bool:
    """Attach the cache to an initialized DB. Read-only clients bypass caching."""
    listener = _LISTENERS.get(conn)
    if listener is None:
        return False
    listener.invalidate = invalidate
    return True


async def install_vector_triggers(conn: aiosqlite.Connection) -> None:
    """Install temporary, content-free invalidation on this idle connection.

    Notes
    -----
    Run once during schema initialization. SQLite calls the synchronous
    listener on its worker thread before the write returns. A rollback costs
    a rebuild but cannot leave a stale hit. Both owners matter on reassignment.
    No trigger or callback is required on a backup, restore or other writer.
    """
    if conn in _LISTENERS:
        return
    listener = _Listener()
    await conn.create_function("aura_expire_vectors", 1, listener)
    for table, owner in (
        ("facts", "{row}.guild_id"),
        ("fact_variants", "(SELECT guild_id FROM facts WHERE id = {row}.fact_id)"),
    ):
        for event, rows in (
            ("INSERT", ("NEW",)),
            ("DELETE", ("OLD",)),
            ("UPDATE", ("OLD", "NEW")),
        ):
            body = " ".join(f"SELECT aura_expire_vectors({owner.format(row=row)});" for row in rows)
            await conn.execute(
                f"CREATE TEMP TRIGGER IF NOT EXISTS aura_vectors_{table}_{event} "
                f"AFTER {event} ON main.{table} BEGIN {body} END"
            )
    _LISTENERS[conn] = listener


async def external_version(conn: aiosqlite.Connection) -> int:
    """Read the other-writer generation while the caller owns the connection lock."""
    [row] = await conn.execute_fetchall("PRAGMA main.data_version")
    return int(row[0])


async def active_variant_vectors(
    conn: aiosqlite.Connection, guild_id: int
) -> Iterable[tuple[int, bytes]]:
    """Read only the active variant vectors. No paraphrases or model hydration."""
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(
            "SELECT fv.fact_id, fv.embedding FROM facts f "
            "JOIN fact_variants fv ON f.id = fv.fact_id "
            # The index groups by fact and keeps the best score. Global
            # variant order would force SQLite to sort all embedding blobs.
            "WHERE f.guild_id = ? AND f.status = 'active'",
            (guild_id,),
        )
    return ((row[0], row[1]) for row in rows)
