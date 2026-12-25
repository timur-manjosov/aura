"""Connection-local change notifications for retrieval and model-free summaries."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from threading import Lock
from typing import Final
from weakref import WeakKeyDictionary, WeakValueDictionary

import aiosqlite

from lyvure.db.connection import connection_lock, idle_rows_locked

_VERSION_QUERY: Final = "PRAGMA main.data_version"


class _Generation:
    """Identity token. Only an active selection holds a strong reference."""


class _Listener:
    """Notify readers without owning their lifetimes or the connection."""

    def __init__(self) -> None:
        self.invalidate: Callable[[int], None] | None = None
        self._summaries: WeakValueDictionary[int, _Generation] = WeakValueDictionary()
        self._mutex = Lock()

    def selection(self, guild_id: int) -> _Generation:
        """Share a generation only while at least one current reader exists."""
        with self._mutex:
            return self._summaries.setdefault(guild_id, _Generation())

    def expire_selection(self, guild_id: int) -> None:
        """Invalidate a ranking even when its old top rows are still active."""
        with self._mutex:
            self._summaries.pop(guild_id, None)

    def __call__(self, guild_id: int) -> None:
        self.expire_selection(guild_id)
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
    await conn.create_function("lyvure_expire_vectors", 1, listener)
    await conn.create_function("lyvure_expire_selection", 1, listener.expire_selection)
    for table, owner in (
        ("facts", "{row}.guild_id"),
        ("pending_facts", "{row}.guild_id"),
        ("fact_variants", "(SELECT guild_id FROM facts WHERE id = {row}.fact_id)"),
    ):
        for event, rows in (
            ("INSERT", ("NEW",)),
            ("DELETE", ("OLD",)),
            ("UPDATE", ("OLD", "NEW")),
        ):
            # Only confirmed candidates can supply a category. Recategorizing
            # one changes welcome priority without touching any embedding.
            function = "lyvure_expire_vectors"
            condition = ""
            if table == "pending_facts":
                function = "lyvure_expire_selection"
                condition = "WHEN " + " OR ".join(f"{row}.status='confirmed'" for row in rows)
            body = " ".join(f"SELECT {function}({owner.format(row=row)});" for row in rows)
            await conn.execute(
                f"CREATE TEMP TRIGGER IF NOT EXISTS lyvure_vectors_{table}_{event} "
                f"AFTER {event} ON main.{table} {condition} BEGIN {body} END"
            )
    _LISTENERS[conn] = listener


async def idle_version_locked(conn: aiosqlite.Connection) -> int | None:
    """Only idle connections can publish a reusable vector generation."""
    rows = await idle_rows_locked(conn, _VERSION_QUERY)
    return int(rows[0][0]) if rows else None


async def selection_version_locked(
    conn: aiosqlite.Connection, guild_id: int
) -> tuple[object, int] | None:
    """Identify a welcome ranking while the caller owns the connection lock.

    Notes
    -----
    Local writes expire just their own guild. Other connections may change
    any guild, so use SQLite's commit generation as an additional guard.
    Without local notifications do not reuse a selection across joins.
    """
    listener = _LISTENERS.get(conn)
    if listener is None:
        return None
    # Care also compares a selection inside its own write transaction.
    generation = listener.selection(guild_id)
    [row] = await conn.execute_fetchall(_VERSION_QUERY)
    return generation, int(row[0])


async def active_variant_vectors(
    conn: aiosqlite.Connection,
    guild_id: int,
    *,
    span: tuple[int, int] | None = None,
) -> Iterable[tuple[int, bytes]]:
    """Read active variant vectors for one guild, optionally one canonical page.

    Notes
    -----
    Seek into the guild/status index and then each fact's variants.
    A global sort of embedding blobs would defeat incremental retrieval.
    """
    query = (
        "SELECT fv.fact_id, fv.embedding FROM facts f "
        "CROSS JOIN fact_variants fv ON f.id = fv.fact_id "
        "WHERE f.guild_id = ? AND f.status = 'active'"
    )
    if span is not None:
        query += " AND f.id BETWEEN ? AND ?"
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(query, (guild_id, *(span or ())))
    return ((row[0], row[1]) for row in rows)
