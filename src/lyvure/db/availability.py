"""A small reversible write probe with no persistent changes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Final

import aiosqlite

from lyvure.db.connection import connection_lock, idle_rows_locked
from lyvure.db.encryption import DatabaseOpenError

_LOCK_SECONDS: Final = 0.25
_BUSY_MS: Final = 50


@asynccontextmanager
async def briefly(lock: asyncio.Lock) -> AsyncIterator[None]:
    """Bound queuing without cancelling the cleanup of an acquired lock."""
    async with asyncio.timeout(_LOCK_SECONDS):
        await lock.acquire()
    try:
        yield
    finally:
        lock.release()


@asynccontextmanager
async def write_probe(conn: aiosqlite.Connection) -> AsyncIterator[None]:
    """Take a writer reservation, release it and restore connection policy.

    Notes
    -----
    A read alone passes against a WAL database with a stuck writer. A
    probe must never commit, roll back someone else's work or leave a
    short busy timeout on the shared connection.
    """
    async with briefly(connection_lock(conn)):
        mode = await idle_rows_locked(conn, "PRAGMA query_only")
        if not mode or mode[0][0]:
            raise DatabaseOpenError("No idle writable connection.")
        [(timeout,)] = await conn.execute_fetchall("PRAGMA busy_timeout")
        try:
            await conn.execute(f"PRAGMA busy_timeout={_BUSY_MS}")
            await conn.execute("BEGIN IMMEDIATE")
            yield
        finally:
            try:
                await conn.rollback()
            finally:
                await conn.execute(f"PRAGMA busy_timeout={int(timeout)}")
