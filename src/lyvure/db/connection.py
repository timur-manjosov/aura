"""Invariants shared by every module that writes to Lyvure's SQLite connection.

These live here, not in lyvure.db.repository, because they are properties of
*how this project uses one aiosqlite connection* rather than properties of
the knowledge model. Keeping them separate lets a non-knowledge-model writer
(Phase 2's proactive_signals diagnostics) honour the same transaction rules
without importing the fact repository at all.

All operations against a given aiosqlite.Connection are serialized through a
lock scoped to that connection (see connection_lock). This isn't about SQLite
throughput (aiosqlite already funnels every statement through one worker
thread) -- it's about transaction integrity. A bare aiosqlite.Connection has
exactly one transaction at a time; without this lock, two concurrently-running
multi-statement operations (e.g. two supersede_fact calls) interleave their
statements into what SQLite sees as a *single* transaction, so one call's
rollback can silently discard the other call's already-committed work.
Serializing every operation's DB work behind one lock is the simplest correct
fix at the data volume this project targets.

The lock is deliberately *per-connection*, not a single module-level
asyncio.Lock. asyncio's lock only binds to a specific event loop lazily, the
first time it's actually contended -- a module-level lock that's never
contended (e.g. in a test that never runs two ops concurrently) will happily
survive being reused from a later, different event loop, but the moment it
*is* contended under one loop, it permanently binds to that loop and raises
RuntimeError if a different loop ever contends it again. In production
there's exactly one connection and one long-lived event loop for the
process's whole life, so this never surfaces -- but a test suite naturally
creates a fresh event loop per test, so a shared module-level lock would
break the second test that exercises real contention. Keying the lock by
connection identity means each connection (and, in tests, each fresh
in-memory database) gets its own lock tied to whichever loop actually uses it.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import Any, Literal, cast
from weakref import WeakKeyDictionary

import aiosqlite


class OperationLock(asyncio.Lock):
    """Stop ordinary access to a store whose deletion replay failed.

    Notes
    -----
    A replay spans several transactions. Park other users between those
    transactions without holding the lock needed by the replay task.
    Recheck admission after each acquisition, including existing waiters.
    Normal operation adds no extra wait or database round trip.
    """

    def __init__(self) -> None:
        super().__init__()
        self.pending_replay = False
        self._owner: asyncio.Task[object] | None = None
        self._settled = asyncio.Event()

    async def acquire(self) -> Literal[True]:
        await super().acquire()
        while self._owner is not None and asyncio.current_task() is not self._owner:
            self.release()
            await self._settled.wait()
            await super().acquire()
        if self.pending_replay and asyncio.current_task() is not self._owner:
            self.release()
            raise RuntimeError("Storage unavailable until deletion replay succeeds.")
        return True

    @contextmanager
    def replay(self) -> Iterator[None]:
        """Run under the ledger operation lock. Only full success permits reads."""
        if self._owner is not None:
            raise RuntimeError("Deletion replay is already in progress.")
        self._owner = asyncio.current_task()
        self._settled.clear()
        try:
            yield
        except BaseException:
            self.pending_replay = True
            raise
        else:
            self.pending_replay = False
        finally:
            self._owner = None
            self._settled.set()


_connection_locks: WeakKeyDictionary[aiosqlite.Connection, OperationLock] = WeakKeyDictionary()


def connection_lock(conn: aiosqlite.Connection) -> OperationLock:
    """Return this connection's operation-serialization lock, creating it on first use.

    Parameters
    ----------
    conn
        The connection whose lock to return. Identity, not equality, keys the
        table.

    Returns
    -------
    asyncio.Lock
        The same lock for the same connection, for the connection's lifetime.
        Entries are held weakly, so a closed connection's lock is collected
        with it.

    Notes
    -----
    Every coroutine that issues statements against a shared connection must
    hold this lock for the whole of its logical operation -- not just its
    writes, and not just its multi-statement operations. A single unguarded
    ``INSERT`` + ``commit()`` is enough to end another coroutine's in-flight
    transaction early, because SQLite has no notion of which caller a
    ``COMMIT`` belongs to. See this module's docstring for the full reasoning.

    Not itself thread-safe, and does not need to be: it is only ever called
    from the single event loop that owns the connection.
    """
    lock = _connection_locks.get(conn)
    if lock is None:
        lock = OperationLock()
        _connection_locks[conn] = lock
    return lock


def on_worker_locked[T](
    conn: aiosqlite.Connection, operation: Callable[[sqlite3.Connection], T]
) -> Coroutine[object, object, T]:
    """Schedule an operation on the connection's own thread under its lock.

    Notes
    -----
    Even reading in_transaction can wait on a native mutex while a trigger
    needs Python. Never do that on the event loop. Keep the driver's worker
    interface here. Materialize results on the worker, never return cursors.
    """
    if not connection_lock(conn).locked():
        raise RuntimeError("The operation lock must cover a worker request.")

    def perform() -> T:
        nonlocal operation
        try:
            return operation(conn._conn)
        finally:
            # aiosqlite holds the last callable until the next queue read.
            del operation

    dispatch = cast(Callable[[Callable[[], T]], Coroutine[object, object, T]], conn._execute)
    return dispatch(perform)


async def idle_rows_locked(
    conn: aiosqlite.Connection, sql: str, parameters: tuple[int | None, ...] = ()
) -> list[tuple[Any, ...]]:
    """Withhold uncommitted reads from probes, delivery and reusable indexes.

    Notes
    -----
    Test the transaction and execute the bounded query in one worker request.
    All callers treat an empty result as unavailable.
    """

    def read(db: sqlite3.Connection) -> list[tuple[Any, ...]]:
        return [] if db.in_transaction else db.execute(sql, parameters).fetchall()

    return await on_worker_locked(conn, read)


@asynccontextmanager
async def write_transaction(
    conn: aiosqlite.Connection, *, immediate: bool = False
) -> AsyncIterator[None]:
    """Own an idle connection through the write and its commit or rollback.

    Parameters
    ----------
    conn
        One bot connection. Do not nest or commit inside the block.
    immediate
        Exclude independent writers before a read used to decide a write.
        For a guarded first write SQLite already serializes that decision.

    Notes
    -----
    Keep the lock through cleanup. A cancelled statement can still be in
    the worker queue. Always queue rollback on failure, including failures
    during BEGIN or COMMIT. Never await external services in this block.
    """
    async with connection_lock(conn):
        async with staged_transaction_locked(conn, lambda _: None, immediate=immediate):
            yield


@asynccontextmanager
async def staged_transaction_locked[T](
    conn: aiosqlite.Connection,
    stage: Callable[[sqlite3.Connection], T],
    *,
    immediate: bool,
    dry_run: bool = False,
) -> AsyncIterator[T]:
    """Run the first unit of work on the driver, then allow local checks.

    Notes
    -----
    The caller holds the lock through publication. A successful dry run
    always rolls back. Its deferred mode supports read-only count queries.
    A failed admission must leave another owner's transaction untouched.
    """
    owned = False

    def begin(db: sqlite3.Connection) -> T:
        nonlocal owned
        if db.in_transaction:
            raise RuntimeError("A write requires an idle connection")
        owned = True
        if immediate:
            db.execute("BEGIN IMMEDIATE")
        elif dry_run or db.isolation_level is None:
            db.execute("BEGIN")
        return stage(db)

    try:
        # Join a queued BEGIN before deciding whose work we may roll back.
        result = await write_through(on_worker_locked(conn, begin))
        yield result
        if not dry_run:
            await conn.commit()
    except BaseException:
        if owned:
            await write_through(conn.rollback())
        raise
    else:
        if dry_run:
            await write_through(conn.rollback())


async def write_on_worker_locked[T](
    conn: aiosqlite.Connection, write: Callable[[sqlite3.Connection], T]
) -> T:
    """Commit a short synchronous operation on the connection's own thread.

    Notes
    -----
    The caller holds the operation lock through admission and cancellation.
    Group a conditional write with its commit to avoid per-statement handoffs.
    """

    return await write_through(_commit_locked(conn, write))


async def settle_delivery(
    conn: aiosqlite.Connection, sql: str, parameters: tuple[str | int, ...]
) -> None:
    """Finish an already known delivery result, including the lock wait.

    Notes
    -----
    Only use a single conditional receipt update or release. Late replies
    cannot revise settled outcomes. Cancellation during shutdown must not
    turn a known result back into an uncertain one. No network I/O here.
    """

    def settle(db: sqlite3.Connection) -> None:
        db.execute(sql, parameters)

    async def record() -> None:
        async with connection_lock(conn):
            await _commit_locked(conn, settle)

    await write_through(record())


def _commit_locked[T](
    conn: aiosqlite.Connection, write: Callable[[sqlite3.Connection], T]
) -> Coroutine[object, object, T]:
    """Build one worker transaction. The caller shields its full lifetime."""

    def perform(db: sqlite3.Connection) -> T:
        if db.in_transaction:
            raise RuntimeError("A write requires an idle connection")
        try:
            db.execute("BEGIN IMMEDIATE")
            result = write(db)
            db.commit()
            return result
        except BaseException:
            db.rollback()
            raise

    return on_worker_locked(conn, perform)


async def write_through[T](operation: Coroutine[object, object, T]) -> T:
    """Finish a database write and its in-memory publication together.

    Notes
    -----
    A cancellation can arrive after the SQLite worker committed but before
    its caller sees the result. Keep a strong reference and join the local
    operation before propagating even repeated cancellation. The operation
    owns its lock, or is the rollback of an already locked transaction.
    Never wait for an external service here.
    """
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        task.result()  # Surface a failed write even if its caller was cancelled.
        raise


def utc_iso(moment: datetime) -> str:
    """Format a moment as a fixed-width UTC ISO-8601 string.

    Parameters
    ----------
    moment
        A timezone-aware instant, in any offset.

    Returns
    -------
    str
        `YYYY-MM-DDTHH:MM:SS.ffffff+00:00`, always exactly 6 fractional
        digits, so that lexicographic ordering of these strings matches
        chronological order.

    Raises
    ------
    ValueError
        If `moment` is naive.

    Notes
    -----
    datetime.isoformat() omits the microsecond field entirely when it's
    zero, which makes plain lexicographic string comparison of timestamps
    unreliable. strftime's %f is always zero-padded to 6 digits, so these
    strings sort correctly as text -- relied on by the periodic digest in a
    later phase, by proactive_signals' newest-first ordering, by the
    proactive cooldown's timestamp comparison (lyvure.db.proactive_state,
    which compares these as strings in SQL rather than parsing them), and
    handy for `sqlite3 data/lyvure.db "select * from facts order by
    created_at"` in the meantime.

    Converts to UTC rather than trusting the offset it was handed, so a
    moment expressed in any timezone still sorts against every other
    timestamp in the database. A naive datetime is rejected instead of being
    assumed to be UTC: on a host set to a non-UTC zone that assumption is
    silently wrong by whole hours, which for the cooldown means expiring it
    early.
    """
    if moment.tzinfo is None:
        raise ValueError(f"utc_iso requires a timezone-aware datetime, got {moment!r}")
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def utc_day(moment: datetime) -> str:
    """Return the UTC calendar day a timezone-aware moment falls in.

    Parameters
    ----------
    moment
        A timezone-aware instant, in any offset.

    Returns
    -------
    str
        `YYYY-MM-DD`, the UTC day. This is the key every daily spend ledger
        groups by, so two moments share a budget exactly when this matches.

    Raises
    ------
    ValueError
        If `moment` is naive.

    Notes
    -----
    Converts to UTC first rather than reading the date off whatever offset it
    arrived with: a moment written as 01:30+05:30 is still the previous UTC
    day, and taking .date() without converting would file it under the wrong
    day and hand a guild a second daily budget.

    Rejects a naive datetime instead of assuming UTC, because that assumption
    is wrong exactly when it matters -- datetime.now() on a host set to
    Europe/Berlin is two hours ahead of UTC in summer, which would move the
    reset boundary and, for two hours a day, file rows under tomorrow.

    Lives here beside utc_iso rather than in the module that first needed it
    (lyvure.db.proactive_state), because both daily spend ledgers key on it now
    -- the proactive one and the extraction one -- and a day boundary defined
    twice is a day boundary that can disagree with itself. The full reasoning
    for why the boundary is UTC at all, rather than any local zone, is in
    lyvure.db.proactive_state's module docstring, where the trade-off it makes
    is felt.
    """
    if moment.tzinfo is None:
        raise ValueError(f"utc_day requires a timezone-aware datetime, got {moment!r}")
    return moment.astimezone(UTC).strftime("%Y-%m-%d")


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime.

    Returns
    -------
    datetime
        Now, in UTC, always timezone-aware -- so it satisfies `utc_iso` and
        `utc_day` by construction.

    Notes
    -----
    The one clock read for the whole application, so a caller that needs both
    a timestamp and something derived from it (the proactive cap's day key,
    for instance) can take one reading and pass it down rather than reading
    the clock twice and straddling a boundary between the two.
    """
    return datetime.now(UTC)


def utc_now_iso() -> str:
    """Return the current UTC time as a fixed-width ISO-8601 string.

    Returns
    -------
    str
        `utc_iso(utc_now())`; see `utc_iso` for the format and why it is
        fixed-width.

    Notes
    -----
    For a caller that needs only the string. Anything that also needs the
    moment itself should call `utc_now` once and format it, rather than
    reading the clock twice.
    """
    return utc_iso(utc_now())
