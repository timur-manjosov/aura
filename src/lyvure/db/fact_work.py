"""Lifetime of optional variant jobs, keyed by connection and canonical fact."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Final
from weakref import WeakKeyDictionary, WeakSet

import aiosqlite

from lyvure.operations import Incident, alarms_for

# Bound simultaneous provider waits and the content retained in their frames.
# A committed fact remains directly searchable without optional variants.
MAX_JOBS: Final = 64
type Job = asyncio.Task[object]
_JOBS: Final[WeakKeyDictionary[aiosqlite.Connection, dict[int, Job]]] = WeakKeyDictionary()
_STOPPING: Final[WeakSet[aiosqlite.Connection]] = WeakSet()


def start(
    conn: aiosqlite.Connection, fact_id: int, make: Callable[[], Coroutine[object, object, object]]
) -> None:
    """Start at most one optional task per fact without an unbounded waiting list.

    Notes
    -----
    Admission, registration and release run on the connection's owning
    event loop. Construct a coroutine only after claiming capacity.
    """
    if conn in _STOPPING:
        return
    jobs = _JOBS.setdefault(conn, {})
    if fact_id in jobs:
        return
    if len(jobs) >= MAX_JOBS:
        alarms_for(conn).failed(Incident.VARIANTS)
        return
    alarms_for(conn).healthy(Incident.VARIANTS)

    def done(task: Job) -> None:
        if jobs.get(fact_id) is task:
            del jobs[fact_id]

    jobs[fact_id] = task = asyncio.create_task(make())
    task.add_done_callback(done)


async def detached_locked(conn: aiosqlite.Connection) -> tuple[Job, ...]:
    """Collect work to cancel only after the erasure transaction commits.

    Notes
    -----
    One bounded indexed read covers late author resolution and unlink as
    well as direct deletion. The job identities survive a concurrent finish.
    """
    jobs = _JOBS.get(conn)
    if not jobs:
        return ()
    snapshot = jobs.copy()
    placeholders = ",".join("?" for _ in snapshot)
    for (fact_id,) in await conn.execute_fetchall(
        f"SELECT id FROM facts WHERE id IN ({placeholders}) AND message_id>0 AND status='active'",
        tuple(snapshot),
    ):
        del snapshot[fact_id]
    return tuple(snapshot.values())


async def stop(conn: aiosqlite.Connection) -> None:
    """Drain optional operations before their SQLite worker stops."""
    _STOPPING.add(conn)
    tasks = tuple(_JOBS.get(conn, {}).values())
    for task in tasks:
        if not task.cancelling():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
