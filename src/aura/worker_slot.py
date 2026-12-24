"""Bound submissions to the shared executor without tying up its workers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import copy_context
from typing import Protocol


class Submit(Protocol):
    """Run a local operation once, preserving its result type."""

    async def __call__[T](self, call: Callable[[], T], /) -> T: ...


@asynccontextmanager
async def worker_slot(limit: asyncio.BoundedSemaphore) -> AsyncIterator[Submit]:
    """Admit preparation before it allocates a large input for a worker.

    Notes
    -----
    Until submission the caller owns the permit. After submission only
    completion can return it. Cancelling an await cannot stop native work.
    No executor thread waits for admission, and later I/O holds no slot.
    """
    await limit.acquire()
    held = True

    async def submit[T](call: Callable[[], T], /) -> T:
        nonlocal held
        if not held:
            raise RuntimeError("The worker slot is no longer available")

        def release(done: asyncio.Future[T]) -> None:
            limit.release()
            if not done.cancelled():
                done.exception()  # Observe failures even after caller cancellation.

        job = asyncio.get_running_loop().run_in_executor(None, copy_context().run, call)
        held = False
        job.add_done_callback(release)
        return await asyncio.shield(job)

    try:
        yield submit
    finally:
        if held:
            held = False
            limit.release()
