"""Short-lived observation scopes for the offline database drivers."""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import patch

import aiosqlite

from lyvure.db.models import Fact


@asynccontextmanager
async def trace_sql(db: aiosqlite.Connection, record: Callable[[str], None]) -> AsyncIterator[None]:
    """Record statements until the measured operation finishes.

    Notes
    -----
    Both drivers take None to disable the hook, which aiosqlite omits from its annotations.
    """
    await db.set_trace_callback(record)
    try:
        yield
    finally:
        await db.set_trace_callback(None)  # type: ignore[arg-type]


@asynccontextmanager
async def watch_progress(
    db: aiosqlite.Connection, tick: Callable[[], int | None], steps: int
) -> AsyncIterator[None]:
    """Count work in VM steps within a single test scope.

    Notes
    -----
    Removing the handler with None is supported by both drivers despite the wrapper type.
    """
    await db.set_progress_handler(tick, steps)
    try:
        yield
    finally:
        await db.set_progress_handler(None, 0)  # type: ignore[arg-type]


@contextmanager
def fact_reads() -> Iterator[list[tuple[int, int]]]:
    """Record each validated fact ID and the thread that decoded it.

    Notes
    -----
    Wrap the real constructor so that invalid rows still fail during the measurement.
    """
    seen: list[tuple[int, int]] = []
    validate: Callable[..., None] = Fact.__init__

    def observe(self: Fact, **kwargs: object) -> None:
        validate(self, **kwargs)
        seen.append((self.id, threading.get_ident()))

    with patch.object(Fact, "__init__", observe):
        yield seen
