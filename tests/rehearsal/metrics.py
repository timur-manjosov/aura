"""Content-free counters for the standalone synthetic workload."""

from __future__ import annotations

import asyncio
import gc
import math
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from lyvure import vector_index
from lyvure.db.connection import connection_lock, utc_day
from lyvure.db.daily_volume import BY_GUILD, DAILY_COUNTS, Ledger
from lyvure.retrieval.hybrid import SHARED_INDEX_CACHE
from lyvure.retrieval.index_cache import DEFAULT_MAX_BYTES, DEFAULT_MAX_GUILDS
from tests.rehearsal.fleet import FLEET_SIZE, Fleet

_HEARTBEAT: Final = 0.005
_PER_MS: Final = 1000
_PERCENTILES: Final = (50, 95, 99)
_KIB_PER_MIB: Final = 1024


@dataclass
class Distribution:
    """Keep one bin per observed microsecond, at most one per sample."""

    bins: Counter[int] = field(default_factory=Counter)
    maximum: int = 0

    def add(self, seconds: float) -> None:
        micros = max(0, round(seconds * _PER_MS**2))
        self.maximum = max(self.maximum, micros)
        self.bins[micros] += 1

    def report(self) -> dict[str, int | float]:
        """Exact nearest-rank percentiles, including requests that take seconds."""
        size = self.bins.total()
        result: dict[str, int | float] = {"n": size}
        ranked = sorted(self.bins.items())
        for q in _PERCENTILES:
            wanted = math.ceil(size * q / 100)
            for value, weight in ranked:
                wanted -= weight
                if wanted <= 0:
                    result[f"p{q}"] = value / _PER_MS
                    break
        result["max"] = self.maximum / _PER_MS
        return result


@dataclass
class Watch:
    """Sample scheduling delays independently of operation completions."""

    lag: Distribution = field(default_factory=Distribution)
    collections: tuple[Distribution, ...] = field(
        default_factory=lambda: tuple(Distribution() for _ in gc.get_stats())
    )
    started: float = 0.0
    elapsed: float = 0.0

    def _gc(self, phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            self.started = time.perf_counter()
        elif self.started:
            self.collections[info["generation"]].add(time.perf_counter() - self.started)

    @contextmanager
    def track(self) -> Iterator[None]:
        """Measure elapsed wall time on the same monotonic clock as asyncio."""
        loop = asyncio.get_running_loop()
        start = loop.time()
        due = start + _HEARTBEAT
        timer: asyncio.TimerHandle

        def beat() -> None:
            nonlocal timer, due
            now = loop.time()
            self.lag.add(now - due)
            due = now + _HEARTBEAT
            timer = loop.call_at(due, beat)

        timer = loop.call_at(due, beat)
        gc.callbacks.append(self._gc)
        try:
            yield
        finally:
            gc.callbacks.remove(self._gc)
            timer.cancel()
            if loop.time() > due:
                self.lag.add(loop.time() - due)
            self.elapsed += loop.time() - start

    def report(self) -> dict[str, object]:
        """Include a second distribution accounting for missed heartbeats.

        Notes
        -----
        A timer blocked for 27 ms observes one late callback. Five more
        5 ms intervals passed before the loop resumed. Expand those delay
        bins only at reporting time to avoid perturbing the measurement.
        """
        interval = round(_HEARTBEAT * _PER_MS**2)
        scheduled = Distribution(maximum=self.lag.maximum)
        for delay, weight in self.lag.bins.items():
            for remaining in range(delay, -1, -interval):
                scheduled.bins[remaining] += weight
        return {
            "elapsed_seconds": round(self.elapsed, 3),
            "lag_ms": self.lag.report(),
            "scheduled_lag_ms": scheduled.report(),
            "missed_ticks": scheduled.bins.total() - self.lag.bins.total(),
            "gc_ms": [d.report() for d in self.collections],
        }


def census(*, include_frozen: bool = True) -> dict[str, int | float]:
    """Take a snapshot between waves. Keep resident memory distinct from peak RSS.

    Notes
    -----
    CPython walks the permanent generation under the GIL to count it.
    Only do that at startup and after closing the fleet.
    """
    result: dict[str, int | float] = {"tracked": len(gc.get_objects())}
    if include_frozen:
        result["frozen"] = gc.get_freeze_count()
    status = Path("/proc/self/status")
    if status.exists():
        labels = {"VmRSS": "rss_mib", "VmHWM": "peak_rss_mib"}
        for line in status.read_text().splitlines():
            field, _, value = line.partition(":")
            if field in labels:
                result[labels[field]] = round(int(value.split()[0]) / _KIB_PER_MIB, 2)
    return result


async def sizes(run: Fleet) -> dict[str, int | float]:
    """Read counters at a quiescent day boundary. Never count strings or IDs as metrics."""
    cache = vector_index._CACHES[run.db]
    result = await asyncio.to_thread(census, include_frozen=False)
    words = SHARED_INDEX_CACHE.statistics()
    result["lexical_guilds"] = words.guilds
    result["lexical_bytes"] = words.cached_bytes
    result["lexical_builds"] = words.builds
    result["lexical_hits"] = words.hits
    assert words.guilds <= DEFAULT_MAX_GUILDS
    assert 0 <= words.cached_bytes <= DEFAULT_MAX_BYTES
    result["cached_guilds"] = len(cache._entries)
    result["vector_bytes"] = cache._size
    assert len(cache._entries) <= vector_index._MAX_GUILDS
    assert 0 <= cache._size <= vector_index._MAX_BYTES
    async with connection_lock(run.db):
        [(pages, width, free)] = await run.db.execute_fetchall(
            """SELECT page_count, page_size, freelist_count FROM pragma_page_count,
               pragma_page_size, pragma_freelist_count"""
        )
        # SQLCipher can return the page size as decimal text.
        result["main_bytes"] = int(pages) * int(width)
        result["free_bytes"] = int(free) * int(width)
        for schema in ("main", "temp"):
            tables = await run.db.execute_fetchall(
                f"SELECT name FROM {schema}.sqlite_master WHERE type='table'"
            )
            for (name,) in tables:
                assert name.isidentifier()
                [(count,)] = await run.db.execute_fetchall(
                    f'SELECT COUNT(*) FROM {schema}."{name}"'
                )
                result[name if schema == "main" else f"temp.{name}"] = count
        assert not await run.db.execute_fetchall("PRAGMA foreign_key_check")
        # Compare the in-memory counters at each sample with an independent
        # scan of the real ledgers. A correct total can hide a wrong owner.
        if result["temp.charge_window"]:
            day = utc_day(run.now())
            [(materialized,)] = await run.db.execute_fetchall("SELECT day FROM charge_window")
            assert materialized == day
            expected: Counter[tuple[int, str]] = Counter()
            totals: Counter[str] = Counter()
            for guild, kind, n in await run.db.execute_fetchall(DAILY_COUNTS, {"day": day}):
                expected[guild, kind] += n
                totals[kind] += n
            assert {(g, k): n for g, k, n in await run.db.execute_fetchall(BY_GUILD)} == dict(
                expected
            )
            actual = {
                k: n
                for k, n in await run.db.execute_fetchall("SELECT purpose,units FROM charge_totals")
            }
            assert actual == {k.value: totals[k.value] for k in Ledger}
    assert result["temp.charge_window"] <= 1
    assert result["temp.charge_totals"] == len(Ledger)
    assert result["temp.charge_units"] <= FLEET_SIZE * len(Ledger)
    assert result["temp.capture_windows"] <= result["extraction_channel_config"]
    assert result["extraction_queue"] == result["temp.volatile_sources"] == 0
    return result
