"""Measure local storage and observer latency with disposable, synthetic data.

Usage
-----
python scripts/benchmark_operations.py

Notes
-----
Each pair starts fresh. Time an encrypted or plain paired snapshot with a
live writer, an uncached health probe, a deletion that invalidates both
search indexes, and retention. Record elapsed time and the maximum lateness
of a periodic timer per sample. No wall-clock observation is a pass criterion.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import statistics
import sys
import tempfile
from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Final

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import aiosqlite
from tests.offline_storage import LocalStore
from tests.privacy_data import (
    BEFORE,
    CHANNEL_A,
    EMBEDDING,
    GUILD_A,
    MEMBER,
    OTHER,
    REQUEST,
    snowflake,
)

from aura.db.connection import utc_day, utc_iso
from aura.db.deletion import (
    OPERATION_HISTORY_DAYS,
    MemberDeletionMode,
    RetentionPolicy,
    apply_retention,
)
from aura.db.recovery import backup_pair
from aura.logging_config import EventFilter
from aura.operations import Alarms, Incident
from aura.privacy.ledger import DeletionReason
from aura.privacy.requests import execute_member_deletion, reapply_ledger
from aura.readiness import Readiness
from aura.retrieval.index_cache import LexicalIndexCache
from aura.vector_index import active_index

_ROWS: Final = 2_000
_BURST: Final = 100
_SAMPLES: Final = 11
_TICK: Final = 0.001
_MS: Final = 1_000
_KEY_BYTES: Final = 32
_DIMENSION: Final = 384
_POLICY: Final = RetentionPolicy(
    proactive_signal_days=30, ask_member_id_days=30, onboarding_send_days=30
)
type Timing = tuple[float, float]


async def _time(action: Callable[[], Awaitable[object]]) -> Timing:
    """Return elapsed time and worst timer lag, excluding the final timer wait."""
    loop = asyncio.get_running_loop()
    stopped = asyncio.Event()
    measuring = True
    lag = 0.0

    def tick(due: float) -> None:
        nonlocal lag
        now = loop.time()
        lag = max(lag, now - due)
        if measuring:
            loop.call_at(now + _TICK, tick, now + _TICK)
        else:
            stopped.set()

    start = loop.time()
    loop.call_at(start + _TICK, tick, start + _TICK)
    try:
        await action()
        elapsed = loop.time() - start
    finally:
        measuring = False
        await stopped.wait()
    return elapsed * _MS, lag * _MS


async def _seed(db: aiosqlite.Connection) -> None:
    old = BEFORE - timedelta(days=OPERATION_HISTORY_DAYS)
    await db.executemany(
        "INSERT INTO facts(guild_id,channel_id,message_id,content,embedding,status,created_at,source_author_id) "
        "VALUES(?,?,?,?,?,'active',?,?)",
        (
            (
                GUILD_A,
                CHANNEL_A,
                snowflake(BEFORE),
                f"Rule {i}",
                EMBEDDING,
                utc_iso(BEFORE),
                OTHER if i % 2 else MEMBER,
            )
            for i in range(_ROWS)
        ),
    )
    await db.executemany(
        "INSERT INTO ask_calls(guild_id,user_id,created_at,call_day) VALUES(?,?,?,?)",
        [(GUILD_A, OTHER, utc_iso(old), utc_day(old))] * _ROWS,
    )
    await db.commit()


async def _events() -> None:
    """Time one burst of warning classification and repeated incident checks."""
    events = EventFilter(monotonic=lambda: 0.0)
    alarms = Alarms(monotonic=lambda: 0.0)
    admitted = 0
    for _ in range(_BURST):
        record = logging.LogRecord("discord.http", logging.WARNING, __file__, 1, "sample", (), None)
        admitted += events.filter(record)
        alarms.failed(Incident.INTERNAL)
    assert admitted == 1
    alarms.healthy(Incident.INTERNAL)


async def _sample(store: LocalStore) -> dict[str, Timing]:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await _seed(db)
        ready = Readiness(db, ledger, gateway=lambda: True, workers=lambda: True, ttl=0)
        cache = LexicalIndexCache()
        index = await active_index(db, GUILD_A, _DIMENSION)
        await asyncio.to_thread(cache.index_for, GUILD_A, index.texts)
        assert cache.statistics().guilds == 1

        async def copy() -> None:
            head = await asyncio.to_thread(
                backup_pair, store.main, store.journal, store.directory / "backup", store.key
            )
            assert head.sequence == 0

        async def probe() -> None:
            assert await ready.check()

        async def remove() -> None:
            await execute_member_deletion(
                db,
                ledger,
                user_id=MEMBER,
                guild_id=GUILD_A,
                mode=MemberDeletionMode.DELETE_FACTS,
                reason=DeletionReason.MEMBER_REQUEST,
                now=REQUEST,
            )

        async def retain() -> None:
            result = await apply_retention(db, now=REQUEST, policy=_POLICY)
            assert result.rows["ask_calls"] == _ROWS

        timings = {
            "backup_pair": await _time(copy),
            "readiness": await _time(probe),
            "member_erasure": await _time(remove),
            "retention": await _time(retain),
            "warning_burst": await _time(_events),
        }
        await ready.close()
        assert cache.statistics().guilds == 0
        assert len((await active_index(db, GUILD_A, _DIMENSION)).facts) == _ROWS // 2
        return timings


async def main() -> None:
    """Emit aggregate milliseconds only. Each storage engine gets one warm-up."""
    logging.disable(logging.CRITICAL)
    for encrypted in (False, True):
        results: dict[str, list[Timing]] = defaultdict(list)
        for i in range(_SAMPLES + 1):
            with tempfile.TemporaryDirectory() as work:
                store = LocalStore(Path(work), secrets.token_hex(_KEY_BYTES) if encrypted else None)
                sample = await _sample(store)
                if i:
                    for key, timing in sample.items():
                        results[key].append(timing)
        for name, points in results.items():
            elapsed, lag = zip(*points, strict=True)
            print(
                json.dumps(
                    {
                        "driver": "sqlcipher" if encrypted else "sqlite",
                        "path": name,
                        "samples": len(points),
                        "facts": _ROWS,
                        "median_ms": round(statistics.median(elapsed), 3),
                        "median_max_lag_ms": round(statistics.median(lag), 3),
                        "max_lag_ms": round(max(lag), 3),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    asyncio.run(main())
