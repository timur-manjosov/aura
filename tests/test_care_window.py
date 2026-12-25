"""Bound care reads without losing changes outside the ranked window."""

from __future__ import annotations

import asyncio
import threading
from datetime import timedelta
from unittest.mock import patch

import aiosqlite
import numpy as np
import pytest

from lyvure.care import scan
from lyvure.db import care
from lyvure.db.connection import connection_lock
from lyvure.db.repository import create_fact, get_active_facts
from tests.db_observers import fact_reads
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.test_care_scan import CANCELLED, GUILD, MOVED, NOW, _judge_by_text, _settings
from tests.test_vector_cache import _fact

_WINDOW = 10
_TOTAL = 43


async def _seed(db: aiosqlite.Connection) -> list[tuple[int, str]]:
    return [(f.id, f.content) for f in [await _fact(db, GUILD) for _ in range(_TOTAL)]]


async def test_scan_bounds_hydration_but_tracks_the_complete_revision(store: LocalStore) -> None:
    async with store.open() as db:
        rows = await _seed(db)
        settings = _settings(care_max_facts=_WINDOW)
        with fact_reads() as reads:
            [report] = await scan.sweep_once(
                db, settings=settings, plan_gate=None, now=NOW, judge=_judge_by_text({}, [])
            )
        assert report.facts_scanned == _WINDOW
        state = await care.read_scan_state(db, guild_id=GUILD)
        assert state and state.max_fact_id == rows[-1][0]
        assert state.facts_digest == care.facts_digest(rows)
        expected = [i for i, _ in rows[-_WINDOW:]]
        assert sorted(fact_id for fact_id, _ in reads) == expected
        assert [f.id for f in await get_active_facts(db, GUILD, newest=_WINDOW)] == expected
        with pytest.raises(ValueError):
            await get_active_facts(db, GUILD, newest=0)
        assert all(worker != threading.get_ident() for _, worker in reads)


@pytest.mark.parametrize("outside", [False, True])
async def test_daily_sweep_skips_unchanged_bodies_and_revisits_the_oldest_edit(
    store: LocalStore, outside: bool
) -> None:
    async with store.open() as db, store.open() as other:
        rows = await _seed(db)
        settings = _settings(care_max_facts=_WINDOW)
        statements: list[str] = []
        await db.set_trace_callback(statements.append)

        async def sweep(offset: int = 0) -> list[scan.ScanReport]:
            return await scan.sweep_once(
                db,
                settings=settings,
                plan_gate=None,
                now=NOW + timedelta(days=offset),
                judge=_judge_by_text({}, []),
            )

        assert len(await sweep()) == 1
        statements.clear()
        assert await sweep() == []
        assert not [s for s in statements if "content" in s.lower() or "embedding" in s.lower()]
        first = rows[0][0]
        writer = other if outside else db
        await writer.execute("UPDATE facts SET content='Revised' WHERE id=?", (first,))
        await writer.commit()
        assert len(await sweep()) == 1
        state = await care.read_scan_state(db, guild_id=GUILD)
        assert state and state.facts_digest == care.facts_digest([(first, "Revised"), *rows[1:]])
        assert not await sweep()
        assert len(await sweep(1)) == 1


async def test_checked_revision_never_suppresses_failure_retry_or_an_evicted_guild(
    store: LocalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scan, "_MAX_SWEEP_HINTS", 1)
    async with store.open() as db:
        await _fact(db, GUILD)
        await _fact(db, GUILD + 1)

        async def sweep(offset: timedelta) -> list[int]:
            result = await scan.sweep_once(
                db,
                settings=_settings(),
                plan_gate=None,
                now=NOW + offset,
                judge=_judge_by_text({}, []),
            )
            assert len(scan._CHECKED[db]) <= 1
            return [r.guild_id for r in result]

        assert await sweep(timedelta()) == [GUILD, GUILD + 1]
        state = await care.read_scan_state(db, guild_id=GUILD)
        assert state
        await care.write_scan_state(
            db,
            guild_id=GUILD,
            state=state.model_copy(update={"outcome": care.ScanOutcome.JUDGE_FAILED}),
        )
        assert not await sweep(scan.FAILED_SCAN_RETRY - timedelta(seconds=1))
        assert await sweep(scan.FAILED_SCAN_RETRY) == [GUILD]
        await _fact(db, GUILD + 1)
        assert await sweep(scan.FAILED_SCAN_RETRY) == [GUILD + 1]


async def test_withdrawal_after_fingerprint_cannot_certify_a_changed_window(
    store: LocalStore,
) -> None:
    from lyvure.db.deletion import forget_fact

    async with store.open() as db:
        old = await _fact(db, GUILD)
        kept = await _fact(db, GUILD)

        async def withdraw(conn: aiosqlite.Connection, *, guild_id: int) -> tuple[int, str]:
            snapshot = await care.active_fingerprint(conn, guild_id=guild_id)
            await forget_fact(conn, guild_id=guild_id, fact_id=old.id)
            return snapshot

        async def sweep() -> list[scan.ScanReport]:
            return await scan.sweep_once(
                db, settings=_settings(), plan_gate=None, now=NOW, judge=_judge_by_text({}, [])
            )

        with patch.object(scan, "active_fingerprint", withdraw):
            await sweep()
        assert await care.read_scan_state(db, guild_id=GUILD) is None
        [report] = await sweep()
        assert report.facts_scanned == 1
        state = await care.read_scan_state(db, guild_id=GUILD)
        assert state and state.facts_digest == care.facts_digest([(kept.id, kept.content)])


_RANK_LIMIT = 2
_TIMEOUT = 10


async def _review(
    db: aiosqlite.Connection, guild_id: int, judge: scan.Judge | None = None
) -> scan.ScanReport:
    return await scan.scan_guild(
        db,
        guild_id=guild_id,
        settings=_settings(),
        plan_gate=None,
        now=NOW,
        judge=judge if judge is not None else _judge_by_text({}, []),
    )


async def test_concurrent_scans_wait_before_reading_any_archive(store: LocalStore) -> None:
    """Bound pressure on the writer before hydration, including the empty-guild path."""

    async with store.open() as db:
        gateway = connection_lock(db)
        launched = asyncio.Event()
        size = 20

        async def submit(index: int) -> scan.ScanReport:
            if index == size - 1:
                launched.set()
            return await _review(db, GUILD + index)

        async with asyncio.timeout(_TIMEOUT), asyncio.TaskGroup() as group:
            async with gateway:
                with patch.object(gateway, "acquire", wraps=gateway.acquire) as queued:
                    tasks = [group.create_task(submit(i)) for i in range(size)]
                    await launched.wait()
                    # All have reached their first suspension. The writer is still held.
                    waiting = queued.await_count
        assert 0 < waiting <= _RANK_LIMIT
        assert [t.result().guild_id for t in tasks] == list(range(GUILD, GUILD + size))
        assert not any(t.result().facts_scanned for t in tasks)


async def test_abandoned_scans_do_not_oversubscribe_native_work(store: LocalStore) -> None:
    """The thread owns its permit after submission, even when its caller goes away."""
    from typing import Any

    release = threading.Event()
    started: asyncio.Queue[None] = asyncio.Queue()
    next_reader = asyncio.Event()
    loop = asyncio.get_running_loop()
    analyse = scan._analyse

    def hold(*args: Any, **kwargs: Any) -> scan._Analysis:
        loop.call_soon_threadsafe(started.put_nowait, None)
        assert release.wait(_TIMEOUT)
        return analyse(*args, **kwargs)

    async with store.open() as db:
        for index in range(_RANK_LIMIT + 1):
            await _fact(db, GUILD + index)

        async def submit(index: int) -> scan.ScanReport:
            if index == _RANK_LIMIT:
                next_reader.set()
            return await _review(db, GUILD + index)

        gateway = connection_lock(db)
        async with asyncio.timeout(_TIMEOUT), asyncio.TaskGroup() as group:
            with patch.object(scan, "_analyse", hold):
                try:
                    scans = [group.create_task(submit(i)) for i in range(_RANK_LIMIT)]
                    for _ in scans:
                        await started.get()
                    for task in scans:
                        task.cancel()
                    await asyncio.gather(*scans, return_exceptions=True)
                    assert all(task.cancelled() for task in scans)
                    async with gateway:
                        with patch.object(gateway, "acquire", wraps=gateway.acquire) as queued:
                            remaining = group.create_task(submit(_RANK_LIMIT))
                            await next_reader.wait()
                            waiting = queued.await_count
                finally:
                    release.set()
        assert waiting == 0
        assert remaining.result().facts_scanned == 1
        for index in range(_RANK_LIMIT):
            assert await care.read_scan_state(db, guild_id=GUILD + index) is None


async def test_slow_judges_do_not_block_later_rankings(store: LocalStore) -> None:
    """Release CPU capacity before any external wait."""

    ready: asyncio.Queue[None] = asyncio.Queue()
    release = asyncio.Event()

    async def hold(**_: str) -> None:
        ready.put_nowait(None)
        await release.wait()

    async with store.open() as db:
        for index in range(_RANK_LIMIT):
            guild_id = GUILD + index
            for number, content in enumerate((CANCELLED, MOVED)):
                await create_fact(
                    db,
                    guild_id=guild_id,
                    channel_id=guild_id,
                    message_id=number + 1,
                    content=content,
                    embedding=np.ones(2, dtype=np.float32).tobytes(),
                )
        later = GUILD + _RANK_LIMIT
        await _fact(db, later)
        async with asyncio.timeout(_TIMEOUT), asyncio.TaskGroup() as group:
            try:
                for index in range(_RANK_LIMIT):
                    group.create_task(_review(db, GUILD + index, hold))
                for _ in range(_RANK_LIMIT):
                    await ready.get()
                result = await _review(db, later)
                assert result.facts_scanned == 1
            finally:
                release.set()
