"""Bound care reads without losing changes outside the ranked window."""

from __future__ import annotations

import threading
from datetime import timedelta
from unittest.mock import patch

import aiosqlite
import pytest

from aura.care import scan
from aura.db import care
from aura.db.models import Fact
from aura.db.repository import get_active_facts
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.test_care_scan import GUILD, NOW, _judge_by_text, _settings
from tests.test_vector_cache import _fact

_WINDOW = 10
_TOTAL = 43


async def _seed(db: aiosqlite.Connection) -> list[tuple[int, str]]:
    return [(f.id, f.content) for f in [await _fact(db, GUILD) for _ in range(_TOTAL)]]


async def test_scan_bounds_hydration_but_tracks_the_complete_revision(store: LocalStore) -> None:
    async with store.open() as db:
        rows = await _seed(db)
        decoded: list[int] = []
        threads: list[int] = []
        validate = Fact.__init__

        def observe(self: Fact, **kw: object) -> None:
            validate(self, **kw)
            decoded.append(self.id)
            threads.append(threading.get_ident())

        settings = _settings(care_max_facts=_WINDOW)
        with patch.object(Fact, "__init__", observe):
            [report] = await scan.sweep_once(
                db, settings=settings, plan_gate=None, now=NOW, judge=_judge_by_text({}, [])
            )
        assert report.facts_scanned == _WINDOW
        state = await care.read_scan_state(db, guild_id=GUILD)
        assert state and state.max_fact_id == rows[-1][0]
        assert state.facts_digest == care.facts_digest(rows)
        expected = [i for i, _ in rows[-_WINDOW:]]
        assert sorted(decoded) == expected
        assert [f.id for f in await get_active_facts(db, GUILD, newest=_WINDOW)] == expected
        with pytest.raises(ValueError):
            await get_active_facts(db, GUILD, newest=0)
        assert threading.get_ident() not in threads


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
    from aura.db.deletion import forget_fact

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
