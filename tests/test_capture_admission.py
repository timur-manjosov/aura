"""One capture decision covers channel policy, the bounded queue and volatile text."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import timedelta
from unittest.mock import patch

import aiosqlite
import pytest

from aura.billing.plan_gate import PlanGate
from aura.config import Settings
from aura.db.connection import utc_iso, write_transaction
from aura.db.extraction_channel_config import set_extraction_channels_locked, set_extraction_enabled
from aura.extraction.pipeline import handle_extraction_message
from tests.offline_storage import LocalStore
from tests.offline_storage import local_store as local_store
from tests.test_extraction_pipeline import CHANNEL_A, GUILD_A, NOW, _detector, _message
from tests.test_plans_capture_import_trial import _settings


async def _switch(
    db: aiosqlite.Connection, channel: int = CHANNEL_A, *, enabled: bool = True
) -> None:
    await set_extraction_enabled(
        db, guild_id=GUILD_A, channel_id=channel, enabled=enabled, updated_by_id=1
    )


def _limits() -> Settings:
    return _settings(
        extraction_model="openrouter/local/stub",
        plan_held_queue_days=1,
        plan_free_capture_daily_batches=1,
        extraction_batch_max_messages=1,
    )


async def _intake(
    db: aiosqlite.Connection,
    message: int,
    *,
    change: Callable[[], Awaitable[None]] | None = None,
    gate: PlanGate | None = None,
) -> None:
    detector = _detector()
    settings = _limits()

    async def score(_: str) -> float:
        if change:
            await change()
        return 1.0

    detector.question_likeness.side_effect = score
    await handle_extraction_message(
        _message(message_id=message),
        db=db,
        settings=settings,
        detector=detector,
        plan_gate=gate or PlanGate.from_settings(settings, records=[], clock=lambda: NOW),
    )
    detector.question_likeness.assert_awaited_once()


async def _assert_rows(db: aiosqlite.Connection, *expected: int) -> None:
    for table in ("extraction_queue", "volatile_sources"):
        rows = await db.execute_fetchall(f"SELECT message_id FROM {table} ORDER BY message_id")
        assert [row[0] for row in rows] == list(expected)


@pytest.mark.parametrize("change", ["disable", "toggle", "priority", "legacy", "trial"])
async def test_live_capture_rechecks_eligibility_after_scoring(
    store: LocalStore, change: str
) -> None:
    """A settings change during inference takes effect before storing anything."""
    async with store.open() as db:
        await _switch(db)
        clock = NOW
        gate = PlanGate.unenforced() if change == "legacy" else None
        if change == "trial":
            await _switch(db, 10)
            await _switch(db, 20)
            gate = PlanGate.from_settings(
                _limits(),
                records=[],
                trials={GUILD_A: NOW + timedelta(days=1)},
                clock=lambda: clock,
            )

        async def edit() -> None:
            nonlocal clock
            if change == "trial":
                clock += timedelta(days=1)
            elif change == "priority":
                await asyncio.gather(_switch(db, 10), _switch(db, 20))
            else:
                await _switch(db, enabled=False)
                if change == "toggle":
                    await _switch(db)

        await _intake(db, 42, change=edit, gate=gate)
        await _assert_rows(db)


async def test_trim_failure_rolls_back_both_working_sets(
    store: LocalStore, caplog: pytest.LogCaptureFixture
) -> None:
    """No checkpoint may expose more than a day of fair use after a failed trim."""
    with patch("aura.extraction.pipeline.utc_now", return_value=NOW):
        async with store.open() as db:
            await _switch(db)
            await _intake(db, 1)
            await _assert_rows(db, 1)
            await db.execute("""
                CREATE TEMP TRIGGER fail_trim BEFORE DELETE ON main.extraction_queue
                BEGIN SELECT RAISE(ABORT, 'trim interrupted'); END
            """)
            with caplog.at_level("ERROR"):
                await _intake(db, 2)
            assert any("Extraction intake failed" in row.message for row in caplog.records)
            assert not db.in_transaction
            await _assert_rows(db, 1)
            await db.execute("DROP TRIGGER fail_trim")
            await _intake(db, 2)
            await _assert_rows(db, 2)


async def test_one_commit_per_admission_and_stable_order_under_ties(store: LocalStore) -> None:
    async with store.open() as db:
        await _switch(db)
        events: list[str] = []
        await db.set_trace_callback(lambda sql: events.append(sql.split(" ", 1)[0].strip().upper()))
        try:
            with patch("aura.extraction.pipeline.utc_now", return_value=NOW):
                await asyncio.gather(*(_intake(db, i) for i in [3, 5, 6, 2, 1, 4]))
        finally:
            await db.set_trace_callback(None)
        await _assert_rows(db, 6)
        assert events.count("COMMIT") == 6


@pytest.mark.parametrize("elsewhere", [False, True])
async def test_capture_changes_have_an_identity_independent_of_wall_time(
    store: LocalStore, elsewhere: bool
) -> None:
    """A channel can leave and return within the same wall clock tick."""
    with patch("aura.db.extraction_channel_config.utc_now_iso", return_value=utc_iso(NOW)):
        async with store.open() as db:
            await _switch(db)
            async with store.open() as other:
                writer = other if elsewhere else db

                async def edit() -> None:
                    await _switch(writer, enabled=False)
                    await _switch(writer)

                await _intake(db, 3, change=edit)
                await _assert_rows(db)
                await _intake(db, 4)
                await _assert_rows(db, 4)


async def test_capture_survives_reopen_unrelated_updates_and_rollback(store: LocalStore) -> None:
    """A failed edit cannot end an earlier committed window, even after restart."""
    async with store.open() as initial:
        await _switch(initial)
    async with store.open() as db:

        async def edit() -> None:
            await _switch(db, CHANNEL_A + 1)
            with patch(
                "aura.db.extraction_channel_config.utc_now_iso",
                return_value=utc_iso(NOW + timedelta(days=1)),
            ):
                await _switch(db)
            with pytest.raises(RuntimeError, match="abort edit"):
                async with write_transaction(db):
                    await set_extraction_channels_locked(
                        db,
                        guild_id=GUILD_A,
                        changes=((CHANNEL_A, False), (CHANNEL_A, True)),
                        updated_by_id=1,
                    )
                    raise RuntimeError("abort edit")

        await _intake(db, 3, change=edit)
        await _assert_rows(db, 3)
        for _ in range(2):
            await _switch(db, enabled=False)
            await _switch(db)
        await _assert_rows(db)
        rows = await db.execute_fetchall(
            "SELECT channel_id FROM capture_windows ORDER BY channel_id"
        )
        assert [row[0] for row in rows] == [CHANNEL_A, CHANNEL_A + 1]
        async with write_transaction(db):
            await db.execute("DELETE FROM extraction_channel_config WHERE guild_id=?", (GUILD_A,))
        assert not await db.execute_fetchall("SELECT 1 FROM capture_windows")


async def test_fresh_local_window_after_an_independent_config_commit(store: LocalStore) -> None:
    """A fresh local switch replaces any pending identity from before the refresh."""
    async with store.open() as db, store.open() as other:
        await _switch(db)
        await _switch(other, enabled=False)
        await _switch(db)
        await _intake(db, 4)
        await _assert_rows(db, 4)
