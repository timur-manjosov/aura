"""High-water limits, UTC cost conservation and quiet-service cleanup."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from unittest.mock import patch

import aiosqlite
import pytest

from aura.db.connection import utc_day, utc_iso, utc_now
from aura.db.deletion import RetentionPolicy, apply_retention, purge_guild
from aura.db.extraction_queue import enqueue_message
from aura.db.proactive_signals import record_signal
from aura.plans.cost_brake import MonthBrakeAlarm, guild_month_cost_eur
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import (
    GUILD_A,
    GUILD_B,
    REQUEST,
    add_fact,
    add_guild_rows,
    populate,
    snapshot,
)
from tests.test_plans_cost_brakes import _settings
from tests.test_proactive_signals import REJECTED_TRAIL

_POLICY = RetentionPolicy(proactive_signal_days=1, ask_member_id_days=1, onboarding_send_days=1)


async def test_retention_releases_links_but_does_not_refund_this_month(store: LocalStore) -> None:
    now = REQUEST + timedelta(days=12)
    settings = _settings()
    async with store.open() as db:
        await add_guild_rows(db, guild_id=GUILD_A, when=REQUEST)
        await db.execute("UPDATE proactive_escalations SET extra_answer_calls=1, actor_tag=X'01'")
        await db.commit()

        async def cost() -> float:
            return await guild_month_cost_eur(db, guild_id=GUILD_A, settings=settings, now=now)

        original = await cost()
        assert original > 0
        expected = await apply_retention(db, now=now, policy=_POLICY, dry_run=True)
        assert expected == await apply_retention(db, now=now, policy=_POLICY)
        assert await cost() == original
        assert not await db.execute_fetchall(
            "SELECT 1 FROM proactive_escalations WHERE message_id>=0 OR actor_tag IS NOT NULL"
        )
        assert not (await apply_retention(db, now=now, policy=_POLICY)).total
        reset = REQUEST.replace(month=11, day=1, hour=0)
        await apply_retention(db, now=reset, policy=_POLICY)
        assert not await db.execute_fetchall("SELECT 1 FROM proactive_escalations")
        assert await guild_month_cost_eur(db, guild_id=GUILD_A, settings=settings, now=reset) == 0


async def test_old_work_logs_expire_without_losing_a_digest_boundary(store: LocalStore) -> None:
    async with store.open() as db:
        await populate(db)
        await db.execute(
            "INSERT INTO proactive_posts(guild_id,posted_at,post_day,pending) VALUES(?,?,?,1)",
            (GUILD_A, utc_iso(REQUEST), utc_day(REQUEST)),
        )
        await db.execute("DELETE FROM digest_runs")
        for day, outcome in enumerate(("posted", "skipped_empty", "post_failed", "post_failed")):
            stamp = utc_iso(REQUEST + timedelta(days=day))
            await db.execute(
                "INSERT INTO digest_runs(guild_id,channel_id,covered_from,covered_until,new_fact_count,milestone_count,updated_fact_count,outcome,ran_at) VALUES(1,2,?,?,0,0,0,?,?)",
                (utc_iso(REQUEST), stamp, outcome, stamp),
            )
        await db.commit()
        now = REQUEST + timedelta(days=366)
        before = await snapshot(db)
        report = await apply_retention(db, now=now, policy=_POLICY, dry_run=True)
        assert before == await snapshot(db)
        assert await apply_retention(db, now=now, policy=_POLICY) == report
        after = await snapshot(db)
        for table in (
            "ask_calls",
            "backfill_calls",
            "supersession_calls",
            "extraction_calls",
            "variant_calls",
            "detached_calls",
            "care_calls",
            "proactive_posts",
        ):
            assert not after[table], table
        assert await db.execute_fetchall("SELECT outcome FROM digest_runs ORDER BY id") == [
            ("skipped_empty",),
            ("post_failed",),
        ]
        for table in (
            "guild_subscriptions",
            "stripe_processed_events",
            "facts",
            "pending_facts",
            "fact_links",
        ):
            assert before[table] == after[table]
        assert not await db.execute_fetchall("PRAGMA foreign_key_check")


async def test_high_water_is_per_guild_and_observes_other_writers(
    store: LocalStore, caplog: pytest.LogCaptureFixture
) -> None:
    from aura.db import capacity

    async def write(db: aiosqlite.Connection, guild: int, number: int) -> bool:
        await record_signal(
            db, guild_id=guild, channel_id=guild, message_id=number, decision=REJECTED_TRAIL
        )
        return await enqueue_message(
            db,
            guild_id=guild,
            channel_id=guild,
            message_id=number,
            content="private",
            channel_name="queue",
            message_created_at=REQUEST,
            now=REQUEST,
        )

    async with store.open() as first, store.open() as second:
        with (
            patch.object(capacity, "MAX_SIGNALS", 3),
            patch.object(capacity, "MAX_REFERENCES", 3),
            caplog.at_level(logging.WARNING),
        ):
            assert await write(first, GUILD_A, 1)
            assert not await write(first, GUILD_A, 1)
            assert await write(second, GUILD_A, 2)
            result = await asyncio.gather(
                *(write(first if i % 2 else second, GUILD_A, i) for i in range(3, 19))
            )
            assert sum(result) == 1
            assert await write(first, GUILD_B, 1)
            for table in ("proactive_signals", "extraction_queue"):
                assert await first.execute_fetchall(
                    f"SELECT COUNT(*) FROM {table} WHERE guild_id=?", (GUILD_A,)
                ) == [(3,)]
            assert "capacity" in caplog.text.lower() and "private" not in caplog.text
            await purge_guild(
                first, guild_id=GUILD_A, before=max(REQUEST, utc_now()) + timedelta(days=1)
            )
            assert await write(second, GUILD_A, 20)
            assert not await first.execute_fetchall("PRAGMA foreign_key_check")


def test_bounded_alarm_book_drops_the_oldest() -> None:
    alarm = MonthBrakeAlarm(capacity=3)
    for guild in range(100):
        assert alarm.note(guild_id=guild, month="2026-10-01", cost_eur=1, threshold_eur=1)
    assert len(alarm.raised) == 3
    assert not alarm.note(guild_id=99, month="2026-10-01", cost_eur=1, threshold_eur=1)


def test_cooldown_admission_preserves_live_entries_without_a_scan() -> None:
    from aura.cooldown_stamps import claim

    stamps: dict[int, float] = {}
    for key in range(100):
        assert claim(stamps, key, now=0.0, window=30.0, capacity=100)
    for key in range(100, 200):
        assert not claim(stamps, key, now=29.0, window=30.0, capacity=100)
    assert len(stamps) == 100
    assert claim(stamps, 200, now=30.0, window=30.0, capacity=100)
    assert stamps == {200: 30.0}


@pytest.mark.parametrize("mode", ["delete", "report"])
async def test_restored_rows_follow_retention_before_first_read(
    store: LocalStore, mode: str
) -> None:
    from aura.privacy.sweeper import prepare_for_service

    settings = _settings(data_purge_mode=mode)
    async with store.open() as db:
        await add_guild_rows(db, guild_id=GUILD_A, when=REQUEST)
        await add_fact(db, guild_id=GUILD_A, author=None, when=REQUEST)
        await db.execute("PRAGMA wal_autocheckpoint=0")
        await db.execute("UPDATE extraction_queue SET channel_name='',content=''")
        await db.commit()
        for _ in range(2):
            await prepare_for_service(db, settings=settings, now=REQUEST + timedelta(days=120))
            assert bool(await db.execute_fetchall("SELECT 1 FROM ask_calls")) == (mode == "report")
            assert await db.execute_fetchall("SELECT 1 FROM facts")
            assert not db.in_transaction
            assert not any(file.stat().st_size > 0 for file in store.directory.glob("*-wal"))
