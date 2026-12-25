"""The checkout and subscription write boundaries use the same local engines."""

from __future__ import annotations

import asyncio
import logging
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import aiosqlite
import pytest

from lyvure.billing.apply import apply_snapshot
from lyvure.db.subscriptions import (
    ApplyOutcome,
    ApplyResult,
    apply_subscription_snapshot,
    count_processed_events,
)
from tests.test_plan_boundaries import END, DBPair, database_pair  # noqa: F401
from tests.test_plans_cost_brakes import FREE_A, _gate, _settings
from tests.test_subscriptions_db import snapshot


@pytest.mark.parametrize("repeat_event", [True, False])
async def test_two_connections_observe_one_committed_version(
    pair: DBPair, repeat_event: bool
) -> None:
    async def write(db: aiosqlite.Connection, event: str) -> ApplyResult:
        return await apply_subscription_snapshot(
            db,
            snapshot=snapshot(),
            event_id=event,
            event_type="customer.subscription.updated",
            expected_version=0,
            now=END,
        )

    results = await asyncio.gather(
        write(pair[0], "evt_a"), write(pair[1], "evt_a" if repeat_event else "evt_b")
    )
    assert {r.outcome for r in results} == {
        ApplyOutcome.APPLIED,
        ApplyOutcome.DUPLICATE_EVENT if repeat_event else ApplyOutcome.VERSION_CONFLICT,
    }
    assert {r.version for r in results} == {1}
    assert await count_processed_events(pair[0]) == 1


async def test_cancel_during_commit_publishes_the_committed_plan(pair: DBPair) -> None:
    db = pair[0]
    gate = _gate(_settings())
    original = db.commit
    committed, release = asyncio.Event(), asyncio.Event()

    async def publish_later() -> None:
        await original()
        committed.set()
        await release.wait()

    with patch.object(db, "commit", publish_later):
        operation = asyncio.create_task(
            apply_snapshot(
                db,
                gate,
                snapshot=snapshot(
                    guild_id=FREE_A,
                    current_period_start=END - timedelta(days=20),
                    current_period_end=END + timedelta(days=10),
                ),
                event_id="evt_first",
                event_type="customer.subscription.created",
                expected_version=0,
                now=END,
            )
        )
        await committed.wait()
        operation.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await operation
    assert await count_processed_events(pair[1]) == 1
    assert gate.allows_pro(FREE_A)


async def test_checkout_is_exclusive_repeatable_and_time_limited(
    pair: DBPair, caplog: pytest.LogCaptureFixture
) -> None:
    from lyvure.db.checkout import CheckoutLease, reserve_checkout

    gate = _gate(_settings())
    ttl = timedelta(minutes=35)

    async def claim(
        db: aiosqlite.Connection, actor: int, now: datetime = END, offer: str = "a"
    ) -> CheckoutLease:
        return await reserve_checkout(
            db,
            guild_id=FREE_A,
            actor=actor,
            offer=offer,
            now=now,
            expires_at=int((now + ttl).timestamp()),
            available=lambda: not gate.allows_pro(FREE_A),
        )

    with caplog.at_level(logging.WARNING, logger="lyvure.db.checkout"):
        both = await asyncio.gather(claim(pair[0], 11), claim(pair[1], 12))
        assert sum(lease.granted for lease in both) == 1
        winner = 11 if both[0].granted else 12
        selected = next(lease for lease in both if lease.granted)
        for minutes in (1, 10, 29, 34):
            now = END + timedelta(minutes=minutes)
            assert await claim(pair[1], winner, now) == selected
            blocked = await claim(pair[0], 23 - winner, now)
            assert not blocked.granted and blocked.minutes_left == 35 - minutes
        assert not (await claim(pair[1], winner, END, "b")).granted
        assert len([r for r in caplog.records if r.name == "lyvure.db.checkout"]) == 1
        renewed = await claim(pair[1], 23 - winner, END + ttl)
        assert renewed.granted and renewed.attempt != selected.attempt


async def test_subscription_supersedes_the_checkout_even_after_a_web_restart(pair: DBPair) -> None:
    from lyvure.db.checkout import reserve_checkout

    gate = _gate(_settings())

    async def reserve() -> bool:
        return (
            await reserve_checkout(
                pair[0],
                guild_id=FREE_A,
                actor=5000,
                offer="a",
                now=END,
                expires_at=int((END + timedelta(minutes=30)).timestamp()),
                available=lambda: not gate.allows_pro(FREE_A),
            )
        ).granted

    assert await reserve()
    await apply_snapshot(
        pair[1],
        gate,
        snapshot=snapshot(
            guild_id=FREE_A,
            current_period_start=END - timedelta(days=20),
            current_period_end=END + timedelta(days=10),
        ),
        event_id="evt_paid",
        event_type="customer.subscription.created",
        expected_version=0,
        now=END,
    )
    assert not await reserve()
    assert not await pair[1].execute_fetchall("SELECT guild_id FROM checkout_leases")


async def test_tier_tables_follow_member_and_guild_retention(pair: DBPair) -> None:
    from lyvure.db.checkout import reserve_checkout
    from lyvure.db.deletion import MemberDeletionMode, forget_member, purge_guild
    from lyvure.db.plan_notices import configure_notices, notice_channel

    db, other = pair
    await configure_notices(db, FREE_A, 3, now=END)
    await reserve_checkout(
        db,
        guild_id=FREE_A,
        actor=7,
        offer="monthly",
        now=END,
        expires_at=int(END.timestamp()) + 1800,
        available=lambda: True,
    )
    after = END + timedelta(seconds=1)
    await forget_member(
        other, guild_id=FREE_A, user_id=7, mode=MemberDeletionMode.DELETE_FACTS, before=after
    )
    [lease] = await db.execute_fetchall("SELECT actor_user_id FROM checkout_leases")
    assert lease[0] == 0
    assert await notice_channel(db, FREE_A) == 3
    await purge_guild(other, guild_id=FREE_A, before=after)
    assert not await db.execute_fetchall("SELECT 1 FROM checkout_leases")
    assert await notice_channel(db, FREE_A) is None


@pytest.mark.parametrize("engine", ["sqlite", "sqlcipher"])
async def test_existing_month_survives_additive_reservation_migration(
    tmp_path: Path, engine: str
) -> None:
    """Open the previous post layout twice, with a fresh bot process each time."""
    from lyvure.db.encryption import connect_database, create_encrypted_database
    from lyvure.db.proactive_posts import count_proactive_posts, record_proactive_post
    from lyvure.db.repository import init_schema
    from tests.test_plan_boundaries import _month

    path = str(tmp_path / "old.db")
    key = secrets.token_hex(32) if engine == "sqlcipher" else None
    if key:
        await asyncio.to_thread(create_encrypted_database, path, key)
    async with connect_database(path, key) as old:
        await old.execute("""CREATE TABLE proactive_posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, guild_id INTEGER NOT NULL,
            posted_at TEXT NOT NULL, post_day TEXT NOT NULL
        )""")
        await record_proactive_post(old, guild_id=FREE_A, now=END)
    for _ in range(2):
        async with connect_database(path, key) as db:
            await init_schema(db)
            assert await _month(db, FREE_A) == 1
            assert (
                await count_proactive_posts(
                    db, guild_id=FREE_A, first_day="2026-12-01", last_day="2026-12-31"
                )
                == 1
            )
