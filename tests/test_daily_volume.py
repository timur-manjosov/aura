"""One charged call remains one unit across edits, plan changes and restarts."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Final

import aiosqlite
import pytest
from fastembed import TextEmbedding

from aura.config import CrossGuildBudgetMode
from aura.db.connection import utc_day, utc_iso, write_transaction
from aura.db.cross_guild_budget import (
    BudgetExhausted,
    Ledger,
    cost_per_call_usd,
    get_cross_guild_status,
    require_capacity_locked,
)
from aura.db.proactive_state import record_extra_answer_call
from aura.plans.answers import claim_ask_on_plan
from aura.plans.cost_brake import free_brake_locked, free_daily_spend_usd
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.test_cross_guild_budget import (
    NOON,
    TOMORROW,
    _policy,
    _spend_ask,
    _spend_backfill,
    _spend_care,
    _spend_extraction,
    _spend_proactive,
    _spend_supersession,
    _spend_variant,
)
from tests.test_plans_cost_brakes import FREE_A, FREE_B, _gate, _settings

_DAY: Final = utc_day(NOON)
_PRICE: Final = Decimal(str(cost_per_call_usd(Ledger.ASK)))
_TICK: Final = Decimal("0.000001")
_FREQUENCY: Final = 100
_SAME_DAY_ROWS: Final = 4096


async def _check(db: aiosqlite.Connection, now: datetime = NOON) -> None:
    """Compare the guarded write with an independent, read-only accounting pass."""
    key = utc_day(now)
    reported = await get_cross_guild_status(
        db, day=key, budget_usd=1, mode=CrossGuildBudgetMode.HARD
    )
    expected = Decimal(str(reported.total_estimated_usd)) + _PRICE
    gate = _gate(_settings())
    free = Decimal(str(await free_daily_spend_usd(db, gate, now=now))) + _PRICE
    paid = _gate(_settings(billing_complimentary_guild_ids=str(FREE_A)))
    alternate = Decimal(str(await free_daily_spend_usd(db, paid, now=now))) + _PRICE
    assert not db.in_transaction
    async with write_transaction(db, immediate=True):
        await require_capacity_locked(
            db, day=key, ledger=Ledger.ASK, budget=_policy(float(expected))
        )
        with pytest.raises(BudgetExhausted):
            await require_capacity_locked(
                db, day=key, ledger=Ledger.ASK, budget=_policy(float(expected - _TICK))
            )
        for current, limit in ((gate, free), (paid, alternate)):
            for margin in (_TICK, Decimal(0)):
                blocked = await free_brake_locked(
                    db,
                    current,
                    limits=current.free_limits(),
                    budget_usd=float(limit - margin),
                    now=now,
                    reserving=True,
                )
                assert blocked is (margin > 0)


async def test_reservation_tracks_all_ledgers_retry_and_detached_calls(
    store: LocalStore, embedding_model: TextEmbedding
) -> None:
    async with store.open() as db:
        await _check(db)
        await _spend_proactive(db, guild_id=FREE_A, message_id=1)
        await _check(db)
        assert await record_extra_answer_call(
            db, channel_id=1, message_id=1, now=NOON, budget=_policy(1)
        )
        await _check(db)
        await _spend_extraction(db, guild_id=FREE_A, channel_id=2)
        await _spend_ask(db, guild_id=FREE_B)
        await _spend_care(db, guild_id=FREE_B)
        await _spend_backfill(db, guild_id=FREE_A)
        await _spend_supersession(db, guild_id=FREE_A)
        await _spend_variant(db, embedding_model, guild_id=FREE_A)
        await _check(db)
        async with write_transaction(db):
            for purpose in ("variant", "supersession"):
                await db.execute(
                    "INSERT INTO detached_calls VALUES(?,?,?,?)",
                    (FREE_A, purpose, utc_iso(NOON), _DAY),
                )
        await _check(db)
        await _check(db, TOMORROW)
        await _check(db)
        async with write_transaction(db):
            await db.execute("DELETE FROM variant_calls")
            await db.execute("DELETE FROM supersession_calls")
            await db.execute(
                "UPDATE detached_calls SET purpose='supersession', guild_id=?", (FREE_B,)
            )
            await db.execute("UPDATE care_calls SET call_day=?", (utc_day(TOMORROW),))
        await _check(db)
        await _check(db, TOMORROW)
        await _check(db)
    async with store.open() as restarted:
        await _check(restarted)


async def test_other_writer_savepoint_rollback_and_day_rewind(store: LocalStore) -> None:
    async with store.open() as db, store.open() as other:
        await _spend_ask(db, guild_id=FREE_A)
        await _check(db)
        await _spend_ask(other, guild_id=FREE_B)
        await _check(db)
        with pytest.raises(RuntimeError, match="abort"):
            async with write_transaction(db, immediate=True):
                await db.execute("SAVEPOINT partial")
                await db.execute("DELETE FROM ask_calls")
                await require_capacity_locked(
                    db, day=_DAY, ledger=Ledger.ASK, budget=_policy(float(_PRICE))
                )
                await db.execute("ROLLBACK TO partial")
                with pytest.raises(BudgetExhausted):
                    await require_capacity_locked(
                        db, day=_DAY, ledger=Ledger.ASK, budget=_policy(float(_PRICE))
                    )
                await require_capacity_locked(
                    db, day=utc_day(TOMORROW), ledger=Ledger.ASK, budget=_policy(float(_PRICE))
                )
                raise RuntimeError("abort")
        await _check(db)
        async with write_transaction(other):
            await other.execute("DELETE FROM ask_calls WHERE guild_id=?", (FREE_B,))
        await _check(db)


async def test_same_day_reservations_need_not_walk_every_previous_receipt(
    store: LocalStore,
) -> None:
    """Additional volume for an existing guild must not scale per-call work."""
    async with store.open() as db:
        settings = _settings(cross_guild_daily_budget_usd=1000, free_global_daily_budget_usd=1000)
        gate = _gate(settings)

        async def steps(member: int) -> int:
            ticks = 0

            def observe() -> int:
                nonlocal ticks
                ticks += 1
                return 0

            await db.set_progress_handler(observe, _FREQUENCY)
            try:
                _, attempt = await claim_ask_on_plan(
                    db, gate, guild_id=FREE_A, user_id=member, now=NOON, settings=settings
                )
                assert attempt.granted
            finally:
                await db.set_progress_handler(None, 0)
            return ticks * _FREQUENCY

        await _spend_ask(db, guild_id=FREE_B)
        await steps(1)
        first = await steps(2)
        async with write_transaction(db, immediate=True):
            await db.executemany(
                "INSERT INTO ask_calls(guild_id,user_id,created_at,call_day) VALUES(?,?,?,?)",
                ((FREE_B, i, utc_iso(NOON), _DAY) for i in range(_SAME_DAY_ROWS)),
            )
        last = await steps(3)
        assert last - first < _SAME_DAY_ROWS
        await _check(db)


async def test_global_reservation_work_is_bounded_even_across_many_guilds(
    store: LocalStore,
) -> None:
    """No per-server sweep while reserving a single charge in the global pool."""
    async with store.open() as db:
        policy = _policy(1_000.0)
        async with write_transaction(db, immediate=True):
            await require_capacity_locked(db, day=_DAY, ledger=Ledger.EXTRACTION, budget=policy)
            await db.executemany(
                "INSERT INTO ask_calls(guild_id,user_id,created_at,call_day) VALUES(?,?,?,?)",
                ((FREE_A + i, 1, utc_iso(NOON), _DAY) for i in range(_SAME_DAY_ROWS)),
            )
            ticks = 0

            def observe() -> int:
                nonlocal ticks
                ticks += 1
                return 0

            await db.set_progress_handler(observe, _FREQUENCY)
            try:
                await require_capacity_locked(db, day=_DAY, ledger=Ledger.EXTRACTION, budget=policy)
            finally:
                await db.set_progress_handler(None, 0)
            assert ticks * _FREQUENCY < _SAME_DAY_ROWS
        await _check(db)


async def test_cost_preflight_does_not_acquire_write_access(store: LocalStore) -> None:
    """A read-only check can run on a pinned database snapshot."""
    from aura.db.connection import connection_lock
    from aura.plans.answers import AnswerBrake, answer_brake_locked

    async with store.open() as db:
        await _spend_ask(db, guild_id=FREE_A)
        settings = _settings(free_global_daily_budget_usd=float(_PRICE))
        gate = _gate(settings)
        async with connection_lock(db):
            await db.execute("PRAGMA query_only=ON")
            await db.execute("BEGIN")
            try:
                result = await answer_brake_locked(
                    db,
                    gate,
                    guild_id=FREE_A,
                    limits=gate.free_limits(),
                    settings=settings,
                    now=NOON,
                )
                assert result is AnswerBrake.FREE_DAILY_BUDGET
            finally:
                await db.rollback()
                await db.execute("PRAGMA query_only=OFF")
        await _check(db)


async def test_temporary_charges_follow_erase_and_purge(store: LocalStore) -> None:
    """A detached charge retains its price. A purged guild leaves no working rows."""
    from aura.db.deletion import purge_guild
    from tests.privacy_data import BEFORE, GUILD_A, MEMBER, REQUEST, add_candidate, add_fact
    from tests.test_privacy_recovery import remove_member

    async with store.open() as db, store.ledger() as ledger:
        await add_candidate(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        fact = await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        async with write_transaction(db):
            await db.execute(
                "INSERT INTO variant_calls(guild_id,fact_id,called_at,call_day) VALUES(?,?,?,?)",
                (GUILD_A, fact, utc_iso(BEFORE), utc_day(BEFORE)),
            )
            await db.execute(
                "INSERT INTO detached_calls VALUES(?,?,?,?)",
                (FREE_B, "variant", utc_iso(BEFORE), utc_day(BEFORE)),
            )

        async def values() -> dict[tuple[int, str], int]:
            return {
                (guild, kind): n
                for guild, kind, n in await db.execute_fetchall("SELECT * FROM temp.charge_units")
            }

        await _check(db, BEFORE)
        live = await values()
        assert live[GUILD_A, "variant"] == live[FREE_B, "variant"] == 1
        await remove_member(db, ledger)
        assert not await db.execute_fetchall("SELECT 1 FROM variant_calls")
        assert await values() == live
        await _check(db, BEFORE)
        await purge_guild(db, guild_id=GUILD_A, before=REQUEST, dry_run=True)
        assert await values() == live
        await purge_guild(db, guild_id=GUILD_A, before=REQUEST)
        assert await values() == {(FREE_B, "variant"): 1}
        await _check(db, BEFORE)
        await _check(db, REQUEST)
        assert not await values()
