"""Exercise the daily brake through all seven real SQLite ledgers."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
import pytest

from lyvure.config import CrossGuildBudgetMode, Settings
from lyvure.db.ask_state import try_acquire_ask_call_slot
from lyvure.db.backfill_runs import start_backfill_run
from lyvure.db.backfill_state import try_acquire_backfill_call_slot
from lyvure.db.care import try_acquire_care_call_slot
from lyvure.db.connection import utc_day
from lyvure.db.cross_guild_budget import (
    BudgetExhausted,
    Ledger,
    get_cross_guild_status,
)
from lyvure.db.extraction_state import try_acquire_extraction_call_slot
from lyvure.db.pending_facts import FactCategory, stage_pending_fact
from lyvure.db.proactive_state import record_extra_answer_call, try_acquire_escalation_slot
from lyvure.db.repository import init_schema
from lyvure.db.supersession_state import try_acquire_supersession_call_slot
from lyvure.db.variant_state import try_acquire_variant_call_slot
from lyvure.facts_service import add_fact

GUILD_A = 100000000000000001
GUILD_B = 200000000000000002
GUILD_C = 300000000000000003
MODERATOR = 4242
UNTIL = 900000000000000000

NOON = datetime(2026, 9, 12, 12, 0, 0, tzinfo=UTC)
DAY = utc_day(NOON)
TOMORROW = datetime(2026, 9, 13, 12, 0, 0, tzinfo=UTC)

EMBEDDING = b"\x00" * 16


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


async def _spend_proactive(conn: aiosqlite.Connection, *, guild_id: int, message_id: int) -> None:
    attempt = await try_acquire_escalation_slot(
        conn,
        guild_id=guild_id,
        channel_id=1,
        message_id=message_id,
        cooldown_seconds=0.0,
        daily_cap=1_000_000,
        now=NOON,
    )
    assert attempt.granted


async def _spend_extraction(conn: aiosqlite.Connection, *, guild_id: int, channel_id: int) -> None:
    attempt = await try_acquire_extraction_call_slot(
        conn,
        guild_id=guild_id,
        channel_id=channel_id,
        message_count=5,
        daily_cap=1_000_000,
        now=NOON,
    )
    assert attempt.granted


async def _spend_supersession(
    conn: aiosqlite.Connection, *, guild_id: int, message_id: int = 1
) -> None:
    """Stage a real candidate first -- supersession_calls.pending_fact_id is a
    REFERENCES constraint, and PRAGMA foreign_keys is ON (see init_schema)."""
    staged = await stage_pending_fact(
        conn,
        guild_id=guild_id,
        channel_id=1,
        message_id=message_id,
        content=f"A candidate sentence #{message_id}.",
        embedding=EMBEDDING,
        category=FactCategory.RULE,
    )
    assert staged is not None
    attempt = await try_acquire_supersession_call_slot(
        conn,
        guild_id=guild_id,
        pending_fact_id=staged.id,
        daily_cap=1_000_000,
        now=NOON,
    )
    assert attempt.granted


async def _spend_variant(
    conn: aiosqlite.Connection, embedding_model, *, guild_id: int, message_id: int = 1
) -> None:
    """Create a real active fact first -- variant_calls.fact_id is a REFERENCES
    constraint, the same reasoning _spend_supersession's own comment gives."""
    fact = await add_fact(
        conn,
        embedding_model,
        guild_id=guild_id,
        channel_id=1,
        message_id=message_id,
        content=f"fact number {message_id}",
    )
    attempt = await try_acquire_variant_call_slot(
        conn,
        guild_id=guild_id,
        fact_id=fact.id,
        daily_cap=1_000_000,
        now=NOON,
    )
    assert attempt.granted


async def _spend_backfill(
    conn: aiosqlite.Connection, *, guild_id: int, channel_id: int = 1
) -> None:
    """Start a real run first -- backfill_calls.run_id is a REFERENCES constraint,
    the same reasoning _spend_supersession's own comment gives."""
    run = await start_backfill_run(
        conn,
        guild_id=guild_id,
        channel_id=channel_id,
        until_message_id=UNTIL,
        after_message_id=None,
        requested_by_id=MODERATOR,
        now=NOON,
    )
    attempt = await try_acquire_backfill_call_slot(
        conn,
        guild_id=guild_id,
        run_id=run.id,
        message_count=5,
        daily_cap=1_000_000,
        now=NOON,
    )
    assert attempt.granted


async def _spend_ask(conn: aiosqlite.Connection, *, guild_id: int, user_id: int = 1) -> None:
    attempt = await try_acquire_ask_call_slot(
        conn,
        guild_id=guild_id,
        user_id=user_id,
        guild_cap=1_000_000,
        user_cap=None,
        now=NOON,
    )
    assert attempt.granted


async def _spend_care(conn: aiosqlite.Connection, *, guild_id: int) -> None:
    assert await try_acquire_care_call_slot(
        conn, guild_id=guild_id, daily_cap=1_000_000, care_daily_cap=1_000_000, now=NOON
    )


def _policy(budget_usd: float, mode: CrossGuildBudgetMode = CrossGuildBudgetMode.HARD) -> Settings:
    return Settings(
        _env_file=None,
        discord_token="fake-token",
        cross_guild_daily_budget_usd=budget_usd,
        cross_guild_budget_mode=mode,
    )


async def _reserve(
    conn: aiosqlite.Connection, *, day: str, budget_usd: float, mode: CrossGuildBudgetMode
) -> bool:
    """An actual extraction reservation. A status read cannot grant permission."""
    try:
        attempt = await try_acquire_extraction_call_slot(
            conn,
            guild_id=GUILD_C,
            channel_id=1,
            message_count=1,
            daily_cap=100,
            now=datetime.fromisoformat(day).replace(tzinfo=UTC),
            budget=_policy(budget_usd, mode),
        )
        return attempt.granted
    except BudgetExhausted:
        return False


class TestGetCrossGuildStatusOnAnEmptyDatabase:
    async def test_every_ledger_reads_zero(self, conn: aiosqlite.Connection) -> None:
        status = await get_cross_guild_status(
            conn, day=DAY, budget_usd=10.0, mode=CrossGuildBudgetMode.WARN
        )
        assert status.total_estimated_usd == 0.0
        assert {entry.ledger: entry.call_count for entry in status.ledgers} == {
            Ledger.PROACTIVE: 0,
            Ledger.EXTRACTION: 0,
            Ledger.SUPERSESSION: 0,
            Ledger.VARIANT: 0,
            Ledger.BACKFILL: 0,
            Ledger.ASK: 0,
            Ledger.CARE: 0,
        }
        assert not status.over_budget

    async def test_both_modes_allow_a_call_with_room_for_it(
        self, conn: aiosqlite.Connection
    ) -> None:
        for mode in (CrossGuildBudgetMode.WARN, CrossGuildBudgetMode.HARD):
            assert await _reserve(conn, day=DAY, budget_usd=1.0, mode=mode)


class TestCrossGuildSummingIsActuallyCrossGuild:
    """The one property this whole module exists for: the count is NOT filtered by guild_id."""

    async def test_spend_from_three_different_guilds_on_one_ledger_all_counts(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _spend_proactive(conn, guild_id=GUILD_A, message_id=1)
        await _spend_proactive(conn, guild_id=GUILD_B, message_id=2)
        await _spend_proactive(conn, guild_id=GUILD_C, message_id=3)

        status = await get_cross_guild_status(
            conn, day=DAY, budget_usd=1000.0, mode=CrossGuildBudgetMode.WARN
        )
        proactive = next(e for e in status.ledgers if e.ledger is Ledger.PROACTIVE)
        assert proactive.call_count == 3

    async def test_a_single_guild_saturating_its_own_cap_still_counts_toward_the_total(
        self, conn: aiosqlite.Connection
    ) -> None:
        # One guild alone can trip the cross-guild total; nothing here requires
        # more than one guild to matter.
        for message_id in range(1, 6):
            await _spend_proactive(conn, guild_id=GUILD_A, message_id=message_id)

        status = await get_cross_guild_status(
            conn, day=DAY, budget_usd=1000.0, mode=CrossGuildBudgetMode.WARN
        )
        proactive = next(e for e in status.ledgers if e.ledger is Ledger.PROACTIVE)
        assert proactive.call_count == 5

    async def test_every_ledger_combines_into_one_total(
        self, conn: aiosqlite.Connection, embedding_model
    ) -> None:
        await _spend_proactive(conn, guild_id=GUILD_A, message_id=1)
        await _spend_extraction(conn, guild_id=GUILD_A, channel_id=1)
        await _spend_supersession(conn, guild_id=GUILD_B)
        await _spend_variant(conn, embedding_model, guild_id=GUILD_B)
        await _spend_backfill(conn, guild_id=GUILD_C)
        await _spend_ask(conn, guild_id=GUILD_C)
        await _spend_care(conn, guild_id=GUILD_A)

        status = await get_cross_guild_status(
            conn, day=DAY, budget_usd=1000.0, mode=CrossGuildBudgetMode.WARN
        )
        counts = {entry.ledger: entry.call_count for entry in status.ledgers}
        assert counts == {
            Ledger.PROACTIVE: 1,
            Ledger.EXTRACTION: 1,
            Ledger.SUPERSESSION: 1,
            Ledger.VARIANT: 1,
            Ledger.BACKFILL: 1,
            Ledger.ASK: 1,
            Ledger.CARE: 1,
        }
        # 0.0173 + 0.0078 + 0.0095 + 0.002 + 0.0078 + 0.0158 + 0.0095 -- see
        # _COST_PER_CALL_USD.
        assert status.total_estimated_usd == pytest.approx(0.0697)

    async def test_a_different_utc_day_does_not_contribute(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _spend_proactive(conn, guild_id=GUILD_A, message_id=1)

        status_tomorrow = await get_cross_guild_status(
            conn, day=utc_day(TOMORROW), budget_usd=1000.0, mode=CrossGuildBudgetMode.WARN
        )
        assert status_tomorrow.total_estimated_usd == 0.0


class TestWarnModeNeverRefuses:
    async def test_enforce_returns_true_even_wildly_over_budget(
        self, conn: aiosqlite.Connection
    ) -> None:
        for message_id in range(1, 21):
            await _spend_proactive(conn, guild_id=GUILD_A, message_id=message_id)

        assert await _reserve(conn, day=DAY, budget_usd=0.0, mode=CrossGuildBudgetMode.WARN)

    async def test_being_over_budget_in_warn_mode_still_logs_a_warning(
        self, conn: aiosqlite.Connection, caplog: pytest.LogCaptureFixture
    ) -> None:
        await _spend_proactive(conn, guild_id=GUILD_A, message_id=1)

        with caplog.at_level(logging.WARNING, logger="lyvure.db.cross_guild_budget"):
            await _reserve(conn, day=DAY, budget_usd=0.0, mode=CrossGuildBudgetMode.WARN)
        assert any(
            "Cross-guild operator budget exceeded" in record.message for record in caplog.records
        )

    async def test_being_under_budget_logs_nothing(
        self, conn: aiosqlite.Connection, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="lyvure.db.cross_guild_budget"):
            await _reserve(conn, day=DAY, budget_usd=1000.0, mode=CrossGuildBudgetMode.WARN)
        assert caplog.records == []


class TestHardModeActuallyRefuses:
    async def test_enforce_returns_false_once_over_budget(self, conn: aiosqlite.Connection) -> None:
        await _spend_proactive(conn, guild_id=GUILD_A, message_id=1)  # $0.0173

        assert not await _reserve(conn, day=DAY, budget_usd=0.002, mode=CrossGuildBudgetMode.HARD)

    async def test_exact_fit_is_allowed_but_a_further_call_is_refused(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _spend_proactive(conn, guild_id=GUILD_A, message_id=1)
        hard = CrossGuildBudgetMode.HARD
        assert not await _reserve(conn, day=DAY, budget_usd=0.0250999, mode=hard)
        assert await _reserve(conn, day=DAY, budget_usd=0.0251, mode=hard)
        assert not await _reserve(conn, day=DAY, budget_usd=0.0251, mode=hard)
        report = await get_cross_guild_status(conn, day=DAY, budget_usd=0.0251, mode=hard)
        assert report.total_estimated_usd == 0.0251
        assert not report.over_budget

    async def test_a_zero_hard_limit_blocks_the_first_call(
        self, conn: aiosqlite.Connection
    ) -> None:
        assert not await _reserve(conn, day=DAY, budget_usd=0, mode=CrossGuildBudgetMode.HARD)
        assert not conn.in_transaction

    async def test_the_per_guild_cap_still_applies_independently_of_this_brake(
        self, conn: aiosqlite.Connection
    ) -> None:
        # This module never touches any ledger's own per-guild guard. A guild
        # comfortably under the cross-guild budget can still be refused by its
        # own daily_cap, unrelated to anything here.
        attempt = await try_acquire_escalation_slot(
            conn,
            guild_id=GUILD_A,
            channel_id=1,
            message_id=1,
            cooldown_seconds=0.0,
            daily_cap=0,
            now=NOON,
        )
        assert not attempt.granted

        assert await _reserve(conn, day=DAY, budget_usd=1000.0, mode=CrossGuildBudgetMode.HARD)

    async def test_a_different_utc_day_resets_the_hard_refusal(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _spend_proactive(conn, guild_id=GUILD_A, message_id=1)
        assert not await _reserve(conn, day=DAY, budget_usd=0.0078, mode=CrossGuildBudgetMode.HARD)
        assert await _reserve(
            conn, day=utc_day(TOMORROW), budget_usd=0.0078, mode=CrossGuildBudgetMode.HARD
        )


class TestAdversarialInput:
    async def test_negative_budget_is_rejected(self, conn: aiosqlite.Connection) -> None:
        with pytest.raises(ValueError, match="budget_usd"):
            await get_cross_guild_status(
                conn, day=DAY, budget_usd=-1.0, mode=CrossGuildBudgetMode.WARN
            )

    async def test_nan_budget_is_rejected(self, conn: aiosqlite.Connection) -> None:
        with pytest.raises(ValueError, match="budget_usd"):
            await get_cross_guild_status(
                conn, day=DAY, budget_usd=float("nan"), mode=CrossGuildBudgetMode.WARN
            )

    async def test_infinite_budget_is_rejected(self, conn: aiosqlite.Connection) -> None:
        with pytest.raises(ValueError, match="budget_usd"):
            await get_cross_guild_status(
                conn, day=DAY, budget_usd=float("inf"), mode=CrossGuildBudgetMode.WARN
            )

    async def test_an_empty_day_string_is_simply_never_matched(
        self, conn: aiosqlite.Connection
    ) -> None:
        # Not a crash: an unrecognized day key just matches nothing, the same
        # honest-zero behavior every ledger's own day-keyed COUNT already has.
        await _spend_proactive(conn, guild_id=GUILD_A, message_id=1)
        status = await get_cross_guild_status(
            conn, day="", budget_usd=1000.0, mode=CrossGuildBudgetMode.WARN
        )
        assert status.total_estimated_usd == 0.0


class TestConcurrentAccessAcrossGuildsAndLedgers:
    async def test_concurrent_spends_across_guilds_and_ledgers_sum_correctly(
        self, conn: aiosqlite.Connection
    ) -> None:
        tasks = []
        for i in range(10):
            tasks.append(_spend_proactive(conn, guild_id=GUILD_A, message_id=i))
        for i in range(10, 20):
            tasks.append(_spend_extraction(conn, guild_id=GUILD_B, channel_id=i))
        for i in range(20, 30):
            tasks.append(_spend_backfill(conn, guild_id=GUILD_C, channel_id=i))

        await asyncio.gather(*tasks)

        status = await get_cross_guild_status(
            conn, day=DAY, budget_usd=1000.0, mode=CrossGuildBudgetMode.WARN
        )
        counts = {entry.ledger: entry.call_count for entry in status.ledgers}
        assert counts[Ledger.PROACTIVE] == 10
        assert counts[Ledger.EXTRACTION] == 10
        assert counts[Ledger.BACKFILL] == 10

    async def test_only_one_guild_can_reserve_the_last_unit_of_budget(
        self, conn: aiosqlite.Connection
    ) -> None:
        policy = _policy(0.0173)
        barrier = asyncio.Barrier(20)

        async def reserve(i: int) -> bool:
            await barrier.wait()
            try:
                return (
                    await try_acquire_escalation_slot(
                        conn,
                        guild_id=GUILD_A + i,
                        channel_id=i,
                        message_id=i,
                        cooldown_seconds=0,
                        daily_cap=10,
                        now=NOON,
                        budget=policy,
                    )
                ).granted
            except BudgetExhausted:
                return False

        assert sum(await asyncio.gather(*(reserve(i) for i in range(20)))) == 1
        assert not conn.in_transaction

    async def test_concurrent_enforce_calls_never_raise_and_agree_on_over_budget(
        self, conn: aiosqlite.Connection
    ) -> None:
        for message_id in range(1, 11):
            await _spend_proactive(conn, guild_id=GUILD_A, message_id=message_id)

        results = await asyncio.gather(
            *(
                _reserve(conn, day=DAY, budget_usd=0.01, mode=CrossGuildBudgetMode.HARD)
                for _ in range(20)
            )
        )
        # Nothing here claims a slot, so every concurrent read sees the same
        # already-committed state and must agree with itself.
        assert all(result is False for result in results)


async def test_retry_and_ask_on_different_connections_compete_for_one_balance(
    tmp_path: Path,
) -> None:
    path = tmp_path / "budget.db"
    policy = _policy(0.0346)
    barrier = asyncio.Barrier(2)
    async with aiosqlite.connect(path) as a, aiosqlite.connect(path) as b:
        await init_schema(a)
        await _spend_proactive(a, guild_id=GUILD_A, message_id=1)

        async def claim(db: aiosqlite.Connection, retry: bool) -> bool:
            await barrier.wait()
            try:
                if retry:
                    return await record_extra_answer_call(
                        db, channel_id=1, message_id=1, now=NOON, budget=policy
                    )
                return (
                    await try_acquire_ask_call_slot(
                        db,
                        guild_id=GUILD_B,
                        user_id=1,
                        guild_cap=10,
                        user_cap=None,
                        now=NOON,
                        budget=policy,
                    )
                ).granted
            except BudgetExhausted:
                return False

        outcomes = await asyncio.gather(claim(a, True), claim(b, False))
        assert sum(outcomes) == 1
        report = await get_cross_guild_status(
            b, day=DAY, budget_usd=0.0346, mode=CrossGuildBudgetMode.HARD
        )
        assert report.total_estimated_usd == (0.0346 if outcomes[0] else 0.0331)
        assert not a.in_transaction and not b.in_transaction
        assert await _reserve(
            b, day=utc_day(TOMORROW), budget_usd=0.0078, mode=CrossGuildBudgetMode.HARD
        )


@pytest.mark.parametrize("mode", [CrossGuildBudgetMode.WARN, CrossGuildBudgetMode.HARD])
async def test_cancellation_between_check_and_write_releases_the_transaction(
    conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch, mode: CrossGuildBudgetMode
) -> None:
    from lyvure.db import cross_guild_budget

    entered = asyncio.Event()
    real = cross_guild_budget._snapshot

    async def paused(db: aiosqlite.Connection, day: str):
        result = await real(db, day)
        entered.set()
        await asyncio.Event().wait()
        return result

    with monkeypatch.context() as scoped:
        scoped.setattr(cross_guild_budget, "_snapshot", paused)
        task = asyncio.create_task(_reserve(conn, day=DAY, budget_usd=0.0078, mode=mode))
        await entered.wait()
        try:
            assert conn.in_transaction
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert not conn.in_transaction
    assert await _reserve(conn, day=DAY, budget_usd=0.0078, mode=CrossGuildBudgetMode.HARD)


async def test_failed_commit_rolls_back_the_guarded_slot(
    conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail() -> None:
        raise aiosqlite.OperationalError("simulated commit failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(conn, "commit", fail)
        with pytest.raises(aiosqlite.OperationalError):
            await _reserve(conn, day=DAY, budget_usd=0.0078, mode=CrossGuildBudgetMode.HARD)
    assert not conn.in_transaction
    assert await _reserve(conn, day=DAY, budget_usd=0.0078, mode=CrossGuildBudgetMode.HARD)
