"""Concurrent spending at the actual plan boundaries on both database engines."""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aiosqlite
import pytest
from fastembed import TextEmbedding

from lyvure.commands.ask import _claim_paid_answer_on_plan
from lyvure.config import Settings
from lyvure.db.ask_state import AskCallOutcome, count_month_answers
from lyvure.db.connection import utc_day, utc_iso
from lyvure.db.cross_guild_budget import Ledger, cost_per_call_usd
from lyvure.db.encryption import connect_database, create_encrypted_database
from lyvure.db.repository import init_schema
from lyvure.plans.calendar import month_window
from tests.test_plans_cost_brakes import FREE_A, FREE_B, PLUS, PRO, _gate, _settings

END = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
NEW = END + timedelta(seconds=1)
DBPair = tuple[aiosqlite.Connection, aiosqlite.Connection]


@pytest.fixture(name="pair", params=["sqlite", "sqlcipher"])
async def database_pair(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[DBPair]:
    """Exercise independent connection locks with a shared on-disk database."""
    path = str(tmp_path / "synthetic.db")
    key = secrets.token_hex(32) if request.param == "sqlcipher" else None
    if key:
        await asyncio.to_thread(create_encrypted_database, path, key)
    async with connect_database(path, key) as first:
        await init_schema(first)
        async with connect_database(path, key) as second:
            if key:
                assert await second.execute_fetchall("PRAGMA cipher_version")
            yield first, second


async def _claim(
    db: aiosqlite.Connection,
    settings: Settings,
    guild: int,
    user: int = 1,
    now: datetime = END,
) -> AskCallOutcome:
    return await _claim_paid_answer_on_plan(
        db, settings=settings, plan_gate=_gate(settings), guild_id=guild, user_id=user, now=now
    )


async def _month(db: aiosqlite.Connection, guild: int, now: datetime = END) -> int:
    window = month_window(now)
    return await count_month_answers(
        db, guild_id=guild, first_day=window.first_day, last_day=window.last_day
    )


async def _seed(
    db: aiosqlite.Connection, guild: int, n: int, when: datetime, *, member: bool = False
) -> None:
    await db.executemany(
        "INSERT INTO ask_calls (guild_id, user_id, created_at, call_day) VALUES (?, ?, ?, ?)",
        ((guild, 1 if member else i + 2, utc_iso(when), utc_day(when)) for i in range(n)),
    )
    await db.commit()


async def test_two_free_servers_share_the_last_dollar_slot(pair: DBPair) -> None:
    settings = _settings(free_global_daily_budget_usd=cost_per_call_usd(Ledger.ASK))
    attempts = await asyncio.gather(
        _claim(pair[0], settings, FREE_A), _claim(pair[1], settings, FREE_B)
    )
    assert attempts.count(AskCallOutcome.GRANTED) == 1
    assert attempts.count(AskCallOutcome.GUILD_CAP_REACHED) == 1
    assert await _month(pair[0], FREE_A) + await _month(pair[1], FREE_B) == 1
    assert await _claim(pair[1], settings, PRO) is AskCallOutcome.GRANTED
    assert await _claim(pair[1], settings, FREE_B, now=NEW) is AskCallOutcome.GRANTED


async def test_partial_remaining_budget_cannot_pay_for_a_whole_call(pair: DBPair) -> None:
    settings = _settings(free_global_daily_budget_usd=cost_per_call_usd(Ledger.ASK) - 0.00001)
    assert await _claim(pair[0], settings, FREE_A) is AskCallOutcome.GUILD_CAP_REACHED
    assert await _month(pair[1], FREE_A) == 0


@pytest.mark.parametrize(
    ("guild", "month", "day", "member"),
    [(FREE_A, 100, 10, 5), (PRO, 750, 100, 20), (PLUS, 2500, 300, 30)],
)
@pytest.mark.parametrize("scope", ["month", "day", "member"])
async def test_exact_limits(
    pair: DBPair, guild: int, month: int, day: int, member: int, scope: str
) -> None:
    settings = _settings()
    amount, refusal = {
        "month": (month, AskCallOutcome.MONTH_CAP_REACHED),
        "day": (day, AskCallOutcome.GUILD_CAP_REACHED),
        "member": (member, AskCallOutcome.USER_CAP_REACHED),
    }[scope]
    instant = END - timedelta(days=1) if scope == "month" else END
    await _seed(pair[0], guild, amount - 1, instant, member=scope == "member")
    assert await _month(pair[0], guild) == amount - 1
    attempts = await asyncio.gather(*(_claim(conn, settings, guild) for conn in pair))
    assert attempts.count(AskCallOutcome.GRANTED) == attempts.count(refusal) == 1
    assert await _claim(pair[0], settings, guild) is refusal
    assert await _month(pair[0], guild) == amount
    assert await _month(pair[0], guild, NEW) == 0
    assert await _claim(pair[1], settings, guild, now=NEW) is AskCallOutcome.GRANTED


async def test_decimal_equality_does_not_sound_the_monthly_alarm(pair: DBPair) -> None:
    settings = _settings(plan_pro_full_use_cost_eur=0.15, plan_typical_cost_ask_eur=0.1)
    await _seed(pair[0], PRO, 3, END)
    assert await _claim(pair[1], settings, PRO) is AskCallOutcome.GRANTED
    assert await _claim(pair[0], settings, PRO) is AskCallOutcome.MONTH_CAP_REACHED
    assert await _claim(pair[0], settings, PRO, now=NEW) is AskCallOutcome.GRANTED


@pytest.mark.parametrize("guild,limit", [(PRO, 750), (PLUS, 2500)])
@pytest.mark.parametrize("order", ["ask", "post", "race"])
async def test_one_last_combined_answer(pair: DBPair, guild: int, limit: int, order: str) -> None:
    from lyvure.plans.answers import PostReservation

    settings = _settings()
    await _seed(pair[0], guild, limit - 1, END - timedelta(days=1))
    slot = PostReservation(pair[1], _gate(settings), settings, guild)
    if order == "ask":
        result = await _claim(pair[0], settings, guild)
        accepted = await slot.acquire(END)
    elif order == "post":
        accepted = await slot.acquire(END)
        result = await _claim(pair[0], settings, guild)
    else:
        accepted, result = await asyncio.gather(slot.acquire(END), _claim(pair[0], settings, guild))
    assert accepted != (result is AskCallOutcome.GRANTED)
    assert result in {AskCallOutcome.MONTH_CAP_REACHED, AskCallOutcome.GRANTED}
    assert await _month(pair[0], guild) == limit
    if accepted:
        assert await slot.acquire(END)  # same slot on a layout fallback
        assert not await slot.acquire(NEW)
        assert slot.reserved_at == END
    await slot.finish(posted=accepted)
    assert await _month(pair[0], guild) == limit
    assert await _month(pair[0], guild, NEW) == 0


async def test_stood_down_answer_releases_only_its_own_slot(pair: DBPair) -> None:
    from lyvure.plans.answers import PostReservation

    settings = _settings(plan_pro_monthly_answers=1)
    first, second = [PostReservation(db, _gate(settings), settings, PRO) for db in pair]
    granted = await asyncio.gather(first.acquire(END), second.acquire(END))
    assert sum(granted) == 1
    winner, other = (first, second) if granted[0] else (second, first)
    await other.finish(posted=False)
    assert await _month(pair[0], PRO) == 1
    await winner.finish(posted=False)
    assert await _month(pair[0], PRO) == 0
    assert await _claim(pair[1], settings, PRO) is AskCallOutcome.GRANTED
    await winner.finish(posted=False)
    assert await _month(pair[0], PRO) == 1


@pytest.mark.parametrize("guild,cap", [(FREE_A, 25), (PRO, 100), (PLUS, 200)])
async def test_import_allowance_with_two_independent_daily_snapshots(
    pair: DBPair, guild: int, cap: int
) -> None:
    from lyvure.db.backfill_runs import start_backfill_run
    from lyvure.db.backfill_state import try_acquire_backfill_call_slot
    from lyvure.plans.imports import import_batches_left

    db, second = pair
    settings = _settings()
    limits = _gate(settings).limits_for(guild)
    run = await start_backfill_run(
        db,
        guild_id=guild,
        channel_id=1,
        until_message_id=9,
        after_message_id=None,
        requested_by_id=2,
        now=END,
    )

    async def spend(conn: aiosqlite.Connection, now: datetime) -> bool:
        window = month_window(now)
        return (
            await try_acquire_backfill_call_slot(
                conn,
                guild_id=guild,
                run_id=run.id,
                message_count=1,
                daily_cap=cap + 1,
                now=now,
                count_import=True,
                budget=settings,
                import_cap=limits.import_batches,
                import_month=None if guild == FREE_A else (window.first_day, window.last_day),
            )
        ).granted

    for _ in range(cap - 1):
        assert await spend(db, END - timedelta(days=1))
    assert await import_batches_left(db, guild_id=guild, limits=limits, now=END) == 1
    assert sum(await asyncio.gather(spend(db, END), spend(second, END))) == 1
    assert not await spend(second, END)
    assert await import_batches_left(db, guild_id=guild, limits=limits, now=END) == 0
    assert await spend(db, NEW) == (guild != FREE_A)


@pytest.mark.parametrize("guild,cap,judges", [(FREE_A, 5, 2), (PRO, 12, 3), (PLUS, 35, 8)])
async def test_capture_batches_and_shared_judgements(
    pair: DBPair, guild: int, cap: int, judges: int
) -> None:
    from lyvure.db.extraction_state import try_acquire_extraction_call_slot
    from lyvure.db.pending_facts import FactCategory, stage_pending_fact
    from lyvure.db.supersession_state import reserve_judgement

    db, other = pair
    settings = _settings()
    limits = _gate(settings).limits_for(guild)
    candidate = await stage_pending_fact(
        db,
        guild_id=guild,
        channel_id=1,
        message_id=2,
        content="Meet at the library.",
        category=FactCategory.RULE,
        embedding=b"abcd",
    )
    assert candidate is not None

    async def capture(conn: aiosqlite.Connection, now: datetime) -> bool:
        return (
            await try_acquire_extraction_call_slot(
                conn,
                guild_id=guild,
                channel_id=1,
                message_count=1,
                daily_cap=limits.capture_daily_batches,
                now=now,
                budget=settings,
            )
        ).granted

    async def judge(conn: aiosqlite.Connection, now: datetime, *, care: bool) -> bool:
        return (
            await reserve_judgement(
                conn,
                guild_id=guild,
                daily_cap=limits.supersession_daily_hints,
                now=now,
                pending_fact_id=None if care else candidate.id,
                care_daily_cap=judges if care else None,
                budget=settings,
            )
        ).granted

    for _ in range(cap - 1):
        assert await capture(db, END)
    assert sum(await asyncio.gather(capture(db, END), capture(other, END))) == 1
    assert not await capture(db, END)
    for i in range(judges - 1):
        assert await judge(db, END, care=i % 2 == 0)
    assert sum(await asyncio.gather(judge(db, END, care=False), judge(other, END, care=True))) == 1
    assert not await judge(other, END, care=False)
    assert not await judge(db, END, care=True)
    assert await capture(db, NEW)
    assert await judge(db, NEW, care=False)


@pytest.mark.parametrize("mode,allowed", [("warn", 2), ("hard", 1)])
async def test_exact_operator_limit_uses_one_utc_day_across_plans(
    pair: DBPair, mode: str, allowed: int
) -> None:
    from lyvure.config import CrossGuildBudgetMode
    from lyvure.db.cross_guild_budget import get_cross_guild_status

    price = cost_per_call_usd(Ledger.ASK)
    settings = _settings(cross_guild_daily_budget_usd=price, cross_guild_budget_mode=mode)
    attempts = await asyncio.gather(_claim(pair[0], settings, PRO), _claim(pair[1], settings, PLUS))
    assert attempts.count(AskCallOutcome.GRANTED) == allowed
    report = await get_cross_guild_status(
        pair[0], day=utc_day(END), budget_usd=price, mode=CrossGuildBudgetMode(mode)
    )
    assert report.total_estimated_usd == pytest.approx(price * allowed)
    assert await _claim(pair[0], settings, PLUS, now=NEW) is AskCallOutcome.GRANTED


@pytest.mark.parametrize("fmt", ["legacy", "v2"])
async def test_two_checked_answers_compete_for_one_actual_handoff(pair: DBPair, fmt: str) -> None:
    """Both checkers must finish before either answer reserves or sends."""
    from unittest.mock import patch

    from lyvure.billing import PlanGate
    from lyvure.grounding import GroundingOutcome
    from lyvure.plans.answers import PostReservation
    from lyvure.proactive.responder import respond_with_synthesis
    from tests.test_answer_v2_paths import GUILD, _MatchingModel, _proactive_setup
    from tests.test_answer_v2_paths import _settings as answer_settings
    from tests.test_proactive_freshness import FORMATS

    fact, message = await _proactive_setup(pair[0])
    _, patches = FORMATS[fmt]
    settings = answer_settings(
        plan_tiers_enabled=True,
        billing_mode="enforced",
        internal_api_secret="a" * 40,
        billing_complimentary_guild_ids=str(GUILD),
        proactive_answer_format=fmt,
        proactive_model="pro/active",
    )
    gate = PlanGate.from_settings(settings, records=[], clock=lambda: END)
    await _seed(pair[0], GUILD, 749, END - timedelta(days=1))
    rendezvous = asyncio.Barrier(2)

    async def verify(*args: object, **kwargs: object) -> GroundingOutcome:
        await rendezvous.wait()
        return GroundingOutcome.GROUNDED

    async def respond(db: aiosqlite.Connection) -> bool:
        slot = PostReservation(db, gate, settings, GUILD)
        result = await respond_with_synthesis(
            message, db=db, model=_MatchingModel(), settings=settings, slot=slot
        )
        await slot.finish(posted=result.posted)
        assert result.delivery_stop == (None if result.posted else "monthly_quota")
        return result.posted

    synth, _ = patches(fact)
    checker = "verify_answer_v2" if fmt == "v2" else "verify_answer_grounded"
    with (
        synth,
        patch("lyvure.proactive.responder.utc_now", return_value=END),
        patch(f"lyvure.proactive.responder.{checker}", side_effect=verify) as check,
    ):
        async with asyncio.timeout(10):
            posted = await asyncio.gather(*(respond(db) for db in pair))
    assert sum(posted) == 1 and check.await_count == 2
    message.channel.send.assert_awaited_once()
    assert await _month(pair[0], GUILD) == 750
    assert (
        await _claim_paid_answer_on_plan(
            pair[1], settings=settings, plan_gate=gate, guild_id=GUILD, user_id=999, now=END
        )
    ) is AskCallOutcome.MONTH_CAP_REACHED


async def test_ask_cooldown_expires_at_thirty_seconds() -> None:
    from unittest.mock import MagicMock

    import discord
    from discord import app_commands

    from tests.test_ask_command import _call_cooldown_check

    interaction = MagicMock(spec=discord.Interaction)
    interaction.user.id = 922007
    interaction.created_at = END
    assert await _call_cooldown_check(interaction)
    interaction.created_at = END + timedelta(seconds=29, milliseconds=999)
    with pytest.raises(app_commands.CommandOnCooldown):
        await _call_cooldown_check(interaction)
    interaction.created_at = END + timedelta(seconds=30)
    assert await _call_cooldown_check(interaction)
    with pytest.raises(app_commands.CommandOnCooldown) as exc:
        await _call_cooldown_check(interaction)
    assert exc.value.retry_after == 30


async def test_question_waiting_for_a_plan_change_uses_new_limits(pair: DBPair) -> None:
    from lyvure.db.connection import connection_lock

    settings = _settings()
    gate = _gate(settings)
    await _seed(pair[0], FREE_A, 100, END - timedelta(days=1))
    waiting = asyncio.Event()

    async def claim() -> AskCallOutcome:
        waiting.set()
        return await _claim_paid_answer_on_plan(
            pair[0], settings=settings, plan_gate=gate, guild_id=FREE_A, user_id=1, now=END
        )

    async with connection_lock(pair[0]):
        queued = asyncio.create_task(claim())
        await waiting.wait()
        gate.record_trial(FREE_A, NEW)
    assert await queued is AskCallOutcome.GRANTED
    assert await _month(pair[1], FREE_A) == 101


@pytest.mark.parametrize("brake", ["global", "free"])
async def test_tell_the_longest_reset_when_two_limits_apply(pair: DBPair, brake: str) -> None:
    settings = _settings(
        free_global_daily_budget_usd=0 if brake == "free" else 3,
        cross_guild_daily_budget_usd=0 if brake == "global" else 15,
        cross_guild_budget_mode="hard",
    )
    now = END - timedelta(days=2)
    await _seed(pair[0], FREE_A, 100, now - timedelta(days=1))
    assert await _claim(pair[1], settings, FREE_A, now=now) is AskCallOutcome.MONTH_CAP_REACHED


async def test_trial_and_first_fact_are_ordered_at_the_write(pair: DBPair) -> None:
    from lyvure.db.guild_trials import load_trials, start_trial
    from lyvure.db.repository import create_fact

    await create_fact(
        pair[1],
        guild_id=FREE_A,
        channel_id=2,
        message_id=3,
        content="First entry",
        embedding=b"example",
    )
    assert await start_trial(pair[0], guild_id=FREE_A, now=END, days=14) is None
    assert await load_trials(pair[1]) == {}
    results = await asyncio.gather(
        *(start_trial(db, guild_id=FREE_B, now=END, days=14) for db in pair)
    )
    assert results.count(END + timedelta(days=14)) == 1
    assert results.count(None) == 1
    assert await load_trials(pair[1]) == {FREE_B: END + timedelta(days=14)}


async def test_one_trial_lasts_fourteen_utc_days_across_the_clock_change(pair: DBPair) -> None:
    from zoneinfo import ZoneInfo

    from lyvure.billing.plan_gate import PlanGate
    from lyvure.db.guild_trials import load_trials
    from lyvure.plans.trials import start_trial_if_eligible

    joined = datetime(2026, 3, 21, 14, tzinfo=ZoneInfo("Europe/Berlin"))
    now = joined.astimezone(UTC)
    end = now + timedelta(days=14)
    settings = _settings()
    gate = PlanGate.from_settings(settings, records=[], clock=lambda: now)
    assert await start_trial_if_eligible(pair[0], gate, guild_id=FREE_A, now=joined, days=14) == end
    now = end - timedelta(microseconds=1)
    assert gate.allows_pro(FREE_A)
    assert await load_trials(pair[1]) == {FREE_A: end}
    now = end
    assert not gate.allows_pro(FREE_A)
    assert await start_trial_if_eligible(pair[1], gate, guild_id=FREE_A, now=now, days=14) is None


async def test_trial_remains_visible_if_join_is_cancelled_after_commit(pair: DBPair) -> None:
    from unittest.mock import patch

    from lyvure.db.guild_trials import load_trials
    from lyvure.plans.trials import start_trial_if_eligible

    db, other = pair
    gate = _gate(_settings())
    original = db.commit
    committed, release = asyncio.Event(), asyncio.Event()

    async def hold_return() -> None:
        await original()
        committed.set()
        await release.wait()

    with patch.object(db, "commit", hold_return):
        join = asyncio.create_task(
            start_trial_if_eligible(db, gate, guild_id=FREE_A, now=END, days=14)
        )
        await committed.wait()
        join.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await join
    assert await load_trials(other) == {FREE_A: END + timedelta(days=14)}
    assert gate.trial_ends_at(FREE_A) == END + timedelta(days=14)
    assert await start_trial_if_eligible(other, gate, guild_id=FREE_A, now=NEW, days=14) is None


async def test_daily_and_monthly_prices_do_not_mix(
    pair: DBPair, embedding_model: TextEmbedding
) -> None:
    """Price the same seven ledgers in both windows after a change of plan.

    Notes
    -----
    A retry costs another call but adds no member answer. The daily
    ceiling includes variants. No monthly EUR rate is defined for them.
    The longer pause determines the displayed reset when both lines bind.
    """
    from lyvure.db.proactive_state import record_extra_answer_call
    from lyvure.plans.cost_brake import free_daily_spend_usd, guild_month_cost_eur
    from tests.test_cross_guild_budget import (
        NOON,
        TOMORROW,
        _spend_ask,
        _spend_backfill,
        _spend_care,
        _spend_extraction,
        _spend_proactive,
        _spend_supersession,
        _spend_variant,
    )

    writer, reader = pair
    settings = _settings(
        plan_free_full_use_cost_eur=0.20,
        plan_typical_cost_ask_eur=0.01,
        plan_typical_cost_proactive_eur=0.02,
        plan_typical_cost_extraction_eur=0.04,
        plan_typical_cost_supersession_eur=0.08,
        plan_typical_cost_import_eur=0.16,
        free_global_daily_budget_usd=0.08,
    )
    await _spend_ask(writer, guild_id=FREE_A)
    await _spend_proactive(writer, guild_id=FREE_A, message_id=1)
    assert await record_extra_answer_call(
        writer, channel_id=1, message_id=1, now=NOON, budget=settings
    )
    await _spend_extraction(writer, guild_id=FREE_A, channel_id=2)
    await _spend_supersession(writer, guild_id=FREE_A)
    await _spend_care(writer, guild_id=FREE_A)
    await _spend_backfill(writer, guild_id=FREE_A)
    await _spend_variant(writer, embedding_model, guild_id=FREE_A)
    # A downgrade moves today's spend into the Free pool immediately.
    paid = _gate(_settings(billing_complimentary_guild_ids=str(FREE_A)))
    assert await free_daily_spend_usd(reader, paid, now=NOON) == 0
    # One row in every ledger plus the retry, priced at the USD ceilings.
    assert await free_daily_spend_usd(reader, _gate(settings), now=NOON) == 0.087
    assert await free_daily_spend_usd(reader, _gate(settings), now=TOMORROW) == 0
    assert await _month(reader, FREE_A, NOON) == 1
    for now in (NOON, TOMORROW):
        # EUR cents: 1 + 2 * 2 + 4 + 2 * 8 + 16.
        assert (
            await guild_month_cost_eur(reader, guild_id=FREE_A, settings=settings, now=now) == 0.41
        )
        assert await _claim(reader, settings, FREE_A, now=now) is AskCallOutcome.MONTH_CAP_REACHED
    reset = month_window(NOON).resets_at
    assert await _claim(reader, settings, FREE_A, now=reset) is AskCallOutcome.GRANTED
