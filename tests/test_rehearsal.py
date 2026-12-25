"""Exercise process boundaries together, with one writer and disposable local data."""

from __future__ import annotations

import asyncio
import sys
from typing import Final

import pytest
from fastembed import TextEmbedding

from lyvure.billing import PlanTier
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.rehearsal.fleet import BOUNDARIES as DAYS
from tests.rehearsal.fleet import GUILDS, START, fleet

TIERS: Final = (PlanTier.FREE, PlanTier.PRO, PlanTier.PRO, PlanTier.PRO_PLUS)


async def test_whole_fleet_keeps_independent_entitlements(store: LocalStore) -> None:
    """A signed event, its retries and the dashboard agree with the live bot."""
    async with fleet(store) as run:
        assert len({g.locale for g in GUILDS}) == 9
        assert len(GUILDS) >= 20
        await run.configure()
        for day in DAYS:
            await run.advance(day)
            await asyncio.gather(*(run.check_dashboard(guild) for guild in GUILDS))
            for guild in GUILDS:
                wanted = TIERS[guild.index % len(TIERS)]
                if guild.index % len(TIERS) == 1 and day >= 14:
                    wanted = PlanTier.FREE
                if guild.index == 2 and day >= 1:
                    wanted = PlanTier.PRO_PLUS
                if guild.index == 3 and day == 8:
                    wanted = PlanTier.FREE
                if guild.index == 6 and 1 <= day < 9:
                    wanted = PlanTier.FREE
                assert run.gate.plan_for(guild.id).tier is wanted
        await run.check_isolation()


async def test_joint_traffic_uses_only_current_local_evidence(store: LocalStore) -> None:
    """Every trigger must reach its real storage and dispatch path in the same wave."""
    from lyvure.db.ask_state import count_month_answers
    from lyvure.plans.calendar import month_window
    from tests.rehearsal.metrics import sizes
    from tests.rehearsal.scenario import exercise

    async with fleet(store) as run:
        await run.configure()
        # A continuing Pro guild has a partial day left, then an empty
        # allowance on January 31. February must restore both answer paths.
        days = (*DAYS, 15, 16, 17)
        free, pro = GUILDS[0], GUILDS[10]
        per_flow = await exercise(run, days=days, saturate=(free, pro))
        jan, feb = month_window(START), month_window(run.now())
        assert jan.last_day == "2031-01-31" and feb.first_day == "2031-02-01"
        for server, first, second in (
            (
                free,
                (len(days) - 1) * run.settings.plan_free_daily_answers,
                run.settings.plan_free_daily_answers,
            ),
            (pro, run.settings.plan_pro_monthly_answers, run.settings.plan_pro_daily_answers + 1),
        ):
            for window, expected in ((jan, first), (feb, second)):
                assert (
                    await count_month_answers(
                        run.db,
                        guild_id=server.id,
                        first_day=window.first_day,
                        last_day=window.last_day,
                    )
                    == expected
                )

        assert (await sizes(run))["temp.charge_window"] == 1
        turns = len(days) * len(GUILDS)
        for flow in (
            "ask",
            "proactive",
            "capture",
            "care",
            "dashboard",
            "facts",
            "preview",
            "joins",
        ):
            assert per_flow[flow]["n"] == turns
        assert per_flow["digest"]["n"] == 2 * len(days)
        assert per_flow["backfill"]["n"] == len(days)
        assert per_flow["erase"]["n"] == len(GUILDS)
        assert run.counts["monthly_silent"] in {1, 2}
        daily = run.settings.plan_free_daily_answers + run.settings.plan_pro_daily_answers
        other = len(GUILDS) - 2
        assert run.counts["ask"] == (other + daily + 4) * len(days)
        billed = run.counts["ask"] - run.counts["private"]
        assert per_flow["member_request"]["n"] == run.counts["ask"]
        assert run.counts["capture"] == turns
        assert sum(run.counts[k] for k in ("proactive", "free_silent", "monthly_silent")) == turns
        assert run.counts["proactive"] > run.counts["free_silent"] > 0
        assert run.counts["review"] == turns
        assert run.counts["care"] == turns
        assert run.counts["care_judged"] == len(GUILDS)
        assert run.counts["knowledge"] == turns
        assert run.counts["setup_changes"] == turns
        assert run.counts["backfill"] == turns
        assert run.counts["retention"] == len(days)
        assert run.counts["retired_rows"] > 0
        assert per_flow["sync"]["n"] == run.counts["sync"] > 0
        assert run.counts["proactive"] <= run.counts["post_attempts"] <= run.counts["proactive"] + 1
        assert run.counts["test/synthesis"] == billed + run.counts["post_attempts"]
        assert run.counts["other/check"] == run.counts["test/synthesis"]
        assert run.counts["test/capture"] == 2 * turns
        assert run.counts["other/verify"] == 2 * turns
        assert run.counts["test/judge"] == turns + len(GUILDS)
        assert run.counts["welcome"] >= turns
        assert run.counts["copy"] > 0
        assert run.counts["digest_classic"] > 0
        assert run.counts["digest_card"] > 0
        assert run.counts["preview"] == turns
        assert run.counts["joins"] >= 1000
        assert run.counts["unavailable"] > 0
        assert run.counts["privacy_views"] == run.counts["members_deleted"] == len(GUILDS)
        assert run.counts["purged"] == 1
        assert run.counts["exports"] == run.counts["verified_links"] == len(GUILDS)


async def test_live_pair_and_twenty_writers_recover_in_step(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Snapshot an old main and prove a new independent journal retires all victims."""
    from lyvure.vector_index import VectorIndex
    from tests.rehearsal.recovery import overlap_and_restore

    def reject_bulk_copy(_: VectorIndex) -> None:
        raise AssertionError("A live probe must not reconstruct the entire index")

    monkeypatch.setattr(VectorIndex, "facts", property(reject_bulk_copy))
    async with fleet(store) as run:
        await run.configure()
        await overlap_and_restore(store, run)
        assert run.counts["review"] == 2 * len(GUILDS)
        assert run.counts["members_deleted"] == len(GUILDS)
        assert run.counts["privacy_views"] == len(GUILDS)
        assert run.counts["purged"] == 1
        assert run.counts["exports"] == run.counts["verified_links"] == 2 * len(GUILDS)
        assert run.counts["reopens"] == 2


async def test_gateway_pressure_drains_without_losing_admitted_sources(store: LocalStore) -> None:
    """Both queues must recover without process restarts or duplicate summaries."""
    from tests.rehearsal.pressure import ramp

    async with fleet(store) as run:
        await run.configure()
        await ramp(run)
        assert run.counts["test/synthesis"] == 0
        assert run.counts["test/capture"] == 0


async def test_cold_queue_resumes_in_order_across_all_plan_caps(store: LocalStore) -> None:
    """Two complete plan groups exceed the text window before a rate-limited restart."""
    from lyvure.db.volatile import MAX_WINDOW_ROWS
    from tests.rehearsal.backlog import drain_backlog
    from tests.rehearsal.fleet import COHORT

    participants = GUILDS[: 2 * len(COHORT)]
    async with fleet(store) as run:
        await run.configure()
        report = await drain_backlog(run, participants)
        assert report["sources"] > MAX_WINDOW_ROWS
        assert report["held"] == len(participants) * run.settings.extraction_batch_max_messages
        assert report["batches"] == run.counts["test/capture"] == run.counts["other/verify"]


@pytest.mark.skipif(sys.platform == "win32", reason="Linux container signals")
@pytest.mark.parametrize("how", ["term", "crash"])
async def test_interrupt_live_fleet(store: LocalStore, how: str) -> None:
    """Reopen after a process signal inside a real transaction and three suspended pipelines."""
    from tests.rehearsal.interruption import verify_restart
    from tests.signal_harness import interrupt

    await interrupt(store, how, busy=True)
    await verify_restart(store)


async def test_dependency_waves_and_recovery(store: LocalStore) -> None:
    """One failed dependency is visible through the readiness contract and can recover."""
    from tests.rehearsal.disruptions import probe_recovery

    async with asyncio.timeout(90):
        await probe_recovery(store)


async def test_delivery_waves_and_recovery(store: LocalStore) -> None:
    """An uncertain dispatch and a definite rejection have different retry contracts."""
    from tests.rehearsal.disruptions import delivery_outages

    async with fleet(store) as run:
        await run.configure()
        await delivery_outages(run)
        assert run.counts["direct_outages"] == 100
        # Five outage days, fifteen paid or trial servers. A renewal
        # missing its grace deadline disables the last three attempts.
        assert run.counts["proactive_outages"] == 5 * 15 - 3


async def test_dashboard_and_bot_scope_each_operation(store: LocalStore) -> None:
    """Require the actual browser and internal routes to agree on their audience."""
    from tests.rehearsal.contracts import check_boundaries

    async with fleet(store) as run:
        await run.configure()
        await check_boundaries(run)


async def test_busy_day_keeps_monthly_usage_through_a_plan_change(store: LocalStore) -> None:
    """Race real answer callbacks at the cap and require a private, source-linked fallback."""
    from tests.rehearsal.pressure import busy_day

    async with fleet(store) as run:
        await run.configure()
        result = await busy_day(run, (GUILDS[0], GUILDS[6]))
        assert result["paid"] == 110
        assert result["posts"] == run.settings.proactive_daily_cap
        assert result["private"] == 4
        assert result["monthly"] == result["recovered"] == 1
        assert result["next_day"] == 1


def test_heartbeat_reports_intervals_missed_during_a_stall() -> None:
    """A 27 ms overshoot skips five more 5 ms heartbeats."""
    from tests.rehearsal.metrics import Watch

    watch = Watch()
    watch.lag.add(0.027)
    watch.lag.add(0.001)
    result = watch.report()
    assert result["lag_ms"] == {"n": 2, "p50": 1.0, "p95": 27.0, "p99": 27.0, "max": 27.0}
    assert result["missed_ticks"] == 5
    assert result["scheduled_lag_ms"] == {
        "n": 7,
        "p50": 12.0,
        "p95": 27.0,
        "p99": 27.0,
        "max": 27.0,
    }


def test_long_requests_do_not_share_a_one_second_percentile() -> None:
    """A saturated writer can legitimately take seconds to drain."""
    from tests.rehearsal.metrics import Distribution

    distribution = Distribution()
    for i in range(1, 101):
        distribution.add(i / 10.0)
    assert distribution.report() == {
        "n": 100,
        "p50": 5000.0,
        "p95": 9500.0,
        "p99": 9900.0,
        "max": 10000.0,
    }


async def test_joint_classifiers_share_one_embedding_per_dispatch(
    embedding_model: TextEmbedding,
) -> None:
    """Compare both live scoring paths with independent scalar cosine calculations."""
    from tests.rehearsal.inference import BOUNDARIES, cases, measure

    sample = cases()
    # Mix ordinary questions from all languages with all boundary inputs.
    messages = [*sample[::17], *BOUNDARIES]
    report = await measure(embedding_model, messages)
    assert report["calls"] == len(messages)
    assert report["checked_scores"] == 2 * len(messages)


async def test_profile_reports_logical_bytes_as_numbers(store: LocalStore) -> None:
    """Compare the logical file size to a fully checkpointed, idle file."""
    import gc
    from unittest.mock import patch

    from lyvure.db.cross_guild_budget import Ledger
    from lyvure.vector_index import active_index
    from tests.rehearsal.metrics import sizes
    from tests.rehearsal.traffic import DIMENSION

    async with fleet(store) as run:
        await active_index(run.db, GUILDS[0].id, DIMENSION)
        # Traversing the frozen dependency graph can itself delay every timer.
        with patch.object(gc, "get_freeze_count", wraps=gc.get_freeze_count) as inspect_imports:
            readings = await sizes(run)
        inspect_imports.assert_not_called()
        assert readings["tracked"] > 0
        [(busy, _, _)] = await run.db.execute_fetchall("PRAGMA wal_checkpoint(TRUNCATE)")
        assert not busy
        assert readings["main_bytes"] == (await asyncio.to_thread(store.main.stat)).st_size > 0
        assert 0 <= readings["free_bytes"] <= readings["main_bytes"]
        if sys.platform == "linux" and "rss_mib" in readings:
            assert readings["peak_rss_mib"] >= readings["rss_mib"]
        assert readings["lexical_guilds"] >= 0
        assert readings["lexical_bytes"] >= 0
        assert readings["temp.volatile_sources"] == 0
        assert readings["temp.charge_totals"] == len(Ledger)
        assert readings["temp.charge_window"] == readings["temp.charge_units"] == 0
        assert readings["temp.capture_windows"] <= readings["extraction_channel_config"]


async def test_real_answers_conserve_a_shared_operator_ceiling(store: LocalStore) -> None:
    """Compare every post and every direct fallback with independent durable counts."""
    from tests.rehearsal.budgets import shared_ceiling

    async with fleet(store) as run:
        await run.configure()
        result = await shared_ceiling(run)
        assert result["exact"]["direct"] == 6 and result["exact"]["posts"] == 1
        assert result["warning"]["direct"] == 16 and result["warning"]["posts"] == 14
        assert result["mixed"]["private"] > 0
        assert result["mixed"]["posts"] >= 1


async def test_clocked_intake_reconciles_every_accepted_source(store: LocalStore) -> None:
    """The small contract test checks accounting without asserting a wall-clock rate."""
    from tests.rehearsal.inflow import inflow
    from tests.rehearsal.profile import sustained_steps

    rates = sustained_steps(80)
    assert rates == (80, 80, 80, 80, 80, 100)
    async with fleet(store) as run:
        await run.configure()
        observation = await inflow(run, rates=rates, seconds=1)
        assert observation["offered"] == observation["accepted"] == sum(rates)
        periods = observation["steps"]
        assert isinstance(periods, list) and [p["rate"] for p in periods] == list(rates)
        drained = observation["drained"]
        assert isinstance(drained, int)
        assert sum(p["served_in_period"] for p in periods) + drained == sum(rates)
        assert observation["dropped"] == 0
        assert observation["recovery"] == 1


async def test_real_gateway_shares_embeddings_across_both_policies(
    store: LocalStore, embedding_model: TextEmbedding
) -> None:
    from tests.rehearsal.inference import classified

    async with fleet(store) as run:
        await run.configure()
        observation = await classified(run, embedding_model, rates=(80,), seconds=1)
        # One recovery message in the first Free guild after four full turns.
        assert observation["calls"] == observation["capture_scores"] == 81
        assert observation["question_scores"] == 60
        assert observation["dropped"] == 0
        assert observation["accepted"] == 80


async def test_boot_reloads_entitlements_before_the_first_request(store: LocalStore) -> None:
    """A re-invite must preserve active and ended trials, subscriptions and today's receipts."""
    from datetime import timedelta

    from lyvure.db.ask_state import AskCallOutcome
    from lyvure.plans.answers import claim_ask_on_plan
    from lyvure.plans.trials import start_trial_if_eligible
    from tests.rehearsal.fleet import START, Fleet

    async def spend(active: Fleet, expected: int) -> None:
        receipts = await asyncio.gather(
            *(
                claim_ask_on_plan(
                    active.db,
                    active.gate,
                    guild_id=g.id,
                    user_id=g.admin,
                    now=active.now(),
                    settings=active.settings,
                )
                for g in GUILDS
            )
        )
        for _, receipt in receipts:
            assert receipt.outcome is AskCallOutcome.GRANTED
            assert receipt.guild_count == receipt.user_count == receipt.month_count == expected

    async with fleet(store) as first:
        await first.configure()
        await first.advance(1)
        await spend(first, 1)
        moment = first.now()
        tiers = [first.gate.plan_for(g.id).tier for g in GUILDS]
        ends = [first.gate.trial_ends_at(g.id) for g in GUILDS]
        duration = first.settings.plan_trial_days

    async with fleet(store, start=moment) as restarted:
        assert [restarted.gate.plan_for(g.id).tier for g in GUILDS] == tiers
        assert [restarted.gate.trial_ends_at(g.id) for g in GUILDS] == ends
        assert all(end is not None for end in ends)
        attempts = await asyncio.gather(
            *(
                start_trial_if_eligible(
                    restarted.db, restarted.gate, guild_id=g.id, now=moment, days=duration
                )
                for g in GUILDS
            )
        )
        assert all(end is None for end in attempts)
        await asyncio.gather(*(restarted.check_dashboard(g) for g in GUILDS))
        await spend(restarted, 2)
        restarted.now.instant = START + timedelta(days=duration)
        for g in GUILDS:
            if g.cohort == "trial":
                assert restarted.gate.plan_for(g.id).tier is PlanTier.FREE


@pytest.mark.parametrize("spread", [False, True])
async def test_archive_rows_are_conserved_and_owned(store: LocalStore, spread: bool) -> None:
    """Compare concentrated and interleaved histories at exactly the same total volume."""
    from tests.rehearsal.profile import seed_archive
    from tests.rehearsal.traffic import vector

    rounds, tail = 2, 3
    total = rounds * len(GUILDS) + tail
    async with fleet(store) as run:
        await seed_archive(run, total, days=1, spread=spread)
        rows = list(
            await run.db.execute_fetchall(
                "SELECT guild_id, channel_id, content, length(embedding) FROM facts ORDER BY id"
            )
        )
        assert len(rows) == total
        for i, (owner, channel, content, width) in enumerate(rows):
            guild = GUILDS[i % len(GUILDS)] if spread else GUILDS[-1]
            assert owner == guild.id and channel == guild.capture
            guild.assert_local(content)
            assert width == vector(0).nbytes
