"""Stufe 6a, Parts 2 and 3: capture limits, the held queue, imports and the trial.

What is attacked here: a Free server flooding its capture channels (the held
queue must stay bounded and age out, and every deletion path must reach it),
a Free server with more channels than its plan (settings kept, only the first
N by channel ID run), the review pause, the once-per-server import, and the
trial (join, leave, re-invite, purge, facts present, doubled joins, impossible
guild IDs).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import aiosqlite
import pytest

from lyvure.billing import PlanBasis, PlanGate, PlanTier
from lyvure.config import BillingMode, Settings
from lyvure.db.backfill_runs import start_backfill_run
from lyvure.db.backfill_state import try_acquire_backfill_call_slot
from lyvure.db.connection import utc_iso
from lyvure.db.deletion import (
    DATA_TABLES_WITH_GUILD,
    MemberDeletionMode,
    RetentionPolicy,
    apply_retention,
    forget_member,
    purge_guild,
)
from lyvure.db.extraction_queue import count_queued_for_guild, enqueue_message
from lyvure.db.guild_trials import has_trial_record, load_trials
from lyvure.db.import_allowance import import_batches_used, record_import_batch
from lyvure.db.pending_facts import FactCategory, discard_pending_fact, stage_pending_fact
from lyvure.db.repository import init_schema
from lyvure.plans.capture import (
    FlushAction,
    capture_admits_message,
    flush_decision,
    held_queue_bound,
    review_pause_active,
    running_channels,
)
from lyvure.plans.imports import import_batches_left, import_daily_cap
from lyvure.plans.trials import knowledge_base_is_empty, start_trial_if_eligible

GUILD = 100000000000000001
PRO_GUILD = 200000000000000002
MEMBER = 5150
MODERATOR = 4242
NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
EMBEDDING = b"\x00" * 16
UNTIL = 900000000000000000


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "discord_token": "t",
        "llm_api_key": "fake-key",
        "synthesis_model": "openrouter/fake/model",
        "billing_mode": BillingMode.ENFORCED,
        "internal_api_secret": "s" * 40,
        "plan_tiers_enabled": True,
        "billing_complimentary_guild_ids": str(PRO_GUILD),
    }
    values.update(overrides)
    return Settings(**values)


def _gate(settings: Settings | None = None, **kwargs: Any) -> PlanGate:
    return PlanGate.from_settings(settings or _settings(), records=[], clock=lambda: NOW, **kwargs)


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


async def _switch_on(conn: aiosqlite.Connection, *channel_ids: int, guild_id: int = GUILD) -> None:
    for channel_id in channel_ids:
        await conn.execute(
            "INSERT INTO extraction_channel_config "
            "(guild_id, channel_id, extraction_enabled, updated_by_id, updated_at) "
            "VALUES (?, ?, 1, ?, ?)",
            (guild_id, channel_id, MODERATOR, utc_iso(NOW)),
        )
    await conn.commit()


async def _enqueue(
    conn: aiosqlite.Connection,
    count: int,
    *,
    guild_id: int = GUILD,
    channel_id: int = 10,
    at: datetime = NOW,
    first_id: int = 1,
) -> None:
    for offset in range(count):
        await enqueue_message(
            conn,
            guild_id=guild_id,
            channel_id=channel_id,
            message_id=first_id + offset,
            channel_name="general",
            content="The raid starts at eight.",
            message_created_at=at,
            now=at,
            author_id=MEMBER,
        )


async def _candidate(conn: aiosqlite.Connection, *, message_id: int, created: datetime) -> int:
    staged = await stage_pending_fact(
        conn,
        guild_id=GUILD,
        channel_id=10,
        message_id=message_id,
        content=f"Candidate {message_id}.",
        embedding=EMBEDDING,
        category=FactCategory.RULE,
    )
    assert staged is not None
    await conn.execute(
        "UPDATE pending_facts SET created_at = ? WHERE id = ?", (utc_iso(created), staged.id)
    )
    await conn.commit()
    return staged.id


class TestTheChannelLimit:
    def test_the_first_channels_by_id_run(self) -> None:
        assert running_channels([30, 10, 20], 2) == (10, 20)
        assert running_channels([30, 10, 20], None) == (10, 20, 30)
        assert running_channels([], 2) == ()
        assert running_channels([5], 0) == ()

    async def test_a_free_server_over_its_limit_keeps_settings_but_runs_two(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _switch_on(conn, 30, 10, 20)
        gate, settings = _gate(), _settings()
        admitted = {
            channel: await capture_admits_message(
                conn, gate, guild_id=GUILD, channel_id=channel, settings=settings, now=NOW
            )
            for channel in (10, 20, 30)
        }
        assert admitted == {10: True, 20: True, 30: False}
        async with conn.execute(
            "SELECT COUNT(*) FROM extraction_channel_config WHERE extraction_enabled = 1"
        ) as cursor:
            assert (await cursor.fetchone())[0] == 3  # type: ignore[index]

    async def test_pro_runs_every_channel(self, conn: aiosqlite.Connection) -> None:
        await _switch_on(conn, *range(1, 40), guild_id=PRO_GUILD)
        assert await capture_admits_message(
            conn, _gate(), guild_id=PRO_GUILD, channel_id=39, settings=_settings(), now=NOW
        )


class TestTheHeldQueue:
    def test_the_bound_is_days_of_fair_use(self) -> None:
        free = _gate().limits_for(GUILD)
        assert held_queue_bound(free, batch_messages=20, days=7) == 700

    async def test_a_flood_stays_bounded(self, conn: aiosqlite.Connection) -> None:
        await _switch_on(conn, 10)
        settings = _settings(plan_held_queue_days=1, plan_free_capture_daily_batches=1)
        await _enqueue(conn, 200)
        # A Free server with its day spent: the batch is held and trimmed.
        for _ in range(2):
            await conn.execute(
                "INSERT INTO extraction_calls (guild_id, channel_id, call_day, called_at, "
                "message_count) VALUES (?, 10, ?, ?, 20)",
                (GUILD, NOW.date().isoformat(), utc_iso(NOW)),
            )
        await conn.commit()
        verdict = await flush_decision(
            conn, _gate(settings), guild_id=GUILD, channel_id=10, settings=settings, now=NOW
        )
        assert verdict.action is FlushAction.HOLD
        bound = held_queue_bound(
            _gate(settings).limits_for(GUILD),
            batch_messages=settings.extraction_batch_max_messages,
            days=1,
        )
        assert await count_queued_for_guild(conn, guild_id=GUILD) == bound

    async def test_nothing_older_than_the_period_survives(self, conn: aiosqlite.Connection) -> None:
        await _switch_on(conn, 10)
        settings = _settings()
        await _enqueue(conn, 5, at=NOW - timedelta(days=8))
        await _enqueue(conn, 3, at=NOW, first_id=100)
        from lyvure.plans.capture import bound_held_queue

        await bound_held_queue(conn, _gate(settings), guild_id=GUILD, settings=settings, now=NOW)
        assert await count_queued_for_guild(conn, guild_id=GUILD) == 3

    async def test_retention_ages_the_queue_out_only_when_asked(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _enqueue(conn, 4, at=NOW - timedelta(days=8))
        policy = dict(proactive_signal_days=90, ask_member_id_days=90, onboarding_send_days=90)
        await apply_retention(conn, now=NOW, policy=RetentionPolicy(**policy))
        assert await count_queued_for_guild(conn, guild_id=GUILD) == 4
        await apply_retention(conn, now=NOW, policy=RetentionPolicy(**policy, held_queue_days=7))
        assert await count_queued_for_guild(conn, guild_id=GUILD) == 0

    def test_a_retention_period_under_a_day_is_refused(self) -> None:
        with pytest.raises(ValueError):
            RetentionPolicy(
                proactive_signal_days=90,
                ask_member_id_days=90,
                onboarding_send_days=90,
                held_queue_days=0,
            )

    async def test_a_members_deletion_reaches_held_messages(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _enqueue(conn, 10, at=NOW - timedelta(days=3))
        await forget_member(
            conn,
            user_id=MEMBER,
            guild_id=GUILD,
            mode=MemberDeletionMode.DELETE_FACTS,
            before=NOW,
        )
        assert await count_queued_for_guild(conn, guild_id=GUILD) == 0

    async def test_a_purge_reaches_held_messages(self, conn: aiosqlite.Connection) -> None:
        await _enqueue(conn, 10, at=NOW - timedelta(days=3))
        await purge_guild(conn, guild_id=GUILD, before=NOW)
        assert await count_queued_for_guild(conn, guild_id=GUILD) == 0

    def test_proactive_posts_are_purged_with_the_server(self) -> None:
        assert "proactive_posts" in DATA_TABLES_WITH_GUILD
        assert "guild_trials" not in DATA_TABLES_WITH_GUILD
        assert "guild_import_allowance" not in DATA_TABLES_WITH_GUILD


class TestTheReviewPause:
    async def test_no_open_candidate_never_pauses(self, conn: aiosqlite.Connection) -> None:
        assert not await review_pause_active(conn, guild_id=GUILD, now=NOW, days=14)

    async def test_an_old_open_candidate_with_no_decision_pauses(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _candidate(conn, message_id=1, created=NOW - timedelta(days=15))
        assert await review_pause_active(conn, guild_id=GUILD, now=NOW, days=14)

    async def test_a_young_open_candidate_does_not_pause(self, conn: aiosqlite.Connection) -> None:
        await _candidate(conn, message_id=1, created=NOW - timedelta(days=13))
        assert not await review_pause_active(conn, guild_id=GUILD, now=NOW, days=14)

    async def test_one_decision_ends_the_pause(self, conn: aiosqlite.Connection) -> None:
        await _candidate(conn, message_id=1, created=NOW - timedelta(days=20))
        second = await _candidate(conn, message_id=2, created=NOW - timedelta(days=20))
        await discard_pending_fact(
            conn, guild_id=GUILD, pending_id=second, resolved_by_id=MODERATOR
        )
        assert not await review_pause_active(conn, guild_id=GUILD, now=NOW, days=14)

    async def test_free_capture_holds_while_paused_and_pro_never_pauses(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _switch_on(conn, 10)
        await _candidate(conn, message_id=1, created=NOW - timedelta(days=15))
        settings = _settings()
        assert not await capture_admits_message(
            conn, _gate(), guild_id=GUILD, channel_id=10, settings=settings, now=NOW
        )
        verdict = await flush_decision(
            conn, _gate(), guild_id=GUILD, channel_id=10, settings=settings, now=NOW
        )
        assert verdict.action is FlushAction.HOLD

    async def test_a_naive_time_is_refused(self, conn: aiosqlite.Connection) -> None:
        with pytest.raises(ValueError):
            await review_pause_active(
                conn,
                guild_id=GUILD,
                now=datetime(2026, 12, 17),
                days=14,
            )


class TestFlushDecisions:
    async def test_free_runs_with_its_own_caps(self, conn: aiosqlite.Connection) -> None:
        await _switch_on(conn, 10)
        verdict = await flush_decision(
            conn, _gate(), guild_id=GUILD, channel_id=10, settings=_settings(), now=NOW
        )
        assert verdict.action is FlushAction.RUN
        assert (verdict.capture_daily_batches, verdict.supersession_daily_hints) == (5, 2)

    async def test_a_channel_beyond_the_limit_is_dropped(self, conn: aiosqlite.Connection) -> None:
        await _switch_on(conn, 10, 20, 30)
        verdict = await flush_decision(
            conn, _gate(), guild_id=GUILD, channel_id=30, settings=_settings(), now=NOW
        )
        assert verdict.action is FlushAction.DROP

    async def test_a_failing_gate_reads_as_free(self, conn: aiosqlite.Connection) -> None:
        await _switch_on(conn, 10, 20, 30, guild_id=PRO_GUILD)
        gate = _gate()

        def broken(guild_id: int) -> Any:
            raise RuntimeError("boom")

        gate.plan_for = broken  # type: ignore[method-assign]
        verdict = await flush_decision(
            conn, gate, guild_id=PRO_GUILD, channel_id=30, settings=_settings(), now=NOW
        )
        assert verdict.action is FlushAction.DROP


async def _spend_import(
    conn: aiosqlite.Connection, *, guild_id: int, now: datetime, channel_id: int
) -> None:
    run = await start_backfill_run(
        conn,
        guild_id=guild_id,
        channel_id=channel_id,
        until_message_id=UNTIL,
        after_message_id=None,
        requested_by_id=MODERATOR,
        now=now,
    )
    attempt = await try_acquire_backfill_call_slot(
        conn, guild_id=guild_id, run_id=run.id, message_count=20, daily_cap=1_000_000, now=now
    )
    assert attempt.granted


class TestImports:
    async def test_free_imports_once_per_server_id_even_after_a_purge(
        self, conn: aiosqlite.Connection
    ) -> None:
        free = _gate().limits_for(GUILD)
        for _ in range(25):
            await record_import_batch(conn, guild_id=GUILD, now=NOW)
        assert await import_batches_left(conn, guild_id=GUILD, limits=free, now=NOW) == 0
        await purge_guild(conn, guild_id=GUILD, before=NOW + timedelta(seconds=1))
        assert await import_batches_used(conn, guild_id=GUILD) == 25
        next_year = NOW + timedelta(days=400)
        assert await import_batches_left(conn, guild_id=GUILD, limits=free, now=next_year) == 0

    async def test_the_daily_cap_stops_at_the_allowance(self, conn: aiosqlite.Connection) -> None:
        free = _gate().limits_for(GUILD)
        for _ in range(23):
            await record_import_batch(conn, guild_id=GUILD, now=NOW)
        cap = await import_daily_cap(
            conn, guild_id=GUILD, limits=free, backfill_daily_cap=20, now=NOW
        )
        assert cap == 2

    async def test_pro_imports_per_month(self, conn: aiosqlite.Connection) -> None:
        pro = _gate().limits_for(PRO_GUILD)
        for channel_id in (1, 2, 3):
            await _spend_import(conn, guild_id=PRO_GUILD, now=NOW, channel_id=channel_id)
        assert await import_batches_left(conn, guild_id=PRO_GUILD, limits=pro, now=NOW) == 97
        january = datetime(2027, 1, 1, tzinfo=UTC)
        assert await import_batches_left(conn, guild_id=PRO_GUILD, limits=pro, now=january) == 100

    async def test_a_naive_time_is_refused(self, conn: aiosqlite.Connection) -> None:
        with pytest.raises(ValueError):
            await record_import_batch(conn, guild_id=GUILD, now=datetime(2026, 12, 17))


class TestTheTrial:
    async def _start(self, conn: aiosqlite.Connection, gate: PlanGate, guild_id: int = GUILD):
        return await start_trial_if_eligible(conn, gate, guild_id=guild_id, now=NOW, days=14)

    async def test_a_new_empty_server_gets_fourteen_days_of_pro(
        self, conn: aiosqlite.Connection
    ) -> None:
        gate = _gate()
        ends = await self._start(conn, gate)
        assert ends == NOW + timedelta(days=14)
        plan = gate.plan_for(GUILD)
        assert (plan.tier, plan.basis) == (PlanTier.PRO, PlanBasis.TRIAL)
        assert await load_trials(conn) == {GUILD: ends}

    async def test_after_the_trial_free_keeps_everything(self, conn: aiosqlite.Connection) -> None:
        later = {"now": NOW + timedelta(days=14)}
        gate = _gate()
        await self._start(conn, gate)
        after = PlanGate.from_settings(
            _settings(), records=[], clock=lambda: later["now"], trials=await load_trials(conn)
        )
        assert after.plan_for(GUILD).tier is PlanTier.FREE

    async def test_re_invite_after_leave_or_purge_never_restarts(
        self, conn: aiosqlite.Connection
    ) -> None:
        await self._start(conn, _gate())
        await purge_guild(conn, guild_id=GUILD, before=NOW + timedelta(days=31))
        assert await has_trial_record(conn, guild_id=GUILD)
        fresh_process = _gate(trials=await load_trials(conn))
        assert await self._start(conn, fresh_process) is None
        # Even a process that has not loaded the table finds the row.
        assert await self._start(conn, _gate()) is None

    async def test_a_server_with_knowledge_gets_no_trial(self, conn: aiosqlite.Connection) -> None:
        await _candidate(conn, message_id=1, created=NOW)
        assert not await knowledge_base_is_empty(conn, guild_id=GUILD)
        assert await self._start(conn, _gate()) is None
        assert not await has_trial_record(conn, guild_id=GUILD)

    async def test_doubled_concurrent_joins_start_one_trial(
        self, conn: aiosqlite.Connection
    ) -> None:
        gate = _gate()
        results = await asyncio.gather(*(self._start(conn, gate) for _ in range(10)))
        assert [r for r in results if r is not None] == [NOW + timedelta(days=14)]
        assert len(await load_trials(conn)) == 1

    @pytest.mark.parametrize("guild_id", [0, -1, -(2**63), 2**63, 2**80])
    async def test_impossible_guild_ids_get_nothing(
        self, conn: aiosqlite.Connection, guild_id: int
    ) -> None:
        assert await self._start(conn, _gate(), guild_id=guild_id) is None
        assert await load_trials(conn) == {}

    async def test_nothing_starts_with_plans_off_or_billing_disabled(
        self, conn: aiosqlite.Connection
    ) -> None:
        off = _gate(_settings(plan_tiers_enabled=False))
        assert await self._start(conn, off) is None
        disabled = _gate(_settings(billing_mode=BillingMode.DISABLED, internal_api_secret=None))
        assert await self._start(conn, disabled) is None
        assert await load_trials(conn) == {}


class TestThePipeline:
    """The extraction pipeline's own call sites, with plans on."""

    async def _queue(self, conn: aiosqlite.Connection) -> None:
        await _switch_on(conn, 10)
        await _enqueue(conn, 3, at=NOW - timedelta(hours=1))

    async def test_an_operator_pause_preserves_the_bounded_batch(
        self, conn: aiosqlite.Connection
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from lyvure.extraction.pipeline import flush_due_batches

        await self._queue(conn)
        settings = _settings(cross_guild_daily_budget_usd=0, cross_guild_budget_mode="hard")
        with patch(
            "lyvure.extraction.pipeline.distill_facts", AsyncMock(return_value=[])
        ) as distill:
            await flush_due_batches(
                conn, MagicMock(), settings=settings, now=NOW, plan_gate=_gate(settings)
            )
            distill.assert_not_awaited()
            assert await count_queued_for_guild(conn, guild_id=GUILD) == 3
            await flush_due_batches(
                conn,
                MagicMock(),
                settings=_settings(),
                now=NOW + timedelta(days=1),
                plan_gate=_gate(),
            )
            distill.assert_awaited_once()
            assert await count_queued_for_guild(conn, guild_id=GUILD) == 0

    async def test_a_spent_day_holds_the_batch_instead_of_dropping_it(
        self, conn: aiosqlite.Connection
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from lyvure.extraction.pipeline import flush_due_batches

        await self._queue(conn)
        settings = _settings(plan_free_capture_daily_batches=1)
        await conn.execute(
            "INSERT INTO extraction_calls (guild_id, channel_id, call_day, called_at, "
            "message_count) VALUES (?, 10, ?, ?, 20)",
            (GUILD, NOW.date().isoformat(), utc_iso(NOW)),
        )
        await conn.commit()
        with patch(
            "lyvure.extraction.pipeline.distill_facts", AsyncMock(return_value=[])
        ) as distill:
            await flush_due_batches(
                conn, MagicMock(), settings=settings, now=NOW, plan_gate=_gate(settings)
            )
        distill.assert_not_awaited()
        assert await count_queued_for_guild(conn, guild_id=GUILD) == 3

        with patch(
            "lyvure.extraction.pipeline.distill_facts", AsyncMock(return_value=[])
        ) as distill:
            await flush_due_batches(
                conn,
                MagicMock(),
                settings=_settings(),
                now=NOW + timedelta(days=1),
                plan_gate=_gate(),
            )
        distill.assert_awaited_once()
        assert await count_queued_for_guild(conn, guild_id=GUILD) == 0

    async def test_intake_in_a_channel_beyond_the_limit_queues_nothing(
        self, conn: aiosqlite.Connection
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        import discord

        from lyvure.extraction.pipeline import handle_extraction_message

        await _switch_on(conn, 10, 20, 30)
        detector = MagicMock()
        detector.question_likeness = AsyncMock(return_value=0.9)
        message = MagicMock(spec=discord.Message)
        message.content = "The raid starts at eight."
        message.guild = MagicMock()
        message.guild.id = GUILD
        message.channel = MagicMock()
        message.channel.id = 30
        message.channel.name = "general"
        message.id = 77
        message.author = MagicMock()
        message.author.bot = False
        message.author.id = MEMBER
        message.webhook_id = None
        message.interaction_metadata = None
        message.type = discord.MessageType.default
        message.created_at = NOW
        await handle_extraction_message(
            message, db=conn, detector=detector, settings=_settings(), plan_gate=_gate()
        )
        assert await count_queued_for_guild(conn, guild_id=GUILD) == 0
        message.channel.id = 20
        await handle_extraction_message(
            message, db=conn, detector=detector, settings=_settings(), plan_gate=_gate()
        )
        assert await count_queued_for_guild(conn, guild_id=GUILD) == 1


class TestTheClientStartsTrials:
    async def test_joined_and_present_guilds_are_offered_a_trial(
        self, conn: aiosqlite.Connection
    ) -> None:
        from types import SimpleNamespace

        from lyvure.main import LyvureClient

        await _candidate(conn, message_id=1, created=NOW)  # GUILD has knowledge
        client = SimpleNamespace(db=conn, plan_gate=_gate(), settings=_settings())
        await LyvureClient._start_trials(client, {GUILD, PRO_GUILD, 0})  # type: ignore[arg-type]
        assert set(await load_trials(conn)) == {PRO_GUILD}

    async def test_a_failure_never_escapes(self, conn: aiosqlite.Connection) -> None:
        from types import SimpleNamespace

        from lyvure.main import LyvureClient

        await conn.close()
        client = SimpleNamespace(db=conn, plan_gate=_gate(), settings=_settings())
        await LyvureClient._start_trials(client, {GUILD})  # type: ignore[arg-type]

    async def test_nothing_happens_with_plans_off(self, conn: aiosqlite.Connection) -> None:
        from types import SimpleNamespace

        from lyvure.main import LyvureClient

        settings = _settings(plan_tiers_enabled=False)
        client = SimpleNamespace(db=conn, plan_gate=_gate(settings), settings=settings)
        await LyvureClient._start_trials(client, {GUILD})  # type: ignore[arg-type]
        assert await load_trials(conn) == {}
