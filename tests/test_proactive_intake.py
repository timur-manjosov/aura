"""Counting what happens to messages before the proactive gate, and following threads (6c)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest

from lyvure.billing import PlanGate
from lyvure.config import BillingMode, Settings
from lyvure.db.deletion import RetentionPolicy, apply_retention, purge_guild
from lyvure.db.proactive_channel_config import set_channel_enabled
from lyvure.db.proactive_intake import IntakeReason, add_intake_counts
from lyvure.db.proactive_posts import record_proactive_post
from lyvure.db.proactive_state import try_acquire_escalation_slot
from lyvure.db.repository import init_schema
from lyvure.proactive.channels import governing_channel_id
from lyvure.proactive.grace import GraceRegistry
from lyvure.proactive.intake import IntakeCounter
from lyvure.proactive.listener import _still_fresh_enough_for_synthesis, handle_message
from lyvure.proactive.responder import ProactiveResponseOutcome

GUILD = 100000000000000001
OTHER_GUILD = 200000000000000002
CHANNEL = 300000000000000003
THREAD = 400000000000000004
T0 = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)


@pytest.fixture
async def conn() -> Iterator[aiosqlite.Connection]:
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection  # type: ignore[misc]
    await connection.close()


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "discord_token": "fake-token",
        "llm_api_key": None,
        "synthesis_model": None,
        "proactive_model": None,
        "proactive_grace_period_seconds": 0.0,
    }
    values.update(overrides)
    return Settings(**values)


def _thread(*, kind: discord.ChannelType = discord.ChannelType.public_thread) -> MagicMock:
    thread = MagicMock(spec=discord.Thread)
    thread.id = THREAD
    thread.parent_id = CHANNEL
    thread.type = kind
    return thread


def _message(*, channel: object | None = None, guild_id: int = GUILD) -> MagicMock:
    message = MagicMock(spec=discord.Message)
    message.content = "where are the rules?"
    message.guild = MagicMock()
    message.guild.id = guild_id
    if channel is None:
        channel = MagicMock()
        channel.id = CHANNEL
    message.channel = channel
    message.id = 900000000000000009
    message.author = MagicMock()
    message.author.bot = False
    message.author.id = 4242
    message.webhook_id = None
    message.interaction_metadata = None
    message.type = discord.MessageType.default
    message.created_at = T0
    return message


async def _enable(conn: aiosqlite.Connection, channel_id: int = CHANNEL) -> None:
    await set_channel_enabled(
        conn, guild_id=GUILD, channel_id=channel_id, enabled=True, updated_by_id=1
    )


async def _handle(
    conn: aiosqlite.Connection,
    message: MagicMock,
    *,
    settings: Settings | None = None,
    gate: PlanGate | None = None,
    intake: IntakeCounter,
    escalate: bool = False,
) -> tuple[AsyncMock, AsyncMock]:
    decision = MagicMock(would_escalate=escalate)
    respond = AsyncMock(return_value=ProactiveResponseOutcome(answers_question=None, posted=False))
    with (
        patch("lyvure.proactive.listener.evaluate_message", AsyncMock(return_value=decision)) as ev,
        patch("lyvure.proactive.listener.record_signal", AsyncMock()),
        patch("lyvure.proactive.listener.update_synthesis_outcome", AsyncMock()),
        patch("lyvure.proactive.listener._wait_then_respond", respond),
    ):
        await handle_message(
            message,
            db=conn,
            detector=MagicMock(),
            model=MagicMock(),
            config=MagicMock(),
            settings=settings or _settings(),
            grace_registry=GraceRegistry(),
            plan_gate=gate or PlanGate.unenforced(),
            intake=intake,
        )
    return ev, respond


def _reasons(intake: IntakeCounter) -> dict[IntakeReason, int]:
    totals: dict[IntakeReason, int] = {}
    for (_guild, _day, reason), count in intake.pending().items():
        totals[reason] = totals.get(reason, 0) + count
    return totals


class TestGoverningChannel:
    def test_a_plain_channel_governs_itself(self) -> None:
        channel = MagicMock()
        channel.id = CHANNEL
        assert governing_channel_id(channel, follow_threads=False) == CHANNEL
        assert governing_channel_id(channel, follow_threads=True) == CHANNEL

    def test_a_thread_is_not_followed_unless_switched_on(self) -> None:
        assert governing_channel_id(_thread(), follow_threads=False) is None
        assert governing_channel_id(_thread(), follow_threads=True) == CHANNEL
        news = _thread(kind=discord.ChannelType.news_thread)
        assert governing_channel_id(news, follow_threads=True) == CHANNEL

    def test_a_private_thread_is_never_followed(self) -> None:
        private = _thread(kind=discord.ChannelType.private_thread)
        assert governing_channel_id(private, follow_threads=True) is None


class TestTheListenerCountsEveryOutcome:
    async def test_a_switched_off_channel(self, conn: aiosqlite.Connection) -> None:
        intake = IntakeCounter()
        evaluate, _ = await _handle(conn, _message(), intake=intake)
        evaluate.assert_not_called()
        assert _reasons(intake) == {IntakeReason.CHANNEL_OFF: 1}

    async def test_a_classified_message(self, conn: aiosqlite.Connection) -> None:
        await _enable(conn)
        intake = IntakeCounter()
        evaluate, _ = await _handle(conn, _message(), intake=intake)
        evaluate.assert_awaited_once()
        assert _reasons(intake) == {IntakeReason.CLASSIFIED: 1}

    async def test_a_thread_under_a_switched_on_channel_is_counted_as_lost(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _enable(conn)
        intake = IntakeCounter()
        evaluate, _ = await _handle(conn, _message(channel=_thread()), intake=intake)
        evaluate.assert_not_called()
        assert _reasons(intake) == {IntakeReason.THREAD_NOT_FOLLOWED: 1}

    async def test_a_thread_under_a_switched_off_channel_is_just_off(
        self, conn: aiosqlite.Connection
    ) -> None:
        intake = IntakeCounter()
        await _handle(conn, _message(channel=_thread()), intake=intake)
        assert _reasons(intake) == {IntakeReason.CHANNEL_OFF: 1}

    async def test_a_followed_thread_reaches_the_gate_under_its_parents_cooldown(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _enable(conn)
        intake = IntakeCounter()
        evaluate, respond = await _handle(
            conn,
            _message(channel=_thread()),
            settings=_settings(proactive_follow_threads=True),
            intake=intake,
            escalate=True,
        )
        assert evaluate.await_args.kwargs["channel_id"] == CHANNEL
        assert respond.await_args.kwargs["config_channel_id"] == CHANNEL
        assert _reasons(intake) == {IntakeReason.CLASSIFIED: 1}

    async def test_a_thread_question_is_stale_once_its_parent_escalated_again(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _enable(conn)
        for offset, message_id in ((0, 1), (60, 2)):
            attempt = await try_acquire_escalation_slot(
                conn,
                guild_id=GUILD,
                channel_id=CHANNEL,
                message_id=message_id,
                cooldown_seconds=0,
                daily_cap=10,
                now=T0 + timedelta(seconds=offset),
            )
            assert attempt.granted
        fresh = {
            message_id: await _still_fresh_enough_for_synthesis(
                conn,
                guild_id=GUILD,
                channel_id=THREAD,
                message_id=message_id,
                plan_gate=PlanGate.unenforced(),
                config_channel_id=CHANNEL,
            )
            for message_id in (1, 2)
        }
        assert fresh == {1: False, 2: True}

    async def test_a_followed_private_thread_still_stops(self, conn: aiosqlite.Connection) -> None:
        await _enable(conn)
        intake = IntakeCounter()
        evaluate, _ = await _handle(
            conn,
            _message(channel=_thread(kind=discord.ChannelType.private_thread)),
            settings=_settings(proactive_follow_threads=True),
            intake=intake,
        )
        evaluate.assert_not_called()
        assert _reasons(intake) == {IntakeReason.THREAD_NOT_FOLLOWED: 1}

    async def test_a_plan_without_proactive_relief_is_counted(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _enable(conn)
        settings = _settings(
            billing_mode=BillingMode.ENFORCED,
            internal_api_secret="s" * 40,
            plan_tiers_enabled=True,
        )
        intake = IntakeCounter()
        evaluate, _ = await _handle(
            conn,
            _message(),
            settings=settings,
            gate=PlanGate.from_settings(settings, records=[]),
            intake=intake,
        )
        evaluate.assert_not_called()
        assert _reasons(intake) == {IntakeReason.PLAN_EXCLUDES: 1}

    async def test_a_used_up_month_is_counted(self, conn: aiosqlite.Connection) -> None:
        await _enable(conn)
        settings = _settings(
            billing_mode=BillingMode.ENFORCED,
            internal_api_secret="s" * 40,
            plan_tiers_enabled=True,
            billing_complimentary_guild_ids=str(GUILD),
            plan_pro_monthly_answers=1,
        )
        await record_proactive_post(conn, guild_id=GUILD, now=datetime.now(UTC))
        intake = IntakeCounter()
        evaluate, _ = await _handle(
            conn,
            _message(),
            settings=settings,
            gate=PlanGate.from_settings(settings, records=[]),
            intake=intake,
        )
        evaluate.assert_not_called()
        assert _reasons(intake) == {IntakeReason.MONTHLY_QUOTA: 1}

    async def test_a_legacy_non_pro_guild_is_counted(self, conn: aiosqlite.Connection) -> None:
        await _enable(conn)
        settings = _settings(billing_mode=BillingMode.ENFORCED, internal_api_secret="s" * 40)
        intake = IntakeCounter()
        evaluate, _ = await _handle(
            conn,
            _message(),
            settings=settings,
            gate=PlanGate.from_settings(settings, records=[]),
            intake=intake,
        )
        evaluate.assert_not_called()
        assert _reasons(intake) == {IntakeReason.PLAN_EXCLUDES: 1}

    async def test_a_broken_counter_never_breaks_the_pipeline(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _enable(conn)
        intake = IntakeCounter()
        with patch.object(intake, "flush_if_due", AsyncMock(side_effect=RuntimeError("db"))):
            evaluate, _ = await _handle(conn, _message(), intake=intake)
        # The listener's catch-all keeps the gateway safe; the message is lost
        # for this once, which is the documented fail-closed direction.
        evaluate.assert_not_called()


class TestTheCounter:
    def test_counts_per_guild_day_and_reason(self) -> None:
        intake = IntakeCounter()
        intake.note(GUILD, IntakeReason.CLASSIFIED, now=T0)
        intake.note(GUILD, IntakeReason.CLASSIFIED, now=T0)
        intake.note(GUILD, IntakeReason.CLASSIFIED, now=T0 + timedelta(days=1))
        intake.note(OTHER_GUILD, IntakeReason.CHANNEL_OFF, now=T0)
        assert intake.pending() == {
            (GUILD, "2026-12-18", IntakeReason.CLASSIFIED): 2,
            (GUILD, "2026-12-19", IntakeReason.CLASSIFIED): 1,
            (OTHER_GUILD, "2026-12-18", IntakeReason.CHANNEL_OFF): 1,
        }

    def test_the_day_is_the_utc_day(self) -> None:
        intake = IntakeCounter()
        late_in_berlin = datetime(2026, 12, 18, 23, 30, tzinfo=UTC) + timedelta(hours=0)
        intake.note(GUILD, IntakeReason.CLASSIFIED, now=late_in_berlin.astimezone())
        assert next(iter(intake.pending()))[1] == "2026-12-18"

    def test_a_naive_moment_is_dropped_not_raised(self) -> None:
        intake = IntakeCounter()
        intake.note(GUILD, IntakeReason.CLASSIFIED, now=datetime(2026, 12, 18))
        assert intake.pending() == {} and intake.dropped == 1

    def test_the_buffer_is_bounded(self) -> None:
        intake = IntakeCounter(max_keys=2)
        for guild in range(5):
            intake.note(guild, IntakeReason.CHANNEL_OFF, now=T0)
        intake.note(0, IntakeReason.CHANNEL_OFF, now=T0)  # an existing key still counts
        assert len(intake.pending()) == 2
        assert intake.dropped == 3
        assert intake.pending()[(0, "2026-12-18", IntakeReason.CHANNEL_OFF)] == 2

    def test_max_keys_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            IntakeCounter(max_keys=0)

    async def test_writes_at_most_once_per_interval(self, conn: aiosqlite.Connection) -> None:
        intake = IntakeCounter(flush_interval=timedelta(seconds=60))
        intake.note(GUILD, IntakeReason.CLASSIFIED, now=T0)
        await intake.flush_if_due(conn, now=T0)  # starts the clock only
        await intake.flush_if_due(conn, now=T0 + timedelta(seconds=59))
        assert await _stored(conn) == []
        await intake.flush_if_due(conn, now=T0 + timedelta(seconds=60))
        assert await _stored(conn) == [(GUILD, "2026-12-18", "classified", 1)]
        assert intake.pending() == {}

    async def test_a_clock_turned_back_flushes_rather_than_waits(
        self, conn: aiosqlite.Connection
    ) -> None:
        intake = IntakeCounter()
        await intake.flush_if_due(conn, now=T0)
        intake.note(GUILD, IntakeReason.CLASSIFIED, now=T0)
        await intake.flush_if_due(conn, now=T0 - timedelta(hours=1))
        assert await _stored(conn) == [(GUILD, "2026-12-18", "classified", 1)]

    async def test_repeated_writes_add_up(self, conn: aiosqlite.Connection) -> None:
        intake = IntakeCounter()
        for _ in range(3):
            intake.note(GUILD, IntakeReason.CHANNEL_OFF, now=T0)
            await intake.flush(conn, now=T0)
        assert await _stored(conn) == [(GUILD, "2026-12-18", "channel_off", 3)]

    async def test_a_failed_write_drops_the_batch_and_warns(
        self, conn: aiosqlite.Connection, caplog: pytest.LogCaptureFixture
    ) -> None:
        intake = IntakeCounter()
        intake.note(GUILD, IntakeReason.CHANNEL_OFF, now=T0)
        intake.note(GUILD, IntakeReason.CHANNEL_OFF, now=T0)
        await conn.close()
        await intake.flush(conn, now=T0)
        assert intake.pending() == {} and intake.dropped == 2
        assert "dropped" in caplog.text


async def _stored(conn: aiosqlite.Connection) -> list[tuple[Any, ...]]:
    async with conn.execute(
        "SELECT guild_id, day, reason, count FROM proactive_intake ORDER BY guild_id, day, reason"
    ) as cursor:
        return [tuple(row) for row in await cursor.fetchall()]


class TestTheTable:
    async def test_constraints_hold(self, conn: aiosqlite.Connection) -> None:
        with pytest.raises(aiosqlite.IntegrityError):
            await conn.execute(
                "INSERT INTO proactive_intake VALUES (1, '2026-12-18', 'free text', 1, 'x')"
            )
        with pytest.raises(aiosqlite.IntegrityError):
            await conn.execute(
                "INSERT INTO proactive_intake VALUES (1, '2026-12-18', 'classified', 0, 'x')"
            )

    async def test_non_positive_counts_and_an_empty_batch_write_nothing(
        self, conn: aiosqlite.Connection
    ) -> None:
        await add_intake_counts(conn, {}, now=T0)
        await add_intake_counts(conn, {(GUILD, "2026-12-18", IntakeReason.CLASSIFIED): 0}, now=T0)
        assert await _stored(conn) == []

    async def test_a_purge_removes_the_guild_and_only_it(self, conn: aiosqlite.Connection) -> None:
        await add_intake_counts(
            conn,
            {
                (GUILD, "2026-12-18", IntakeReason.CLASSIFIED): 4,
                (OTHER_GUILD, "2026-12-18", IntakeReason.CLASSIFIED): 2,
            },
            now=T0,
        )
        await purge_guild(conn, guild_id=GUILD, before=T0 + timedelta(minutes=1))
        assert await _stored(conn) == [(OTHER_GUILD, "2026-12-18", "classified", 2)]

    async def test_retention_removes_whole_days_before_the_cutoff(
        self, conn: aiosqlite.Connection
    ) -> None:
        await add_intake_counts(
            conn,
            {
                (GUILD, "2026-09-01", IntakeReason.CLASSIFIED): 1,
                (GUILD, "2026-12-01", IntakeReason.CLASSIFIED): 1,
            },
            now=T0,
        )
        policy = RetentionPolicy(
            proactive_signal_days=90, ask_member_id_days=2, onboarding_send_days=30
        )
        counts = await apply_retention(conn, now=T0, policy=policy)
        assert counts.rows.get("proactive_intake") == 1
        assert await _stored(conn) == [(GUILD, "2026-12-01", "classified", 1)]
