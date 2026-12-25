"""Tests for Stufe 6g's silent cooldown and counted retries on the escalation ledger.

A slot that ended without a post holds its channel only for the silent
cooldown; a posted, running or never-settled slot keeps the full cooldown.
Real SQLite, real concurrency, injected clocks -- the same standard as
tests/test_proactive_state.py, whose guarantees this must not weaken.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import aiosqlite
import pytest
from pydantic import ValidationError

from lyvure.config import Settings
from lyvure.db.proactive_state import (
    EscalationOutcome,
    mark_escalation_stood_down,
    record_extra_answer_call,
    try_acquire_escalation_slot,
    verify_escalation_schema,
)
from lyvure.db.repository import init_schema
from lyvure.proactive.gate import ProactiveGateConfig

GUILD = 100000000000000001
CHANNEL = 5551
NOON = datetime(2026, 7, 24, 12, 0, 0, tzinfo=UTC)
COOLDOWN = 900.0
SILENT = 60.0


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


async def _acquire(
    conn: aiosqlite.Connection,
    *,
    message_id: int,
    now: datetime,
    silent: float | None = SILENT,
    cap: int = 60,
    channel_id: int = CHANNEL,
):
    return await try_acquire_escalation_slot(
        conn,
        guild_id=GUILD,
        channel_id=channel_id,
        message_id=message_id,
        cooldown_seconds=COOLDOWN,
        daily_cap=cap,
        now=now,
        silent_cooldown_seconds=silent,
    )


class TestSilentSlotsHoldTheChannelBriefly:
    async def test_a_stood_down_slot_blocks_only_for_the_silent_cooldown(
        self, conn: aiosqlite.Connection
    ) -> None:
        assert (await _acquire(conn, message_id=1, now=NOON)).granted
        await mark_escalation_stood_down(
            conn, channel_id=CHANNEL, message_id=1, now=NOON + timedelta(seconds=20)
        )

        during = await _acquire(conn, message_id=2, now=NOON + timedelta(seconds=59))
        after = await _acquire(conn, message_id=3, now=NOON + timedelta(seconds=61))

        assert during.outcome is EscalationOutcome.COOLDOWN_ACTIVE
        assert 0 < during.cooldown_seconds_remaining <= SILENT
        assert after.granted

    async def test_a_running_or_posted_slot_keeps_the_full_cooldown(
        self, conn: aiosqlite.Connection
    ) -> None:
        assert (await _acquire(conn, message_id=1, now=NOON)).granted

        later = await _acquire(conn, message_id=2, now=NOON + timedelta(seconds=899))

        assert later.outcome is EscalationOutcome.COOLDOWN_ACTIVE
        assert (await _acquire(conn, message_id=3, now=NOON + timedelta(seconds=901))).granted

    async def test_a_posted_slot_after_a_silent_one_still_blocks_fully(
        self, conn: aiosqlite.Connection
    ) -> None:
        assert (await _acquire(conn, message_id=1, now=NOON)).granted
        await mark_escalation_stood_down(conn, channel_id=CHANNEL, message_id=1, now=NOON)
        assert (await _acquire(conn, message_id=2, now=NOON + timedelta(seconds=61))).granted

        blocked = await _acquire(conn, message_id=3, now=NOON + timedelta(seconds=500))

        assert blocked.outcome is EscalationOutcome.COOLDOWN_ACTIVE
        assert blocked.cooldown_seconds_remaining == pytest.approx(900 - (500 - 61))

    async def test_unset_silent_cooldown_is_the_old_behaviour(
        self, conn: aiosqlite.Connection
    ) -> None:
        assert (await _acquire(conn, message_id=1, now=NOON, silent=None)).granted
        await mark_escalation_stood_down(conn, channel_id=CHANNEL, message_id=1, now=NOON)

        blocked = await _acquire(conn, message_id=2, now=NOON + timedelta(seconds=899), silent=None)

        assert blocked.outcome is EscalationOutcome.COOLDOWN_ACTIVE

    async def test_silent_slots_still_count_against_the_daily_cap(
        self, conn: aiosqlite.Connection
    ) -> None:
        for index in range(3):
            moment = NOON + timedelta(seconds=120 * index)
            assert (await _acquire(conn, message_id=index, now=moment, cap=3)).granted
            await mark_escalation_stood_down(conn, channel_id=CHANNEL, message_id=index, now=moment)

        refused = await _acquire(conn, message_id=9, now=NOON + timedelta(hours=1), cap=3)

        assert refused.outcome is EscalationOutcome.DAILY_CAP_REACHED

    async def test_concurrent_messages_after_a_silence_get_one_slot(
        self, conn: aiosqlite.Connection
    ) -> None:
        assert (await _acquire(conn, message_id=1, now=NOON)).granted
        await mark_escalation_stood_down(conn, channel_id=CHANNEL, message_id=1, now=NOON)
        moment = NOON + timedelta(seconds=SILENT + 1)

        results = await asyncio.gather(
            *(_acquire(conn, message_id=100 + index, now=moment) for index in range(20))
        )

        assert sum(result.granted for result in results) == 1

    async def test_a_redelivered_message_is_still_a_duplicate_after_standing_down(
        self, conn: aiosqlite.Connection
    ) -> None:
        assert (await _acquire(conn, message_id=1, now=NOON)).granted
        await mark_escalation_stood_down(conn, channel_id=CHANNEL, message_id=1, now=NOON)

        again = await _acquire(conn, message_id=1, now=NOON + timedelta(hours=1))

        assert again.outcome is EscalationOutcome.ALREADY_ESCALATED


class TestMarking:
    async def test_marking_is_idempotent_and_keeps_the_first_moment(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _acquire(conn, message_id=1, now=NOON)
        await mark_escalation_stood_down(conn, channel_id=CHANNEL, message_id=1, now=NOON)
        await mark_escalation_stood_down(
            conn, channel_id=CHANNEL, message_id=1, now=NOON + timedelta(hours=2)
        )

        async with conn.execute("SELECT stood_down_at FROM proactive_escalations") as cursor:
            rows = await cursor.fetchall()

        assert rows == [("2026-07-24T12:00:00.000000+00:00",)]

    async def test_marking_a_missing_slot_changes_nothing(self, conn: aiosqlite.Connection) -> None:
        await mark_escalation_stood_down(conn, channel_id=CHANNEL, message_id=42, now=NOON)

        async with conn.execute("SELECT COUNT(*) FROM proactive_escalations") as cursor:
            assert await cursor.fetchone() == (0,)

    async def test_marking_refuses_a_naive_moment(self, conn: aiosqlite.Connection) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            await mark_escalation_stood_down(
                conn, channel_id=CHANNEL, message_id=1, now=datetime(2026, 7, 24, 12)
            )


class TestRefusedConfigurations:
    @pytest.mark.parametrize("silent", [-1.0, float("nan"), float("inf"), COOLDOWN + 1])
    async def test_the_ledger_refuses_an_impossible_silent_cooldown(
        self, conn: aiosqlite.Connection, silent: float
    ) -> None:
        with pytest.raises(ValueError, match="silent_cooldown_seconds"):
            await _acquire(conn, message_id=1, now=NOON, silent=silent)

    def test_settings_refuse_a_silent_cooldown_longer_than_the_cooldown(self) -> None:
        with pytest.raises(ValidationError, match="PROACTIVE_SILENT_COOLDOWN_SECONDS"):
            Settings(
                _env_file=None,
                discord_token="fake-token",
                proactive_cooldown_seconds=300,
                proactive_silent_cooldown_seconds=301,
            )

    def test_the_gate_config_refuses_it_too(self) -> None:
        with pytest.raises(ValidationError, match="silent_cooldown_seconds"):
            ProactiveGateConfig(
                question_threshold=-0.2,
                similarity_threshold=0.2,
                cooldown_seconds=300,
                silent_cooldown_seconds=301,
                daily_cap=60,
                cross_guild_daily_budget_usd=5,
                cross_guild_budget_mode="warn",
            )

    def test_settings_carry_it_to_the_gate(self) -> None:
        settings = Settings(
            _env_file=None, discord_token="fake-token", proactive_silent_cooldown_seconds=45
        )

        assert ProactiveGateConfig.from_settings(settings).silent_cooldown_seconds == 45


class TestExtraAnswerCalls:
    async def test_an_extra_call_is_counted_on_its_slot(self, conn: aiosqlite.Connection) -> None:
        await _acquire(conn, message_id=1, now=NOON)

        assert await record_extra_answer_call(
            conn,
            channel_id=CHANNEL,
            message_id=1,
            now=NOON,
            budget=Settings(_env_file=None, discord_token="fake-token"),
        )
        async with conn.execute("SELECT extra_answer_calls FROM proactive_escalations") as cursor:
            assert await cursor.fetchone() == (1,)

    async def test_no_slot_means_no_call(self, conn: aiosqlite.Connection) -> None:
        assert not await record_extra_answer_call(
            conn,
            channel_id=CHANNEL,
            message_id=7,
            now=NOON,
            budget=Settings(_env_file=None, discord_token="fake-token"),
        )


class TestMigration:
    async def test_an_older_table_gains_both_columns_and_keeps_its_rows(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "old.db"
        async with aiosqlite.connect(path) as old:
            await old.execute(
                "CREATE TABLE proactive_escalations (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "guild_id INTEGER NOT NULL, channel_id INTEGER NOT NULL, "
                "message_id INTEGER NOT NULL, escalated_at TEXT NOT NULL, "
                "escalation_day TEXT NOT NULL, UNIQUE (channel_id, message_id))"
            )
            await old.execute(
                "INSERT INTO proactive_escalations (guild_id, channel_id, message_id, "
                "escalated_at, escalation_day) VALUES (?, ?, 1, ?, '2026-07-24')",
                (GUILD, CHANNEL, "2026-07-24T12:00:00.000000+00:00"),
            )
            await old.commit()

        async with aiosqlite.connect(path) as migrated:
            await init_schema(migrated)
            await verify_escalation_schema(migrated)
            await verify_escalation_schema(migrated)
            blocked = await _acquire(migrated, message_id=2, now=NOON + timedelta(seconds=100))
            async with migrated.execute(
                "SELECT stood_down_at, extra_answer_calls FROM proactive_escalations"
            ) as cursor:
                rows = await cursor.fetchall()

        assert blocked.outcome is EscalationOutcome.COOLDOWN_ACTIVE
        assert rows == [(None, 0)]

    async def test_a_fresh_database_needs_no_migration(self, conn: aiosqlite.Connection) -> None:
        await verify_escalation_schema(conn)

        async with conn.execute("PRAGMA table_info(proactive_escalations)") as cursor:
            columns = [row[1] for row in await cursor.fetchall()]

        assert columns.count("stood_down_at") == 1
        assert columns.count("extra_answer_calls") == 1


class TestTheDefault:
    def test_the_default_is_sixty_seconds(self) -> None:
        settings = Settings(_env_file=None, discord_token="fake-token")

        assert settings.proactive_silent_cooldown_seconds == 60.0

    def test_a_short_cooldown_lowers_the_default_instead_of_failing(self) -> None:
        settings = Settings(
            _env_file=None, discord_token="fake-token", proactive_cooldown_seconds=20
        )

        assert settings.proactive_silent_cooldown_seconds == 20
