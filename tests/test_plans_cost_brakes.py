"""Stufe 6a, Part 4: the Free-wide daily brake, the monthly brake per server, and
the proactive pre-check that reads both.

Both brakes only ever take a model call away (the asker gets the free fact
list, proactive relief stays silent); neither ever refuses capture, the
digest or onboarding. A brake that cannot be read counts as engaged.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import aiosqlite
import pytest

from lyvure.billing import PlanGate
from lyvure.config import BillingMode, Settings
from lyvure.db.ask_state import try_acquire_ask_call_slot
from lyvure.db.cross_guild_budget import Ledger, cost_per_call_usd
from lyvure.db.proactive_posts import record_proactive_post
from lyvure.db.repository import init_schema
from lyvure.plans.answers import AnswerBrake, answer_brake, proactive_answer_allowed
from lyvure.plans.cost_brake import (
    MonthBrakeAlarm,
    free_daily_spend_usd,
    guild_month_cost_eur,
)

FREE_A = 100000000000000001
FREE_B = 100000000000000002
PRO = 200000000000000002
PLUS = 300000000000000003
NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "discord_token": "t",
        "billing_mode": BillingMode.ENFORCED,
        "internal_api_secret": "s" * 40,
        "plan_tiers_enabled": True,
        "billing_complimentary_guild_ids": str(PRO),
        "billing_complimentary_plus_guild_ids": str(PLUS),
    }
    values.update(overrides)
    return Settings(**values)


def _gate(settings: Settings) -> PlanGate:
    return PlanGate.from_settings(settings, records=[], clock=lambda: NOW)


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


async def _asks(conn: aiosqlite.Connection, guild_id: int, count: int, now: datetime = NOW) -> None:
    for user_id in range(count):
        attempt = await try_acquire_ask_call_slot(
            conn, guild_id=guild_id, user_id=user_id, guild_cap=10**6, user_cap=None, now=now
        )
        assert attempt.granted


async def _brake(conn: aiosqlite.Connection, settings: Settings, guild_id: int) -> AnswerBrake:
    gate = _gate(settings)
    return await answer_brake(
        conn,
        gate,
        guild_id=guild_id,
        limits=gate.limits_for(guild_id),
        settings=settings,
        now=NOW,
    )


class TestTheCeilingCosts:
    def test_the_agreed_ceilings(self) -> None:
        assert cost_per_call_usd(Ledger.ASK) == 0.0158
        assert cost_per_call_usd(Ledger.PROACTIVE) == 0.0173
        assert cost_per_call_usd(Ledger.EXTRACTION) == 0.0078
        assert cost_per_call_usd(Ledger.SUPERSESSION) == 0.0095
        assert cost_per_call_usd(Ledger.BACKFILL) == 0.0078


class TestTheFreeDailyBrake:
    async def test_only_free_guilds_are_summed(self, conn: aiosqlite.Connection) -> None:
        await _asks(conn, FREE_A, 2)
        await _asks(conn, PRO, 50)
        spend = await free_daily_spend_usd(conn, _gate(_settings()), now=NOW)
        assert spend == pytest.approx(2 * 0.0158)

    async def test_free_stops_together_and_pro_is_unaffected(
        self, conn: aiosqlite.Connection
    ) -> None:
        settings = _settings(free_global_daily_budget_usd=0.03)
        await _asks(conn, FREE_A, 2)
        assert await _brake(conn, settings, FREE_B) is AnswerBrake.FREE_DAILY_BUDGET
        assert await _brake(conn, settings, PRO) is AnswerBrake.NONE
        assert await _brake(conn, settings, PLUS) is AnswerBrake.NONE

    async def test_under_the_budget_nothing_is_braked(self, conn: aiosqlite.Connection) -> None:
        await _asks(conn, FREE_A, 2)
        assert await _brake(conn, _settings(), FREE_A) is AnswerBrake.NONE

    async def test_a_zero_budget_brakes_free_from_the_start(
        self, conn: aiosqlite.Connection
    ) -> None:
        settings = _settings(free_global_daily_budget_usd=0.0)
        assert await _brake(conn, settings, FREE_A) is AnswerBrake.FREE_DAILY_BUDGET

    async def test_the_next_utc_day_starts_fresh(self, conn: aiosqlite.Connection) -> None:
        await _asks(conn, FREE_A, 2, now=NOW - timedelta(days=1))
        settings = _settings(free_global_daily_budget_usd=0.03)
        assert await _brake(conn, settings, FREE_A) is AnswerBrake.NONE


class TestTheMonthlyBrake:
    async def test_typical_costs_are_summed_per_month(self, conn: aiosqlite.Connection) -> None:
        await _asks(conn, PRO, 10)
        await _asks(conn, PRO, 5, now=datetime(2026, 11, 30, 23, 59, tzinfo=UTC))
        cost = await guild_month_cost_eur(conn, guild_id=PRO, settings=_settings(), now=NOW)
        assert cost == pytest.approx(10 * 0.00144)

    async def test_above_the_line_answers_stop_for_the_month(
        self, conn: aiosqlite.Connection, caplog: pytest.LogCaptureFixture
    ) -> None:
        settings = _settings(plan_pro_full_use_cost_eur=0.01, plan_cost_brake_factor=1.0)
        await _asks(conn, PRO, 7)  # 7 x 0.00144 = 0.01008 > 0.01
        with caplog.at_level(logging.ERROR, logger="lyvure.plans.cost_brake"):
            assert await _brake(conn, settings, PRO) is AnswerBrake.MONTHLY_COST
        assert not any(str(PRO) in record.getMessage() for record in caplog.records)

    async def test_at_the_line_nothing_is_braked(self, conn: aiosqlite.Connection) -> None:
        settings = _settings(plan_pro_full_use_cost_eur=0.00288, plan_cost_brake_factor=1.0)
        await _asks(conn, PRO, 2)  # exactly the line
        assert await _brake(conn, settings, PRO) is AnswerBrake.NONE

    def test_the_alarm_is_logged_once_per_guild_and_month(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        alarm = MonthBrakeAlarm()
        with caplog.at_level(logging.ERROR, logger="lyvure.plans.cost_brake"):
            first = alarm.note(guild_id=PRO, month="2026-12-01", cost_eur=9.0, threshold_eur=6.8)
            again = alarm.note(guild_id=PRO, month="2026-12-01", cost_eur=9.5, threshold_eur=6.8)
            next_month = alarm.note(
                guild_id=PRO, month="2027-01-01", cost_eur=9.0, threshold_eur=6.8
            )
        assert (first, again, next_month) == (True, False, True)
        assert len(caplog.records) == 2
        assert all(str(PRO) not in record.getMessage() for record in caplog.records)


class TestTheProactivePreCheck:
    async def _allowed(self, conn: aiosqlite.Connection, settings: Settings, guild_id: int) -> bool:
        return await proactive_answer_allowed(
            conn, _gate(settings), guild_id=guild_id, settings=settings, now=NOW
        )

    async def test_free_has_no_proactive_relief(self, conn: aiosqlite.Connection) -> None:
        assert not await self._allowed(conn, _settings(), FREE_A)

    async def test_pro_may_until_the_month_is_used(self, conn: aiosqlite.Connection) -> None:
        settings = _settings(plan_pro_monthly_answers=3)
        assert await self._allowed(conn, settings, PRO)
        await _asks(conn, PRO, 2)
        await record_proactive_post(conn, guild_id=PRO, now=NOW)
        assert not await self._allowed(conn, settings, PRO)

    async def test_a_braked_guild_stays_silent(self, conn: aiosqlite.Connection) -> None:
        settings = _settings(plan_pro_full_use_cost_eur=0.001, plan_cost_brake_factor=1.0)
        await _asks(conn, PRO, 1)
        assert not await self._allowed(conn, settings, PRO)

    async def test_any_failure_means_silence(self, conn: aiosqlite.Connection) -> None:
        await conn.close()
        assert not await self._allowed(conn, _settings(), PRO)
