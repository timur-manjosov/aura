"""One useful notice for a failure wave, without event payloads."""

from __future__ import annotations

import logging

import pytest

from lyvure.billing.apply import DoublePaymentAlarm
from lyvure.config import CrossGuildBudgetMode
from lyvure.db.connection import utc_day
from lyvure.db.cross_guild_budget import BudgetExhausted, Ledger, require_capacity_locked
from lyvure.logging_config import EventFilter
from lyvure.plans.answers import AnswerBrake, answer_brake
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import GUILD_A, REQUEST
from tests.test_plans_cost_brakes import _gate, _settings


async def test_budget_incidents_are_bounded_by_day_and_decision(
    store: LocalStore, caplog: pytest.LogCaptureFixture
) -> None:
    async with store.open() as db:
        with caplog.at_level(logging.WARNING):
            for mode in (CrossGuildBudgetMode.WARN, CrossGuildBudgetMode.HARD):
                settings = _settings(cross_guild_daily_budget_usd=0.0, cross_guild_budget_mode=mode)
                for _ in range(100):
                    try:
                        await require_capacity_locked(
                            db, day=utc_day(REQUEST), ledger=Ledger.ASK, budget=settings
                        )
                    except BudgetExhausted:
                        assert mode == CrossGuildBudgetMode.HARD
                    else:
                        assert mode == CrossGuildBudgetMode.WARN
        assert len([r for r in caplog.records if "operator budget exceeded" in r.message]) == 2


async def test_free_brake_reports_once(store: LocalStore, caplog: pytest.LogCaptureFixture) -> None:
    settings = _settings(free_global_daily_budget_usd=0.0)
    gate = _gate(settings)
    async with store.open() as db:
        with caplog.at_level(logging.WARNING):
            for _ in range(100):
                assert (
                    await answer_brake(
                        db,
                        gate,
                        guild_id=GUILD_A,
                        limits=gate.limits_for(GUILD_A),
                        settings=settings,
                        now=REQUEST,
                    )
                    is AnswerBrake.FREE_DAILY_BUDGET
                )
    assert sum("[FREE]" in r.message for r in caplog.records) == 1


def test_payment_alert_retains_no_payment_identifiers(caplog: pytest.LogCaptureFixture) -> None:
    alarm = DoublePaymentAlarm()
    identifiers = frozenset({"sub_one", "sub_two"})
    for _ in range(100):
        alarm.note(GUILD_A, identifiers, now=REQUEST)
    assert len(caplog.records) == 1
    assert "OPERATOR ALARM" in caplog.text
    assert all(value not in caplog.text for value in (*identifiers, str(GUILD_A)))


def test_dependency_storm_and_recovery_window() -> None:
    clock = 1.0
    sink = EventFilter(monotonic=lambda: clock)

    def event() -> logging.LogRecord:
        return logging.LogRecord(
            "discord.http", logging.WARNING, "", 100, "private %s", ("value",), None
        )

    assert sum(sink.filter(event()) for _ in range(100)) == 1
    clock += 300
    summary = event()
    assert sink.filter(summary)
    assert "99" in summary.getMessage() and "private" not in summary.getMessage()
