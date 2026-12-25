"""Tests for Stufe 6g's one bounded retry of the proactive answer call.

The retry is the only place proactive relief makes a second paid call under one
slot, so the properties under test are the ones that bound money: at most two
calls, only for a cut-off or a transport failure, counted on the slot before it
is made, and counted by both spend brakes.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import aiosqlite
import pytest

from lyvure.config import CrossGuildBudgetMode, Settings
from lyvure.db.connection import utc_day
from lyvure.db.cross_guild_budget import Ledger, get_cross_guild_status
from lyvure.db.proactive_state import record_extra_answer_call, try_acquire_escalation_slot
from lyvure.db.repository import init_schema
from lyvure.llm_failures import (
    FailureLabel,
    note_cut_off_reply,
    note_unusable_reply,
)
from lyvure.plans.cost_brake import guild_month_cost_eur
from lyvure.proactive.responder import _answer_with_one_retry

GUILD = 31
CHANNEL = 41
MESSAGE = 51
NOW = datetime(2026, 7, 24, 12, 0, tzinfo=UTC)


@pytest.fixture
async def conn(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("lyvure.proactive.responder.utc_now", lambda: NOW)
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    await try_acquire_escalation_slot(
        connection,
        guild_id=GUILD,
        channel_id=CHANNEL,
        message_id=MESSAGE,
        cooldown_seconds=900,
        daily_cap=60,
        now=NOW,
    )
    yield connection
    await connection.close()


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, discord_token="fake-token", **overrides)


class _Script:
    """A fake answer call that plays one scripted outcome per call."""

    def __init__(self, *outcomes: str) -> None:
        self.outcomes = list(outcomes)
        self.reasoning: list[str | None] = []

    async def _play(self, outcome: str) -> str | None:
        if outcome == "ok":
            return "answer"
        if outcome == "cut_off":
            note_cut_off_reply()
        elif outcome == "unusable":
            note_unusable_reply()
        elif outcome == "timeout":
            raise TimeoutError
        else:
            from lyvure.llm_failures import _note

            _note(FailureLabel(outcome))
        return None

    def __call__(self, reasoning: Any) -> Any:
        self.reasoning.append(reasoning)
        return self._play(self.outcomes.pop(0))


class _Stale:
    def stale_reason(self, *, deadline_seconds: float) -> str | None:
        return "moved on"


async def _extra_calls(conn: aiosqlite.Connection) -> int:
    async with conn.execute("SELECT extra_answer_calls FROM proactive_escalations") as cursor:
        row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _run(conn: aiosqlite.Connection, script: _Script, **kwargs: Any):
    settings = kwargs.pop("settings", _settings())
    return await _answer_with_one_retry(
        script,
        db=conn,
        settings=settings,
        config_channel_id=kwargs.pop("channel_id", CHANNEL),
        message_id=MESSAGE,
        freshness=kwargs.pop("freshness", None),
    )


class TestWhenItRetries:
    @pytest.mark.parametrize("first", ["cut_off", "transport"])
    async def test_a_retryable_failure_gets_exactly_one_more_call(
        self, conn: aiosqlite.Connection, first: str
    ) -> None:
        script = _Script(first, "ok")

        attempts = await _run(conn, script)

        assert attempts.result == "answer"
        assert attempts.retried
        assert attempts.trace.label is None
        assert await _extra_calls(conn) == 1

    async def test_the_retry_uses_the_retry_reasoning(self, conn: aiosqlite.Connection) -> None:
        script = _Script("cut_off", "ok")

        await _run(conn, script, settings=_settings(proactive_retry_reasoning="low"))

        assert script.reasoning == [None, "low"]

    async def test_a_second_failure_ends_it_without_a_loop(
        self, conn: aiosqlite.Connection
    ) -> None:
        script = _Script("cut_off", "cut_off", "ok")

        attempts = await _run(conn, script)

        assert attempts.result is None
        assert attempts.retried
        assert attempts.trace.cut_off
        assert script.outcomes == ["ok"]  # the third outcome was never asked for
        assert await _extra_calls(conn) == 1

    async def test_a_timeout_on_the_retry_is_silence_not_an_exception(
        self, conn: aiosqlite.Connection
    ) -> None:
        attempts = await _run(conn, _Script("transport", "timeout"))

        assert attempts.result is None
        assert attempts.trace.label is FailureLabel.TIMEOUT


class TestWhenItDoesNot:
    @pytest.mark.parametrize(
        "first", ["unusable", "timeout", "key_limit", "key_invalid", "request"]
    )
    async def test_other_failures_are_not_retried(
        self, conn: aiosqlite.Connection, first: str
    ) -> None:
        script = _Script(first, "ok")

        attempts = await _run(conn, script)

        assert attempts.result is None
        assert not attempts.retried
        assert script.outcomes == ["ok"]
        assert await _extra_calls(conn) == 0

    async def test_a_success_makes_one_call(self, conn: aiosqlite.Connection) -> None:
        script = _Script("ok", "ok")

        attempts = await _run(conn, script)

        assert attempts.result == "answer"
        assert not attempts.retried
        assert await _extra_calls(conn) == 0

    async def test_switched_off_it_never_retries(self, conn: aiosqlite.Connection) -> None:
        script = _Script("cut_off", "ok")

        attempts = await _run(conn, script, settings=_settings(proactive_answer_retries=0))

        assert attempts.result is None
        assert await _extra_calls(conn) == 0

    async def test_a_stale_conversation_is_not_retried(self, conn: aiosqlite.Connection) -> None:
        script = _Script("cut_off", "ok")

        attempts = await _run(conn, script, freshness=_Stale())

        assert attempts.result is None
        assert await _extra_calls(conn) == 0

    async def test_a_human_response_during_reservation_stops_the_retry(
        self, conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from lyvure.proactive.grace import GraceRegistry

        registry = GraceRegistry()

        async def reserve(*args: Any, **kwargs: Any) -> bool:
            granted = await record_extra_answer_call(*args, **kwargs)
            registry.notice_human_message(channel_id=CHANNEL, author_id=2, message_id=MESSAGE + 1)
            return granted

        monkeypatch.setattr("lyvure.proactive.responder.record_extra_answer_call", reserve)
        script = _Script("cut_off", "ok")
        with registry.watch_answer(channel_id=CHANNEL, asker_id=1, message_id=MESSAGE) as watch:
            attempts = await _run(conn, script, freshness=watch)
        assert script.outcomes == ["ok"]
        assert not attempts.retried and attempts.trace.cut_off
        assert await _extra_calls(conn) == 1

    async def test_without_a_slot_there_is_no_second_call(self, conn: aiosqlite.Connection) -> None:
        script = _Script("cut_off", "ok")

        attempts = await _run(conn, script, channel_id=CHANNEL + 1)

        assert attempts.result is None
        assert script.outcomes == ["ok"]

    def test_more_than_one_retry_is_refused_at_start(self) -> None:
        with pytest.raises(ValueError):
            _settings(proactive_answer_retries=2)


class TestTheBrakesCountIt:
    async def test_the_cross_guild_budget_counts_the_retry(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _run(conn, _Script("cut_off", "ok"))

        status = await get_cross_guild_status(
            conn, day=utc_day(NOW), budget_usd=5.0, mode=CrossGuildBudgetMode.WARN
        )

        [proactive] = [entry for entry in status.ledgers if entry.ledger is Ledger.PROACTIVE]
        assert proactive.call_count == 2

    async def test_the_plan_cost_brake_counts_the_retry(self, conn: aiosqlite.Connection) -> None:
        settings = _settings()
        before = await guild_month_cost_eur(conn, guild_id=GUILD, settings=settings, now=NOW)
        await _run(conn, _Script("cut_off", "ok"))

        after = await guild_month_cost_eur(conn, guild_id=GUILD, settings=settings, now=NOW)

        assert before > 0
        assert after == pytest.approx(2 * before)


async def test_a_retry_requires_a_second_unit_of_operator_budget(
    conn: aiosqlite.Connection,
) -> None:
    script = _Script("cut_off", "ok")
    result = await _run(
        conn,
        script,
        settings=_settings(cross_guild_budget_mode="hard", cross_guild_daily_budget_usd=0.034599),
    )
    assert result.result is None and not result.retried
    assert script.outcomes == ["ok"]
    assert result.delivery_stop == "retry_budget"
    assert result.trace.cut_off
    assert await _extra_calls(conn) == 0


async def test_concurrent_retries_for_one_slot_are_charged_at_most_once(
    conn: aiosqlite.Connection,
) -> None:
    barrier = asyncio.Barrier(6)

    async def retry() -> bool:
        await barrier.wait()
        attempt = await _run(conn, _Script("transport", "ok"))
        return attempt.retried

    assert sum(await asyncio.gather(*(retry() for _ in range(6)))) == 1
    assert await _extra_calls(conn) == 1


async def test_a_retry_never_debits_a_previous_utc_day(
    conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("lyvure.proactive.responder.utc_now", lambda: NOW + timedelta(days=1))
    attempt = await _run(conn, _Script("transport", "ok"))
    assert not attempt.retried
    assert await _extra_calls(conn) == 0
