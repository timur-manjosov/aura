"""Stufe 6a: proactive relief on three plans.

Proactive relief is Pro and Pro Plus (and the trial); with plans on it also
pauses silently once the month's AI answers are used, and a posted answer --
only a posted one -- is written to the month. The freshness recheck after the
grace period reads the same allowance again.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest

from lyvure.billing import PlanGate
from lyvure.config import BillingMode, Settings
from lyvure.db.proactive_channel_config import set_channel_enabled
from lyvure.db.proactive_posts import count_proactive_posts, record_proactive_post
from lyvure.db.proactive_state import try_acquire_escalation_slot
from lyvure.db.repository import init_schema
from lyvure.plans.answers import PostReservation
from lyvure.proactive.grace import GraceRegistry
from lyvure.proactive.listener import _still_fresh_enough_for_synthesis, handle_message
from lyvure.proactive.responder import ProactiveResponseOutcome

GUILD = 100000000000000001
CHANNEL = 300000000000000003
MESSAGE_ID = 900000000000000009


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "discord_token": "fake-token",
        "llm_api_key": "fake-key",
        "synthesis_model": "openrouter/fake/model",
        "billing_mode": BillingMode.ENFORCED,
        "internal_api_secret": "s" * 40,
        "plan_tiers_enabled": True,
    }
    values.update(overrides)
    return Settings(**values)


def _pro(**overrides: Any) -> tuple[Settings, PlanGate]:
    settings = _settings(billing_complimentary_guild_ids=str(GUILD), **overrides)
    return settings, PlanGate.from_settings(settings, records=[])


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


def _message(content: str = "where are the rules?") -> MagicMock:
    message = MagicMock(spec=discord.Message)
    message.content = content
    message.guild = MagicMock()
    message.guild.id = GUILD
    message.channel = MagicMock()
    message.channel.id = CHANNEL
    message.channel.name = "general"
    message.id = MESSAGE_ID
    message.author = MagicMock()
    message.author.bot = False
    message.author.id = 4242
    message.webhook_id = None
    message.interaction_metadata = None
    message.type = discord.MessageType.default
    message.created_at = datetime.now(UTC)
    return message


async def _handle(
    conn: aiosqlite.Connection,
    settings: Settings,
    gate: PlanGate,
    *,
    escalate: bool = False,
    posted: bool = False,
    content: str = "where are the rules?",
) -> AsyncMock:
    await set_channel_enabled(
        conn, guild_id=GUILD, channel_id=CHANNEL, enabled=True, updated_by_id=1
    )

    async def deliver(
        *args: object, slot: PostReservation | None, **kwargs: object
    ) -> ProactiveResponseOutcome:
        if posted and slot is not None:
            assert await slot.acquire(datetime.now(UTC))
        return ProactiveResponseOutcome(answers_question=posted, posted=posted)

    decision = MagicMock(would_escalate=escalate)
    with (
        patch(
            "lyvure.proactive.listener.evaluate_message", AsyncMock(return_value=decision)
        ) as evaluate,
        patch("lyvure.proactive.listener.record_signal", AsyncMock()),
        patch("lyvure.proactive.listener.update_synthesis_outcome", AsyncMock()),
        patch(
            "lyvure.proactive.listener._wait_then_respond",
            deliver,
        ),
    ):
        await handle_message(
            _message(content),
            db=conn,
            detector=MagicMock(),
            model=MagicMock(),
            config=MagicMock(),
            settings=settings,
            grace_registry=GraceRegistry(),
            plan_gate=gate,
        )
    return evaluate


async def _posts(conn: aiosqlite.Connection) -> int:
    now = datetime.now(UTC)
    first = now.strftime("%Y-%m-01")
    return await count_proactive_posts(conn, guild_id=GUILD, first_day=first, last_day="9999-12-31")


class TestTheListener:
    async def test_free_is_never_evaluated(self, conn: aiosqlite.Connection) -> None:
        settings = _settings()
        evaluate = await _handle(conn, settings, PlanGate.from_settings(settings, records=[]))
        evaluate.assert_not_awaited()

    async def test_pro_is_evaluated(self, conn: aiosqlite.Connection) -> None:
        evaluate = await _handle(conn, *_pro())
        evaluate.assert_awaited_once()

    async def test_a_used_month_pauses_silently(self, conn: aiosqlite.Connection) -> None:
        settings, gate = _pro(plan_pro_monthly_answers=1)
        await record_proactive_post(conn, guild_id=GUILD, now=datetime.now(UTC))
        evaluate = await _handle(conn, settings, gate)
        evaluate.assert_not_awaited()

    async def test_a_posted_answer_is_counted(self, conn: aiosqlite.Connection) -> None:
        await _handle(conn, *_pro(), escalate=True, posted=True)
        assert await _posts(conn) == 1

    async def test_an_escalation_that_is_not_posted_is_not_counted(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _handle(conn, *_pro(), escalate=True, posted=False)
        assert await _posts(conn) == 0

    async def test_off_nothing_is_counted(self, conn: aiosqlite.Connection) -> None:
        settings = _settings(plan_tiers_enabled=False, billing_complimentary_guild_ids=str(GUILD))
        gate = PlanGate.from_settings(settings, records=[])
        await _handle(conn, settings, gate, escalate=True, posted=True)
        assert await _posts(conn) == 0

    async def test_a_long_message_is_cut_before_evaluation(
        self, conn: aiosqlite.Connection
    ) -> None:
        evaluate = await _handle(conn, *_pro(), content="where? " + "é" * 5000)
        sent = evaluate.call_args.kwargs["content"]
        assert len(sent) == 1000
        assert sent.endswith("…")


class TestTheRecheck:
    async def _fresh(self, conn: aiosqlite.Connection, settings: Settings, gate: PlanGate) -> bool:
        await set_channel_enabled(
            conn, guild_id=GUILD, channel_id=CHANNEL, enabled=True, updated_by_id=1
        )
        attempt = await try_acquire_escalation_slot(
            conn,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=MESSAGE_ID,
            cooldown_seconds=60.0,
            daily_cap=10,
            now=datetime.now(UTC),
        )
        assert attempt.granted
        return await _still_fresh_enough_for_synthesis(
            conn,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=MESSAGE_ID,
            plan_gate=gate,
            settings=settings,
        )

    async def test_pro_with_answers_left_proceeds(self, conn: aiosqlite.Connection) -> None:
        assert await self._fresh(conn, *_pro())

    async def test_a_month_used_during_the_wait_stands_down(
        self, conn: aiosqlite.Connection
    ) -> None:
        settings, gate = _pro(plan_pro_monthly_answers=1)
        await record_proactive_post(conn, guild_id=GUILD, now=datetime.now(UTC))
        assert not await self._fresh(conn, settings, gate)
