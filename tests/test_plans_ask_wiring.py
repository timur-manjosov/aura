"""Stufe 6a: /lyvure-ask on three plans, end to end against a real database.

The command callback runs with a real PlanGate built from settings. Over a
limit the asker always gets the free fact list (no model, an ephemeral note
naming when answers come back); a failure while claiming a slot is the same
free list, never an answer nobody accounted for and never a Pro allowance.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest
from fastembed import TextEmbedding

from lyvure.billing import PlanGate
from lyvure.commands.ask import ask_command
from lyvure.config import BillingMode, Settings
from lyvure.db.proactive_posts import record_proactive_post
from lyvure.db.repository import init_schema
from lyvure.facts_service import add_fact
from lyvure.grounding import GroundingOutcome
from lyvure.synthesis import SynthesisResult

FREE = 100000000000000001
PRO = 200000000000000002
ALICE = 111


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "discord_token": "fake-token",
        "llm_api_key": "fake-key",
        "synthesis_model": "openrouter/fake/model",
        "similarity_threshold": 0.0,
        "billing_mode": BillingMode.ENFORCED,
        "internal_api_secret": "s" * 40,
        "plan_tiers_enabled": True,
        "billing_complimentary_guild_ids": str(PRO),
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


def _interaction(
    conn: aiosqlite.Connection,
    model: TextEmbedding,
    settings: Settings,
    *,
    guild_id: int = FREE,
    user_id: int = ALICE,
) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.locale = "en-US"
    interaction.guild_id = guild_id
    interaction.channel_id = 42
    interaction.user = MagicMock()
    interaction.user.id = user_id
    interaction.created_at = datetime.now(UTC)
    interaction.client = MagicMock()
    interaction.client.db = conn
    interaction.client.embedding_model = model
    interaction.client.settings = settings
    interaction.client.plan_gate = PlanGate.from_settings(settings, records=[])
    interaction.response = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.response.is_done = MagicMock(return_value=True)
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock()
    interaction.delete_original_response = AsyncMock()
    return interaction


async def _ask(interaction: MagicMock, question: str = "When does the event start?") -> AsyncMock:
    synth = AsyncMock(
        return_value=SynthesisResult(
            answer="Saturday at 18:00.", used_fact_ids=[], answers_question=True
        )
    )
    with (
        patch("lyvure.commands.ask.synthesize_answer", synth),
        patch(
            "lyvure.commands.ask.verify_answer_grounded",
            AsyncMock(return_value=GroundingOutcome.GROUNDED),
        ),
    ):
        await ask_command.callback(interaction, question)  # type: ignore[call-arg, arg-type]  # pyright: ignore
    return synth


async def _fact(conn: aiosqlite.Connection, model: TextEmbedding, guild_id: int = FREE) -> None:
    await add_fact(
        conn,
        model,
        guild_id=guild_id,
        channel_id=11,
        message_id=1,
        content="The event starts on Saturday at 18:00.",
    )


def _sent(interaction: MagicMock) -> tuple[discord.Embed, dict[str, Any]]:
    _, kwargs = interaction.followup.send.call_args
    return kwargs["embed"], kwargs


class TestTheMonthOnAsk:
    async def test_the_month_ends_in_the_free_list_with_its_reset_date(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        settings = _settings(plan_free_monthly_answers=2)
        await _fact(conn, embedding_model)
        for user_id in (1, 2):
            synth = await _ask(_interaction(conn, embedding_model, settings, user_id=user_id))
            synth.assert_awaited_once()
        capped = _interaction(conn, embedding_model, settings, user_id=3)
        synth = await _ask(capped)
        synth.assert_not_awaited()
        embed, kwargs = _sent(capped)
        assert kwargs["ephemeral"] is True
        assert embed.description is not None
        assert "for this month are used up" in embed.description
        assert re.search(r"<t:\d+:D>", embed.description)
        assert "Pro" not in embed.description  # never a sales hint to a member

    async def test_posted_proactive_answers_use_the_month_too(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        settings = _settings(plan_pro_monthly_answers=1)
        await _fact(conn, embedding_model, guild_id=PRO)
        await record_proactive_post(conn, guild_id=PRO, now=datetime.now(UTC))
        synth = await _ask(_interaction(conn, embedding_model, settings, guild_id=PRO))
        synth.assert_not_awaited()

    async def test_free_uses_its_own_daily_and_member_caps(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        settings = _settings(plan_free_member_daily_answers=1)
        await _fact(conn, embedding_model)
        (await _ask(_interaction(conn, embedding_model, settings))).assert_awaited_once()
        second = _interaction(conn, embedding_model, settings)
        (await _ask(second)).assert_not_awaited()
        embed, _ = _sent(second)
        assert embed.description is not None
        assert embed.description.startswith("You've used up your AI answers")

    async def test_a_failing_slot_claim_is_the_free_list(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        await _fact(conn, embedding_model, guild_id=PRO)
        interaction = _interaction(conn, embedding_model, _settings(), guild_id=PRO)
        with patch(
            "lyvure.plans.answers.acquire_ask_locked",
            AsyncMock(side_effect=aiosqlite.OperationalError("database is locked")),
        ):
            synth = await _ask(interaction)
        synth.assert_not_awaited()
        _, kwargs = _sent(interaction)
        assert kwargs["ephemeral"] is True

    async def test_a_long_question_reaches_the_model_cut_and_whole(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        await _fact(conn, embedding_model, guild_id=PRO)
        question = "When does the event start? " + "\U0001f468\u200d\U0001f469" * 2000
        synth = await _ask(_interaction(conn, embedding_model, _settings(), guild_id=PRO), question)
        synth.assert_awaited_once()
        sent_question = synth.call_args.args[1]
        assert len(sent_question) <= 1000
        sent_question.encode("utf-8")
        assert sent_question.endswith("…")
        assert not sent_question.removesuffix("…").endswith("\u200d")


class TestTheSwitchOff:
    async def test_off_the_old_caps_and_slice_apply(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        settings = _settings(plan_tiers_enabled=False, plan_free_monthly_answers=0)
        await _fact(conn, embedding_model)
        synth = await _ask(_interaction(conn, embedding_model, settings), "x" * 1500)
        synth.assert_awaited_once()
        assert synth.call_args.args[1] == "x" * 1000
