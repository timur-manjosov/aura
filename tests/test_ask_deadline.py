"""Tests for /lyvure-ask's hard deadline on the answer call (ASK_REQUEST_TIMEOUT_SECONDS).

Slow, late, failing and concurrent stand-in models against a real in-memory
database and the real embedding model; no LLM is ever called.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest
from fastembed import TextEmbedding
from pydantic import ValidationError

from lyvure.billing import PlanGate
from lyvure.commands.ask import ask_command
from lyvure.config import Settings
from lyvure.db.ask_state import count_ask_calls_on
from lyvure.db.connection import utc_day, utc_now
from lyvure.db.repository import init_schema
from lyvure.facts_service import add_fact
from lyvure.grounding import GroundingOutcome
from lyvure.i18n import t
from lyvure.synthesis import SynthesisResult

GUILD = 100000000000000001
SHORT_DEADLINE = 0.05


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "discord_token": "fake-token",
        "llm_api_key": "fake-key",
        "synthesis_model": "openrouter/fake/model",
        "grounding_check_model": "openrouter/other/vendor",
        "similarity_threshold": 0.0,
    }
    defaults.update(overrides)
    settings = Settings(_env_file=None, **defaults)  # type: ignore[arg-type]
    # Below the setting's own floor of 5 s on purpose, so the suite stays fast;
    # model_copy skips validation, the code under test reads the same field.
    return settings.model_copy(update={"ask_request_timeout_seconds": SHORT_DEADLINE})


def _interaction(
    conn: aiosqlite.Connection, model: TextEmbedding, settings: Settings, *, user_id: int = 111
) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.locale = "en-US"
    interaction.guild_id = GUILD
    interaction.guild = None
    interaction.channel = None
    interaction.channel_id = 42
    interaction.user = MagicMock()
    interaction.user.id = user_id
    interaction.created_at = datetime.now(UTC)
    interaction.client = MagicMock()
    interaction.client.db = conn
    interaction.client.embedding_model = model
    interaction.client.settings = settings
    gate = MagicMock(spec=PlanGate)
    gate.allows_pro = MagicMock(return_value=True)
    interaction.client.plan_gate = gate
    interaction.response = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.response.is_done = MagicMock(return_value=True)
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock()
    interaction.delete_original_response = AsyncMock()
    return interaction


async def _ask(interaction: MagicMock, question: str = "When was the server founded?") -> None:
    await ask_command.callback(interaction, question)  # type: ignore[call-arg, arg-type]  # pyright: ignore


async def _fact(conn: aiosqlite.Connection, model: TextEmbedding) -> int:
    fact = await add_fact(
        conn,
        model,
        guild_id=GUILD,
        channel_id=11,
        message_id=1,
        content="the server was founded in 2020",
    )
    return fact.id


class _SlowModel:
    """A stand-in answer call that takes `delay` seconds and records whether it finished."""

    def __init__(self, delay: float, result: Any = None) -> None:
        self.delay = delay
        self.result = result
        self.started = 0
        self.finished = 0
        self.cancelled = 0

    async def __call__(self, *_args: Any, **_kwargs: Any) -> Any:
        self.started += 1
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        self.finished += 1
        return self.result


class TestSetting:
    def test_the_default_is_sixty_seconds(self) -> None:
        settings = Settings(_env_file=None, discord_token="t")  # type: ignore[arg-type]
        assert settings.ask_request_timeout_seconds == 60.0

    @pytest.mark.parametrize("value", [0, 4.9, 301, float("inf"), float("nan"), -1])
    def test_values_outside_five_to_three_hundred_are_refused(self, value: float) -> None:
        with pytest.raises(ValidationError):
            Settings(_env_file=None, discord_token="t", ask_request_timeout_seconds=value)  # type: ignore[arg-type]

    def test_it_is_read_from_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ASK_REQUEST_TIMEOUT_SECONDS", "45")
        assert Settings(_env_file=None, discord_token="t").ask_request_timeout_seconds == 45.0  # type: ignore[arg-type]

    def test_it_stays_well_inside_discords_fifteen_minutes(self) -> None:
        field = Settings.model_fields["ask_request_timeout_seconds"]
        upper = next(m.le for m in field.metadata if getattr(m, "le", None) is not None)
        assert upper <= 300 < 15 * 60


class TestLegacyDeadline:
    async def test_a_hanging_model_gets_a_private_try_again(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        await _fact(conn, embedding_model)
        interaction = _interaction(conn, embedding_model, _settings())
        slow = _SlowModel(delay=30)
        check = AsyncMock(side_effect=AssertionError("no check after a timeout"))
        with (
            patch("lyvure.commands.ask.synthesize_answer", slow),
            patch("lyvure.commands.ask.verify_answer_grounded", check),
        ):
            await asyncio.wait_for(_ask(interaction), timeout=5)
        assert slow.cancelled == 1 and slow.finished == 0
        interaction.delete_original_response.assert_awaited_once()
        interaction.followup.send.assert_awaited_once()
        args, kwargs = interaction.followup.send.call_args
        assert args[0] == t("ask_timeout", "en-US")
        assert kwargs["ephemeral"] is True

    async def test_a_late_answer_is_never_sent(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        fact_id = await _fact(conn, embedding_model)
        late = _SlowModel(
            delay=SHORT_DEADLINE * 4,
            result=SynthesisResult(answer="late", used_fact_ids=[fact_id], answers_question=True),
        )
        interaction = _interaction(conn, embedding_model, _settings())
        with (
            patch("lyvure.commands.ask.synthesize_answer", late),
            patch(
                "lyvure.commands.ask.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.GROUNDED),
            ),
        ):
            await _ask(interaction)
            await asyncio.sleep(SHORT_DEADLINE * 6)
        assert late.finished == 0
        assert interaction.followup.send.await_count == 1
        assert "embed" not in interaction.followup.send.call_args.kwargs

    async def test_the_daily_slot_stays_spent_as_for_any_failed_answer(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        await _fact(conn, embedding_model)
        interaction = _interaction(conn, embedding_model, _settings())
        with patch("lyvure.commands.ask.synthesize_answer", _SlowModel(delay=30)):
            await _ask(interaction)
        assert await count_ask_calls_on(conn, guild_id=GUILD, day=utc_day(utc_now())) == 1

    async def test_an_answer_within_the_deadline_is_untouched(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        fact_id = await _fact(conn, embedding_model)
        quick = _SlowModel(
            delay=0,
            result=SynthesisResult(
                answer="Founded in 2020.", used_fact_ids=[fact_id], answers_question=True
            ),
        )
        interaction = _interaction(conn, embedding_model, _settings())
        with (
            patch("lyvure.commands.ask.synthesize_answer", quick),
            patch(
                "lyvure.commands.ask.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.GROUNDED),
            ),
        ):
            await _ask(interaction)
        interaction.delete_original_response.assert_not_awaited()
        assert interaction.followup.send.call_args.kwargs["embed"].description == "Founded in 2020."

    async def test_garbage_from_the_model_still_takes_the_existing_error_path(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        await _fact(conn, embedding_model)
        interaction = _interaction(conn, embedding_model, _settings())
        with patch("lyvure.commands.ask.synthesize_answer", _SlowModel(delay=0, result=None)):
            await _ask(interaction)
        assert interaction.followup.send.call_args.args[0] == t("ask_error", "en-US")

    async def test_a_raising_model_is_not_turned_into_a_timeout(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        await _fact(conn, embedding_model)
        interaction = _interaction(conn, embedding_model, _settings())
        with (
            patch(
                "lyvure.commands.ask.synthesize_answer",
                AsyncMock(side_effect=RuntimeError("provider")),
            ),
            pytest.raises(RuntimeError),
        ):
            await _ask(interaction)
        interaction.followup.send.assert_not_awaited()

    async def test_one_slow_question_never_holds_up_the_others(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        fact_id = await _fact(conn, embedding_model)
        answer = SynthesisResult(
            answer="Founded in 2020.", used_fact_ids=[fact_id], answers_question=True
        )
        calls = 0

        async def first_hangs(*_args: Any, **_kwargs: Any) -> SynthesisResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                await asyncio.sleep(30)
            return answer

        interactions = [
            _interaction(conn, embedding_model, _settings(), user_id=200 + i) for i in range(4)
        ]
        with (
            patch("lyvure.commands.ask.synthesize_answer", first_hangs),
            patch(
                "lyvure.commands.ask.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.GROUNDED),
            ),
        ):
            await asyncio.wait_for(asyncio.gather(*(_ask(i) for i in interactions)), timeout=5)
        outcomes = [i.followup.send.call_args for i in interactions]
        timed_out = [c for c in outcomes if c.args and c.args[0] == t("ask_timeout", "en-US")]
        answered = [c for c in outcomes if "embed" in c.kwargs]
        assert len(timed_out) == 1 and len(answered) == 3
        assert all(i.followup.send.await_count == 1 for i in interactions)


class TestV2Deadline:
    async def test_a_hanging_contract_call_gets_a_private_notice_card(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        await _fact(conn, embedding_model)
        settings = _settings(answer_format="v2")
        interaction = _interaction(conn, embedding_model, settings)
        slow = _SlowModel(delay=30)
        with (
            patch("lyvure.commands.ask.synthesize_contract_answer", slow),
            patch(
                "lyvure.commands.ask.verify_answer_v2",
                AsyncMock(side_effect=AssertionError("no check")),
            ),
        ):
            await asyncio.wait_for(_ask(interaction), timeout=5)
        assert slow.cancelled == 1
        interaction.delete_original_response.assert_awaited_once()
        interaction.followup.send.assert_awaited_once()
        kwargs = interaction.followup.send.call_args.kwargs
        assert kwargs["ephemeral"] is True
        assert t("ask_timeout", "en-US") in kwargs["embed"].description
