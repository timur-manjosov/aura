"""Change the evidence while the answer is being checked or delivered."""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest

from lyvure.answer_contract import validate_contract
from lyvure.db.deletion import forget_fact
from lyvure.db.models import Fact
from lyvure.db.repository import init_schema, supersede_fact_with_existing_successor
from lyvure.grounding import GroundingOutcome
from lyvure.i18n import t
from lyvure.synthesis import SynthesisResult
from tests.test_answer_v2_paths import (
    GUILD,
    _add,
    _ask,
    _contract_for,
    _interaction,
    _MatchingModel,
    _proactive_setup,
    _respond,
    _settings,
)


@pytest.fixture
async def conn():
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        yield db


async def _change(db: aiosqlite.Connection, fact: Fact, change: str) -> None:
    if change == "delete":
        await forget_fact(db, guild_id=GUILD, fact_id=fact.id)
    elif change == "replace":
        current = await _add(db, _MatchingModel(), "Game night at 17:00.", 2)
        await supersede_fact_with_existing_successor(
            db, guild_id=GUILD, old_fact_id=fact.id, new_fact_id=current.id
        )
    elif change == "timestamp":
        await db.execute(
            "UPDATE facts SET created_at='2025-01-01T12:00:00+00:00' WHERE id=?", (fact.id,)
        )
        await db.commit()
    elif change == "link":
        await db.execute("UPDATE facts SET message_id=33 WHERE id=?", (fact.id,))
        await db.commit()
    else:
        await db.execute("UPDATE facts SET content = 'Game night at 17:00.' WHERE id=?", (fact.id,))
        await db.commit()


@pytest.mark.parametrize("change", ["delete", "replace", "edit", "link", "timestamp"])
@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize("proactive", [False, True])
async def test_correction_during_the_final_check_withholds_the_answer(
    conn: aiosqlite.Connection,
    v2: bool,
    proactive: bool,
    change: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fact, message = await _proactive_setup(conn)
    settings = _settings(
        answer_format="v2" if v2 else "legacy", proactive_answer_format="v2" if v2 else "legacy"
    )
    interaction = _interaction(conn, _MatchingModel(), settings)
    owner = "lyvure.proactive.responder" if proactive else "lyvure.commands.ask"
    synth = "synthesize_contract_answer" if v2 else "synthesize_answer"
    checker = "verify_answer_v2" if v2 else "verify_answer_grounded"
    answer = (
        _contract_for(fact, lead="Obsolete statement.")
        if v2
        else SynthesisResult(
            answer="Obsolete statement.", used_fact_ids=[fact.id], answers_question=True
        )
    )

    async def verify(*_args: object, **_kwargs: object) -> GroundingOutcome:
        await _change(conn, fact, change)
        return GroundingOutcome.GROUNDED

    with (
        caplog.at_level(logging.INFO),
        patch(f"{owner}.{synth}", AsyncMock(return_value=answer)),
        patch(f"{owner}.{checker}", verify),
    ):
        if proactive:
            result = await _respond(conn, message, settings)
            assert not result.posted
            message.channel.send.assert_not_awaited()
            assert result.delivery_stop == "facts_changed"
        else:
            await _ask(interaction)
            interaction.followup.send.assert_awaited_once()
            sent = interaction.followup.send.await_args
            assert sent.kwargs.get("ephemeral") is True
            assert "changed" in sent.args[0]
            assert "Obsolete" not in str(sent)
    assert "facts_changed" in caplog.text
    assert "Obsolete statement" not in caplog.text


@pytest.mark.parametrize("v2", [True, False])
async def test_ask_limit_list_rechecks_after_removing_the_public_deferral(
    conn: aiosqlite.Connection, v2: bool
) -> None:
    model = _MatchingModel()
    fact = await _add(conn, model, "Game night at 19:00.")
    settings = _settings(answer_format="v2" if v2 else "legacy", ask_daily_cap_pro=0)
    interaction = _interaction(conn, model, settings)

    async def remove() -> None:
        await _change(conn, fact, "delete")

    interaction.delete_original_response = AsyncMock(side_effect=remove)
    await _ask(interaction)
    sent = interaction.followup.send.await_args
    assert sent.kwargs.get("ephemeral") is True
    assert "embed" not in sent.kwargs
    assert "changed" in sent.args[0]


@pytest.mark.parametrize("proactive", [False, True])
async def test_unavailable_evidence_is_neither_a_public_claim_nor_an_invented_gap(
    conn: aiosqlite.Connection, proactive: bool, caplog: pytest.LogCaptureFixture
) -> None:
    fact, message = await _proactive_setup(conn)
    settings = _settings(answer_format="v2", proactive_answer_format="v2")
    owner = "lyvure.proactive.responder" if proactive else "lyvure.commands.ask"
    with (
        patch(f"{owner}.synthesize_contract_answer", AsyncMock(return_value=_contract_for(fact))),
        patch(f"{owner}.verify_answer_v2", AsyncMock(return_value=GroundingOutcome.GROUNDED)),
        patch(
            f"{owner}.facts_still_current",
            AsyncMock(
                side_effect=aiosqlite.OperationalError("synthetic input should stay private")
            ),
        ),
    ):
        if proactive:
            result = await _respond(conn, message, settings)
            assert not result.posted and result.outcome.value == "check_failed"
            message.channel.send.assert_not_awaited()
        else:
            interaction = _interaction(conn, _MatchingModel(), settings)
            await _ask(interaction)
            sent = interaction.followup.send.await_args
            assert sent.kwargs["ephemeral"] is True
            assert sent.args[0] == t("ask_error", "en-US")
    assert "evidence_check_failed" in caplog.text
    assert "synthetic input should stay private" not in caplog.text


async def test_discord_refusal_rechecks_the_sources_before_plain_text_fallback(
    conn: aiosqlite.Connection,
) -> None:
    model = _MatchingModel()
    fact = await _add(conn, model, "Game night at 19:00.")
    interaction = _interaction(conn, model, _settings(answer_format="v2"))
    delivered: list[str] = []

    async def send(*args: object, **kwargs: object) -> None:
        if "embed" in kwargs:
            await _change(conn, fact, "delete")
            raise discord.HTTPException(MagicMock(status=400, reason="bad card"), "bad card")
        delivered.append(str(args[0]))

    interaction.followup.send.side_effect = send
    with (
        patch(
            "lyvure.commands.ask.synthesize_contract_answer",
            AsyncMock(return_value=_contract_for(fact)),
        ),
        patch(
            "lyvure.commands.ask.verify_answer_v2",
            AsyncMock(return_value=GroundingOutcome.GROUNDED),
        ),
    ):
        await _ask(interaction)
    assert len(delivered) == 1 and "changed" in delivered[0] and "18:00" not in delivered[0]


async def test_proactive_container_fallback_does_not_send_a_retired_fact(
    conn: aiosqlite.Connection,
) -> None:
    fact, message = await _proactive_setup(conn)
    settings = _settings(proactive_look="card", answer_card_style="container")
    sent: list[str] = []

    async def send(**kwargs: object) -> None:
        if "view" in kwargs and "embed" not in kwargs:
            await _change(conn, fact, "delete")
            raise discord.HTTPException(MagicMock(status=400, reason="bad card"), "bad card")
        sent.append("fallback")

    message.channel.send.side_effect = send
    with (
        patch(
            "lyvure.proactive.responder.synthesize_answer",
            AsyncMock(
                return_value=SynthesisResult(
                    answer="Old answer.", used_fact_ids=[fact.id], answers_question=True
                )
            ),
        ),
        patch(
            "lyvure.proactive.responder.verify_answer_grounded",
            AsyncMock(return_value=GroundingOutcome.GROUNDED),
        ),
    ):
        result = await _respond(conn, message, settings)
    assert not sent and not result.posted
    assert result.delivery_stop == "facts_changed"


@pytest.mark.parametrize("ids", [[], [1, 1234]])
async def test_uncited_legacy_claim_is_replaced_by_an_honest_gap(
    conn: aiosqlite.Connection,
    ids: list[int],
) -> None:
    model = _MatchingModel()
    await _add(conn, model, "Game night.")
    interaction = _interaction(conn, model, _settings(answer_format="legacy"))
    with (
        patch(
            "lyvure.commands.ask.synthesize_answer",
            AsyncMock(
                return_value=SynthesisResult(
                    answer="19:00", used_fact_ids=ids, answers_question=True
                )
            ),
        ),
        patch(
            "lyvure.commands.ask.verify_answer_grounded",
            AsyncMock(return_value=GroundingOutcome.GROUNDED),
        ) as check,
    ):
        await _ask(interaction)
    sent = interaction.followup.send.await_args
    assert "information" in sent.kwargs["embed"].description
    assert "19:00" not in sent.kwargs["embed"].description
    check.assert_not_awaited()


@pytest.mark.parametrize("withdraw", [False, True])
async def test_recognized_conflict_needs_both_sources_and_a_direct_request(
    conn: aiosqlite.Connection, withdraw: bool
) -> None:
    model = _MatchingModel()
    first = await _add(conn, model, "Game night starts at 17:00.", 11)
    second = await _add(conn, model, "Game night starts at 18:00.", 12)
    _, message = await _proactive_setup(conn)
    message.content = "When does game night start?"
    settings = _settings(answer_format="v2", proactive_answer_format="v2")
    answer = validate_contract(
        {
            "request_reading": "Start time",
            "fact_notes": [],
            "relations": [{"facts": [1, 2], "kind": "same_detail_conflict"}],
            "not_covered_topics": [],
            "tone": "neutral",
            "lead": "Two times are recorded, 17:00 and 18:00.",
            "points": [],
            "used_fact_numbers": [1, 2],
            "answers_question": False,
        },
        [first, second],
    )
    with (
        patch(
            "lyvure.proactive.responder.synthesize_contract_answer", AsyncMock(return_value=answer)
        ),
        patch("lyvure.proactive.responder.verify_answer_v2", AsyncMock()) as check,
    ):
        outcome = await _respond(conn, message, settings)
        assert outcome.outcome.value == "conflict"
        message.channel.send.assert_not_awaited()
        check.assert_not_awaited()

    async def verify(*args: object, **kwargs: object) -> GroundingOutcome:
        if withdraw:
            await _change(conn, second, "delete")
        return GroundingOutcome.GROUNDED

    interaction = _interaction(conn, model, settings)
    with (
        patch("lyvure.commands.ask.synthesize_contract_answer", AsyncMock(return_value=answer)),
        patch("lyvure.commands.ask.verify_answer_v2", verify),
    ):
        await _ask(interaction, message.content)
    sent = interaction.followup.send.await_args
    if withdraw:
        assert sent.kwargs["ephemeral"] and "changed" in sent.args[0]
        assert "embed" not in sent.kwargs
    else:
        card = str(sent.kwargs["embed"].to_dict())
        assert t("answer_note_conflict", "en-US") in card
        assert "17:00" in card and "18:00" in card
        assert all(f"/{GUILD}/11/{f.message_id}" in card for f in (first, second))
