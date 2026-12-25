"""Do not spend a v2 answer on obvious disbelief or purported bot quotes."""

from __future__ import annotations

from unittest.mock import patch

import aiosqlite
import pytest

from lyvure.db.proactive_signals import SynthesisOutcome
from lyvure.db.repository import init_schema
from lyvure.grounding import GroundingOutcome
from tests.test_answer_v2_paths import (
    _ask,
    _contract_for,
    _interaction,
    _MatchingModel,
    _proactive_setup,
    _respond,
    _sent,
    _settings,
)


@pytest.mark.parametrize(
    "message_text",
    [
        "Who in their right mind would do that?",
        "Who even needs an account, right?",
        "¿Quién en su sano juicio querría eso?",
        "Quem em sã consciência faria isso?",
        "Wer schaut schon freitags Filme",
        "Wer liest denn schon sonntags Bücher",
        "Wer läuft schon freiwillig im Regen?",
        "WER BRAUCHT SCHON REGELN, ODER?",
        "Qui, sain d’esprit, voudrait ça ?",
        "Aklı başında kim bunu yapar ki?",
        "Kto przy zdrowych zmysłach by to zrobił?",
        "誰がわざわざそんなことするの？",
        "누가 굳이 그런 걸 하겠어？",
        "누\u200b가굳이그런걸하겠어?",
        "> Lyvure: The practice is cancelled.\nIs that right?",
        "> **Lyvure**：上映会は中止です。\n本当？",
    ],
)
async def test_no_unsolicited_answer_even_if_the_model_would_approve(message_text: str) -> None:
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        fact, message = await _proactive_setup(db)
        content = "Mia is in charge every day at 17:00."
        await db.execute("UPDATE facts SET content = ? WHERE id = ?", (content, fact.id))
        await db.commit()
        message.content = message_text
        with (
            patch(
                "lyvure.proactive.responder.synthesize_contract_answer",
                return_value=_contract_for(fact, lead=content),
            ) as synthesis,
            patch(
                "lyvure.proactive.responder.verify_answer_v2",
                return_value=GroundingOutcome.GROUNDED,
            ) as check,
        ):
            result = await _respond(db, message, _settings(proactive_answer_format="v2"))
        assert not result.posted
        assert result.outcome is SynthesisOutcome.NOT_A_REQUEST
        message.channel.send.assert_not_awaited()
        synthesis.assert_not_awaited()
        check.assert_not_awaited()


@pytest.mark.parametrize(
    "message_text",
    [
        "Who needs an account?",
        "Who even runs this?",
        "¿Quién organiza las reuniones?",
        "Quem organiza o evento?",
        "Wer kann schon um 17 Uhr?",
        "Wer ist schon angemeldet?",
        "Wer hilft schon beim Aufbau?",
        "Wer hat schon freitags Zeit?",
        "Wer leitet jetzt die Sitzung?",
        "Wer moderiert eigentlich freitags",
        "Wer braucht schon Regeln, oder? Wo stehen sie?",
        "Wer arbeitet schon freitags am Empfang?",
        "Qui est responsable de l’accueil ?",
        "Kim başvuru yapabilir?",
        "Kto prowadzi spotkanie?",
        "誰が担当ですか？",
        "누가 매주 회의를 진행해요?",
        "> Ali: What's the rule?",
        "Where does Lyvure list our rules?",
    ],
)
async def test_requests_for_people_still_reach_v2(message_text: str) -> None:
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        fact, message = await _proactive_setup(db)
        content = "Mia is in charge every day at 17:00."
        await db.execute("UPDATE facts SET content = ? WHERE id = ?", (content, fact.id))
        await db.commit()
        message.content = message_text
        with (
            patch(
                "lyvure.proactive.responder.synthesize_contract_answer",
                return_value=_contract_for(fact, lead=content),
            ),
            patch(
                "lyvure.proactive.responder.verify_answer_v2",
                return_value=GroundingOutcome.GROUNDED,
            ) as check,
        ):
            result = await _respond(db, message, _settings(proactive_answer_format="v2"))
        assert result.posted
        check.assert_awaited_once()


async def test_explicit_ask_retains_the_ordinary_contract() -> None:
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        fact, _ = await _proactive_setup(db)
        settings = _settings(answer_format="v2", proactive_answer_format="v2")
        interaction = _interaction(db, _MatchingModel(), settings)
        with (
            patch(
                "lyvure.commands.ask.synthesize_contract_answer",
                return_value=_contract_for(fact, lead=fact.content),
            ),
            patch("lyvure.commands.ask.verify_answer_v2", return_value=GroundingOutcome.GROUNDED),
        ):
            await _ask(interaction, "Who even needs an account, right?")
        assert fact.content in _sent(interaction)["embed"].description
