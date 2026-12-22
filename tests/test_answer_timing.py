"""An honest partial answer must supply at least one requested detail."""

from __future__ import annotations

from unittest.mock import patch

import aiosqlite
import pytest

from aura.db.proactive_signals import SynthesisOutcome
from aura.db.repository import init_schema
from aura.grounding import GroundingOutcome
from aura.i18n import t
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


@pytest.mark.parametrize("proactive", [False, True])
@pytest.mark.parametrize(
    ("question", "locale"),
    [
        ("When is the running club?", "en-US"),
        ("¿Cuándo se reúne el club?", "es-ES"),
        ("A que horas começa o treino?", "pt-BR"),
        ("Wann ist der Lauftreff?", "de"),
        ("À quelle heure commence la course ?", "fr"),
        ("Koşu ne zaman?", "tr"),
        ("O której jest spotkanie?", "pl"),
        ("練習は何時から？", "ja"),
        ("달리기모임언제예요？", "ko"),
    ],
)
async def test_a_place_alone_cannot_answer_a_request_for_a_time(
    question: str,
    locale: str,
    proactive: bool,
) -> None:
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        fact, message = await _proactive_setup(db)
        content = "The running club meets in the car park."
        await db.execute("UPDATE facts SET content = ?", (content,))
        await db.commit()
        message.content = question
        message.guild.preferred_locale = locale
        settings = _settings(answer_format="v2", proactive_answer_format="v2")
        interaction = _interaction(db, _MatchingModel(), settings)
        interaction.locale = locale
        path = "aura.proactive.responder" if proactive else "aura.commands.ask"
        with (
            patch(
                path + ".synthesize_contract_answer",
                return_value=_contract_for(fact, lead=content, not_covered_topics=["Time", "Day"]),
            ),
            patch(path + ".verify_answer_v2", return_value=GroundingOutcome.GROUNDED) as checker,
        ):
            if proactive:
                result = await _respond(db, message, settings)
                assert not result.posted
                assert result.outcome is SynthesisOutcome.DECLINED
                message.channel.send.assert_not_awaited()
            else:
                await _ask(interaction, question)
                description = _sent(interaction)["embed"].description
                assert t("ask_no_info", locale) in description
                assert content not in description
            checker.assert_not_awaited()


@pytest.mark.parametrize("proactive", [False, True])
@pytest.mark.parametrize(
    ("question", "content"),
    [
        ("When and where do we meet?", "In the car park."),
        ("Wann und wo ist der Lauf?", "Am Parkplatz."),
        ("練習は何時から？場所は？", "入口です。"),
        ("합창 연습은 언제고 뭘 가져가야 해요?", "악기를 가져가세요."),
        ("When is the run?", "Every Thursday."),
        ("When does the club meet?", "At 17:00."),
        ("Wann ist der Lauf?", "Nach der Chorprobe."),
    ],
)
async def test_a_real_partial_answer_still_reaches_the_checker(
    question: str,
    content: str,
    proactive: bool,
) -> None:
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        fact, message = await _proactive_setup(db)
        await db.execute("UPDATE facts SET content = ?", (content,))
        await db.commit()
        message.content = question
        settings = _settings(answer_format="v2", proactive_answer_format="v2")
        path = "aura.proactive.responder" if proactive else "aura.commands.ask"
        with (
            patch(
                path + ".synthesize_contract_answer",
                return_value=_contract_for(fact, lead=content, not_covered_topics=["Exact time"]),
            ),
            patch(path + ".verify_answer_v2", return_value=GroundingOutcome.GROUNDED) as checker,
        ):
            if proactive:
                assert (await _respond(db, message, settings)).posted
            else:
                interaction = _interaction(db, _MatchingModel(), settings)
                await _ask(interaction, question)
                assert content in _sent(interaction)["embed"].description
            checker.assert_awaited_once()
