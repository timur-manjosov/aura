"""An honest partial answer must supply at least one requested detail."""

from __future__ import annotations

from unittest.mock import patch

import aiosqlite
import pytest

from lyvure.db.proactive_signals import SynthesisOutcome
from lyvure.db.repository import init_schema
from lyvure.grounding import GroundingOutcome
from lyvure.i18n import t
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
    await _expect_no_answer(
        question, locale, proactive, "The running club meets in the car park.", ["Time", "Day"]
    )


@pytest.mark.parametrize("proactive", [False, True])
@pytest.mark.parametrize(
    ("question", "locale"),
    [
        ("What are we watching at film club?", "en-US"),
        ("¿Qué vamos a ver en el cineclub?", "es-ES"),
        ("O que vamos ver no cineclube?", "pt-BR"),
        ("Was schauen wir im Filmclub?", "de"),
        ("Que va-t-on regarder au ciné-club ?", "fr"),
        ("Film kulübünde ne izleyeceğiz?", "tr"),
        ("Co będziemy oglądać w klubie filmowym?", "pl"),
        ("映画鑑賞会で何を見るの？", "ja"),
        ("영화모임에서뭘봐요？", "ko"),
        ("映\u200b画鑑賞会には何を持っていくの？", "ja"),
        ("What do we need to bring to the film club?", "en-US"),
    ],
)
async def test_a_schedule_is_not_a_substitute_for_an_unrecorded_item(
    question: str, locale: str, proactive: bool
) -> None:
    # Let the independent check accept a faithful translation of the schedule.
    # Relevance still belongs to the answer path.
    content = (
        "映画鑑賞会は毎週水曜日の２１時から行います。"
        if locale == "ja"
        else ("The film club meets at 21:00 every Wednesday.")
    )
    await _expect_no_answer(question, locale, proactive, content, ["Title"])


@pytest.mark.parametrize("proactive", [False, True])
@pytest.mark.parametrize(
    ("question", "locale"),
    [
        ("Which film is on Friday?", "en-US"),
        ("¿Qué película ponen el viernes?", "es-ES"),
        ("Qual filme vai passar na sexta-feira?", "pt-BR"),
        ("Welcher Film läuft diesen Freitag?", "de"),
        ("Quel film passe vendredi ?", "fr"),
        ("Cuma hangi film var?", "tr"),
        ("Jaki film będzie w piątek?", "pl"),
        ("金曜日はどの映画を見るの？", "ja"),
        ("금요일에무슨영화를봐요？", "ko"),
    ],
)
async def test_a_day_can_qualify_the_requested_subject(
    question: str, locale: str, proactive: bool
) -> None:
    await _expect_no_answer(
        question,
        locale,
        proactive,
        "Film night is every Friday at 21:00.",
        ["Title"],
        notice="ask_date_gap",
    )


async def _expect_no_answer(
    question: str,
    locale: str,
    proactive: bool,
    content: str,
    gaps: list[str],
    *,
    notice: str = "ask_no_info",
) -> None:
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        fact, message = await _proactive_setup(db)
        await db.execute("UPDATE facts SET content = ?", (content,))
        await db.commit()
        message.content = question
        message.guild.preferred_locale = locale
        settings = _settings(answer_format="v2", proactive_answer_format="v2")
        interaction = _interaction(db, _MatchingModel(), settings)
        interaction.locale = locale
        interaction.created_at = message.created_at
        path = "lyvure.proactive.responder" if proactive else "lyvure.commands.ask"
        with (
            patch(
                path + ".synthesize_contract_answer",
                return_value=_contract_for(fact, lead=content, not_covered_topics=gaps),
            ) as synthesize,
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
                assert t(notice, locale) in description
                assert content not in description
            synthesize.assert_awaited_once()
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
        ("What are we watching and when?", "We meet at 21:00."),
        ("何を見るの？何時から？", "毎週水曜日の21時からです。"),
        ("언제 뭘 봐요?", "수요일 21시입니다."),
        ("What are the opening hours?", "We open at 09:00."),
        ("Which day is the club meeting?", "Every Friday at 21:00."),
        ("An welchem Wochentag ist Filmabend?", "Jeden Freitag um 21:00 Uhr."),
        ("Quel jour est la projection ?", "Vendredi à 21:00."),
        ("¿Qué día hay cine?", "El viernes a las 21:00."),
        ("Hangi gün film var?", "Cuma saat 21:00."),
        ("Którego dnia jest spotkanie?", "W piątek o 21:00."),
        ("Qual dia tem filme?", "Sexta-feira às 21:00."),
        ("何曜日ですか？", "金曜日の21時からです。"),
        ("무슨 요일에 만나요?", "금요일 21시입니다."),
        ("Was sind die Öffnungszeiten?", "Wir öffnen um 09:00 Uhr."),
        ("What are we doing at 19:00?", "There is a concert at 19:00."),
        ("What is the schedule?", "We meet at 21:00."),
        ("Co i kiedy oglądamy?", "W środy o 21:00."),
        ("What are we watching?", "A documentary."),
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
        path = "lyvure.proactive.responder" if proactive else "lyvure.commands.ask"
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
