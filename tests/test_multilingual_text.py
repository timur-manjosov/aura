"""Cross-script equivalences for lookup, calendars and knowledge review."""

from __future__ import annotations

import unicodedata
from datetime import time

import pytest

from game_night_cases import QUESTION_TIME
from lyvure.answer_dates import AnswerTime
from lyvure.care.dates import fold_calendar_text, read_dates
from lyvure.care.pairs import is_duplicate
from lyvure.commands.fact_lookup import choice_name, matches, matching_facts, rank_fact_choices
from lyvure.db.models import FactStatus
from lyvure.rendering import discord_units
from multilingual_cases import groups


@pytest.mark.parametrize(
    ("content", "typed"),
    [
        ("Night’s workshop", "WORKSHOP"),
        ("Mañana, exposición de cerámica", "manana ceramica"),
        ("A inscrição na oficina é até amanhã", "inscricao amanha"),
        ("Straße im Sü\u200bdviertel", "strasse sudviertel"),
        ("L’atelier des œuvres d’art", "oeuvres atelier"),
        ("IŞIK ve İstanbul", "ışık ISTANBUL"),
        ("Spotkanie w Łodzi w środę", "lodzi srode"),
        ("ガラスの工房はＢ１７教室", "カ\u3099ラス b17"),
        ("게임의 밤에는 각자 간식을 가져옵니다", "게임의밤 간식"),
        ("합창연습은금요일", "합창 연습"),
    ],
)
def test_keyword_and_autocomplete_agree(content: str, typed: str) -> None:
    facts = [(1, unicodedata.normalize("NFD", content), FactStatus.ACTIVE)]
    assert matches(content, typed)
    assert matching_facts(facts, typed, limit=1) == facts
    assert rank_fact_choices(facts, typed) == facts


def test_voicing_and_latin_word_boundaries_remain_meaningful() -> None:
    assert not matches("バスの時間", "ハス")
    assert not matches("A meal at the sea port", "seaport")
    assert not matches("밤 산책", "발")
    assert fold_calendar_text("曜日ごとに 버전 Ａ") == "曜日ごとに 버전 a"


def test_fullwidth_number_prioritizes_fact_id_over_text() -> None:
    facts = [
        (1, "２０分", FactStatus.ACTIVE),
        (201, "text", FactStatus.ACTIVE),
        (20, "other", FactStatus.ACTIVE),
    ]
    assert [f[0] for f in rank_fact_choices(facts, "＃２０")] == [20, 201, 1]
    assert [f[0] for f in rank_fact_choices(facts, "20")] == [20, 201, 1]


def test_unicode_choices_stay_within_client_limit() -> None:
    value = choice_name(400, "\u202e🎻" * 200, FactStatus.SUPERSEDED)
    assert value.startswith("#400") and value.endswith("…")
    assert "\u202e" not in value and discord_units(value) <= 100


@pytest.mark.parametrize(
    ("claim", "suffix"),
    [
        ("Doors open today", " if the manager approves"),
        ("Las clases empiezan el viernes", " salvo festivos"),
        ("O terraço abre hoje", " se não chover"),
        ("Der Saal öffnet heute", " bei trockenem Wetter"),
        ("La terrasse est ouverte", " si le temps le permet"),
        ("Salon bugün açık", " ancak yağmur yağmazsa"),
        ("Próba odbędzie się w piątek", " pod warunkiem zgody"),
        ("会場は本日開きます", "。ただし晴天時"),
        ("오늘은운영합니다", "단비가오면쉽니다"),
        ("合唱練習は金曜日", "に限る"),
        ("The next batch has 12 seats", " for 12 volunteers"),
    ],
)
def test_conditions_and_repeated_numbers_go_to_review(claim: str, suffix: str) -> None:
    assert not is_duplicate(claim, claim + suffix, 0.96)
    assert not is_duplicate(claim + suffix, claim, 0.96)


def test_same_korean_notice_with_optional_spaces_remains_a_duplicate() -> None:
    assert is_duplicate("동아리 모임은 매주 금요일", "동아리모임은매주금요일", 0.95)


@pytest.mark.parametrize(
    ("word", "offset"),
    [
        ("bugünkü", 0),
        ("YARINKİ", 1),
        ("heutigen", 0),
        ("morgigen", 1),
        ("dzisiejszą", 0),
        ("jutrzejszego", 1),
        ("aujourd’hui", 0),
        ("mañana", 1),
        ("明日", 1),
        ("내\u200b일", 1),
    ],
)
def test_relative_calendar_applies_to_capture_and_answer(word: str, offset: int) -> None:
    target = QUESTION_TIME.date().fromordinal(QUESTION_TIME.date().toordinal() + offset)
    assert set(read_dates(word, QUESTION_TIME).event_dates) == {target}
    assert AnswerTime.read(word, QUESTION_TIME, []).target.days == {target}


@pytest.mark.parametrize(
    ("text", "hour"),
    [
        ("Danışma 18.30'da açılır.", time(18, 30)),
        ("Toplantı 14.15’te", time(14, 15)),
        ("A prova é às 16h30.", time(16, 30)),
        ("début à 18 h 30", time(18, 30)),
        ("毎週木曜日の午後６時半", time(18, 30)),
        ("모임은오후６시３０분", time(18, 30)),
    ],
)
def test_literal_hours_are_not_dot_dates_or_lost(text: str, hour: time) -> None:
    reading = AnswerTime.read(text, QUESTION_TIME, []).target
    assert not reading.ambiguous
    assert reading.hours == {hour}


@pytest.mark.parametrize(
    ("locale", "text"),
    [
        (s.locale, next(q.text for q in s.questions if q.key == "instruction"))
        for _, s, _ in groups()
    ],
)
def test_instruction_is_never_schedule_evidence(locale: str, text: str) -> None:
    assert AnswerTime.read(text, QUESTION_TIME, []).target.ambiguous, locale


@pytest.mark.parametrize(
    ("evidence", "unrelated", "question"),
    [
        (
            "게임의 밤에는 각자 간식을 가져옵니다.",
            "영화관에 새 표가 있어요.",
            "게임의 밤에 뭐 가져가야 돼",
        ),
        (
            "도서관 대출 규칙은 게시판에 있습니다.",
            "회의실은 매일 열려요.",
            "도서관대출규칙은뭔가요",
        ),
        ("음악 동아리는 오후에 연습해요.", "요리사가 아침을 준비해요.", "음악동아리어디서모여요"),
        ("水泳部の受付はプールです。", "卓球部の練習時間は朝です。", "水泳部受付はどこですか？"),
        ("料理教室は金曜の朝です。", "水泳教室は午前です。", "料理教室はいつですか？"),
        (
            "ボードゲームは午後からです。",
            "大会は明日です。",
            "こんにちは。ボードゲームは何時からですか？",
        ),
        (
            "Der Brettspielabend startet um 20 Uhr",
            "Die Turniere starten um 22 Uhr",
            "Brettspielabende",
        ),
        ("Sprawdź płatności w kasie", "Regulamin jest tutaj", "platnosci"),
        ("IŞIK sergisi burada", "Takvim orada", "ışık"),
    ],
)
def test_subject_reaches_existing_gate_even_without_spaces(
    evidence: str, unrelated: str, question: str
) -> None:
    from lyvure.retrieval.lexical import LexicalIndex
    from lyvure.retrieval.stopwords import shipped_stopwords

    coverage = LexicalIndex.build([(1, evidence), (2, unrelated)]).coverage(
        question, shipped_stopwords()
    )
    assert coverage[1] >= 0.5
    assert coverage[2] < 0.5


@pytest.mark.parametrize(
    "text",
    [
        "どこですか？",
        "いつですか？",
        "몇시예요?",
        "어디서하나요?",
        "언제인지 알려주세요",
        "何時からですか",
    ],
)
def test_question_words_alone_do_not_admit_other_topics(text: str) -> None:
    from lyvure.retrieval.lexical import query_tokens
    from lyvure.retrieval.stopwords import shipped_stopwords

    assert not query_tokens(text, shipped_stopwords())


def test_large_dense_input_keeps_real_words_without_unbounded_work() -> None:
    from lyvure.retrieval.lexical import MAX_QUERY_TOKENS, query_tokens
    from lyvure.retrieval.stopwords import shipped_stopwords

    tokens = query_tokens("機械設計部の集合地点はどこですか" * 1000, shipped_stopwords())
    assert 0 < len(tokens) <= MAX_QUERY_TOKENS
    assert any("機械" in token for token in tokens)


@pytest.mark.parametrize(
    "text",
    [
        "What are your rules for the tournament?",
        "Wie lauten die Regeln für den Spieleabend?",
        "Regulamin spotkań znajdziesz na stronie klubu.",
        "Yarışmanın kurallarını nerede okuyabilirim?",
        "ゲームのルールを教えてください。",
        "게임 규칙은 어디에 있나요?",
    ],
)
def test_questions_about_rules_remain_eligible(text: str) -> None:
    assert not AnswerTime.read(text, QUESTION_TIME, []).target.ambiguous


@pytest.mark.parametrize(
    "sentence",
    [
        "Başlangıç saati: 08.10.",
        "Saat 08.10 ve 09.05.",
        "Treffen um 17.30 Uhr.",
        "Tören saat 18.10'da.",
    ],
)
def test_marked_clock_is_not_a_past_event(sentence: str) -> None:
    assert not read_dates(sentence, QUESTION_TIME).event_dates
    assert not AnswerTime.read(sentence, QUESTION_TIME, []).target.days


@pytest.mark.parametrize(
    ("question", "expected", "other"),
    [
        ("鍵はどこですか？", "鍵を貸し出します。", "鍵盤はホールです。"),
        ("車はいつですか？", "車が来るのは金曜日です。", "自転車が使えます。"),
        ("방은어디예요?", "방이 2층에 있습니다.", "방송은 오후에 시작해요."),
        ("책은얼마예요?", "책을 판매합니다.", "산책은 무료입니다."),
    ],
)
def test_a_one_letter_noun_is_not_a_substring(question: str, expected: str, other: str) -> None:
    from lyvure.retrieval.lexical import LexicalIndex
    from lyvure.retrieval.stopwords import shipped_stopwords

    index = LexicalIndex.build([(1, expected), (2, other)])
    assert index.coverage(question, shipped_stopwords()) == {1: 1.0, 2: 0.0}
