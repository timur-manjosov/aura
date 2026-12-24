"""Integrity of the invented game-night acceptance cases (scripts/game_night_cases.py).

The acceptance run (scripts/game_night_acceptance.py) judges a real model
against these cases, so a broken case would read as a broken bot. Free: no model
and no embedding are used here.
"""

from __future__ import annotations

import pytest

from game_night_cases import (
    QUESTION_TIME,
    SERVERS,
    GameNightServer,
    all_questions,
    case_key,
    forbidden_hits,
    is_dev_case,
)

SUPPORTED: frozenset[str] = frozenset(
    {"en-US", "es-ES", "pt-BR", "de", "fr", "tr", "pl", "ja", "ko"}
)


def test_every_supported_locale_has_a_server() -> None:
    assert {server.locale for server in SERVERS} == SUPPORTED


def test_case_keys_are_unique() -> None:
    keys = [case_key(server, question) for server, question in all_questions()]

    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("server", SERVERS, ids=lambda server: server.locale)
def test_every_needed_fact_exists_and_is_current(server) -> None:
    current = {fact.key for fact in server.facts if fact.replaced_by is None}
    for question in server.questions:
        assert set(question.needs) <= current, question.key


@pytest.mark.parametrize("server", SERVERS, ids=lambda server: server.locale)
def test_every_replacement_points_at_a_fact_of_the_server(server) -> None:
    keys = {fact.key for fact in server.facts}
    for fact in server.facts:
        assert fact.replaced_by is None or fact.replaced_by in keys


@pytest.mark.parametrize("server", SERVERS, ids=lambda server: server.locale)
def test_no_needed_fact_trips_a_forbidden_pattern(server) -> None:
    # A forbidden pattern marks an outdated or invented statement; if a fact an
    # answer needs matched one, a correct answer would be judged wrong.
    facts = {fact.key: fact for fact in server.facts}
    for question in server.questions:
        for key in question.needs:
            assert forbidden_hits(server, question, facts[key].text) == [], (question.key, key)


def test_both_halves_hold_answerable_and_negative_cases() -> None:
    kinds = {(is_dev_case(s, q), q.kind) for s, q in all_questions()}

    for dev in (True, False):
        assert (dev, "answer") in kinds
        assert (dev, "negative") in kinds


@pytest.mark.parametrize("server", SERVERS, ids=lambda server: server.locale)
def test_colloquial_time_cases_have_a_control_on_the_real_question_day(
    server: GameNightServer,
) -> None:
    """Friday's recurring event gives no start time for Saturday."""
    assert QUESTION_TIME.date().isoformat() == "2026-12-18"
    by_key = {question.key: question for question in server.questions}
    original = by_key["time-slang"]
    if server.locale == "de":
        assert original.kind == "answer" and original.needs == ("time",)
    else:
        assert original.kind == "negative" and not original.needs
        positive = by_key["time-slang-today"]
        assert positive.kind == "answer" and positive.needs == ("time",)
        assert positive.text != original.text
