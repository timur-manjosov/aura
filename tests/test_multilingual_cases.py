"""Locale balance and independent labels for the multilingual acceptance set."""

from __future__ import annotations

from lyvure.i18n import SUPPORTED_LOCALES


def test_parallel_questions_and_extraction_sources() -> None:
    """Changing one language must not silently change its evaluation denominator."""
    from multilingual_cases import OUT_OF_SCOPE, REQUIRED, groups

    servers = list(groups())
    assert len(servers) == len(SUPPORTED_LOCALES)
    assert {s.locale for _, s, _ in servers} == set(SUPPORTED_LOCALES)
    for _, server, batches in servers:
        assert len(server.facts) == len({f.key for f in server.facts}) == 12
        assert server.fact("old").replaced_by == "clock"
        assert len(server.questions) == len({q.key for q in server.questions}) == 24
        assert {q.key: q.needs for q in server.questions if q.answerable} == REQUIRED
        assert len(REQUIRED) == 14
        assert {q.key for q in server.questions if not q.answerable} >= OUT_OF_SCOPE
        assert len(OUT_OF_SCOPE) == 4
        for q in server.questions:
            assert q.text.strip()
            for key in q.needs:
                assert server.fact(key).replaced_by is None
        assert REQUIRED["dual"] == ("room", "dance")
        assert REQUIRED["dispute"] == ("early", "late")
        assert len(batches) == 6
        assert server.fact("old").text == batches["correction"][0]
        assert server.fact("clock").text in batches["correction"][1]
        assert all(m.strip() for batch in batches.values() for m in batch)


def test_scoring_finds_misses_second_sources_and_unrelated_matches() -> None:
    """A source in sixth place, silence or one side of a conflict cannot inflate recall."""
    from multilingual_acceptance import score
    from multilingual_cases import OUT_OF_SCOPE, REQUIRED

    returned = {**REQUIRED, **dict.fromkeys(OUT_OF_SCOPE, ())}
    returned["dual"] = ("dance", "date", "age", "pass", "loan", "room")
    returned["dispute"] = ("clock", "early", "late")
    returned["when"] = ()
    returned["noise"] = ("room",)
    result = score(returned)
    assert result.complete == 12
    assert result.recall == 12.5 / 14
    assert result.mrr == 12.5 / 14
    assert result.fpr == 1 / 4


def test_switched_servers_pair_each_question_language_with_every_other_source() -> None:
    """A UI-language-only answer cannot pass a cross-language check."""
    from multilingual_cases import groups, language_switches

    originals = {server.locale: server for _, server, _ in groups()}
    pairs = set()
    for target, server in language_switches():
        assert target != server.locale
        assert len(server.questions) == 12
        originals_by_key = {q.key: q for q in originals[target].questions}
        for question in server.questions:
            assert question == originals_by_key[question.key]
            if not question.needs:
                continue
            origins = {
                lang
                for lang, original in originals.items()
                if all(original.fact(k).text == server.fact(k).text for k in question.needs)
            }
            assert len(origins) == 1
            pair = (target, origins.pop())
            assert pair not in pairs
            pairs.add(pair)
        assert server.fact("old").replaced_by == "clock"
    assert pairs == {
        (target, origin) for target in originals for origin in originals if target != origin
    }


def test_ground_truth_excludes_superseded_quotes_and_noise() -> None:
    """Capture is scored by original source, before coalescing any duplicates."""
    from multilingual_cases import CAPTURE_SOURCES, groups

    for _, _, batches in groups():
        assert set(batches) == CAPTURE_SOURCES.keys()
        for key, batch in batches.items():
            assert set(CAPTURE_SOURCES[key]) <= set(range(len(batch)))
        assert CAPTURE_SOURCES["correction"] == (1, 2)
        assert CAPTURE_SOURCES["noise"] == ()
        assert sum(len(indices) for indices in CAPTURE_SOURCES.values()) == 12


def test_acceptance_rejects_missing_sources_unrelated_hits_and_bad_dates() -> None:
    """Keep timing out of the acceptance gate."""
    from multilingual_acceptance import Scores

    good = Scores(1.0, 14, 0.96, 0.0)
    assert good.acceptable([])
    assert not good.acceptable(["leading"])
    assert not Scores(13 / 14, 13, 0.92, 0).acceptable([])
    assert not Scores(1, 14, 1, 0.25).acceptable([])
