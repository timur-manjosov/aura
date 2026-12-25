"""The care scan's pair choice and duplicate test (Stufe 6h)."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from lyvure.care.pairs import (
    DUPLICATE_MIN_SIMILARITY,
    MAX_COMPARED_CHARS,
    CareFact,
    added_words,
    choose_pairs,
    is_duplicate,
)


def _fact(fact_id: int, content: str, vector: list[float] | np.ndarray) -> CareFact:
    return CareFact(fact_id=fact_id, content=content, vector=np.asarray(vector, dtype=np.float32))


class TestDuplicates:
    @pytest.mark.parametrize(
        ("first", "second"),
        [
            (
                "Spenden für den Server gehen an das Konto des Vereins.",
                "Kurz zur Erinnerung: Spenden für den Server gehen an das Konto des Vereins.",
            ),
            (
                "Bug reports go to the #bugs channel.",
                "Quick reminder: bug reports go to the #bugs channel.",
            ),
            ("寄付はサーバー基金へ。", "念のため：寄付はサーバー基金へ。"),
        ],
    )
    def test_the_same_sentence_with_an_intro_is_a_duplicate(self, first: str, second: str) -> None:
        assert is_duplicate(first, second, 0.9)
        assert is_duplicate(second, first, 0.9)

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            # A change word in the added part changes the claim.
            ("Der Spieleabend ist am Freitag.", "Leider nicht: Der Spieleabend ist am Freitag."),
            ("Game night is on Friday.", "Cancelled: game night is on Friday."),
            ("ゲームナイトは金曜日。", "ゲームナイトは金曜日。中止"),
            # A different number is a different fact.
            ("Der Spieleabend beginnt um 19 Uhr.", "Der Spieleabend beginnt um 20 Uhr."),
            # Inserted inside, not around: a changed sentence.
            ("Der Raid ist am Montag.", "Der Raid ist nicht mehr am Montag."),
        ],
    )
    def test_a_changed_claim_is_not_a_duplicate(self, first: str, second: str) -> None:
        assert not is_duplicate(first, second, 0.95)

    def test_low_similarity_is_never_a_duplicate(self) -> None:
        text = "Spenden gehen an das Konto des Vereins."
        assert not is_duplicate(text, "Kurz: " + text, DUPLICATE_MIN_SIMILARITY - 0.01)

    def test_a_much_longer_fact_is_not_a_duplicate(self) -> None:
        short = "Quiz am Freitag."
        long = short + " " + "Bringt Snacks und gute Laune mit, wir freuen uns auf alle. " * 3
        assert not is_duplicate(short, long, 0.9)

    @pytest.mark.parametrize("text", ["", " ", "\u200b", "🎲", "İ"])
    def test_degenerate_text_never_raises(self, text: str) -> None:
        assert is_duplicate(text, text, 1.0) in (True, False)
        assert added_words(text, text + " x") in (None, "x", "")

    def test_nan_similarity_is_not_a_duplicate(self) -> None:
        assert not is_duplicate("a b c", "a b c", math.nan)


class TestChoosePairs:
    def test_fewer_than_two_facts_choose_nothing(self) -> None:
        assert choose_pairs([]).candidates == ()
        assert choose_pairs([_fact(1, "x", [1.0, 0.0])]).duplicates == ()

    def test_incompatible_vectors_never_form_pairs(self) -> None:
        bad = _fact(1, "a", [1.0, 0.0, 0.0])
        a = _fact(2, "first", [1.0, 0.0])
        b = _fact(3, "second", [1.0, 0.0])
        assert choose_pairs([bad, a]).candidates == ()
        for facts in ([bad, a, b], [a, b, bad]):
            assert [(p.older_id, p.newer_id) for p in choose_pairs(facts).candidates] == [(2, 3)]

    def test_neighbours_below_one_are_refused(self) -> None:
        with pytest.raises(ValueError):
            choose_pairs([_fact(1, "a", [1.0]), _fact(2, "b", [1.0])], neighbours_per_fact=0)

    def test_similar_pair_is_a_candidate_with_the_older_first(self) -> None:
        facts = [
            _fact(7, "Der Spieleabend am Freitag fällt aus.", [1.0, 0.1]),
            _fact(3, "Der Spieleabend ist am Samstag.", [1.0, 0.2]),
            _fact(5, "Spenden gehen an den Verein.", [0.0, 1.0]),
        ]
        choice = choose_pairs(facts)
        assert [(pair.older_id, pair.newer_id) for pair in choice.candidates] == [(3, 7)]

    def test_subject_overlap_finds_a_place_change_below_the_similarity_bar(self) -> None:
        # Similarity 0.4: below 0.53, above the 0.30 floor; the subject word is shared.
        angle = math.acos(0.4)
        facts = [
            _fact(1, "Der Stammtisch trifft sich im Gasthaus Linde.", [1.0, 0.0]),
            _fact(
                2,
                "Der Stammtisch trifft sich jetzt im Café Rose.",
                [math.cos(angle), math.sin(angle)],
            ),
        ] + [
            _fact(10 + i, f"Unrelated fact number {i} about topic{i}x.", [0.0, 1.0])
            for i in range(30)
        ]
        candidates = choose_pairs(facts).candidates
        assert (1, 2) in {(pair.older_id, pair.newer_id) for pair in candidates}

    def test_zero_and_nan_vectors_score_nothing(self) -> None:
        facts = [
            _fact(1, "a", [0.0, 0.0]),
            _fact(2, "b", [math.nan, 1.0]),
            _fact(3, "c", [1.0, 0.0]),
        ]
        choice = choose_pairs(facts)
        assert choice.candidates == () and choice.duplicates == ()

    def test_each_fact_contributes_at_most_k_partners(self) -> None:
        facts = [
            _fact(i, f"Sentence {i} about the same raid.", [1.0, 0.001 * i]) for i in range(1, 41)
        ]
        choice = choose_pairs(facts, neighbours_per_fact=3)
        partners: dict[int, int] = {}
        for pair in choice.candidates:
            partners[pair.older_id] = partners.get(pair.older_id, 0) + 1
            partners[pair.newer_id] = partners.get(pair.newer_id, 0) + 1
        assert max(partners.values()) <= 3
        assert len(choice.candidates) <= 40 * 3 // 2

    def test_block_wise_similarity_equals_the_full_matrix(self) -> None:
        rng = np.random.default_rng(6)
        vectors = rng.normal(size=(700, 16)).astype(np.float32)
        vectors[350:400] = vectors[0] + rng.normal(scale=0.05, size=(50, 16)).astype(np.float32)
        facts = [_fact(i + 1, f"fact {i}", vectors[i]) for i in range(700)]
        unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        full = unit @ unit.T
        expected = {
            (i + 1, j + 1) for i in range(700) for j in range(i + 1, 700) if full[i, j] >= 0.53
        }
        choice = choose_pairs(facts, neighbours_per_fact=1000)
        found = {(pair.older_id, pair.newer_id) for pair in choice.candidates}
        assert found == expected

    def test_two_thousand_facts_stay_within_bounds(self) -> None:
        rng = np.random.default_rng(1)
        vectors = rng.normal(size=(2000, 384)).astype(np.float32)
        facts = [
            _fact(i + 1, f"Fakt {i} über Thema{i % 97} und Ort{i % 89}.", vectors[i])
            for i in range(2000)
        ]
        started = time.perf_counter()
        choice = choose_pairs(facts)
        assert time.perf_counter() - started < 20
        assert len(choice.candidates) <= 2000 * 3 // 2

    def test_unicode_never_raises(self) -> None:
        texts = [
            "",
            "\u200b\u200d",
            "👨‍👩‍👧‍👦 Treffen",
            "\u202eمرحبا\u202c",
            "İıIi",
            "한국어 테스트",
            "日本語のテキスト",
        ]
        facts = [_fact(i + 1, text, [1.0, 0.01 * i]) for i, text in enumerate(texts)]
        choose_pairs(facts)


class TestOversizedText:
    def test_a_fact_past_the_compared_length_is_never_a_duplicate(self) -> None:
        long = "Spenden gehen an das Orga-Team. " * 200
        assert len(long) > MAX_COMPARED_CHARS
        assert not is_duplicate(long, "Hinweis: " + long, 0.99)

    def test_huge_facts_are_chosen_quickly(self) -> None:
        rng = np.random.default_rng(3)
        base = rng.normal(size=16).astype(np.float32)
        huge = "Der Brettspielabend am 15. Januar fällt aus und wird verschoben. " * 3000
        facts = [
            CareFact(index, huge + str(index), base + rng.normal(scale=0.01, size=16))
            for index in range(40)
        ]
        started = time.monotonic()
        choice = choose_pairs(facts)
        assert time.monotonic() - started < 5.0
        assert choice.candidates and not choice.duplicates
