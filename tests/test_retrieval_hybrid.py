"""lyvure.retrieval.hybrid: the gate, the ranking, the related-facts rule, and the fail-safe."""

from __future__ import annotations

import asyncio
import logging
import random
import threading
from datetime import UTC, datetime
from typing import ClassVar
from unittest.mock import patch

import pytest

import lyvure.retrieval.hybrid as hybrid
from lyvure.config import Settings
from lyvure.db.models import Fact, FactStatus
from lyvure.embeddings import SYNTHESIS_FACT_LIMIT
from lyvure.retrieval.hybrid import (
    RELATED_COVERAGE_THRESHOLD,
    RELATED_FACT_LIMIT,
    HybridRetrievalConfig,
    ScoredFact,
    assemble_retrieval,
    is_possibly_related,
    qualifies,
    rank_score,
    retrieve_for_question,
    select_facts,
)
from lyvure.retrieval.index_cache import LexicalIndexCache
from lyvure.retrieval.lexical import LexicalIndex
from lyvure.retrieval.stopwords import StopwordLoadError

GUILD = 100000000000000001
CONFIG = HybridRetrievalConfig(
    similarity_threshold=0.40,
    coverage_threshold=0.5,
    similarity_floor=0.05,
    ranking_weight=0.5,
    fact_limit=SYNTHESIS_FACT_LIMIT,
)


def make_fact(fact_id: int, content: str = "irrelevant") -> Fact:
    return Fact(
        id=fact_id,
        guild_id=GUILD,
        channel_id=1,
        message_id=fact_id,
        content=content,
        embedding=b"\x00" * 4,
        status=FactStatus.ACTIVE,
        created_at=datetime(2026, 10, 1, tzinfo=UTC),
    )


def scored(fact_id: int, similarity: float, coverage: float) -> ScoredFact:
    return ScoredFact(fact=make_fact(fact_id), similarity=similarity, coverage=coverage)


def old_selection(results: list[tuple[Fact, float]], threshold: float) -> list[int]:
    """What /lyvure-ask selected before hybrid retrieval: top five by similarity, then the bar."""
    ranked = sorted(results, key=lambda pair: (-pair[1], pair[0].id))
    return [fact.id for fact, score in ranked[:SYNTHESIS_FACT_LIMIT] if score >= threshold]


class TestTheGate:
    @pytest.mark.parametrize(
        ("similarity", "coverage", "expected"),
        [
            (0.40, 0.0, True),  # the similarity bar, unchanged
            (0.3999, 0.0, False),
            (0.05, 0.5, True),  # both lexical bounds exactly
            (0.0499, 1.0, False),  # under the floor: words alone are not enough
            (0.39, 0.4999, False),  # under the coverage bar
            (-0.03, 0.9, False),  # the measured "werde"/"werden" case
            (0.2, 0.9, True),  # "Mentoriate": noise-level similarity, plain words
        ],
    )
    def test_boundaries(self, similarity: float, coverage: float, expected: bool) -> None:
        assert qualifies(scored(1, similarity, coverage), CONFIG) is expected

    @pytest.mark.parametrize("similarity", [float("nan"), float("inf"), float("-inf")])
    def test_an_unusable_vector_never_qualifies(self, similarity: float) -> None:
        assert not qualifies(scored(1, similarity, 1.0), CONFIG)

    def test_the_numbers_come_from_settings(self) -> None:
        overrides: dict[str, object] = {
            "discord_token": "x",
            "similarity_threshold": 0.33,
            "ask_lexical_coverage_threshold": 0.6,
            "ask_lexical_similarity_floor": 0.1,
            "ask_lexical_ranking_weight": 0.25,
        }
        settings = Settings(_env_file=None, **overrides)  # type: ignore[arg-type]
        assert HybridRetrievalConfig.from_settings(settings, fact_limit=4) == HybridRetrievalConfig(
            similarity_threshold=0.33,
            coverage_threshold=0.6,
            similarity_floor=0.1,
            ranking_weight=0.25,
            fact_limit=4,
        )


class TestTheRanking:
    def test_coverage_lifts_a_fact_that_contains_the_asked_word(self) -> None:
        # The diagnosis' "Wann findet die Wartung statt?": the embedding put
        # a different topic's fact first, on sentence shape alone.
        shape_only = scored(10, similarity=0.472, coverage=0.0)
        right_topic = scored(7, similarity=0.445, coverage=0.9)
        assert [s.fact.id for s in select_facts([shape_only, right_topic], CONFIG)] == [7, 10]
        assert rank_score(right_topic, CONFIG) == pytest.approx(0.445 + 0.45)

    def test_ties_break_by_ascending_fact_id(self) -> None:
        facts = [scored(fact_id, 0.5, 0.0) for fact_id in (9, 3, 7)]
        assert [s.fact.id for s in select_facts(facts, CONFIG)] == [3, 7, 9]

    def test_at_most_the_limit_is_kept(self) -> None:
        facts = [scored(fact_id, 0.9 - fact_id / 100, 0.0) for fact_id in range(1, 12)]
        assert [s.fact.id for s in select_facts(facts, CONFIG)] == [1, 2, 3, 4, 5]

    def test_a_limit_of_zero_keeps_nothing(self) -> None:
        config = HybridRetrievalConfig(0.4, 0.5, 0.05, 0.5, fact_limit=0)
        assert select_facts([scored(1, 0.9, 1.0)], config) == []

    def test_with_no_word_matches_it_is_exactly_the_old_selection(self) -> None:
        rng = random.Random(4)
        for _ in range(500):
            results = [
                (make_fact(fact_id), round(rng.uniform(-0.2, 0.9), rng.choice([1, 2, 4])))
                for fact_id in rng.sample(range(1, 60), rng.randint(0, 15))
            ]
            retrieval = assemble_retrieval(results, {}, CONFIG, lexical_available=False)
            assert [fact.id for fact in retrieval.facts] == old_selection(results, 0.40)


class TestTheOperatorSwitch:
    def test_floor_at_the_bar_and_no_weight_restore_the_previous_selection_exactly(
        self,
    ) -> None:
        # DEPLOYMENT.md's documented way back without a rollback:
        # ASK_LEXICAL_SIMILARITY_FLOOR=<SIMILARITY_THRESHOLD>, ASK_LEXICAL_RANKING_WEIGHT=0.
        switched_off = HybridRetrievalConfig(0.40, 0.5, 0.40, 0.0, SYNTHESIS_FACT_LIMIT)
        rng = random.Random(9)
        for _ in range(500):
            results = [
                (make_fact(fact_id), round(rng.uniform(-0.2, 0.9), 3))
                for fact_id in rng.sample(range(1, 60), rng.randint(0, 15))
            ]
            coverage = {fact.id: rng.choice([0.0, 0.3, 0.6, 1.0]) for fact, _ in results}
            retrieval = assemble_retrieval(results, coverage, switched_off, lexical_available=True)
            assert [fact.id for fact in retrieval.facts] == old_selection(results, 0.40)
            assert retrieval.related == []


class TestRelatedFacts:
    def test_only_when_nothing_qualified(self) -> None:
        results = [(make_fact(1), 0.5), (make_fact(2), 0.1)]
        retrieval = assemble_retrieval(results, {2: 0.3}, CONFIG, lexical_available=True)
        assert retrieval.facts == [results[0][0]]
        assert retrieval.related == []

    @pytest.mark.parametrize(
        ("similarity", "coverage", "expected"),
        [
            (0.05, RELATED_COVERAGE_THRESHOLD, True),
            (0.05, RELATED_COVERAGE_THRESHOLD - 0.001, False),
            (0.0499, 0.4, False),
            (0.39, 0.0, False),  # similarity alone never makes a fact "related"
            (float("nan"), 0.4, False),
        ],
    )
    def test_boundaries(self, similarity: float, coverage: float, expected: bool) -> None:
        assert is_possibly_related(scored(1, similarity, coverage), CONFIG) is expected

    def test_at_most_three_best_first(self) -> None:
        results = [(make_fact(fact_id), 0.1 + fact_id / 100) for fact_id in range(1, 7)]
        coverage = dict.fromkeys(range(1, 7), 0.3)
        retrieval = assemble_retrieval(results, coverage, CONFIG, lexical_available=True)
        assert len(retrieval.related) == RELATED_FACT_LIMIT
        assert [fact.id for fact in retrieval.related_facts] == [6, 5, 4]
        assert retrieval.facts == []

    def test_nothing_is_related_when_word_matching_failed(self) -> None:
        retrieval = assemble_retrieval([(make_fact(1), 0.35)], {}, CONFIG, lexical_available=False)
        assert retrieval.related == [] and retrieval.facts == []


class TestCounting:
    def test_found_by_words_only_counts_selected_facts_below_the_bar(self) -> None:
        results = [(make_fact(1), 0.6), (make_fact(2), 0.2), (make_fact(3), 0.1)]
        retrieval = assemble_retrieval(
            results, {1: 0.0, 2: 0.9, 3: 0.4}, CONFIG, lexical_available=True
        )
        # 0.2 + 0.5 x 0.9 outranks 0.6 + 0: the fact containing the words leads.
        assert [fact.id for fact in retrieval.facts] == [2, 1]
        assert retrieval.found_by_words_only == 1
        assert retrieval.active_fact_count == 3


class TestRetrieveForQuestion:
    FACTS: ClassVar[list[Fact]] = [
        make_fact(1, "Das Mentoriat findet jeden Dienstag um 16 Uhr statt."),
        make_fact(2, "Ein zweites Mentoriat gibt es donnerstags um 10 Uhr."),
        make_fact(3, "Die Serverwartung ist jeden Donnerstag."),
    ]

    def results(self, *similarities: float) -> list[tuple[Fact, float]]:
        return list(zip(self.FACTS, similarities, strict=True))

    async def test_a_keyword_finds_every_fact_that_contains_it(self) -> None:
        retrieval = await retrieve_for_question(
            self.results(0.2, 0.19, 0.22),
            question="Mentoriate",
            guild_id=GUILD,
            config=CONFIG,
            cache=LexicalIndexCache(),
        )
        assert [fact.id for fact in retrieval.facts] == [1, 2]
        assert retrieval.found_by_words_only == 2
        assert retrieval.lexical_available

    async def test_no_facts_means_nothing_and_no_thread(self) -> None:
        with patch("asyncio.to_thread", side_effect=AssertionError):
            retrieval = await retrieve_for_question(
                [], question="x", guild_id=GUILD, config=CONFIG, cache=LexicalIndexCache()
            )
        assert retrieval.facts == [] and retrieval.related == []
        assert retrieval.active_fact_count == 0

    async def test_the_word_scoring_runs_off_the_event_loop_thread(self) -> None:
        import numpy as np

        loop_thread = threading.get_ident()
        seen: list[int] = []
        original = LexicalIndex.coverage_values

        def recording(self: LexicalIndex, question: str, stopwords: frozenset[str]) -> np.ndarray:
            seen.append(threading.get_ident())
            return original(self, question, stopwords)

        with patch.object(LexicalIndex, "coverage_values", recording):
            await retrieve_for_question(
                self.results(0.2, 0.2, 0.2),
                question="Mentoriate",
                guild_id=GUILD,
                config=CONFIG,
                cache=LexicalIndexCache(),
            )
        assert seen and all(thread != loop_thread for thread in seen)

    async def test_the_event_loop_keeps_running_while_a_large_guild_is_scored(self) -> None:
        facts = [
            make_fact(fact_id, f"Fakt Nummer {fact_id} über das Thema{fact_id % 97} im Kanal")
            for fact_id in range(1, 3001)
        ]
        ticks = 0
        stop = asyncio.Event()

        async def ticker() -> None:
            nonlocal ticks
            while not stop.is_set():
                ticks += 1
                await asyncio.sleep(0)

        task = asyncio.create_task(ticker())
        await retrieve_for_question(
            [(fact, 0.1) for fact in facts],
            question="Thema12 Kanal",
            guild_id=GUILD,
            config=CONFIG,
            cache=LexicalIndexCache(),
        )
        stop.set()
        await task
        assert ticks > 1

    @pytest.mark.parametrize(
        "failure",
        [RuntimeError("scorer bug"), MemoryError(), StopwordLoadError("files missing")],
        ids=["bug", "memory", "stopwords"],
    )
    async def test_a_failing_word_matcher_falls_back_to_similarity_and_warns_once(
        self, failure: BaseException, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch.object(hybrid, "shipped_stopwords", side_effect=failure),
            caplog.at_level(logging.DEBUG, logger="lyvure.retrieval.hybrid"),
        ):
            retrieval = await retrieve_for_question(
                self.results(0.45, 0.2, 0.41),
                question="Mentoriate",
                guild_id=GUILD,
                config=CONFIG,
                cache=LexicalIndexCache(),
            )
        assert [fact.id for fact in retrieval.facts] == [1, 3]
        assert not retrieval.lexical_available
        assert retrieval.related == []
        records = [record for record in caplog.records if record.name == "lyvure.retrieval.hybrid"]
        assert len(records) == 1 and records[0].levelno == logging.WARNING
        assert "Mentoriat" not in records[0].getMessage()

    async def test_a_failing_index_build_falls_back_too(self) -> None:
        with patch.object(LexicalIndex, "build", side_effect=ValueError("broken")):
            retrieval = await retrieve_for_question(
                self.results(0.45, 0.2, 0.1),
                question="Mentoriate",
                guild_id=GUILD,
                config=CONFIG,
                cache=LexicalIndexCache(),
            )
        assert [fact.id for fact in retrieval.facts] == [1]
        assert not retrieval.lexical_available

    async def test_a_thread_that_cannot_start_falls_back_on_the_loop(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch.object(
                hybrid.asyncio,
                "to_thread",
                side_effect=RuntimeError("cannot schedule new futures after shutdown"),
            ),
            caplog.at_level(logging.WARNING, logger="lyvure.retrieval.hybrid"),
        ):
            retrieval = await retrieve_for_question(
                self.results(0.45, 0.2, 0.41),
                question="Mentoriate",
                guild_id=GUILD,
                config=CONFIG,
                cache=LexicalIndexCache(),
            )
        assert [fact.id for fact in retrieval.facts] == [1, 3]
        assert len(caplog.records) == 1

    async def test_concurrent_questions_during_a_fact_change_each_see_their_own_facts(
        self,
    ) -> None:
        cache = LexicalIndexCache()
        before = [(fact, 0.1) for fact in self.FACTS[:2]]
        added = make_fact(4, "Das Sommerfest ist am 1. August.")
        after = [*before, (added, 0.1)]

        async def ask(results: list[tuple[Fact, float]], question: str) -> list[int]:
            retrieval = await retrieve_for_question(
                results, question=question, guild_id=GUILD, config=CONFIG, cache=cache
            )
            return [fact.id for fact in retrieval.facts]

        outcomes = await asyncio.gather(
            *(ask(before if index % 2 else after, "Sommerfest") for index in range(40))
        )
        for index, outcome in enumerate(outcomes):
            assert outcome == ([] if index % 2 else [4])
        assert await ask(after, "Sommerfest") == [4]


@pytest.mark.parametrize(
    ("question", "subject"),
    [
        (
            "Atölye eğitimi ne zaman ve yanımda hangi belgeleri getirmeliyim?",
            "Atölye eğitimi her pazar saat 14.00'te.",
        ),
        (
            "Wo ist der Programmierkurs und welche Materialien brauche ich fürs Mittagessen?",
            "Der Programmierkurs ist im Raum 9.",
        ),
        (
            "When is the autumn fair and which materials should participants provide?",
            "The autumn fair starts on Tuesday.",
        ),
        (
            "¿Cuándo es la exposición escolar y qué materiales necesito para participar?",
            "La exposición escolar es el jueves.",
        ),
        ("When should I register and what equipment should I bring?", "Register online."),
        ("Quando é a reunião? Que documentos preciso apresentar?", "A reunião é na quarta."),
        ("Quand est le concert ? Quels vêtements faut-il apporter ?", "Le concert est en mai."),
        ("Kiedy jest zbiórka i jaki sprzęt jest wymagany?", "Zbiórka jest w grudniu."),
        ("料理教室はいつですか？必要な材料は何ですか？", "料理教室は金曜の朝です。"),
        ("料理教室はいつですか？必要な材料は何ですか？", "必要な材料は卵です。"),
        ("水泳部の受付はどこですか？そしてどの書類が必要ですか？", "水泳部の受付はプールです。"),
        ("음악동아리는언제모여요? 필요한교재는뭐예요?", "음악 동아리는 월요일에 모여요."),
        ("음악동아리는언제모여요? 필요한교재는뭐예요?", "필요한 교재는 교과서입니다."),
        ("공연은 어디예요? 준비물을 어떻게 챙겨야 해요?", "공연은 광장입니다."),
        ("합창단은언제모여요 그리고준비물은무엇인가요", "합창단은 수요일에 모여요."),
    ],
)
async def test_two_requests_can_have_independent_support(question: str, subject: str) -> None:
    """An unsupported second question cannot hide a documented first answer."""
    found = await retrieve_for_question(
        [
            (make_fact(1, subject), 0.31),
            (make_fact(2, "Different"), 0.31),
            (make_fact(3, subject), 0.01),
        ],
        question=question,
        guild_id=GUILD,
        config=CONFIG,
        cache=LexicalIndexCache(),
    )
    assert [f.id for f in found.facts] == [1]


async def test_joint_topic_does_not_match_an_ordinary_conjunction() -> None:
    """A single subject joined by 'and' must not qualify on one generic noun."""
    found = await retrieve_for_question(
        [(make_fact(1, "The club code"), 0.31)],
        question="What are club rules and liability requirements?",
        guild_id=GUILD,
        config=CONFIG,
        cache=LexicalIndexCache(),
    )
    assert not found.facts


def test_all_score_views_match_pair_selection_even_at_exact_boundaries() -> None:
    """Compare the vector path with the scalar definition, including fallback lists."""
    from dataclasses import replace

    import numpy as np

    from lyvure.fact_texts import FactTexts
    from lyvure.vector_index import SimilarityScores

    rng = random.Random(12)
    values = (0.0, 0.0499, 0.05, 0.39, 0.40, 0.41, 0.8, 1.0, float("nan"), float("inf"), -0.3)
    weights = (0.0, 0.24, 0.25, 0.49, 0.5, 0.9, 1.0)
    for count in (0, 1, 5, 40, 500):
        facts = tuple(make_fact(i) for i in rng.sample(range(1, 1000), count))
        for _ in range(10):
            scores = [rng.choice(values) for _ in facts]
            batch = SimilarityScores(
                FactTexts(tuple((f.id, f.content) for f in facts)),
                np.array([f.id for f in facts], dtype=np.int64),
                np.array(scores, dtype=np.float64),
                facts,
            )
            pairs = list(zip(facts, scores, strict=True))
            for limit in (-1, 0, 1, 5, 16):
                config = replace(CONFIG, fact_limit=limit)
                for coverage in ({}, {f.id: rng.choice(weights) for f in facts}):
                    result = assemble_retrieval(
                        batch, coverage, config, lexical_available=bool(coverage)
                    )
                    expected = assemble_retrieval(
                        pairs, coverage, config, lexical_available=bool(coverage)
                    )
                    assert result == expected


async def test_score_view_keeps_stable_related_facts_and_similarity_fallback() -> None:
    """A missing lexical index must still use the original semantic field."""
    import numpy as np

    from lyvure.vector_index import VectorIndex

    vector = np.array([1.0, 0.0], dtype=np.float32)
    facts = [
        make_fact(i, "Festival" if i != 3 else "Painting").model_copy(
            update={
                "embedding": np.array(
                    [1.0, 5.0] if i != 3 else [0.0, 1.0], dtype=np.float32
                ).tobytes()
            }
        )
        for i in (4, 3, 2, 1)
    ]
    silence = np.zeros_like(vector).tobytes()
    facts.extend(
        make_fact(i, "Other").model_copy(update={"embedding": silence}) for i in range(5, 25)
    )
    index = VectorIndex.build(facts, (), vector.size)
    snapshot = index.compare_all(vector)
    assert not snapshot.values.flags.writeable
    assert snapshot.texts is index.texts
    cache = LexicalIndexCache()
    uncertain = await retrieve_for_question(
        snapshot, question="Festival food", guild_id=GUILD, config=CONFIG, cache=cache
    )
    assert [f.id for f in uncertain.related_facts] == [1, 2, 4]
    uncertain.related_facts[0].content = "Unrelated"
    with patch.object(cache, "for_snapshot", side_effect=RuntimeError):
        fallback = await retrieve_for_question(
            index.compare_all(np.array([0.0, 1.0])),
            question="Festival",
            guild_id=GUILD,
            config=CONFIG,
            cache=cache,
        )
    assert not fallback.lexical_available
    assert [f.id for f in fallback.facts] == [3, 1, 2, 4]
    assert fallback.facts[1].content == "Festival"


async def test_word_index_reads_unchanged_texts_once_per_snapshot() -> None:
    """Different embeddings over the same texts need only one set fingerprint.

    Notes
    -----
    Warm hits should not serialize the server's texts again. Two simultaneous
    questions can hold different generations. Even a late read of the older one
    must use its own labels without changing a later search's results.
    """
    import hashlib

    import numpy as np

    from lyvure.vector_index import VectorIndex

    def snapshot(subject: str) -> VectorIndex:
        facts = [
            make_fact(i, text).model_copy(
                update={"embedding": np.array([1.0, 5.0], dtype=np.float32).tobytes()}
            )
            for i, text in ((2, "Clouds"), (1, subject))
        ]
        return VectorIndex.build(facts, (), 2)

    cache = LexicalIndexCache()
    early, late = snapshot("Festival"), snapshot("Museum")

    async def lookup(index: VectorIndex, query: str, scale: float = 1.0) -> list[int]:
        retrieval = await retrieve_for_question(
            index.compare_all(np.array([scale, 0.0])),
            question=query,
            guild_id=GUILD,
            config=CONFIG,
            cache=cache,
        )
        assert retrieval.lexical_available
        return [f.id for f in retrieval.facts]

    with patch("hashlib.blake2b", wraps=hashlib.blake2b) as fingerprint:
        assert await lookup(early, "Festival") == [1]
        assert await lookup(early, "Clouds", 2.0) == [2]
        assert fingerprint.call_count == 1
        assert await lookup(late, "Festival") == []
        assert await lookup(early, "Festival") == [1]
        assert await lookup(late, "Museum") == [1]
        assert fingerprint.call_count == 2
    assert cache.statistics().guilds == 1
