"""Which facts /lyvure-ask hands to synthesis: embedding similarity OR the question's own words.

/lyvure-ask used to keep a fact only if its embedding similarity to the question
reached SIMILARITY_THRESHOLD (0.40). For a single keyword, an inflected form, a
compound or a casual phrasing the embedding model scores near its noise floor
(about 0.20 against any fact), so a fact that plainly contains the word never
reached the model and the asker was told nothing was recorded.

**The gate.** A fact qualifies when

* its similarity is at least SIMILARITY_THRESHOLD, unchanged; or
* its lexical coverage (lyvure.retrieval.lexical) is at least
  ASK_LEXICAL_COVERAGE_THRESHOLD **and** its similarity is at least
  ASK_LEXICAL_SIMILARITY_FLOOR.

**The ranking.** Qualifying facts are ordered by
similarity + ASK_LEXICAL_RANKING_WEIGHT x coverage, ties by ascending fact ID,
and the first SYNTHESIS_FACT_LIMIT are kept -- the same bound as before.

The three numbers come from the quality diagnosis of 2026-10-02 (Section 4),
measured on 77 hand-written questions over a real guild's facts: 74 instead of
47 found their facts, with the same 6 of 24 unrelated questions selecting
anything and precision 0.90 instead of 0.83. Their reasons are at each setting
in lyvure.config.

**When nothing qualifies,** up to `RELATED_FACT_LIMIT` facts that contain part
of the question's subject are returned as "possibly related" -- shown verbatim,
never handed to a model (see lyvure.commands.ask).

**For /lyvure-ask only.** Proactive relief and extraction dedup keep calling
lyvure.embeddings.find_similar_facts and best_similarity exactly as before, with
their own calibrated thresholds; a structural test keeps them from importing
this package.

**Fail-safe.** If word matching cannot run -- the stopword files are missing,
or anything in the scorer raises -- the question is answered from similarity
alone, which is exactly the selection before this module existed, and one
WARNING is logged. It never turns into an error reply.

Accepts immutable vector scores or pre-scored facts. Never opens a
connection or calls Discord or a language model.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from lyvure.config import Settings
from lyvure.db.models import Fact
from lyvure.retrieval.index_cache import LexicalIndexCache
from lyvure.retrieval.lexical import LexicalIndex
from lyvure.retrieval.stopwords import shipped_stopwords
from lyvure.text_normalization import normalize
from lyvure.vector_index import SimilarityScores

logger = logging.getLogger(__name__)

# The one process-wide cache /lyvure-ask uses. Process-wide on purpose, unlike
# the database connection and the embedding model, which live on the client:
# it holds only data derived from facts the caller passes in, every entry is
# keyed by the exact facts it was built from, and losing it costs one rebuild.
SHARED_INDEX_CACHE: Final = LexicalIndexCache()

# A fact is "possibly related" to a question nothing qualified for when its
# coverage reaches this -- a quarter of the question's weighted subject -- and
# its similarity reaches the gate's floor. Measured on every invented question
# that should select nothing (greetings, off-topic questions, sound-alikes,
# questions about topics that do not exist): 5 of 235 got a related list, at
# most 1 of 10 in any one set; on the real guild's 24 such questions, 1. The
# quality diagnosis also proposed "or similarity >= 0.30"; that half showed a
# list for 17 to 37 percent of the same questions, so it is not used.
RELATED_COVERAGE_THRESHOLD: Final = 0.25

# How many possibly related facts are listed: a pointer, not an answer.
RELATED_FACT_LIMIT: Final = 3


@dataclass(frozen=True, slots=True)
class HybridRetrievalConfig:
    """The numbers the gate and the ranking use.

    Attributes
    ----------
    similarity_threshold
        A fact at or above this similarity qualifies on similarity alone.
    coverage_threshold
        A fact at or above this lexical coverage qualifies by its words...
    similarity_floor
        ...provided its similarity is at least this.
    ranking_weight
        How much coverage adds to similarity when qualifying facts are ranked.
    fact_limit
        How many qualifying facts are kept.
    """

    similarity_threshold: float
    coverage_threshold: float
    similarity_floor: float
    ranking_weight: float
    fact_limit: int

    @classmethod
    def from_settings(cls, settings: Settings, *, fact_limit: int) -> HybridRetrievalConfig:
        """Read the gate's numbers from the loaded settings.

        Parameters
        ----------
        settings
            Loaded configuration.
        fact_limit
            How many facts may reach synthesis (SYNTHESIS_FACT_LIMIT).

        Returns
        -------
        HybridRetrievalConfig
            The configuration.
        """
        return cls(
            similarity_threshold=settings.similarity_threshold,
            coverage_threshold=settings.ask_lexical_coverage_threshold,
            similarity_floor=settings.ask_lexical_similarity_floor,
            ranking_weight=settings.ask_lexical_ranking_weight,
            fact_limit=fact_limit,
        )


@dataclass(frozen=True, slots=True)
class ScoredFact:
    """One active fact with both of its scores for one question.

    Attributes
    ----------
    fact
        The fact.
    similarity
        Its embedding similarity (lyvure.embeddings.best_similarity); NaN for an
        unusable stored vector.
    coverage
        Its lexical coverage, in [0, 1]; 0 when word matching is unavailable.
    """

    fact: Fact
    similarity: float
    coverage: float


def qualifies(scored: ScoredFact, config: HybridRetrievalConfig) -> bool:
    """Report whether a fact may reach synthesis for this question.

    Parameters
    ----------
    scored
        The fact and its two scores.
    config
        The gate's numbers.

    Returns
    -------
    bool
        True when its similarity reaches the threshold, or its coverage
        reaches the coverage threshold while its similarity reaches the
        floor. Always False for a non-finite similarity: a fact whose vector
        is unusable can lose a score, never gain one.

    Notes
    -----
    The floor exists because coverage alone admitted measured false hits:
    "Wie werde ich Mentor?" matched an unrelated fact through "werde"/"werden"
    at an embedding similarity of -0.03. A floor of 0.05 removed it and lost
    nothing measured; higher floors started losing correct matches.
    """
    if not math.isfinite(scored.similarity):
        return False
    if scored.similarity >= config.similarity_threshold:
        return True
    return (
        scored.coverage >= config.coverage_threshold
        and scored.similarity >= config.similarity_floor
    )


def is_possibly_related(scored: ScoredFact, config: HybridRetrievalConfig) -> bool:
    """Report whether a fact may be listed as possibly related when nothing qualified.

    Parameters
    ----------
    scored
        The fact and its two scores.
    config
        The gate's floor.

    Returns
    -------
    bool
        True when its coverage reaches `RELATED_COVERAGE_THRESHOLD` and its
        similarity, finite, reaches the gate's floor.
    """
    return (
        math.isfinite(scored.similarity)
        and scored.coverage >= RELATED_COVERAGE_THRESHOLD
        and scored.similarity >= config.similarity_floor
    )


def rank_score(scored: ScoredFact, config: HybridRetrievalConfig) -> float:
    """Return the number qualifying facts are ordered by, highest first.

    Parameters
    ----------
    scored
        A fact and its two scores.
    config
        The ranking weight.

    Returns
    -------
    float
        similarity + ranking_weight x coverage.
    """
    return scored.similarity + config.ranking_weight * scored.coverage


def _ranked(scored_facts: Sequence[ScoredFact], config: HybridRetrievalConfig) -> list[ScoredFact]:
    """Order facts by descending `rank_score`, ties by ascending fact ID."""
    return sorted(scored_facts, key=lambda scored: (-rank_score(scored, config), scored.fact.id))


def select_facts(
    scored_facts: Sequence[ScoredFact], config: HybridRetrievalConfig
) -> list[ScoredFact]:
    """Apply the gate and the ranking.

    Parameters
    ----------
    scored_facts
        Every active fact of the guild with its scores.
    config
        The gate's and the ranking's numbers.

    Returns
    -------
    list[ScoredFact]
        At most `config.fact_limit` qualifying facts, by descending
        `rank_score`, ties broken by ascending fact ID so the same question
        over the same facts always selects the same facts in the same order.
    """
    qualifying = [scored for scored in scored_facts if qualifies(scored, config)]
    return _ranked(qualifying, config)[: max(config.fact_limit, 0)]


@dataclass(frozen=True, slots=True)
class AskRetrieval:
    """What retrieval found for one /lyvure-ask question.

    Attributes
    ----------
    selected
        The facts for synthesis, best first, with their scores.
    related
        When `selected` is empty: up to `RELATED_FACT_LIMIT` possibly related
        facts, best first. Always empty otherwise.
    active_fact_count
        How many active facts the guild had.
    found_by_words_only
        How many selected facts qualified through their words alone, below
        the similarity threshold.
    lexical_available
        False when word matching failed and only similarity was used.
    """

    selected: list[ScoredFact]
    related: list[ScoredFact]
    active_fact_count: int
    found_by_words_only: int
    lexical_available: bool

    @property
    def facts(self) -> list[Fact]:
        """The selected facts alone, best first."""
        return [scored.fact for scored in self.selected]

    @property
    def related_facts(self) -> list[Fact]:
        """The possibly related facts alone, best first."""
        return [scored.fact for scored in self.related]


def _rank_snapshot(
    field: SimilarityScores,
    words: np.ndarray,
    config: HybridRetrievalConfig,
    *,
    lexical_available: bool,
) -> AskRetrieval:
    """Apply the scalar selection contract to a complete semantic snapshot.

    Notes
    -----
    For F facts and M eligible rows this takes O(F + M log M) time and
    O(F) numeric space. Keep the two float64 operations separate for exact
    ties. Only the winning rows become Python fact objects. The scalar
    implementation is the reference for callers with pre-scored pairs.
    """
    similarities = field.values
    finite = np.isfinite(similarities)
    above_floor = finite & (similarities >= config.similarity_floor)
    by_similarity = finite & (similarities >= config.similarity_threshold)
    by_words = above_floor & (words >= config.coverage_threshold)

    def winners(mask: np.ndarray, limit: int) -> list[ScoredFact]:
        positions = np.flatnonzero(mask)
        if not len(positions) or limit <= 0:
            return []
        scores = similarities[positions] + config.ranking_weight * words[positions]
        order = np.lexsort((field.ids[positions], -scores))[:limit]
        return [
            ScoredFact(field.copy_at(i), float(similarities[i]), float(words[i]))
            for i in positions[order].tolist()
        ]

    selected = winners(by_similarity | by_words, config.fact_limit)
    related = (
        []
        if selected
        else winners(above_floor & (words >= RELATED_COVERAGE_THRESHOLD), RELATED_FACT_LIMIT)
    )
    return AskRetrieval(
        selected=selected,
        related=related,
        active_fact_count=len(field),
        found_by_words_only=sum(s.similarity < config.similarity_threshold for s in selected),
        lexical_available=lexical_available,
    )


def assemble_retrieval(
    similarity_results: Sequence[tuple[Fact, float]] | SimilarityScores,
    coverage: Mapping[int, float],
    config: HybridRetrievalConfig,
    *,
    lexical_available: bool,
) -> AskRetrieval:
    """Combine both scores and apply the gate, the ranking and the related-facts rule.

    Parameters
    ----------
    similarity_results
        Every active fact with its embedding similarity.
    coverage
        Lexical coverage per fact ID; a missing fact counts as 0.
    config
        The gate's and the ranking's numbers.
    lexical_available
        Whether `coverage` came from a working word matcher.

    Returns
    -------
    AskRetrieval
        The selection, and the related facts when nothing was selected.
    """
    if isinstance(similarity_results, SimilarityScores):
        words = np.fromiter(
            (coverage.get(fid, 0.0) for fid, _ in similarity_results.texts.pairs),
            dtype=np.float64,
            count=len(similarity_results),
        )
        return _rank_snapshot(
            similarity_results, words, config, lexical_available=lexical_available
        )
    scored = [
        ScoredFact(fact=fact, similarity=similarity, coverage=coverage.get(fact.id, 0.0))
        for fact, similarity in similarity_results
    ]
    selected = select_facts(scored, config)
    related = (
        []
        if selected
        else _ranked([s for s in scored if is_possibly_related(s, config)], config)[
            :RELATED_FACT_LIMIT
        ]
    )
    return AskRetrieval(
        selected=selected,
        related=related,
        active_fact_count=len(scored),
        found_by_words_only=sum(
            1 for s in selected if not s.similarity >= config.similarity_threshold
        ),
        lexical_available=lexical_available,
    )


# Require a question cue on each side. In particular English "I" is not
# Polish "i" (and). Prefer an explicit question boundary over a conjunction.
_POLISH_CUE: Final = r"kiedy|gdzie|kto|co|jak(?:i|a|ie|im|ich)?|ile|ktor(?:y|a|e|ego|ej|ych|ym)|czy"
_JOIN: Final = re.compile(
    rf" (?:and|und|y|e|et|ve|oraz) | i (?=(?:{_POLISH_CUE})\b)|そして|それから|그리고"
)
_INTERROGATIVE: Final = re.compile(
    r"\b(?:what|when|where|how|which|who|wann|wo|was|wie|welch(?:e|en|er|es)|"
    r"cuando|donde|que|cuanto|quanto|quando|qual|quais|onde|como|quand|comment|ou|"
    rf"combien|quel(?:le)?s?|ne|hangi|nerede|nasil|{_POLISH_CUE})\b"
    r"|何|どこ|どの|どれ|いつ|いくら|誰|どう|몇|언제|어디|어떻게|누가|무슨|얼마|무엇|뭐|뭘"
)


def _question_parts(question: str) -> tuple[str, ...]:
    """Score at most two explicit requests in one index, with one embedding.

    Notes
    -----
    Width folding makes both question marks equivalent. Splitting only
    once bounds the cost of long lists. A weak second arm never lowers
    the existing similarity floor for either source.
    """
    folded = " ".join(normalize(question).split()).rstrip("?")
    parts = folded.split("?", maxsplit=1) if "?" in folded else _JOIN.split(folded, maxsplit=1)
    if len(parts) == 2 and all(_INTERROGATIVE.search(part) for part in parts):
        return tuple(parts)
    return (question,)


def question_coverage(index: LexicalIndex, question: str) -> dict[int, float]:
    """Score each independent request the same way in production and evaluations."""
    values = _question_values(index, question)
    return dict(zip(index.fact_ids, values.tolist(), strict=True))


def _question_values(index: LexicalIndex, question: str) -> np.ndarray:
    """Reduce up to two independently scored parts on the same numeric axis."""
    stopwords = shipped_stopwords()
    first, *rest = _question_parts(question)
    values = index.coverage_values(first, stopwords)
    for part in rest:
        np.maximum(values, index.coverage_values(part, stopwords), out=values)
    return values


def _retrieve_blocking(
    similarity_results: Sequence[tuple[Fact, float]] | SimilarityScores,
    question: str,
    guild_id: int,
    config: HybridRetrievalConfig,
    cache: LexicalIndexCache,
    index: LexicalIndex | None,
) -> AskRetrieval:
    """Score this question independently, also when the build was shared.

    Notes
    -----
    A reordered snapshot or an independent caller needs the ID join.
    Only skip it after checking every ID, including order and length.
    """
    values = None
    coverage: dict[int, float] = {}
    try:
        if not isinstance(similarity_results, SimilarityScores):
            index = cache.index_for(
                guild_id, [(fact.id, fact.content) for fact, _ in similarity_results]
            )
        if index is not None:
            if isinstance(similarity_results, SimilarityScores) and np.array_equal(
                similarity_results.ids, index.fact_ids
            ):
                values = _question_values(index, question)
            else:
                coverage = question_coverage(index, question)
    except Exception as error:
        logger.warning(
            "/lyvure-ask word matching failed (%s); answering from embedding similarity only",
            type(error).__name__,
            exc_info=True,
        )
        index = None
    if isinstance(similarity_results, SimilarityScores) and values is not None:
        return _rank_snapshot(similarity_results, values, config, lexical_available=True)
    return assemble_retrieval(
        similarity_results, coverage, config, lexical_available=index is not None
    )


async def retrieve_for_question(
    similarity_results: Sequence[tuple[Fact, float]] | SimilarityScores,
    *,
    question: str,
    guild_id: int,
    config: HybridRetrievalConfig,
    cache: LexicalIndexCache = SHARED_INDEX_CACHE,
) -> AskRetrieval:
    """Choose the facts one /lyvure-ask question is answered from.

    Parameters
    ----------
    similarity_results
        Every active fact of the guild with its embedding similarity, as a
        snapshot from score_active_facts or equivalent explicit pairs.
    question
        The question, as it was embedded.
    guild_id
        The guild asked in; keys the index cache.
    config
        The gate's and the ranking's numbers.
    cache
        Where the guild's lexical index is kept between questions.

    Returns
    -------
    AskRetrieval
        The selected facts and how they were found. Never raises because of
        word matching: when it fails, coverage is 0 for every fact, the
        selection is exactly the similarity-only selection, and
        `lexical_available` is False.

    Notes
    -----
    Run indexing and scoring in a worker. For the production snapshot,
    only cold word searches need the full text digest. If the executor
    is shutting down, fall back to similarity alone.
    """
    if not similarity_results:
        return assemble_retrieval([], {}, config, lexical_available=True)
    index = None
    if isinstance(similarity_results, SimilarityScores):
        try:
            index = await cache.for_snapshot(guild_id, similarity_results.texts)
        except Exception as error:
            logger.warning(
                "/lyvure-ask word index unavailable (%s); answering from embedding similarity only",
                type(error).__name__,
            )
    try:
        return await asyncio.to_thread(
            _retrieve_blocking, similarity_results, question, guild_id, config, cache, index
        )
    except RuntimeError as error:
        logger.warning(
            "/lyvure-ask word matching could not be scheduled (%s); answering from embedding "
            "similarity only",
            type(error).__name__,
        )
        return assemble_retrieval(similarity_results, {}, config, lexical_available=False)
