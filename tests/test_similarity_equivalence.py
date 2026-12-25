"""The vectorised scorer is the per-pair scorer, and ranking is a total order (6c).

`score_facts` replaced a Python loop of `best_similarity` calls. Equivalence is
proved differentially on thousands of invented guilds, including the
degenerate vectors the per-pair code defines behaviour for (zero, NaN, inf).
"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from lyvure.db.fact_variants import FactVariant
from lyvure.db.models import Fact, FactStatus
from lyvure.embeddings import (
    EMBEDDING_DTYPE,
    best_similarity,
    group_variants_by_fact,
    rank_facts,
    score_facts,
)

DIMENSION = 16
TOLERANCE = 1e-12


def _vector(rng: np.random.Generator, kind: str) -> np.ndarray:
    if kind == "zero":
        return np.zeros(DIMENSION, dtype=EMBEDDING_DTYPE)
    vector = rng.standard_normal(DIMENSION).astype(EMBEDDING_DTYPE)
    if kind == "nan":
        vector[rng.integers(DIMENSION)] = np.nan
    elif kind == "inf":
        vector[rng.integers(DIMENSION)] = np.inf
    elif kind == "huge":
        vector *= np.float32(1e30)
    return vector


def _kind(rng: np.random.Generator, degenerate_share: float) -> str:
    if rng.random() >= degenerate_share:
        return "normal"
    return str(rng.choice(["zero", "nan", "inf", "huge"]))


def _guild(
    seed: int, *, facts: int, max_variants: int, degenerate_share: float
) -> tuple[list[Fact], list[FactVariant]]:
    rng = np.random.default_rng(seed)
    fact_rows: list[Fact] = []
    variant_rows: list[FactVariant] = []
    for index in range(facts):
        fact_rows.append(
            Fact(
                id=index + 1,
                guild_id=1,
                channel_id=1,
                message_id=index + 1,
                content=f"fact {index}",
                embedding=_vector(rng, _kind(rng, degenerate_share)).tobytes(),
                status=FactStatus.ACTIVE,
                created_at="2026-12-01T00:00:00.000000+00:00",
            )
        )
        for variant in range(int(rng.integers(0, max_variants + 1))):
            variant_rows.append(
                FactVariant(
                    id=len(variant_rows) + 1,
                    fact_id=index + 1,
                    content=f"variant {variant}",
                    embedding=_vector(rng, _kind(rng, degenerate_share)).tobytes(),
                    created_at="2026-12-01T00:00:00.000000+00:00",
                )
            )
    return fact_rows, variant_rows


def _same(old: float, new: float) -> bool:
    if math.isnan(old) or math.isnan(new):
        return math.isnan(old) and math.isnan(new)
    return abs(old - new) <= TOLERANCE


@pytest.mark.parametrize("degenerate_share", [0.0, 0.05, 0.5])
def test_scores_equal_the_per_pair_scorer_on_many_guilds(degenerate_share: float) -> None:
    compared = 0
    for seed in range(300):
        facts, variants = _guild(seed, facts=40, max_variants=6, degenerate_share=degenerate_share)
        grouped = group_variants_by_fact(variants)
        rng = np.random.default_rng(10_000 + seed)
        query = _vector(rng, _kind(rng, degenerate_share / 4))
        new = score_facts(query, facts, grouped)
        old = [best_similarity(query, fact, grouped) for fact in facts]
        assert len(new) == len(old)
        for old_score, new_score in zip(old, new, strict=True):
            assert _same(old_score, float(new_score)), (seed, old_score, new_score)
            compared += 1
    assert compared == 300 * 40


def test_a_zero_query_scores_zero_like_cosine_similarity() -> None:
    facts, variants = _guild(1, facts=10, max_variants=3, degenerate_share=0.3)
    grouped = group_variants_by_fact(variants)
    zero = np.zeros(DIMENSION, dtype=EMBEDDING_DTYPE)
    new = score_facts(zero, facts, grouped)
    old = [best_similarity(zero, fact, grouped) for fact in facts]
    assert all(_same(a, float(b)) for a, b in zip(old, new, strict=True))


def test_without_variants_and_with_no_facts() -> None:
    facts, _ = _guild(2, facts=25, max_variants=0, degenerate_share=0.0)
    query = np.ones(DIMENSION, dtype=EMBEDDING_DTYPE)
    new = score_facts(query, facts)
    assert all(_same(best_similarity(query, f), float(s)) for f, s in zip(facts, new, strict=True))
    assert score_facts(query, []).shape == (0,)


def test_a_vector_of_another_dimension_is_skipped_never_raised() -> None:
    facts, _ = _guild(3, facts=3, max_variants=0, degenerate_share=0.0)
    wrong = facts[1].model_copy(update={"embedding": np.ones(7, dtype=EMBEDDING_DTYPE).tobytes()})
    odd = facts[2].model_copy(update={"embedding": b"\x00\x01\x02"})
    query = np.ones(DIMENSION, dtype=EMBEDDING_DTYPE)
    scores = score_facts(query, [facts[0], wrong, odd])
    assert math.isfinite(scores[0]) and math.isnan(scores[1]) and math.isnan(scores[2])
    # A usable variant still finds a fact whose canonical vector is broken.
    variant = FactVariant(
        id=1,
        fact_id=wrong.id,
        content="v",
        embedding=np.ones(DIMENSION, dtype=EMBEDDING_DTYPE).tobytes(),
        created_at="2026-12-01T00:00:00.000000+00:00",
    )
    rescued = score_facts(query, [wrong], {wrong.id: [variant]})
    assert rescued[0] == pytest.approx(1.0)


def test_ranking_equals_the_old_sort_whenever_the_old_sort_was_defined() -> None:
    """Without NaN the old key ordered totally; the new key gives the same order."""
    for seed in range(200):
        facts, variants = _guild(seed, facts=30, max_variants=4, degenerate_share=0.0)
        grouped = group_variants_by_fact(variants)
        query = np.random.default_rng(seed + 1).standard_normal(DIMENSION).astype(EMBEDDING_DTYPE)
        old = [(fact, best_similarity(query, fact, grouped)) for fact in facts]
        old.sort(key=lambda pair: (-pair[1], pair[0].id))
        new = rank_facts(query, facts, grouped, top_k=5)
        assert [fact.id for fact, _ in new] == [fact.id for fact, _ in old[:5]]


def test_a_nan_score_never_disorders_the_real_ones() -> None:
    rng = random.Random(0)
    for _ in range(500):
        facts, _variants = _guild(
            rng.randrange(10**6), facts=30, max_variants=0, degenerate_share=0.0
        )
        poisoned = rng.randrange(30)
        facts[poisoned] = facts[poisoned].model_copy(
            update={"embedding": np.full(DIMENSION, np.nan, dtype=EMBEDDING_DTYPE).tobytes()}
        )
        query = np.ones(DIMENSION, dtype=EMBEDDING_DTYPE)
        ranked = rank_facts(query, facts, None, top_k=30)
        finite = [score for _, score in ranked if math.isfinite(score)]
        assert finite == sorted(finite, reverse=True)
        assert math.isnan(ranked[-1][1])


@pytest.mark.parametrize("top_k", [0, 1, 3, 10_000])
def test_top_k_bounds(top_k: int) -> None:
    facts, _ = _guild(5, facts=12, max_variants=0, degenerate_share=0.0)
    ranked = rank_facts(np.ones(DIMENSION, dtype=EMBEDDING_DTYPE), facts, None, top_k=top_k)
    assert len(ranked) == min(top_k, 12)
    assert all(isinstance(score, float) for _, score in ranked)
