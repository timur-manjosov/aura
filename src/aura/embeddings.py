"""Semantic embedding and similarity search over a guild's active facts.

Ranking only -- this module decides how similar two pieces of text are, not
whether a result is similar *enough* to act on. That threshold belongs to each
caller (Phase 1e's direct query, Phase 2's much stricter proactive-relief bar),
so it is deliberately absent here.

Invariants this module maintains
--------------------------------
* Every vector produced or read uses `EMBEDDING_DTYPE`, so serialization
  (`ndarray.tobytes`) and deserialization (`np.frombuffer`) can never silently
  disagree about how many bytes make one float.
* Every inference call is offloaded off the event loop, per CLAUDE.md's
  Performance rule -- fastembed is blocking, CPU-bound ONNX work.
* Ranking is totally ordered: ties break by fact ID, so the same question over
  the same data always selects the same facts.
* A corrupted vector can lower a fact's score but can never raise it, and can
  never make a search fail.

Imports the DB layer (`aura.db.repository`, `aura.db.fact_variants`) and
fastembed; imports no Discord and no LLM code, so similarity is testable as a
pure ranking problem.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Final

import aiosqlite
import numpy as np
from fastembed import TextEmbedding

from aura.db.fact_variants import FactVariant, get_active_fact_variants
from aura.db.models import Fact
from aura.db.repository import get_active_facts

logger = logging.getLogger(__name__)

# Fixed everywhere an embedding is produced or read, so serialization
# (ndarray.tobytes()) and deserialization (np.frombuffer(..., dtype=...))
# can never silently disagree about how many bytes represent one float --
# see Fact.embedding's docstring, the other place this same dtype matters.
EMBEDDING_DTYPE: Final = np.float32

# How many facts either answering trigger may carry into one synthesis call.
#
# A bound, not a preference, which is why it is a named constant rather than a
# bare default buried in a signature: it is the only thing standing between a
# guild with hundreds of facts on one topic and an unbounded prompt. Both
# triggers observe it -- /aura-ask by taking this default, proactive relief by
# passing it explicitly, since for an unprompted call it is a cost ceiling and
# not a convenience.
#
# Five, for two independent reasons that agree. Semantically, CLAUDE.md's
# "Link" component asks for thematically related facts to be pulled into ONE
# synthesized answer with multiple citations; a handful is what a human would
# weigh at once, and past that an answer stops reading as an answer. And in
# cost terms it stays negligible: fact content is capped at 4000 characters by
# the entry modal, so five is a hard worst case of ~20k characters (~6k tokens)
# per call, while real facts are one distilled sentence each and land nearer
# ~500 tokens for the whole set. Raising this would widen the worst case
# faster than it would improve any answer.
#
# NOT the whole prompt ceiling since links were wired in. Both triggers now
# expand this set with the facts a moderator explicitly linked to them, under a
# second, separate bound (aura.links_service.LINKED_FACT_LIMIT), so a synthesis
# prompt's real worst case is the two added together. They are separate numbers
# because they bound different risks: this one stands between a guild's
# hundreds of active facts and an unbounded prompt, while that one bounds a set
# that only grows with deliberate moderator effort. See its comment for the
# arithmetic.
SYNTHESIS_FACT_LIMIT: Final = 5


async def embed_text(model: TextEmbedding, text: str) -> np.ndarray:
    """Compute one text's embedding vector as a fixed-dtype numpy array.

    Parameters
    ----------
    model
        The loaded embedding model. Shared process-wide; loading it is the
        expensive part, inference is not.
    text
        Text to embed. Any length and any script; no validation happens here.

    Returns
    -------
    np.ndarray
        One vector, dtype `EMBEDDING_DTYPE`.

    Notes
    -----
    fastembed's inference is blocking, CPU-bound work (an ONNX Runtime
    session call); running it directly on the event loop would stall every
    other coroutine -- including unrelated Discord events -- for its
    duration. asyncio.to_thread offloads it to a worker thread instead, per
    CLAUDE.md's Performance section.

    Takes text wrapped in a single-element list rather than passing the bare
    string to model.embed(): TextEmbedding.embed's signature accepts a bare
    str as one document (verified: it does not iterate the string
    character-by-character), but a list is unambiguous regardless, and this
    is the one call site every other embedding call in this module goes
    through.
    """

    def _run() -> np.ndarray:
        (raw_embedding,) = list(model.embed([text]))
        return np.asarray(raw_embedding, dtype=EMBEDDING_DTYPE)

    return await asyncio.to_thread(_run)


async def embed_texts(model: TextEmbedding, texts: Sequence[str]) -> list[np.ndarray]:
    """Compute one embedding vector per text, in one batched inference call.

    Parameters
    ----------
    model
        The loaded embedding model.
    texts
        One or more texts. Must be non-empty.

    Returns
    -------
    list[np.ndarray]
        One vector per input, in input order, each of dtype `EMBEDDING_DTYPE`.

    Raises
    ------
    ValueError
        If `texts` is empty, or if the model returns a different number of
        vectors than texts given -- at which point results can no longer be
        matched to their inputs, so failing is the only safe answer.

    Notes
    -----
    One call into fastembed for the whole sequence rather than a loop over
    embed_text, per CLAUDE.md's Performance section: the fixed per-call cost
    of an ONNX Runtime invocation dominates at these batch sizes, so N
    separate calls cost far more than one call with N documents. Results
    come back in input order, which callers rely on to line a vector up with
    the text it came from.

    Rejects an empty sequence rather than returning an empty list: every
    caller embeds a known-non-empty set, so an empty batch means a bug
    upstream, and failing here is far cheaper to diagnose than the
    mis-shaped, silently-empty comparison it would otherwise produce.
    """
    if not texts:
        raise ValueError("embed_texts requires at least one text")

    def _run() -> list[np.ndarray]:
        return [
            np.asarray(raw_embedding, dtype=EMBEDDING_DTYPE)
            for raw_embedding in model.embed(list(texts))
        ]

    embeddings = await asyncio.to_thread(_run)
    if len(embeddings) != len(texts):
        raise ValueError(
            f"embedding model returned {len(embeddings)} vectors for {len(texts)} texts; "
            "results can no longer be matched to their input"
        )
    return embeddings


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors, normalizing both first.

    Parameters
    ----------
    a, b
        Vectors of equal length. Converted to float64 internally, so the
        result does not depend on the storage dtype.

    Returns
    -------
    float
        The cosine similarity, in [-1.0, 1.0]; exactly 0.0 if either vector is
        all-zero. NaN propagates from a non-finite input, which
        `best_similarity` relies on to skip a corrupted vector.

    Notes
    -----
    Normalizes unconditionally instead of trusting the embedding model to
    already return unit vectors: verified empirically that
    paraphrase-multilingual-MiniLM-L12-v2 does not (raw norms observed
    around 3.6-5.8, not 1.0). Normalizing costs nothing when a vector
    already happens to be unit length, and removes a whole class of silent
    scoring bug if that assumption is ever wrong -- for this model, or any
    other EMBEDDING_MODEL a deployment might swap in later.

    Returns 0.0 -- not NaN, not a raised exception -- if either vector is
    all-zero, since 0/0 similarity to a degenerate vector is undefined, not
    "very similar."
    """
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)

    norm_a = float(np.linalg.norm(a64))
    norm_b = float(np.linalg.norm(b64))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(np.dot(a64 / norm_a, b64 / norm_b))


def group_variants_by_fact(variants: Sequence[FactVariant]) -> dict[int, list[FactVariant]]:
    """Group a flat list of variants by the fact ID each one paraphrases.

    Parameters
    ----------
    variants
        Variants for any number of facts, in any order.

    Returns
    -------
    dict[int, list[FactVariant]]
        Variants keyed by `fact_id`; within a key, input order is preserved.
        Facts with no variants are simply absent.

    Notes
    -----
    A plain lookup table, built once per search rather than once per fact
    scored: every caller here fetches all of a guild's active variants in one
    query (see aura.db.fact_variants.get_active_fact_variants) and then needs
    O(1) access to "this fact's variants" per fact in the scoring loop, not a
    fresh scan of the flat list for every one of them.
    """
    grouped: dict[int, list[FactVariant]] = {}
    for variant in variants:
        grouped.setdefault(variant.fact_id, []).append(variant)
    return grouped


def best_similarity(
    query_embedding: np.ndarray,
    fact: Fact,
    variants_by_fact: dict[int, list[FactVariant]] | None = None,
) -> float:
    """Score a fact by its best-matching representation.

    Parameters
    ----------
    query_embedding
        The query's vector.
    fact
        The fact to score. Its `embedding` is the canonical representation.
    variants_by_fact
        Optional grouped variants, as returned by `group_variants_by_fact`.
        Omitting it -- or passing a mapping with no entry for this fact --
        scores against the canonical vector alone, which is exactly the
        pre-Part-2 behaviour.

    Returns
    -------
    float
        The maximum cosine similarity across the canonical vector and this
        fact's variants, ignoring any candidate that scores non-finite. NaN if
        every candidate for this fact, canonical included, is unusable.

    Notes
    -----
    Multi-Representation Indexing Part 2 (see aura.variants_service and
    reports/variant-indexing-part1.txt): a fact is findable through any of its
    audited, meaning-preserving paraphrasings, not only through its one
    canonical vector. This is the one place that "maximum over candidate
    vectors" logic lives -- every similarity search in this project (direct
    query, proactive gate/responder, extraction dedup) calls through here
    rather than each re-implementing its own max, which is exactly the kind of
    drift CLAUDE.md's PROACTIVE_SIMILARITY_THRESHOLD/SIMILARITY_THRESHOLD split
    already showed this project one duplicated constant can cause.

    Which vector wins never changes what a caller shows or cites: every caller
    still reads `fact.content`, the canonical sentence, off the returned Fact
    -- a variant is only ever the reason a fact was found, never the text
    displayed.

    Skipping a non-finite candidate rather than letting it win or poison the
    max is what keeps one corrupted variant from sinking a fact that is
    otherwise perfectly findable through its canonical sentence or its other
    variants. The all-unusable case still yields NaN rather than a sentinel
    score, matching cosine_similarity's own passthrough, so callers that
    already guard against a non-finite score (e.g.
    aura.extraction.pipeline._best_matching_fact) see the signal they saw
    before this helper existed.
    """
    candidates = [np.frombuffer(fact.embedding, dtype=EMBEDDING_DTYPE)]
    if variants_by_fact:
        candidates.extend(
            np.frombuffer(variant.embedding, dtype=EMBEDDING_DTYPE)
            for variant in variants_by_fact.get(fact.id, ())
        )

    scores = [cosine_similarity(query_embedding, candidate) for candidate in candidates]
    finite_scores = [score for score in scores if np.isfinite(score)]
    if not finite_scores:
        return float("nan")
    return max(finite_scores)


def score_facts(
    query_embedding: np.ndarray,
    facts: Sequence[Fact],
    variants_by_fact: dict[int, list[FactVariant]] | None = None,
) -> np.ndarray:
    """Score many facts at once, each by its best-matching representation.

    Parameters
    ----------
    query_embedding
        The query's vector.
    facts
        The facts to score, in any order.
    variants_by_fact
        Optional grouped variants, as for `best_similarity`.

    Returns
    -------
    np.ndarray
        One float64 score per fact, in `facts` order: the value
        `best_similarity` gives for that fact (to within a few units in the
        last place, see Notes), except that a stored vector whose byte length
        does not match the query's dimension is treated as unusable -- skipped
        like a non-finite one -- instead of raising. NaN where every
        representation of a fact is unusable. Empty for no facts.

    Notes
    -----
    The same arithmetic as `cosine_similarity` -- float64, normalise both
    sides, 0.0 when either norm is zero, NaN propagated from a non-finite
    vector -- done as one matrix-vector product instead of one Python call per
    vector. The products are summed in BLAS's order rather than `np.dot`'s per
    pair, so a score can differ from `best_similarity` in the last bits; a
    differential test pins the difference below 1e-12 and the ranking equal.

    Measured (6c, invented guild, 384-dim vectors, six variants per fact):
    2,000 facts took 126 ms in the per-pair loop and a few milliseconds here.

    Why a wrong-length vector is skipped: `np.frombuffer` of such a blob
    either raises or yields a vector `np.dot` refuses, which made one stored
    row (or an EMBEDDING_MODEL changed to a model of another dimension) fail
    every search of the guild -- against this module's invariant that a
    corrupted vector can never make a search fail.
    """
    if not facts:
        return np.empty(0, dtype=np.float64)
    query = np.asarray(query_embedding, dtype=np.float64).ravel()
    dimension = query.shape[0]
    row_bytes = dimension * np.dtype(EMBEDDING_DTYPE).itemsize

    blobs: list[bytes] = []
    group_starts: list[int] = []
    for fact in facts:
        group_starts.append(len(blobs))
        blobs.append(fact.embedding)
        if variants_by_fact:
            blobs.extend(variant.embedding for variant in variants_by_fact.get(fact.id, ()))

    usable = np.fromiter((len(blob) == row_bytes for blob in blobs), dtype=bool, count=len(blobs))
    scores = np.full(len(blobs), np.nan, dtype=np.float64)
    if usable.any():
        matrix = np.frombuffer(
            b"".join(blob for blob, ok in zip(blobs, usable, strict=True) if ok),
            dtype=EMBEDDING_DTYPE,
        ).reshape(-1, dimension)
        matrix64 = matrix.astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            row_norms = np.sqrt(np.einsum("ij,ij->i", matrix64, matrix64))
            query_norm = float(np.linalg.norm(query))
            products = (matrix64 @ (query / query_norm)) / row_norms
        # cosine_similarity's rule: exactly 0.0 when either side has norm 0.
        products = np.where((row_norms == 0.0) | (query_norm == 0.0), 0.0, products)
        scores[usable] = products
    scores[~np.isfinite(scores)] = np.nan
    # fmax ignores NaN, so a fact keeps its best usable score and is NaN only
    # when none of its vectors is usable -- best_similarity's contract.
    return np.fmax.reduceat(scores, np.asarray(group_starts, dtype=np.intp))


def _ranking_key(pair: tuple[Fact, float]) -> tuple[float, int]:
    """Sort key for (fact, score): highest score first, ties by fact ID, NaN last.

    Python's sort is only correct under a consistent order, and NaN compares
    false with everything: one NaN score could leave the finite ones out of
    order (measured: 865 of 2,000 random lists of 30). NaN therefore sorts as
    minus infinity, after every real score.
    """
    fact, score = pair
    return (-score if np.isfinite(score) else float("inf"), fact.id)


def rank_facts(
    query_embedding: np.ndarray,
    facts: Sequence[Fact],
    variants_by_fact: dict[int, list[FactVariant]] | None,
    top_k: int,
) -> list[tuple[Fact, float]]:
    """Score and rank facts against a query vector; pure and CPU-bound.

    Parameters
    ----------
    query_embedding
        The query's vector.
    facts
        The candidate facts.
    variants_by_fact
        Optional grouped variants.
    top_k
        How many results to return at most.

    Returns
    -------
    list[tuple[Fact, float]]
        Up to `top_k` (fact, score) pairs, highest score first, ties by
        ascending fact ID, non-finite scores last. Scores are Python floats.
    """
    scores = score_facts(query_embedding, facts, variants_by_fact)
    scored = [(fact, float(score)) for fact, score in zip(facts, scores, strict=True)]
    scored.sort(key=_ranking_key)
    return scored[: max(top_k, 0)]


async def find_similar_facts(
    conn: aiosqlite.Connection,
    model: TextEmbedding,
    *,
    guild_id: int,
    query: str,
    top_k: int = SYNTHESIS_FACT_LIMIT,
) -> list[tuple[Fact, float]]:
    """Rank a guild's active facts by similarity to a query, most similar first.

    Parameters
    ----------
    conn
        Open database connection.
    model
        The loaded embedding model.
    guild_id
        Guild whose facts to search. Passed explicitly, never inferred, so
        no call site can accidentally search across guilds.
    query
        Text to match against.
    top_k
        How many results to return at most.

    Returns
    -------
    list[tuple[Fact, float]]
        Up to `top_k` (fact, score) pairs, highest score first, ties broken by
        ascending fact ID. Fewer pairs -- possibly none -- if the guild has
        fewer active facts. No threshold is applied: filtering by score is the
        caller's decision.

    Notes
    -----
    A linear scan over every active fact in the guild is the correct design
    at this project's data volume, not a placeholder for a future vector
    database -- CLAUDE.md's Performance section already rules that out as
    infrastructure sized for a scale problem Aura doesn't have. Each fact now
    scores against 1 (canonical only) to ~7 (canonical + up to
    VARIANT_COUNT audited variants) vectors instead of 1 -- see
    reports/variant-indexing-part2.txt Section on performance for why that
    stays negligible at this project's realistically-anticipated fact counts
    (hundreds, not thousands) and is worth revisiting only if that changes.

    Never errors on sparse data: an empty guild, or a top_k larger than the
    number of active facts, both just return however many results actually
    exist (possibly zero).

    Ties are broken by fact id, oldest first, so the ranking is fully
    determined by the data rather than by the order SQLite happened to return
    rows in. This is not cosmetic. Since Phase 2b-4 the top_k cut decides which
    facts are shown to a paid model, and near-duplicate facts -- the case that
    produces ties -- are precisely what a guild accumulates on a topic it has
    documented more than once. Without a tiebreak, the same question could draw
    a different set of facts across two calls, which would make an inconsistent
    answer impossible to reproduce and therefore impossible to diagnose. Oldest
    first is the meaningful direction of the two: where a fact really has been
    superseded but nobody has run /aura-supersede yet, the original is the one
    whose Discord permalink a moderator needs in order to fix it.
    """
    query_embedding = await embed_text(model, query)
    facts = await get_active_facts(conn, guild_id)
    variants_by_fact = group_variants_by_fact(await get_active_fact_variants(conn, guild_id))
    # 6c: scored as one matrix product, in a worker thread -- the per-pair
    # loop ran on the event loop and held it for 126 ms at 2,000 facts with
    # variants (measured), once for the gate and once more for the answer.
    ranked = await asyncio.to_thread(rank_facts, query_embedding, facts, variants_by_fact, top_k)
    expected_bytes = query_embedding.size * np.dtype(EMBEDDING_DTYPE).itemsize
    unusable = sum(len(fact.embedding) != expected_bytes for fact in facts)
    if unusable:
        logger.warning(
            "%d active fact(s) of one guild have stored vectors of another dimension than "
            "EMBEDDING_MODEL produces and cannot be found; was EMBEDDING_MODEL changed?",
            unusable,
        )
    return ranked
