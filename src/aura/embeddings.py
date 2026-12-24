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
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from typing import Final

import aiosqlite
import numpy as np
from fastembed import TextEmbedding

from aura.db.fact_variants import FactVariant
from aura.db.models import Fact
from aura.vector_index import EMBEDDING_DTYPE as EMBEDDING_DTYPE
from aura.vector_index import SimilarityScores, VectorIndex, active_index

logger = logging.getLogger(__name__)

# Parallelism comes from independent dispatches. Running a full ONNX thread
# team inside every worker increases contention for the gateway and writer.
INFERENCE_THREADS: Final = 1
# Leave capacity in CPython's default pool (at least five workers) for
# direct questions and service work, even when the gateway queue is full.
MAX_MESSAGE_INFERENCES: Final = 4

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


@dataclass
class _MessageVectors:
    """One dispatch only. Never cache retrieval results across the grace period."""

    message: object
    workers: asyncio.BoundedSemaphore | None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    vectors: dict[tuple[int, str], tuple[TextEmbedding, np.ndarray]] = field(default_factory=dict)


_MESSAGE: Final[ContextVar[_MessageVectors | None]] = ContextVar("message_vectors", default=None)


@contextmanager
def message_embeddings(
    message: object, *, workers: asyncio.BoundedSemaphore | None = None
) -> Iterator[None]:
    """Share inference across sibling handlers only for identical model inputs.

    Notes
    -----
    The two classifiers, proactive gate and responder use at most four
    distinct cuts. Drop all message text when the dispatch ends.
    """
    current = _MESSAGE.get()
    if current is not None and current.message is message:
        yield
        return
    scope = _MessageVectors(message, workers)
    token = _MESSAGE.set(scope)
    try:
        yield
    finally:
        scope.message = None
        scope.vectors.clear()
        _MESSAGE.reset(token)


async def _message_inference(
    run: Callable[[], np.ndarray], workers: asyncio.BoundedSemaphore | None
) -> np.ndarray:
    """Hold a gateway slot until the submitted job actually finishes.

    Notes
    -----
    Wait on the loop before submitting to the shared executor. Cancelling
    a caller cannot stop native inference. Shield the submitted future so
    only completion releases capacity, even if its reader has gone away.
    """
    if workers is None:
        return await asyncio.to_thread(run)

    def release(done: asyncio.Future[np.ndarray]) -> None:
        workers.release()
        if not done.cancelled():
            done.exception()  # Observe failures even after caller cancellation.

    await workers.acquire()
    try:
        job = asyncio.get_running_loop().run_in_executor(None, copy_context().run, run)
    except BaseException:
        workers.release()
        raise
    job.add_done_callback(release)
    return await asyncio.shield(job)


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
    duration. Both paths use the default executor. Gateway messages wait
    for capacity outside its queue so direct queries can still run.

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

    scope = _MESSAGE.get()
    if scope is None:
        return await asyncio.to_thread(_run)
    # Cuts happen before lookup. Different lengths, casing and Unicode stay distinct.
    key = (id(model), text)
    async with scope.lock:
        if key not in scope.vectors:
            scope.vectors[key] = (model, await _message_inference(_run, scope.workers))
        return scope.vectors[key][1].copy()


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

    A zero norm takes precedence, matching the batched index. Reject
    non-finite norms before dividing so even strict NumPy error settings
    let the caller try the next representation of the same fact.
    """
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)

    norm_a = float(np.linalg.norm(a64))
    norm_b = float(np.linalg.norm(b64))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    if not (math.isfinite(norm_a) and math.isfinite(norm_b)):
        return math.nan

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
    best_matches) see the signal they saw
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
    return _prepare(facts, variants_by_fact, query_embedding.size).scores(query_embedding)


def _prepare(
    facts: Sequence[Fact],
    variants_by_fact: dict[int, list[FactVariant]] | None,
    dimension: int,
) -> VectorIndex:
    """Use the same arithmetic for one-off scoring and cached snapshots."""
    variants = (
        (fact_id, variant.embedding)
        for fact_id, group in (variants_by_fact or {}).items()
        for variant in group
    )
    return VectorIndex.build(facts, variants, dimension)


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
    return _prepare(facts, variants_by_fact, query_embedding.size).rank(query_embedding, top_k)


async def best_matches(
    conn: aiosqlite.Connection, guild_id: int, embeddings: Sequence[np.ndarray]
) -> list[tuple[Fact | None, float]]:
    """Match one extraction batch in a worker using the active vector index.

    Notes
    -----
    A batch normally has one dimension. Keep mismatched inputs separate
    so an unusable embedding cannot break the other candidates.
    """
    indexes: dict[int, VectorIndex] = {}
    for dimension in {vector.size for vector in embeddings}:
        indexes[dimension] = await active_index(conn, guild_id, dimension)

    def match() -> list[tuple[Fact | None, float]]:
        return [indexes[vector.size].best(vector) for vector in embeddings]

    return await asyncio.to_thread(match)


async def score_active_facts(
    conn: aiosqlite.Connection,
    model: TextEmbedding,
    *,
    guild_id: int,
    query: str,
) -> SimilarityScores:
    """Return one version's unsorted cosine scores for a second ranking step.

    Notes
    -----
    The word ranker needs all scores, even a weak semantic match. Ranking
    by cosine and copying every fact here would just be undone by that step.
    """
    embedding = await embed_text(model, query)
    index = await active_index(conn, guild_id, embedding.size)
    return await asyncio.to_thread(index.compare_all, embedding)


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
    Read the current guild version on every lookup, including after grace.
    Warm searches issue no bulk reads. The matrix and ranking live in a
    worker. A send still validates citations independently in SQLite.
    """
    query_embedding = await embed_text(model, query)
    index = await active_index(conn, guild_id, query_embedding.size)
    return await asyncio.to_thread(index.rank, query_embedding, top_k)
