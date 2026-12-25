"""Offline retrieval evaluation for the quality diagnosis (2026-10-02). Free: no LLM call.

Scores a hand-written query set against a guild's active facts under several
retrieval strategies and prints recall, precision and false-positive rates per
strategy. The current production strategy is scored through Lyvure's own code
(`lyvure.db.repository.get_active_facts`, `lyvure.db.fact_variants`,
`lyvure.embeddings.best_similarity`), so its numbers are what /lyvure-ask computes,
not a re-implementation of it.

Two input modes:

* ``--db PATH``: a COPY of a production database, opened read-only (SQLite
  ``mode=ro`` URI). Fact text is read into memory only; the private evaluation
  set and the per-query output live under ``reports/`` (gitignored).
* ``--facts-json PATH``: invented facts in a JSON file, embedded locally, for a
  shareable set with no private content.

Usage (from the repository root)::

    .venv/bin/python scripts/quality_diagnosis_eval.py \\
        --db <copy>/lyvure-prechange.db \\
        --cases reports/quality-diagnosis-2026-10-02/eval-set.private.json \\
        --variants reports/quality-diagnosis-2026-10-02/simulated-variants.private.json \\
        --out reports/quality-diagnosis-2026-10-02/eval-results.private.json

May import `lyvure` (read-only paths only) and the sibling
`quality_diagnosis_lexical`; never writes to the database it reads.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import aiosqlite
import numpy as np
from fastembed import TextEmbedding

REPO_ROOT: Final = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lyvure.db.fact_variants import FactVariant, get_active_fact_variants  # noqa: E402
from lyvure.db.models import Fact, FactStatus  # noqa: E402
from lyvure.db.repository import get_active_facts  # noqa: E402
from lyvure.embeddings import (  # noqa: E402
    EMBEDDING_DTYPE,
    SYNTHESIS_FACT_LIMIT,
    best_similarity,
    cosine_similarity,
    group_variants_by_fact,
)
from quality_diagnosis_lexical import LexicalIndex, content_tokens  # noqa: E402

PRODUCTION_EMBEDDING_MODEL: Final = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
PRODUCTION_SIMILARITY_THRESHOLD: Final = 0.40
# Query templates for short keyword queries (option 4). One per evaluated
# language; production would read these from the locale files.
SHORT_QUERY_TEMPLATES: Final[dict[str, str]] = {
    "de": "Was ist über {query} bekannt?",
    "en": "What is known about {query}?",
}
SHORT_QUERY_MAX_CONTENT_TOKENS: Final = 2
SHORT_QUERY_MAX_TOKENS: Final = 3
# multilingual-e5 is trained with these prefixes; without them its scores are
# not what the model was built to produce.
E5_QUERY_PREFIX: Final = "query: "
E5_PASSAGE_PREFIX: Final = "passage: "


@dataclass(frozen=True)
class EvalCase:
    """One hand-written query and its labels.

    Attributes
    ----------
    case_id, query, kind, register, lang, topic
        As written in the case file. `kind` is positive, negative or adjacent.
    relevant
        Fact IDs a good answer should consider (empty for negatives).
    neighbors
        For adjacent cases: facts sharing a word or topic that do not answer it.
    partial
        True when the facts answer only part of a positive case.
    """

    case_id: str
    query: str
    kind: str
    register: str
    lang: str
    topic: str
    relevant: frozenset[int]
    neighbors: frozenset[int]
    partial: bool


@dataclass
class QueryScores:
    """Every signal one query produced against every fact.

    Attributes
    ----------
    embedding
        Cosine similarity per fact ID against the canonical vector (production).
    with_variants
        Max over canonical and simulated variants, through `best_similarity`.
    templated
        Max of the raw and the templated query embedding (short queries only;
        equals `embedding` otherwise).
    coverage
        Lexical IDF-weighted coverage per fact ID.
    has_content_tokens
        Whether the query has any word the lexical signal can match on.
    """

    embedding: dict[int, float]
    with_variants: dict[int, float]
    templated: dict[int, float]
    coverage: dict[int, float]
    has_content_tokens: bool


Strategy = Callable[[QueryScores], list[int]]


def _ranked(scores: dict[int, float]) -> list[tuple[int, float]]:
    """Return (fact ID, score) pairs, best first, ties by ascending ID (production order)."""
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def threshold_strategy(threshold: float, signal: str = "embedding") -> Strategy:
    """Build "every fact at or above threshold, best first, at most SYNTHESIS_FACT_LIMIT".

    Parameters
    ----------
    threshold
        The absolute similarity bar.
    signal
        Which `QueryScores` field to read.

    Returns
    -------
    Strategy
        The selection function.
    """

    def select(scores: QueryScores) -> list[int]:
        values: dict[int, float] = getattr(scores, signal)
        return [fid for fid, s in _ranked(values) if s >= threshold][:SYNTHESIS_FACT_LIMIT]

    return select


def rank_margin_strategy(floor: float, margin: float) -> Strategy:
    """Build "keep facts within margin of the best one, if the best clears floor".

    Parameters
    ----------
    floor
        The best fact must score at least this, or nothing is selected.
    margin
        Facts scoring within this of the best are kept.

    Returns
    -------
    Strategy
        The selection function.
    """

    def select(scores: QueryScores) -> list[int]:
        ranked = _ranked(scores.embedding)
        if not ranked or ranked[0][1] < floor:
            return []
        top = ranked[0][1]
        return [fid for fid, s in ranked if s >= top - margin][:SYNTHESIS_FACT_LIMIT]

    return select


def hybrid_strategy(
    *,
    embedding_threshold: float,
    coverage_threshold: float,
    embedding_signal: str = "embedding",
    coverage_weight: float = 0.5,
    embedding_floor: float = -1.0,
) -> Strategy:
    """Build "embedding clears its bar OR lexical coverage clears its bar", ranked by a blend.

    Parameters
    ----------
    embedding_threshold
        The embedding bar (production: 0.40).
    coverage_threshold
        The lexical coverage bar.
    embedding_signal
        Which embedding field to read (plain, with variants, or templated).
    coverage_weight
        Weight of coverage in the ranking blend; ranking only, never the gate.
    embedding_floor
        A fact admitted by coverage alone must still score at least this on the
        embedding, so the lexical path cannot pull in a fact the embedding
        calls unrelated. -1.0 disables it.

    Returns
    -------
    Strategy
        The selection function.
    """

    def select(scores: QueryScores) -> list[int]:
        embedding: dict[int, float] = getattr(scores, embedding_signal)
        qualifying = {
            fid: embedding[fid] + coverage_weight * scores.coverage[fid]
            for fid in embedding
            if embedding[fid] >= embedding_threshold
            or (scores.coverage[fid] >= coverage_threshold and embedding[fid] >= embedding_floor)
        }
        return [fid for fid, _ in _ranked(qualifying)][:SYNTHESIS_FACT_LIMIT]

    return select


def vetoed_hybrid_strategy(*, veto_below: float, embedding_floor: float = 0.05) -> Strategy:
    """Build the floored hybrid plus a lexical veto on weak embedding-only matches.

    Parameters
    ----------
    veto_below
        An embedding-only match (coverage exactly 0 although the query has
        content words) is dropped unless its embedding reaches this.
    embedding_floor
        As in `hybrid_strategy`.

    Returns
    -------
    Strategy
        The selection function.

    Notes
    -----
    Aimed at template traps ("Wann findet das Grillfest statt?" matching any
    fact shaped "X findet am ... statt") and sound-alikes. It needs the query's
    content words, which `QueryScores` does not carry, so a query with no
    content words (all coverage zero AND no token) is detected as "every
    coverage is zero"; such queries are never vetoed.
    """
    base = hybrid_strategy(
        embedding_threshold=PRODUCTION_SIMILARITY_THRESHOLD,
        coverage_threshold=0.5,
        embedding_floor=embedding_floor,
    )

    def select(scores: QueryScores) -> list[int]:
        chosen = base(scores)
        if not scores.has_content_tokens:
            return chosen
        return [
            fid for fid in chosen if scores.coverage[fid] > 0 or scores.embedding[fid] >= veto_below
        ]

    return select


def lexical_only_strategy(coverage_threshold: float) -> Strategy:
    """Build "lexical coverage alone", to see the lexical signal's own false positives."""
    return threshold_strategy(coverage_threshold, signal="coverage")


@dataclass
class StrategyResult:
    """Aggregated metrics for one strategy.

    Attributes
    ----------
    name
        Strategy label.
    per_case
        Selected fact IDs per case ID.
    """

    name: str
    per_case: dict[str, list[int]] = field(default_factory=dict)


def load_cases(path: Path) -> list[EvalCase]:
    """Read the case file.

    Parameters
    ----------
    path
        JSON with a top-level "cases" list.

    Returns
    -------
    list[EvalCase]
        The cases, in file order.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalCase(
            case_id=c["id"],
            query=c["query"],
            kind=c["kind"],
            register=c["register"],
            lang=c["lang"],
            topic=c["topic"],
            relevant=frozenset(c.get("relevant", [])),
            neighbors=frozenset(c.get("neighbors", [])),
            partial=bool(c.get("partial", False)),
        )
        for c in raw["cases"]
    ]


async def load_facts_from_db(db_path: Path) -> tuple[list[Fact], list[FactVariant]]:
    """Read the active facts and stored variants of the guild with the most active facts.

    Parameters
    ----------
    db_path
        A database copy. Opened read-only; a write would raise.

    Returns
    -------
    tuple[list[Fact], list[FactVariant]]
        That guild's active facts (through `get_active_facts`) and its stored
        variants (through `get_active_fact_variants`).
    """
    conn = await aiosqlite.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        async with conn.execute(
            "SELECT guild_id FROM facts WHERE status = 'active' "
            "GROUP BY guild_id ORDER BY COUNT(*) DESC LIMIT 1"
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return [], []
        guild_id = int(row[0])
        return await get_active_facts(conn, guild_id), await get_active_fact_variants(
            conn, guild_id
        )
    finally:
        await conn.close()


def embed_all(model: TextEmbedding, texts: Sequence[str]) -> list[np.ndarray]:
    """Embed texts in one batch, as production's `embed_texts` does, but synchronously."""
    return [np.asarray(v, dtype=EMBEDDING_DTYPE) for v in model.embed(list(texts))]


def is_short_query(query: str) -> bool:
    """Report whether a query is short enough to embed inside a question template."""
    return (
        len(content_tokens(query)) <= SHORT_QUERY_MAX_CONTENT_TOKENS
        and len(query.split()) <= SHORT_QUERY_MAX_TOKENS
    )


def score_queries(
    cases: Sequence[EvalCase],
    facts: Sequence[Fact],
    *,
    model: TextEmbedding,
    model_name: str,
    simulated_variants: dict[int, list[str]],
    match_threshold: float,
) -> dict[str, QueryScores]:
    """Compute every signal for every case against every fact.

    Parameters
    ----------
    cases
        The evaluation set.
    facts
        Active facts. Their stored embeddings are used when `model_name` is the
        production model, so the production numbers are exact; otherwise facts
        are re-embedded with `model`.
    model
        The embedding model.
    model_name
        Its name, to decide whether stored vectors apply and whether e5
        prefixes are needed.
    simulated_variants
        Hand-written paraphrases per fact ID (may be empty).
    match_threshold
        Lexical word-match threshold.

    Returns
    -------
    dict[str, QueryScores]
        Signals per case ID.
    """
    is_e5 = "e5" in model_name
    query_prefix = E5_QUERY_PREFIX if is_e5 else ""
    passage_prefix = E5_PASSAGE_PREFIX if is_e5 else ""

    if model_name == PRODUCTION_EMBEDDING_MODEL:
        fact_vectors = {f.id: np.frombuffer(f.embedding, dtype=EMBEDDING_DTYPE) for f in facts}
        scored_facts = list(facts)
    else:
        vectors = embed_all(model, [passage_prefix + f.content for f in facts])
        fact_vectors = {f.id: v for f, v in zip(facts, vectors, strict=True)}
        scored_facts = [
            f.model_copy(update={"embedding": fact_vectors[f.id].tobytes()}) for f in facts
        ]

    variant_rows: list[FactVariant] = []
    flat = [(fid, text) for fid, texts in simulated_variants.items() for text in texts]
    if flat:
        variant_vectors = embed_all(model, [passage_prefix + text for _, text in flat])
        for index, ((fid, text), vector) in enumerate(zip(flat, variant_vectors, strict=True)):
            variant_rows.append(
                FactVariant(
                    id=index + 1,
                    fact_id=fid,
                    content=text,
                    embedding=vector.tobytes(),
                    created_at=facts[0].created_at,
                )
            )
    variants_by_fact = group_variants_by_fact(variant_rows)

    queries = [query_prefix + c.query for c in cases]
    templates = [
        query_prefix
        + SHORT_QUERY_TEMPLATES.get(c.lang, SHORT_QUERY_TEMPLATES["en"]).format(query=c.query)
        for c in cases
    ]
    query_vectors = embed_all(model, queries)
    template_vectors = embed_all(model, templates)
    lexical = LexicalIndex.build(((f.id, f.content) for f in facts), match_threshold)

    result: dict[str, QueryScores] = {}
    for case, q_vec, t_vec in zip(cases, query_vectors, template_vectors, strict=True):
        embedding = {f.id: best_similarity(q_vec, f) for f in scored_facts}
        with_variants = {f.id: best_similarity(q_vec, f, variants_by_fact) for f in scored_facts}
        if is_short_query(case.query):
            templated = {
                f.id: max(embedding[f.id], cosine_similarity(t_vec, fact_vectors[f.id]))
                for f in scored_facts
            }
        else:
            templated = dict(embedding)
        result[case.case_id] = QueryScores(
            embedding=embedding,
            with_variants=with_variants,
            templated=templated,
            coverage=lexical.coverage(case.query),
            has_content_tokens=bool(content_tokens(case.query)),
        )
    return result


@dataclass(frozen=True)
class Metrics:
    """Aggregate retrieval quality for one strategy over one case subset.

    Attributes
    ----------
    positives, any_hit, full_recall
        Positive cases, those with at least one relevant fact selected, and
        those with every relevant fact selected.
    precision
        Mean share of selected facts that are relevant, over positives that
        selected anything.
    irrelevant_per_positive
        Mean number of irrelevant facts selected per positive case.
    negatives, negative_false_positives
        Negative cases, and those that selected any fact.
    adjacent, adjacent_neighbor_selected, adjacent_other_selected
        Adjacent cases, those that selected a listed neighbor, and those that
        selected a fact that is not even a neighbor.
    llm_calls
        Cases that would reach a paid synthesis call (anything selected).
    """

    positives: int
    any_hit: int
    full_recall: int
    precision: float
    irrelevant_per_positive: float
    negatives: int
    negative_false_positives: int
    adjacent: int
    adjacent_neighbor_selected: int
    adjacent_other_selected: int
    llm_calls: int


def compute_metrics(cases: Sequence[EvalCase], selected: dict[str, list[int]]) -> Metrics:
    """Aggregate one strategy's selections into `Metrics`.

    Parameters
    ----------
    cases
        The subset of cases to aggregate over.
    selected
        Selected fact IDs per case ID.

    Returns
    -------
    Metrics
        The aggregate.
    """
    positives = [c for c in cases if c.kind == "positive"]
    negatives = [c for c in cases if c.kind == "negative"]
    adjacent = [c for c in cases if c.kind == "adjacent"]
    precisions: list[float] = []
    irrelevant: list[int] = []
    any_hit = full = 0
    for case in positives:
        chosen = set(selected[case.case_id])
        hits = chosen & case.relevant
        any_hit += bool(hits)
        full += hits == case.relevant
        irrelevant.append(len(chosen - case.relevant))
        if chosen:
            precisions.append(len(hits) / len(chosen))
    return Metrics(
        positives=len(positives),
        any_hit=any_hit,
        full_recall=full,
        precision=float(np.mean(precisions)) if precisions else float("nan"),
        irrelevant_per_positive=float(np.mean(irrelevant)) if irrelevant else 0.0,
        negatives=len(negatives),
        negative_false_positives=sum(bool(selected[c.case_id]) for c in negatives),
        adjacent=len(adjacent),
        adjacent_neighbor_selected=sum(
            bool(set(selected[c.case_id]) & c.neighbors) for c in adjacent
        ),
        adjacent_other_selected=sum(bool(set(selected[c.case_id]) - c.neighbors) for c in adjacent),
        llm_calls=sum(bool(selected[c.case_id]) for c in cases),
    )


def build_strategies() -> dict[str, Strategy]:
    """Return every evaluated strategy by label, current production first."""
    strategies: dict[str, Strategy] = {
        "S0 current (emb>=0.40)": threshold_strategy(PRODUCTION_SIMILARITY_THRESHOLD),
    }
    for t in (0.35, 0.30, 0.25, 0.20):
        strategies[f"S1 emb>={t:.2f}"] = threshold_strategy(t)
    for floor, margin in ((0.25, 0.05), (0.20, 0.08)):
        strategies[f"S2 rank floor={floor} margin={margin}"] = rank_margin_strategy(floor, margin)
    for lam in (0.5, 0.67):
        strategies[f"S3 hybrid emb>=0.40 | cov>={lam}"] = hybrid_strategy(
            embedding_threshold=PRODUCTION_SIMILARITY_THRESHOLD, coverage_threshold=lam
        )
        strategies[f"S3L lexical only cov>={lam}"] = lexical_only_strategy(lam)
    for floor in (0.05, 0.10, 0.15):
        strategies[f"S3F hybrid cov>=0.5 & emb>={floor:.2f}"] = hybrid_strategy(
            embedding_threshold=PRODUCTION_SIMILARITY_THRESHOLD,
            coverage_threshold=0.5,
            embedding_floor=floor,
        )
    for veto in (0.50, 0.55, 0.60):
        strategies[f"S7 S3F + lexical veto below {veto:.2f}"] = vetoed_hybrid_strategy(
            veto_below=veto
        )
    strategies["S4 templated short query, emb>=0.40"] = threshold_strategy(
        PRODUCTION_SIMILARITY_THRESHOLD, signal="templated"
    )
    strategies["S5 simulated variants, emb>=0.40"] = threshold_strategy(
        PRODUCTION_SIMILARITY_THRESHOLD, signal="with_variants"
    )
    strategies["S5b simulated variants, emb>=0.35"] = threshold_strategy(
        0.35, signal="with_variants"
    )
    strategies["S6 hybrid cov>=0.5 + variants"] = hybrid_strategy(
        embedding_threshold=PRODUCTION_SIMILARITY_THRESHOLD,
        coverage_threshold=0.5,
        embedding_signal="with_variants",
    )
    strategies["S6b hybrid cov>=0.5 + template"] = hybrid_strategy(
        embedding_threshold=PRODUCTION_SIMILARITY_THRESHOLD,
        coverage_threshold=0.5,
        embedding_signal="templated",
    )
    return strategies


def separability(cases: Sequence[EvalCase], scores: dict[str, QueryScores], signal: str) -> str:
    """Summarize how well one signal separates relevant from irrelevant, threshold-free.

    Parameters
    ----------
    cases
        The evaluation set.
    scores
        Signals per case ID.
    signal
        Which `QueryScores` field to read.

    Returns
    -------
    str
        One line: precision at rank 1 over positives, the AUC between each
        positive's best relevant score and each negative's best score, and the
        threshold that maximizes (positives hit - negatives selected) with
        those two counts. Comparable across embedding models whose raw scores
        live on different scales.
    """
    positives = [c for c in cases if c.kind == "positive"]
    negatives = [c for c in cases if c.kind == "negative"]
    p_at_1 = 0
    best_relevant: list[float] = []
    for case in positives:
        values: dict[int, float] = getattr(scores[case.case_id], signal)
        top_id = _ranked(values)[0][0]
        p_at_1 += top_id in case.relevant
        best_relevant.append(max(values[f] for f in case.relevant))
    best_negative = [max(getattr(scores[c.case_id], signal).values()) for c in negatives]
    pairs = [(p > n) + 0.5 * (p == n) for p in best_relevant for n in best_negative]
    auc = float(np.mean(pairs)) if pairs else float("nan")
    best = max(
        (
            (sum(v >= t for v in best_relevant) - sum(v >= t for v in best_negative), t)
            for t in sorted(set(best_relevant) | set(best_negative))
        ),
        default=(0, float("nan")),
    )
    threshold = best[1]
    hits = sum(v >= threshold for v in best_relevant)
    false_positives = sum(v >= threshold for v in best_negative)
    return (
        f"{signal:13} P@1 {p_at_1}/{len(positives)}  AUC {auc:.3f}  "
        f"best threshold {threshold:.3f}: hit {hits}/{len(positives)} "
        f"negFP {false_positives}/{len(negatives)}"
    )


def format_metrics_row(name: str, m: Metrics) -> str:
    """Render one strategy's metrics as a fixed-width table row."""
    return (
        f"{name:42} hit {m.any_hit:3}/{m.positives:<3} "
        f"full {m.full_recall:3}/{m.positives:<3} "
        f"prec {m.precision:5.2f} irr/q {m.irrelevant_per_positive:4.2f} | "
        f"negFP {m.negative_false_positives:2}/{m.negatives:<2} | "
        f"adj nb {m.adjacent_neighbor_selected}/{m.adjacent} "
        f"other {m.adjacent_other_selected}/{m.adjacent} | calls {m.llm_calls}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the evaluation and print the tables.

    Parameters
    ----------
    argv
        Command-line arguments; `sys.argv[1:]` when None.

    Returns
    -------
    int
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Offline retrieval evaluation (free).")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--db", type=Path, help="read-only copy of a production database")
    source.add_argument("--facts-json", type=Path, help="invented facts: [{id, content}]")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--variants", type=Path, help="simulated variants JSON (optional)")
    parser.add_argument("--out", type=Path, help="write per-case detail JSON here")
    parser.add_argument("--model", default=PRODUCTION_EMBEDDING_MODEL)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--match-threshold", type=float, default=0.7)
    parser.add_argument("--by-register", action="store_true")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    if args.db is not None:
        facts, stored_variants = asyncio.run(load_facts_from_db(args.db))
    else:
        facts, stored_variants = _facts_from_json(args.facts_json, args.cache_dir), []
    if not facts:
        print("no active facts found", file=sys.stderr)
        return 1
    simulated: dict[int, list[str]] = {}
    if args.variants is not None:
        raw = json.loads(args.variants.read_text(encoding="utf-8"))["variants"]
        simulated = {int(k): list(v) for k, v in raw.items()}

    model = TextEmbedding(
        args.model, cache_dir=str(args.cache_dir) if args.cache_dir is not None else None
    )
    scores = score_queries(
        cases,
        facts,
        model=model,
        model_name=args.model,
        simulated_variants=simulated,
        match_threshold=args.match_threshold,
    )

    print(f"model={args.model} facts={len(facts)} stored_variants={len(stored_variants)}")
    print(f"cases={len(cases)} {dict(Counter(c.kind for c in cases))}")
    strategies = build_strategies()
    results: dict[str, StrategyResult] = {}
    for name, strategy in strategies.items():
        result = StrategyResult(name)
        for case in cases:
            result.per_case[case.case_id] = strategy(scores[case.case_id])
        results[name] = result
        print(format_metrics_row(name, compute_metrics(cases, result.per_case)))
    print("\n-- separability (threshold-free)")
    for signal in ("embedding", "with_variants", "templated", "coverage"):
        print("  " + separability(cases, scores, signal))

    if args.by_register:
        groups: dict[str, list[EvalCase]] = defaultdict(list)
        for case in cases:
            groups[f"{case.kind}:{case.register}"].append(case)
        for name in (
            "S0 current (emb>=0.40)",
            "S3 hybrid emb>=0.40 | cov>=0.5",
            "S6b hybrid cov>=0.5 + template",
        ):
            print(f"\n-- by register: {name}")
            for group, members in sorted(groups.items()):
                m = compute_metrics(members, results[name].per_case)
                if members[0].kind == "positive":
                    print(f"  {group:32} hit {m.any_hit}/{m.positives} full {m.full_recall}")
                else:
                    print(f"  {group:32} selected-anything {m.llm_calls}/{len(members)}")

    if args.out is not None:
        detail = {
            case.case_id: {
                "query": case.query,
                "kind": case.kind,
                "register": case.register,
                "relevant": sorted(case.relevant),
                "content_tokens": content_tokens(case.query),
                "embedding": {
                    str(k): round(v, 4) for k, v in scores[case.case_id].embedding.items()
                },
                "with_variants": {
                    str(k): round(v, 4) for k, v in scores[case.case_id].with_variants.items()
                },
                "templated": {
                    str(k): round(v, 4) for k, v in scores[case.case_id].templated.items()
                },
                "coverage": {str(k): round(v, 4) for k, v in scores[case.case_id].coverage.items()},
                "selected": {name: r.per_case[case.case_id] for name, r in results.items()},
            }
            for case in cases
        }
        args.out.write_text(json.dumps(detail, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def _facts_from_json(path: Path, cache_dir: Path | None) -> list[Fact]:
    """Build in-memory active facts from invented text, embedded with the production model."""
    from datetime import UTC, datetime

    raw = json.loads(path.read_text(encoding="utf-8"))
    model = TextEmbedding(
        PRODUCTION_EMBEDDING_MODEL, cache_dir=str(cache_dir) if cache_dir is not None else None
    )
    vectors = embed_all(model, [item["content"] for item in raw["facts"]])
    now = datetime.now(UTC)
    return [
        Fact(
            id=int(item["id"]),
            guild_id=1,
            channel_id=1,
            message_id=int(item["id"]),
            content=item["content"],
            embedding=vector.tobytes(),
            status=FactStatus.ACTIVE,
            created_at=now,
        )
        for item, vector in zip(raw["facts"], vectors, strict=True)
    ]


if __name__ == "__main__":
    raise SystemExit(main())
