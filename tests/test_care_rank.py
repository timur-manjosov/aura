"""An exhaustive small graph is the oracle for the production bounded merge."""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
from itertools import combinations
from unittest.mock import patch

import aiosqlite
import numpy as np
import pytest

from lyvure.care import pairs
from lyvure.care.pairs import CareFact, FactPair, choose_pairs
from lyvure.care.scan import scan_guild
from lyvure.db.care import dismiss_suggestion, open_suggestions
from lyvure.db.repository import create_fact, init_schema
from tests.test_care_scan import DONATE, GUILD, NOW, _settings


def _reference(facts: list[CareFact], cap: int) -> list[tuple[int, int]]:
    """Rank the complete graph first. Only the similarity signal is active here."""
    ordered = sorted(facts, key=lambda fact: fact.fact_id)
    vectors = np.stack([f.vector for f in ordered])
    normalized = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = normalized @ normalized.T
    edges = [
        (-float(scores[i, j]), ordered[i].fact_id, ordered[j].fact_id)
        for i, j in combinations(range(len(ordered)), 2)
        if scores[i, j] >= 0.53
    ]
    used: Counter[int] = Counter()
    accepted: list[tuple[int, int]] = []
    for _, a, b in sorted(edges):
        if max(used[a], used[b]) < cap:
            accepted.append((a, b))
            used.update([a, b])
    return accepted


@pytest.mark.parametrize("cap", [1, 3, 20])
@pytest.mark.parametrize("uniform", [True, False])
def test_dense_choice_matches_global_greedy_order(cap: int, uniform: bool) -> None:
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(130, 32)).astype(np.float32)
    rows[:, 0] = 9
    if uniform:
        rows[:] = 1
    facts = [CareFact(2 * i + 1, f"Training day {i}", row) for i, row in enumerate(rows)]
    rng.shuffle(facts)
    selection = choose_pairs(facts, neighbours_per_fact=cap)
    assert not selection.duplicates
    assert [(p.older_id, p.newer_id) for p in selection.candidates] == _reference(facts, cap)


def test_dense_graph_allocates_objects_only_for_returned_edges() -> None:
    facts = [CareFact(i, f"Training day {i}", np.ones(8)) for i in range(160)]
    with (
        patch.object(pairs, "FactPair", wraps=FactPair) as allocated,
        patch.object(pairs, "_body", wraps=pairs._body) as normalized,
    ):
        choice = choose_pairs(facts)
    assert len(choice.candidates) == len(facts) * 3 // 2
    assert allocated.call_count == len(choice.candidates)
    assert normalized.call_count <= len(facts)


async def test_duplicate_scan_bounds_work_and_skips_open_and_dismissed_pairs() -> None:
    """The next best free pair can be far beyond the first row's favourite."""
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        ids = []
        for i in range(48):
            fact = await create_fact(
                db,
                guild_id=GUILD,
                channel_id=1,
                message_id=i + 1,
                content=DONATE,
                embedding=np.ones(8, np.float32).tobytes(),
            )
            ids.append(fact.id)
        settings = _settings(care_daily_suggestions=2)
        with patch.object(pairs, "FactPair", wraps=FactPair) as allocated:
            report = await scan_guild(
                db, guild_id=GUILD, settings=settings, plan_gate=None, now=NOW
            )
        assert not report.judge_calls and report.total_suggestions == 2
        opened = await open_suggestions(db, guild_id=GUILD)
        first = next(s for s in opened if s.older_fact_id == ids[0])
        assert first.newer_fact_id == ids[1]
        await dismiss_suggestion(
            db, guild_id=GUILD, suggestion_id=first.id, resolved_by_id=1, now=NOW
        )
        later = await scan_guild(
            db, guild_id=GUILD, settings=settings, plan_gate=None, now=NOW + timedelta(days=1)
        )
        assert not later.judge_calls and later.total_suggestions == 2
        assert {
            (s.older_fact_id, s.newer_fact_id) for s in await open_suggestions(db, guild_id=GUILD)
        } == {(ids[i], ids[j]) for i, j in ((2, 3), (0, 4), (1, 5))}
        assert allocated.call_count == 2


def test_ranked_duplicate_labels_match_the_scalar_rule() -> None:
    claim = "The park reopens on the first of May."
    rows = (
        claim,
        "Reminder: " + claim,
        "Notice: " + claim,
        "Cancelled: " + claim,
        "Reminder: Notice: " + claim,
        claim + " Only in dry weather.",
        "",
        " ",
        "x" * 5000,
        "Reminder: 球場は午後から開きます。",
        "球場は午後から開きます。",
    )
    facts = [CareFact(i, text, np.array([1.0, 0.0])) for i, text in enumerate(rows)]
    choice = choose_pairs(list(reversed(facts)), neighbours_per_fact=len(rows))
    expected = {
        (a.fact_id, b.fact_id)
        for a, b in combinations(facts, 2)
        if pairs.is_duplicate(a.content, b.content, 1.0)
    }
    assert {(p.older_id, p.newer_id) for p in choice.duplicates} == expected
    assert {(p.older_id, p.newer_id) for p in choice.candidates} == set(
        combinations(range(len(rows)), 2)
    ) - expected


def test_saturated_neighbours_cannot_hide_a_later_eligible_partner() -> None:
    """The best edge of two survivors is outside the first page of either one."""
    count = 2 * pairs._LOOKAHEAD
    # The high-scoring partners fill their own capacities first. Each of the
    # two remaining rows must refill instead of truncating its ranking.
    facts = [CareFact(i + 2, f"Topic {i}", np.array([1.0, 0.0])) for i in range(count)]
    facts.extend(
        [
            CareFact(0, "Topic A", np.array([1.0, 0.4])),
            CareFact(1, "Topic B", np.array([1.0, -0.4])),
        ]
    )
    selected = choose_pairs(facts, neighbours_per_fact=1)
    assert len(selected.candidates) == len(facts) // 2
    assert (selected.candidates[-1].older_id, selected.candidates[-1].newer_id) == (0, 1)
