"""Verify that the synthetic replay uses production plan decisions."""

import argparse
from datetime import timedelta

import numpy as np
import pytest
from fastembed import TextEmbedding

import knowledge_care_acceptance as replay
from lyvure.billing import PlanGate
from lyvure.care.scan import judge_daily_cap


def test_comparison_column_respects_the_same_free_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = replay._settings(judge_model=None, plan="free")
    # Five arrivals on the first day, four perfect matches but only two paid hints.
    monkeypatch.setattr(replay, "TIMELINE", replay.TIMELINE[:5])
    vectors = {fact.key: np.ones(2) for fact in replay.TIMELINE}
    before = replay._before_column(vectors, settings, plan="free")
    assert before["hints_total"] == 2


@pytest.mark.parametrize(
    ("plan", "limit"), [("free", 2), ("pro", 3), ("pro_plus", 8), ("trial", 3)]
)
def test_real_gate_and_trial_expiry(plan: str, limit: int) -> None:
    settings = replay._settings(judge_model=None, plan=plan)
    gate = replay._gate(settings, plan)
    assert isinstance(gate, PlanGate) and gate.tiers_enabled
    assert judge_daily_cap(gate, replay.GUILD, settings) == limit
    assert judge_daily_cap(gate, replay.GUILD + 1, settings) == 2
    if plan == "trial":
        assert gate.plan_for(replay.GUILD).basis.value == "trial"
        expired = replay._gate(settings, plan, now=replay._START + timedelta(days=14))
        assert judge_daily_cap(expired, replay.GUILD, settings) == 2


async def test_real_pro_replay_corrects_both_answers_before_the_question(
    embedding_model: TextEmbedding, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay, "TextEmbedding", lambda _: embedding_model)
    result = await replay.run_retrieval(argparse.Namespace())
    for phase, expected in (("before", {"game1", "game2"}), ("after", {"game2"})):
        stage2 = {key for key, _score in result[phase]["proactive_stage2"]}
        assert stage2 & {"game1", "game2"} == expected
        assert set(result[phase]["ask_selected"]) & {"game1", "game2"} == expected
