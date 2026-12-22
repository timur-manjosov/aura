"""Run multilingual retrieval and calendar acceptance offline on invented guilds.

Usage
-----
HF_HUB_OFFLINE=1 python scripts/multilingual_acceptance.py

Notes
-----
Needs the same cached FastEmbed model as the tests. No model API, Discord
client, settings file or private data. Time the warm path separately from
tracing SQL and validation. Report latency, never gate a test on machine speed.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import time
from pathlib import Path
from typing import Final
from unittest.mock import patch

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import aiosqlite
from fastembed import TextEmbedding
from pydantic import SecretStr

from aura.answer_dates import AnswerTime
from aura.config import Settings
from aura.db.repository import get_facts_by_ids, init_schema
from aura.embeddings import SYNTHESIS_FACT_LIMIT, find_similar_facts
from aura.retrieval.hybrid import HybridRetrievalConfig, retrieve_for_question
from game_night_acceptance import World, build_world
from game_night_cases import QUESTION_TIME
from multilingual_cases import OUT_OF_SCOPE, REQUIRED, groups

_DEPTH: Final = 5
_TICK: Final = 0.001
_MS: Final = 1000
_TAIL: Final = 0.95
_SCOPE_CASES: Final = {
    "today": ("clock", True),
    "saturday": ("clock", False),
    "tomorrow": ("clock", False),
    "january": ("date", True),
    "other_date": ("date", False),
    "leading": ("clock", False),
}
_HOURS: Final = {"clock": time(18, 30), "date": time(14, 15), "early": time(16), "late": time(17)}


@dataclass(frozen=True)
class Scores:
    """Macro-averages over fixed questions and count with complete support."""

    recall: float
    complete: int
    mrr: float
    fpr: float

    def acceptable(self, errors: Sequence[str]) -> bool:
        """Require complete top-five evidence, no unrelated matches and valid dates."""
        return self.complete == len(REQUIRED) and self.fpr == 0 and not errors


def score(returned: Mapping[str, Sequence[str]]) -> Scores:
    """Average source recall and reciprocal rank per query.

    Notes
    -----
    FPR measures any candidate entering synthesis for an unrelated query.
    It does not imply the downstream model would actually post anything.
    """
    recall: list[float] = []
    ranks: list[float] = []
    for key, needed in REQUIRED.items():
        first = returned[key][:_DEPTH]
        recall.append(len(set(needed).intersection(first)) / len(needed))
        ranks.append(next((1 / i for i, k in enumerate(first, 1) if k in needed), 0.0))
    return Scores(
        statistics.mean(recall),
        recall.count(1.0),
        statistics.mean(ranks),
        sum(bool(returned[k]) for k in OUT_OF_SCOPE) / len(OUT_OF_SCOPE),
    )


async def calendar_errors(db: aiosqlite.Connection, world: World) -> list[str]:
    """Probe applicability and explicit hours independently of search recall."""
    facts = await get_facts_by_ids(db, guild_id=world.guild.id, fact_ids=world.fact_ids.values())
    questions = {q.key: q.text for q in world.server.questions}
    errors: list[str] = []
    for name, (key, expected) in _SCOPE_CASES.items():
        evidence = [facts[world.fact_ids[key]]]
        reading = AnswerTime.read(questions[name], QUESTION_TIME, evidence)
        if bool(reading.select(evidence)) != expected or not reading.target.bounded:
            errors.append(name)
    for name, expected_hour in _HOURS.items():
        fact = facts[world.fact_ids[name]]
        reading = AnswerTime.read(questions["when"], QUESTION_TIME, [fact])
        scope = reading.sources.get(fact.id)
        if scope is None or scope.hours != {expected_hour}:
            errors.append("hour_" + name)
    return errors


def _p95(seconds: Sequence[float]) -> float:
    return round(sorted(seconds)[math.ceil(len(seconds) * _TAIL) - 1] * _MS, 3)


async def measure(
    db: aiosqlite.Connection, world: World, model: TextEmbedding, config: HybridRetrievalConfig
) -> bool:
    """Run one complete, warm locale sample with a timer on the same loop."""
    guild_id = world.guild.id

    async def lookup(question: str) -> tuple[str, ...]:
        scores = await find_similar_facts(
            db, model, guild_id=guild_id, query=question, top_k=sys.maxsize
        )
        result = await retrieve_for_question(
            scores, question=question, guild_id=guild_id, config=config
        )
        assert result.lexical_available and result.active_fact_count == len(world.fact_ids) - 1
        return tuple(world.keys_of([f.id for f in result.facts]))

    warm = world.server.questions[0].text
    await lookup(warm)
    sql: list[str] = []
    await db.set_trace_callback(sql.append)
    try:
        await lookup(warm)
    finally:
        # SQLite disables the trace with None. aiosqlite types only callbacks.
        await db.set_trace_callback(None)  # type: ignore[arg-type]
    elapsed: list[float] = []
    delays: list[float] = []
    returned: dict[str, tuple[str, ...]] = {}
    loop = asyncio.get_running_loop()

    timer: asyncio.TimerHandle

    def probe(due: float) -> None:
        nonlocal timer
        now = loop.time()
        delays.append(max(0.0, now - due))
        timer = loop.call_at(now + _TICK, probe, now + _TICK)

    deadline = loop.time() + _TICK
    timer = loop.call_at(deadline, probe, deadline)
    try:
        for question in world.server.questions:
            start = loop.time()
            returned[question.key] = await lookup(question.text)
            elapsed.append(loop.time() - start)
    finally:
        timer.cancel()
    scores = score(returned)
    errors = await calendar_errors(db, world)
    print(
        json.dumps(
            {
                "locale": world.server.locale,
                **asdict(scores),
                "incomplete": [
                    k for k, v in REQUIRED.items() if not set(v) <= set(returned[k][:_DEPTH])
                ],
                "calendar_errors": errors,
                "sql_per_query": len(sql),
                "median_ms": round(statistics.median(elapsed) * _MS, 3),
                "p95_ms": _p95(elapsed),
                "loop_p95_ms": _p95(delays or [0.0]),
            }
        )
    )
    return scores.acceptable(errors)


async def main() -> int:
    """Use one independent guild per language and the repository defaults."""
    # Read no operator overrides while constructing the benchmark settings.
    with patch.dict(os.environ, clear=True):
        settings = Settings(_env_file=None, discord_token=SecretStr("synthetic"))  # type: ignore[call-arg]
    model = await asyncio.to_thread(TextEmbedding, settings.embedding_model)
    config = HybridRetrievalConfig.from_settings(settings, fact_limit=SYNTHESIS_FACT_LIMIT)
    failures = 0
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        for guild_id, (_, server, _) in enumerate(groups(), 1):
            world = await build_world(db, model, server, guild_id)
            if not await measure(db, world, model, config):
                failures += 1
    return int(bool(failures))


if __name__ == "__main__":
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        sys.exit("Set HF_HUB_OFFLINE=1 and use a populated local model cache.")
    sys.exit(asyncio.run(main()))
