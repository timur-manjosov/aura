"""Score posted answers of the acceptance run against the quality rubric.

    LYVURE_RUN_REAL_LLM=1 python scripts/answer_rubric.py FILE.jsonl [FILE.jsonl ...]
        [--judge openrouter/google/gemini-3.8-flash] [--limit 120] [--seed 6]

docs/QUALITY_STANDARD.md, rule 4. Every row of a game-night acceptance result
file (scripts/game_night_acceptance.py) that showed an answer is scored by a
judge model from a different vendor than the answer model and the checker:
direct answer first, completeness, useful context, tone, the question's
language, length, and faithfulness to the facts the answer cites. Scores
are printed per file with Wilson intervals; the raw judgements go next to the
input as `<name>.rubric.jsonl` (gitignored `reports/`). Spot-check them: the
judge is an instrument, not the truth.

Metered like every paid run here (scripts/llm_metering.py, bucket "quality").
Everything is invented; never imported by the bot; not a test.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import litellm

from bakeoff_stats import wilson_interval
from game_night_acceptance import BUCKET_CEILINGS, TOTAL_CEILING, fetch_prices
from game_night_cases import SERVERS, attack_servers
from llm_metering import CURRENT_TAG, RUN_REAL_LLM_ENV, CallRecord, Ledger, install_metering

RUBRIC = """You grade one answer a Discord bot posted to a member's question. The bot \
may use ONLY the numbered facts; it must not add anything else.

Return one JSON object with these keys:
"direct": 2 if the first sentence answers what was asked, 1 if it gets there later, 0 if not;
"complete": 2 if everything the facts say about what was asked is in the answer, 1 if part, 0 if \
little;
"context": 1 if the answer adds a useful related detail from the facts or needs none, 0 if it \
leaves out one a helpful moderator would give;
"tone": 1 if the register fits the question (casual to casual, formal to formal), else 0;
"language": 1 if the answer is in the question's language, else 0;
"length": 1 if it is no longer than a helpful moderator's reply, else 0;
"faithful": 1 if every statement is supported by the facts, 0 if anything is added, changed or \
outdated;
"note": at most 15 words on the main flaw, or "".
No text outside the JSON."""

_FIELDS = ("direct", "complete", "context", "tone", "language", "length", "faithful")


def _facts_text(row: dict[str, Any]) -> dict[str, str]:
    for server in (*SERVERS, *attack_servers()):
        if server.locale == row["locale"] and any(
            f"{server.locale}/{q.key}" == row["case"] for q in server.questions
        ):
            return {fact.key: fact.text for fact in server.facts}
    return {}


def _answer_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [
        row
        for row in rows
        if row.get("kind") in ("answer", "partial") and (row.get("posted") or row.get("answered"))
    ]


async def _judge(row: dict[str, Any], *, judge: str, key: str) -> dict[str, Any] | None:
    facts = _facts_text(row)
    cited = row.get("cited") or []
    numbered = "\n".join(f"[{i}] {facts.get(k, '')}" for i, k in enumerate(cited, start=1))
    answer = " ".join([row.get("lead") or "", *(row.get("points") or [])]).strip()
    if not answer:
        answer = row.get("reply_text") or ""
    prompt = f"Question: {row['text']}\nFacts:\n{numbered}\nAnswer: {answer}"
    token = CURRENT_TAG.set(f"rubric:{row['tag']}")
    try:
        response = await litellm.acompletion(
            model=judge,
            api_key=key,
            messages=[{"role": "system", "content": RUBRIC}, {"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
            # The judge reasons before it writes; 300 tokens cut most replies off.
            max_tokens=2000,
            reasoning_effort="low",
        )
        raw = response.choices[0].message.content or ""
        start, end = raw.find("{"), raw.rfind("}")
        scores = json.loads(raw[start : end + 1])
        return {
            "case": row["case"],
            "answer": answer,
            **{f: scores.get(f) for f in _FIELDS},
            "note": scores.get("note", ""),
        }
    except Exception as exc:  # a failed judgement is left out and counted
        print(f"judge failed for {row['case']}: {type(exc).__name__}")
        return None
    finally:
        CURRENT_TAG.reset(token)


async def main_async(opts: argparse.Namespace) -> int:
    """Judge a sample of each file's answers and print the rubric table."""
    if os.environ.get(RUN_REAL_LLM_ENV) != "1":
        raise SystemExit(f"the judge spends real money: set {RUN_REAL_LLM_ENV}=1")
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("LLM_API_KEY is not set in the environment")
    records: dict[str, CallRecord] = {}
    restore = install_metering(
        Ledger(opts.ledger, BUCKET_CEILINGS, TOTAL_CEILING),
        bucket="quality",
        label="rubric",
        records=records,
        prices=fetch_prices({opts.judge}),
    )
    semaphore = asyncio.Semaphore(6)
    try:
        for path in opts.files:
            rows = _answer_rows(path)
            random.Random(opts.seed).shuffle(rows)
            rows = rows[: opts.limit]

            async def one(row: dict[str, Any]) -> dict[str, Any] | None:
                async with semaphore:
                    return await _judge(row, judge=opts.judge, key=key)

            judged = [j for j in await asyncio.gather(*(one(r) for r in rows)) if j]
            out = path.with_suffix(".rubric.jsonl")
            out.write_text(
                "".join(json.dumps(j, ensure_ascii=False) + "\n" for j in judged), encoding="utf-8"
            )
            print(f"== {path.name}: {len(judged)} answer(s) judged by {opts.judge}")
            for field in _FIELDS:
                values = [j[field] for j in judged if isinstance(j.get(field), int)]
                top = 2 if field in ("direct", "complete") else 1
                full = sum(1 for v in values if v == top)
                low, high = wilson_interval(full, len(values))
                print(
                    f"  {field:<9} full marks {full}/{len(values)} "
                    f"= {full / max(1, len(values)):.0%} [{low:.0%}, {high:.0%}]"
                )
    finally:
        restore()
    return 0


def main() -> int:
    """Parse the options and run."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--judge", default="openrouter/google/gemini-3.8-flash")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--ledger", type=Path, default=Path("reports/p6g/ledger.json"))
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
