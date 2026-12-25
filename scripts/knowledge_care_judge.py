"""The Stufe 6h judge measurement: the shipped supersession judge on two active facts.

    LYVURE_RUN_REAL_LLM=1 .venv/bin/python scripts/knowledge_care_judge.py \\
        --ledger reports/p6h-ledger.json --bucket pairs --label <label> \\
        --out-dir reports/p6h --arm haiku [--runs N] [--slice dev|test|all] \\
        [--cases a,b] [--dry-run]

THIS SPENDS REAL MONEY (see scripts/knowledge_care_paid.py). It drives
`lyvure.extraction.supersession.judge_relationship` exactly as the knowledge-care
scan calls it -- the older fact as Fact A, the newer as Fact B -- over
scripts/knowledge_care_cases.py, one JSON line per call in
<out-dir>/judge-<arm>-<label>.jsonl. A stopped run resumes with the same
arguments and skips every tag already written.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from knowledge_care_cases import CarePair, all_pairs
from knowledge_care_paid import (
    ARMS,
    CEILING_HITS,
    harness_environment,
    install,
    open_ledger,
    require_opt_in,
)
from llm_metering import CURRENT_TAG, CallRecord


def _selected(pairs: list[CarePair], opts: argparse.Namespace) -> list[CarePair]:
    wanted = {name for name in opts.cases.split(",") if name}
    chosen = []
    for pair in pairs:
        if wanted and pair.name not in wanted:
            continue
        if opts.slice == "dev" and not pair.is_dev:
            continue
        if opts.slice == "test" and pair.is_dev:
            continue
        chosen.append(pair)
    return chosen


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        json.loads(line)["tag"] for line in path.read_text(encoding="utf-8").splitlines() if line
    }


async def _run(opts: argparse.Namespace) -> int:
    from lyvure.extraction.supersession import judge_relationship

    arm = ARMS[opts.arm]
    out_path = opts.out_dir / f"judge-{arm.key}-{opts.label}.jsonl"
    done = _done(out_path)
    jobs = [
        (f"{pair.name}#r{run}", pair)
        for pair in _selected(all_pairs(), opts)
        for run in range(opts.runs)
        if f"{pair.name}#r{run}" not in done
    ]
    print(f"{len(jobs)} call(s) to make for {arm.key}", flush=True)
    if opts.dry_run or not jobs:
        return 0
    ledger = open_ledger(opts.ledger)
    records: dict[str, CallRecord] = {}
    restore = install(ledger, bucket=opts.bucket, label=opts.label, arms=[arm], records=records)
    semaphore = asyncio.Semaphore(opts.concurrency)
    opts.out_dir.mkdir(parents=True, exist_ok=True)

    async def one(tag: str, pair: CarePair) -> None:
        async with semaphore:
            if CEILING_HITS:
                return
            CURRENT_TAG.set(tag)
            judgement = await judge_relationship(
                predecessor=pair.older, candidate=pair.newer, model=arm.model
            )
            record = records.get(tag)
            if record is None and CEILING_HITS:
                return
            line = {
                "tag": tag,
                "name": pair.name,
                "label": pair.label,
                "shape": pair.shape,
                "locale": pair.locale,
                "dev": pair.is_dev,
                "verdict": judgement.relationship.value if judgement else None,
                "change_signal": judgement.change_signal if judgement else None,
                "reasoning": judgement.reasoning if judgement else None,
                "usd": record.usd if record else None,
                "finish": record.finish_reason if record else None,
                "prompt_tokens": record.prompt_tokens if record else None,
                "completion_tokens": record.completion_tokens if record else None,
                "reasoning_tokens": record.reasoning_tokens if record else None,
            }
            with out_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    try:
        await asyncio.gather(*(one(tag, pair) for tag, pair in jobs))
    finally:
        restore()
    state = ledger.snapshot()
    print(
        f"bucket {opts.bucket} ${state.spent(opts.bucket):.4f}, total ${state.spent():.4f}"
        f"{' STOPPED BY CEILING' if CEILING_HITS else ''}",
        flush=True,
    )
    return 3 if CEILING_HITS else 0


def main() -> int:
    """Run the judge over the selected pairs; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--slice", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--cases", default="")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    if not opts.dry_run and not require_opt_in():
        return 2
    harness_environment()
    return asyncio.run(_run(opts))


if __name__ == "__main__":
    raise SystemExit(main())
