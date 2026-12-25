"""The web page's review list says what the bot's wizard would apply.

web/frontend/lib/setupChanges.ts mirrors `lyvure.setup_flow.compute_changes`
and `requires_pro` so the list an admin reviews on the web reads exactly like
the /lyvure-setup summary. The bot decides either way (it recomputes on apply);
this keeps the two from drifting apart. The TypeScript file runs through node
on the same inputs as the Python functions; skipped where node is absent.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from lyvure.setup_flow import (
    Feature,
    SetupPlanRules,
    SetupState,
    compute_changes,
    plan_refusal,
    requires_pro,
)

FRONTEND_LIB = Path(__file__).resolve().parents[1] / "web" / "frontend" / "lib"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

# Snowflakes of different lengths, so ordering by number and by text differ.
CHANNELS = [9, 10, 99, 100, 123456789012345678, 987654321098765432, 1234567890123456789]
INTERVALS = [86_400, 604_800, 1_209_600, 2_592_000, 3_600]
CASES = 300


def _random_state(rng: random.Random) -> SetupState:
    def pick_set() -> frozenset[int]:
        return frozenset(rng.sample(CHANNELS, rng.randint(0, len(CHANNELS))))

    def pick_one() -> int | None:
        return rng.choice([None, *CHANNELS])

    return SetupState(
        extraction_channel_ids=pick_set(),
        proactive_channel_ids=pick_set(),
        digest_channel_id=pick_one(),
        digest_interval_seconds=rng.choice(INTERVALS),
        onboarding_channel_id=pick_one(),
        locale=rng.choice([None, "ja", "de", "en-US"]),
    )


def _wire(state: SetupState) -> dict[str, object]:
    return {
        "locale": state.locale,
        "extraction_channel_ids": [str(c) for c in state.extraction_channel_ids],
        "proactive_channel_ids": [str(c) for c in state.proactive_channel_ids],
        "digest_channel_id": None
        if state.digest_channel_id is None
        else str(state.digest_channel_id),
        "digest_interval_seconds": state.digest_interval_seconds,
        "onboarding_channel_id": (
            None if state.onboarding_channel_id is None else str(state.onboarding_channel_id)
        ),
    }


def _run_typescript(tmp_path: Path, pairs: list[tuple[SetupState, SetupState]]) -> list[object]:
    shutil.copy(FRONTEND_LIB / "setupChanges.ts", tmp_path / "setupChanges.ts")
    (tmp_path / "pairs.json").write_text(
        json.dumps([[_wire(current), _wire(desired)] for current, desired in pairs]),
        encoding="utf-8",
    )
    script = (
        'import { readFileSync } from "node:fs";\n'
        'const m = await import("./setupChanges.ts");\n'
        'const pairs = JSON.parse(readFileSync("pairs.json", "utf8"));\n'
        "const out = pairs.map(([c, d]) => {\n"
        "  const changes = m.computeChanges(c, d);\n"
        "  const review = m.reviewedChanges(c, m.previewChanges(changes, []), d.locale);\n"
        "  const skipped = review.skipped.map(change => change.kind);\n"
        "  const approved = m.computeChanges(c, review.desired);\n"
        "  if (review.desired.locale !== d.locale) throw Error();\n"
        "  const rebuilt = m.withChanges(c, changes, d.locale);\n"
        "  if (rebuilt.locale !== d.locale || m.withChanges(c, changes).locale !== c.locale) throw Error();\n"
        '  const free = { allowed_features: ["extraction","onboarding"], capture_channel_limit: 2 };\n'
        "  const refusal = m.setupRefusal(c, changes, free);\n"
        "  return { changes, approved, skipped, refusal, pro: m.requiresPro(changes), roundTrip: m.computeChanges(rebuilt, d).length };\n"
        "});\n"
        "console.log(JSON.stringify(out));\n"
    )
    completed = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result: list[object] = json.loads(completed.stdout)
    return result


def test_the_web_review_list_matches_the_wizard_change_for_change(tmp_path: Path) -> None:
    rng = random.Random(20261216)
    pairs = [(_random_state(rng), _random_state(rng)) for _ in range(CASES)]
    pairs.append((pairs[0][0], pairs[0][0]))
    results = _run_typescript(tmp_path, pairs)
    for (current, desired), result in zip(pairs, results, strict=True):
        assert isinstance(result, dict)
        expected = compute_changes(current, desired)
        assert result["changes"] == [
            {
                "kind": change.kind.value,
                "channel_id": str(change.channel_id),
                "interval_seconds": change.interval_seconds,
            }
            for change in expected
        ]
        # No usable channels at review time. Removals can still be submitted,
        # but later permission changes must never widen the reviewed request.
        assert result["skipped"] == [c.kind.value for c in expected if c.leaves_feature_on]
        assert result["approved"] == [
            change
            for change, c in zip(result["changes"], expected, strict=True)
            if not c.leaves_feature_on
        ]
        assert result["pro"] is requires_pro(expected)
        rules = SetupPlanRules(
            frozenset({Feature.EXTRACTION, Feature.ONBOARDING}), 2, current.extraction_channel_ids
        )
        assert result["refusal"] == plan_refusal(expected, rules)
        # Making the changes again on top of `current` reaches `desired`.
        assert result["roundTrip"] == 0
