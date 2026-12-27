"""The Stufe 6h acceptance: does an admin's knowledge stay clean, measured end to end.

    .venv/bin/python scripts/knowledge_care_acceptance.py detect [--plan free|pro|pro_plus|trial] \\
        [--out-dir reports/p6h]
    LYVURE_RUN_REAL_LLM=1 .venv/bin/python scripts/knowledge_care_acceptance.py detect \\
        --judge haiku --ledger reports/p6h-ledger.json --bucket timeline --label <label>
    .venv/bin/python scripts/knowledge_care_acceptance.py retrieval
    LYVURE_RUN_REAL_LLM=1 .venv/bin/python scripts/knowledge_care_acceptance.py answer \\
        --ledger reports/p6h-ledger.json --bucket e2e --label <label> [--runs 3]
    .venv/bin/python scripts/knowledge_care_acceptance.py cost [--sizes 300 1000 2000]

docs/QUALITY_STANDARD.md, rule 1, for knowledge care. Everything runs on the
invented server "Würfelhafen" of scripts/knowledge_care_cases.py (its four
problem patterns, its complementary pairs, its past one-offs), stored in a
scratch database with real embeddings and with each fact's message written on
its own day:

* ``detect`` runs the shipped scan daily through 21 February after each day's
  arrivals. The trial expires on the simulated clock. It reports which problem pairs
  became a suggestion of the right kind (recall), every suggestion on a pair or
  fact that needs none (noise), the judge calls and the moderator presses. The
  judge is an oracle from the case labels (free; measures the candidate
  choice, the code's duplicate and past-date checks and the flow), or the real
  judge on a metered route (``--judge haiku``). ``--plan free`` runs the same
  with the Free plan's daily judgements. The "before" column replays what
  extraction did until now: one judgement of a new fact against its single best
  match at or above 0.53, and nothing retired unless a moderator types two IDs.
* ``retrieval`` asks the game-night question on 13 January, before and after
  the moderator accepted the suggestions, and lists which facts proactive
  relief's Stage 2 and `/lyvure-ask`'s retrieval hand to the model (free).
* ``answer`` drives `lyvure.proactive.listener.handle_message` with the
  production proactive route (scripts/game_night_acceptance.py, arm "prod")
  before and after: posted or silent, and whether the post names the 16th.
* ``cost`` counts the judge's candidate pairs on invented servers of growing
  size (scripts/ask_retrieval_eval/scale_corpus.py) and prices them with the
  judge calls measured in this run's ledger.

THE PAID MODES SPEND REAL MONEY: refused unless LYVURE_RUN_REAL_LLM is set, and
metered against the Stufe 6h ledger's bucket and total ceiling before each call
leaves (scripts/knowledge_care_paid.py). Never imported by the bot; not a test.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aiosqlite
import numpy as np
from fastembed import TextEmbedding

from knowledge_care_cases import (
    GAME_NIGHT_ANSWER_DAY,
    GAME_NIGHT_QUESTION,
    TIMELINE,
    TIMELINE_EITHER,
    TIMELINE_PROBLEMS,
    TIMELINE_START,
    D,
    S,
    X,
)
from knowledge_care_paid import (
    ARMS as JUDGE_ARMS,
)
from knowledge_care_paid import (
    CEILING_HITS,
    harness_environment,
    install,
    open_ledger,
    require_opt_in,
)

if TYPE_CHECKING:
    from lyvure.billing import PlanGate
    from lyvure.care.scan import ScanReport
    from lyvure.config import Settings

_PLANS: Final = ("free", "pro", "pro_plus", "trial")
GUILD: Final = 61_000
MODERATOR: Final = 900_000_000_000_000_002
_DISCORD_EPOCH_MS: Final = 1_420_070_400_000
_START: Final = datetime.fromisoformat(TIMELINE_START).replace(hour=10, tzinfo=UTC)
_OLD_DEDUP_THRESHOLD: Final = 0.53

# The last day each one-off of the timeline happens (past-date truth). A fact
# without an entry is a standing rule or a lasting change and is never past.
_EVENT_DAY: Final[dict[str, date]] = {
    "game1": date(2027, 1, 15),
    "game2": date(2027, 1, 16),
    "chess1": date(2027, 1, 7),
    "chess2": date(2027, 1, 14),
    "xmas": date(2026, 12, 19),
    "quizoff": date(2027, 1, 20),
    "cook1": date(2027, 2, 20),
    "cards1": date(2027, 3, 10),
    "cards2": date(2027, 3, 15),
}

# The question day and the last day the replay runs to.
_EVALUATION_DAYS: Final = (
    date(2027, 1, 13),
    date(2027, 2, 21),
)

_KIND_FOR_LABEL: Final = {S: "replace", X: "conflict", D: "duplicate"}


def message_id_at(moment: datetime, serial: int) -> int:
    """Return a Discord-shaped message ID whose embedded time is `moment`."""
    millis = int(moment.timestamp() * 1000) - _DISCORD_EPOCH_MS
    return (millis << 22) | (serial & 0x3FFFFF)


def written_at(day: int) -> datetime:
    """Return when a timeline fact of day `day` was written."""
    return _START + timedelta(days=day)


@dataclass
class Replay:
    """One replay of the timeline in a scratch database."""

    conn: aiosqlite.Connection
    model: TextEmbedding
    ids: dict[str, int] = field(default_factory=dict)
    vectors: dict[str, np.ndarray] = field(default_factory=dict)

    def key_of(self, fact_id: int | None) -> str:
        """Return the timeline key of a stored fact ID."""
        for key, stored in self.ids.items():
            if stored == fact_id:
                return key
        return f"#{fact_id}"

    async def add_day(self, day: int) -> list[str]:
        """Store every fact written on `day` (its message and stored time on that day)."""
        from lyvure.db.connection import connection_lock
        from lyvure.db.repository import insert_fact_within_transaction
        from lyvure.embeddings import EMBEDDING_DTYPE, embed_text

        added = []
        for serial, fact in enumerate(TIMELINE):
            if fact.day != day:
                continue
            moment = written_at(day) + timedelta(minutes=serial)
            vector = (await embed_text(self.model, fact.content)).astype(EMBEDDING_DTYPE)
            async with connection_lock(self.conn):
                stored = await insert_fact_within_transaction(
                    self.conn,
                    guild_id=GUILD,
                    channel_id=1,
                    message_id=message_id_at(moment, serial),
                    content=fact.content,
                    embedding=vector.tobytes(),
                    created_at=(moment + timedelta(minutes=2)).isoformat(),
                )
                await self.conn.commit()
            self.ids[fact.key] = stored.id
            self.vectors[fact.key] = vector
            added.append(fact.key)
        return added


def _oracle_judge(replay: Replay) -> Any:
    """Return a judge that answers from the case labels (the free run)."""
    from lyvure.db.pending_facts import SupersessionRelationship
    from lyvure.extraction.supersession import RelationshipJudgement

    content = {fact.key: fact.content for fact in TIMELINE}
    by_text = {text: key for key, text in content.items()}
    verdicts = {(older, newer): label for older, newer, label in TIMELINE_PROBLEMS}
    relationship = {
        S: SupersessionRelationship.SUPERSESSION,
        X: SupersessionRelationship.CONTRADICTION,
    }

    async def judge(*, predecessor: str, candidate: str, model: str) -> RelationshipJudgement:
        pair = (by_text.get(predecessor, "?"), by_text.get(candidate, "?"))
        label = verdicts.get(pair)
        return RelationshipJudgement(
            relationship=relationship.get(label, SupersessionRelationship.COMPLEMENTARY),
            reasoning="oracle",
            change_signal="",
        )

    return judge


def _settings(*, judge_model: str | None, plan: str) -> Settings:
    from lyvure.config import Settings

    if plan not in _PLANS:
        raise ValueError("Unknown replay plan")
    fields: dict[str, Any] = {
        "discord_token": "harness",
        "internal_api_secret": "synthetic" * 6,
        "billing_mode": "enforced",
        "plan_tiers_enabled": True,
        "billing_complimentary_guild_ids": "",
        "billing_complimentary_plus_guild_ids": "",
        "cross_guild_daily_budget_usd": 1_000_000.0,
    }
    if judge_model:
        key = os.environ.get("LLM_API_KEY")
        if not key:
            raise SystemExit("LLM_API_KEY is not set in the environment")
        fields["llm_api_key"] = key
        fields["supersession_model"] = judge_model
    else:
        fields["llm_api_key"] = "oracle"
        fields["supersession_model"] = "openrouter/oracle/judge"
    return Settings(_env_file=None, **fields)  # type: ignore[call-arg,arg-type]


def _gate(settings: Settings, plan: str, *, now: datetime = _START) -> PlanGate:
    """Replay an active paid period, a real expiring trial or a Free guild."""
    from lyvure.billing import PlanGate
    from lyvure.billing.entitlement import (
        InvoiceStatus,
        PlanTier,
        SubscriptionRecord,
        SubscriptionStatus,
    )

    records: list[SubscriptionRecord] = []
    trials: dict[int, datetime] = {}
    if plan == "trial":
        trials[GUILD] = _START + timedelta(days=settings.plan_trial_days)
    elif plan != "free":
        records.append(
            SubscriptionRecord(
                subscription_id="sub_simulated",
                guild_id=GUILD,
                customer_id="cus_simulated",
                purchaser_user_id=MODERATOR,
                status=SubscriptionStatus.ACTIVE,
                cancel_at_period_end=False,
                cancel_at=None,
                collection_paused=False,
                latest_invoice_status=InvoiceStatus.PAID,
                managed_payments=False,
                paid_invoice_id="in_simulated",
                paid_period_start=_START,
                paid_through=_START + timedelta(days=365),
                confirmed_tier=PlanTier(plan),
                current_period_start=_START,
                current_period_end=_START + timedelta(days=365),
                livemode=False,
                on_pro_price=True,
                version=1,
                confirmed_at=_START,
                plan_tier=PlanTier(plan),
            )
        )
    return PlanGate.from_settings(settings, records=records, trials=trials, clock=lambda: now)


def _schedule() -> list[tuple[date, int | None]]:
    """Return (scan day, arrival day or None) for every day up to the last evaluation day.

    The sweeper scans a server again whenever the UTC day turns, so the replay
    scans once a day, and the moderator answers once a day.
    """
    arrivals = {written_at(day).date(): day for day in {fact.day for fact in TIMELINE}}
    steps: list[tuple[date, int | None]] = []
    day = written_at(0).date()
    while day <= _EVALUATION_DAYS[-1]:
        steps.append((day, arrivals.get(day)))
        day += timedelta(days=1)
    return steps


def _right_resolution(kind: str) -> str:
    """Return the resolution a careful moderator picks for a correct suggestion."""
    if kind == "duplicate":
        return "retire_newer"
    return "retire_older"


PROBLEMS: Final = {
    (older, newer): _KIND_FOR_LABEL[label] for older, newer, label in TIMELINE_PROBLEMS
}


@dataclass
class Tally:
    """What the moderator met in /lyvure-pending over a replay."""

    found: dict[tuple[str, str], str] = field(default_factory=dict)
    past_found: dict[str, str] = field(default_factory=dict)
    wrong: list[dict[str, Any]] = field(default_factory=list)
    either: list[tuple[str, str, str]] = field(default_factory=list)
    presses: int = 0


async def moderate(replay: Replay, *, scan_day: date, now: datetime, tally: Tally) -> None:
    """Work through every open suggestion as a careful moderator would, once.

    A correct suggestion is accepted with the right button; anything else is
    kept ("Keep both" / "Keep") and counted as noise.
    """
    from lyvure.care.dates import PAST_GRACE_DAYS
    from lyvure.db.care import Resolution, accept_suggestion, dismiss_suggestion, open_suggestions

    for suggestion in await open_suggestions(replay.conn, guild_id=GUILD):
        older = replay.key_of(suggestion.older_fact_id)
        newer = (
            replay.key_of(suggestion.newer_fact_id)
            if suggestion.newer_fact_id is not None
            else None
        )
        kind = suggestion.kind.value
        tally.presses += 1
        correct = False
        if kind == "past":
            event = _EVENT_DAY.get(older)
            correct = event is not None and (scan_day - event).days > PAST_GRACE_DAYS
            if correct:
                tally.past_found.setdefault(older, scan_day.isoformat())
        elif newer is not None and (older, newer) in TIMELINE_EITHER:
            correct = kind == "replace"
            tally.either.append((older, newer, kind))
        elif newer is not None:
            correct = PROBLEMS.get((older, newer)) == kind
            if correct:
                tally.found.setdefault((older, newer), scan_day.isoformat())
        if correct:
            await accept_suggestion(
                replay.conn,
                guild_id=GUILD,
                suggestion_id=suggestion.id,
                resolution=Resolution(_right_resolution(kind)),
                resolved_by_id=MODERATOR,
                now=now,
            )
            continue
        tally.wrong.append(
            {
                "day": scan_day.isoformat(),
                "kind": kind,
                "older": older,
                "newer": newer,
                "reasoning": suggestion.reasoning,
            }
        )
        await dismiss_suggestion(
            replay.conn,
            guild_id=GUILD,
            suggestion_id=suggestion.id,
            resolved_by_id=MODERATOR,
            now=now,
        )


async def _scan_day(
    replay: Replay, scan_day: date, settings: Settings, plan: str, tally: Tally, **kwargs: Any
) -> tuple[ScanReport, PlanGate]:
    """Run one evening scan and moderator visit under the plan in effect then."""
    from lyvure.care.scan import scan_guild

    now = datetime.combine(scan_day, datetime.min.time(), tzinfo=UTC) + timedelta(hours=23)
    gate = _gate(settings, plan, now=now)
    report = await scan_guild(
        replay.conn, guild_id=GUILD, settings=settings, plan_gate=gate, now=now, **kwargs
    )
    await moderate(replay, scan_day=scan_day, now=now, tally=tally)
    return report, gate


async def run_detect(opts: argparse.Namespace) -> dict[str, Any]:
    """Replay the timeline with the shipped scan and score its suggestions."""
    from lyvure.care.dates import PAST_GRACE_DAYS
    from lyvure.db.repository import init_schema

    harness_environment()
    paid = opts.judge != "oracle"
    judge_model = JUDGE_ARMS[opts.judge].model if paid else None
    settings = _settings(judge_model=judge_model, plan=opts.plan)
    restore = None
    if paid:
        if not require_opt_in():
            raise SystemExit(2)
        ledger = open_ledger(opts.ledger)
        restore = install(
            ledger,
            bucket=opts.bucket,
            label=f"detect-{opts.label}",
            arms=[JUDGE_ARMS[opts.judge]],
            records={},
        )

    model = TextEmbedding(settings.embedding_model)
    conn = await aiosqlite.connect(":memory:")
    await init_schema(conn)
    replay = Replay(conn, model)
    kwargs: dict[str, Any] = {}
    if not paid:
        kwargs["judge"] = _oracle_judge(replay)
    tally = Tally()
    judge_calls = 0
    per_scan: list[dict[str, Any]] = []
    started = time.monotonic()
    try:
        for scan_day, arrival in _schedule():
            if arrival is not None:
                await replay.add_day(arrival)
            report, gate = await _scan_day(replay, scan_day, settings, opts.plan, tally, **kwargs)
            judge_calls += report.judge_calls
            if not report.judge_calls and not report.suggestions_made:
                continue
            per_scan.append(
                {
                    "day": scan_day.isoformat(),
                    "tier": gate.plan_for(GUILD).tier.value,
                    "outcome": report.outcome.value,
                    "judge_calls": report.judge_calls,
                    "pairs_waiting": report.pairs_waiting,
                    "made": {kind.value: n for kind, n in report.suggestions_made.items()},
                    "failure": report.failure_kind,
                }
            )
    finally:
        if restore is not None:
            restore()
    active = {
        replay.key_of(row[0])
        for row in await (
            await conn.execute(
                "SELECT id FROM facts WHERE guild_id = ? AND status = 'active'", (GUILD,)
            )
        ).fetchall()
    }
    before = _before_column(replay.vectors, settings, plan=opts.plan)
    await conn.close()
    result = {
        "mode": "detect",
        "judge": opts.judge,
        "plan": opts.plan,
        "facts": len(TIMELINE),
        "problems": len(PROBLEMS),
        "problems_found": len(tally.found),
        "problems_found_on": {f"{o}->{n}": d for (o, n), d in tally.found.items()},
        "problems_missed": [f"{o}->{n}" for (o, n) in PROBLEMS if (o, n) not in tally.found],
        "past_found": tally.past_found,
        "past_missed_by_feb21": sorted(
            key
            for key, day in _EVENT_DAY.items()
            if day + timedelta(days=PAST_GRACE_DAYS) < date(2027, 2, 21)
            and key in active
            and key not in tally.past_found
        ),
        "either_pairs": tally.either,
        "wrong_suggestions": tally.wrong,
        "judge_calls": judge_calls,
        "moderator_presses": tally.presses,
        "still_active": sorted(active),
        "per_scan": per_scan,
        "before": before,
        "seconds": round(time.monotonic() - started, 1),
        "ceiling_hit": bool(CEILING_HITS),
    }
    return result


def _before_column(
    vectors: dict[str, np.ndarray], settings: Settings, *, plan: str
) -> dict[str, Any]:
    """Replay what extraction did until Stufe 6h, from the same vectors.

    Each new fact was compared with its single best active match; at or above
    0.53 that one pair was judged (within the daily cap) and shown as a hint.
    Confirming the candidate left both facts active; retiring the older one
    took /lyvure-supersede with both IDs.
    """
    from lyvure.care.scan import judge_daily_cap

    order = sorted(TIMELINE, key=lambda fact: fact.day)
    seen: list[str] = []
    hinted: list[str] = []
    judged_per_day: Counter[int] = Counter()
    caps = {
        day: judge_daily_cap(_gate(settings, plan, now=written_at(day)), GUILD, settings)
        for day in {fact.day for fact in order}
    }
    for fact in order:
        vector = vectors[fact.key]
        best_key, best = None, -1.0
        for other in seen:
            other_vector = vectors[other]
            score = float(
                np.dot(vector, other_vector)
                / ((np.linalg.norm(vector) * np.linalg.norm(other_vector)) or 1.0)
            )
            if score > best:
                best_key, best = other, score
        judged = best_key is not None and best >= _OLD_DEDUP_THRESHOLD
        if judged and judged_per_day[fact.day] < caps[fact.day]:
            judged_per_day[fact.day] += 1
            hinted.append(f"{best_key}->{fact.key}")
        seen.append(fact.key)
    problem_names = {f"{older}->{newer}" for older, newer, _ in TIMELINE_PROBLEMS}
    return {
        "hints_on_problem_pairs": sorted(problem_names & set(hinted)),
        "hints_total": len(hinted),
        "retired_without_typing_ids": 0,
        "past_dates_found": 0,
        "compared_already_active_pairs": 0,
    }


async def run_retrieval(opts: argparse.Namespace) -> dict[str, Any]:
    """List the facts the two answering paths see for the game-night question."""
    from lyvure.config import Settings
    from lyvure.db.repository import init_schema
    from lyvure.embeddings import SYNTHESIS_FACT_LIMIT, find_similar_facts
    from lyvure.retrieval.hybrid import HybridRetrievalConfig, retrieve_for_question

    del opts
    settings = Settings(_env_file=None, discord_token="harness")  # type: ignore[call-arg]
    model = TextEmbedding(settings.embedding_model)
    rows: dict[str, Any] = {"mode": "retrieval", "question_day": "2027-01-13"}
    for phase in ("before", "after"):
        conn = await aiosqlite.connect(":memory:")
        await init_schema(conn)
        replay = Replay(conn, model)
        await _prepare_question(replay, with_review=phase == "after")
        similar = await find_similar_facts(
            conn, model, guild_id=GUILD, query=GAME_NIGHT_QUESTION, top_k=1_000_000
        )
        stage2 = [
            (replay.key_of(fact.id), round(score, 3))
            for fact, score in similar
            if score >= settings.proactive_similarity_threshold
        ][:SYNTHESIS_FACT_LIMIT]
        retrieved = await retrieve_for_question(
            similar,
            question=GAME_NIGHT_QUESTION,
            guild_id=GUILD,
            config=HybridRetrievalConfig.from_settings(settings, fact_limit=SYNTHESIS_FACT_LIMIT),
        )
        rows[phase] = {
            "proactive_stage2": stage2,
            "ask_selected": [replay.key_of(item.fact.id) for item in retrieved.selected],
        }
        await conn.close()
    return rows


async def _prepare_question(replay: Replay, *, with_review: bool) -> None:
    """Replay the same arrivals and only the reviews before the question.

    Giving a whole history to a single scan would leave earlier daily Pro
    allowances unused and measure queue order instead of the correction.
    """
    settings = _settings(judge_model=None, plan="pro")
    tally = Tally()
    judge = _oracle_judge(replay)
    for scan_day, arrival in _schedule():
        if scan_day >= _EVALUATION_DAYS[0]:
            break
        if arrival is not None:
            await replay.add_day(arrival)
        if with_review:
            await _scan_day(replay, scan_day, settings, "pro", tally, judge=judge)
    if tally.wrong:
        raise SystemExit(f"the oracle scan made wrong suggestions: {tally.wrong}")


async def run_answer(opts: argparse.Namespace) -> dict[str, Any]:
    """Ask the game-night question through proactive relief, before and after (paid)."""
    from discord_fakes import FakeAuthor, FakeGuild, FakeMessage
    from game_night_acceptance import (
        _CAPTURES,
        ARMS,
        Capture,
        build_settings,
        capture_answers,
    )
    from knowledge_care_paid import BUCKET_CEILINGS, TOTAL_CEILING, runtime_prices
    from llm_metering import CURRENT_TAG, CallRecord, Ledger, install_metering
    from lyvure.db.proactive_channel_config import set_channel_enabled
    from lyvure.db.proactive_signals import get_recent_signals
    from lyvure.db.repository import init_schema
    from lyvure.proactive.gate import ProactiveGateConfig
    from lyvure.proactive.grace import GraceRegistry
    from lyvure.proactive.listener import handle_message
    from lyvure.proactive.question_detector import QuestionDetector

    if not require_opt_in():
        raise SystemExit(2)
    arm = dict(ARMS["prod"])
    settings = build_settings(arm, configured=True)
    models = sorted({value for key, value in arm.items() if key.endswith("_MODEL")})
    ledger = Ledger(opts.ledger, BUCKET_CEILINGS, TOTAL_CEILING)
    records: dict[str, CallRecord] = {}
    restore = install_metering(
        ledger,
        bucket=opts.bucket,
        label=f"answer-{opts.label}",
        records=records,
        prices=runtime_prices(models),
    )
    model = TextEmbedding(settings.embedding_model)
    detector = await QuestionDetector.create(model)
    question_time = written_at(9)
    plan_gate = _gate(_settings(judge_model=None, plan="pro"), "pro", now=question_time)
    out: dict[str, Any] = {"mode": "answer", "arm": arm, "runs": []}
    try:
        with capture_answers():
            for phase in ("before", "after"):
                for run_index in range(1, opts.runs + 1):
                    conn = await aiosqlite.connect(":memory:")
                    await init_schema(conn)
                    replay = Replay(conn, model)
                    await _prepare_question(replay, with_review=phase == "after")
                    guild = FakeGuild(GUILD, "de")
                    channel = guild.add_channel(7_000 + run_index, "brettspiele")
                    await set_channel_enabled(
                        conn, guild_id=GUILD, channel_id=channel.id, enabled=True, updated_by_id=1
                    )
                    message_id = message_id_at(question_time, 4_000 + run_index)
                    message = FakeMessage(
                        id=message_id,
                        content=GAME_NIGHT_QUESTION,
                        author=FakeAuthor(900_000_000_000_000_001),
                        channel=channel,
                        guild=guild,
                        created_at=question_time,
                    )
                    tag = f"answer:{opts.label}:{phase}:run{run_index}"
                    token = CURRENT_TAG.set(tag)
                    try:
                        await handle_message(
                            message,  # type: ignore[arg-type]
                            db=conn,
                            detector=detector,
                            model=model,
                            config=ProactiveGateConfig.from_settings(settings),
                            settings=settings,
                            grace_registry=GraceRegistry(),
                            plan_gate=plan_gate,
                        )
                    finally:
                        CURRENT_TAG.reset(token)
                    signals = await get_recent_signals(conn, guild_id=GUILD, limit=10)
                    signal = next(row for row in signals if row.message_id == message_id)
                    capture = _CAPTURES.pop(tag, Capture())
                    text = "\n".join(sent.visible_text() for sent in channel.sent)
                    answer = capture.answer
                    cited = (
                        [replay.key_of(i) for i in getattr(answer, "used_fact_ids", [])]
                        if answer is not None
                        else []
                    )
                    relations = (
                        [
                            [rel.kind.value, [replay.key_of(i) for i in rel.fact_ids]]
                            for rel in getattr(answer, "relations", [])
                        ]
                        if answer is not None
                        else []
                    )
                    usd = sum(
                        (records[name].usd or 0.0) for name in records if name.startswith(tag)
                    )
                    out["runs"].append(
                        {
                            "phase": phase,
                            "run": run_index,
                            "verdict": signal.verdict.value,
                            "outcome": (
                                signal.synthesis_outcome.value if signal.synthesis_outcome else None
                            ),
                            "failure": signal.call_failure_kind,
                            "check": capture.check,
                            "posted": bool(channel.sent),
                            "names_the_16th": GAME_NIGHT_ANSWER_DAY in text,
                            "names_the_15th_as_on": "15. Januar" in text and "fällt" not in text,
                            "cited": cited,
                            "relations": relations,
                            "text": text,
                            "usd": round(usd, 6),
                        }
                    )
                    print(json.dumps(out["runs"][-1], ensure_ascii=False)[:400], flush=True)
                    await conn.close()
    finally:
        restore()
    return out


async def run_cost(opts: argparse.Namespace) -> dict[str, Any]:
    """Count judge candidates on invented servers and price them from this run's ledger."""
    from ask_retrieval_eval.scale_corpus import build_scale_corpus
    from lyvure.care.dates import is_past_event
    from lyvure.care.pairs import CareFact, choose_pairs
    from lyvure.config import Settings

    settings = Settings(_env_file=None, discord_token="harness")  # type: ignore[call-arg]
    model = TextEmbedding(settings.embedding_model)
    per_call = _measured_judge_cost(opts.ledger)
    rows: dict[str, Any] = {"mode": "cost", "usd_per_judge_call": per_call, "sizes": []}
    written = datetime(2027, 1, 4, tzinfo=UTC)
    for size in opts.sizes:
        corpus = build_scale_corpus(size)
        texts = [fact.content for fact in corpus.facts]
        started = time.monotonic()
        vectors = list(model.embed(texts))
        embed_seconds = time.monotonic() - started
        facts = [
            CareFact(fact_id=fact.fact_id, content=fact.content, vector=np.asarray(vector))
            for fact, vector in zip(corpus.facts, vectors, strict=True)
        ]
        started = time.monotonic()
        choice = choose_pairs(
            facts,
            pair_similarity=settings.care_pair_similarity,
            subject_overlap=settings.care_subject_overlap,
            subject_similarity_floor=settings.care_subject_similarity_floor,
            neighbours_per_fact=settings.care_neighbours_per_fact,
        )
        pair_seconds = time.monotonic() - started
        past = sum(
            1 for text in texts if is_past_event(text, written_at=written, today=date(2027, 6, 1))
        )
        candidates = len(choice.candidates)
        rows["sizes"].append(
            {
                "facts": size,
                "candidates": candidates,
                "candidates_per_1000_facts": round(candidates * 1000 / size),
                "duplicates": len(choice.duplicates),
                "past_after_5_months": past,
                "one_time_usd": round(candidates * per_call, 3),
                "usd_per_1000_facts": round(candidates * per_call * 1000 / size, 3),
                "days_at_cap": {
                    "care_daily_judgements_20": -(-candidates // settings.care_daily_judgements),
                    "free_2": -(-candidates // 2),
                    "pro_3": -(-candidates // 3),
                    "pro_plus_8": -(-candidates // 8),
                },
                "pair_choice_seconds": round(pair_seconds, 2),
                "embed_seconds": round(embed_seconds, 1),
            }
        )
        print(json.dumps(rows["sizes"][-1]), flush=True)
    return rows


def _measured_judge_cost(ledger_path: Path) -> float:
    """Return the mean provider-reported cost of one shipped-judge call in the ledger."""
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    entry = data["by_model"].get(JUDGE_ARMS["haiku"].model)
    if not entry or not entry.get("calls"):
        raise SystemExit("the ledger holds no judge call to price from")
    return float(entry["usd"]) / int(entry["calls"])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    detect = sub.add_parser("detect")
    detect.add_argument("--judge", choices=["oracle", *sorted(JUDGE_ARMS)], default="oracle")
    detect.add_argument("--plan", choices=_PLANS, default="pro")
    sub.add_parser("retrieval")
    answer = sub.add_parser("answer")
    answer.add_argument("--runs", type=int, default=3)
    cost = sub.add_parser("cost")
    cost.add_argument("--sizes", type=int, nargs="+", default=[300, 1000, 2000])
    for each in (detect, answer, cost):
        each.add_argument("--ledger", type=Path, default=Path("reports/p6h-ledger.json"))
    for each in (detect, answer):
        each.add_argument("--bucket", default="timeline")
        each.add_argument("--label", default="run")
    for each in (detect, answer, cost, sub.choices["retrieval"]):
        each.add_argument("--out-dir", type=Path, default=Path("reports/p6h"))
    return parser.parse_args()


def main() -> int:
    """Run one mode and write its JSON result; see the module docstring."""
    opts = _parse_args()
    harness_environment()
    runner = {
        "detect": run_detect,
        "retrieval": run_retrieval,
        "answer": run_answer,
        "cost": run_cost,
    }[opts.mode]
    try:
        result = asyncio.run(runner(opts))
    except Exception:
        # A scratch connection left open keeps aiosqlite's thread alive; exit
        # instead of hanging on it.
        traceback.print_exc()
        os._exit(1)
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = getattr(opts, "label", "run")
    if opts.mode == "detect":
        suffix = f"{opts.judge}-{opts.plan}-{suffix}"
    path = opts.out_dir / f"acceptance-{opts.mode}-{suffix}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), "utf-8")
    summary = {
        key: value for key, value in result.items() if key not in ("per_scan", "runs", "sizes")
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print(f"written: {path}")
    return 3 if CEILING_HITS else 0


if __name__ == "__main__":
    raise SystemExit(main())
