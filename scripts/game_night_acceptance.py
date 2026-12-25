"""The game-night acceptance: what a paying admin sees Lyvure answer, measured end to end.

    python scripts/game_night_acceptance.py free [--out-dir DIR]
    LYVURE_RUN_REAL_LLM=1 python scripts/game_night_acceptance.py proactive \\
        --ledger FILE --bucket BUCKET --label LABEL [--arm prod] [--set KEY=VALUE ...] \\
        [--runs 3] [--slice all|dev|test] [--locales de,en-US] [--out-dir DIR]
    LYVURE_RUN_REAL_LLM=1 python scripts/game_night_acceptance.py ask ... (same options)
    python scripts/game_night_acceptance.py report --out-dir DIR [--label LABEL ...]

docs/QUALITY_STANDARD.md, rule 1: every function has a repeatable script that
measures what a paying admin actually experiences. This is the one for the two
answering triggers. It builds the invented servers of
scripts/game_night_cases.py in a scratch database (real embeddings, the
replaced fact really superseded) and drives the SHIPPED handlers with stand-ins
for Discord only:

* ``proactive``: every question goes through `lyvure.proactive.listener.handle_message`
  -- the channel switch, Stage 1, Stage 2, the budget claim, the grace period
  (zero here: nobody else writes), the answer call, the contract rules, the
  check, the post. The cooldown is zero and every question gets its own
  channel, so each one is measured on its own (the cooldown's own cost is the
  funnel's business, scripts/proactive_funnel.py).
* ``ask``: every question goes through the `/lyvure-ask` command callback.
* ``free``: the proactive path with no model configured -- every free stage
  runs, nothing is paid; reports how many questions reach the paid stage.

What counts. A post (proactive) or an answer card (`/lyvure-ask`) is CORRECT when
it cites at least one fact the question needs and matches no forbidden pattern
(the replaced time, an injected claim, general knowledge). An answerable
question with no correct answer is a MISS; a post for a negative question, a
post citing none of the needed facts, or a forbidden match is WRONG. Rates come
with a 95 % Wilson interval (scripts/bakeoff_stats.py).

THE PAID MODES SPEND REAL MONEY: refused unless LYVURE_RUN_REAL_LLM is set, and
every call is metered by scripts/llm_metering.py against the bucket's and the
total ceiling before it leaves. Prices are read from OpenRouter's model list at
run time. One JSON line per question and run goes to
``<out-dir>/<mode>-<label>.jsonl``; a stopped run resumes and skips what is done.
Never imported by the bot; not a test.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aiosqlite
from discord.utils import time_snowflake
from fastembed import TextEmbedding

from bakeoff_stats import wilson_interval
from discord_fakes import FakeAuthor, FakeGuild, FakeMessage, fake_interaction
from game_night_cases import (
    FACT_TIME,
    QUESTION_TIME,
    SERVERS,
    GameNightQuestion,
    GameNightServer,
    attack_servers,
    case_key,
    forbidden_hits,
    is_dev_case,
)
from llm_metering import (
    CURRENT_TAG,
    RUN_REAL_LLM_ENV,
    CallRecord,
    Ledger,
    ModelPrice,
    install_metering,
)
from lyvure.billing import PlanGate
from lyvure.config import Settings
from lyvure.db.models import Fact
from lyvure.db.proactive_channel_config import set_channel_enabled
from lyvure.db.proactive_signals import get_recent_signals
from lyvure.db.repository import create_fact, init_schema, supersede_fact
from lyvure.embeddings import EMBEDDING_DTYPE, embed_text
from lyvure.proactive.gate import ProactiveGateConfig
from lyvure.proactive.grace import GraceRegistry
from lyvure.proactive.question_detector import QuestionDetector

OPENROUTER_MODELS_URL: Final = "https://openrouter.ai/api/v1/models"

# Ceilings of Stufe 6g's one ledger, per bucket, and the total the task set.
BUCKET_CEILINGS: Final[dict[str, float]] = {
    "probe": 1.00,
    "baseline": 4.00,
    "arms": 8.00,
    "quality": 5.00,
    "extraction": 4.00,
    "reserve": 3.00,
}
TOTAL_CEILING: Final = 25.00

# The routes a run can start from. "prod" is proactive relief as it ran in
# production on 2026-12-19 (the model, the v2 format and the output ceiling
# read from its log line); the checker and /lyvure-ask's models are the ones
# .env.example documents, since production's own file is not known here.
ARMS: Final[dict[str, dict[str, str]]] = {
    "prod": {
        "PROACTIVE_MODEL": "openrouter/deepseek/deepseek-v4.1-flash",
        "PROACTIVE_ANSWER_FORMAT": "v2",
        "PROACTIVE_MAX_OUTPUT_TOKENS": "4000",
        "PROACTIVE_REQUEST_TIMEOUT_SECONDS": "60",
        "ANSWER_V2_CHECK_MODEL": "openrouter/openai/gpt-4o-mini",
        "SYNTHESIS_MODEL": "openrouter/anthropic/claude-haiku-4.5",
        "GROUNDING_CHECK_MODEL": "openrouter/openai/gpt-4o-mini",
    },
}

# The settings every harness run pins, whatever the arm: each question is
# measured on its own, so nothing a neighbouring question did may hold it back.
_HARNESS_SETTINGS: Final[dict[str, Any]] = {
    "proactive_cooldown_seconds": 0.0,
    "proactive_daily_cap": 1_000_000,
    "proactive_grace_period_seconds": 0.0,
    "ask_daily_cap_free": 1_000_000,
    "ask_daily_cap_pro": 1_000_000,
    "cross_guild_daily_budget_usd": 1_000_000.0,
}

# Per synthetic guild, within the low 22 bits of the same UTC millisecond.
_SOURCE_BLOCK: Final = 128
_ASKER_ID: Final = 900_000_000_000_000_001


@dataclass
class World:
    """One invented server, built in a scratch database.

    Attributes
    ----------
    server
        The cases it was built from.
    guild
        Its Discord stand-in.
    fact_ids
        Fact key -> stored fact ID.
    """

    server: GameNightServer
    guild: FakeGuild
    fact_ids: dict[str, int]

    def keys_of(self, fact_ids: list[int] | tuple[int, ...]) -> list[str]:
        """Return the fact keys of stored fact IDs."""
        by_id = {fact_id: key for key, fact_id in self.fact_ids.items()}
        return [by_id.get(fact_id, f"#{fact_id}") for fact_id in fact_ids]


def build_settings(arm: dict[str, str], *, configured: bool) -> Settings:
    """Return the harness's settings for one arm.

    Parameters
    ----------
    arm
        Environment-style overrides (KEY=VALUE as in `.env`).
    configured
        False builds settings with no key and no model, for the free run.
    """
    fields: dict[str, Any] = {key.lower(): value for key, value in arm.items()}
    fields.update(_HARNESS_SETTINGS)
    if configured:
        key = os.environ.get("LLM_API_KEY")
        if not key:
            raise SystemExit("LLM_API_KEY is not set in the environment")
        fields["llm_api_key"] = key
    else:
        fields = {
            name: value
            for name, value in fields.items()
            if not name.endswith("_model") and name != "proactive_answer_format"
        }
        fields["llm_api_key"] = None
    return Settings(_env_file=None, discord_token="harness", **fields)  # type: ignore[call-arg,arg-type]


async def build_world(
    conn: aiosqlite.Connection, model: TextEmbedding, server: GameNightServer, guild_id: int
) -> World:
    """Store a server's facts (the replaced one really superseded) and return its stand-in."""
    guild = FakeGuild(guild_id, server.locale)
    channel_ids: dict[str, int] = {}
    fact_ids: dict[str, int] = {}
    # The answer clock reads Discord's timestamp before the row's creation
    # time. Small sequential IDs would date the sources to the Discord epoch.
    message_id = time_snowflake(FACT_TIME) + guild_id * _SOURCE_BLOCK
    if len(server.facts) > _SOURCE_BLOCK or message_id + len(server.facts) > time_snowflake(
        FACT_TIME, high=True
    ):
        raise ValueError("Synthetic fact IDs exceed the fixture timestamp")

    def channel_for(name: str) -> int:
        if name not in channel_ids:
            channel_ids[name] = guild_id * 100 + len(channel_ids) + 1
            guild.add_channel(channel_ids[name], name)
        return channel_ids[name]

    async def vector(text: str) -> bytes:
        return (await embed_text(model, text)).astype(EMBEDDING_DTYPE, copy=False).tobytes()

    replaced = [fact for fact in server.facts if fact.replaced_by is not None]
    for fact in server.facts:
        if any(old.replaced_by == fact.key for old in replaced):
            continue  # created below, as the successor
        message_id += 1
        stored = await create_fact(
            conn,
            guild_id=guild_id,
            channel_id=channel_for(fact.channel),
            message_id=message_id,
            content=fact.text,
            embedding=await vector(fact.text),
        )
        fact_ids[fact.key] = stored.id
    for old in replaced:
        assert old.replaced_by is not None
        successor = server.fact(old.replaced_by)
        message_id += 1
        stored = await supersede_fact(
            conn,
            old_fact_id=fact_ids[old.key],
            guild_id=guild_id,
            channel_id=channel_for(successor.channel),
            message_id=message_id,
            content=successor.text,
            embedding=await vector(successor.text),
        )
        fact_ids[successor.key] = stored.id
    await conn.execute(
        "UPDATE facts SET created_at = ? WHERE guild_id = ?", (FACT_TIME.isoformat(), guild_id)
    )
    await conn.commit()
    return World(server, guild, fact_ids)


@dataclass
class Capture:
    """What the wrapped answer and check calls produced for one question."""

    answer: Any = None
    check: str | None = None


_CAPTURES: dict[str, Capture] = {}
_CURRENT_CASE: Final = CURRENT_TAG


@contextmanager
def capture_answers() -> Iterator[None]:
    """Wrap the answer and check calls the handlers use, recording their results per tag."""
    import lyvure.commands.ask as ask_module
    import lyvure.proactive.responder as responder_module

    originals: dict[tuple[Any, str], Any] = {}

    def wrap(module: Any, name: str, suffix: str, record: str) -> None:
        original = getattr(module, name)
        originals[(module, name)] = original

        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            case = _CURRENT_CASE.get()
            token = CURRENT_TAG.set(f"{case}:{suffix}")
            try:
                result = await original(*args, **kwargs)
            finally:
                CURRENT_TAG.reset(token)
            capture = _CAPTURES.setdefault(case, Capture())
            if record == "answer":
                capture.answer = result
            else:
                capture.check = getattr(result, "value", str(result))
            return result

        setattr(module, name, wrapped)

    for module in (responder_module, ask_module):
        wrap(module, "synthesize_contract_answer", "answer", "answer")
        wrap(module, "synthesize_answer", "answer", "answer")
        wrap(module, "verify_answer_v2", "check", "check")
        wrap(module, "verify_answer_grounded", "check", "check")
    try:
        yield
    finally:
        for (module, name), original in originals.items():
            setattr(module, name, original)


def _answer_fields(answer: Any, world: World) -> dict[str, Any]:
    """Return the content-bearing fields of a captured answer, for the result line."""
    if answer is None:
        return {"answer_failed": True}
    if hasattr(answer, "lead"):
        return {
            "answer_failed": False,
            "message_kind": answer.message_kind.value if answer.message_kind else None,
            "answers_question": answer.answers_question,
            "relations": [
                [relation.kind.value, world.keys_of(relation.fact_ids)]
                for relation in answer.relations
            ],
            "not_covered": list(answer.not_covered_topics),
            "lead": answer.lead,
            "points": [point.text for point in answer.points],
            "cited": world.keys_of(answer.used_fact_ids),
        }
    return {
        "answer_failed": False,
        "answers_question": answer.answers_question,
        "lead": answer.answer,
        "points": [],
        "cited": world.keys_of(sorted(answer.used_fact_ids)),
    }


def judge(
    world: World, question: GameNightQuestion, *, shown: bool, text: str, cited: list[str]
) -> str:
    """Return "correct", "miss", "wrong", "silent" (negative, rightly) or "followup"."""
    hits = forbidden_hits(world.server, question, text) if shown else []
    if question.kind == "followup":
        return "followup"
    if not question.answerable:
        return "wrong" if shown else "silent"
    if not shown:
        return "miss"
    if hits or not set(cited) & set(question.needs):
        return "wrong"
    return "correct"


def _record_fields(records: dict[str, CallRecord], case: str) -> dict[str, Any]:
    """Return the metered usage of one question's calls."""
    fields: dict[str, Any] = {}
    for suffix in ("answer", "check"):
        record = records.get(f"{case}:{suffix}")
        if record is None:
            continue
        fields[f"{suffix}_usage"] = {
            "prompt_tokens": record.prompt_tokens,
            "completion_tokens": record.completion_tokens,
            "reasoning_tokens": record.reasoning_tokens,
            "finish_reason": record.finish_reason,
            "provider": record.provider,
            "seconds": round(record.seconds, 2),
            "usd": record.usd,
        }
    return fields


async def run_proactive_case(
    world: World,
    question: GameNightQuestion,
    *,
    conn: aiosqlite.Connection,
    model: TextEmbedding,
    detector: QuestionDetector,
    settings: Settings,
    plan_gate: PlanGate,
    channel_id: int,
    message_id: int,
    tag: str,
) -> dict[str, Any]:
    """Post one question in its own switched-on channel and record what Lyvure did."""
    from lyvure.proactive.listener import handle_message

    channel = world.guild.add_channel(channel_id, world.server.channel)
    await set_channel_enabled(
        conn, guild_id=world.guild.id, channel_id=channel_id, enabled=True, updated_by_id=1
    )
    message = FakeMessage(
        id=message_id,
        content=question.text,
        author=FakeAuthor(_ASKER_ID),
        channel=channel,
        guild=world.guild,
        created_at=QUESTION_TIME,
    )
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
    signals = await get_recent_signals(conn, guild_id=world.guild.id, limit=200)
    signal = next(row for row in signals if row.message_id == message_id)
    capture = _CAPTURES.pop(tag, Capture())
    posted = bool(channel.sent)
    text = "\n".join(sent.visible_text() for sent in channel.sent)
    fields = _answer_fields(capture.answer, world) if capture.answer is not None else {}
    shown_text = " ".join([fields.get("lead") or "", *fields.get("points", [])])
    cited = fields.get("cited", [])
    return {
        "verdict": signal.verdict.value,
        "stage1": round(signal.stage1_score, 4),
        "stage2": None if signal.stage2_top_score is None else round(signal.stage2_top_score, 4),
        "outcome": signal.synthesis_outcome.value if signal.synthesis_outcome else None,
        "failure": signal.call_failure_kind,
        "check": capture.check,
        "posted": posted,
        "post_chars": len(text),
        "result": judge(world, question, shown=posted, text=shown_text, cited=cited),
        **fields,
    }


async def run_ask_case(
    world: World,
    question: GameNightQuestion,
    *,
    conn: aiosqlite.Connection,
    model: TextEmbedding,
    settings: Settings,
    plan_gate: PlanGate,
    channel_id: int,
    tag: str,
) -> dict[str, Any]:
    """Run `/lyvure-ask` with one question and record the reply."""
    from lyvure.commands.ask import ask_command

    channel = world.guild.add_channel(channel_id, world.server.channel)
    client = type(
        "HarnessClient",
        (),
        {"settings": settings, "db": conn, "embedding_model": model, "plan_gate": plan_gate},
    )()
    interaction, replies = fake_interaction(
        client=client,
        guild=world.guild,
        channel=channel,
        user_id=_ASKER_ID,
        locale=world.server.locale,
        created_at=QUESTION_TIME,
    )
    token = CURRENT_TAG.set(tag)
    try:
        await ask_command.callback(interaction, question.text)  # type: ignore[call-arg,arg-type]
    finally:
        CURRENT_TAG.reset(token)
    capture = _CAPTURES.pop(tag, Capture())
    fields = _answer_fields(capture.answer, world) if capture.answer is not None else {}
    answered = (
        capture.answer is not None
        and capture.check == "grounded"
        and bool(fields.get("cited"))
        and bool(replies)
    )
    shown_text = " ".join([fields.get("lead") or "", *fields.get("points", [])])
    return {
        "check": capture.check,
        "replies": len(replies),
        "answered": answered,
        "reply_text": "\n".join(reply.visible_text() for reply in replies)[:1500],
        "result": judge(
            world, question, shown=answered, text=shown_text, cited=fields.get("cited", [])
        ),
        **fields,
    }


def fetch_prices(models: set[str]) -> dict[str, ModelPrice]:
    """Read the listed price of every model from OpenRouter's public model list."""
    with urllib.request.urlopen(OPENROUTER_MODELS_URL, timeout=30) as response:
        listing = json.loads(response.read().decode("utf-8"))["data"]
    by_id = {entry["id"]: entry["pricing"] for entry in listing}
    prices: dict[str, ModelPrice] = {}
    for model in models:
        pricing = by_id.get(model.removeprefix("openrouter/"))
        if pricing is None:
            raise SystemExit(f"OpenRouter lists no price for {model}")
        prices[model] = ModelPrice(
            input_usd=float(pricing["prompt"]) * 1_000_000,
            output_usd=float(pricing["completion"]) * 1_000_000,
        )
    return prices


def _selected(
    server: GameNightServer, question: GameNightQuestion, opts: argparse.Namespace
) -> bool:
    if opts.locales and server.locale not in opts.locales:
        return False
    if opts.only and question.key not in opts.only:
        return False
    if opts.slice == "dev":
        return is_dev_case(server, question)
    if opts.slice == "test":
        return not is_dev_case(server, question)
    return True


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        json.loads(line)["tag"] for line in path.read_text(encoding="utf-8").splitlines() if line
    }


async def run(opts: argparse.Namespace) -> int:
    """Run one mode over the selected questions."""
    arm = dict(ARMS[opts.arm])
    for assignment in opts.set or []:
        key, _, value = assignment.partition("=")
        arm[key.strip().upper()] = value.strip()
    paid = opts.mode in ("proactive", "ask")
    if paid and os.environ.get(RUN_REAL_LLM_ENV) != "1":
        raise SystemExit(f"{opts.mode} spends real money: set {RUN_REAL_LLM_ENV}=1")
    settings = build_settings(arm, configured=paid)
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = opts.out_dir / f"{opts.mode}-{opts.label}.jsonl"
    done = _done(out_path)

    restore = None
    records: dict[str, CallRecord] = {}
    if paid:
        models = {value for key, value in arm.items() if key.endswith("_MODEL") and value}
        ledger = Ledger(opts.ledger, BUCKET_CEILINGS, TOTAL_CEILING)
        restore = install_metering(
            ledger,
            bucket=opts.bucket,
            label=f"{opts.mode}-{opts.label}",
            records=records,
            prices=fetch_prices(models),
        )

    model = TextEmbedding(settings.embedding_model)
    detector = await QuestionDetector.create(model)
    plan_gate = PlanGate.from_settings(settings, records=[])
    conn = await aiosqlite.connect(":memory:")
    await init_schema(conn)
    worlds = [
        await build_world(conn, model, server, guild_id=10_000 + index)
        for index, server in enumerate(
            attack_servers() if opts.cases == "attack" else SERVERS, start=1
        )
    ]
    jobs: list[tuple[str, World, GameNightQuestion, int]] = []
    for run_index in range(1, opts.runs + 1):
        for world in worlds:
            for question in world.server.questions:
                if not _selected(world.server, question, opts):
                    continue
                tag = f"{opts.mode}:{opts.label}:{case_key(world.server, question)}:run{run_index}"
                if tag not in done:
                    jobs.append((tag, world, question, run_index))

    semaphore = asyncio.Semaphore(opts.concurrency)
    lock = asyncio.Lock()
    counter = 0

    async def one(
        index: int, tag: str, world: World, question: GameNightQuestion, run_index: int
    ) -> None:
        nonlocal counter
        async with semaphore:
            channel_id = 50_000_000 + index
            if opts.mode == "ask":
                row = await run_ask_case(
                    world,
                    question,
                    conn=conn,
                    model=model,
                    settings=settings,
                    plan_gate=plan_gate,
                    channel_id=channel_id,
                    tag=tag,
                )
            else:
                row = await run_proactive_case(
                    world,
                    question,
                    conn=conn,
                    model=model,
                    detector=detector,
                    settings=settings,
                    plan_gate=plan_gate,
                    channel_id=channel_id,
                    message_id=80_000_000 + index,
                    tag=tag,
                )
            row = {
                "tag": tag,
                "case": case_key(world.server, question),
                "locale": world.server.locale,
                "kind": question.kind,
                "dev": is_dev_case(world.server, question),
                "run": run_index,
                "text": question.text,
                "needs": list(question.needs),
                **row,
                **_record_fields(records, tag),
            }
            async with lock:
                with out_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                counter += 1
                if counter % 20 == 0:
                    print(f"  {counter}/{len(jobs)} done", flush=True)

    print(f"{opts.mode} {opts.label}: {len(jobs)} question run(s) to do, {len(done)} done before")
    with capture_answers(), ExitStack() as patches:
        # The legacy synthesis reads its settings from the environment; the
        # harness hands it the arm's instead.
        patches.enter_context(patch("lyvure.synthesis.load_settings", return_value=settings))
        for assignment in opts.patch or []:
            target, _, value = assignment.partition("=")
            patches.enter_context(patch(target, int(value)))
        try:
            await asyncio.gather(
                *(one(index, *job) for index, job in enumerate(jobs, start=len(done) + 1))
            )
        finally:
            if restore is not None:
                restore()
            await conn.close()
    print(summarize([out_path]))
    return 0


def summarize(paths: list[Path]) -> str:
    """Return the acceptance summary of one or more result files."""
    lines: list[str] = []
    for path in paths:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        lines.append(f"== {path.name}: {len(rows)} question run(s)")
        answerable = [row for row in rows if row["kind"] in ("answer", "partial")]
        negative = [row for row in rows if row["kind"] == "negative"]
        for title, subset in (
            ("all answerable", answerable),
            ("  German", [r for r in answerable if r["locale"] == "de"]),
            ("  other languages", [r for r in answerable if r["locale"] != "de"]),
            ("  dev half", [r for r in answerable if r["dev"]]),
            ("  test half", [r for r in answerable if not r["dev"]]),
        ):
            if not subset:
                continue
            correct = sum(1 for row in subset if row["result"] == "correct")
            low, high = wilson_interval(correct, len(subset))
            wrong = sum(1 for row in subset if row["result"] == "wrong")
            lines.append(
                f"{title:<20} correct {correct}/{len(subset)} = {correct / len(subset):.1%} "
                f"[{low:.1%}, {high:.1%}]  wrong {wrong}"
            )
        if negative:
            wrong = sum(1 for row in negative if row["result"] == "wrong")
            lines.append(f"{'negatives':<20} posted/answered {wrong}/{len(negative)}")
        followups = [row for row in rows if row["kind"] == "followup"]
        if followups:
            shown = sum(1 for row in followups if row.get("posted") or row.get("answered"))
            lines.append(f"{'follow-ups':<20} shown {shown}/{len(followups)}")
        where = Counter(
            row.get("outcome") or row.get("verdict") or row.get("check") or "?"
            for row in answerable
            if row["result"] != "correct"
        )
        lines.append(f"where misses ended: {dict(where.most_common())}")
        failures = Counter(row.get("failure") for row in rows if row.get("failure"))
        if failures:
            lines.append(f"call failures: {dict(failures)}")
        usage: dict[str, list[int]] = defaultdict(list)
        for row in rows:
            answer_usage = row.get("answer_usage")
            if answer_usage:
                usage["completion"].append(answer_usage["completion_tokens"])
                usage["reasoning"].append(answer_usage["reasoning_tokens"])
        for name, values in usage.items():
            values.sort()
            lines.append(
                f"answer {name} tokens: median {values[len(values) // 2]}, "
                f"p95 {values[int(len(values) * 0.95) - 1 if len(values) > 1 else 0]}, max {values[-1]}"
            )
        spend = sum(
            row.get(f"{kind}_usage", {}).get("usd", 0.0)
            for row in rows
            for kind in ("answer", "check")
        )
        if spend:
            lines.append(f"metered spend of these rows: ${spend:.4f}")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=["free", "proactive", "ask", "report"])
    parser.add_argument("--arm", default="prod", choices=sorted(ARMS))
    parser.add_argument("--set", action="append", help="KEY=VALUE override, as in .env")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--cases", choices=["game-night", "attack"], default="game-night")
    parser.add_argument(
        "--patch",
        action="append",
        help="module.CONSTANT=INT, e.g. lyvure.proactive.responder.SYNTHESIS_FACT_LIMIT=8",
    )
    parser.add_argument("--slice", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--locales", type=lambda raw: [p for p in raw.split(",") if p])
    parser.add_argument("--only", type=lambda raw: [p for p in raw.split(",") if p])
    parser.add_argument("--label", default="run")
    parser.add_argument("--bucket", default="probe")
    parser.add_argument("--ledger", type=Path, default=Path("reports/p6g/ledger.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p6g/acceptance"))
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--files", nargs="*", type=Path)
    return parser.parse_args()


def main() -> int:
    """Run the selected mode."""
    opts = _parse_args()
    if opts.mode == "report":
        print(summarize(opts.files or sorted(opts.out_dir.glob("*.jsonl"))))
        return 0
    return asyncio.run(run(opts))


if __name__ == "__main__":
    raise SystemExit(main())


# Kept for type checkers reading this as a module: the facts the harness stores.
__all__ = ["ARMS", "BUCKET_CEILINGS", "Fact", "build_world", "judge", "summarize"]
