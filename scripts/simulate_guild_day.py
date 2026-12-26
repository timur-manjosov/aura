"""A new Pro server's and a new Free server's first day, through the shipped code.

    python scripts/simulate_guild_day.py [--seed 6] [--out FILE]

docs/QUALITY_STANDARD.md, rules 1, 2 and 5. Two invented German game-night
servers (scripts/game_night_cases.py) with the same facts and the same lively
channel (scripts/proactive_funnel.py's traffic generator, one day), billing
enforced and the plan tiers on: one server has paid for Pro (an active
subscription snapshot, as the web hands it to the bot), the other is on Free.
Every message goes through the shipped proactive listener; every answerable
question is then also asked with `/lyvure-ask` by one member. The paid stage is
an oracle (it posts for a question the cases label answerable, declines
anything else), so the script is free; what it measures is everything around
the model: the plan gate, the cooldowns, the caps, the quota, and whether every
silence left a reason.

It reports, per server: what was posted, what stayed silent and with which
recorded reason, what stayed silent WITHOUT a recorded reason (the "success
without effect" rule 2 forbids), and what `/lyvure-ask` gave (a paid answer, the
free fact list at a limit, an honest refusal). For Free it checks rule 5: the
same answer quality, less of it, and an honest note at the limit.

Not simulated, and why: extraction and supersession (their quality is measured
with scripts/p5_bakeoff.py; their caps and queue are counted in the report),
the digest and onboarding (no model call; their plan gating has its own tests).

Everything is invented; never imported by the bot; not a test.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aiosqlite
from fastembed import TextEmbedding

from discord_fakes import FakeAuthor, FakeMessage, fake_interaction
from game_night_acceptance import World, build_world
from game_night_cases import GERMAN
from lyvure.billing import PlanGate
from lyvure.billing.entitlement import (
    InvoiceStatus,
    PlanTier,
    SubscriptionRecord,
    SubscriptionStatus,
)
from lyvure.config import Settings
from lyvure.db.proactive_channel_config import set_channel_enabled
from lyvure.db.proactive_signals import get_recent_signals
from lyvure.db.repository import init_schema
from lyvure.grounding import GroundingOutcome
from lyvure.proactive.gate import ProactiveGateConfig
from lyvure.proactive.intake import IntakeCounter
from lyvure.proactive.question_detector import QuestionDetector
from lyvure.synthesis import SynthesisResult
from proactive_funnel import START, TranscriptGrace, _oracle, generate_channel

# build_world reserves 128 source IDs per guild in a 22-bit UTC millisecond.
PRO_GUILD: Final = 31_000
FREE_GUILD: Final = 32_000


def _settings() -> Settings:
    """Production defaults with billing enforced and the plan tiers on; no real key used."""
    fields: dict[str, Any] = {
        "discord_token": "simulation",
        "llm_api_key": "simulation-not-a-key",
        "synthesis_model": "openrouter/simulated",
        "proactive_model": "openrouter/simulated",
        "billing_mode": "enforced",
        "plan_tiers_enabled": True,
        "internal_api_secret": "s" * 48,
    }
    return Settings(_env_file=None, **fields)  # type: ignore[call-arg]


def _pro_record(now: datetime) -> SubscriptionRecord:
    """An active Pro subscription snapshot, as the web backend stores it."""
    return SubscriptionRecord(
        subscription_id="sub_simulated",
        guild_id=PRO_GUILD,
        customer_id="cus_simulated",
        purchaser_user_id=7,
        status=SubscriptionStatus.ACTIVE,
        cancel_at_period_end=False,
        cancel_at=None,
        collection_paused=False,
        latest_invoice_status=InvoiceStatus.PAID,
        managed_payments=False,
        paid_invoice_id="in_simulated",
        paid_period_start=now - timedelta(hours=1),
        paid_through=now + timedelta(days=30),
        confirmed_tier=PlanTier.PRO,
        current_period_start=now - timedelta(hours=1),
        current_period_end=now + timedelta(days=30),
        livemode=False,
        on_pro_price=True,
        version=1,
        confirmed_at=now - timedelta(hours=1),
        plan_tier=PlanTier.PRO,
    )


async def _ask_oracle(facts: list[Any], *_: Any, **__: Any) -> SynthesisResult:
    """Stand in for the paid /lyvure-ask answer: cite the first retrieved fact."""
    return SynthesisResult(
        answer=facts[0].content, used_fact_ids=[facts[0].id], answers_question=True
    )


async def simulate(seed: int) -> dict[str, Any]:
    """Run both servers' day and return the counts."""
    settings = _settings()
    model = TextEmbedding(settings.embedding_model)
    detector = await QuestionDetector.create(model)
    async with aiosqlite.connect(":memory:") as conn:
        await init_schema(conn)
        plan_gate = PlanGate.from_settings(
            settings, records=[_pro_record(START)], clock=lambda: START + timedelta(hours=12)
        )
        config = ProactiveGateConfig.from_settings(settings)
        results: dict[str, Any] = {}
        for label, guild_id in (("pro", PRO_GUILD), ("free", FREE_GUILD)):
            world = await build_world(conn, model, GERMAN, guild_id=guild_id)
            channel = generate_channel(GERMAN, days=1, rng=random.Random(seed))
            results[label] = await _one_server(
                world,
                channel,
                conn=conn,
                model=model,
                detector=detector,
                settings=settings,
                plan_gate=plan_gate,
                config=config,
            )
    return results


async def _one_server(
    world: World,
    channel: Any,
    *,
    conn: aiosqlite.Connection,
    model: TextEmbedding,
    detector: QuestionDetector,
    settings: Settings,
    plan_gate: PlanGate,
    config: ProactiveGateConfig,
) -> dict[str, Any]:
    from lyvure.commands.ask import ask_command
    from lyvure.proactive.listener import handle_message

    channel_id = world.guild.id * 10 + 1
    discord_channel = world.guild.add_channel(channel_id, GERMAN.channel)
    await set_channel_enabled(
        conn, guild_id=world.guild.id, channel_id=channel_id, enabled=True, updated_by_id=1
    )
    for index, message in enumerate(channel.messages):
        message.message_id = channel_id * 10_000 + index
    grace = TranscriptGrace(channel.messages, grace_seconds=13, answer_seconds=9, rule="any")
    answerable = {m.message_id for m in channel.messages if m.answerable}
    counts: Counter[str] = Counter()
    counter = IntakeCounter()
    for message in channel.messages:
        fake = FakeMessage(
            id=message.message_id,
            content=message.text,
            author=FakeAuthor(message.author),
            channel=discord_channel,
            guild=world.guild,
            created_at=message.at,
        )
        with (
            patch("lyvure.proactive.listener.utc_now", return_value=message.at),
            patch("lyvure.proactive.listener.respond_with_synthesis", _oracle(answerable)),
        ):
            await handle_message(
                fake,  # type: ignore[arg-type]
                db=conn,
                detector=detector,
                model=model,
                config=config,
                settings=settings,
                grace_registry=grace,  # type: ignore[arg-type]
                plan_gate=plan_gate,
                intake=counter,
            )
    # The last minute is often still buffered when a synthetic day ends.
    await counter.flush(conn, now=START + timedelta(days=1))
    if counter.dropped:
        raise RuntimeError("The simulation could not account for every intake decision")
    signals = {
        row.message_id: row
        for row in await get_recent_signals(conn, guild_id=world.guild.id, limit=100_000)
    }
    for message in channel.messages:
        if not message.answerable:
            continue
        counts["answerable questions"] += 1
        signal = signals.get(message.message_id)
        if signal is None:
            counts["proactive: not classified (see intake totals)"] += 1
        elif signal.synthesis_posted:
            counts["proactive: posted"] += 1
        elif signal.verdict.value != "eligible":
            counts[f"proactive: {signal.verdict.value}"] += 1
        elif signal.synthesis_outcome is None and signal.grace_period_outcome is None:
            counts["proactive: SILENT WITHOUT A REASON"] += 1
        else:
            reason = (
                signal.synthesis_outcome.value
                if signal.synthesis_outcome
                else signal.grace_period_outcome.value  # type: ignore[union-attr]
            )
            counts[f"proactive: silent, reason recorded ({reason})"] += 1
    async with conn.execute(
        "SELECT reason, SUM(count) FROM proactive_intake WHERE guild_id = ? GROUP BY reason",
        (world.guild.id,),
    ) as cursor:
        intake = {row[0]: int(row[1]) for row in await cursor.fetchall()}

    client = type(
        "SimulatedClient",
        (),
        {"settings": settings, "db": conn, "embedding_model": model, "plan_gate": plan_gate},
    )()
    asked: Counter[str] = Counter()
    clock = START + timedelta(hours=20)
    for offset, question in enumerate(q for q in GERMAN.questions if q.answerable):
        moment = clock + timedelta(minutes=offset)
        interaction, replies = fake_interaction(
            client=client,
            guild=world.guild,
            channel=discord_channel,
            user_id=1000 + offset % 3,
            locale="de",
            created_at=moment,
        )
        synth = AsyncMock(side_effect=_ask_oracle)
        with (
            patch("lyvure.commands.ask.synthesize_answer", synth),
            patch(
                "lyvure.commands.ask.verify_answer_grounded",
                AsyncMock(return_value=(GroundingOutcome.GROUNDED, [])),
            ),
            patch("lyvure.commands.ask.utc_now", return_value=moment),
        ):
            await ask_command.callback(interaction, question.text)  # type: ignore[call-arg,arg-type]
        if synth.await_count:
            asked["/lyvure-ask: paid answer"] += 1
        elif replies:
            asked["/lyvure-ask: free reply (fact list or note)"] += 1
        else:
            asked["/lyvure-ask: NO REPLY"] += 1
    return {"proactive": dict(counts), "intake": intake, "ask": dict(asked)}


def main() -> int:
    """Run the simulation and print the counts."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    results = asyncio.run(simulate(opts.seed))
    text = json.dumps(results, indent=1, ensure_ascii=False)
    print(text)
    if opts.out:
        opts.out.parent.mkdir(parents=True, exist_ok=True)
        opts.out.write_text(text, encoding="utf-8")
    _ = UTC
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
