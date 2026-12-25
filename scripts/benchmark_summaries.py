"""Measure both summary paths on synthetic data without external services.

Usage
-----
python scripts/benchmark_summaries.py

Notes
-----
Use the same script and dependencies on both revisions. The setup timer
counts SQL on a warm operation, then measures latency and the worst timer
delay per sample with tracing off. Each guild has one channel. Compare an
immediate local send with a fixed delay per handoff, with the care line
on in both sweeps. Times are observations, never pass criteria.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Final, cast
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import aiosqlite
import discord
from tests.test_digest_scheduler import FakeChannel
from tests.test_digest_scheduler import FakeGateway as DigestSink
from tests.test_onboarding_listener import CHANNEL_A, GUILD_A, _settings, configure
from tests.test_onboarding_listener import FakeGateway as WelcomeSink

from benchmark_setup import REPEATS, _measure
from lyvure.billing import PlanGate
from lyvure.db.connection import utc_iso
from lyvure.db.repository import init_schema
from lyvure.digest.builder import build_digest
from lyvure.digest.formatter import build_digest_embed
from lyvure.digest.scheduler import send_due_digests
from lyvure.onboarding.listener import handle_member_join

_START: Final = datetime(2026, 12, 10, tzinfo=UTC)
_INTERVAL: Final = timedelta(days=7)
_FACTS: Final = 2_000
_CHANGES: Final = 200
_IDLE: Final = 500
_DUE: Final = 50
_DELIVERY_MS: Final = 20
_PER_WINDOW: Final = 5
_JOINS: Final = 100
_WARM_UPS: Final = 2  # one untraced, one for query counts
_FACT: Final = """
INSERT INTO facts (guild_id,channel_id,message_id,content,embedding,status,created_at)
VALUES(?,?,?,?,zeroblob(1536),'active',?)
"""
_SCHEDULE: Final = """
INSERT INTO digest_config
    (guild_id,channel_id,interval_seconds,digest_enabled,enabled_at,updated_by_id,updated_at)
VALUES(?,?,?,1,?,1,?)
"""


async def _build(db: aiosqlite.Connection) -> None:
    """Format a classic summary with the care count in one populated guild."""
    since = utc_iso(_START - _INTERVAL)
    until = utc_iso(_START)
    await db.executemany(
        _FACT,
        (
            (
                GUILD_A,
                CHANNEL_A,
                i + 1,
                f"Fact {i}. Server events run on Saturdays from 17:00 in the courtyard." * 2,
                until if i < _CHANGES else since,
            )
            for i in range(_FACTS)
        ),
    )
    await db.commit()

    async def build() -> None:
        content = await build_digest(
            db, guild_id=GUILD_A, since=since, until=until, include_care_count=True
        )
        assert len(content.new_facts) == _CHANGES
        embed = build_digest_embed(
            content, locale="de", interval_seconds=int(_INTERVAL.total_seconds())
        )
        assert embed.fields

    await _measure(db, 1, f"digest-{_FACTS}-facts-{_CHANGES}-changes", build)


class _DelayedChannel(FakeChannel):
    """Simulate waiting for Discord without connecting to a provider."""

    async def send(
        self, *, embed: discord.Embed, allowed_mentions: discord.AllowedMentions | None = None
    ) -> None:
        acknowledged = asyncio.Event()
        timer = asyncio.get_running_loop().call_later(
            timedelta(milliseconds=_DELIVERY_MS).total_seconds(), acknowledged.set
        )
        try:
            await acknowledged.wait()
        finally:
            timer.cancel()
        await super().send(embed=embed, allowed_mentions=allowed_mentions)


async def _scheduler(db: aiosqlite.Connection, *, due: bool, delayed: bool = False) -> None:
    """Use consecutive periods so every timed send needs a real claim."""
    sink = DigestSink()
    gate = PlanGate.unenforced()
    size = _DUE if due else _IDLE
    now = _START
    await db.executemany(
        _SCHEDULE,
        (
            (i, i, int(_INTERVAL.total_seconds()), utc_iso(now), utc_iso(now))
            for i in range(1, size + 1)
        ),
    )
    if due:
        channel = _DelayedChannel if delayed else FakeChannel
        for i in range(1, size + 1):
            sink.channels[i] = channel(i, i, sink.sent)
        await db.executemany(
            _FACT,
            (
                (i, i, j + 1, f"Guideline {j}.", utc_iso(now + (1 + j // _PER_WINDOW) * _INTERVAL))
                for i in range(1, size + 1)
                for j in range((REPEATS + _WARM_UPS) * _PER_WINDOW)
            ),
        )
    await db.commit()

    async def sweep() -> None:
        nonlocal now
        if due:
            now += _INTERVAL
        sink.sent.clear()
        count = await send_due_digests(db, sink, now=now, plan_gate=gate, care_line=True)
        assert count == len(sink.sent) == (size if due else 0)

    label = "due" if due else "idle"
    await _measure(db, size, f"{label}-{_DELIVERY_MS}ms" if delayed else label, sweep)


async def _welcomes(db: aiosqlite.Connection) -> None:
    """Burst against categorized facts, including the cost of the daily cap."""
    await configure(db)
    await db.executemany(
        _FACT,
        (
            (
                GUILD_A,
                CHANNEL_A,
                i + 1,
                f"Fact {i}. Server events run on Saturdays from 17:00 in the courtyard.",
                utc_iso(_START),
            )
            for i in range(_FACTS)
        ),
    )
    await db.execute(
        """INSERT INTO pending_facts
           (guild_id,channel_id,message_id,content,embedding,category,status,confirmed_fact_id,created_at)
           SELECT guild_id,channel_id,message_id,content,embedding,'rule','confirmed',id,created_at
           FROM facts"""
    )
    await db.commit()
    settings = _settings()
    gate = PlanGate.unenforced()
    guild = SimpleNamespace(name="Example", preferred_locale="de", id=GUILD_A)
    members = [
        SimpleNamespace(guild=guild, bot=False, system=False, id=i + 1) for i in range(_JOINS)
    ]
    sink = WelcomeSink()
    sink.add_channel(CHANNEL_A, GUILD_A)
    now = _START

    async def burst() -> None:
        nonlocal now
        now += timedelta(days=2)
        for member in members:
            member.joined_at = now
        sink.sent.clear()
        await asyncio.gather(
            *(
                handle_member_join(
                    cast(discord.Member, m), db=db, gateway=sink, settings=settings, plan_gate=gate
                )
                for m in members
            )
        )
        assert len(sink.sent) == settings.onboarding_daily_cap

    with (
        patch("lyvure.onboarding.listener.utc_now", side_effect=lambda: now),
        patch("lyvure.db.connection.utc_now", side_effect=lambda: now),
    ):
        await _measure(db, 1, f"{_JOINS}-joins-{_FACTS}-rules", burst)


async def main() -> None:
    """Keep initial data, histories and indexes independent between workloads."""
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        await _build(db)
    for due, delayed in ((False, False), (True, False), (True, True)):
        async with aiosqlite.connect(":memory:") as db:
            await init_schema(db)
            await _scheduler(db, due=due, delayed=delayed)
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        await _welcomes(db)


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    asyncio.run(main())
