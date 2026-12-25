"""Resume a cold backlog after rate limiting and the next UTC reset."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from typing import Final
from unittest.mock import patch

import discord

from discord_fakes import FakeMessage
from lyvure.db import volatile
from lyvure.db.connection import utc_day
from lyvure.db.extraction_queue import QueuedMessage, count_queued
from lyvure.db.pending_facts import get_pending_facts
from lyvure.extraction import sources
from lyvure.extraction.pipeline import flush_due_batches
from tests.rehearsal.fleet import GUILDS, Community, Fleet
from tests.rehearsal.traffic import ACTIVE, SOURCE_BLOCK, Work, traffic

_RETRY_AFTER: Final = 90
_IN_FLIGHT: Final = 256


async def _fill(work: Work, caps: dict[Community, int], width: int) -> dict[int, FakeMessage]:
    """Append one batch beyond the daily allowance in every participating guild.

    Notes
    -----
    Limit simultaneous callbacks so all fit in the gateway. The total
    exceeds the live text limit. A duplicate intake must not replace an
    old reference, its original timestamp or the row at the window edge.
    """
    originals: dict[int, FakeMessage] = {}
    for g, cap in caps.items():
        template = work.message(g, capture=True)
        amount = (cap + 1) * width
        assert amount < SOURCE_BLOCK
        for offset in range(amount):
            message = replace(template, id=template.id + offset)
            message.edited_at = None  # type: ignore[attr-defined]
            originals[message.id] = message
    assert len(originals) == (sum(caps.values()) + len(caps)) * width
    messages = list(originals.values())
    for start in range(0, len(messages), _IN_FLIGHT):
        async with asyncio.TaskGroup() as wave:
            for one in messages[start : start + _IN_FLIGHT]:
                wave.create_task(work.client.on_message(one))  # type: ignore[arg-type]
    db = work.run.db
    [(hot,)] = await db.execute_fetchall("SELECT COUNT(*) FROM volatile_sources")
    assert hot == min(len(messages), volatile.MAX_WINDOW_ROWS)
    # Retry a reference which has already lost its payload.
    [(oldest,)] = await db.execute_fetchall(
        "SELECT message_id FROM extraction_queue EXCEPT SELECT message_id FROM volatile_sources LIMIT 1"
    )
    await work.client.on_message(originals[oldest])  # type: ignore[arg-type]
    assert not await db.execute_fetchall(
        "SELECT 1 FROM volatile_sources WHERE message_id=?", (oldest,)
    )
    assert await count_queued(db) == len(originals)
    return originals


async def _resume(work: Work, guilds: Sequence[Community]) -> dict[str, int]:
    run = work.run
    owners = {g.id: g for g in guilds}
    caps = {g: run.gate.safe_limits_for(g.id).capture_daily_batches for g in guilds}
    width = run.settings.extraction_batch_max_messages
    originals = await _fill(work, caps, width)
    reads: Counter[int] = Counter()
    refused = 0
    peak = 0

    async def load(row: QueuedMessage) -> discord.Message:
        nonlocal refused
        assert not row.content and not row.channel_name
        if not refused:
            refused += 1
            raise discord.RateLimited(_RETRY_AFTER)
        message = originals[row.message_id]
        owner = owners[row.guild_id]
        assert owner.id == message.guild.id and row.channel_id == owner.capture
        ACTIVE.set((owner, "capture"))
        reads[row.message_id] += 1
        return message  # type: ignore[return-value]

    async def tick() -> int:
        nonlocal peak
        before = reads.total()
        count = await flush_due_batches(
            run.db,
            work.vectors,
            settings=run.settings,
            now=run.now(),
            plan_gate=run.gate,
            load_source=load,
        )
        seen = reads.total() - before
        peak = max(peak, seen)
        assert seen == count * width <= sources._MAX_READS_PER_SWEEP
        return count

    async def drain(allowances: dict[Community, int]) -> None:
        """Every successful step strictly decreases the unspent allowance."""
        left = sum(allowances.values())
        while left > 0:
            progress = await tick()
            assert 0 < progress <= left
            left -= progress
        assert not await tick()
        charged = await run.db.execute_fetchall(
            """SELECT guild_id, COUNT(*), SUM(message_count)
               FROM extraction_calls WHERE call_day=? GROUP BY guild_id""",
            (utc_day(run.now()),),
        )
        assert sorted(charged) == sorted(
            (g.id, count, count * width) for g, count in allowances.items()
        )

    run.now.instant += timedelta(
        seconds=run.settings.extraction_batch_window_seconds + volatile.SWEEP_MARGIN_SECONDS
    )
    assert not await tick()
    assert not await run.db.execute_fetchall("SELECT 1 FROM volatile_sources LIMIT 1")
    run.now.instant += timedelta(seconds=_RETRY_AFTER - 1)
    assert not await tick() and refused == 1
    assert not await run.db.execute_fetchall("SELECT 1 FROM extraction_calls LIMIT 1")
    assert await count_queued(run.db) == len(originals)
    run.now.instant += timedelta(seconds=1)
    await drain(caps)
    held = await count_queued(run.db)
    assert held == len(guilds) * width
    for g in guilds:
        assert await count_queued(run.db, channel_id=g.capture) == width
    await run.advance(1)
    await drain(dict.fromkeys(guilds, 1))
    assert not await count_queued(run.db)
    assert set(reads) == set(originals) and set(reads.values()) == {1}
    expected: dict[int, list[int]] = defaultdict(list)
    for message in originals.values():
        expected[message.guild.id].append(message.id)
    for g, cap in caps.items():
        candidates = await get_pending_facts(run.db, guild_id=g.id, limit=cap + 2)
        assert [p.message_id for p in candidates] == expected[g.id][::width]
    return {
        "sources": len(originals),
        "batches": sum(caps.values()) + len(guilds),
        "held": held,
        "max_reads": peak,
    }


async def drain_backlog(run: Fleet, guilds: Sequence[Community] = GUILDS) -> dict[str, int]:
    """Advance the source and retry clocks independently of the event loop."""
    await run.advance(0)

    def timestamp() -> float:
        return run.now().timestamp()

    with (
        traffic(run) as work,
        patch.object(volatile, "time", SimpleNamespace(monotonic=timestamp)),
        patch.object(sources, "monotonic", timestamp),
    ):
        return await _resume(work, guilds)
