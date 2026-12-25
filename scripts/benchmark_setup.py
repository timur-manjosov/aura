"""Measure local setup, health and debug latency with no network or disk database.

Usage
-----
python scripts/benchmark_setup.py

Notes
-----
Each synthetic guild uses discord.py's own permission resolution. Warm up
before tracing statements, then remove the trace for timing. Report elapsed
time and lateness of a 1 ms event-loop timer separately. Machine timings
are measurements, never pass criteria. No Discord client is started.
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import statistics
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Final

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import aiosqlite
import discord
from tests.test_plans_cost_brakes import PRO, _gate
from tests.test_proactive_commands import ELIGIBLE_TRAIL, _invoke, _make_interaction, _seed
from tests.test_setup_api import FakeDiscord
from tests.test_setup_health import active, healthy_settings

from lyvure.commands.proactive import _MAX_SIGNAL_LIMIT
from lyvure.db.connection import utc_now_iso
from lyvure.db.repository import init_schema
from lyvure.setup_api import (
    MAX_SETUP_CHANNELS,
    SetupApi,
    channel_payloads,
    state_payload,
    state_revision,
)
from lyvure.setup_discord import read_channel_facts
from lyvure.setup_store import load_current_setup

REPEATS: Final = 31
TICK: Final = 0.001
MILLISECONDS: Final = 1_000
FIRST_CHANNEL: Final = 10_000


def _guild(size: int) -> discord.Guild:
    """Build cached Discord objects locally, including an ordinary member role."""
    client = discord.Client(intents=discord.Intents.all())
    member = {"id": "1", "username": "Lyvure", "discriminator": "0000", "avatar": None, "bot": True}
    client._connection.user = SimpleNamespace(id=1)
    permissions = discord.Permissions(
        view_channel=True,
        read_message_history=True,
        send_messages=True,
        send_messages_in_threads=True,
        embed_links=True,
    )
    data = {
        "id": str(PRO),
        "name": "Library",
        "owner_id": "42",
        "roles": [{"id": str(PRO), "name": "@everyone", "permissions": str(permissions.value)}],
        "members": [{"user": member, "roles": [], "flags": 0}],
        "channels": [
            {
                "id": str(FIRST_CHANNEL + i),
                "type": 0,
                "guild_id": str(PRO),
                "name": f"channel-{i}",
                "position": i,
            }
            for i in range(size)
        ],
    }
    return discord.Guild(data=data, state=client._connection)


def _summary(values: list[float]) -> dict[str, float]:
    """Report the median, nearest-rank p95 and the worst observation in milliseconds."""
    tail = sorted(values)[math.ceil(len(values) * 0.95) - 1]
    return {
        key: round(value * MILLISECONDS, 3)
        for key, value in (
            ("median", statistics.median(values)),
            ("p95", tail),
            ("max", max(values)),
        )
    }


async def _measure(
    db: aiosqlite.Connection, size: int, name: str, action: Callable[[], Awaitable[None]]
) -> None:
    """Count one warm operation and sample without SQLite callback overhead."""
    statements: list[str] = []
    await action()
    await db.set_trace_callback(statements.append)
    try:
        await action()
    finally:
        await db.set_trace_callback(None)
    elapsed: list[float] = []
    late: list[float] = []
    loop = asyncio.get_running_loop()

    async def once() -> None:
        done = asyncio.Event()
        delays: list[float] = []
        running = True

        def tick(due: float) -> None:
            now = loop.time()
            delays.append(max(0.0, now - due))
            if running:
                loop.call_at(now + TICK, tick, now + TICK)
            else:
                done.set()

        start = loop.time()
        loop.call_at(start + TICK, tick, start + TICK)
        try:
            await action()
            elapsed.append(loop.time() - start)
        finally:
            running = False
            await done.wait()
        late.append(max(delays))

    # Do not disable or schedule collections. Distinguish process-wide pauses
    # from work such as permission checks or serializing the response.
    pause_started = 0.0
    pauses: list[float] = []

    def observe_gc(phase: str, _info: dict[str, int]) -> None:
        nonlocal pause_started
        if phase == "start":
            pause_started = loop.time()
        elif pause_started:
            pauses.append(loop.time() - pause_started)

    gc.callbacks.append(observe_gc)
    try:
        for _ in range(REPEATS):
            await once()
    finally:
        gc.callbacks.remove(observe_gc)
    print(
        json.dumps(
            {
                "channels": size,
                "path": name,
                "samples": REPEATS,
                "sql": len(statements),
                "elapsed_ms": _summary(elapsed),
                "lag_ms": _summary(late),
                "collections": len(pauses),
                "longest_gc_ms": round(max(pauses, default=0.0) * MILLISECONDS, 3),
            }
        ),
        flush=True,
    )


async def _run(size: int) -> None:
    """Exercise all channel switches and a full page of recent decisions."""
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        guild = _guild(size)
        await active(db, PRO)
        now = utc_now_iso()
        for feature in ("proactive", "extraction"):
            await db.executemany(
                f"INSERT INTO {feature}_channel_config "
                f"(channel_id,guild_id,{feature}_enabled,updated_by_id,updated_at) VALUES (?,?,1,1,?)",
                ((channel.id, PRO, now) for channel in guild.text_channels),
            )
        await db.commit()
        await _seed(db, _MAX_SIGNAL_LIMIT, guild_id=PRO, decision=ELIGIBLE_TRAIL)
        settings = healthy_settings()
        api = SetupApi(
            conn=db,
            gate=_gate(settings),
            client=FakeDiscord(guilds={PRO: guild}),
            enabled=True,
            capture_notice=False,
            settings=settings,
            intents=discord.Intents.all(),
        )
        command = _make_interaction(db=db, guild_id=PRO)

        async def snapshot() -> None:
            state = await load_current_setup(db, guild_id=PRO)
            assert len(state.extraction_channel_ids) == len(state.proactive_channel_ids) == size

        async def health() -> None:
            report = await api.health(guild, await api.read_state(guild))
            assert report is not None and not report["issues"]

        async def setup() -> None:
            state = await api.read_state(guild)
            channels = guild.text_channels
            facts = await read_channel_facts(guild, (c.id for c in channels))
            options = await channel_payloads(channels, facts)
            assert len(options) == size
            json.dumps(
                {
                    "revision": state_revision(state),
                    "state": state_payload(state),
                    "channels": options,
                    "health": await api.health(guild, state, facts),
                }
            )

        async def debug() -> None:
            await _invoke(command, _MAX_SIGNAL_LIMIT)
            assert command.response.send_message.await_args.kwargs["embed"].fields

        for name, action in (
            ("snapshot", snapshot),
            ("health", health),
            ("setup", setup),
            ("debug", debug),
        ):
            await _measure(db, size, name, action)


async def main() -> None:
    """Run small, medium and maximum supported guilds sequentially."""
    for size in (10, 100, MAX_SETUP_CHANNELS):
        await _run(size)


if __name__ == "__main__":
    asyncio.run(main())
