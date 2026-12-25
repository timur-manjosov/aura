"""Optional continuous UTC timeline in a dedicated, network-restricted child."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import secrets
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from typing import Final
from unittest.mock import patch

import numpy as np

from lyvure import main as bot
from lyvure.db.connection import utc_iso, write_transaction
from tests.offline_storage import LocalStore
from tests.rehearsal.backlog import drain_backlog
from tests.rehearsal.budgets import shared_ceiling
from tests.rehearsal.fleet import GUILDS, START, Fleet, fleet
from tests.rehearsal.inflow import inflow
from tests.rehearsal.metrics import Watch, census, sizes
from tests.rehearsal.pressure import busy_day, ramp
from tests.rehearsal.scenario import exercise
from tests.rehearsal.traffic import BULLETIN, DIMENSION

_ARCHIVE_BATCH: Final = 256
_SEED: Final = 202612
_ARCHIVE_AGE: Final = timedelta(days=45)
_OBSERVE_EVERY: Final = 7
_STEADY_RATES: Final = {f"steady_{rate}": rate for rate in (150, 200, 250)}
_STEP_SECONDS: Final = 10
_STEADY_PERIODS: Final = 5
_RECOVERY_RATE: Final = 100


def sustained_steps(rate: int) -> tuple[int, ...]:
    """Offer the same rate for five periods, then reduce the load.

    Notes
    -----
    A short ramp can fill worker slots faster than they drain. Use fresh
    stores at each rate so a growing backlog is visible before recovery.
    Even the highest offer fits the twenty guilds' held queues.
    """
    return (rate,) * _STEADY_PERIODS + (_RECOVERY_RATE,)


async def seed_archive(run: Fleet, rows: int, days: int, *, spread: bool = False) -> None:
    """Add an old, full-width corpus before warming any indexes.

    Notes
    -----
    Reserve the fixture topics for live events. The random subspace still
    exercises dense reads and full-width comparisons without spurious hints.
    The DB worker consumes a streaming generator under one transaction.
    Use one large guild or interleave owners at the same total byte width.
    """

    def archive() -> Iterator[tuple[int, int, int, str, bytes, str]]:
        when = utc_iso(START - _ARCHIVE_AGE)
        rng = np.random.default_rng(_SEED)
        for start in range(0, rows, _ARCHIVE_BATCH):
            matrix = rng.standard_normal(
                (min(rows - start, _ARCHIVE_BATCH), DIMENSION), dtype=np.float32
            )
            matrix[:, : BULLETIN + days] = 0
            matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
            for i, vector in enumerate(matrix, start):
                owner = GUILDS[i % len(GUILDS)] if spread else GUILDS[-1]
                yield (
                    owner.id,
                    owner.capture,
                    i + 1,
                    f"{owner.marker} historical entry {i}",
                    vector.tobytes(),
                    when,
                )

    async with write_transaction(run.db):
        await run.db.executemany(
            """INSERT INTO facts (guild_id,channel_id,message_id,content,embedding,created_at)
                            VALUES (?,?,?,?,?,?)""",
            archive(),
        )


async def simulate(
    store: LocalStore, days: int, rows: int, *, saturate: bool = False, spread: bool = False
) -> None:
    """Keep the live connection, clock, clients and caches throughout the run.

    Notes
    -----
    Traversing the heap and counting every table are measurement costs.
    Close each active interval at a quiescent boundary. Report the full
    cost of those observations on their own clock, including missed ticks.
    """
    watch = Watch()
    observations = Watch()
    schedule = range(days)
    async with fleet(store) as run:
        await run.configure()
        await seed_archive(run, rows, days, spread=spread)

        async def sample(active: Fleet, day: int) -> None:
            if saturate or (day + 1) % _OBSERVE_EVERY == 0 or day in (0, schedule[-1]):
                interval.close()
                with observations.track():
                    last = await sizes(active)
                    print(json.dumps({"day": day + 1, "sample": last}), flush=True)
                interval.enter_context(watch.track())

        with ExitStack() as interval:
            interval.enter_context(watch.track())
            timings = await exercise(
                run, days=schedule, saturate=GUILDS if saturate else (), after_day=sample
            )
        await run.check_isolation()
        assert run.counts["review"] == run.counts["capture"] == len(GUILDS) * len(schedule)
        assert run.counts["ask"] == timings["member_request"]["n"]
        if saturate:
            assert run.counts["private"] > 0
        else:
            assert run.counts["ask"] == run.counts["review"] and not run.counts["private"]
        assert run.counts["capture"] == run.counts["backfill"] + run.counts["import_exhausted"]
        posts = run.counts["proactive"]
        assert posts <= run.counts["post_attempts"] <= posts + run.counts["monthly_silent"]
        assert (
            posts + run.counts["monthly_silent"] + run.counts["free_silent"] == len(GUILDS) * days
        )
        assert (
            run.counts["test/synthesis"]
            == run.counts["other/check"]
            == run.counts["ask"] - run.counts["private"] + run.counts["post_attempts"]
        )
        assert (
            run.counts["test/capture"]
            == run.counts["other/verify"]
            == run.counts["capture"] + run.counts["backfill"]
        )
        assert run.counts["test/judge"] == run.counts["care_judged"] + run.counts["capture"]
        print(
            json.dumps(
                {
                    "days": len(schedule),
                    "span": schedule[-1] + 1,
                    "saturated": saturate,
                    "guilds": len(GUILDS),
                    "seed": rows,
                    "spread": spread,
                    "counts": run.counts,
                    "flow_ms": timings,
                    "sampling": observations.report(),
                    "total_seconds": round(watch.elapsed + observations.elapsed, 3),
                    **watch.report(),
                }
            ),
            flush=True,
        )


async def _pressure(store: LocalStore, phase: str) -> None:
    """Use the same assertions for measurements and fixed acceptance."""
    async with fleet(store) as run:
        await run.configure()
        result: Mapping[str, object]
        if phase == "gateway":
            result = await ramp(run)
        elif phase == "inflow":
            result = await inflow(run)
        elif phase in _STEADY_RATES:
            result = await inflow(
                run, rates=sustained_steps(_STEADY_RATES[phase]), seconds=_STEP_SECONDS
            )
        elif phase == "budgets":
            result = await shared_ceiling(run)
        elif phase == "backlog":
            watch = Watch()
            with watch.track():
                summary = await drain_backlog(run)
            assert summary["batches"] == run.counts["test/capture"] == run.counts["other/verify"]
            result = {**summary, **watch.report()}
        else:
            result = await busy_day(run)
        print(json.dumps({phase: result}), flush=True)


def profile(
    engine: str,
    days: int,
    rows: int,
    *,
    reference_gc: bool,
    pressure: bool = False,
    saturate: bool = False,
    spread: bool = False,
) -> None:
    """Mirror the standalone startup boundary without a gateway or provider connection."""
    logging.disable(logging.CRITICAL)

    def run() -> None:
        print(
            json.dumps({"engine": engine, "python": sys.version.split()[0], "before": census()}),
            flush=True,
        )
        phases = (
            ("gateway", "inflow", *_STEADY_RATES, "backlog", "budgets", "daily")
            if pressure
            else ("timeline",)
        )
        for phase in phases:
            with tempfile.TemporaryDirectory(prefix="fleet-") as directory:
                key = secrets.token_hex(32) if engine == "sqlcipher" else None
                store = LocalStore(Path(directory), key)
                if pressure:
                    asyncio.run(_pressure(store, phase))
                else:
                    asyncio.run(simulate(store, days, rows, saturate=saturate, spread=spread))
        reclaimed = gc.collect()
        print(json.dumps({"released": reclaimed, "closed": census()}), flush=True)

    if reference_gc:
        run()
    else:
        with patch.object(bot, "main", run):
            bot.run_standalone()
