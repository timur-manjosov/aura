"""Combine synthetic workloads without substituting any server-side decisions."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from datetime import date
from time import perf_counter
from typing import Any
from unittest.mock import patch

from lyvure.db.ask_state import count_month_answers
from lyvure.db.proactive_state import count_escalations_on
from lyvure.plans.calendar import month_window
from lyvure.plans.limits import Capability
from tests.rehearsal.delivery import WAVE_PERIOD, Deliveries
from tests.rehearsal.fleet import GUILDS, Community, Fleet
from tests.rehearsal.metrics import Distribution
from tests.rehearsal.pressure import fill_direct
from tests.rehearsal.recovery import (
    erase_member,
    inspect_exports,
    maintain,
    prepare_retirements,
    purge_departure,
)
from tests.rehearsal.traffic import History, Work, traffic


async def exercise(
    run: Fleet,
    *,
    days: Sequence[int],
    saturate: Sequence[Community] = (),
    after_day: Callable[[Fleet, int], Awaitable[None]] | None = None,
) -> dict[str, dict[str, int | float]]:
    """Finish a concurrent wave before moving the clock.

    Notes
    -----
    Measure submission through completion, including queueing, for
    each job in the wave. The dashboard includes both read and apply.
    Digest and backfill are fleet-wide jobs. The final consistency
    checks are outside the per-flow observations. In saturation runs,
    ask measures the whole guild wave and member_request one callback.
    """
    elapsed: dict[str, Distribution] = defaultdict(Distribution)

    usage: Counter[date] = Counter()
    monthly: Counter[tuple[str, Community]] = Counter()
    delivered: Counter[Community] = Counter()

    async def direct(work: Work, g: Community) -> None:
        now = run.now()
        latency = elapsed["member_request"]
        if g in saturate:
            calls, private = await fill_direct(work, g, latency)
            run.counts["private"] += private
        else:
            start = perf_counter()
            await work.ask(g)
            latency.add(perf_counter() - start)
            calls = 1
        usage[now.date()] += calls
        delivered[g] += calls

    async def unsolicited(work: Work, g: Community) -> None:
        if await work.proactive(g, competing=g in saturate):
            delivered[g] += 1

    def submit(wave: asyncio.TaskGroup, name: str, action: Coroutine[Any, Any, object]) -> None:
        started = perf_counter()

        def done(_: asyncio.Future[object]) -> None:
            elapsed[name].add(perf_counter() - started)

        wave.create_task(action).add_done_callback(done)

    with traffic(run) as work, patch("lyvure.commands.privacy._last_request", {}):
        await asyncio.gather(*(work.seed(g) for g in GUILDS))
        await asyncio.gather(*(work.seed_care(g) for g in GUILDS))
        for day in days:
            delivered.clear()
            work.day = day
            await run.advance(day)
            # Overlap the first repeat join burst with deletion in every
            # active community and a full purge in the departed one.
            retiring = day == WAVE_PERIOD
            if retiring:
                await prepare_retirements(run)
            await asyncio.gather(*(work.bulletin(g) for g in GUILDS))
            delivery = Deliveries(run, work.client, day)
            history = History(work)
            await asyncio.gather(*(history.prepare(g) for g in GUILDS))
            async with asyncio.TaskGroup() as wave:
                submit(wave, "digest", delivery.tick())
                submit(wave, "digest", delivery.tick())
                submit(wave, "backfill", history.advance())
                if retiring:
                    submit(wave, "purge", purge_departure(run))
                    for g in GUILDS:
                        submit(wave, "erase", erase_member(work, g))
                for g in GUILDS:
                    submit(wave, "dashboard", run.check_dashboard(g, edit=True))
                    submit(wave, "ask", direct(work, g))
                    submit(wave, "proactive", unsolicited(work, g))
                    submit(wave, "capture", work.capture(g))
                    submit(wave, "care", work.care(g))
                    sub = run.subscriptions.get(g.index)
                    if sub is not None and sub.status == "active":
                        submit(wave, "sync", run.repeat_sync(g))
                    submit(wave, "facts", run.read_knowledge(g))
                    submit(wave, "joins", delivery.arrivals(g))
                    submit(wave, "preview", delivery.preview(g))
            await delivery.settle()
            await history.check()
            await asyncio.gather(*(work.check_index(g) for g in GUILDS))
            if retiring:
                await inspect_exports(run.db, run)
            period = month_window(run.now())
            for g in saturate:
                # The last slot has no preferred winner. The sum must
                # fill the allowance exactly, even after a plan change.
                limits = run.gate.safe_limits_for(g.id)
                available = max(0, limits.monthly_answers - monthly[period.first_day, g])
                posts = int(run.gate.allows(g.id, Capability.PROACTIVE))
                target = min(available, limits.daily_answers + posts)
                assert delivered[g] == target, (day, g.index, delivered[g], target)
                monthly[period.first_day, g] += target
                escalations = await count_escalations_on(
                    run.db, guild_id=g.id, day=run.now().date().isoformat()
                )
                assert escalations <= min(available, posts)
                spent = await count_month_answers(
                    run.db, guild_id=g.id, first_day=period.first_day, last_day=period.last_day
                )
                assert spent == monthly[period.first_day, g], (day, g.index, spent)
            await maintain(run, usage)
            if after_day is not None:
                await after_day(run, day)
    return {name: sample.report() for name, sample in elapsed.items()}
