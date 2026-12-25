"""Reconcile competing direct and unsolicited answers against independent daily caps."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from decimal import Decimal
from typing import Final

from lyvure.billing import PlanTier
from lyvure.config import CrossGuildBudgetMode
from lyvure.db.ask_state import count_ask_calls_on, count_month_answers
from lyvure.db.connection import utc_day
from lyvure.db.cross_guild_budget import Ledger, cost_per_call_usd, get_cross_guild_status
from lyvure.db.proactive_state import count_escalations_on
from lyvure.plans.limits import Capability
from tests.rehearsal.fleet import GUILDS, Community, Fleet
from tests.rehearsal.traffic import MEMBERS, Work, traffic

_DIRECT: Final = Decimal(str(cost_per_call_usd(Ledger.ASK)))
_POST: Final = Decimal(str(cost_per_call_usd(Ledger.PROACTIVE)))
_EXACT: Final = 6
_FREE: Final = 2
_CEILING: Final = _EXACT * _DIRECT + _POST
_SCHEDULE: Final = ("exact", "warning", "mixed")


async def _day(work: Work, phase: str) -> dict[str, int]:
    """Exercise all guilds and validate the resulting charge vector.

    Notes
    -----
    Reserve one unsolicited answer first. On the exact day let direct
    questions fill every remaining slot. On the mixed day let both kinds
    compete. Check conservation independently of which order wins.
    """
    run = work.run
    day = utc_day(run.now())
    paid = {g for g in GUILDS if run.gate.allows(g.id, Capability.PROACTIVE)}
    free = {g for g in GUILDS if run.gate.plan_for(g.id).tier is PlanTier.FREE}
    first = next(g for g in GUILDS if g in paid)
    posts: set[Community] = set()
    private: set[Community] = set()
    prior = run.counts.copy()

    async def direct(g: Community) -> None:
        if await work.request(g, requester=g.id * MEMBERS + work.day):
            private.add(g)

    async def unsolicited(g: Community) -> None:
        message = await work.dispatch(g)
        if message.channel.sent:
            (sent,) = message.channel.sent
            g.assert_local(sent.visible_text())
            posts.add(g)

    await unsolicited(first)
    assert posts == {first}
    rest = [g for g in GUILDS if g != first]
    async with asyncio.TaskGroup() as wave:
        for g in GUILDS:
            wave.create_task(direct(g))
        if phase != "exact":
            for g in rest:
                wave.create_task(unsolicited(g))
    if phase == "exact":
        await asyncio.gather(*(unsolicited(g) for g in rest))

    for g in GUILDS:
        direct_count = await count_ask_calls_on(run.db, guild_id=g.id, day=day)
        held = await count_escalations_on(run.db, guild_id=g.id, day=day)
        spent = await count_month_answers(run.db, guild_id=g.id, first_day=day, last_day=day)
        assert direct_count == int(g not in private) and held == int(g in posts)
        assert spent == direct_count + held
    direct_calls = len(GUILDS) - len(private)
    counts = run.counts - prior
    assert counts["test/synthesis"] == counts["other/check"] == direct_calls + len(posts)
    status = await get_cross_guild_status(
        run.db, day=day, budget_usd=float(_CEILING), mode=run.settings.cross_guild_budget_mode
    )
    usd = direct_calls * _DIRECT + len(posts) * _POST
    assert Decimal(str(status.total_estimated_usd)) == usd
    assert posts <= paid
    if phase == "warning":
        assert status.over_budget and posts == paid
        assert private <= free and len(free - private) == _FREE
    else:
        assert not status.over_budget and 0 <= _CEILING - usd < min(_DIRECT, _POST)
        if phase == "exact":
            assert usd == _CEILING and posts == {first}
    return {"direct": direct_calls, "posts": len(posts), "private": len(private)}


async def shared_ceiling(run: Fleet) -> dict[str, dict[str, int]]:
    """Reuse the live writer and change only the synthetic caller policy at UTC rollover."""
    figures: dict[str, dict[str, int]] = {}
    for day, phase in enumerate(_SCHEDULE):
        await run.advance(day)
        warn = phase == "warning"
        settings = run.settings.model_copy(
            update={
                "cross_guild_budget_mode": CrossGuildBudgetMode.WARN
                if warn
                else CrossGuildBudgetMode.HARD,
                "cross_guild_daily_budget_usd": float(_CEILING),
                "free_global_daily_budget_usd": float(_DIRECT * _FREE)
                if warn
                else run.settings.free_global_daily_budget_usd,
            }
        )
        with traffic(replace(run, settings=settings)) as work:
            work.day = day
            if not day:
                await asyncio.gather(*(work.seed(g) for g in GUILDS))
            figures[phase] = await _day(work, phase)
    return figures
