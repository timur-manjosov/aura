"""The two cost brakes of Stufe 6a: Free-wide per day, and one guild per month.

Both only ever stop ANSWERS -- /lyvure-ask falls back to the free fact list and
proactive relief stays silent. Capture, the digest and onboarding never stop
because of them.

**The Free-wide daily brake** (`free_brake_locked`). The estimated spend of all
Free guilds together on the current UTC day, priced at each ledger's per-call
CEILING (lyvure.db.cross_guild_budget), against FREE_GLOBAL_DAILY_BUDGET_USD.
When the next call would exceed it, Free gets only the fallback until the next UTC
day; Pro and Pro Plus guilds are not affected. Always enforced while plans are
on -- it exists for the many-free-servers case nobody pays for. Which guilds
count as Free is the plan gate's answer at the moment of the check, so a guild
that upgraded mid-day stops counting at once.

**The monthly brake per guild** (`month_brake_locked`). One guild's estimated
spend this UTC month, priced at TYPICAL per-call costs (PLAN_TYPICAL_COST_*),
against PLAN_COST_BRAKE_FACTOR times what its plan costs at full use. Past it,
the guild is in the fallback for the rest of the month and the operator gets
one alarm line. Typical rather than ceiling costs on purpose: the ceilings are
three to ten times the typical cost, so at ceiling prices a guild that simply
uses its plan in full would already read as several times its plan's cost and
be braked for doing nothing wrong. The brake is for a guild whose real usage is
far from the plan's model (a bug, an abuse), not for one that uses what it pays
for.

A slot checks the active brakes inside its write transaction. The Free line
includes the next call. The monthly alarm describes actual estimates to date,
so equality is allowed and the first call above the line starts the fallback.

Imports lyvure.billing, lyvure.config, lyvure.db and lyvure.plans.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Final

import aiosqlite

from lyvure.billing.entitlement import PlanTier
from lyvure.billing.plan_gate import PlanGate
from lyvure.config import Settings
from lyvure.cooldown_stamps import member_bucket
from lyvure.db import daily_volume
from lyvure.db.connection import connection_lock, utc_day
from lyvure.db.cross_guild_budget import (
    Ledger,
    cost_per_call_usd,
    ledger_count,
)
from lyvure.plans.calendar import month_window
from lyvure.plans.limits import PlanLimits

logger = logging.getLogger(__name__)

_CEILINGS: Final = {item: Decimal(str(cost_per_call_usd(item))) for item in Ledger}


async def _free_spend_locked(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    now: datetime,
    *,
    cached: bool = False,
    stop_above: Decimal | None = None,
) -> Decimal:
    """Sum dollar ceilings under the caller's connection lock.

    Notes
    -----
    Use the original ledgers for reports. An admission may stop as soon
    as a partial sum exceeds its limit. The current plan decides which
    charges count, even when reusing transaction-local units.
    """
    guild: int | None = None
    free = False
    total = Decimal(0)
    day = utc_day(now)
    query = daily_volume.BY_GUILD if cached else daily_volume.DAILY_COUNTS
    async with conn.execute(query, {"day": day}) as cursor:
        async for ident, ledger, count in cursor:
            if guild != ident:
                guild = int(ident)
                free = gate.safe_limits_for(guild).tier is PlanTier.FREE
            if free:
                total += _CEILINGS[Ledger(ledger)] * int(count)
                if stop_above is not None and total > stop_above:
                    break
    return total


async def free_daily_spend_usd(
    conn: aiosqlite.Connection, gate: PlanGate, *, now: datetime
) -> float:
    """Return a display estimate. Reservations use the exact decimal sum."""
    async with connection_lock(conn):
        return float(await _free_spend_locked(conn, gate, now))


async def free_brake_locked(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    limits: PlanLimits,
    budget_usd: float,
    now: datetime,
    reserving: bool = False,
) -> bool:
    """Include the next Free call under the reservation lock.

    Notes
    -----
    Only direct queries can spend answer budget on Free. The next
    whole reservation must fit, including its check.
    """
    if limits.tier is not PlanTier.FREE:
        return False
    limit = Decimal(str(budget_usd)) - _CEILINGS[Ledger.ASK]
    counts = await daily_volume.reserved_counts_locked(conn, utc_day(now)) if reserving else None
    if counts is not None:
        # Free is a subset of all charges. When even that upper bound
        # fits, no plan decisions are necessary to admit this request.
        ceiling = sum((_CEILINGS[key] * units for key, units in counts.items()), Decimal(0))
        if ceiling <= limit:
            return False
    spent = await _free_spend_locked(conn, gate, now, cached=counts is not None, stop_above=limit)
    return spent > limit


def _typical_costs(settings: Settings) -> dict[Ledger, float]:
    return {
        Ledger.ASK: settings.plan_typical_cost_ask_eur,
        Ledger.PROACTIVE: settings.plan_typical_cost_proactive_eur,
        Ledger.EXTRACTION: settings.plan_typical_cost_extraction_eur,
        Ledger.SUPERSESSION: settings.plan_typical_cost_supersession_eur,
        # The care scan's judge is the supersession call (Stufe 6h).
        Ledger.CARE: settings.plan_typical_cost_supersession_eur,
        Ledger.BACKFILL: settings.plan_typical_cost_import_eur,
    }


def month_threshold_eur(settings: Settings, limits: PlanLimits) -> Decimal:
    """Apply the configured factor once to the plan's one-month reference."""
    return Decimal(str(limits.full_use_cost_eur)) * Decimal(str(settings.plan_cost_brake_factor))


async def _month_cost_locked(
    conn: aiosqlite.Connection, *, guild_id: int, settings: Settings, now: datetime
) -> Decimal:
    """Price all applicable counters from one snapshot in euros.

    Notes
    -----
    One indexed range per counter. Retries affect cost even when nothing
    is posted. Never mix daily USD ceilings into the monthly EUR estimate.
    """
    rates = _typical_costs(settings)
    window = month_window(now)
    query = "SELECT " + ", ".join(ledger_count(item, month=True) for item in rates)
    [row] = await conn.execute_fetchall(
        query, {"guild": guild_id, "first": window.first_day, "last": window.last_day}
    )
    return sum(
        (Decimal(str(rate)) * int(count) for rate, count in zip(rates.values(), row, strict=True)),
        Decimal(0),
    )


async def guild_month_cost_eur(
    conn: aiosqlite.Connection, *, guild_id: int, settings: Settings, now: datetime
) -> float:
    """Report the monthly estimate for display only."""
    async with connection_lock(conn):
        return float(await _month_cost_locked(conn, guild_id=guild_id, settings=settings, now=now))


async def month_above_line(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    limits: PlanLimits,
    settings: Settings,
    now: datetime,
) -> bool:
    """Read the exact monthly brake for the plan display without logging."""
    async with connection_lock(conn):
        return await month_above_line_locked(
            conn, guild_id=guild_id, limits=limits, settings=settings, now=now
        )


async def month_above_line_locked(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    limits: PlanLimits,
    settings: Settings,
    now: datetime,
) -> bool:
    """Compare exact costs without rejoining the queue between related counters.

    Notes
    -----
    Use the same strict threshold as admission. Opening the dashboard
    must never emit a spending incident.
    """
    cost = await _month_cost_locked(conn, guild_id=guild_id, settings=settings, now=now)
    return cost > month_threshold_eur(settings, limits)


_MAX_ALARM_WINDOWS: Final = 10_000


@dataclass
class MonthBrakeAlarm:
    """Logs the operator alarm once per guild per month (per process).

    Attributes
    ----------
    raised
        (process-local bucket, month's first day) pairs already alarmed.
    """

    capacity: int = _MAX_ALARM_WINDOWS
    raised: OrderedDict[tuple[int, str], None] = field(default_factory=OrderedDict)

    def note(self, *, guild_id: int, month: str, cost_eur: float, threshold_eur: float) -> bool:
        """Log the alarm line unless it was logged for this guild this month.

        Parameters
        ----------
        guild_id
            Used only for the in-memory cooldown.
        month
            The month's first day key.
        cost_eur, threshold_eur
            The estimate and the line it crossed.

        Returns
        -------
        bool
            Whether this call logged.
        """
        key = (member_bucket(guild_id), month)
        if key in self.raised:
            return False
        self.raised[key] = None
        while len(self.raised) > self.capacity:
            self.raised.popitem(last=False)
        logger.error(
            "Monthly cost brake. Estimated EUR %.2f for one guild against EUR %.2f. "
            "Answers fall back to the fact list until month end. Capture continues. "
            "Check per-plan estimates.",
            cost_eur,
            threshold_eur,
        )
        return True


# The one alarm every call site shares for the process's life.
MONTH_BRAKE_ALARM: Final = MonthBrakeAlarm()


async def month_brake_locked(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    limits: PlanLimits,
    settings: Settings,
    now: datetime,
) -> bool:
    """Report whether a guild's answers stop for the rest of the month because of its cost.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.
    limits
        Its plan limits (their full-use cost sets the line).
    settings
        PLAN_COST_BRAKE_FACTOR and the typical costs.
    now
        Timezone-aware moment.

    Returns
    -------
    bool
        True when the month's estimate is above PLAN_COST_BRAKE_FACTOR times
        the plan's full-use cost. The first such answer per guild and month
        raises the operator alarm.
    """
    threshold = month_threshold_eur(settings, limits)
    cost = await _month_cost_locked(conn, guild_id=guild_id, settings=settings, now=now)
    if cost <= threshold:
        return False
    MONTH_BRAKE_ALARM.note(
        guild_id=guild_id,
        month=month_window(now).first_day,
        cost_eur=float(cost),
        threshold_eur=float(threshold),
    )
    return True
