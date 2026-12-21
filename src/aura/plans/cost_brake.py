"""The two cost brakes of Stufe 6a: Free-wide per day, and one guild per month.

Both only ever stop ANSWERS -- /aura-ask falls back to the free fact list and
proactive relief stays silent. Capture, the digest and onboarding never stop
because of them.

**The Free-wide daily brake** (`free_brake_engaged`). The estimated spend of all
Free guilds together on the current UTC day, priced at each ledger's per-call
CEILING (aura.db.cross_guild_budget), against FREE_GLOBAL_DAILY_BUDGET_USD.
Once at or past it, every Free guild gets only the fallback until the next UTC
day; Pro and Pro Plus guilds are not affected. Always enforced while plans are
on -- it exists for the many-free-servers case nobody pays for. Which guilds
count as Free is the plan gate's answer at the moment of the check, so a guild
that upgraded mid-day stops counting at once.

**The monthly brake per guild** (`month_brake_engaged`). One guild's estimated
spend this UTC month, priced at TYPICAL per-call costs (PLAN_TYPICAL_COST_*),
against PLAN_COST_BRAKE_FACTOR times what its plan costs at full use. Past it,
the guild is in the fallback for the rest of the month and the operator gets
one alarm line. Typical rather than ceiling costs on purpose: the ceilings are
three to ten times the typical cost, so at ceiling prices a guild that simply
uses its plan in full would already read as several times its plan's cost and
be braked for doing nothing wrong. The brake is for a guild whose real usage is
far from the plan's model (a bug, an abuse), not for one that uses what it pays
for.

Both are reads; neither claims anything. Like the operator-wide brake, a
concurrent burst can overshoot by the calls that read before the line was
crossed; the per-guild daily caps bound that.

Imports aura.billing, aura.config, aura.db and aura.plans.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

import aiosqlite

from aura.billing.entitlement import PlanTier
from aura.billing.plan_gate import PlanGate
from aura.config import Settings
from aura.db.connection import connection_lock, utc_day
from aura.db.cross_guild_budget import (
    Ledger,
    cost_per_call_usd,
    ledger_calls_expression,
    ledger_table,
)
from aura.plans.calendar import month_window
from aura.plans.limits import PlanLimits

logger = logging.getLogger(__name__)

# How much of a guild ID the alarm line may carry (as aura.commands.ask).
_LOGGED_GUILD_ID_DIGITS: Final = 4


def _guild_label(guild_id: int) -> str:
    return f"{str(guild_id)[:_LOGGED_GUILD_ID_DIGITS]}…"


async def free_daily_spend_usd(
    conn: aiosqlite.Connection, gate: PlanGate, *, now: datetime
) -> float:
    """Return today's estimated spend of every guild currently on Free, in USD.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        Decides which guilds are on Free right now.
    now
        Timezone-aware moment; its UTC day is "today".

    Returns
    -------
    float
        Sum over all six ledgers of today's rows of Free guilds times each
        ledger's per-call ceiling.
    """
    day = utc_day(now)
    per_guild: dict[int, float] = {}
    async with connection_lock(conn):
        for ledger in Ledger:
            table, day_column = ledger_table(ledger)
            # Both names come from the fixed mapping in cross_guild_budget.
            query = (
                f"SELECT guild_id, {ledger_calls_expression(ledger)} FROM {table} "
                f"WHERE {day_column} = ? GROUP BY guild_id"
            )
            async with conn.execute(query, (day,)) as cursor:
                rows = await cursor.fetchall()
            for guild_id, count in rows:
                per_guild[int(guild_id)] = per_guild.get(int(guild_id), 0.0) + int(
                    count
                ) * cost_per_call_usd(ledger)
    return sum(
        spend
        for guild_id, spend in per_guild.items()
        if gate.safe_limits_for(guild_id).tier is PlanTier.FREE
    )


async def free_brake_engaged(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    limits: PlanLimits,
    budget_usd: float,
    now: datetime,
) -> bool:
    """Report whether a guild's answers stop because Free as a whole is over its daily budget.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate.
    limits
        The asking guild's limits; only a Free guild is ever braked.
    budget_usd
        FREE_GLOBAL_DAILY_BUDGET_USD.
    now
        Timezone-aware moment.

    Returns
    -------
    bool
        True for a Free guild while today's Free spend is at or past the
        budget (a budget of 0 brakes every Free answer).
    """
    if limits.tier is not PlanTier.FREE:
        return False
    spend = await free_daily_spend_usd(conn, gate, now=now)
    return spend >= budget_usd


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


async def guild_month_cost_eur(
    conn: aiosqlite.Connection, *, guild_id: int, settings: Settings, now: datetime
) -> float:
    """Return a guild's estimated spend this UTC month at typical per-call costs, in EUR.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.
    settings
        The PLAN_TYPICAL_COST_* settings.
    now
        Timezone-aware moment; its UTC month is counted.

    Returns
    -------
    float
        Sum of this month's rows in the answer, proactive, extraction,
        supersession, care and import ledgers, each times its typical cost. Fact
        variants are not part of any plan's model and are left out.
    """
    window = month_window(now)
    total = 0.0
    async with connection_lock(conn):
        for ledger, cost in _typical_costs(settings).items():
            table, day_column = ledger_table(ledger)
            query = (
                f"SELECT {ledger_calls_expression(ledger)} FROM {table} "
                f"WHERE guild_id = ? AND {day_column} BETWEEN ? AND ?"
            )
            async with conn.execute(query, (guild_id, window.first_day, window.last_day)) as cursor:
                row = await cursor.fetchone()
            total += (int(row[0]) if row else 0) * cost
    return total


@dataclass
class MonthBrakeAlarm:
    """Logs the operator alarm once per guild per month (per process).

    Attributes
    ----------
    raised
        (guild ID, month's first day) pairs already alarmed.
    """

    raised: set[tuple[int, str]] = field(default_factory=set)

    def note(self, *, guild_id: int, month: str, cost_eur: float, threshold_eur: float) -> bool:
        """Log the alarm line unless it was logged for this guild this month.

        Parameters
        ----------
        guild_id
            The braked guild (only its first digits are logged).
        month
            The month's first day key.
        cost_eur, threshold_eur
            The estimate and the line it crossed.

        Returns
        -------
        bool
            Whether this call logged.
        """
        key = (guild_id, month)
        if key in self.raised:
            return False
        self.raised.add(key)
        logger.error(
            "Monthly cost brake: guild %s is estimated at EUR %.2f this month against "
            "a line of EUR %.2f; its AI answers fall back to the fact list until the "
            "month ends. Capture continues. Logged once per guild and month.",
            _guild_label(guild_id),
            cost_eur,
            threshold_eur,
        )
        return True


# The one alarm every call site shares for the process's life.
MONTH_BRAKE_ALARM: Final = MonthBrakeAlarm()


async def month_brake_engaged(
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
    threshold = settings.plan_cost_brake_factor * limits.full_use_cost_eur
    cost = await guild_month_cost_eur(conn, guild_id=guild_id, settings=settings, now=now)
    if cost <= threshold:
        return False
    MONTH_BRAKE_ALARM.note(
        guild_id=guild_id,
        month=month_window(now).first_day,
        cost_eur=cost,
        threshold_eur=threshold,
    )
    return True
