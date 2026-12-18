"""Whether a guild may spend a paid answer under its plan (Stufe 6a), before any slot.

The checks every answering trigger runs, in one place so /aura-ask and
proactive relief cannot disagree: the two cost brakes (aura.plans.cost_brake)
and, for proactive relief, the monthly answer quota as a READ (the slot for
/aura-ask is the atomic INSERT in aura.db.ask_state instead).

Every function here fails closed: an exception while deciding reads as "no
paid answer" -- the free fallback for /aura-ask, silence for proactive relief --
never as permission.

Imports aura.billing, aura.config, aura.db and aura.plans.
"""

from __future__ import annotations

import logging
from datetime import datetime
from enum import StrEnum

import aiosqlite

from aura.billing.plan_gate import PlanGate
from aura.config import Settings
from aura.db.ask_state import count_month_answers
from aura.plans.calendar import month_window
from aura.plans.cost_brake import free_brake_engaged, month_brake_engaged
from aura.plans.limits import Capability, PlanLimits

logger = logging.getLogger(__name__)


class AnswerBrake(StrEnum):
    """Why a paid answer may not be spent, before any quota is consulted."""

    NONE = "none"
    FREE_DAILY_BUDGET = "free_daily_budget"
    MONTHLY_COST = "monthly_cost"


async def answer_brake(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    limits: PlanLimits,
    settings: Settings,
    now: datetime,
) -> AnswerBrake:
    """Return which cost brake, if any, stops a guild's paid answers right now.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate.
    guild_id
        The guild.
    limits
        Its plan limits.
    settings
        The brake settings.
    now
        Timezone-aware moment.

    Returns
    -------
    AnswerBrake
        FREE_DAILY_BUDGET first (it resets soonest), then MONTHLY_COST, else
        NONE.

    Raises
    ------
    Exception
        Whatever reading the ledgers raised; callers treat it as braked.
    """
    if await free_brake_engaged(
        conn,
        gate,
        limits=limits,
        budget_usd=settings.free_global_daily_budget_usd,
        now=now,
    ):
        return AnswerBrake.FREE_DAILY_BUDGET
    if await month_brake_engaged(
        conn, guild_id=guild_id, limits=limits, settings=settings, now=now
    ):
        return AnswerBrake.MONTHLY_COST
    return AnswerBrake.NONE


class ProactiveAllowance(StrEnum):
    """Whether proactive relief may escalate in a guild right now, and if not, why (6c)."""

    ALLOWED = "allowed"
    PLAN_EXCLUDES = "plan_excludes"
    COST_BRAKE = "cost_brake"
    MONTHLY_QUOTA = "monthly_quota"
    CHECK_FAILED = "check_failed"


async def proactive_allowance(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    settings: Settings,
    now: datetime,
) -> ProactiveAllowance:
    """Return whether proactive relief may escalate a message in this guild right now.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate.
    guild_id
        The guild.
    settings
        Loaded configuration.
    now
        Timezone-aware moment.

    Returns
    -------
    ProactiveAllowance
        ALLOWED only when the plan includes proactive relief, neither cost
        brake is engaged, and the month's answers (asked plus posted) are below
        the plan's quota; otherwise the first check that refused, in that
        order. CHECK_FAILED on any exception. Never raises.

    Notes
    -----
    A READ, not a claim: the quota is written when an answer is POSTED
    (aura.db.proactive_posts), because an escalation that is never posted must
    not count. So two answers whose checks ran before either was posted can
    both post at quota minus one -- a small overhang. It is bounded by the
    per-channel cooldown (PROACTIVE_COOLDOWN_SECONDS: one escalation per
    channel at a time) and the guild's PROACTIVE_DAILY_CAP, and in practice by
    the number of proactive channels whose grace periods end in the same
    seconds.
    """
    try:
        limits = gate.safe_limits_for(guild_id)
        if not limits.includes(Capability.PROACTIVE):
            return ProactiveAllowance.PLAN_EXCLUDES
        brake = await answer_brake(
            conn, gate, guild_id=guild_id, limits=limits, settings=settings, now=now
        )
        if brake is not AnswerBrake.NONE:
            return ProactiveAllowance.COST_BRAKE
        window = month_window(now)
        used = await count_month_answers(
            conn, guild_id=guild_id, first_day=window.first_day, last_day=window.last_day
        )
        if used < limits.monthly_answers:
            return ProactiveAllowance.ALLOWED
        return ProactiveAllowance.MONTHLY_QUOTA
    except Exception:
        logger.exception("Could not check a guild's proactive allowance; staying silent")
        return ProactiveAllowance.CHECK_FAILED


async def proactive_answer_allowed(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    settings: Settings,
    now: datetime,
) -> bool:
    """Report whether proactive relief may escalate a message in this guild right now.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate.
    guild_id
        The guild.
    settings
        Loaded configuration.
    now
        Timezone-aware moment.

    Returns
    -------
    bool
        True exactly when `proactive_allowance` returns ALLOWED. Never raises.
    """
    allowance = await proactive_allowance(conn, gate, guild_id=guild_id, settings=settings, now=now)
    return allowance is ProactiveAllowance.ALLOWED
