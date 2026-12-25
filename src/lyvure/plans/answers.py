"""Whether a guild may spend a paid answer under its plan (Stufe 6a), before any slot.

The checks every answering trigger runs, in one place so /lyvure-ask and
proactive relief cannot disagree: the two cost brakes (lyvure.plans.cost_brake)
and the monthly quota. Preflight saves work. Only a reservation at the
actual point of consumption can spend the last shared slot.

Every function here fails closed: an exception while deciding reads as "no
paid answer" -- the free fallback for /lyvure-ask, silence for proactive relief --
never as permission.

Imports lyvure.billing, lyvure.config, lyvure.db and lyvure.plans.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

import aiosqlite

from lyvure.billing.entitlement import PlanTier
from lyvure.billing.plan_gate import PlanGate
from lyvure.config import Settings
from lyvure.db.ask_state import (
    AskCallAttempt,
    AskCallOutcome,
    acquire_ask_locked,
    count_month_answers,
    count_month_locked,
)
from lyvure.db.connection import connection_lock, utc_day, write_transaction
from lyvure.db.cross_guild_budget import BudgetExhausted, Ledger, require_capacity_locked
from lyvure.db.proactive_posts import hold_post_locked, settle_post
from lyvure.operations import Incident, alarms_for
from lyvure.plans.calendar import month_window
from lyvure.plans.cost_brake import free_brake_locked, month_brake_locked
from lyvure.plans.limits import Capability, PlanLimits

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
        MONTHLY_COST first, then FREE_DAILY_BUDGET, else NONE.
        Report the later reset when both lines are crossed.

    Raises
    ------
    Exception
        Whatever reading the ledgers raised; callers treat it as braked.
    """
    async with connection_lock(conn):
        return await answer_brake_locked(
            conn, gate, guild_id=guild_id, limits=limits, settings=settings, now=now
        )


async def answer_brake_locked(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    limits: PlanLimits,
    settings: Settings,
    now: datetime,
    reserving: bool = False,
) -> AnswerBrake:
    """Check both lines while holding the reservation transaction.

    Notes
    -----
    Read-only preflights may also call this under the connection lock.
    Only a check in the same transaction as the claim authorizes spending.
    """
    if await month_brake_locked(conn, guild_id=guild_id, limits=limits, settings=settings, now=now):
        return AnswerBrake.MONTHLY_COST
    if await free_brake_locked(
        conn,
        gate,
        limits=limits,
        budget_usd=settings.free_global_daily_budget_usd,
        now=now,
        reserving=reserving,
    ):
        alarms_for(conn).failed(Incident.FREE)
        return AnswerBrake.FREE_DAILY_BUDGET
    if limits.tier is PlanTier.FREE:
        alarms_for(conn).healthy(Incident.FREE)
    return AnswerBrake.NONE


async def claim_ask_on_plan(
    db: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    user_id: int,
    now: datetime,
    settings: Settings,
) -> tuple[PlanLimits, AskCallAttempt]:
    """Apply the latest committed plan and all budgets in one transaction.

    Notes
    -----
    An upgrade while waiting for the writer must supply the new allowance.
    Keep the order month, day, member even if an operator limit also applies.
    No model, network or Discord operation holds the lock.
    """
    window = month_window(now)
    async with write_transaction(db, immediate=True):
        limits = gate.safe_limits_for(guild_id)
        brake = await answer_brake_locked(
            db, gate, guild_id=guild_id, limits=limits, settings=settings, now=now, reserving=True
        )
        refusal = None
        if brake is AnswerBrake.MONTHLY_COST:
            refusal = AskCallOutcome.MONTH_CAP_REACHED
        elif brake is AnswerBrake.FREE_DAILY_BUDGET:
            refusal = AskCallOutcome.GUILD_CAP_REACHED
        else:
            try:
                await require_capacity_locked(
                    db, day=utc_day(now), ledger=Ledger.ASK, budget=settings
                )
            except BudgetExhausted:
                refusal = AskCallOutcome.GUILD_CAP_REACHED
        attempt = await acquire_ask_locked(
            db,
            guild_id=guild_id,
            user_id=user_id,
            guild_cap=limits.daily_answers,
            user_cap=limits.member_daily_answers,
            now=now,
            month_cap=limits.monthly_answers,
            month_days=(window.first_day, window.last_day),
            refusal=refusal,
        )
        return limits, attempt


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
        brake is engaged, and the month's answers (direct plus reserved) are below
        the plan's quota; otherwise the first check that refused, in that
        order. CHECK_FAILED on any exception. Never raises.

    Notes
    -----
    This is the cheap eligibility check. PostReservation competes with
    /lyvure-ask for the final slot under the same writer lock at handoff.
    Rejected answers release their slot. No transaction spans Discord I/O.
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


@dataclass
class PostReservation:
    """One monthly slot for a proactive delivery, including a card fallback.

    Notes
    -----
    Reserve only after model and checker approval. The immediate transaction
    serializes both answer paths. Recheck sources and human replies *after*
    acquiring the slot. Never keep a database lock during a Discord await.
    """

    db: aiosqlite.Connection
    gate: PlanGate
    settings: Settings
    guild_id: int
    _reservation: int | None = None
    reserved_at: datetime | None = None
    handed_off: bool = False
    withheld_reason: str | None = None

    async def acquire(self, now: datetime) -> bool:
        """Revalidate the plan and reserve once, before the final evidence check."""
        self.withheld_reason = None
        window = month_window(now)
        async with write_transaction(self.db, immediate=True):
            limits = self.gate.safe_limits_for(self.guild_id)
            if not limits.includes(Capability.PROACTIVE):
                self.withheld_reason = ProactiveAllowance.PLAN_EXCLUDES.value
                return False
            brake = await answer_brake_locked(
                self.db,
                self.gate,
                guild_id=self.guild_id,
                limits=limits,
                settings=self.settings,
                now=now,
            )
            if brake is not AnswerBrake.NONE:
                self.withheld_reason = ProactiveAllowance.COST_BRAKE.value
                return False
            count = await count_month_locked(
                self.db, self.guild_id, window.first_day, window.last_day
            )
            if self._reservation is not None and (
                self.reserved_at is None
                or month_window(self.reserved_at).first_day != window.first_day
            ):
                self.withheld_reason = "month_changed"
                return False
            # A fallback already owns its one pending slot in this period.
            if count + int(self._reservation is None) > limits.monthly_answers:
                self.withheld_reason = ProactiveAllowance.MONTHLY_QUOTA.value
                return False
            if self._reservation is not None:
                return True
            self._reservation = await hold_post_locked(self.db, guild_id=self.guild_id, now=now)
            self.reserved_at = now
        return True

    async def finish(self, *, posted: bool) -> None:
        """Return a known unused slot or confirm delivery before recording diagnostics."""
        if self._reservation is not None:
            await settle_post(
                self.db, guild_id=self.guild_id, reservation=self._reservation, posted=posted
            )
            self._reservation = None
