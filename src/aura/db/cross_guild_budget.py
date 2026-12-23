"""Price every daily reservation in the transaction that records it.

Both modes serialize writers before reading all seven indexed ledgers.
In HARD a proposed call, including a retry, must fit the estimated UTC budget.
WARN uses the same snapshot and logging without refusing work. These are
fixed charges for admission control, independent of provider invoices.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from enum import StrEnum
from math import isfinite
from typing import Final, Protocol
from weakref import WeakKeyDictionary

import aiosqlite
from pydantic import BaseModel

from aura.config import CrossGuildBudgetMode
from aura.db.connection import connection_lock, write_transaction

logger = logging.getLogger(__name__)


class Ledger(StrEnum):
    """The per-guild daily-cap ledgers, named the way call sites already do."""

    PROACTIVE = "proactive"
    EXTRACTION = "extraction"
    SUPERSESSION = "supersession"
    VARIANT = "variant"
    BACKFILL = "backfill"
    # Added after Phase 4a-2, when /aura-ask got a ledger of its own (see
    # aura.db.ask_state). The brake's design did not change; it simply has one
    # more table to count.
    ASK = "ask"
    # Stufe 6h: the knowledge-care scan's judge calls (aura.care.scan). The
    # same call as SUPERSESSION, sharing its per-guild daily number, but its
    # own table, so an operator can see which of the two spent it.
    CARE = "care"


# (table, UTC-day column) for each ledger. Copied from the INSERT statements in
# aura.db.{proactive,extraction,supersession,variant,backfill}_state rather
# than imported from them, because those modules expose typed acquire/count
# functions, not their raw table names -- and a raw table name is all a
# cross-guild COUNT needs.
_LEDGER_TABLES: dict[Ledger, tuple[str, str]] = {
    Ledger.PROACTIVE: ("proactive_escalations", "escalation_day"),
    Ledger.EXTRACTION: ("extraction_calls", "call_day"),
    Ledger.SUPERSESSION: ("supersession_calls", "call_day"),
    Ledger.VARIANT: ("variant_calls", "call_day"),
    Ledger.BACKFILL: ("backfill_calls", "call_day"),
    Ledger.ASK: ("ask_calls", "call_day"),
    Ledger.CARE: ("care_calls", "call_day"),
}

# Rough, conservative worst-case USD cost per row -- copied as numbers from the
# reasoning already written out beside each ledger's own daily-cap field in
# config.py, not re-measured here. Kept in this one dict, beside the table
# mapping above, specifically so the two age together rather than drifting the
# way EXTRACTION_DEDUP_SIMILARITY_THRESHOLD's comment once silently did (it
# hardcoded "0.70" and went stale when the field was recalibrated to 0.60
# elsewhere -- see that field's own comment in config.py for the incident).
_COST_PER_CALL_USD: dict[Ledger, float] = {
    # Stufe 6a: every figure below except VARIANT is the CEILING of one call of
    # that kind with the models in use today, at list price and with the
    # largest prompt the call can have (every input at its cut, the output at
    # its *_MAX_OUTPUT_TOKENS bound). The earlier figures were typical costs at
    # Haiku's prices; a brake priced at typical cost lets the real total run
    # past the budget whenever calls are larger than typical.
    #
    # One eligible proactive escalation: the proactive answer call plus its
    # check, at the largest fact context and the message cut to
    # PLAN_MESSAGE_PROMPT_CHARS.
    Ledger.PROACTIVE: 0.0173,
    # One distillation call over a full EXTRACTION_BATCH_MAX_MESSAGES batch.
    Ledger.EXTRACTION: 0.0078,
    # One supersession-judge call at its output bound.
    Ledger.SUPERSESSION: 0.0095,
    # VARIANT_DAILY_CAP's own comment calls the cost "negligible" without
    # giving a figure (variant generation runs at human click-speed, not
    # message speed, so the realistic per-day total is small regardless of
    # this constant). One episode is a generation call plus an independent
    # audit call, both short prompts -- priced as a small non-zero figure, so
    # this module's math never silently drops a ledger to nothing. Unchanged
    # by Stufe 6a.
    Ledger.VARIANT: 0.002,
    # Backfill spends the SAME distillation call extraction does.
    Ledger.BACKFILL: 0.0078,
    # One /aura-ask row: the answer call plus its check, with every fact at
    # the 1,000-character cut and the question at its cut.
    Ledger.ASK: 0.0158,
    # The care scan asks the same supersession judge, with the same prompt and
    # output bound, about two facts instead of a fact and a candidate.
    Ledger.CARE: 0.0095,
}


def cost_per_call_usd(ledger: Ledger) -> float:
    """Return the per-call ceiling the brake prices one row of a ledger at.

    Parameters
    ----------
    ledger
        Which ledger.

    Returns
    -------
    float
        USD; see `_COST_PER_CALL_USD` for where each figure comes from.
    """
    return _COST_PER_CALL_USD[ledger]


# What one ledger row counts as, in calls. A row is one call everywhere except
# proactive relief since Stufe 6g, whose slot may carry one more answer call
# (the bounded retry, proactive_escalations.extra_answer_calls) -- priced at a
# whole row, which overstates the retry (no second check) on purpose.
_CALLS_EXPRESSION: dict[Ledger, str] = {
    Ledger.PROACTIVE: "COUNT(*) + COALESCE(SUM(extra_answer_calls), 0)",
}


def ledger_calls_expression(ledger: Ledger) -> str:
    """Return the SQL aggregate that counts a ledger's calls over its matching rows.

    Parameters
    ----------
    ledger
        Which ledger.

    Returns
    -------
    str
        A fixed aggregate expression from this module: "COUNT(*)" for every
        ledger except PROACTIVE, which adds its rows' extra answer calls.
    """
    return _CALLS_EXPRESSION.get(ledger, "COUNT(*)")


def ledger_table(ledger: Ledger) -> tuple[str, str]:
    """Return a ledger's table and its UTC-day column.

    Parameters
    ----------
    ledger
        Which ledger.

    Returns
    -------
    tuple[str, str]
        (table name, day column), both fixed names from this module.
    """
    return _LEDGER_TABLES[ledger]


def ledger_count(ledger: Ledger, *, guild: bool = True, month: bool = False) -> str:
    """Return one scalar count over fixed, indexed ledger ranges.

    Notes
    -----
    A removed target cannot refund a call. Sum the two counts rather
    than streaming a union of every row through the interpreter. Only
    fixed internal SQL fragments are interpolated.
    """
    table, day = ledger_table(ledger)
    scope = "guild_id=:guild AND " if guild else ""
    period = "BETWEEN :first AND :last" if month else "=:day"
    condition = f"{scope}{day} {period}"
    count = f"(SELECT {ledger_calls_expression(ledger)} FROM {table} WHERE {condition})"
    if ledger in (Ledger.SUPERSESSION, Ledger.VARIANT):
        return f"({count} + (SELECT COUNT(*) FROM detached_calls WHERE {condition} AND purpose='{ledger.value}'))"
    return count


class LedgerSpend(BaseModel):
    """One ledger's cross-guild call count and rough estimated spend for one UTC day.

    Attributes
    ----------
    ledger
        Which ledger this describes.
    call_count
        Rows in that ledger's table for the day, across ALL guilds.
    estimated_usd
        `call_count` times that ledger's worst-case per-call cost. Rough and
        deliberately conservative; see `_COST_PER_CALL_USD`.
    """

    ledger: Ledger
    call_count: int
    estimated_usd: float


class CrossGuildBudgetStatus(BaseModel):
    """The operator-wide picture for one UTC day.

    Attributes
    ----------
    day
        The UTC day key these numbers describe.
    ledgers
        One entry per `Ledger`, in enum order.
    total_estimated_usd
        The sum across every ledger.
    budget_usd
        The operator-wide ceiling the total is compared against.
    mode
        Whether crossing the budget warns or refuses.

    Notes
    -----
    The operator view and the reservation guard use the same snapshot
    query and decimal prices. This report alone never authorizes a call.
    """

    day: str
    ledgers: list[LedgerSpend]
    total_estimated_usd: float
    budget_usd: float
    mode: CrossGuildBudgetMode

    @property
    def over_budget(self) -> bool:
        """Report whether the combined estimate has cleared the operator's budget.

        Returns
        -------
        bool
            True when `total_estimated_usd` is strictly greater than
            `budget_usd`. Strictly greater, so a budget of 0 with no spend is
            not "over".
        """
        return self.total_estimated_usd > self.budget_usd


async def get_cross_guild_status(
    conn: aiosqlite.Connection,
    *,
    day: str,
    budget_usd: float,
    mode: CrossGuildBudgetMode,
) -> CrossGuildBudgetStatus:
    """Read today's cross-guild call count and rough estimated spend.

    Parameters
    ----------
    conn
        Open database connection.
    day
        A UTC day key as produced by `utc_day`, matching every ledger's own
        convention, so the caller's clock defines "today".
    budget_usd
        The operator-wide ceiling to report the total against. Must be finite
        and non-negative.
    mode
        Carried through onto the result; this function never enforces.

    Returns
    -------
    CrossGuildBudgetStatus
        Every ledger's count and estimate, plus the combined total.

    Raises
    ------
    ValueError
        If `budget_usd` is non-finite or negative.

    Notes
    -----
    One snapshot, indexed by day. Neither reserves nor authorizes a call.
    """
    if not isfinite(budget_usd) or budget_usd < 0:
        raise ValueError(f"budget_usd must be a finite number >= 0, got {budget_usd!r}")

    async with connection_lock(conn):
        counts, total = await _snapshot(conn, day)
    return CrossGuildBudgetStatus(
        day=day,
        ledgers=[
            LedgerSpend(
                ledger=ledger, call_count=count, estimated_usd=float(_PRICES[ledger] * count)
            )
            for ledger, count in counts.items()
        ],
        total_estimated_usd=float(total),
        budget_usd=budget_usd,
        mode=mode,
    )


class BudgetPolicy(Protocol):
    """The common budget fields on Settings and ProactiveGateConfig."""

    @property
    def cross_guild_daily_budget_usd(self) -> float: ...

    @property
    def cross_guild_budget_mode(self) -> CrossGuildBudgetMode: ...


class BudgetExhausted(Exception):
    """The next reservation would exceed the operator's HARD limit."""


_PRICES: Final = {ledger: Decimal(str(rate)) for ledger, rate in _COST_PER_CALL_USD.items()}
_COUNTS_SQL: Final = "SELECT " + ", ".join(
    ledger_count(ledger, guild=False) for ledger in _LEDGER_TABLES
)


async def _snapshot(conn: aiosqlite.Connection, day: str) -> tuple[dict[Ledger, int], Decimal]:
    """Read all daily ranges in one worker round trip under the connection lock."""
    [row] = await conn.execute_fetchall(_COUNTS_SQL, {"day": day})
    counts = dict(zip(_LEDGER_TABLES, map(int, row), strict=True))
    total = sum((_PRICES[ledger] * n for ledger, n in counts.items()), Decimal(0))
    return counts, total


@asynccontextmanager
async def budgeted_write(
    conn: aiosqlite.Connection, *, day: str, ledger: Ledger, budget: BudgetPolicy | None
) -> AsyncIterator[None]:
    """Commit one guarded ledger mutation, or roll back on every failure.

    Parameters
    ----------
    conn
        Idle connection. The caller must not hold its lock or commit inside.
    day, ledger
        UTC partition and price of the row to be claimed.
    budget
        Settings or gate policy. None for isolated ledger operations only.

    Raises
    ------
    BudgetExhausted
        In HARD mode when the projected decimal sum exceeds the ceiling.

    Notes
    -----
    BEGIN IMMEDIATE excludes other SQLite writers before the snapshot.
    The local lock alone cannot protect separate connections. The guarded
    guild write and its counters finish before commit. No model I/O here.
    """
    async with write_transaction(conn, immediate=budget is not None):
        if budget is not None:
            await require_capacity_locked(conn, day=day, ledger=ledger, budget=budget)
        yield


# Two dates per open writer at most. Only reporting is conditional, never enforcement.
_LAST_WARNING: Final[WeakKeyDictionary[aiosqlite.Connection, dict[CrossGuildBudgetMode, str]]] = (
    WeakKeyDictionary()
)


async def require_capacity_locked(
    conn: aiosqlite.Connection, *, day: str, ledger: Ledger, budget: BudgetPolicy
) -> None:
    """Check the projected daily spend under the caller's immediate transaction.

    Notes
    -----
    A caller combining multiple limits may still need to report a later
    reset than tomorrow. Sharing this check keeps that decision atomic.
    """
    limit = budget.cross_guild_daily_budget_usd
    mode = budget.cross_guild_budget_mode
    if not isfinite(limit) or limit < 0:
        raise ValueError("budget_usd must be finite and non-negative")
    counts, spent = await _snapshot(conn, day)
    projected = spent + _PRICES[ledger]
    if projected > Decimal(str(limit)):
        notified = _LAST_WARNING.setdefault(conn, {})
        if notified.get(mode, "") < day:
            notified[mode] = day
            logger.warning(
                "Cross-guild operator budget exceeded for UTC day %s with next %s "
                "(mode=%s, projected=$%s, limit=$%s). Per ledger: %s. "
                "Review counters before the next UTC reset.",
                day,
                ledger,
                mode,
                projected,
                limit,
                ", ".join(f"{key}={value}" for key, value in counts.items()),
            )
        if mode is CrossGuildBudgetMode.HARD:
            raise BudgetExhausted


async def blocked_ledgers(
    conn: aiosqlite.Connection, *, day: str, budget: BudgetPolicy
) -> frozenset[Ledger]:
    """Report which next calls would be refused, without reserving or alarming.

    Notes
    -----
    Read all ledgers together. A warning-only configuration never pauses a
    feature. A server check returns no amounts or information about other servers.
    """
    if budget.cross_guild_budget_mode is not CrossGuildBudgetMode.HARD:
        return frozenset()
    async with connection_lock(conn):
        return await blocked_ledgers_locked(conn, day=day, budget=budget)


async def blocked_ledgers_locked(
    conn: aiosqlite.Connection, *, day: str, budget: BudgetPolicy
) -> frozenset[Ledger]:
    """Read the projected refusals under the caller's operation lock."""
    if budget.cross_guild_budget_mode is not CrossGuildBudgetMode.HARD:
        return frozenset()
    _, spent = await _snapshot(conn, day)
    limit = Decimal(str(budget.cross_guild_daily_budget_usd))
    return frozenset(ledger for ledger, price in _PRICES.items() if spent + price > limit)
