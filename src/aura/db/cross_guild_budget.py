"""The operator-wide brake across every daily-cap ledger (Phase 4a-2).

CLAUDE.md's own Open Items section named this gap before any code existed for
it: PROACTIVE_DAILY_CAP (and, since Phase 3a/3b/variant-indexing, its four
siblings -- EXTRACTION_DAILY_CAP, SUPERSESSION_DAILY_CAP, VARIANT_DAILY_CAP,
BACKFILL_DAILY_CAP) each bound one guild's worst-case daily spend, which is
the correct and complete answer when that guild brings its own OpenRouter key.
It stops being complete the moment many guilds share ONE operator-funded key --
which is exactly the shape Timur's flat-subscription plan needs -- because five
independent per-guild ceilings say nothing about their SUM.

Timur chose Option A from reports/phase-4a-multitenancy-audit.txt Section 4: a
flat, per-guild subscription price, not metered billing. That decision is what
shapes this module. A flat-fee operator does not need to know what any one
guild spent -- there is nothing to bill them individually for -- they need to
know whether TOTAL spend across every subscribed guild is still inside what
the subscription revenue actually covers. That is one number, not five, which
is why enforce_cross_guild_budget below combines every ledger into a
single estimate compared against a single budget, rather than giving each
ledger its own cross-guild ceiling the way the per-guild caps in config.py do.

**No new table, no new per-call cost measurement.** Every one of the five
ledgers already carries guild_id and a UTC day column (see
aura.db.{proactive,extraction,supersession,variant,backfill}_state) -- the
only new query this module needs is the SAME guarded COUNT those modules
already run, with the `WHERE guild_id = ?` clause dropped. Converting that
count into a dollar figure reuses the worst-case per-call cost each ledger's
own daily-cap field already documents in config.py, copied here as fixed
constants rather than measured per call -- a deliberately rough, conservative
brake for a single self-funded operator, not a billing system. See
_COST_PER_CALL_USD below for where each number comes from.

A sixth ledger joined later: /aura-ask's (aura.db.ask_state), the same shape,
counted the same way. At that call site a HARD-mode refusal is not a bare
refusal -- the asker gets the free, no-model answer (see aura.commands.ask).

**Two modes, WARN by default.** A crossed budget is logged loudly either way.
Only HARD mode actually refuses new calls, and only once the combined
estimate is already at or over budget -- checked before the call that would
add to it, so the call that would push the total over is the one refused.
WARN is the default for the same reason Timur gave for keeping the loosened
Phase 2b-3/2b-4 proactive thresholds rather than tightening them back down
(see CLAUDE.md's "Proactive Relief: Visibly Active by Design"): for a single
operator subsidizing a handful of guilds, an accidental total outage across
every one of them is a worse failure than an observed, correctable cost
overrun. See CrossGuildBudgetMode's own docstring.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from math import isfinite

import aiosqlite
from pydantic import BaseModel

from aura.config import CrossGuildBudgetMode
from aura.db.connection import connection_lock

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
    Produced by `get_cross_guild_status` below and consumed both by
    enforce_cross_guild_budget (to decide whether a new call may proceed) and
    by /aura-operator-budget -- the same numbers either way, so what
    enforcement acts on and what the operator is shown are never two different
    computations that could quietly disagree.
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
    Read-only: takes no slot, writes nothing. One cheap COUNT(*) query per ledger, each with no guild_id filter --
    the one structural difference from the per-guild counters each ledger
    module already exposes (count_escalations_on and its four siblings), which
    all filter on a specific guild_id. day is taken as a string produced by
    aura.db.connection.utc_day, matching every other ledger's own convention,
    so the caller's clock defines "today" rather than this function's.
    """
    if not isfinite(budget_usd) or budget_usd < 0:
        raise ValueError(f"budget_usd must be a finite number >= 0, got {budget_usd!r}")

    ledgers: list[LedgerSpend] = []
    async with connection_lock(conn):
        for ledger, (table, day_column) in _LEDGER_TABLES.items():
            # table and day_column come only from the fixed, hardcoded mapping
            # above -- never from a caller or from user input -- so building
            # this SQL string is safe despite not being parameterized itself;
            # `day` is still bound as a real parameter.
            query = f"SELECT {ledger_calls_expression(ledger)} FROM {table} WHERE {day_column} = ?"
            async with conn.execute(query, (day,)) as cursor:
                row = await cursor.fetchone()
            count = int(row[0]) if row else 0
            ledgers.append(
                LedgerSpend(
                    ledger=ledger,
                    call_count=count,
                    estimated_usd=count * _COST_PER_CALL_USD[ledger],
                )
            )

    total = sum(entry.estimated_usd for entry in ledgers)
    return CrossGuildBudgetStatus(
        day=day,
        ledgers=ledgers,
        total_estimated_usd=total,
        budget_usd=budget_usd,
        mode=mode,
    )


async def enforce_cross_guild_budget(
    conn: aiosqlite.Connection,
    *,
    day: str,
    budget_usd: float,
    mode: CrossGuildBudgetMode,
) -> bool:
    """Report whether a new call, at any of the ledgers, may proceed.

    Parameters
    ----------
    conn
        Open database connection.
    day
        A UTC day key as produced by `utc_day`.
    budget_usd
        The operator-wide ceiling.
    mode
        WARN logs a crossed budget and refuses nothing; HARD refuses.

    Returns
    -------
    bool
        True when the call may proceed. Always True in WARN mode. In HARD
        mode, False once today's combined estimate -- measured BEFORE this
        call -- is already at or above `budget_usd`, so the call that would
        tip the running total over the line is the one refused, not one after
        it.

    Raises
    ------
    ValueError
        If `budget_usd` is non-finite or negative, via
        `get_cross_guild_status`.

    Notes
    -----
    Writes nothing and claims no slot on any ledger's behalf. The caller is
    responsible for treating False exactly like its own ledger's
    DAILY_CAP_REACHED refusal -- drop, pause, or skip, per that call site's
    existing behaviour.

    Call this BEFORE the ledger's own per-guild try_acquire_*_slot -- the same
    "claim before spending" ordering every ledger already uses internally, one
    layer up. A crossed budget is logged loudly, at WARNING level, every time
    this is called while over budget, whichever mode is in force; see this
    module's own docstring on why WARN is the safer default for a single
    self-funded operator.

    Cheap by construction: one indexed COUNT(*) query per ledger, no joins, run only
    at the point a message, batch, candidate, fact, or backfill tick has
    already cleared every earlier, free gate and is about to claim a real
    per-guild spend slot -- never on Aura's hot path for traffic that would
    have been rejected anyway.

    KNOWN LIMITATION, deliberate and documented rather than silently accepted:
    this is a plain read, separate in time from the per-guild acquire it
    guards, NOT one atomic operation the way each ledger's own guarded INSERT
    is internally. Two calls for two different guilds racing at the exact
    same instant can both read the same "before" total and both be granted,
    each then claiming its own per-guild slot -- HARD mode can be overshot by
    genuinely concurrent traffic across guilds, proven in
    test_cross_guild_budget.py's own concurrency test. Closing this
    completely would mean holding one lock across every one of the five
    ledgers' acquire calls for the whole life of this check, which does not
    fit this module's own design constraint (reuse the five existing ledgers
    exactly as they are, no shared table, no rework of their internals) for a
    brake whose own spec calls for a rough, conservative estimate rather than
    cent-exact enforcement. The overshoot this can produce is bounded by how
    many guilds genuinely race within one instant, not unbounded -- at the
    "handful of test and community servers" scale CLAUDE.md names as Aura's
    realistic near-term footprint, that number is small. Revisit if real
    guild counts make this bound worth tightening.
    """
    status = await get_cross_guild_status(conn, day=day, budget_usd=budget_usd, mode=mode)
    if status.over_budget:
        logger.warning(
            "Cross-guild operator budget exceeded for UTC day %s: estimated $%.2f across "
            "all guilds against a $%.2f budget (mode=%s). Per ledger: %s",
            day,
            status.total_estimated_usd,
            budget_usd,
            mode,
            ", ".join(f"{entry.ledger}={entry.call_count}" for entry in status.ledgers),
        )
        if mode is CrossGuildBudgetMode.HARD:
            return False
    return True
