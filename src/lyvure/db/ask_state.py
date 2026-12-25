"""Durable budget protection for /lyvure-ask: the per-guild and per-member daily caps.

The sixth instance of the ledger shape lyvure.db.proactive_state introduced and
lyvure.db.{extraction,supersession,variant,backfill}_state repeat: one append-only
table (ask_calls, see schema.sql), one guarded INSERT that re-checks every
ceiling at write time, a stored UTC day key, no in-memory state. The UTC day
boundary and the reasons for it are documented once, in lyvure.db.proactive_state.

**Two ceilings, one statement.** Unlike its siblings, this ledger bounds two
things at once: the guild's daily total, and -- on the Free plan -- each
member's share of it, so one member cannot spend a whole server's allowance.
Both live in the same INSERT's WHERE clause, so neither can be checked
separately from the write, and a refusal never takes a slot from either.

**One answer, one slot.** Reserve the synthesis and its independent
check together. Unusable or uncited replies do not get a second call.
The caller selects plan limits through the billing plan gate, never here.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from enum import StrEnum
from typing import Final

import aiosqlite
from pydantic import BaseModel

from lyvure.db.connection import connection_lock, on_worker_locked, utc_day, utc_iso
from lyvure.db.cross_guild_budget import BudgetPolicy, Ledger, budgeted_write

# One statement that checks both ceilings and writes the row, so the checks
# cannot be separated from the write even by a second process sharing the
# database file.
_ACQUIRE_ASK_SLOT_SQL: Final = """
INSERT INTO ask_calls (guild_id, user_id, created_at, call_day)
SELECT ?, ?, ?, ?
WHERE (
        SELECT COUNT(*) FROM ask_calls
        WHERE guild_id = ? AND call_day = ?
    ) < ?
  AND (
        SELECT COUNT(*) FROM ask_calls
        WHERE guild_id = ? AND call_day = ? AND user_id = ?
    ) < ?
"""

# Stufe 6a (PLAN_TIERS_ENABLED): the same statement with the monthly answer
# quota as a third ceiling. The month counts this ledger's rows AND the
# proactive handoffs (proactive_posts), both by UTC day key, so
# one statement re-checks all three ceilings at write time.
_ACQUIRE_ASK_SLOT_WITH_MONTH_SQL: Final = (
    _ACQUIRE_ASK_SLOT_SQL
    + """
  AND (
        (SELECT COUNT(*) FROM ask_calls
         WHERE guild_id = ? AND call_day BETWEEN ? AND ?)
      + (SELECT COUNT(*) FROM proactive_posts
         WHERE guild_id = ? AND post_day BETWEEN ? AND ?)
    ) < ?
"""
)

_COUNT_MONTH_SQL: Final = """
SELECT
    (SELECT COUNT(*) FROM ask_calls WHERE guild_id = ? AND call_day BETWEEN ? AND ?)
  + (SELECT COUNT(*) FROM proactive_posts WHERE guild_id = ? AND post_day BETWEEN ? AND ? {filter_pending})
"""

_COUNT_GUILD_SQL: Final = "SELECT COUNT(*) FROM ask_calls WHERE guild_id = ? AND call_day = ?"
_COUNT_USER_SQL: Final = (
    "SELECT COUNT(*) FROM ask_calls WHERE guild_id = ? AND call_day = ? AND user_id = ?"
)

# Mirrors MAX_DAILY_CAP in the other five ledgers, for the same reason: the
# value is bound into SQL, and sqlite3 refuses a Python int that does not fit a
# signed 64-bit integer, so a value past this would raise on every question
# instead of being refused once where an operator can see it.
MAX_DAILY_CAP: Final = 1_000_000


class AskCallOutcome(StrEnum):
    """Whether a paid /lyvure-ask answer was allowed to spend, and which ceiling refused it."""

    GRANTED = "granted"
    GUILD_CAP_REACHED = "guild_cap_reached"
    USER_CAP_REACHED = "user_cap_reached"
    # Stufe 6a: the monthly answer quota. Only reported when a month cap was
    # passed in (PLAN_TIERS_ENABLED on).
    MONTH_CAP_REACHED = "month_cap_reached"


class AskCallAttempt(BaseModel):
    """The result of one attempt to claim a /lyvure-ask slot, with the state behind it.

    Attributes
    ----------
    outcome
        Whether the slot was granted, and which ceiling refused it if not.
        When both ceilings are full, the guild's is reported: it is the one
        that would still refuse every other member too.
    guild_count
        Paid answers this guild has spent on this UTC day, INCLUDING this
        attempt when it was granted.
    user_count
        The same, for this member in this guild.
    guild_cap
        The guild ceiling the count was measured against.
    user_cap
        The member ceiling, or None when the plan has no per-member ceiling.
    month_count
        AI answers this guild has spent this UTC month (direct claims and
        proactive reservations), including this attempt when granted; None when no
        month cap was given.
    month_cap
        The monthly ceiling, or None when none was given.
    """

    outcome: AskCallOutcome
    guild_count: int
    user_count: int
    guild_cap: int
    user_cap: int | None
    month_count: int | None = None
    month_cap: int | None = None

    @property
    def granted(self) -> bool:
        """Report whether this attempt actually took a slot from the budget.

        Returns
        -------
        bool
            True only for a GRANTED outcome.
        """
        return self.outcome is AskCallOutcome.GRANTED


async def count_ask_calls_on(
    conn: aiosqlite.Connection, *, guild_id: int, day: str, user_id: int | None = None
) -> int:
    """Return how many paid /lyvure-ask answers a guild, or one member in it, spent on a UTC day.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild whose ledger to count.
    day
        A UTC day key as produced by `utc_day`, so the caller's clock -- not
        this function's -- defines "today".
    user_id
        When given, count only this member's rows in that guild.

    Returns
    -------
    int
        Matching rows in `ask_calls`; 0 if there are none.

    Notes
    -----
    Read-only; takes no slot and changes nothing.
    """
    query: str
    params: tuple[int | str, ...]
    if user_id is None:
        query, params = _COUNT_GUILD_SQL, (guild_id, day)
    else:
        query, params = _COUNT_USER_SQL, (guild_id, day, user_id)
    async with connection_lock(conn):
        async with conn.execute(query, params) as cursor:
            row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def count_month_answers(
    conn: aiosqlite.Connection, *, guild_id: int, first_day: str, last_day: str
) -> int:
    """Return the AI answers a guild spent in a UTC month: direct claims and reserved proactive handoffs.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to count.
    first_day, last_day
        The month's first and last UTC day keys (lyvure.plans.calendar), inclusive.

    Returns
    -------
    int
        `ask_calls` rows plus `proactive_posts` rows in the month.

    Notes
    -----
    Read-only. The same count the guarded INSERT below runs as its third
    ceiling, so what /lyvure-plan shows and what the slot is measured against
    are one computation.
    """
    async with connection_lock(conn):
        return await count_month_locked(conn, guild_id, first_day, last_day)


async def count_month_locked(
    conn: aiosqlite.Connection,
    guild_id: int,
    first_day: str,
    last_day: str,
    *,
    confirmed_only: bool = False,
) -> int:
    """Read both counters under the caller's lock, including outstanding reservations by default."""
    query = _COUNT_MONTH_SQL.format(filter_pending="AND pending = 0" if confirmed_only else "")
    [row] = await conn.execute_fetchall(
        query, (guild_id, first_day, last_day, guild_id, first_day, last_day)
    )
    return int(row[0])


async def try_acquire_ask_call_slot(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    user_id: int,
    guild_cap: int,
    user_cap: int | None,
    now: datetime,
    month_cap: int | None = None,
    month_days: tuple[str, str] | None = None,
    budget: BudgetPolicy | None = None,
) -> AskCallAttempt:
    """Atomically take one slot from the guild's and the member's daily /lyvure-ask budget.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild whose budget to spend from.
    user_id
        The member asking, counted against `user_cap`.
    guild_cap
        Today's ceiling for the whole guild. 0 is valid and means "never spend".
    user_cap
        Today's ceiling for one member in this guild, or None for no
        per-member ceiling (the guild ceiling alone then applies). 0 is valid
        and means "never spend".
    now
        Timezone-aware moment; supplies both the timestamp and the UTC day
        key, so the two can never straddle midnight in opposite directions.
    month_cap
        Stufe 6a: the guild's monthly answer quota, or None (the default, and
        always with PLAN_TIERS_ENABLED off) for no monthly ceiling -- then the
        statement is exactly the two-ceiling one.
    month_days
        The month's first and last UTC day keys, required with `month_cap`
        and taken from the same `now` (lyvure.plans.calendar.month_window).
    budget
        Operator policy for the same transaction. Production passes its
        settings. A refusal raises `BudgetExhausted` before any mutation.

    Returns
    -------
    AskCallAttempt
        GRANTED with the post-write counts when a slot was taken; otherwise
        MONTH_CAP_REACHED, GUILD_CAP_REACHED or USER_CAP_REACHED with the
        current counts.

    Raises
    ------
    ValueError
        If `guild_cap`, `user_cap` or `month_cap` is outside
        [0, MAX_DAILY_CAP], `month_cap` comes without `month_days`, or `now`
        is naive.

    Notes
    -----
    Atomic against concurrent callers, including a second process sharing the
    database file: both ceilings are re-checked inside the INSERT's own WHERE
    clause, so there is no window between deciding and writing.

    Call this only once a paid answer is certain to be attempted -- after
    retrieval found at least one fact, immediately before synthesis -- and
    never refund it. A slot is recorded when it is claimed, not when the
    answer it authorizes succeeds, so a failed or rejected answer still spends
    it; without that direction, a reliably failing model would earn unlimited
    retries.

    The caps are the caller's, read at the moment of the call. A guild whose
    plan changes mid-day is measured against its new caps at once, and the
    rows it already spent today keep counting.

    When several ceilings are full, the one reported is the month, then the
    guild's day, then the member's: the refusal names the ceiling that lasts
    longest, so the reset time the asker is told is one at which an answer is
    actually possible again -- naming the member's day while the month is spent
    would promise an answer tomorrow that cannot come.
    """
    async with budgeted_write(conn, day=utc_day(now), ledger=Ledger.ASK, budget=budget):
        return await acquire_ask_locked(
            conn,
            guild_id=guild_id,
            user_id=user_id,
            guild_cap=guild_cap,
            user_cap=user_cap,
            now=now,
            month_cap=month_cap,
            month_days=month_days,
        )


async def acquire_ask_locked(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    user_id: int,
    guild_cap: int,
    user_cap: int | None,
    now: datetime,
    month_cap: int | None,
    month_days: tuple[str, str] | None,
    refusal: AskCallOutcome | None = None,
) -> AskCallAttempt:
    """Charge only within all ceilings and report the longest applicable pause.

    Notes
    -----
    Read the counters even on a cost refusal. A daily brake must not
    promise access tomorrow when the entire month has been consumed.
    The caller owns the transaction and the operator budget decision.
    """
    if not 0 <= guild_cap <= MAX_DAILY_CAP:
        raise ValueError(f"guild_cap must be between 0 and {MAX_DAILY_CAP}, got {guild_cap}")
    if user_cap is not None and not 0 <= user_cap <= MAX_DAILY_CAP:
        raise ValueError(f"user_cap must be between 0 and {MAX_DAILY_CAP}, got {user_cap}")
    if month_cap is not None and not 0 <= month_cap <= MAX_DAILY_CAP:
        raise ValueError(f"month_cap must be between 0 and {MAX_DAILY_CAP}, got {month_cap}")
    if month_cap is not None and month_days is None:
        raise ValueError("month_cap needs month_days")
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")

    # With no per-member ceiling, a member can spend at most what the guild can;
    # binding the guild cap in its place keeps one statement for both plans.
    effective_user_cap = guild_cap if user_cap is None else user_cap

    # One `now` produces both the timestamp and the day key, so they can never
    # disagree.
    day = utc_day(now)
    created_at = utc_iso(now)

    parameters: tuple[int | str, ...] = (
        guild_id,
        user_id,
        created_at,
        day,
        guild_id,
        day,
        guild_cap,
        guild_id,
        day,
        user_id,
        effective_user_cap,
    )
    statement = _ACQUIRE_ASK_SLOT_SQL
    if month_cap is not None:
        assert month_days is not None  # checked above
        first_day, last_day = month_days
        statement = _ACQUIRE_ASK_SLOT_WITH_MONTH_SQL
        parameters = (
            *parameters,
            guild_id,
            first_day,
            last_day,
            guild_id,
            first_day,
            last_day,
            month_cap,
        )

    def claim(db: sqlite3.Connection) -> tuple[bool, int, int, int | None]:
        """Run the guarded write and its receipt in a single turn on the worker.

        Notes
        -----
        A busy guild keeps the writer until the receipt is complete. Avoid
        queue hops between these statements while retaining the outer
        transaction's rollback and the same independent INSERT guards.
        """
        granted = refusal is None and db.execute(statement, parameters).rowcount == 1
        query = f"SELECT ({_COUNT_GUILD_SQL}), ({_COUNT_USER_SQL})"
        keys: tuple[int | str, ...] = (guild_id, day, guild_id, day, user_id)
        if month_cap is not None and month_days is not None:
            query += f", ({_COUNT_MONTH_SQL.format(filter_pending='')})"
            keys = (*keys, guild_id, *month_days, guild_id, *month_days)
        counts = db.execute(query, keys).fetchone()
        assert counts is not None  # The outer SELECT always returns one row.
        return (
            granted,
            int(counts[0]),
            int(counts[1]),
            (int(counts[2]) if month_cap is not None else None),
        )

    granted, guild_count, user_count, month_count = await on_worker_locked(conn, claim)

    if granted:
        outcome = AskCallOutcome.GRANTED
    elif month_cap is not None and month_count is not None and month_count >= month_cap:
        outcome = AskCallOutcome.MONTH_CAP_REACHED
    elif refusal is not None:
        outcome = refusal
    elif guild_count >= guild_cap:
        outcome = AskCallOutcome.GUILD_CAP_REACHED
    else:
        outcome = AskCallOutcome.USER_CAP_REACHED
    return AskCallAttempt(
        outcome=outcome,
        guild_count=guild_count,
        user_count=user_count,
        guild_cap=guild_cap,
        user_cap=user_cap,
        month_count=month_count,
        month_cap=month_cap,
    )
