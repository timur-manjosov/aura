"""Reserve one UTC judge budget across candidate review and knowledge care.

Both ledgers use a guarded INSERT. A reservation is durable before dispatch,
even when the judge subsequently fails. Distillation has its own budget.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Final

import aiosqlite
from pydantic import BaseModel

from lyvure.db.connection import connection_lock, utc_day, utc_iso
from lyvure.db.cross_guild_budget import BudgetPolicy, Ledger, budgeted_write, ledger_count

_CARE_COUNT: Final = ledger_count(Ledger.CARE)
_JUDGE_COUNT: Final = f"{ledger_count(Ledger.SUPERSESSION)} + {_CARE_COUNT}"
_SHARED_LIMIT: Final = f" WHERE ({_JUDGE_COUNT}) < :cap"
_CARE_INSERT: Final = (
    "INSERT INTO care_calls (guild_id, called_at, call_day) SELECT :guild, :called_at, :day"
    + _SHARED_LIMIT
    + f" AND {_CARE_COUNT} < :care_cap"
    + " AND (:older IS NULL OR (SELECT COUNT(*) FROM facts WHERE guild_id=:guild"
    " AND id IN (:older,:newer) AND status='active')=2)"
)
_EXTRACTION_INSERT: Final = (
    "INSERT INTO supersession_calls (guild_id, pending_fact_id, called_at, call_day) "
    "SELECT :guild, :pending, :called_at, :day" + _SHARED_LIMIT
)


# Mirrors MAX_DAILY_CAP in lyvure.db.proactive_state and lyvure.db.extraction_state,
# for the same reason: the value is bound into SQL, and sqlite3 refuses a Python
# int that does not fit a signed 64-bit integer, so a value past this would
# raise on every candidate instead of being refused once where an operator can
# see it.
MAX_DAILY_CAP: Final = 1_000_000


class SupersessionCallOutcome(StrEnum):
    """Whether a judgment call was allowed to spend, and why not if it wasn't."""

    GRANTED = "granted"
    DAILY_CAP_REACHED = "daily_cap_reached"


class SupersessionCallAttempt(BaseModel):
    """The result of one attempt to claim a judgment call, with the state behind it.

    Carries the numbers the decision was made on rather than just the verdict,
    so a log line can say "42 of 50 of today's budget is gone" without
    re-deriving state that has since moved on.
    """

    outcome: SupersessionCallOutcome
    # Calls spent on this UTC day INCLUDING this attempt when it was granted,
    # so the reading matches how the other two ledgers report their own.
    daily_count: int
    daily_cap: int

    @property
    def granted(self) -> bool:
        """Report whether this attempt actually took a slot from the budget.

        Returns
        -------
        bool
            True only for a GRANTED outcome -- that is, only when a slot was
            actually taken from the budget.
        """
        return self.outcome is SupersessionCallOutcome.GRANTED


async def count_supersession_calls_on(
    conn: aiosqlite.Connection, *, guild_id: int, day: str
) -> int:
    """Return how many judgment calls a guild has already spent on a UTC day.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild whose ledger to count.
    day
        A UTC day key as produced by `utc_day`, so the caller's clock --
        not this function's -- defines "today".

    Returns
    -------
    int
        Combined judge reservations for that guild and day.

    Notes
    -----
    Read-only; takes no slot and changes nothing.
    """
    async with connection_lock(conn):
        return await _count(conn, guild_id, day)


async def _count(conn: aiosqlite.Connection, guild_id: int, day: str) -> int:
    async with conn.execute(f"SELECT {_JUDGE_COUNT}", {"guild": guild_id, "day": day}) as cursor:
        row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def reserve_judgement(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    daily_cap: int,
    now: datetime,
    pending_fact_id: int | None = None,
    care_daily_cap: int | None = None,
    pair: tuple[int, int] | None = None,
    budget: BudgetPolicy | None = None,
) -> SupersessionCallAttempt:
    """Claim a judge slot for either a candidate or the care sub-budget.

    Notes
    -----
    Both indexed counts and the insert share a single SQLite write statement.
    Read the combined count before releasing the write transaction so a second
    connection cannot change the count we report for this attempt.
    """
    if (pending_fact_id is None) == (care_daily_cap is None):
        raise ValueError("Supply exactly one candidate or care cap")
    if not 0 <= daily_cap <= MAX_DAILY_CAP:
        raise ValueError(f"daily_cap must be between 0 and {MAX_DAILY_CAP}, got {daily_cap}")
    if care_daily_cap is not None and not 0 <= care_daily_cap <= MAX_DAILY_CAP:
        raise ValueError(f"care_daily_cap must be between 0 and {MAX_DAILY_CAP}")
    day = utc_day(now)
    params = {
        "guild": guild_id,
        "called_at": utc_iso(now),
        "day": day,
        "cap": daily_cap,
        "pending": pending_fact_id,
        "care_cap": care_daily_cap,
        "older": pair[0] if pair else None,
        "newer": pair[1] if pair else None,
    }
    sql = _CARE_INSERT if care_daily_cap is not None else _EXTRACTION_INSERT
    async with budgeted_write(
        conn,
        day=day,
        ledger=Ledger.CARE if care_daily_cap is not None else Ledger.SUPERSESSION,
        budget=budget,
    ):
        async with conn.execute(sql, params) as cursor:
            granted = cursor.rowcount == 1
        count = await _count(conn, guild_id, day)
    return SupersessionCallAttempt(
        outcome=SupersessionCallOutcome.GRANTED
        if granted
        else SupersessionCallOutcome.DAILY_CAP_REACHED,
        daily_count=count,
        daily_cap=daily_cap,
    )


async def try_acquire_supersession_call_slot(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    pending_fact_id: int,
    daily_cap: int,
    now: datetime,
    budget: BudgetPolicy | None = None,
) -> SupersessionCallAttempt:
    """Atomically take one slot from the guild's daily judgment budget.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild whose budget to spend from.
    pending_fact_id
        The staged candidate this judgment is about. Always staged before the
        slot is claimed, so the reference is never dangling.
    daily_cap
        Today's ceiling. 0 is valid and means "never spend".
    now
        Timezone-aware moment; supplies both the timestamp and the UTC day
        key, so the two can never straddle midnight in opposite directions.
    budget
        Operator policy for the same transaction. Production passes its
        settings. A refusal raises `BudgetExhausted` before any mutation.

    Returns
    -------
    SupersessionCallAttempt
        GRANTED with the post-write count when a slot was taken;
        DAILY_CAP_REACHED with the current count when it was not.

    Raises
    ------
    ValueError
        If `daily_cap` is outside [0, MAX_DAILY_CAP] or `now` is naive.

    Notes
    -----
    Atomic against concurrent callers, including a second process sharing
    the database file: the cap is re-checked inside the INSERT's own WHERE
    clause, so there is no window between deciding and writing.

    Call this once a candidate is known to be worth judging and *before* the LLM
    call it authorizes -- the same ordering, for the same reason, as both other
    ledgers. A slot is recorded when it is claimed, not when the work it
    authorizes succeeds, so a crash or an API failure downstream spends the slot
    instead of quietly refunding it. Without that direction, a reliably-failing
    model would earn unlimited retries.

    Being out of budget is an expected outcome, not an error, so a refusal is
    a return value rather than an exception. A cap of 0 leaves extraction fully
    working and every candidate still reviewable.

    `now` is injected rather than read from the clock here so the daily
    boundary is testable at the exact moment it matters.
    """
    return await reserve_judgement(
        conn,
        guild_id=guild_id,
        pending_fact_id=pending_fact_id,
        daily_cap=daily_cap,
        budget=budget,
        now=now,
    )
