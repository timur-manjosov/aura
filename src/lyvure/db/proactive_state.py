"""Durable budget protection: the per-channel cooldown and per-guild daily cap.

NOT part of the knowledge model, for the same reason lyvure.db.proactive_signals
isn't: a spend limit is none of the four things CLAUDE.md admits into it. This
module owns one table (proactive_escalations, see schema.sql) and imports
nothing from lyvure.db.repository in either direction, so the whole proactive
budget mechanism stays separable from the facts it protects.

Two properties this module exists to guarantee, both of them the kind of thing
that is cheap to get right here and expensive to discover in production:

**Durable, not in-memory.** Lyvure runs in a container with a restart policy. A
cooldown or a daily counter held in a Python dict silently resets every time
the container restarts, so a crash loop would hand out unlimited escalations
while every log line still claimed the cap was being enforced. The ledger is
the only state there is; a restart reads it back and resumes mid-cooldown and
mid-day with no recovery step (see the restart tests).

**Race-condition safe, not check-then-set.** Two messages arriving in the same
channel milliseconds apart are two concurrent tasks (discord.py dispatches
each event separately), so "read the count, decide, then write" is a textbook
lost-update race: both read 19 of 20, both decide there's room, both write.
Acquisition is therefore ONE guarded INSERT whose WHERE clause re-checks the
cooldown and the cap at write time -- SQLite evaluates it in a single implicit
transaction, so the check cannot be separated from the write even by a second
process sharing the database file. The per-connection lock from
lyvure.db.connection is held on top of that, as every writer on this connection
must, but correctness does not depend on it.

**What "per channel" includes.** Discord gives a thread its own channel ID, so
a thread gets its own cooldown rather than sharing its parent's. That is the
intended reading -- a thread is a separate conversation, and one answered
question in it should not silence the channel it hangs off -- but it does mean
the cooldown alone cannot bound spending: someone creating threads could earn
one escalation per thread. The per-guild daily cap is what closes that, which
is precisely why the two protections are independent rather than one.

**A silence is not a post (Stufe 6g).** The cooldown exists so Lyvure does not
interrupt a channel too often, and it used to start at every granted slot --
also when the paid stage then posted nothing (the message was banter, a human
answered first, the facts did not cover it). Stage 1 cannot tell chatter from
a question (the Stufe 6g funnel measured the same score band for both), so in
a lively channel nearly every message is eligible, and the first "lol" after a
quiet quarter of an hour silenced the channel for the next fifteen minutes:
the invented game-night traffic lost nine answerable questions in ten that
way. An escalation that ended without a post is therefore marked
(`mark_escalation_stood_down`) and blocks the channel only for
`silent_cooldown_seconds`; a posted answer, one still running and one whose
process died mid-way keep the full cooldown. The daily cap still counts every
slot, so the spend bound is unchanged; it only binds more often.

**Why UTC for the daily boundary, not local time.** Stated explicitly because
it is a real decision, not a default that fell out of the implementation:

1. There is no "local" to use. A guild has no timezone -- Discord removed the
   server-region concept, and a guild's members are spread across timezones,
   so any local zone Lyvure picked would be arbitrary for most of the server.
2. DST would silently change the budget twice a year. In a zone with DST, one
   local day is 23 hours long and another is 25, so a "daily" cap would cover
   an hour less on one day and an hour more on another -- a budget guarantee
   that quietly varies is not a guarantee. UTC has no DST and every day is
   exactly 24 hours.
3. "Local" in a container means "whatever TZ the host happens to have". The
   image sets no TZ, so the boundary would be an accident of the deployment
   host rather than a documented property of the bot.
4. Every other timestamp Lyvure writes is already UTC (lyvure.db.connection).

The cost is that the reset lands mid-evening in the Americas rather than at a
tidy local midnight. That is the right trade for a spend limit, where a
predictable, uniform window matters and the exact wall-clock moment does not.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from enum import StrEnum
from math import isfinite
from typing import Final

import aiosqlite
from pydantic import BaseModel

# utc_day moved to lyvure.db.connection once a second daily ledger (extraction's)
# needed the same day boundary; it is re-exported here because this module is
# where it was first defined and where the reasoning for choosing UTC lives, so
# existing importers keep working and keep landing next to that reasoning.
from lyvure.db.connection import connection_lock, utc_day, utc_iso
from lyvure.db.cross_guild_budget import BudgetPolicy, Ledger, budgeted_write
from lyvure.db.source_guard import actor_tag, source_allowed

logger = logging.getLogger(__name__)

# One statement that checks the cooldown, checks the cap, and writes the row.
# The three guards are deliberately not three round trips:
#   * WHERE NOT EXISTS (...)  -- this channel has no escalation newer than the
#     cooldown cutoff, or, for one that ended without a post, newer than the
#     (shorter or equal) silent-cooldown cutoff.
#   * (SELECT COUNT(*) ...) < ?  -- this guild has capacity left today.
#   * ON CONFLICT DO NOTHING  -- this exact message has not escalated before
#     (Discord redelivering an event must not consume a second slot).
#
# ON CONFLICT names the constraint rather than using a blanket INSERT OR
# IGNORE, for the reason record_signal documents at length: OR IGNORE would
# also swallow a NOT NULL or CHECK violation, turning a corrupted write into a
# missing row with no error and no log line. Here that would mean silently
# failing to record a spend, which is the one thing this table exists to do.
_ACQUIRE_SLOT_SQL = """
INSERT INTO proactive_escalations
    (guild_id, channel_id, message_id, escalated_at, escalation_day, actor_tag)
SELECT ?, ?, ?, ?, ?, ?
WHERE NOT EXISTS (
        SELECT 1 FROM proactive_escalations
        WHERE channel_id = ? AND escalated_at > ?
          AND (stood_down_at IS NULL OR escalated_at > ?)
    )
  AND (
        SELECT COUNT(*) FROM proactive_escalations
        WHERE guild_id = ? AND escalation_day = ?
    ) < ?
ON CONFLICT (channel_id, message_id) DO NOTHING
"""


# Upper bounds on the two configurable numbers, because both are used in
# arithmetic that raises rather than saturating, and a value past these turns a
# misconfiguration into an exception on *every* message forever:
#
#   * cooldown_seconds becomes `now - timedelta(seconds=...)`, which raises
#     OverflowError once the result would fall outside datetime's range (about
#     2000 years back) and again, differently, once timedelta itself overflows.
#   * daily_cap is bound into SQL, and sqlite3 refuses a Python int that does
#     not fit a signed 64-bit integer.
#
# The gate fails closed in that state, so nothing would be overspent -- but a
# per-message traceback on a bot that otherwise looks healthy is precisely the
# grey area CLAUDE.md rules out, so the values are refused where an operator
# can still see why. Both limits are far past anything useful: a per-channel
# cooldown longer than a month is the daily cap's job, and a cap of a million
# escalations a day is not a budget.
MAX_COOLDOWN_SECONDS = 30 * 24 * 60 * 60.0
MAX_DAILY_CAP: Final = 1_000_000


class EscalationOutcome(StrEnum):
    """Why a message did or didn't get a slot in the escalation budget."""

    GRANTED = "granted"
    COOLDOWN_ACTIVE = "cooldown_active"
    DAILY_CAP_REACHED = "daily_cap_reached"
    ALREADY_ESCALATED = "already_escalated"


class _LedgerState(BaseModel):
    """The three ledger readings every acquisition decision is made from.

    Attributes
    ----------
    already_escalated
        Whether this exact message already holds a slot (Discord redelivery).
    last_escalated_at
        When this channel last spent a slot that posted, is still running or
        never settled, or None if it has none.
    last_silent_at
        When this channel last spent a slot that ended without a post, or
        None if it has none.
    daily_count
        Slots this guild has spent on the current UTC day.
    """

    already_escalated: bool
    last_escalated_at: str | None
    last_silent_at: str | None = None
    daily_count: int


class EscalationAttempt(BaseModel):
    """The result of one attempt to acquire an escalation slot, with its evidence.

    Attributes
    ----------
    outcome
        Whether the slot was granted, and which guard refused it if not.
    cooldown_seconds_remaining
        Cooldown left as observed *before* this attempt, so a granted
        escalation reports the state it walked into (typically 0.0) rather
        than the cooldown it just started.
    daily_count
        Slots spent on this UTC day *including* this attempt when it was
        granted, so the trail reads as "3 of 20 of today's budget is gone".
    daily_cap
        The ceiling the count was measured against.

    Notes
    -----
    Carries the numbers the decision was made on, not just the verdict, so the
    debug trail can show *why* a message was held back without re-deriving
    state that has since moved on.
    """

    outcome: EscalationOutcome
    # Cooldown remaining as observed *before* this attempt, so a granted
    # escalation reports the state it walked into (typically 0.0) rather than
    # the cooldown it just started.
    cooldown_seconds_remaining: float
    # Slots spent on this UTC day *including* this attempt when it was
    # granted, so the trail reads as "3 of 20 of today's budget is gone".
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
        return self.outcome is EscalationOutcome.GRANTED


DAY_COUNT_SQL: Final = (
    "SELECT COUNT(*) FROM proactive_escalations WHERE guild_id = ? AND escalation_day = ?"
)


async def count_escalations_on(conn: aiosqlite.Connection, *, guild_id: int, day: str) -> int:
    """Return how many escalations a guild has already spent on a UTC day.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild whose ledger to count.
    day
        A UTC day key as produced by `utc_day`, so the caller's clock -- not
        this function's -- defines "today".

    Returns
    -------
    int
        Rows in `proactive_escalations` for that guild and day; 0 if none.

    Notes
    -----
    The debug page uses this same count inside its read snapshot.
    """
    async with connection_lock(conn):
        return await count_escalations_locked(conn, guild_id=guild_id, day=day)


async def count_escalations_locked(conn: aiosqlite.Connection, *, guild_id: int, day: str) -> int:
    """Count admissions for the daily cap, excluding extra calls charged to cost only.

    Notes
    -----
    The health view needs the same count as the daily gate. Pricing a
    retry is an independent decision.
    """
    [(count,)] = await conn.execute_fetchall(DAY_COUNT_SQL, (guild_id, day))
    return int(count)


async def is_still_freshest_escalation(
    conn: aiosqlite.Connection, *, channel_id: int, message_id: int
) -> bool:
    """Report whether a message's escalation is still its channel's most recent.

    Parameters
    ----------
    conn
        Open database connection.
    channel_id
        Channel the escalation belongs to.
    message_id
        The message whose grant is being re-checked.

    Returns
    -------
    bool
        True while no later escalation exists in the same channel. False if a
        newer one does -- and also False for a message with no escalation row
        at all, which is unreachable in production (a granted slot is never
        deleted) but is the honest failure direction for a row this function
        cannot find, matching this module's bias toward silence over a guess.

    Notes
    -----
    Read-only. Used by Phase 2b-1's wake-time freshness recheck (see
    lyvure.proactive.listener), immediately before the paid synthesis call a
    granted slot authorizes. Under the default configuration this can never
    return False for a message that just finished its own grace period: the
    cooldown a grant starts blocks a second grant in the same channel for
    proactive_cooldown_seconds, far longer than proactive_grace_period_seconds
    is meant to be. It exists as a safety net against an operator configuring
    the two closer together, which would otherwise let a second message in
    the same channel earn its own grant and reach synthesis before -- or
    instead of -- the first one's grace period even ends. Standing down is
    the safe direction: "someone newer already has this channel's turn."

    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT escalated_at FROM proactive_escalations WHERE channel_id = ? AND message_id = ?",
            (channel_id, message_id),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return False

        async with conn.execute(
            "SELECT EXISTS (SELECT 1 FROM proactive_escalations WHERE channel_id = ? AND escalated_at > ?)",
            (channel_id, row[0]),
        ) as cursor:
            newer = await cursor.fetchone()

    assert newer is not None  # a scalar SELECT with no FROM always returns one row
    return not bool(newer[0])


async def try_acquire_escalation_slot(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    message_id: int,
    cooldown_seconds: float,
    daily_cap: int,
    now: datetime,
    silent_cooldown_seconds: float | None = None,
    budget: BudgetPolicy | None = None,
    author_id: int | None = None,
) -> EscalationAttempt:
    """Atomically take one slot from the channel cooldown and the guild's daily cap.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild whose daily budget to spend from.
    channel_id
        Channel whose cooldown to start.
    message_id
        The message being escalated. Together with `channel_id` this is the
        idempotency key that absorbs a Discord redelivery.
    cooldown_seconds
        How long this grant silences the channel. Must be finite and within
        [0, MAX_COOLDOWN_SECONDS].
    daily_cap
        Today's ceiling. 0 is valid and means "never escalate".
    now
        Timezone-aware moment; supplies the timestamp, the UTC day key and the
        cooldown comparison, so none of the three can disagree.
    silent_cooldown_seconds
        How long an earlier slot in this channel that ended without a post
        (`mark_escalation_stood_down`) silences it. None (the default) means
        `cooldown_seconds`: every slot silences the channel equally, the
        behaviour before Stufe 6g. Must lie in [0, cooldown_seconds].
    budget
        Operator policy for the same transaction. Production passes its
        settings. A refusal raises `BudgetExhausted` before any mutation.

    Returns
    -------
    EscalationAttempt
        The verdict plus the cooldown and cap state behind it. A refusal names
        which of the three guards declined.

    Raises
    ------
    ValueError
        If `cooldown_seconds` is non-finite or out of range,
        `silent_cooldown_seconds` is non-finite or outside [0,
        cooldown_seconds], `daily_cap` is outside [0, MAX_DAILY_CAP], or `now`
        is naive.

    Notes
    -----
    Atomic against concurrent callers, including a second process sharing the
    database file: all three guards live inside one INSERT's WHERE clause, so
    there is no window between deciding and writing.

    Call this the moment a message is known to be worth escalating and
    *before* any expensive work runs on its behalf -- that ordering is the
    whole point (see lyvure.proactive.gate). A slot is recorded when it is
    claimed, not when the work it authorizes succeeds, so a crash or an API
    failure downstream spends the slot instead of quietly refunding it. For a
    mechanism whose job is bounding spend, erring toward "already spent" is
    the only safe direction.

    Being on cooldown or out of budget is an expected outcome, not an error,
    so a refusal is a return value rather than an exception. A cap of 0 is a
    useful off switch, not a misconfiguration.

    `now` is injected rather than read from the clock here so the daily
    boundary and cooldown expiry are testable at the exact moment they matter.
    """
    if not isfinite(cooldown_seconds) or not 0 <= cooldown_seconds <= MAX_COOLDOWN_SECONDS:
        raise ValueError(
            f"cooldown_seconds must be a finite number between 0 and {MAX_COOLDOWN_SECONDS}, "
            f"got {cooldown_seconds!r}"
        )
    if silent_cooldown_seconds is None:
        silent_cooldown_seconds = cooldown_seconds
    if not isfinite(silent_cooldown_seconds) or not (
        0 <= silent_cooldown_seconds <= cooldown_seconds
    ):
        raise ValueError(
            "silent_cooldown_seconds must be a finite number between 0 and cooldown_seconds "
            f"({cooldown_seconds!r}), got {silent_cooldown_seconds!r}"
        )
    if not 0 <= daily_cap <= MAX_DAILY_CAP:
        raise ValueError(f"daily_cap must be between 0 and {MAX_DAILY_CAP}, got {daily_cap}")
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")

    day = utc_day(now)
    escalated_at = utc_iso(now)
    # One `now` produces both the timestamp and the day key, so they can never
    # disagree -- two separate clock reads straddling midnight would file a row
    # under one day with a timestamp from another.
    cooldown_cutoff = utc_iso(now - timedelta(seconds=cooldown_seconds))
    silent_cutoff = utc_iso(now - timedelta(seconds=silent_cooldown_seconds))
    cutoffs = _Cutoffs(cooldown=cooldown_cutoff, silent=silent_cutoff)
    durations = _Cooldowns(cooldown=cooldown_seconds, silent=silent_cooldown_seconds)

    async with budgeted_write(conn, day=day, ledger=Ledger.PROACTIVE, budget=budget):
        state = await _read_state(
            conn, guild_id=guild_id, channel_id=channel_id, message_id=message_id, day=day
        )
        blocked = _classify_block(state, cutoffs=cutoffs, daily_cap=daily_cap)
        if blocked is None and not await source_allowed(conn, guild_id, message_id, author_id):
            # A withdrawn source is final, like an already processed delivery.
            blocked = EscalationOutcome.ALREADY_ESCALATED
        if blocked is not None:
            return _refusal(blocked, state, now=now, cooldowns=durations, daily_cap=daily_cap)
        cursor = await conn.execute(
            _ACQUIRE_SLOT_SQL,
            (
                guild_id,
                channel_id,
                message_id,
                escalated_at,
                day,
                actor_tag(conn, guild_id, author_id),
                channel_id,
                cooldown_cutoff,
                silent_cutoff,
                guild_id,
                day,
                daily_cap,
            ),
        )
        if cursor.rowcount == 1:
            return EscalationAttempt(
                outcome=EscalationOutcome.GRANTED,
                cooldown_seconds_remaining=_remaining(state, now=now, cooldowns=durations),
                daily_count=state.daily_count + 1,
                daily_cap=daily_cap,
            )
        # Unreachable from a single process: the read above happened under
        # this connection's lock, so nothing local could have taken the
        # slot in between. Reachable if a second process shares the
        # database file, which is exactly why the guards live inside the
        # INSERT and not in the Python above it.
        logger.warning(
            "Escalation reservation changed during admission. Check the single-writer rule."
        )
        recheck = await _read_state(
            conn, guild_id=guild_id, channel_id=channel_id, message_id=message_id, day=day
        )
        lost_race = (
            _classify_block(recheck, cutoffs=cutoffs, daily_cap=daily_cap)
            or EscalationOutcome.COOLDOWN_ACTIVE
        )
        return _refusal(lost_race, recheck, now=now, cooldowns=durations, daily_cap=daily_cap)


async def _read_state(
    conn: aiosqlite.Connection, *, guild_id: int, channel_id: int, message_id: int, day: str
) -> _LedgerState:
    """Read the ledger's current answer to all three guard questions at once.

    Parameters
    ----------
    conn
        Open database connection. The caller must already hold its lock.
    guild_id, channel_id, message_id, day
        The keys the three guards are evaluated against.

    Returns
    -------
    _LedgerState
        One reading of all three, taken in a single statement so they cannot
        describe different moments.

    Notes
    -----
    Used to EXPLAIN a refusal, never to decide one: the authority on whether a
    slot is granted is `_ACQUIRE_SLOT_SQL` itself.
    """
    async with conn.execute(
        """
        SELECT
            EXISTS (
                SELECT 1 FROM proactive_escalations
                WHERE channel_id = ? AND message_id = ?
            ),
            (
                SELECT MAX(escalated_at) FROM proactive_escalations
                WHERE channel_id = ? AND stood_down_at IS NULL
            ),
            (
                SELECT MAX(escalated_at) FROM proactive_escalations
                WHERE channel_id = ? AND stood_down_at IS NOT NULL
            ),
            (
                SELECT COUNT(*) FROM proactive_escalations
                WHERE guild_id = ? AND escalation_day = ?
            )
        """,
        (channel_id, message_id, channel_id, channel_id, guild_id, day),
    ) as cursor:
        row = await cursor.fetchone()

    assert row is not None  # a scalar SELECT with no FROM always returns one row
    return _LedgerState(
        already_escalated=bool(row[0]),
        last_escalated_at=row[1],
        last_silent_at=row[2],
        daily_count=int(row[3]),
    )


class _Cutoffs(BaseModel):
    """The two fixed-width UTC instants a previous slot must be newer than to block."""

    cooldown: str
    silent: str


class _Cooldowns(BaseModel):
    """The two configured cooldown lengths, in seconds, for the debug arithmetic."""

    cooldown: float
    silent: float


def _classify_block(
    state: _LedgerState, *, cutoffs: _Cutoffs, daily_cap: int
) -> EscalationOutcome | None:
    """Return the reason this message cannot escalate, or None if nothing blocks it.

    Parameters
    ----------
    state
        One reading of the ledger, from `_read_state`.
    cutoffs
        The fixed-width UTC ISO-8601 instants before which a previous
        escalation no longer silences the channel: `cooldown` for one that
        posted, is running or never settled, `silent` for one that ended
        without a post.
    daily_cap
        Today's ceiling.

    Returns
    -------
    EscalationOutcome or None
        The first guard that refuses, in the fixed order
        ALREADY_ESCALATED, COOLDOWN_ACTIVE, DAILY_CAP_REACHED; None when none
        of them does.

    Notes
    -----
    Pure: no I/O, no clock. Ordered so the reason is deterministic when several apply at once, and
    identity beats budget: a redelivered message is not a cooldown violation
    or a spend, it is the same event arriving twice, and reporting it as
    either would misattribute a Discord retry to the person who wrote it.

    Compares timestamps as strings rather than parsing them, matching the SQL
    guard exactly. utc_iso pads every field to a fixed width precisely so
    lexicographic order is chronological order (see lyvure.db.connection), which
    keeps a corrupted or hand-edited timestamp from turning a refusal into a
    parse error.
    """
    if state.already_escalated:
        return EscalationOutcome.ALREADY_ESCALATED
    if state.last_escalated_at is not None and state.last_escalated_at > cutoffs.cooldown:
        return EscalationOutcome.COOLDOWN_ACTIVE
    if state.last_silent_at is not None and state.last_silent_at > cutoffs.silent:
        return EscalationOutcome.COOLDOWN_ACTIVE
    if state.daily_count >= daily_cap:
        return EscalationOutcome.DAILY_CAP_REACHED
    return None


def _refusal(
    outcome: EscalationOutcome,
    state: _LedgerState,
    *,
    now: datetime,
    cooldowns: _Cooldowns,
    daily_cap: int,
) -> EscalationAttempt:
    """Package a refusal together with the state that caused it.

    Parameters
    ----------
    outcome
        Which guard refused.
    state
        The ledger reading the refusal was decided from.
    now
        The moment the decision was made, for the cooldown arithmetic.
    cooldowns
        The configured cooldown lengths, for the same arithmetic.
    daily_cap
        The ceiling to report alongside the count.

    Returns
    -------
    EscalationAttempt
        A non-granted attempt carrying the evidence behind the refusal.
    """
    return EscalationAttempt(
        outcome=outcome,
        cooldown_seconds_remaining=_remaining(state, now=now, cooldowns=cooldowns),
        daily_count=state.daily_count,
        daily_cap=daily_cap,
    )


def _remaining_after(
    last_escalated_at: str | None, *, now: datetime, cooldown_seconds: float
) -> float:
    """Return the seconds of one cooldown left after one escalation, for the debug trail only.

    Parameters
    ----------
    last_escalated_at
        The channel's last escalation as fixed-width UTC ISO-8601 text, or
        None if it has never escalated.
    now
        The moment to measure from.
    cooldown_seconds
        The configured cooldown length.

    Returns
    -------
    float
        Seconds remaining, never negative. 0.0 when the channel has never
        escalated, when the cooldown has expired, or when the stored timestamp
        cannot be parsed.

    Notes
    -----
    Best-effort by design. The decision to grant or refuse a slot is made by
    string comparison in SQL and never depends on this number, so an
    unparseable timestamp (only reachable by editing the database by hand)
    degrades one diagnostic figure instead of blocking every message in the
    channel forever.

    Clamped at zero rather than reporting a negative remainder, and equally
    happy with a timestamp from the future: a clock corrected backwards by NTP
    leaves rows dated ahead of `now`, and reporting the longer wait matches
    what the SQL guard will actually do -- fail closed, never spend early.
    """
    if last_escalated_at is None:
        return 0.0
    try:
        last = datetime.fromisoformat(last_escalated_at)
    except ValueError:
        logger.warning(
            "Unparseable escalation timestamp %r; reporting the full cooldown as remaining",
            last_escalated_at,
        )
        return cooldown_seconds
    if last.tzinfo is None:
        return cooldown_seconds
    return max(0.0, cooldown_seconds - (now - last).total_seconds())


def _remaining(state: _LedgerState, *, now: datetime, cooldowns: _Cooldowns) -> float:
    """Return the seconds of cooldown left on a channel, for the debug trail only.

    Parameters
    ----------
    state
        One reading of the ledger, from `_read_state`.
    now
        The moment to measure from.
    cooldowns
        The configured cooldown lengths.

    Returns
    -------
    float
        The longer of the two remainders -- after the last slot that posted
        or is still open, and after the last slot that ended silently --
        never negative. See `_remaining_after`.
    """
    return max(
        _remaining_after(state.last_escalated_at, now=now, cooldown_seconds=cooldowns.cooldown),
        _remaining_after(state.last_silent_at, now=now, cooldown_seconds=cooldowns.silent),
    )


async def mark_escalation_stood_down(
    conn: aiosqlite.Connection, *, channel_id: int, message_id: int, now: datetime
) -> None:
    """Record that an escalation ended without a post, shortening its cooldown.

    Parameters
    ----------
    conn
        Open database connection.
    channel_id
        The channel the slot was granted in (the governing channel, as passed
        to `try_acquire_escalation_slot`).
    message_id
        The escalated message.
    now
        Timezone-aware moment the escalation ended.

    Raises
    ------
    ValueError
        If `now` is naive.

    Notes
    -----
    Idempotent: only an unmarked row is marked, so a second call keeps the
    first moment. A row that does not exist is left alone (nothing to
    shorten). Never called for a posted answer, and never reached when the
    process dies mid-way, so both keep the full cooldown -- the conservative
    direction. Does not touch the daily count: a silent slot is still spent.
    """
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")
    async with connection_lock(conn):
        try:
            await conn.execute(
                "UPDATE proactive_escalations SET stood_down_at = ? "
                "WHERE channel_id = ? AND message_id = ? AND stood_down_at IS NULL",
                (utc_iso(now), channel_id, message_id),
            )
            await conn.commit()
        except BaseException:
            await conn.rollback()
            raise


async def record_extra_answer_call(
    conn: aiosqlite.Connection,
    *,
    channel_id: int,
    message_id: int,
    now: datetime,
    budget: BudgetPolicy,
) -> bool:
    """Reserve at most one retry on a live escalation of this UTC day.

    Returns
    -------
    bool
        True only after committing the charge. Never attach a new day's
        call to yesterday's estimate, or retry a withdrawn escalation.

    Raises
    ------
    BudgetExhausted
        The operator's HARD limit cannot accommodate another call.
    """
    day = utc_day(now)
    async with budgeted_write(conn, day=day, ledger=Ledger.PROACTIVE, budget=budget):
        cursor = await conn.execute(
            "UPDATE proactive_escalations SET extra_answer_calls = 1 "
            "WHERE channel_id = ? AND message_id = ? AND escalation_day = ? "
            "AND extra_answer_calls = 0 AND stood_down_at IS NULL",
            (channel_id, message_id, day),
        )
        return cursor.rowcount == 1


async def extra_answer_calls(
    conn: aiosqlite.Connection, *, channel_id: int, message_id: int
) -> int:
    """Return how many answer calls beyond the first ran under one escalation's slot.

    Returns
    -------
    int
        0 when there were none or the slot does not exist.
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT extra_answer_calls FROM proactive_escalations "
            "WHERE channel_id = ? AND message_id = ?",
            (channel_id, message_id),
        ) as cursor:
            row = await cursor.fetchone()
    return int(row[0]) if row else 0


_ESCALATION_COLUMNS: Final[tuple[tuple[str, str], ...]] = (
    ("actor_tag", "BLOB"),
    ("stood_down_at", "TEXT"),
    ("extra_answer_calls", "INTEGER NOT NULL DEFAULT 0 CHECK (extra_answer_calls >= 0)"),
)


async def verify_escalation_schema(conn: aiosqlite.Connection) -> None:
    """Add Stufe 6g's two columns to an older proactive_escalations table.

    Parameters
    ----------
    conn
        Open database connection, after `init_schema`.

    Notes
    -----
    Additive and idempotent: each ADD COLUMN runs only when the column is
    missing, so a current table is untouched and a half-migrated one is
    completed. Existing rows read as "not stood down" (full cooldown, as
    before) and "no extra calls" -- exactly what they were.
    """
    async with conn.execute("PRAGMA table_info(proactive_escalations)") as cursor:
        columns = {row[1] for row in await cursor.fetchall()}
    if not columns:
        return
    async with connection_lock(conn):
        migrated = False
        for name, declaration in _ESCALATION_COLUMNS:
            if name not in columns:
                await conn.execute(
                    f"ALTER TABLE proactive_escalations ADD COLUMN {name} {declaration}"
                )
                migrated = True
        if migrated:
            await conn.commit()
