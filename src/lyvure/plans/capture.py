"""Capture under a plan (Stufe 6a): which channels run, the held queue, the Free pause.

Three rules, each read at the moment it applies, so a plan change takes effect
at once without rewriting anyone's settings:

1. **Which channels run.** A plan may limit the number of channels capture
   runs in (Free: 2). Switching a channel on beyond the limit is refused by
   lyvure.setup_flow.plan_refusal, the one rule /lyvure-config, the setup
   assistant and the web share (rules built by lyvure.plans.setup_rules). A guild that already has more channels
   on -- after moving from Pro to Free -- keeps every setting, and capture runs
   in the first N by channel ID: the oldest channels, a fixed order that a
   re-save of a setting cannot reshuffle.
2. **The held queue.** Candidate messages over the day's fair use wait in the
   extraction queue for the next UTC day instead of being dropped, bounded to
   PLAN_HELD_QUEUE_DAYS days of the plan's fair use per guild and to that many
   days of age (lyvure.db.extraction_queue.trim_held_queue).
3. **The Free review pause.** On Free, capture pauses once candidates have
   waited PLAN_FREE_REVIEW_PAUSE_DAYS days with no moderator decision in that
   time, and resumes the moment someone decides one (`review_pause_active`).

Imports lyvure.billing, lyvure.config, lyvure.db and lyvure.plans.limits; no Discord,
no model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Final

import aiosqlite

from lyvure.billing.entitlement import PlanTier
from lyvure.billing.plan_gate import PlanGate, tiers_on
from lyvure.config import Settings
from lyvure.db.capture_policy import CapturePolicy, paused_locked, preflight
from lyvure.db.connection import connection_lock, utc_day
from lyvure.db.extraction_queue import trim_held_queue
from lyvure.db.extraction_state import count_extraction_calls_on
from lyvure.plans.limits import Capability, PlanLimits

_ENABLED_CHANNELS_SQL: Final = """
SELECT channel_id FROM extraction_channel_config
WHERE guild_id = ? AND extraction_enabled = 1
ORDER BY channel_id ASC
"""


async def enabled_capture_channels(conn: aiosqlite.Connection, *, guild_id: int) -> list[int]:
    """Return every channel with capture switched on in a guild, oldest channel first.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.

    Returns
    -------
    list[int]
        Channel IDs in ascending order -- the order `running_channels` cuts in.
    """
    async with connection_lock(conn):
        async with conn.execute(_ENABLED_CHANNELS_SQL, (guild_id,)) as cursor:
            rows = await cursor.fetchall()
    return [int(row[0]) for row in rows]


def running_channels(enabled: Sequence[int], limit: int | None) -> tuple[int, ...]:
    """Return the channels capture actually runs in.

    Parameters
    ----------
    enabled
        The channels switched on, in ascending ID order.
    limit
        The plan's channel limit, or None for none.

    Returns
    -------
    tuple[int, ...]
        The first `limit` channels by ID (all of them without a limit).
    """
    ordered = sorted(enabled)
    return tuple(ordered if limit is None else ordered[:limit])


async def capture_runs_in(
    conn: aiosqlite.Connection, *, guild_id: int, channel_id: int, limits: PlanLimits
) -> bool:
    """Report whether capture runs in one channel under the guild's plan.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The channel's guild.
    channel_id
        The channel, already known to have capture switched on.
    limits
        The guild's plan limits.

    Returns
    -------
    bool
        True without a channel limit; otherwise whether the channel is among
        the first `capture_channels` switched-on channels by ID.
    """
    if limits.capture_channels is None:
        return True
    enabled = await enabled_capture_channels(conn, guild_id=guild_id)
    return channel_id in running_channels(enabled, limits.capture_channels)


def held_queue_bound(limits: PlanLimits, *, batch_messages: int, days: int) -> int:
    """Return how many candidate messages a guild's held queue may hold.

    Parameters
    ----------
    limits
        The guild's plan limits.
    batch_messages
        EXTRACTION_BATCH_MAX_MESSAGES: the most messages one batch takes.
    days
        PLAN_HELD_QUEUE_DAYS.

    Returns
    -------
    int
        `days` days of the plan's fair use, in messages.

    Notes
    -----
    Seven days (the default) is a week of the plan's fair use: enough for a
    burst -- a launch, an event -- to be worked off over the following days
    instead of lost, and small enough that the queue never becomes a second,
    unbounded archive of raw messages, which the extraction queue was never
    meant to be (schema.sql, extraction_queue). A message older than that would
    be distilled as news when it no longer is.
    """
    return limits.capture_daily_batches * batch_messages * days


async def review_pause_active(
    conn: aiosqlite.Connection, *, guild_id: int, now: datetime, days: int
) -> bool:
    """Report whether Free capture is paused for lack of a moderator review.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.
    now
        Timezone-aware moment.
    days
        PLAN_FREE_REVIEW_PAUSE_DAYS.

    Returns
    -------
    bool
        True when an open candidate is at least `days` old AND no candidate of
        this guild was decided (confirmed or discarded) in the last `days`.

    Notes
    -----
    "Review" means a decision on a candidate: confirming or discarding one,
    from /lyvure-pending or the web review -- the moment `resolved_at` is set.
    Reading the list, running another command or adding a fact by hand does not
    count, because none of them works the queue of candidates off. A guild
    with no open candidate is never paused: there is nothing to review, and
    capture is how candidates come to exist. The pause ends with the next
    decision.
    """
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")
    async with connection_lock(conn):
        return await review_pause_locked(conn, guild_id=guild_id, now=now, days=days)


async def review_pause_locked(
    conn: aiosqlite.Connection, *, guild_id: int, now: datetime, days: int
) -> bool:
    """Evaluate the same cutoff inside a larger read of this guild's state.

    Notes
    -----
    Take the observation time from the caller to keep UTC boundaries
    consistent across all health checks.
    """
    return await paused_locked(conn, guild_id, now - timedelta(days=days))


class FlushAction(StrEnum):
    """What the extraction sweeper does with a due batch under the guild's plan."""

    RUN = "run"
    HOLD = "hold"
    DROP = "drop"


@dataclass(frozen=True)
class FlushVerdict:
    """The plan's answer for one due batch.

    Attributes
    ----------
    action
        RUN: distill it now, against the caps below. HOLD: leave it queued for
        a later sweep. DROP: clear it -- capture does not run there.
    capture_daily_batches
        The plan's daily distillation cap, for the ledger.
    supersession_daily_hints
        The plan's daily supersession-judge cap.
    """

    action: FlushAction
    capture_daily_batches: int = 0
    supersession_daily_hints: int = 0


async def capture_admits_message(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    channel_id: int,
    settings: Settings,
    now: datetime,
) -> bool:
    """Report whether a message in a capture channel may enter the queue under the plan.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate (plans switched on).
    guild_id, channel_id
        Where the message was written; capture is already switched on there.
    settings
        PLAN_FREE_REVIEW_PAUSE_DAYS.
    now
        Timezone-aware moment.

    Returns
    -------
    bool
        False when the plan has no capture, the channel is beyond the plan's
        channel limit, or (Free only) capture is paused for lack of review.
    """
    admission = await preflight(
        conn, guild_id, channel_id, lambda: capture_policy(gate, guild_id, settings, now)
    )
    return admission is not None


def capture_policy(
    gate: PlanGate, guild_id: int, settings: Settings, now: datetime
) -> CapturePolicy | None:
    """Resolve channel, review and retention limits at one instant.

    Notes
    -----
    Read twice, before scoring and after admission to the writer. A plan
    change during scoring must take effect before retaining a message.
    """
    if not tiers_on(gate):
        return CapturePolicy() if gate.allows_pro(guild_id) else None
    limits = gate.safe_limits_for(guild_id)
    if not limits.includes(Capability.CAPTURE):
        return None
    cutoff = (
        now - timedelta(days=settings.plan_free_review_pause_days)
        if limits.tier is PlanTier.FREE
        else None
    )
    days = settings.plan_held_queue_days
    bound = held_queue_bound(
        limits, batch_messages=settings.extraction_batch_max_messages, days=days
    )
    return CapturePolicy(limits.capture_channels, cutoff, (bound, now - timedelta(days=days)))


async def bound_held_queue(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    settings: Settings,
    now: datetime,
) -> int:
    """Keep a guild's held queue within its plan's bound.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate.
    guild_id
        The guild.
    settings
        PLAN_HELD_QUEUE_DAYS and EXTRACTION_BATCH_MAX_MESSAGES.
    now
        Timezone-aware moment.

    Returns
    -------
    int
        Rows removed (too old, or the oldest over the bound).
    """
    limits = gate.safe_limits_for(guild_id)
    return await trim_held_queue(
        conn,
        guild_id=guild_id,
        max_messages=held_queue_bound(
            limits,
            batch_messages=settings.extraction_batch_max_messages,
            days=settings.plan_held_queue_days,
        ),
        oldest_allowed=now - timedelta(days=settings.plan_held_queue_days),
    )


async def flush_decision(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    channel_id: int,
    settings: Settings,
    now: datetime,
) -> FlushVerdict:
    """Decide what happens to one channel's due batch under the guild's plan.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate (plans switched on).
    guild_id, channel_id
        The batch's guild and channel.
    settings
        Loaded configuration.
    now
        Timezone-aware moment.

    Returns
    -------
    FlushVerdict
        DROP when the plan has no capture or the channel is beyond its channel
        limit (both can follow a plan change after the message was queued);
        HOLD when Free capture is paused for review or the day's fair use is
        spent -- the held queue is bounded first; RUN with the plan's caps
        otherwise.

    Notes
    -----
    The day's fair use is read here before the ledger is asked, so a held
    batch costs one indexed count per sweep and never a refused INSERT. The
    ledger's own atomic INSERT still decides (a race between two sweeps reads
    as HOLD there too).
    """
    limits = gate.safe_limits_for(guild_id)
    if not limits.includes(Capability.CAPTURE):
        return FlushVerdict(FlushAction.DROP)
    if not await capture_runs_in(conn, guild_id=guild_id, channel_id=channel_id, limits=limits):
        return FlushVerdict(FlushAction.DROP)
    held = limits.tier is PlanTier.FREE and await review_pause_active(
        conn, guild_id=guild_id, now=now, days=settings.plan_free_review_pause_days
    )
    if not held:
        spent = await count_extraction_calls_on(conn, guild_id=guild_id, day=utc_day(now))
        held = spent >= limits.capture_daily_batches
    if held:
        await bound_held_queue(conn, gate, guild_id=guild_id, settings=settings, now=now)
        return FlushVerdict(FlushAction.HOLD)
    return FlushVerdict(
        FlushAction.RUN,
        capture_daily_batches=limits.capture_daily_batches,
        supersession_daily_hints=limits.supersession_daily_hints,
    )
