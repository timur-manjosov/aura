"""What /aura-plan shows about a guild's plan while plans are on (Stufe 6a).

One read of everything an admin needs to see -- the month's answers, today's,
the capture channels that run, the candidates waiting, the Free review pause,
the monthly cost brake -- gathered into one immutable `PlanUsage`, so the
classic reply and the card render the same numbers.

Imports aura.billing, aura.config, aura.db and aura.plans.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import aiosqlite

from aura.billing.entitlement import GuildPlan, PlanTier
from aura.billing.plan_gate import PlanGate
from aura.config import Settings
from aura.db.ask_state import count_ask_calls_on, count_month_answers
from aura.db.connection import utc_day
from aura.db.extraction_queue import count_queued_for_guild
from aura.plans.calendar import month_window, next_day_start
from aura.plans.capture import enabled_capture_channels, review_pause_active, running_channels
from aura.plans.cost_brake import month_above_line
from aura.plans.limits import PlanLimits


@dataclass(frozen=True)
class PlanUsage:
    """A guild's plan and its use, at one moment.

    Attributes
    ----------
    plan
        The decided plan.
    limits
        Its limits.
    month_used
        AI answers this UTC month (asked plus posted).
    month_resets_at
        00:00 UTC on the 1st of next month.
    today_used
        /aura-ask answers today.
    today_resets_at
        00:00 UTC tomorrow.
    capture_enabled
        Channels capture is switched on in.
    capture_running
        Of those, the channels it runs in under this plan.
    candidates_waiting
        Candidate messages in the queue (held over the day's fair use, or in
        their batch window).
    capture_paused
        Free capture paused for lack of review.
    answers_braked
        The monthly cost brake is engaged.
    trial_ends_at
        When the guild's trial ends, or None.
    review_pause_days
        PLAN_FREE_REVIEW_PAUSE_DAYS, for the pause's sentence.
    """

    plan: GuildPlan
    limits: PlanLimits
    month_used: int
    month_resets_at: datetime
    today_used: int
    today_resets_at: datetime
    capture_enabled: int
    capture_running: int
    candidates_waiting: int
    capture_paused: bool
    answers_braked: bool
    trial_ends_at: datetime | None
    review_pause_days: int


async def read_plan_usage(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    settings: Settings,
    now: datetime,
) -> PlanUsage:
    """Read a guild's plan and its use.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate (plans switched on).
    guild_id
        The guild.
    settings
        Loaded configuration.
    now
        Timezone-aware moment.

    Returns
    -------
    PlanUsage
        Every number /aura-plan shows. Read-only; logs no alarm.
    """
    plan, limits = gate.plan_with_limits(guild_id)
    if limits is None:
        raise RuntimeError("Plan usage requires the tier table")
    window = month_window(now)
    enabled = await enabled_capture_channels(conn, guild_id=guild_id)
    paused = limits.tier is PlanTier.FREE and await review_pause_active(
        conn, guild_id=guild_id, now=now, days=settings.plan_free_review_pause_days
    )
    braked = await month_above_line(
        conn, guild_id=guild_id, limits=limits, settings=settings, now=now
    )
    return PlanUsage(
        plan=plan,
        limits=limits,
        month_used=await count_month_answers(
            conn, guild_id=guild_id, first_day=window.first_day, last_day=window.last_day
        ),
        month_resets_at=window.resets_at,
        today_used=await count_ask_calls_on(conn, guild_id=guild_id, day=utc_day(now)),
        today_resets_at=next_day_start(now),
        capture_enabled=len(enabled),
        capture_running=len(running_channels(enabled, limits.capture_channels)),
        candidates_waiting=await count_queued_for_guild(conn, guild_id=guild_id),
        capture_paused=paused,
        answers_braked=braked,
        trial_ends_at=gate.trial_ends_at(guild_id),
        review_pause_days=settings.plan_free_review_pause_days,
    )
