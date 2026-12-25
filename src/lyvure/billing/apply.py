"""Store a subscription snapshot and move the runtime plan gate with it, as one step.

The database write and the in-memory view update belong together: a snapshot
that committed but never reached the gate would leave a paying guild on Free
until the process restarted. Keeping both in this one function, with no await
between the commit returning and the view updating, is what makes that
impossible to get wrong at a call site -- the internal API calls this and never
the two halves separately.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from datetime import datetime, timedelta
from typing import Final

import aiosqlite

from lyvure.billing.plan_gate import PlanGate
from lyvure.db.connection import write_through
from lyvure.db.subscriptions import (
    ApplyOutcome,
    ApplyResult,
    SubscriptionSnapshot,
    apply_subscription_snapshot,
)

logger = logging.getLogger(__name__)

# At most one double-payment alarm line per guild per this interval. The
# reconciliation re-applies every subscription every six hours and each
# renewal applies again, so without a bound one doubled guild would repeat
# the alarm until somebody acted -- and an alarm that repeats is one that
# stops being read.
DOUBLE_PAYMENT_ALARM_INTERVAL: Final = timedelta(hours=6)

# How many guilds the alarm remembers; the least recently alarmed is
# forgotten first, which at worst repeats one alarm early.
DOUBLE_PAYMENT_ALARM_MAX_GUILDS: Final = 10_000


class DoublePaymentAlarm:
    """A rate-limited operator alarm for a guild paying for more than one subscription.

    One ERROR line per guild per `DOUBLE_PAYMENT_ALARM_INTERVAL`, in memory
    only: a restart forgets it and may alarm once more, the safe direction.
    Only the count is public to logs. Resolve affected accounts in Stripe.
    """

    def __init__(
        self,
        *,
        interval: timedelta = DOUBLE_PAYMENT_ALARM_INTERVAL,
        max_guilds: int = DOUBLE_PAYMENT_ALARM_MAX_GUILDS,
    ) -> None:
        self._interval = interval
        self._max_guilds = max_guilds
        self._last: OrderedDict[int, datetime] = OrderedDict()

    def __len__(self) -> int:
        return len(self._last)

    def note(self, guild_id: int, granting: frozenset[str], *, now: datetime) -> bool:
        """Raise the alarm for a doubled guild unless it was raised within the interval.

        Parameters
        ----------
        guild_id
            The guild paying more than once.
        granting
            The subscriptions granting it access right now (at least two).
        now
            Timezone-aware current time.

        Returns
        -------
        bool
            Whether the alarm line was logged this time.
        """
        last = self._last.get(guild_id)
        if last is not None and now - last < self._interval:
            return False
        self._last[guild_id] = now
        self._last.move_to_end(guild_id)
        while len(self._last) > self._max_guilds:
            self._last.popitem(last=False)
        logger.error(
            "OPERATOR ALARM. One server has %d subscriptions granting a paid plan. "
            "Review concurrent subscriptions and refunds in Stripe. "
            "See Two payers for one server in DEPLOYMENT.md.",
            len(granting),
        )
        return True


# One per process, like lyvure.llm_failures.KEY_ALARM.
DOUBLE_PAYMENT_ALARM: Final = DoublePaymentAlarm()


async def apply_snapshot(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    snapshot: SubscriptionSnapshot,
    event_id: str | None,
    event_type: str | None,
    expected_version: int,
    now: datetime,
) -> ApplyResult:
    """Apply one snapshot through the compare-and-swap, then update the gate.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The in-memory plan gate to write through to.
    snapshot
        What Stripe says about the subscription.
    event_id, event_type
        The Stripe event driving this write, or None for a reconciliation write.
    expected_version
        The version the caller read before fetching from Stripe.
    now
        When the write is made.

    Returns
    -------
    ApplyResult
        Exactly what `apply_subscription_snapshot` returned.

    Notes
    -----
    The gate is updated only when the write actually committed, and in the same
    step -- which is what makes the gate's in-memory view unable to drift from the
    table while the process runs. A duplicate or conflicting event changes
    neither.
    """
    return await write_through(
        _commit_and_publish(
            conn,
            gate,
            snapshot=snapshot,
            event_id=event_id,
            event_type=event_type,
            expected_version=expected_version,
            now=now,
        )
    )


async def _commit_and_publish(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    snapshot: SubscriptionSnapshot,
    event_id: str | None,
    event_type: str | None,
    expected_version: int,
    now: datetime,
) -> ApplyResult:
    """Serialize durable changes before publishing the version to the gate."""
    result = await apply_subscription_snapshot(
        conn,
        snapshot=snapshot,
        event_id=event_id,
        event_type=event_type,
        expected_version=expected_version,
        now=now,
    )
    source = "webhook" if event_id is not None else "reconciliation"

    if result.outcome is ApplyOutcome.APPLIED and result.record is not None:
        gate.record_applied(result.record)
        logger.info(
            "Applied Stripe update from %s. Status=%s, "
            "cancel_at_period_end=%s, plan=%s, version %d",
            source,
            snapshot.status.value,
            snapshot.cancel_at_period_end,
            "none" if result.record.paid_tier is None else result.record.paid_tier.value,
            result.version,
        )
        if result.previous_guild_id is not None:
            logger.warning(
                "Subscription moved between servers. Check the metadata change in Stripe.",
            )
        granting = gate.plan_for(snapshot.guild_id).standing.granting_subscription_ids
        if len(granting) > 1:
            DOUBLE_PAYMENT_ALARM.note(snapshot.guild_id, granting, now=now)
    elif result.outcome is ApplyOutcome.DUPLICATE_EVENT:
        logger.info("Ignored duplicate Stripe update from %s", source)
    else:
        logger.info(
            "Refused a stale snapshot from %s. Version is now %d",
            source,
            result.version,
        )
    return result
