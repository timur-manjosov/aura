"""Stripe subscription schedules: reading one, and recognising the downgrade Lyvure plans with it.

A downgrade from Pro Plus to Pro takes effect at the end of the paid period
(a product decision, Stufe 6b): Stripe's tool for that is a subscription schedule with two
phases -- the current one, unchanged, until the period ends, then the Pro price
-- released back to a plain subscription afterwards. This module reads a
schedule field by field and answers the two questions the plan routes ask:
is a change already planned (so a second click changes nothing), and is the
schedule one this code could have made (so a schedule made elsewhere, by the
operator or a customer portal, is never overwritten).

Pure: no network, and imports nothing that does. The calls are in
lyvure_web.stripe_api.StripeClient, which turns InvalidScheduleError into its own
StripeUnavailableError.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from lyvure_web.price_plans import PaidPlan, PriceCatalog

# datetime's own ceiling, as in lyvure_web.stripe_api.
MAX_UNIX_SECONDS: Final = 253_402_300_799

_ID_BODY: Final = re.compile(r"[A-Za-z0-9]{1,200}")


class InvalidScheduleError(Exception):
    """A schedule object this code will not act on. Never quotes Stripe text."""


def is_stripe_id(value: object, prefix: str) -> bool:
    """Report whether `value` is ``<prefix>_`` followed by a plain alphanumeric body."""
    return (
        isinstance(value, str)
        and value.startswith(f"{prefix}_")
        and _ID_BODY.fullmatch(value[len(prefix) + 1 :]) is not None
    )


# The schedule statuses under which it still changes something.
LIVE_SCHEDULE_STATUSES: Final = frozenset({"not_started", "active"})
KNOWN_SCHEDULE_STATUSES: Final = frozenset(
    {"not_started", "active", "completed", "released", "canceled"}
)


@dataclass(frozen=True)
class SchedulePhase:
    """One phase: when it runs and the prices of its items."""

    start_date: int
    end_date: int | None
    price_ids: tuple[str, ...]
    single_unit: bool


@dataclass(frozen=True)
class ScheduleView:
    """A subscription schedule, reduced to what a plan change decides with."""

    schedule_id: str
    status: str
    subscription_id: str | None
    phases: tuple[SchedulePhase, ...]
    releases_at_end: bool

    @property
    def live(self) -> bool:
        """Report whether the schedule still changes the subscription.

        Returns
        -------
        bool
            True for ``not_started`` and ``active``.
        """
        return self.status in LIVE_SCHEDULE_STATUSES


@dataclass(frozen=True)
class PlannedChange:
    """A plan change a schedule will make: to which plan, and when."""

    plan: PaidPlan
    at: int


def _unix(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= MAX_UNIX_SECONDS else None


def parse_schedule(payload: object, *, expected_id: str | None = None) -> ScheduleView:
    """Validate a SubscriptionSchedule object.

    Parameters
    ----------
    payload
        What Stripe returned.
    expected_id
        The ID asked for, when one was.

    Returns
    -------
    ScheduleView
        Its ID, status, subscription and phases.

    Raises
    ------
    InvalidScheduleError
        For anything malformed: an unknown status, a phase without a start, a
        price that is not a Price ID. Nothing is guessed.
    """
    if not isinstance(payload, dict) or payload.get("object") != "subscription_schedule":
        raise InvalidScheduleError("Stripe did not return a subscription schedule")
    schedule_id = payload.get("id")
    if not is_stripe_id(schedule_id, "sub_sched") or (
        expected_id is not None and schedule_id != expected_id
    ):
        raise InvalidScheduleError("Stripe's subscription schedule has no usable id")
    assert isinstance(schedule_id, str)
    status = payload.get("status")
    if status not in KNOWN_SCHEDULE_STATUSES:
        raise InvalidScheduleError("Stripe's subscription schedule has an unknown status")
    raw_subscription = payload.get("subscription")
    if isinstance(raw_subscription, dict):
        raw_subscription = raw_subscription.get("id")
    subscription_id = raw_subscription if is_stripe_id(raw_subscription, "sub") else None
    raw_phases = payload.get("phases")
    if not isinstance(raw_phases, list) or len(raw_phases) > 20:
        raise InvalidScheduleError("Stripe's subscription schedule has no usable phases")
    phases: list[SchedulePhase] = []
    for raw_phase in raw_phases:
        if not isinstance(raw_phase, dict):
            raise InvalidScheduleError("Stripe's subscription schedule has a malformed phase")
        start = _unix(raw_phase.get("start_date"))
        raw_end = raw_phase.get("end_date")
        end = None if raw_end is None else _unix(raw_end)
        items = raw_phase.get("items")
        if start is None or (raw_end is not None and end is None) or not isinstance(items, list):
            raise InvalidScheduleError("Stripe's subscription schedule has a malformed phase")
        price_ids: list[str] = []
        for item in items:
            price = item.get("price") if isinstance(item, dict) else None
            if isinstance(price, dict):
                price = price.get("id")
            if not is_stripe_id(price, "price"):
                raise InvalidScheduleError("Stripe's subscription schedule has a malformed item")
            assert isinstance(price, str)
            price_ids.append(price)
        quantity = items[0].get("quantity") if len(items) == 1 else None
        single_unit = type(quantity) is int and quantity == 1
        phases.append(SchedulePhase(start, end, tuple(price_ids), single_unit))
    return ScheduleView(
        schedule_id,
        status,
        subscription_id,
        tuple(phases),
        payload.get("end_behavior") == "release",
    )


def _phase_plan(phase: SchedulePhase, catalog: PriceCatalog) -> PaidPlan | None:
    if len(phase.price_ids) != 1:
        return None
    slot = catalog.slot_of(phase.price_ids[0])
    return None if slot is None else slot.plan


def planned_change(
    schedule: ScheduleView, *, catalog: PriceCatalog, current_plan: PaidPlan, now: int
) -> PlannedChange | None:
    """Return the plan change a live schedule will make, if it is one Lyvure recognises.

    Parameters
    ----------
    schedule
        The schedule attached to the subscription.
    catalog
        The configured prices.
    current_plan
        The plan the subscription is on now.
    now
        Unix time.

    Returns
    -------
    PlannedChange or None
        The first future phase on one configured price of another plan, with
        its start; None when the schedule is not live or plans no such change.
    """
    if not schedule.live:
        return None
    for phase in schedule.phases:
        if phase.start_date <= now:
            continue
        plan = _phase_plan(phase, catalog)
        if plan is not None and plan != current_plan:
            return PlannedChange(plan=plan, at=phase.start_date)
    return None


def is_resumable_own_schedule(schedule: ScheduleView, *, current_price_id: str, now: int) -> bool:
    """Report whether a live schedule only mirrors the subscription, with nothing planned yet.

    Parameters
    ----------
    schedule
        The schedule attached to the subscription.
    current_price_id
        The subscription's single price now.
    now
        Unix time.

    Returns
    -------
    bool
        True for exactly one current phase at the existing price.

    Notes
    -----
    Creating a schedule from the subscription leaves this intermediate state.
    An empty, elapsed, overlapping or future phase set is insufficient evidence.
    """
    if schedule.status != "active" or len(schedule.phases) != 1:
        return False
    (phase,) = schedule.phases
    return (
        phase.single_unit
        and phase.start_date <= now
        and (phase.end_date is None or now < phase.end_date)
        and phase.price_ids == (current_price_id,)
    )
