"""A server's plan page, and changing the plan of a subscription that is already paid (Stufe 6b).

ROUTES

  * GET  /api/billing/guilds/{guild_id}/plan -- what the plan page shows: the
    server's plan and why, this month's AI answers when the bot counts them,
    what can be bought with its amounts (read from Stripe, never written
    here), and -- for the person who pays, only -- their subscription's plan,
    interval and any planned change.
  * POST /api/billing/plan/upgrade -- Pro to Pro Plus, now. Stripe invoices the
    prorated difference at once; the change stays pending until that invoice
    is paid (``payment_behavior=pending_if_incomplete``).
  * POST /api/billing/plan/downgrade -- Pro Plus to Pro at the end of the
    period, through a subscription schedule with two phases. Nothing is
    refunded; nothing is deleted.
  * POST /api/billing/plan/downgrade/cancel -- take a planned downgrade back
    (the schedule is released; the subscription stays as it is).

WHO MAY CHANGE A PLAN, checked on every request, in this order, cheapest
first: a request only this site's page can send (lyvure_web.cross_site), a body
that is exactly ``{"guild_id"}``, a live session, the user's own limit, the
user's freshly fetched servers from Discord with Manage Server or
Administrator in this one and Lyvure in it, the server's limit, the bot's own
fresh check of the same (``/guilds/billing/authorize``), and finally: the
caller is the purchaser of record of the server's one subscription in force,
which Stripe -- read again, not the bot's copy -- still says is theirs, active,
paid, not ending, on one item and with no other change planned.

The bot is the only writer of plan state. A paid upgrade triggers an
immediate read and versioned sync. Webhooks and reconciliation repeat the
same authoritative read and pick up a downgrade when the period turns.

The browser names a server, nothing else: the target price is derived from
the subscription's own plan and interval (a plan change never changes the
interval, and never moves to a founder price).

Log lines name the server and the outcome, never a user, a customer or
Stripe's error text.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum, auto
from typing import Final, Literal

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse

from lyvure_web.billing_sync import (
    LivemodeMismatchError,
    SyncConflictError,
    SyncOutcome,
    sync_subscription,
)
from lyvure_web.bot_billing import BotBillingError, GuildPlanView, SubscriptionView
from lyvure_web.context import (
    ServiceContext,
    get_context,
    resolve_active_session,
    session_json,
    session_refusal,
)
from lyvure_web.cross_site import refuse_cross_site_write
from lyvure_web.discord_api import DiscordAPIError
from lyvure_web.errors import ErrorCode, error_response
from lyvure_web.guild_access import (
    canonical_guild_id,
    managed_guild_with_lyvure,
    rate_limited_response,
    resolve_caller,
)
from lyvure_web.price_plans import PriceCatalog
from lyvure_web.routes.billing import browser_plan, read_guild_id
from lyvure_web.stripe_api import (
    GUILD_METADATA_KEY,
    PURCHASER_METADATA_KEY,
    StripeAPIError,
    StripeRejectedError,
    SubscriptionSnapshot,
    UpgradeFailedError,
)
from lyvure_web.stripe_schedules import (
    PlannedChange,
    ScheduleView,
    is_resumable_own_schedule,
    planned_change,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/billing", tags=["plans"])

# Fallback for changes without an invoice identity. A paid upgrade uses
# the latest invoice so two clicks either side of a boundary still agree.
PLAN_CHANGE_IDEMPOTENCY_WINDOW_SECONDS: Final = 600

_PlanChange = Literal["upgrade", "downgrade", "downgrade_cancel"]


@dataclass(frozen=True)
class _OwnSubscription:
    """The caller's subscription as Stripe holds it now, and what is planned for it."""

    snapshot: SubscriptionSnapshot
    schedule: ScheduleView | None
    pending: PlannedChange | None


class _Switch(Enum):
    """What the payer can safely do with a period-end downgrade."""

    AVAILABLE = auto()
    PREPARED = auto()
    PLANNED = auto()
    UNAVAILABLE = auto()


def _switch_state(
    snapshot: SubscriptionSnapshot, schedule: ScheduleView | None, catalog: PriceCatalog, now: int
) -> _Switch:
    """Classify the same provider state for display, retry, confirmation and release.

    Notes
    -----
    Only a single matching Pro Plus phase can be resumed. A completed switch
    requires the exact Pro price for the unchanged interval at the paid boundary.
    Other schedules remain readable but the plan page does not edit them.
    """
    if (
        snapshot.plan != "pro_plus"
        or snapshot.price_id is None
        or snapshot.interval is None
        or not snapshot.current_period_start <= now < snapshot.current_period_end
    ):
        return _Switch.UNAVAILABLE
    if schedule is None:
        return _Switch.AVAILABLE
    if (
        schedule.subscription_id != snapshot.subscription_id
        or schedule.status != "active"
        or not schedule.releases_at_end
    ):
        return _Switch.UNAVAILABLE
    if is_resumable_own_schedule(schedule, current_price_id=snapshot.price_id, now=now):
        if schedule.phases[0].end_date in (None, snapshot.current_period_end):
            return _Switch.PREPARED
        return _Switch.UNAVAILABLE
    target = catalog.plan_change_price("pro", snapshot.interval)
    if len(schedule.phases) != 2 or target is None:
        return _Switch.UNAVAILABLE
    current, future = schedule.phases
    if (
        current.single_unit
        and current.price_ids == (snapshot.price_id,)
        and current.start_date <= now
        and current.end_date == snapshot.current_period_end == future.start_date
        and future.single_unit
        and future.price_ids == (target,)
        and (future.end_date is None or future.end_date > future.start_date)
    ):
        return _Switch.PLANNED
    return _Switch.UNAVAILABLE


def plan_change_idempotency_key(
    *,
    change: _PlanChange,
    user_id: str,
    guild_id: str,
    subscription_id: str,
    target: str,
    now: float,
    invoice_id: str | None = None,
) -> str:
    """Identify a Stripe operation by payer, target and billing attempt.

    Parameters
    ----------
    change
        Which change (each is its own Stripe write).
    user_id, guild_id, subscription_id
        Who changes what.
    target
        The price moved to or the schedule released.
    now
        Fallback window for writes without a billing attempt.
    invoice_id
        The same invoice identifies a double click even across a clock
        boundary. A declined attempt generates a new invoice for a retry.

    Returns
    -------
    str
        A hex digest: Stripe stores no readable pairing of a user and a server.
    """
    window = invoice_id or str(int(now // PLAN_CHANGE_IDEMPOTENCY_WINDOW_SECONDS))
    material = (
        f"aura-plan-change:v1:{change}:{user_id}:{guild_id}:{subscription_id}:{target}:{window}"
    ).encode()
    return hashlib.sha256(material).hexdigest()


def _owned_in_force(plan: GuildPlanView, user_id: str) -> list[SubscriptionView]:
    return [
        subscription
        for subscription in plan.subscriptions
        if subscription.grants_access and subscription.purchaser_user_id == user_id
    ]


async def _read_own_subscription(
    context: ServiceContext, subscription: SubscriptionView, *, now: int
) -> _OwnSubscription:
    """Read the subscription and its schedule from Stripe. Raises StripeAPIError."""
    snapshot = await context.stripe.retrieve_subscription(subscription.subscription_id)
    schedule = None
    pending = None
    if snapshot.schedule_id is not None:
        schedule = await context.stripe.retrieve_schedule(snapshot.schedule_id)
        if snapshot.plan is not None:
            pending = planned_change(
                schedule, catalog=context.stripe.catalog, current_plan=snapshot.plan, now=now
            )
    return _OwnSubscription(snapshot=snapshot, schedule=schedule, pending=pending)


# Changes require both the bot's active entitlement and a fresh Stripe read.
# A settled proration may have displaced the service invoice in latest_invoice.
def _changeable(
    snapshot: SubscriptionSnapshot,
    *,
    guild_id: str,
    user_id: str,
    live: bool,
    plan: GuildPlanView,
    owned: SubscriptionView,
) -> bool:
    """Whether Stripe's own copy allows a plan change now (the bot's copy may lag)."""
    return (
        snapshot.guild_id == guild_id
        and snapshot.purchaser_user_id == user_id
        and snapshot.livemode == live
        and snapshot.status == "active"
        and snapshot.customer_id == owned.customer_id
        and not snapshot.change_pending
        and plan.paid_through == snapshot.current_period_end
        and (not plan.tiers_enabled or snapshot.plan == plan.plan)
        and (snapshot.paid_invoice_id is not None or snapshot.latest_is_plan_change)
        and not snapshot.cancel_at_period_end
        and snapshot.cancel_at is None
        and not snapshot.collection_paused
        and snapshot.plan is not None
        and snapshot.interval is not None
        and snapshot.item_id is not None
        and snapshot.price_id is not None
    )


@router.get("/guilds/{guild_id}/plan")
async def guild_plan_page(
    guild_id: str, request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """What one server's plan page shows, for a caller who manages it.

    Parameters
    ----------
    guild_id
        The server, in its canonical spelling.
    request
        The incoming request.
    context
        The shared context.

    Returns
    -------
    Response
        ``{plan, usage, offers, own_subscription,
        own_subscription_unavailable, actions}`` and, only while the founder
        price is on sale, ``founder_until``; or a JSON error: 400, 401,
        403 `guild_not_manageable`, 404 `lyvure_not_in_guild`, 429, 503
        (`discord_unavailable`, `billing_unavailable`).

    Notes
    -----
    ``offers`` is None when the prices cannot be vouched for (Stripe
    unreadable for longer than the cache's maximum age, or misconfigured):
    the page then names the plans without amounts and offers nothing to buy.
    ``founder_until`` is present only for a new sale during its window.
    The existing payer sees their own price and billing interval. A switch
    always shows the regular price, even during a founder sale.
    ``own_subscription`` is the caller's own subscription only; another
    admin sees the server's plan, never who pays or what is planned.
    """
    canonical = canonical_guild_id(guild_id)
    if canonical is None or request.query_params:
        return error_response(ErrorCode.INVALID_REQUEST, status_code=400)
    caller = await resolve_caller(request, context, max_age_seconds=0)
    if isinstance(caller, Response):
        return caller
    guild = await managed_guild_with_lyvure(caller, canonical, context)
    if isinstance(guild, Response):
        return guild
    user_id = caller.session.user.id
    wait = context.plan_limiter.acquire_read(user_id)
    if wait is not None:
        logger.info("Refused a plan page read: over the user's limit")
        return rate_limited_response(wait)

    try:
        visible = await context.bot_billing.get_guild_plans([canonical], actor_user_id=user_id)
        if canonical not in visible:
            return error_response(ErrorCode.GUILD_NOT_MANAGEABLE, status_code=403)
        plan = visible[canonical]
    except BotBillingError as exc:
        logger.warning("Could not read a server's plan from the bot (%s)", type(exc).__name__)
        return error_response(ErrorCode.BILLING_UNAVAILABLE, status_code=503)
    try:
        usage = await context.bot_billing.get_plan_usage(canonical)
    except BotBillingError as exc:
        # The count is a courtesy; the page works without it.
        logger.warning("Could not read a server's usage from the bot (%s)", type(exc).__name__)
        usage = None

    now = time.time()
    catalog = context.stripe.catalog
    owned = _owned_in_force(plan, user_id)
    own: _OwnSubscription | None = None
    own_unavailable = False
    if len(owned) == 1:
        try:
            own = await _read_own_subscription(context, owned[0], now=int(now))
        except StripeAPIError as exc:
            logger.warning(
                "Could not read a payer's subscription for the plan page (%s)", type(exc).__name__
            )
            own_unavailable = True

    price_id = own.snapshot.price_id if own is not None else None
    offers = None
    if not owned or price_id is not None:
        offers = await context.price_book.offers(
            tiers_enabled=plan.tiers_enabled, now_utc=now, owned_price_id=price_id
        )
    countries_unconfirmed = plan.can_subscribe and not context.settings.checkout_countries_confirmed
    can_buy = plan.can_subscribe and bool(offers) and not countries_unconfirmed
    founder_open = (
        can_buy
        and offers is not None
        and catalog.founder_until is not None
        and catalog.founder_active(datetime.fromtimestamp(now, tz=UTC))
        and any(offer.founder for offer in offers)
    )
    can_upgrade = can_downgrade = can_cancel_downgrade = False
    own_payload: dict[str, object] | None = None
    if own is not None:
        snapshot = own.snapshot
        switch = _switch_state(snapshot, own.schedule, catalog, int(now))
        changeable = _changeable(
            snapshot,
            guild_id=canonical,
            user_id=user_id,
            live=context.settings.stripe_live_mode,
            plan=plan,
            owned=owned[0],
        ) and (plan.in_force_subscription_count == 1)
        no_schedule = own.schedule is None or not own.schedule.live
        interval = snapshot.interval
        if changeable and interval is not None and offers is not None:
            can_upgrade = (
                snapshot.plan == "pro"
                and plan.tiers_enabled
                and no_schedule
                and catalog.plan_change_price("pro_plus", interval) is not None
            )
            can_downgrade = (
                switch in {_Switch.AVAILABLE, _Switch.PREPARED}
                and catalog.plan_change_price("pro", interval) is not None
            )
        can_cancel_downgrade = (
            switch in {_Switch.PREPARED, _Switch.PLANNED}
            and snapshot.guild_id == canonical
            and snapshot.customer_id == owned[0].customer_id
            and not snapshot.change_pending
            and snapshot.purchaser_user_id == user_id
            and snapshot.livemode == context.settings.stripe_live_mode
            and plan.in_force_subscription_count == 1
        )
        own_payload = {
            "plan": snapshot.plan,
            "interval": snapshot.interval,
            "current_period_end": snapshot.current_period_end,
            "cancel_at": snapshot.cancel_at,
            "pending_change": None
            if own.pending is None
            else {"plan": own.pending.plan, "at": own.pending.at},
            "upgrade_payment_pending": snapshot.change_pending,
        }

    browser = browser_plan(plan, user_id=user_id)
    return session_json(
        request,
        {
            "plan": browser,
            "usage": None
            if usage is None
            else {
                "month_used": usage.month_used,
                "month_limit": usage.month_limit,
                "resets_at": usage.resets_at,
            },
            "offers": None
            if offers is None
            else [
                {
                    "plan": offer.plan,
                    "interval": offer.interval,
                    "amounts": dict(offer.amounts),
                    # Only on a founder offer: with the founder price off or
                    # over, the word appears nowhere in the answer.
                    **({"founder": True} if offer.founder else {}),
                }
                for offer in offers
            ],
            **({"checkout_countries_unconfirmed": True} if countries_unconfirmed else {}),
            "own_subscription": own_payload,
            "own_subscription_unavailable": own_unavailable,
            **(
                {"founder_until": int(catalog.founder_until.timestamp())}
                if founder_open and catalog.founder_until is not None
                else {}
            ),
            "actions": {
                "buy": can_buy,
                "upgrade": can_upgrade,
                "downgrade": can_downgrade,
                "cancel_downgrade": can_cancel_downgrade,
                "cancel": plan.plan != "free" and bool(owned),
            },
        },
    )


@dataclass(frozen=True)
class _Authorized:
    """A plan change everyone agreed to look at: the server, the payer, Stripe's copy."""

    guild_id: str
    user_id: str
    plan: GuildPlanView
    own: _OwnSubscription


async def _authorize_change(
    change: _PlanChange, request: Request, context: ServiceContext
) -> _Authorized | Response:
    """Every check a plan change runs before Stripe is written, in order, cheapest first."""
    refusal = refuse_cross_site_write(request, context.settings.frontend_origin)
    if refusal is not None:
        return refusal
    if request.query_params:
        return error_response(ErrorCode.INVALID_REQUEST, status_code=400)
    guild_id = await read_guild_id(request)
    if isinstance(guild_id, Response):
        return guild_id

    try:
        resolved = await resolve_active_session(request, context)
    except DiscordAPIError:
        return error_response(ErrorCode.DISCORD_UNAVAILABLE, status_code=503)
    if resolved is None:
        return error_response(ErrorCode.NOT_AUTHENTICATED, status_code=401)
    wait = context.plan_limiter.acquire_user(resolved[1].user.id)
    if wait is not None:
        logger.info("Refused a plan change: over the user's limit")
        return rate_limited_response(wait)

    caller = await resolve_caller(
        request,
        context,
        max_age_seconds=0,
    )
    if isinstance(caller, Response):
        return caller
    guild = await managed_guild_with_lyvure(caller, guild_id, context)
    if isinstance(guild, Response):
        return guild
    wait = context.plan_limiter.acquire_guild(guild_id)
    if wait is not None:
        logger.info("Refused a plan change: over the server's limit")
        return rate_limited_response(wait)
    user_id = caller.session.user.id

    try:
        visible = await context.bot_billing.get_guild_plans([guild_id], actor_user_id=user_id)
    except BotBillingError as exc:
        logger.warning("Could not read the plan for a change (%s)", type(exc).__name__)
        return error_response(ErrorCode.BILLING_UNAVAILABLE, status_code=503)
    if guild_id not in visible:
        return error_response(ErrorCode.GUILD_NOT_MANAGEABLE, status_code=403)
    plan = visible[guild_id]

    owned = _owned_in_force(plan, user_id)
    if not owned:
        # One answer for "nobody pays" and "someone else pays".
        return error_response(ErrorCode.NOT_BILLING_OWNER, status_code=403)
    if len(owned) != 1 or plan.in_force_subscription_count != 1:
        # Two subscriptions in force for one server: which one is changed is
        # not this page's guess. One of them is cancelled first.
        logger.info(
            "Refused a plan change for guild %s: more than one subscription in force", guild_id
        )
        return error_response(ErrorCode.PLAN_CHANGE_CONFLICT, status_code=409)

    try:
        own = await _read_own_subscription(context, owned[0], now=int(time.time()))
    except StripeAPIError as exc:
        logger.warning(
            "Refused a plan change for guild %s: Stripe unreadable (%s)",
            guild_id,
            type(exc).__name__,
        )
        return error_response(ErrorCode.PAYMENT_PROVIDER_UNAVAILABLE, status_code=503)
    snapshot = own.snapshot
    if (
        snapshot.guild_id != guild_id
        or snapshot.purchaser_user_id != user_id
        or snapshot.customer_id != owned[0].customer_id
    ):
        # The bot's copy and Stripe disagree about whose it is: Stripe's word
        # is newer, and it is not this caller's (or not this server's).
        logger.warning("Refused a plan change for guild %s: Stripe's metadata disagrees", guild_id)
        return error_response(ErrorCode.NOT_BILLING_OWNER, status_code=403)
    if snapshot.livemode != context.settings.stripe_live_mode or (
        own.schedule is not None
        and own.schedule.live
        and own.schedule.subscription_id != snapshot.subscription_id
    ):
        return error_response(ErrorCode.PLAN_CHANGE_CONFLICT, status_code=409)
    if snapshot.change_pending:
        return error_response(ErrorCode.UPGRADE_PAYMENT_PENDING, status_code=409)
    if change != "downgrade_cancel" and not _changeable(
        snapshot,
        guild_id=guild_id,
        user_id=user_id,
        live=context.settings.stripe_live_mode,
        plan=plan,
        owned=owned[0],
    ):
        logger.info(
            "Refused a plan change for guild %s: the subscription cannot change now (status %s)",
            guild_id,
            snapshot.status,
        )
        return error_response(ErrorCode.PLAN_CHANGE_CONFLICT, status_code=409)
    return _Authorized(guild_id=guild_id, user_id=user_id, plan=plan, own=own)


async def _before_change(
    request: Request, context: ServiceContext, change: _Authorized
) -> Response | None:
    """Finish the decision immediately before the first payment write.

    Notes
    -----
    Pricing and schedule reads may take several round trips. Use the
    existing bot confirmation here, after preparation. Once a change
    starts, finish it and reconcile the result with the bot.
    """
    if (retired := session_refusal(request)) is not None:
        return retired
    try:
        allowed = await context.bot_billing.authorize_plan_change(
            guild_id=change.guild_id, actor_user_id=change.user_id
        )
    except BotBillingError as exc:
        logger.warning("Could not confirm a plan change (%s)", type(exc).__name__)
        return error_response(ErrorCode.BILLING_UNAVAILABLE, status_code=503)
    if not allowed:
        return error_response(ErrorCode.GUILD_NOT_MANAGEABLE, status_code=403)
    return session_refusal(request)


def _stripe_failure(action: str, guild_id: str, exc: StripeAPIError) -> Response:
    """The fixed answer for a failed Stripe write; Stripe's own text stays in no answer."""
    if isinstance(exc, StripeRejectedError):
        logger.error(
            "Stripe refused a %s for guild %s (status %d)", action, guild_id, exc.status_code
        )
        return error_response(ErrorCode.PAYMENT_PROVIDER_ERROR, status_code=502)
    logger.warning(
        "Could not reach Stripe for a %s for guild %s (%s)", action, guild_id, type(exc).__name__
    )
    return error_response(ErrorCode.PAYMENT_PROVIDER_UNAVAILABLE, status_code=503)


@router.post("/plan/upgrade")
async def upgrade_plan(
    request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Move the caller's Pro subscription to Pro Plus now, charging the prorated difference.

    Parameters
    ----------
    request
        The incoming request: ``{"guild_id": "<id>"}`` as JSON.
    context
        The shared context.

    Returns
    -------
    Response
        A confirmed request after immediate bot synchronization, HTTP 202
        for a paid change awaiting reconciliation, or a JSON error including
        refusals of every plan change (see the module docstring), 409
        `already_on_plan` for a Pro Plus subscription, 409 `plan_not_offered`
        while three plans are off, 409 `plan_change_conflict` while a change
        is planned, 402 `upgrade_payment_failed` when the prorated invoice
        was not paid (the plan stays where it was; a retry is a new attempt),
        503 `prices_unavailable`, 502/503 for Stripe.
    """
    authorized = await _authorize_change("upgrade", request, context)
    if isinstance(authorized, Response):
        return authorized
    snapshot = authorized.own.snapshot
    if snapshot.plan == "pro_plus":
        return error_response(ErrorCode.ALREADY_ON_PLAN, status_code=409)
    if not authorized.plan.tiers_enabled:
        return error_response(ErrorCode.PLAN_NOT_OFFERED, status_code=409)
    if authorized.own.schedule is not None and authorized.own.schedule.live:
        return error_response(ErrorCode.PLAN_CHANGE_CONFLICT, status_code=409)
    assert snapshot.interval is not None
    assert snapshot.item_id is not None
    target = context.stripe.catalog.plan_change_price("pro_plus", snapshot.interval)
    if target is None:
        return error_response(ErrorCode.PLAN_NOT_OFFERED, status_code=409)
    prices = await context.price_book.current()
    if prices is None or target not in prices:
        return error_response(ErrorCode.PRICES_UNAVAILABLE, status_code=503)
    if (refusal := await _before_change(request, context, authorized)) is not None:
        return refusal
    try:
        applied = await context.stripe.change_subscription_price(
            subscription_id=snapshot.subscription_id,
            item_id=snapshot.item_id,
            price_id=target,
            idempotency_key=plan_change_idempotency_key(
                change="upgrade",
                user_id=authorized.user_id,
                guild_id=authorized.guild_id,
                subscription_id=snapshot.subscription_id,
                target=target,
                invoice_id=snapshot.latest_invoice_id,
                now=time.time(),
            ),
        )
    except UpgradeFailedError:
        return error_response(ErrorCode.UPGRADE_PAYMENT_FAILED, status_code=402)
    except StripeAPIError as exc:
        if isinstance(exc, StripeRejectedError) and exc.requires_action:
            return error_response(ErrorCode.UPGRADE_PAYMENT_PENDING, status_code=409)
        if isinstance(exc, StripeRejectedError) and exc.method_unsupported:
            return error_response(ErrorCode.UPGRADE_METHOD_UNSUPPORTED, status_code=409)
        if isinstance(exc, StripeRejectedError) and exc.status_code == 402:
            return error_response(ErrorCode.UPGRADE_PAYMENT_FAILED, status_code=402)
        return _stripe_failure("plan upgrade", authorized.guild_id, exc)
    if not applied:
        logger.info("Plan upgrade for guild %s waits for its payment", authorized.guild_id)
        return error_response(ErrorCode.UPGRADE_PAYMENT_PENDING, status_code=409)
    # The payment is final. A sync failure must never suggest another purchase.
    try:
        synced = await sync_subscription(
            stripe=context.stripe,
            bot=context.bot_billing,
            subscription_id=snapshot.subscription_id,
            event_id=None,
            event_type=None,
            live_mode=context.settings.stripe_live_mode,
        )
        applied = synced is SyncOutcome.APPLIED
    except (StripeAPIError, BotBillingError, SyncConflictError, LivemodeMismatchError):
        applied = False
    if not applied:
        logger.warning("Paid upgrade awaiting sync for guild %s", authorized.guild_id)
        return JSONResponse({"status": "upgrade_sync_pending"}, status_code=202)
    logger.info(
        "Plan upgrade synchronized for guild %s (%s)", authorized.guild_id, snapshot.interval
    )
    return JSONResponse({"status": "upgrade_requested"})


@router.post("/plan/downgrade")
async def downgrade_plan(
    request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Plan the caller's Pro Plus subscription to become Pro when its period ends.

    Parameters
    ----------
    request
        The incoming request: ``{"guild_id": "<id>"}`` as JSON.
    context
        The shared context.

    Returns
    -------
    Response
        ``{"status": "downgrade_planned", "at": <unix>}`` -- also, with no
        second write, when the same downgrade is already planned -- or a JSON
        error: the refusals of every plan change, 409 `already_on_plan` for a
        Pro subscription, 409 `plan_change_conflict` for a schedule Lyvure did
        not make, 503 `prices_unavailable`, 502/503 for Stripe.

    Notes
    -----
    Allowed while three plans are off, too: paying less is never refused.
    """
    authorized = await _authorize_change("downgrade", request, context)
    if isinstance(authorized, Response):
        return authorized
    own = authorized.own
    snapshot = own.snapshot
    if snapshot.plan == "pro":
        return error_response(ErrorCode.ALREADY_ON_PLAN, status_code=409)
    switch = _switch_state(snapshot, own.schedule, context.stripe.catalog, int(time.time()))
    if switch is _Switch.PLANNED:
        return JSONResponse({"status": "downgrade_planned", "at": snapshot.current_period_end})
    if switch is _Switch.UNAVAILABLE:
        return error_response(ErrorCode.PLAN_CHANGE_CONFLICT, status_code=409)
    assert snapshot.interval is not None and snapshot.price_id is not None
    target = context.stripe.catalog.plan_change_price("pro", snapshot.interval)
    if target is None:
        return error_response(ErrorCode.PLAN_NOT_OFFERED, status_code=409)
    prices = await context.price_book.current()
    if prices is None or target not in prices:
        return error_response(ErrorCode.PRICES_UNAVAILABLE, status_code=503)

    now = int(time.time())
    schedule = own.schedule

    def key(step: str) -> str:
        return (
            plan_change_idempotency_key(
                change="downgrade",
                user_id=authorized.user_id,
                guild_id=authorized.guild_id,
                subscription_id=snapshot.subscription_id,
                target=target,
                now=float(now),
            )
            + step
        )

    if (refusal := await _before_change(request, context, authorized)) is not None:
        return refusal
    try:
        if schedule is None:
            created = await context.stripe.create_schedule_from_subscription(
                subscription_id=snapshot.subscription_id,
                idempotency_key=key("-schedule"),
            )
            # Read back, not trusted from the answer: within one window Stripe
            # replays a creation verbatim -- also one whose schedule a "take
            # back" has released since (downgrade, take back, downgrade within
            # minutes). Only a schedule live on this subscription now is used.
            schedule = await context.stripe.retrieve_schedule(created.schedule_id)
            if not schedule.live or schedule.subscription_id != snapshot.subscription_id:
                schedule = await context.stripe.create_schedule_from_subscription(
                    subscription_id=snapshot.subscription_id,
                    idempotency_key=key(f"-schedule-{time.time_ns()}"),
                )
        switch = _switch_state(snapshot, schedule, context.stripe.catalog, int(time.time()))
        if switch is _Switch.PLANNED:
            # An identical request finished after our subscription read.
            return JSONResponse({"status": "downgrade_planned", "at": snapshot.current_period_end})
        if switch is not _Switch.PREPARED:
            return error_response(ErrorCode.PLAN_CHANGE_CONFLICT, status_code=409)
        updated = await context.stripe.plan_price_change_at_period_end(
            schedule_id=schedule.schedule_id,
            current_price_id=snapshot.price_id,
            current_phase_start=schedule.phases[0].start_date,
            period_end=snapshot.current_period_end,
            target_price_id=target,
            interval=snapshot.interval,
            metadata={
                GUILD_METADATA_KEY: authorized.guild_id,
                PURCHASER_METADATA_KEY: authorized.user_id,
            },
            idempotency_key=key(f"-phases-{schedule.schedule_id}"),
        )
    except StripeAPIError as exc:
        return _stripe_failure("plan downgrade", authorized.guild_id, exc)
    if (
        _switch_state(snapshot, updated, context.stripe.catalog, int(time.time()))
        is not _Switch.PLANNED
    ):
        return error_response(ErrorCode.PAYMENT_PROVIDER_UNAVAILABLE, status_code=503)
    at = snapshot.current_period_end
    logger.info("Plan downgrade planned for guild %s", authorized.guild_id)
    return JSONResponse({"status": "downgrade_planned", "at": at})


@router.post("/plan/downgrade/cancel")
async def cancel_planned_downgrade(
    request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Take back a planned downgrade: the subscription stays on Pro Plus.

    Parameters
    ----------
    request
        The incoming request: ``{"guild_id": "<id>"}`` as JSON.
    context
        The shared context.

    Returns
    -------
    Response
        ``{"status": "downgrade_cancelled"}``, or a JSON error: the refusals
        of every plan change, 409 `no_planned_change` when nothing is planned,
        409 `plan_change_conflict` for a schedule Lyvure did not make, 502/503
        for Stripe.
    """
    authorized = await _authorize_change("downgrade_cancel", request, context)
    if isinstance(authorized, Response):
        return authorized
    own = authorized.own
    schedule = own.schedule
    if schedule is None or _switch_state(
        own.snapshot, schedule, context.stripe.catalog, int(time.time())
    ) not in {_Switch.PREPARED, _Switch.PLANNED}:
        return error_response(ErrorCode.NO_PLANNED_CHANGE, status_code=409)
    if (refusal := await _before_change(request, context, authorized)) is not None:
        return refusal
    try:
        await context.stripe.release_schedule(
            schedule_id=schedule.schedule_id,
            idempotency_key=plan_change_idempotency_key(
                change="downgrade_cancel",
                user_id=authorized.user_id,
                guild_id=authorized.guild_id,
                subscription_id=own.snapshot.subscription_id,
                target=schedule.schedule_id,
                now=time.time(),
            ),
        )
    except StripeAPIError as exc:
        return _stripe_failure("downgrade cancellation", authorized.guild_id, exc)
    logger.info("Planned downgrade taken back for guild %s", authorized.guild_id)
    return JSONResponse({"status": "downgrade_cancelled"})
