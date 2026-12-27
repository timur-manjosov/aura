"""Billing actions a signed-in admin can take: see plans, start a checkout, open the billing portal.

WHO MAY DO WHAT, decided here and nowhere else:

  * GET  /api/billing/guilds   -- plans for the guilds on this user's dashboard,
    i.e. exactly the guilds 4b's two-condition filter already selects.
  * POST /api/billing/checkout -- a subscription for ONE of those guilds, on
    a plan and an interval named from a fixed list (Stufe 6b). The
    guild ID in the body is only a request: it is checked, server-side and
    against Discord's live answer, to be a guild this user manages and Lyvure is
    in, before anything is sent to Stripe. The ID that reaches Stripe's
    metadata is the checked one. The browser never names a price: the server
    maps (plan, interval) to the configured Price ID itself
    (lyvure_web.price_plans), and refuses anything else.
    Only a guild whose plan a subscription decides can be bought for: with
    billing not enforced, or on a complimentary guild, paying changes nothing.
  * POST /api/billing/portal   -- Stripe's billing portal for a subscription
    THIS user paid for. Managing the guild is not enough: another admin of the
    same server cannot open the payer's portal. Both current manager status
    and recorded ownership are required on every visit.

CROSS-SITE REQUESTS. Both POST routes change state at Stripe, so both refuse
anything a third-party page could send with the user's cookie: the body must be
application/json (an HTML form cannot send that, and a cross-origin fetch that
sets it needs a CORS preflight this service never answers), an Origin header,
when present, must be this service's own frontend origin, and a browser that
labels the request cross-site is refused outright. SameSite=Lax on the session
cookie already withholds it from cross-site POSTs; these checks hold even if a
future cookie change weakens that.

Every refusal is a code, never prose, and none reveals whether a guild the user
cannot see has a subscription.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Final

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse

from lyvure_web.bot_billing import BotBillingError, GuildPlanView
from lyvure_web.context import (
    ServiceContext,
    get_context,
    resolve_active_session,
    session_json,
    session_refusal,
)
from lyvure_web.discord_api import DiscordAPIError, DiscordAuthError
from lyvure_web.errors import ErrorCode, error_response
from lyvure_web.guild_selection import ManageableGuild, select_manageable_guilds
from lyvure_web.permissions import parse_snowflake
from lyvure_web.price_plans import INTERVALS, PAID_PLANS, Interval, PaidPlan
from lyvure_web.request_bodies import BodyTooLargeError, parse_json_object, read_bounded_body
from lyvure_web.sessions import Session
from lyvure_web.stripe_api import StripeAPIError, StripeRejectedError, UnsafePortalError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/billing", tags=["billing"])

# {"guild_id": "<20 digits>"} is under 40 bytes. 4 KiB leaves room for nothing
# but whitespace, and refuses anything else.
MAX_BILLING_REQUEST_BYTES = 4096

# Two clicks on "Subscribe" within this window -- a double click, a second tab,
# a retry after a slow response -- reuse ONE Checkout Session through Stripe's
# idempotency key instead of opening two payable pages for the same guild.
CHECKOUT_IDEMPOTENCY_WINDOW_SECONDS = 600

# The fields a checkout request may carry. Before Stufe 6b the body was the
# guild alone; such a body still means what it meant then -- Pro, monthly --
# so a page loaded before a deploy keeps buying what it showed.
_CHECKOUT_FIELDS: Final = frozenset({"guild_id", "plan", "interval", "confirm_concurrent"})


def _refuse_cross_site(request: Request, context: ServiceContext) -> Response | None:
    """The cross-site request checks every state-changing billing route runs first."""
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "application/json":
        return error_response(ErrorCode.UNSUPPORTED_MEDIA_TYPE, status_code=415)
    origins = request.headers.getlist("origin")
    if len(origins) > 1 or (
        origins and origins[0].strip().lower() != context.settings.frontend_origin
    ):
        logger.warning("Refused a billing request from a foreign origin")
        return error_response(ErrorCode.FORBIDDEN_ORIGIN, status_code=403)
    if request.headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
        logger.warning("Refused a billing request the browser marked cross-site")
        return error_response(ErrorCode.FORBIDDEN_ORIGIN, status_code=403)
    return None


def _canonical_body_guild_id(raw_guild_id: object) -> str | None:
    """A body's guild ID in its one canonical form, or None."""
    if not isinstance(raw_guild_id, str):
        return None
    parsed = parse_snowflake(raw_guild_id)
    # Canonical form only: " 123", "0123" and "١٢٣" all normalise to 123 in
    # parse_snowflake, and a value that is not literally the ID it normalises
    # to is a caller that is not the frontend.
    if parsed is None or parsed != raw_guild_id or int(parsed) <= 0:
        return None
    return parsed


async def _read_body(request: Request) -> dict[str, object] | Response:
    """The request's JSON object, bounded, or the refusal to send."""
    try:
        raw = await read_bounded_body(request, MAX_BILLING_REQUEST_BYTES)
    except BodyTooLargeError:
        return error_response(ErrorCode.PAYLOAD_TOO_LARGE, status_code=413)
    body = parse_json_object(raw)
    if body is None:
        return error_response(ErrorCode.INVALID_REQUEST, status_code=400)
    return body


async def read_guild_id(request: Request) -> str | Response:
    """The one field these routes accept, in its one canonical form, or the refusal to send."""
    body = await _read_body(request)
    if isinstance(body, Response):
        return body
    guild_id = _canonical_body_guild_id(body.get("guild_id"))
    if set(body) != {"guild_id"} or guild_id is None:
        return error_response(ErrorCode.INVALID_REQUEST, status_code=400)
    return guild_id


@dataclass(frozen=True)
class CheckoutRequest:
    """What a checkout request may ask for, each part from a fixed list."""

    guild_id: str
    plan: PaidPlan
    interval: Interval
    # Legacy clients may still send this field. It never changes admission.
    confirm_concurrent: bool


def parse_checkout_request(body: dict[str, object]) -> CheckoutRequest | None:
    """Validate a checkout body; None for anything but the fixed shapes.

    Parameters
    ----------
    body
        The request's JSON object.

    Returns
    -------
    CheckoutRequest or None
        ``{"guild_id"}`` alone is Pro monthly (the Phase 4c body). Otherwise
        `plan` and `interval` come together, each one of the fixed strings
        (``pro``/``pro_plus``, ``month``/``year``), and `confirm_concurrent`,
        when present, is a JSON boolean. Any other key, type or value -- a
        price ID above all -- is None.
    """
    if not set(body) <= _CHECKOUT_FIELDS:
        return None
    guild_id = _canonical_body_guild_id(body.get("guild_id"))
    if guild_id is None:
        return None
    if ("plan" in body) != ("interval" in body):
        return None
    plan = body.get("plan", "pro")
    interval = body.get("interval", "month")
    confirm = body.get("confirm_concurrent", False)
    if plan not in PAID_PLANS or interval not in INTERVALS or not isinstance(confirm, bool):
        return None
    # `in` compares by equality, and the tuples hold only str: a str subclass
    # aside (JSON produces none), the values are exactly the fixed strings.
    assert isinstance(plan, str) and isinstance(interval, str)
    return CheckoutRequest(
        guild_id=guild_id,
        plan=plan,  # type: ignore[arg-type]
        interval=interval,  # type: ignore[arg-type]
        confirm_concurrent=confirm,
    )


@dataclass(frozen=True)
class _Caller:
    session: Session
    # The session cookie's value is a credential: kept out of this object's repr.
    session_token: str = field(repr=False)
    manageable: list[ManageableGuild]


async def _resolve_caller(
    request: Request, context: ServiceContext, *, overview: bool = False
) -> _Caller | Response:
    """The signed-in user and, freshly from Discord, the guilds they may manage with Lyvure in them."""
    try:
        resolved = await resolve_active_session(request, context)
        if resolved is None:
            return error_response(ErrorCode.NOT_AUTHENTICATED, status_code=401)
        token, session = resolved
        # The dashboard shares the membership list with /api/guilds and
        # filters it through the bot. Every action requires a fresh lookup.
        age = context.settings.user_guilds_cache_ttl_seconds if overview else 0
        user_guilds = await context.user_guilds.get(
            session.tokens.access_token, max_age_seconds=age
        )
        bot_guild_ids = await context.bot_guilds.get()
    except DiscordAuthError:
        context.sessions.delete(request.cookies.get(context.settings.session_cookie_name))
        return error_response(ErrorCode.NOT_AUTHENTICATED, status_code=401)
    except DiscordAPIError as exc:
        # Fails closed for the same reason /api/guilds does: without Discord's
        # answer there is no way to know which guilds this user may act for.
        logger.warning(
            "Could not resolve the caller's guilds from Discord (%s); refusing the request",
            type(exc).__name__,
        )
        return error_response(ErrorCode.DISCORD_UNAVAILABLE, status_code=503)
    return _Caller(session, token, select_manageable_guilds(user_guilds, bot_guild_ids))


def browser_plan(plan: GuildPlanView, *, user_id: str) -> dict[str, object]:
    """What a browser may see of a guild's plan: the standing, never who paid or with which account.

    Parameters
    ----------
    plan
        The guild's plan as the bot reported it.
    user_id
        The caller, used only to decide whether they may open the portal.

    Returns
    -------
    dict[str, object]
        What a browser may see: the standing, and whether this caller can
        manage the subscription. Never the customer ID, never who paid.
        `can_subscribe` is true only where paying would change the plan: the
        plan is decided by subscription and nothing grants it yet.

    Notes
    -----
    A guild on Pro because billing is not enforced, or because the operator
    made it complimentary, is not offered a checkout: a subscription would buy
    it nothing (Phase 4c audit, F-15). The checkout route refuses the same
    guilds, through the same predicate, for a request this page did not make.
    """
    return {
        "tier": plan.tier,
        # Stufe 6b: which plan ("free", "pro", "pro_plus"), and whether three
        # plans are in effect (Pro Plus is offered only then).
        "plan": plan.plan,
        "tiers_enabled": plan.tiers_enabled,
        "basis": plan.basis,
        **({"trial_ends_at": plan.trial_ends_at} if plan.trial_ends_at is not None else {}),
        "standing": plan.standing,
        "access_until": plan.access_until,
        "paid_through": plan.paid_through,
        "active_subscription_count": plan.in_force_subscription_count,
        "can_subscribe": plan.can_subscribe,
        **({"first_payment_pending": True} if plan.first_payment_pending else {}),
        **({"billing_review": True} if plan.billing_review else {}),
        "is_billing_owner": any(
            subscription.purchaser_user_id == user_id for subscription in plan.subscriptions
        ),
    }


def checkout_idempotency_key(
    *, user_id: str, guild_id: str, price_id: str, attempt: int, expires_at: int
) -> str:
    """Bind every retry of the reserved attempt to a single Stripe session.

    Notes
    -----
    A time bucket alone changes during a live session. The bot assigns
    the attempt and expiry once and retains them across web restarts.
    """
    material = f"aura-checkout:v3:{user_id}:{guild_id}:{price_id}:{attempt}:{expires_at}".encode()
    return hashlib.sha256(material).hexdigest()


def checkout_expires_at(*, now: float, session_minutes: int) -> int:
    """The Checkout Session's expiry: fixed for a whole idempotency window.

    Parameters
    ----------
    now
        Current Unix time.
    session_minutes
        The configured session lifetime (30 to 1,430).

    Returns
    -------
    int
        The window's end plus `session_minutes`: between `session_minutes`
        and `session_minutes` + 10 minutes from now, inside Stripe's 30
        minutes to 24 hours.

    Notes
    -----
    Stripe answers a repeated idempotency key with different parameters by
    refusing it. An expiry counted from "now" would differ between two clicks
    of one window and turn a double click into an error; counted from the
    window it is the same for both.
    """
    window_end = (int(now // CHECKOUT_IDEMPOTENCY_WINDOW_SECONDS) + 1) * (
        CHECKOUT_IDEMPOTENCY_WINDOW_SECONDS
    )
    return window_end + session_minutes * 60


@router.get("/guilds")
async def billing_guilds(
    request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Plans for every guild on the caller's dashboard. Possibly none.

    Parameters
    ----------
    request
        The incoming request.
    context
        The shared context: settings, stores and clients.

    Returns
    -------
    Response
        Plans for every guild on the caller's dashboard, possibly none; 401
        without a session.
    """
    caller = await _resolve_caller(request, context, overview=True)
    if isinstance(caller, Response):
        return caller
    guild_ids = [guild.id for guild in caller.manageable]
    try:
        plans = await context.bot_billing.get_guild_plans(
            guild_ids, actor_user_id=caller.session.user.id
        )
    except BotBillingError as exc:
        logger.warning("Could not read plans from the bot: %s", type(exc).__name__)
        return error_response(ErrorCode.BILLING_UNAVAILABLE, status_code=503)
    return session_json(
        request,
        [
            {"id": guild_id, "plan": browser_plan(plans[guild_id], user_id=caller.session.user.id)}
            for guild_id in guild_ids
            if guild_id in plans
        ],
    )


@router.post("/checkout")
async def create_checkout(
    request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Start a Stripe-hosted checkout for one guild the caller may manage, on a chosen plan.

    Parameters
    ----------
    request
        The incoming request.
    context
        The shared context: settings, stores and clients.

    Returns
    -------
    Response
        The hosted checkout URL for the browser to follow, or a JSON error:
        401 without a session, 403 for a guild the caller may not manage, 409
        `nothing_to_buy` when no subscription decides the guild's plan (billing
        not enforced, or the guild complimentary), 409 `already_subscribed`
        when the guild already has a subscription the bot knows about, 409
        `plan_not_offered` for Pro Plus while three plans are off (or a pair
        this deployment does not sell), 409 `checkout_in_progress` with
        ``minutes`` until the existing attempt expires for a different payer
        or offer, 503
        when the bot's answer or the prices cannot be obtained
        (`prices_unavailable`). Every refusal is sent before a session is
        created.

    Notes
    -----
    Whether paying buys anything is read from the bot on every request, never
    cached, and an unreadable answer refuses (503) rather than assuming
    enforcement: a payment can only start on the bot's current word that the
    guild's plan depends on it. What this cannot close is a Checkout Session
    already handed out under enforcement and paid after the operator switched
    enforcement off; the page Stripe hosts is not this service's to withdraw.
    """
    refusal = _refuse_cross_site(request, context)
    if refusal is not None:
        return refusal
    body = await _read_body(request)
    if isinstance(body, Response):
        return body
    wanted = parse_checkout_request(body)
    if wanted is None:
        return error_response(ErrorCode.INVALID_REQUEST, status_code=400)
    guild_id = wanted.guild_id
    caller = await _resolve_caller(request, context)
    if isinstance(caller, Response):
        return caller

    if guild_id not in {guild.id for guild in caller.manageable}:
        # One answer for "does not exist", "you do not manage it" and "Lyvure is
        # not in it", so this route cannot be used to learn which is true.
        logger.info("Checkout requires a managed server with Lyvure")
        return error_response(ErrorCode.GUILD_NOT_MANAGEABLE, status_code=403)

    try:
        visible = await context.bot_billing.get_guild_plans(
            [guild_id], actor_user_id=caller.session.user.id
        )
        if guild_id not in visible:
            return error_response(ErrorCode.GUILD_NOT_MANAGEABLE, status_code=403)
        plan = visible[guild_id]
    except BotBillingError as exc:
        # Fails closed: without the bot's answer there is no way to know whether
        # this guild is already paying, and a second subscription is a real
        # charge to a real card.
        logger.warning(
            "Refused a checkout for guild %s: plans unavailable (%s)", guild_id, type(exc).__name__
        )
        return error_response(ErrorCode.BILLING_UNAVAILABLE, status_code=503)
    if not plan.decided_by_subscription:
        # The dashboard does not offer this (can_subscribe), so only a
        # hand-made request gets here -- and it would charge a real card for
        # a plan the guild already has.
        logger.warning("Refused a checkout for guild %s: plan basis %s", guild_id, plan.basis)
        return error_response(ErrorCode.NOTHING_TO_BUY, status_code=409)
    if plan.first_payment_pending:
        return error_response(ErrorCode.FIRST_PAYMENT_PENDING, status_code=409)
    if not plan.can_subscribe:
        return error_response(ErrorCode.ALREADY_SUBSCRIBED, status_code=409)
    if wanted.plan == "pro_plus" and not plan.tiers_enabled:
        # Pro Plus is sold only while the bot runs three plans; otherwise it
        # would be charged for and act as Pro.
        return error_response(ErrorCode.PLAN_NOT_OFFERED, status_code=409)

    if not context.settings.checkout_countries_confirmed:
        return error_response(ErrorCode.CHECKOUT_COUNTRIES_UNCONFIRMED, status_code=503)
    now = time.time()
    price_id = context.stripe.catalog.price_for_purchase(
        wanted.plan, wanted.interval, datetime.fromtimestamp(now, tz=UTC)
    )
    if price_id is None:
        return error_response(ErrorCode.PLAN_NOT_OFFERED, status_code=409)
    # Nothing is sold at a price this service cannot currently vouch for --
    # the same answer that shows the plan page without amounts.
    prices = await context.price_book.current()
    if prices is None or price_id not in prices:
        return error_response(ErrorCode.PRICES_UNAVAILABLE, status_code=503)

    if (retired := session_refusal(request)) is not None:
        return retired
    try:
        lease = await context.bot_billing.reserve_checkout(
            guild_id=guild_id,
            actor_user_id=caller.session.user.id,
            offer=hashlib.sha256(price_id.encode()).hexdigest(),
            expires_at=checkout_expires_at(
                now=time.time(), session_minutes=context.settings.checkout_session_minutes
            ),
        )
    except BotBillingError:
        return error_response(ErrorCode.BILLING_UNAVAILABLE, status_code=503)
    if lease is None:
        return error_response(ErrorCode.GUILD_NOT_MANAGEABLE, status_code=403)
    if lease.minutes:
        return JSONResponse(
            {"error": str(ErrorCode.CHECKOUT_IN_PROGRESS), "minutes": lease.minutes},
            status_code=409,
            headers={"Retry-After": str(lease.minutes * 60)},
        )
    if lease.attempt is None or lease.expires_at is None:
        return error_response(ErrorCode.ALREADY_SUBSCRIBED, status_code=409)
    if lease.expires_at <= time.time():
        return error_response(ErrorCode.BILLING_UNAVAILABLE, status_code=503)
    if (retired := session_refusal(request)) is not None:
        return retired
    try:
        checkout = await context.stripe.create_checkout_session(
            guild_id=guild_id,
            purchaser_user_id=caller.session.user.id,
            price_id=price_id,
            expires_at=lease.expires_at,
            idempotency_key=checkout_idempotency_key(
                user_id=caller.session.user.id,
                guild_id=guild_id,
                price_id=price_id,
                attempt=lease.attempt,
                expires_at=lease.expires_at,
            ),
        )
    except StripeRejectedError as exc:
        logger.error("Stripe refused a checkout %s", exc.diagnostic)
        return error_response(ErrorCode.PAYMENT_PROVIDER_ERROR, status_code=502)
    except StripeAPIError as exc:
        logger.warning("Could not create a checkout for guild %s: %s", guild_id, type(exc).__name__)
        return error_response(ErrorCode.PAYMENT_PROVIDER_UNAVAILABLE, status_code=503)

    logger.info("Checkout ready for guild %s (%s, %s)", guild_id, wanted.plan, wanted.interval)
    return session_json(request, {"url": checkout.url})


@router.post("/portal")
async def open_billing_portal(
    request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Open Stripe's billing portal for a subscription the caller paid for.

    Parameters
    ----------
    request
        The incoming request.
    context
        The shared context: settings, stores and clients.

    Returns
    -------
    Response
        A single-use Stripe portal URL, or a JSON error: 401 without a
        session, 403 unless the caller manages the guild and is the payer.
    """
    refusal = _refuse_cross_site(request, context)
    if refusal is not None:
        return refusal
    guild_id = await read_guild_id(request)
    if isinstance(guild_id, Response):
        return guild_id
    caller = await _resolve_caller(request, context)
    if isinstance(caller, Response):
        return caller
    if guild_id not in {guild.id for guild in caller.manageable}:
        return error_response(ErrorCode.NOT_BILLING_OWNER, status_code=403)
    session = caller.session
    try:
        visible = await context.bot_billing.get_guild_plans(
            [guild_id], actor_user_id=session.user.id
        )
        if guild_id not in visible:
            return error_response(ErrorCode.NOT_BILLING_OWNER, status_code=403)
        plan = visible[guild_id]
    except BotBillingError as exc:
        logger.warning(
            "Refused a billing portal session for guild %s: plans unavailable (%s)",
            guild_id,
            type(exc).__name__,
        )
        return error_response(ErrorCode.BILLING_UNAVAILABLE, status_code=503)

    owned = sorted(
        (
            subscription
            for subscription in plan.subscriptions
            if subscription.purchaser_user_id == session.user.id
        ),
        key=lambda subscription: not subscription.grants_access,
    )
    if not owned:
        # The same answer whether the guild has no subscription or someone
        # else's: this route must not reveal which guilds are paying.
        return error_response(ErrorCode.NOT_BILLING_OWNER, status_code=403)

    if (retired := session_refusal(request)) is not None:
        return retired
    try:
        url = await context.stripe.create_portal_session(customer_id=owned[0].customer_id)
    except UnsafePortalError:
        logger.error(
            "Portal unavailable. Verify configuration, mode, permissions and allowed updates."
        )
        return error_response(ErrorCode.PORTAL_UNSAFE, status_code=503)
    except StripeRejectedError as exc:
        logger.error(
            "Stripe refused a billing portal session for guild %s: %s", guild_id, type(exc).__name__
        )
        return error_response(ErrorCode.PAYMENT_PROVIDER_ERROR, status_code=502)
    except StripeAPIError as exc:
        logger.warning(
            "Could not create a billing portal session for guild %s: %s",
            guild_id,
            type(exc).__name__,
        )
        return error_response(ErrorCode.PAYMENT_PROVIDER_UNAVAILABLE, status_code=503)
    return session_json(request, {"url": url})
