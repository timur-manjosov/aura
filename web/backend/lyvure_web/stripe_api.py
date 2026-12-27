"""Every call this service makes to Stripe's API, and the validation of every answer.

The same shape as lyvure_web.discord_api, for the same reason: one module where a
third party's response becomes something the rest of the service trusts, field
by field, so an API that changes a type or omits a field produces a clean
refusal here rather than a surprising value three layers up.

httpx directly, not the stripe SDK's HTTP client. The SDK is used in this
service for exactly one thing -- verifying webhook signatures, where running
Stripe's own implementation is the point (lyvure_web.routes.stripe_webhook).
For the API calls below, a thin httpx client keeps one validating boundary
per upstream (the Discord one already exists), lets the test suite drive the
real client against a stand-in over ASGI exactly as it drives Discord, and pins
the API version in one visible constant rather than in whatever version an SDK
release defaults to.

The two failure classes are the ones the callers need to tell apart:
StripeUnavailableError means "could not find out" (a network failure, a 5xx, a
429, a body that makes no sense -- worth retrying), StripeRejectedError means
Stripe refused the request itself (a 4xx: a revoked key, an unknown price, a
subscription from another account -- retrying will not help, an operator must
look). Neither carries a response body or a credential in its message.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Final, TypeGuard
from urllib.parse import urlparse

import httpx
from pydantic import SecretStr

from lyvure_web.permissions import parse_snowflake
from lyvure_web.price_plans import Interval, PaidPlan, PriceCatalog
from lyvure_web.stripe_prices import StripePrice, parse_price
from lyvure_web.stripe_schedules import InvalidScheduleError, ScheduleView, parse_schedule

logger = logging.getLogger(__name__)

# Pinned. Every field this module reads was checked against this version's
# documentation -- in particular, since 2025-03-31.basil the billing period
# lives on each subscription ITEM, not on the subscription, and an invoice's
# subscription sits under parent.subscription_details.
STRIPE_API_VERSION = "2026-08-26.dahlia"

# The metadata keys the checkout attaches server-side and every subscription
# event is resolved through. Namespaced, so an unrelated subscription in the
# same Stripe account that happens to carry a "guild_id" is never mistaken for
# a Lyvure one.
GUILD_METADATA_KEY = "aura_guild_id"
PURCHASER_METADATA_KEY = "aura_discord_user_id"

# Stripe's dashboard label for sessions this integration creates, with the
# random-letter suffix Stripe's guidance asks for so it is unambiguous.
CHECKOUT_INTEGRATION_IDENTIFIER = "aura_guild_pro_checkout_qxmvrtlk"

# The only hosts a redirect this service hands to a browser may point at.
# Checked on every URL Stripe returns, so a misconfigured LYVURE_WEB_STRIPE_API_BASE
# -- or anything impersonating Stripe on that path -- cannot turn "subscribe" into
# a redirect to an arbitrary page. A deployment using a Stripe custom domain for
# Checkout adds that host here, deliberately.
CHECKOUT_HOSTS = frozenset({"checkout.stripe.com"})
BILLING_PORTAL_HOSTS = frozenset({"billing.stripe.com"})

SUBSCRIPTION_LIST_PAGE_SIZE = 100
OPEN_INVOICE_LIMIT: Final = 100  # One bounded page per delinquent subscription.
# 50 pages of 100 is 5,000 subscriptions -- far past this project's scale, so
# hitting it means a cursor that does not advance, not a large deployment.
MAX_SUBSCRIPTION_LIST_PAGES = 50

KNOWN_SUBSCRIPTION_STATUSES = frozenset(
    {
        "active",
        "trialing",
        "past_due",
        "unpaid",
        "canceled",
        "incomplete",
        "incomplete_expired",
        "paused",
    }
)
KNOWN_INVOICE_STATUSES = frozenset({"draft", "open", "paid", "uncollectible", "void"})

CHECKOUT_MANAGED_PAYMENTS_FIELD: Final = "managed_payments[enabled]"

# Only an invoice that bills the subscription's own period -- its first invoice
# or a renewal -- says whether that period was paid. A voided proration or
# one-off invoice (billing_reason subscription_update, manual, ...) says
# nothing about the period, and must not end a paying guild's Pro.
PERIOD_BILLING_REASONS = frozenset({"subscription_create", "subscription_cycle"})

# The bot stores Unix times as datetimes and IDs as signed 64-bit integers;
# anything past either ceiling is refused here rather than there.
MAX_UNIX_SECONDS = 253_402_300_799
_MAX_SQLITE_INTEGER = 2**63 - 1

_STRIPE_ID_BODY = re.compile(r"^[A-Za-z0-9]{1,200}$")

# What of a Stripe error body may reach a log line (see _error_summary): the
# type and code are snake_case vocabulary, the param a form field name such as
# "line_items[0][price]". Anything else in those fields is dropped, not escaped.
_ERROR_VOCABULARY: Final = frozenset(
    {
        "invalid_request_error",
        "api_error",
        "card_error",
        "idempotency_error",
        "authentication_error",
        "more_permissions_required",
        "parameter_unknown",
        "parameter_invalid",
        "parameter_missing",
        "resource_missing",
        "payment_intent_authentication_failure",
        "card_declined",
        "payment_method_not_available",
        "payment_method_unsupported_type",
        "payment_method_type_invalid",
        "payment_method_unactivated",
        "incorrect_number",
        "expired_card",
        "rate_limit",
        "api_key_expired",
        "permission_error",
        "invoice_payment_intent_requires_action",
    }
)
_ERROR_PARAMETERS: Final = frozenset(
    {
        "line_items[0][price]",
        "line_items[0][quantity]",
        "payment_method_types",
        "payment_method_types[0]",
        "success_url",
        "cancel_url",
        "return_url",
        "mode",
        "currency",
        "customer",
        "configuration",
        "payment_behavior",
        "payment_method",
        "proration_behavior",
        "from_subscription",
        "subscription",
        "price",
        "subscription_data",
        "items[0][price]",
        "phases",
        "expand",
        "invoice",
        "metadata",
    }
)


class StripeAPIError(Exception):
    """Base class for every failure talking to Stripe."""


class StripeUnavailableError(StripeAPIError):
    """Stripe could not be reached, or answered in a way this service cannot act on."""


class UnsafePortalError(StripeAPIError):
    """The configured portal could not be verified. No session may be issued."""


class UpgradeFailedError(StripeAPIError):
    """The invoice for a requested upgrade was voided or written off."""


class StripeRejectedError(StripeAPIError):
    """Stripe refused the request itself (HTTP 4xx) -- not transient, an operator must look."""

    def __init__(
        self, message: str, *, status_code: int, summary: str = "", code: str = ""
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.requires_action = code == "invoice_payment_intent_requires_action"
        self.method_unsupported = code in {
            "payment_method_not_available",
            "payment_method_unsupported_type",
            "payment_method_type_invalid",
            "payment_method_unactivated",
        }
        self.diagnostic = f"(HTTP {status_code}{summary})"


def is_stripe_id(value: object, prefix: str) -> TypeGuard[str]:
    """Whether value is a Stripe ID with the given prefix and a plain alphanumeric body.

    Parameters
    ----------
    value
        The candidate, whose JSON type is not guaranteed.
    prefix
        The expected Stripe prefix, e.g. ``sub_``.

    Returns
    -------
    TypeGuard[str]
        True only for a string with that prefix and a plain alphanumeric body,
        which is what makes it safe to interpolate into a URL path.
    """
    return (
        isinstance(value, str)
        and value.startswith(f"{prefix}_")
        and _STRIPE_ID_BODY.match(value[len(prefix) + 1 :]) is not None
    )


def _object_id(value: object, prefix: str) -> str | None:
    """An ID from a field that is either the bare ID or the expanded object carrying it."""
    if isinstance(value, dict):
        value = value.get("id")
    if is_stripe_id(value, prefix):
        return value
    return None


def _strict_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _unix_seconds(value: object, *, field_name: str) -> int:
    seconds = _strict_int(value)
    if seconds is None or not 0 <= seconds <= MAX_UNIX_SECONDS:
        raise StripeUnavailableError(f"Stripe subscription has no usable {field_name}")
    return seconds


class KeyCheckResult(StrEnum):
    """What the startup probe of the key's permissions found (StripeClient.check_key_permissions)."""

    PRESENT = "present"
    INVOICES_READ_MISSING = "invoices_read_missing"
    KEY_REJECTED = "key_rejected"
    UNVERIFIED = "unverified"


@dataclass(frozen=True)
class CheckoutSession:
    """A created Checkout Session: its ID and the Stripe-hosted page to send the browser to."""

    session_id: str
    url: str


@dataclass(frozen=True)
class SubscriptionSnapshot:
    """What Stripe says about one subscription right now, reduced to what Lyvure decides with."""

    subscription_id: str
    customer_id: str
    # None when the subscription carries no (valid) Lyvure guild metadata -- it
    # is then not a Lyvure subscription and is never pushed to the bot.
    guild_id: str | None
    purchaser_user_id: str | None
    status: str
    cancel_at_period_end: bool
    cancel_at: int | None
    collection_paused: bool
    latest_invoice_status: str | None
    current_period_start: int
    current_period_end: int
    livemode: bool
    # The paid plan every item is on (Stufe 6b): each item on a configured
    # price of this one plan at a quantity of at least one. None -- an unknown
    # price, two plans mixed, a quantity of 0 -- is still pushed to the bot, as
    # a subscription that grants nothing, so a subscription the bot already
    # holds stops granting the moment it is moved off the plan's prices rather
    # than freezing at its last paid copy.
    plan: PaidPlan | None = None
    # The billing interval of the plan's prices; None exactly when `plan` is.
    interval: Interval | None = None
    # The single item and its price, for a plan change; None when the
    # subscription has more than one item (a plan change then refuses).
    item_id: str | None = None
    price_id: str | None = None
    # The subscription schedule attached to it, if any (a planned downgrade).
    schedule_id: str | None = None
    # When a price change still waiting for its invoice to be paid expires
    # (Stripe's pending_update, from payment_behavior=pending_if_incomplete);
    # None when no change is pending. Never sent to the bot: until it is
    # paid, the subscription is on its old price and grants its old plan.
    pending_update_expires_at: int | None = None
    # The latest invoice's ID, whatever it billed. Each plan change bills a
    # new one, so it tells one attempt at a change from the next.
    latest_invoice_id: str | None = None
    oldest_open_period_start: int | None = None
    latest_is_plan_change: bool = False
    change_invoice_open: bool = False
    managed_payments: bool = False
    billing_country: str | None = None
    paid_invoice_id: str | None = None
    paid_change_invoice_id: str | None = None
    renewal_unsettled: bool = False
    previous_paid_start: int | None = None

    @property
    def change_pending(self) -> bool:
        """A missing pending_update does not make an open proration safe to repeat."""
        return self.pending_update_expires_at is not None or self.change_invoice_open

    @property
    def on_pro_price(self) -> bool:
        """Report whether the subscription is on one paid plan's prices (the Phase 4c wire name).

        Returns
        -------
        bool
            True exactly when `plan` is set. The bot's field keeps its Phase 4c
            name; since Stufe 6b it means "on the prices of one paid plan".
        """
        return self.plan is not None

    def internal_api_payload(self) -> dict[str, Any]:
        """The snapshot in the bot internal API's wire shape. Requires a guild.

        Returns
        -------
        dict[str, Any]
            The snapshot in the bot internal API's wire shape.

        Raises
        ------
        ValueError
            If the snapshot carries no guild. A subscription with no guild cannot
            be applied to one, and sending it would be a silent no-op.
        """
        if self.guild_id is None:
            raise ValueError("a snapshot without a Lyvure guild is never sent to the bot")
        payload: dict[str, Any] = {
            "subscription_id": self.subscription_id,
            "customer_id": self.customer_id,
            "guild_id": self.guild_id,
            "purchaser_user_id": self.purchaser_user_id,
            "status": self.status,
            "cancel_at_period_end": self.cancel_at_period_end,
            "cancel_at": self.cancel_at,
            "collection_paused": self.collection_paused,
            "latest_invoice_status": self.latest_invoice_status,
            "current_period_start": self.current_period_start,
            "current_period_end": self.current_period_end,
            "livemode": self.livemode,
            "on_pro_price": self.on_pro_price,
        }
        payload["managed_payments"] = self.managed_payments
        if self.paid_invoice_id:
            payload["paid_invoice_id"] = self.paid_invoice_id
        if self.previous_paid_start is not None:
            payload["previous_paid_start"] = self.previous_paid_start
        if self.paid_change_invoice_id:
            payload["paid_change_invoice_id"] = self.paid_change_invoice_id
        if self.plan == "pro_plus":
            payload["plan"] = self.plan
        if self.latest_is_plan_change:
            payload["latest_is_plan_change"] = True
        if self.oldest_open_period_start is not None:
            payload["oldest_open_period_start"] = self.oldest_open_period_start
        return payload


def _discord_id_from_metadata(metadata: dict[str, Any], key: str) -> str | None:
    raw = metadata.get(key)
    if raw is None:
        return None
    # ASCII only: parse_snowflake accepts any Unicode digit, and a guild ID in
    # Arabic-Indic digits normalising to a real guild is not a metadata value
    # this service's own checkout could ever have written.
    parsed = parse_snowflake(raw) if isinstance(raw, str) and raw.isascii() else None
    # Canonical form only: parse_snowflake forgives surrounding whitespace and
    # leading zeros, and a metadata value that is not literally the ID it
    # normalises to was not written by this service's checkout.
    if parsed is None or parsed != raw or int(parsed) <= 0 or int(parsed) > _MAX_SQLITE_INTEGER:
        logger.warning(
            "Stripe subscription has unusable %s metadata. Treating it as absent.",
            key,
        )
        return None
    return parsed


@dataclass(frozen=True)
class _ItemPlan:
    """What one subscription item is on: its plan and interval, or None for no paid plan."""

    item_id: str | None
    price_id: str
    plan: PaidPlan | None
    interval: Interval | None


def _item_plan(item: dict[str, Any], *, catalog: PriceCatalog, subscription_id: str) -> _ItemPlan:
    """Return which paid plan one subscription item is on, if any.

    A well-formed item on a price this deployment does not sell, or at
    quantity 0 or none (a metered price has no quantity), is simply on no
    plan. A price or quantity of the wrong TYPE is a shape this code does not
    understand, and is refused like every other malformed field.
    """
    price_id = _object_id(item.get("price"), "price")
    if price_id is None:
        raise StripeUnavailableError(
            f"Stripe subscription {subscription_id} has an item without a usable price"
        )
    raw_quantity = item.get("quantity")
    quantity = _strict_int(raw_quantity)
    if raw_quantity is not None and quantity is None:
        raise StripeUnavailableError(
            f"Stripe subscription {subscription_id} has an item with a malformed quantity"
        )
    item_id = _object_id(item.get("id"), "si")
    slot = catalog.slot_of(price_id)
    if slot is None or quantity is None or quantity < 1:
        return _ItemPlan(item_id, price_id, None, None)
    return _ItemPlan(item_id, price_id, slot.plan, slot.interval)


def _field(value: object, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else None


def _verified_invoice(
    invoice: object, snapshot: SubscriptionSnapshot, *, change: bool
) -> str | None:
    """Bind a settled Dahlia invoice to one configured item and its service period.

    Invoice-level period_start/end describe activity, not the service bought.
    A proration can only prove the upgrade, never the underlying subscription.
    """
    if (
        not isinstance(invoice, dict)
        or not snapshot.item_id
        or not snapshot.price_id
        or not snapshot.plan
    ):
        return None
    parent = invoice.get("parent")
    details = _field(parent, "subscription_details")
    lines = invoice.get("lines")
    data = _field(lines, "data")
    reason = invoice.get("billing_reason")
    if (
        invoice.get("object") != "invoice"
        or not is_stripe_id(invoice.get("id"), "in")
        or invoice.get("status") != "paid"
        or _strict_int(invoice.get("amount_remaining")) != 0
        or invoice.get("livemode") is not snapshot.livemode
        or _object_id(invoice.get("customer"), "cus") != snapshot.customer_id
        or _field(parent, "type") != "subscription_details"
        or _object_id(_field(details, "subscription"), "sub") != snapshot.subscription_id
        or not isinstance(reason, str)
        or (reason != "subscription_update" if change else reason not in PERIOD_BILLING_REASONS)
        or _field(lines, "has_more") is not False
        or not isinstance(data, list)
    ):
        return None
    for line in data:
        parent = _field(line, "parent")
        item = _field(parent, "subscription_item_details")
        pricing = _field(line, "pricing")
        period = _field(line, "period")
        start = _strict_int(_field(period, "start"))
        if (
            _field(parent, "type") == "subscription_item_details"
            and isinstance(line, dict)
            and line.get("livemode", snapshot.livemode) is snapshot.livemode
            and isinstance(item, dict)
            and _object_id(item.get("subscription", snapshot.subscription_id), "sub")
            == snapshot.subscription_id
            and _object_id(_field(item, "subscription_item"), "si") == snapshot.item_id
            and _field(item, "proration") is change
            and _field(pricing, "type") == "price_details"
            and _object_id(_field(_field(pricing, "price_details"), "price"), "price")
            == snapshot.price_id
            and _strict_int(_field(line, "quantity")) == 1
            and start is not None
            and snapshot.current_period_start <= start < snapshot.current_period_end
            and (change or start == snapshot.current_period_start)
            and _strict_int(_field(period, "end")) == snapshot.current_period_end
            and (not change or (_strict_int(_field(line, "amount")) or 0) > 0)
        ):
            return str(invoice["id"])
    return None


def parse_subscription(payload: object, *, catalog: PriceCatalog) -> SubscriptionSnapshot:
    """Validate a Subscription object (API version 2026-08-26.dahlia) into a snapshot.

    Parameters
    ----------
    payload
        A Stripe Subscription object (API version 2026-08-26.dahlia).
    catalog
        The configured prices. Decides `plan`.

    Returns
    -------
    SubscriptionSnapshot
        The fields Lyvure stores, with every ID and timestamp validated. `plan`
        is set only when EVERY item is on a configured price of that ONE plan
        at a quantity of at least one; a founder price counts as Pro.

    Raises
    ------
    StripeAPIError
        If any required field is missing, is the wrong type, or carries an ID
        that does not look like a Stripe ID. Nothing is guessed or defaulted.

    Notes
    -----
    An unrecognised status is a refusal, not a guess: a status this code has
    never seen could mean "paid" or "not paid", and the caller answers Stripe
    with a retryable failure so the last known state stays in force while an
    operator reads the log -- the asymmetric rule applied to the unknown. The
    price check follows the same split: a well-formed item on another price is
    an answer (not Pro), a malformed one is a refusal.

    Every item, not just one, has to be on the plan: a subscription whose Lyvure
    metadata sits beside an item for something else, or that mixes Pro and Pro
    Plus prices, is on no plan, and the entitlement rules have no notion of
    partially paying for one.
    """
    if not isinstance(payload, dict) or payload.get("object") != "subscription":
        raise StripeUnavailableError("Stripe did not return a subscription object")

    subscription_id = payload.get("id")
    if not is_stripe_id(subscription_id, "sub"):
        raise StripeUnavailableError("Stripe subscription has no usable id")
    assert isinstance(subscription_id, str)

    status = payload.get("status")
    if not isinstance(status, str) or status not in KNOWN_SUBSCRIPTION_STATUSES:
        raise StripeUnavailableError(
            f"Stripe subscription {subscription_id} has an unrecognised status"
        )

    customer_id = _object_id(payload.get("customer"), "cus")
    if customer_id is None:
        raise StripeUnavailableError(
            f"Stripe subscription {subscription_id} has no usable customer"
        )

    cancel_at_period_end = payload.get("cancel_at_period_end")
    livemode = payload.get("livemode")
    if not isinstance(cancel_at_period_end, bool) or not isinstance(livemode, bool):
        raise StripeUnavailableError(f"Stripe subscription {subscription_id} has malformed flags")

    raw_cancel_at = payload.get("cancel_at")
    cancel_at = (
        None if raw_cancel_at is None else _unix_seconds(raw_cancel_at, field_name="cancel_at")
    )

    pause_collection = payload.get("pause_collection")
    if pause_collection is not None and not isinstance(pause_collection, dict):
        raise StripeUnavailableError(
            f"Stripe subscription {subscription_id} has malformed pause_collection"
        )

    latest_invoice = payload.get("latest_invoice")
    latest_invoice_status: str | None = None
    latest_invoice_id = _object_id(latest_invoice, "in")
    latest_is_plan_change = False
    if isinstance(latest_invoice, dict):
        raw_invoice_status = latest_invoice.get("status")
        if raw_invoice_status is not None and (
            not isinstance(raw_invoice_status, str)
            or raw_invoice_status not in KNOWN_INVOICE_STATUSES
        ):
            raise StripeUnavailableError(
                f"Stripe subscription {subscription_id} has an invoice with an unrecognised status"
            )
        reason = latest_invoice.get("billing_reason")
        if reason is not None and not isinstance(reason, str):
            raise StripeUnavailableError("Stripe returned a malformed billing reason")
        if reason in PERIOD_BILLING_REASONS:
            latest_invoice_status = raw_invoice_status
        elif reason == "subscription_update" and latest_invoice_id is not None:
            latest_is_plan_change = True
    elif latest_invoice is not None and not isinstance(latest_invoice, str):
        raise StripeUnavailableError(
            f"Stripe subscription {subscription_id} has a malformed latest_invoice"
        )

    items = payload.get("items")
    item_data = items.get("data") if isinstance(items, dict) else None
    if not isinstance(item_data, list) or not item_data:
        raise StripeUnavailableError(f"Stripe subscription {subscription_id} has no items")
    starts: list[int] = []
    ends: list[int] = []
    item_plans: list[_ItemPlan] = []
    for item in item_data:
        if not isinstance(item, dict):
            raise StripeUnavailableError(
                f"Stripe subscription {subscription_id} has a malformed item"
            )
        # Evaluated for every item, even after one is on no plan, so a
        # malformed item is refused whatever position it is in.
        item_plans.append(_item_plan(item, catalog=catalog, subscription_id=subscription_id))
        starts.append(
            _unix_seconds(item.get("current_period_start"), field_name="current_period_start")
        )
        ends.append(_unix_seconds(item.get("current_period_end"), field_name="current_period_end"))
    # With several items the EARLIEST end is taken: access may only rely on the
    # part of the subscription that is paid for longest being paid for at all
    # if every part is. Each item's start precedes its end, so the minimum
    # start always precedes the minimum end.
    period_start = min(starts)
    period_end = min(ends)
    if period_end < period_start:
        raise StripeUnavailableError(
            f"Stripe subscription {subscription_id} has an inverted period"
        )

    metadata = payload.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}

    plans = {(entry.plan, entry.interval) for entry in item_plans}
    plan: PaidPlan | None = None
    interval: Interval | None = None
    if len(plans) == 1:
        plan, interval = next(iter(plans))
        if plan is None:
            interval = None
    single = item_plans[0] if len(item_plans) == 1 else None

    raw_schedule = payload.get("schedule")
    schedule_id = _object_id(raw_schedule, "sub_sched")
    if raw_schedule is not None and schedule_id is None:
        raise StripeUnavailableError(
            f"Stripe subscription {subscription_id} has a malformed schedule"
        )

    raw_pending = payload.get("pending_update")
    pending_update_expires_at: int | None = None
    if raw_pending is not None:
        if not isinstance(raw_pending, dict):
            raise StripeUnavailableError(
                f"Stripe subscription {subscription_id} has a malformed pending_update"
            )
        pending_update_expires_at = _unix_seconds(
            raw_pending.get("expires_at"), field_name="pending_update.expires_at"
        )

    managed = payload.get("managed_payments")
    if managed is not None and not isinstance(_field(managed, "enabled"), bool):
        raise StripeUnavailableError("Stripe returned malformed Managed Payments settings")
    customer = payload.get("customer")
    address = (
        _field(customer, "address")
        if isinstance(customer, dict) and "address" in customer
        else _field(latest_invoice, "customer_address")
    )
    country = _field(address, "country")
    snapshot = SubscriptionSnapshot(
        managed_payments=_field(managed, "enabled") is True,
        billing_country=country if isinstance(country, str) else None,
        subscription_id=subscription_id,
        customer_id=customer_id,
        guild_id=_discord_id_from_metadata(metadata, GUILD_METADATA_KEY),
        purchaser_user_id=_discord_id_from_metadata(metadata, PURCHASER_METADATA_KEY),
        status=status,
        cancel_at_period_end=cancel_at_period_end,
        cancel_at=cancel_at,
        collection_paused=pause_collection is not None,
        latest_invoice_status=latest_invoice_status,
        current_period_start=period_start,
        current_period_end=period_end,
        livemode=livemode,
        plan=plan,
        interval=interval,
        item_id=None if single is None else single.item_id,
        price_id=None if single is None else single.price_id,
        schedule_id=schedule_id,
        pending_update_expires_at=pending_update_expires_at,
        latest_invoice_id=latest_invoice_id,
        latest_is_plan_change=latest_is_plan_change,
        change_invoice_open=latest_is_plan_change
        and _field(latest_invoice, "status") in {"draft", "open"},
    )
    if (
        single is None
        or _strict_int(item_data[0].get("quantity")) != 1
        or _field(items, "has_more") is True
    ):
        # Without a single known unit, neither recovery nor a plan change is safe.
        return replace(snapshot, item_id=None)
    return replace(
        snapshot,
        renewal_unsettled=_field(latest_invoice, "billing_reason") == "subscription_cycle"
        and latest_invoice_status in {"draft", "open"},
        paid_invoice_id=_verified_invoice(latest_invoice, snapshot, change=False),
        paid_change_invoice_id=(
            _verified_invoice(latest_invoice, snapshot, change=True)
            if pending_update_expires_at is None
            else None
        ),
    )


def _open_period_start(invoice: object, snapshot: SubscriptionSnapshot) -> int | None:
    """Identify the service period of one outstanding recurring charge.

    Notes
    -----
    A proration or manual charge is independent of the subscription period.
    Invoice-level period_start can describe the previous usage window.
    The recurring line identifies the period actually being billed.
    """
    if not isinstance(invoice, dict) or invoice.get("status") != "open":
        raise StripeUnavailableError("Stripe returned an unexpected invoice")
    reason = invoice.get("billing_reason")
    if not isinstance(reason, str):
        raise StripeUnavailableError("Stripe did not identify an open invoice")
    if reason not in PERIOD_BILLING_REASONS:
        return None
    parent = invoice.get("parent")
    details = parent.get("subscription_details") if isinstance(parent, dict) else None
    if (
        not isinstance(details, dict)
        or _object_id(details.get("subscription"), "sub") != snapshot.subscription_id
    ):
        raise StripeUnavailableError("Stripe did not confirm the invoice subscription")
    lines = invoice.get("lines")
    if (
        not isinstance(lines, dict)
        or lines.get("has_more") is not False
        or not isinstance(lines.get("data"), list)
    ):
        raise StripeUnavailableError("Stripe did not return a complete invoice")
    starts: list[int] = []
    for line in lines["data"]:
        parent = line.get("parent") if isinstance(line, dict) else None
        item = parent.get("subscription_item_details") if isinstance(parent, dict) else None
        if not isinstance(item, dict) or item.get("proration") is not False:
            continue
        period = line.get("period")
        if not isinstance(period, dict):
            raise StripeUnavailableError("Stripe did not confirm the billed period")
        starts.append(_unix_seconds(period.get("start"), field_name="service period"))
    if not starts:
        raise StripeUnavailableError("Stripe did not identify a billed service period")
    return min(starts)


def _https_url_on(value: object, hosts: frozenset[str], *, context: str) -> str:
    if not isinstance(value, str):
        raise StripeUnavailableError(f"Stripe's {context} has no URL")
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in hosts
        or parsed.username
        or parsed.password
    ):
        raise StripeUnavailableError(f"Stripe's {context} URL is not on an expected Stripe host")
    return value


def parse_checkout_session(payload: object, *, live_mode: bool) -> CheckoutSession:
    """Validate a created Checkout Session down to its ID and its hosted URL.

    Parameters
    ----------
    payload
        A created Stripe Checkout Session object.
    live_mode
        The mode of the calling Stripe key.

    Returns
    -------
    CheckoutSession
        Its ID and its hosted URL, which are the only two fields used.

    Raises
    ------
    StripeAPIError
        If either is missing or malformed.
    """
    if not isinstance(payload, dict) or payload.get("object") != "checkout.session":
        raise StripeUnavailableError("Stripe did not return a checkout session")
    session_id = payload.get("id")
    if (
        payload.get("mode") != "subscription"
        or payload.get("livemode") is not live_mode
        or _field(payload.get("managed_payments"), "enabled") is not True
    ):
        raise StripeUnavailableError("Unconfirmed Managed Payments checkout or wrong mode")
    if not is_stripe_id(session_id, "cs_live" if live_mode else "cs_test"):
        raise StripeUnavailableError("Stripe checkout session has no usable id")
    assert isinstance(session_id, str)
    return CheckoutSession(
        session_id=session_id,
        url=_https_url_on(payload.get("url"), CHECKOUT_HOSTS, context="checkout session"),
    )


class StripeClient:
    """Thin, validating wrapper over the four Stripe endpoints Phase 4c needs, plus a key probe."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        api_base: str,
        secret_key: SecretStr,
        catalog: PriceCatalog,
        checkout_success_url: str,
        checkout_cancel_url: str,
        portal_return_url: str,
        portal_configuration_id: str | None = None,
    ) -> None:
        self._http = http
        self._api_base = api_base.rstrip("/")
        self._secret_key = secret_key
        self._live_mode = secret_key.get_secret_value().startswith(("sk_live_", "rk_live_"))
        self._catalog = catalog
        self._checkout_success_url = checkout_success_url
        self._checkout_cancel_url = checkout_cancel_url
        self._portal_return_url = portal_return_url
        self._portal_configuration_id = portal_configuration_id

    @property
    def catalog(self) -> PriceCatalog:
        """Return the configured prices this client decides plans with.

        Returns
        -------
        PriceCatalog
            The catalog given at construction.
        """
        return self._catalog

    async def create_checkout_session(
        self,
        *,
        guild_id: str,
        purchaser_user_id: str,
        price_id: str,
        expires_at: int,
        idempotency_key: str,
    ) -> CheckoutSession:
        """Create a Stripe-hosted subscription checkout bound to one guild, server-side.

        Parameters
        ----------
        guild_id
            The guild the subscription will be bound to, written into Stripe
            metadata server-side so a browser cannot choose it.
        purchaser_user_id
            Who is paying, recorded for the billing portal.
        price_id
            The price to subscribe to. Must be one of the catalog's own; the
            caller derives it from a plan and an interval (PriceCatalog).
        expires_at
            Unix time the session expires at (Stripe: 30 minutes to 24 hours
            ahead). Derived from the idempotency window by the caller, so two
            requests inside one window send identical parameters.
        idempotency_key
            Stripe's own replay guard, so a double-submitted checkout creates one
            session rather than two.

        Returns
        -------
        CheckoutSession
            The created session's ID and hosted URL.

        Raises
        ------
        StripeAPIError
            For a transport failure, an error status, or a body Stripe returned in
            a shape this code refuses to guess at.

        Notes
        -----
        Everything that decides what is bought and for whom is set here, from
        values the caller already validated: the price comes from configuration
        (refused here unless it is in the catalog), the guild and the purchaser
        from the session and the authorization check. Nothing in the request body reaches this call except the guild
        ID that check approved.

        The guild is written in two places on purpose. The session's own
        metadata and client_reference_id identify the checkout; the
        SUBSCRIPTION's metadata (subscription_data) is what every later event
        -- renewal, failure, cancellation -- is resolved through, and it cannot
        be changed by the customer, only by the operator in Stripe.

        Managed Payments selects payment methods dynamically. Only verified
        invoice evidence can grant the plan, even when payment is delayed.
        """
        if self._catalog.slot_of(price_id) is None:
            raise ValueError("not a price this deployment sells")
        data = {
            "mode": "subscription",
            "line_items[0][price]": price_id,
            "line_items[0][quantity]": "1",
            "success_url": self._checkout_success_url,
            "cancel_url": self._checkout_cancel_url,
            "client_reference_id": guild_id,
            f"metadata[{GUILD_METADATA_KEY}]": guild_id,
            f"metadata[{PURCHASER_METADATA_KEY}]": purchaser_user_id,
            f"subscription_data[metadata][{GUILD_METADATA_KEY}]": guild_id,
            f"subscription_data[metadata][{PURCHASER_METADATA_KEY}]": purchaser_user_id,
            "integration_identifier": CHECKOUT_INTEGRATION_IDENTIFIER,
            "expires_at": str(expires_at),
        }
        data[CHECKOUT_MANAGED_PAYMENTS_FIELD] = "true"
        # No `currency` (Stufe 6b): Stripe documents that a session given one
        # is always in it, while a session without one presents the
        # customer's local currency whenever every price carries it as a
        # currency option -- the USD amount for a customer in the US.
        payload = await self._request(
            "POST",
            "/v1/checkout/sessions",
            data=data,
            idempotency_key=idempotency_key,
            context="checkout session creation",
        )
        return parse_checkout_session(payload, live_mode=self._live_mode)

    async def retrieve_subscription(self, subscription_id: str) -> SubscriptionSnapshot:
        """Fetch one subscription's current state, with its latest invoice expanded.

        Parameters
        ----------
        subscription_id
            Stripe's subscription identifier.

        Returns
        -------
        SubscriptionSnapshot
            Its current state, with the latest invoice expanded so the payment
            status is known in the same round trip.

        Raises
        ------
        StripeAPIError
            For a transport failure, an error status, or a body Stripe returned in
            a shape this code refuses to guess at.
        """
        if not is_stripe_id(subscription_id, "sub"):
            raise ValueError("not a subscription ID")
        payload = await self._request(
            "GET",
            f"/v1/subscriptions/{subscription_id}",
            params=[("expand[]", "latest_invoice")],
            context="subscription retrieval",
        )
        snapshot = parse_subscription(payload, catalog=self._catalog)
        if snapshot.subscription_id != subscription_id:
            raise StripeUnavailableError(
                "Stripe returned a different subscription than was asked for"
            )
        return snapshot

    async def recover_service_invoice(self, snapshot: SubscriptionSnapshot) -> SubscriptionSnapshot:
        """Recover missing service evidence after migration or a missed first delivery.

        Only the existing Invoices read scope is used. A proration requires its
        own verified upgrade plus the base invoice covering this exact period.
        A pending renewal can recover at most the immediately preceding period.
        """
        if (
            not snapshot.item_id
            or not snapshot.plan
            or not (snapshot.latest_is_plan_change or snapshot.renewal_unsettled)
        ):
            return snapshot
        result = await self._request(
            "GET",
            "/v1/invoices",
            params=[
                ("subscription", snapshot.subscription_id),
                ("status", "paid"),
                ("limit", "10"),
            ],
            context="service invoice recovery",
        )
        invoices = _field(result, "data")
        if not isinstance(invoices, list) or len(invoices) > 10:
            raise StripeUnavailableError("Malformed service invoice list")
        for invoice in invoices:
            data = _field(_field(invoice, "lines"), "data")
            if not isinstance(data, list):
                continue
            for line in data:
                start = _strict_int(_field(_field(line, "period"), "start"))
                price = _object_id(
                    _field(_field(_field(line, "pricing"), "price_details"), "price"), "price"
                )
                if not price or start is None or start < 0:
                    continue
                candidate = snapshot
                if snapshot.renewal_unsettled:
                    candidate = replace(
                        snapshot,
                        current_period_start=start,
                        current_period_end=snapshot.current_period_start,
                    )
                elif snapshot.paid_change_invoice_id and snapshot.plan == "pro_plus":
                    slot = self._catalog.slot_of(price)
                    if slot and slot.plan == "pro" and slot.interval == snapshot.interval:
                        candidate = replace(snapshot, price_id=price, plan="pro")
                proof = _verified_invoice(invoice, candidate, change=False)
                if proof:
                    return replace(
                        snapshot,
                        paid_invoice_id=proof,
                        previous_paid_start=start if snapshot.renewal_unsettled else None,
                    )
        return snapshot

    async def include_unpaid_periods(self, snapshot: SubscriptionSnapshot) -> SubscriptionSnapshot:
        """Recover older open renewals on a past-due sync, even after downtime.

        Notes
        -----
        At most one extra read, only during a failed-payment sync. Incomplete
        provider data defers the sync instead of starting another grace period.
        """
        if snapshot.status != "past_due":
            return snapshot
        result = await self._request(
            "GET",
            "/v1/invoices",
            params=[
                ("subscription", snapshot.subscription_id),
                ("status", "open"),
                ("limit", str(OPEN_INVOICE_LIMIT)),
            ],
            context="open renewals",
        )
        if (
            not isinstance(result, dict)
            or result.get("has_more") is not False
            or not isinstance(result.get("data"), list)
            or len(result["data"]) > OPEN_INVOICE_LIMIT
        ):
            raise StripeUnavailableError("Stripe did not return all open invoices")
        start = snapshot.current_period_start
        for invoice in result["data"]:
            candidate = _open_period_start(invoice, snapshot)
            if candidate is not None:
                start = min(start, candidate)
        if start == snapshot.current_period_start:
            return snapshot
        return replace(snapshot, oldest_open_period_start=start)

    async def list_lyvure_subscription_ids(self) -> list[str]:
        """Every subscription in the account that carries Lyvure guild metadata, for reconciliation.

        Returns
        -------
        list[str]
            Every subscription in the account carrying Lyvure guild metadata, for
            reconciliation. Paged through in full.

        Raises
        ------
        StripeAPIError
            For a transport failure, an error status, or a body Stripe returned in
            a shape this code refuses to guess at.

        Notes
        -----
        Only IDs: the reconciler re-fetches each one individually, through the
        same compare-and-swap an event uses, so a listing that is minutes old by
        the time a page is processed can never be what gets stored.
        """
        found: list[str] = []
        starting_after: str | None = None
        for _ in range(MAX_SUBSCRIPTION_LIST_PAGES):
            params = [("status", "all"), ("limit", str(SUBSCRIPTION_LIST_PAGE_SIZE))]
            if starting_after is not None:
                params.append(("starting_after", starting_after))
            payload = await self._request(
                "GET", "/v1/subscriptions", params=params, context="subscription listing"
            )
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise StripeUnavailableError("Stripe's subscription listing was not a list")
            entries = payload["data"]
            last_id: str | None = None
            for entry in entries:
                if not isinstance(entry, dict) or not is_stripe_id(entry.get("id"), "sub"):
                    continue
                last_id = entry["id"]
                metadata = entry.get("metadata")
                if isinstance(metadata, dict) and GUILD_METADATA_KEY in metadata:
                    found.append(entry["id"])
            if payload.get("has_more") is not True or last_id is None or last_id == starting_after:
                return found
            starting_after = last_id
        logger.warning(
            "Stripe's subscription listing exceeded %d pages; reconciling what was collected",
            MAX_SUBSCRIPTION_LIST_PAGES,
        )
        return found

    async def has_managed_subscription(self, customer_id: str) -> bool:
        """Check a diagnostic event against current subscriptions without Customers access."""
        if not is_stripe_id(customer_id, "cus"):
            raise ValueError("Invalid customer")
        result = await self._request(
            "GET",
            "/v1/subscriptions",
            params=[("customer", customer_id), ("limit", str(SUBSCRIPTION_LIST_PAGE_SIZE))],
            context="customer billing country review",
        )
        rows = _field(result, "data")
        if not isinstance(rows, list) or _field(result, "has_more") is not False:
            raise StripeUnavailableError("Incomplete country review")
        return any(
            _object_id(_field(row, "customer"), "cus") == customer_id
            and _field(row, "livemode") is self._live_mode
            and _field(_field(row, "managed_payments"), "enabled") is True
            and _field(row, "status") not in ("canceled", "incomplete_expired")
            and _field(_field(row, "metadata"), GUILD_METADATA_KEY)
            for row in rows
        )

    async def verify_portal_configuration(self) -> str:
        """Read the exact configuration immediately before issuing a portal link."""
        config_id = self._portal_configuration_id
        if not is_stripe_id(config_id, "bpc"):
            raise UnsafePortalError("A dedicated billing portal configuration is required")
        try:
            config = await self._request(
                "GET",
                f"/v1/billing_portal/configurations/{config_id}",
                context="billing portal configuration",
            )
        except StripeAPIError as exc:
            raise UnsafePortalError("Cannot verify billing portal configuration") from exc
        features = _field(config, "features")
        customer = _field(features, "customer_update")
        updates = _field(customer, "allowed_updates")
        cancel = _field(features, "subscription_cancel")
        if not (
            _field(config, "object") == "billing_portal.configuration"
            and _field(config, "id") == config_id
            and _field(config, "active") is True
            and _field(config, "livemode") is self._live_mode
            and (
                _field(customer, "enabled") is False
                or (
                    _field(customer, "enabled") is True
                    and isinstance(updates, list)
                    and all(field in ("name", "email", "phone") for field in updates)
                )
            )
            and _field(_field(features, "subscription_update"), "enabled") is False
            and _field(cancel, "enabled") is True
            and _field(cancel, "mode") == "at_period_end"
            and _field(_field(features, "payment_method_update"), "enabled") is True
        ):
            raise UnsafePortalError("Unsafe billing portal configuration")
        return config_id

    async def create_portal_session(self, *, customer_id: str) -> str:
        """Create a Stripe billing portal session for one customer and return its URL.

        Parameters
        ----------
        customer_id
            The Stripe customer to open the portal for.

        Returns
        -------
        str
            The portal URL to redirect the browser to. Single-use and short-lived,
            which is why it is never cached.

        Raises
        ------
        StripeAPIError
            For a transport failure, an error status, or a body Stripe returned in
            a shape this code refuses to guess at.

        Notes
        -----
        No account-default fallback. The selected configuration is checked
        again on every request because operators can edit it in place.
        """
        if not is_stripe_id(customer_id, "cus"):
            raise ValueError("not a customer ID")
        config_id = await self.verify_portal_configuration()
        data = {
            "customer": customer_id,
            "return_url": self._portal_return_url,
            "configuration": config_id,
        }
        payload = await self._request(
            "POST",
            "/v1/billing_portal/sessions",
            data=data,
            context="billing portal session creation",
        )
        if not isinstance(payload, dict) or payload.get("object") != "billing_portal.session":
            raise StripeUnavailableError("Stripe did not return a billing portal session")
        if (
            _object_id(payload.get("configuration"), "bpc") != config_id
            or _object_id(payload.get("customer"), "cus") != customer_id
            or payload.get("livemode") is not self._live_mode
        ):
            raise UnsafePortalError("Stripe did not confirm the requested portal")
        return _https_url_on(
            payload.get("url"), BILLING_PORTAL_HOSTS, context="billing portal session"
        )

    async def retrieve_price(self, price_id: str) -> StripePrice:
        """Read one configured Price, with its currency options, read-only.

        Parameters
        ----------
        price_id
            A Price ID from the catalog.

        Returns
        -------
        StripePrice
            The validated price.

        Raises
        ------
        StripeRejectedError
            When Stripe refuses -- 404 for a price it does not have, 403 for a
            key without Prices (read).
        StripeAPIError
            For a transport failure.
        InvalidPriceError
            For a price Lyvure will not sell with (lyvure_web.stripe_prices.parse_price):
            an answer, not an outage, so the caller can tell the two apart.
        """
        if self._catalog.slot_of(price_id) is None:
            raise ValueError("not a configured price")
        payload = await self._request(
            "GET",
            f"/v1/prices/{price_id}",
            params=[("expand[]", "currency_options")],
            context="price retrieval",
        )
        return parse_price(payload, expected_id=price_id)

    async def change_subscription_price(
        self, *, subscription_id: str, item_id: str, price_id: str, idempotency_key: str
    ) -> bool:
        """Move a one-item subscription to another price now, charging the difference at once.

        Parameters
        ----------
        subscription_id
            The subscription to change.
        item_id
            Its single item.
        price_id
            The catalog price to move to (an upgrade's target).
        idempotency_key
            Stripe's replay guard: a repeated request changes nothing twice.

        Returns
        -------
        bool
            True when Stripe applied the change at once; False when it is
            pending, waiting for its invoice to be paid. The bot applies a
            fresh retrieval after confirmation, just as on webhook delivery.

        Raises
        ------
        StripeAPIError
            For a transport failure, an error status, or an answer that is not
            a subscription.

        Notes
        -----
        ``proration_behavior=always_invoice`` invoices the prorated difference
        immediately, and ``payment_behavior=pending_if_incomplete`` keeps the
        change pending until that invoice is paid: a declined card leaves the
        subscription on its old price, so no plan is ever granted before it is
        paid for.
        """
        if not is_stripe_id(subscription_id, "sub") or not is_stripe_id(item_id, "si"):
            raise ValueError("not a subscription or item ID")
        if self._catalog.slot_of(price_id) is None:
            raise ValueError("not a configured price")
        payload = await self._request(
            "POST",
            f"/v1/subscriptions/{subscription_id}",
            data={
                "items[0][id]": item_id,
                "items[0][price]": price_id,
                "items[0][quantity]": "1",
                "proration_behavior": "always_invoice",
                "payment_behavior": "pending_if_incomplete",
                "expand[]": "latest_invoice",
            },
            idempotency_key=idempotency_key,
            context="subscription price change",
        )
        snapshot = parse_subscription(payload, catalog=self._catalog)
        if (
            snapshot.subscription_id != subscription_id
            or snapshot.item_id != item_id
            or snapshot.livemode != self._live_mode
        ):
            raise StripeUnavailableError("Stripe did not confirm the requested subscription item")
        # The period invoice field deliberately excludes prorations. Check
        # this change's expanded invoice directly, independently of renewal.
        invoice = payload.get("latest_invoice") if isinstance(payload, dict) else None
        if not isinstance(invoice, dict) or snapshot.latest_invoice_id is None:
            raise StripeUnavailableError("Stripe did not confirm the change invoice")
        if invoice.get("status") in ("void", "uncollectible"):
            raise UpgradeFailedError("Upgrade payment failed")
        if snapshot.change_pending or invoice.get("status") in ("open", "draft"):
            return False
        if not snapshot.paid_change_invoice_id:
            raise StripeUnavailableError("Stripe did not confirm the paid proration")
        if snapshot.status != "active" or snapshot.price_id != price_id:
            raise StripeUnavailableError("Stripe did not confirm the new price")
        return True

    async def retrieve_schedule(self, schedule_id: str) -> ScheduleView:
        """Read one subscription schedule.

        Parameters
        ----------
        schedule_id
            The schedule attached to a subscription.

        Returns
        -------
        ScheduleView
            Its status and phases.

        Raises
        ------
        StripeAPIError
            For a transport failure, an error status, or a malformed answer.
        """
        if not is_stripe_id(schedule_id, "sub_sched"):
            raise ValueError("not a subscription schedule ID")
        payload = await self._request(
            "GET", f"/v1/subscription_schedules/{schedule_id}", context="schedule retrieval"
        )
        return self._schedule(payload, expected_id=schedule_id)

    async def create_schedule_from_subscription(
        self, *, subscription_id: str, idempotency_key: str
    ) -> ScheduleView:
        """Attach a schedule to a subscription, mirroring it as its one current phase.

        Parameters
        ----------
        subscription_id
            The subscription.
        idempotency_key
            Stripe's replay guard, so two clicks attach one schedule.

        Returns
        -------
        ScheduleView
            The new schedule.

        Raises
        ------
        StripeAPIError
            For a transport failure, an error status (Stripe refuses a second
            schedule on one subscription), or a malformed answer.
        """
        if not is_stripe_id(subscription_id, "sub"):
            raise ValueError("not a subscription ID")
        payload = await self._request(
            "POST",
            "/v1/subscription_schedules",
            data={"from_subscription": subscription_id},
            idempotency_key=idempotency_key,
            context="schedule creation",
        )
        return self._schedule(payload, expected_id=None)

    async def plan_price_change_at_period_end(
        self,
        *,
        schedule_id: str,
        current_price_id: str,
        current_phase_start: int,
        period_end: int,
        target_price_id: str,
        interval: Interval,
        metadata: dict[str, str],
        idempotency_key: str,
    ) -> ScheduleView:
        """Set a schedule's phases: the current price until the period ends, then the target.

        Parameters
        ----------
        schedule_id
            The subscription's schedule (`create_schedule_from_subscription`).
        current_price_id, current_phase_start, period_end
            The current phase, kept exactly as it is until `period_end`.
        target_price_id
            The catalog price from `period_end` on (a downgrade's target).
        interval
            The target's billing interval: the second phase lasts one of them,
            after which the schedule releases the subscription, which then
            simply renews on the target price.
        metadata
            Lyvure's guild and purchaser metadata, set on both phases so no
            phase transition can unset what every event is resolved through.
        idempotency_key
            Stripe's replay guard.

        Returns
        -------
        ScheduleView
            The updated schedule.

        Raises
        ------
        StripeAPIError
            For a transport failure, an error status, or a malformed answer.

        Notes
        -----
        ``proration_behavior=none``: nothing is refunded or charged for the
        change itself. The customer keeps what they paid for until the period
        ends, then pays the lower price from the next period on.
        """
        if self._catalog.slot_of(target_price_id) is None or (
            self._catalog.slot_of(current_price_id) is None
        ):
            raise ValueError("not a configured price")
        data = {
            "end_behavior": "release",
            "proration_behavior": "none",
            "phases[0][items][0][price]": current_price_id,
            "phases[0][items][0][quantity]": "1",
            "phases[0][start_date]": str(current_phase_start),
            "phases[0][end_date]": str(period_end),
            "phases[1][items][0][price]": target_price_id,
            "phases[1][items][0][quantity]": "1",
            "phases[1][duration][interval]": interval,
            "phases[1][duration][interval_count]": "1",
            "phases[1][proration_behavior]": "none",
        }
        for index in (0, 1):
            for key, value in metadata.items():
                data[f"phases[{index}][metadata][{key}]"] = value
        payload = await self._request(
            "POST",
            f"/v1/subscription_schedules/{schedule_id}",
            data=data,
            idempotency_key=idempotency_key,
            context="schedule update",
        )
        return self._schedule(payload, expected_id=schedule_id)

    async def release_schedule(self, *, schedule_id: str, idempotency_key: str) -> None:
        """Detach a schedule from its subscription, which stays exactly as it is now.

        Parameters
        ----------
        schedule_id
            The schedule to release (a planned downgrade being taken back).
        idempotency_key
            Stripe's replay guard.

        Returns
        -------
        None

        Raises
        ------
        StripeAPIError
            For a transport failure, an error status, or a malformed answer.
        """
        if not is_stripe_id(schedule_id, "sub_sched"):
            raise ValueError("not a subscription schedule ID")
        payload = await self._request(
            "POST",
            f"/v1/subscription_schedules/{schedule_id}/release",
            data={},
            idempotency_key=idempotency_key,
            context="schedule release",
        )
        if self._schedule(payload, expected_id=schedule_id).status != "released":
            raise StripeUnavailableError("Stripe did not confirm release of the schedule")

    @staticmethod
    def _schedule(payload: object, *, expected_id: str | None) -> ScheduleView:
        try:
            return parse_schedule(payload, expected_id=expected_id)
        except InvalidScheduleError as exc:
            raise StripeUnavailableError(f"Stripe's schedule is unusable ({exc})") from exc

    async def check_key_permissions(self) -> KeyCheckResult:
        """Probe whether the configured key can read invoices, and log what was found.

        Returns
        -------
        KeyCheckResult
            PRESENT on HTTP 200; INVOICES_READ_MISSING on 403; KEY_REJECTED on
            401; UNVERIFIED for anything else, including Stripe being
            unreachable. Exactly one log line is written for each outcome.

        Notes
        -----
        One harmless ``GET /v1/invoices?limit=1``. Every subscription sync
        expands ``latest_invoice``, and Stripe only allows that expansion with
        the Invoices (read) permission (V-02). A key created without it fails
        every sync with 403, every webhook then answers 503 and no paying guild
        reaches Pro, and the 503s alone never name the cause -- so the cause is
        named once, at startup.

        Advisory only: it never raises for a Stripe failure and never stops the
        service, because Stripe may be briefly unreachable at the moment the
        container starts. The log lines carry the HTTP status and Stripe's
        error vocabulary at most -- never the key and never Stripe's message,
        which quotes the key's last four characters on a permission error.
        """
        try:
            await self._request(
                "GET",
                "/v1/invoices",
                params=[("limit", "1")],
                context="the startup key check",
            )
        except StripeRejectedError as exc:
            if exc.status_code == 403:
                logger.error(
                    "Stripe key self-check: the key lacks the Invoices (read) permission. "
                    "Every subscription sync expands latest_invoice and will be refused, so "
                    "every Stripe webhook will answer 503 and no paying guild will reach Pro. "
                    "Grant 'Invoices: Read' on the restricted key (DEPLOYMENT.md, Stripe step)."
                )
                return KeyCheckResult.INVOICES_READ_MISSING
            if exc.status_code == 401:
                logger.error(
                    "Stripe key self-check: Stripe rejected LYVURE_WEB_STRIPE_SECRET_KEY itself "
                    "(HTTP 401); every Stripe call will fail until the key is replaced."
                )
                return KeyCheckResult.KEY_REJECTED
            logger.warning(
                "Stripe key self-check could not verify the key's permissions (%s); "
                "startup continues.",
                exc.diagnostic,
            )
            return KeyCheckResult.UNVERIFIED
        except StripeUnavailableError as exc:
            logger.warning(
                "Stripe key self-check could not run (%s); startup continues. A missing "
                "Invoices (read) permission would show up as failing subscription syncs.",
                type(exc).__name__,
            )
            return KeyCheckResult.UNVERIFIED
        logger.info("Stripe key self-check passed: the key can read invoices.")
        return KeyCheckResult.PRESENT

    async def _request(
        self,
        method: str,
        path: str,
        *,
        context: str,
        data: dict[str, str] | None = None,
        params: list[tuple[str, str]] | None = None,
        idempotency_key: str | None = None,
    ) -> object:
        headers = {
            "Authorization": f"Bearer {self._secret_key.get_secret_value()}",
            "Stripe-Version": STRIPE_API_VERSION,
        }
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key
        try:
            response = await self._http.request(
                method,
                f"{self._api_base}{path}",
                data=data,
                params=tuple(params) if params is not None else None,
                headers=headers,
            )
        except httpx.HTTPError as exc:
            # The exception type only: an httpx error's text can include the
            # request URL, and this module never lets anything request-shaped
            # reach a log line.
            raise StripeUnavailableError(
                f"Could not reach Stripe for {context} ({type(exc).__name__})"
            ) from exc

        if response.status_code == 429 or response.status_code >= 500:
            raise StripeUnavailableError(
                f"Stripe returned HTTP {response.status_code} for {context}"
            )
        if response.status_code >= 400:
            summary, code = _error_summary(response)
            raise StripeRejectedError(
                f"Stripe rejected {context} (HTTP {response.status_code}{summary})",
                status_code=response.status_code,
                summary=summary,
                code=code,
            )
        if response.status_code >= 300:
            raise StripeUnavailableError(
                f"Stripe answered {context} with a redirect, which is never followed"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise StripeUnavailableError(f"Stripe returned a non-JSON body for {context}") from exc


def _error_summary(response: httpx.Response) -> tuple[str, str]:
    """Stripe's error type, code and parameter name, for the operator's log.

    Parameters
    ----------
    response
        A 4xx answer from Stripe.

    Returns
    -------
    tuple[str, str]
        A redacted summary and the recognized error code. The summary contains
        ``": <type>/<code>, param <name>"`` with whichever of the three Stripe
        sent in its fixed vocabulary, or an empty string when it sent none.
        Never Stripe's free-text ``message``.

    Notes
    -----
    Stripe's human-readable message can quote request values back, and its
    permission errors quote the key's last four characters, so it never
    reaches a log line. The type and code ("invalid_request_error",
    "resource_missing") are fixed vocabulary. `param` names the request
    parameter Stripe refused ("payment_method_types", "line_items[0][price]")
    -- a field name from this module's own form, never a value -- and it is
    what turns "HTTP 400" into something an operator can act on (V-01: without
    it, the Managed Payments refusal was an undiagnosable 502).
    """
    try:
        body = response.json()
    except ValueError:
        return "", ""
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return "", ""
    parts = [
        str(error[key])
        for key in ("type", "code")
        if isinstance(error.get(key), str) and error[key] in _ERROR_VOCABULARY
    ]
    summary = "/".join(parts)
    param = error.get("param")
    if isinstance(param, str) and param in _ERROR_PARAMETERS:
        summary = f"{summary}, param {param}" if summary else f"param {param}"
    code = error.get("code")
    return (
        f": {summary}" if summary else "",
        code if isinstance(code, str) and code in _ERROR_VOCABULARY else "",
    )
