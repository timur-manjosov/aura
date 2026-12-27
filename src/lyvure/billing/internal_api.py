"""The bot's internal billing API: how Stripe's news reaches the process that owns the database.

WHY THIS EXISTS AT ALL (Phase 4c's architecture decision, recorded in full in
web/README.md, "Where subscription state lives, and why"). Subscription state,
unlike guild membership in Phase 4b, is not something Discord can answer -- it
has to be persisted, and the bot has to read it on every message. Two designs were on the
table: let the web backend write a table in data/lyvure.db directly, or keep this
process the only writer of its own database and give the web backend a narrow
way to hand it snapshots. This module is the second. The web container keeps no
volume and no database handle, so the internet-facing process that receives
Stripe's webhooks cannot reach a single fact; the bot keeps its one connection
and its one lock; and the event ID and the snapshot it caused commit in one
transaction in the database that holds both.

WHAT IT EXPOSES, and nothing more:

  POST /internal/v1/subscriptions/sync-state  -- was this event applied, and
                                                 what version is stored?
  POST /internal/v1/subscriptions/apply       -- store a snapshot, compare-and-swap
  POST /internal/v1/guilds/plans              -- plans for up to 200 guilds
  POST /internal/v1/guilds/plan-usage         -- one guild's monthly answers (Stufe 6b)
  POST /internal/v1/guilds/billing/authorize  -- may this user change this guild's plan
                                                 (Stufe 6b; a fresh member lookup)
  POST /internal/v1/guilds/billing/checkout   -- reserve one hosted session per guild

and, registered here but implemented in lyvure.setup_api (dark until
INTERNAL_SETUP_API_ENABLED is set), the web dashboard's setup routes:

  POST /internal/v1/guilds/setup/overview     -- badges for up to twelve servers
  POST /internal/v1/guilds/setup/state        -- one server's setup, for one admin
  POST /internal/v1/guilds/setup/apply        -- change it, if nothing changed since

and, implemented in lyvure.knowledge_api (dark until
INTERNAL_KNOWLEDGE_API_ENABLED, and for the two writes also
INTERNAL_REVIEW_API_ENABLED, are set), the dashboard's knowledge and review
routes for one admin of one server:

  POST /internal/v1/guilds/knowledge/facts    -- one page of facts
  POST /internal/v1/guilds/knowledge/fact     -- one fact, its history, its links
  POST /internal/v1/guilds/knowledge/data     -- what Lyvure keeps, in numbers
  POST /internal/v1/guilds/review/candidates  -- open candidates, one page
  POST /internal/v1/guilds/review/confirm     -- confirm one (as /lyvure-pending)
  POST /internal/v1/guilds/review/discard     -- discard one (as /lyvure-pending)

No route deletes anything or lists every guild; no route edits, supersedes or
links a fact.

AUTHENTICATION COMES FIRST. Every request -- including one for a route that does
not exist -- must present the shared secret before anything else happens: no
routing answer, no body read, no validation message. An unauthenticated caller
learns only "401", so this API cannot be mapped from outside it. And no listener
can be built around a weak secret at all: create_internal_api_app refuses one
itself, whatever its caller checked, so an empty secret can never turn into an
API that accepts "Bearer " (Phase 4c audit, F-08). The shared secret is the
control; the network placement in the compose files narrows who can try, but
the host itself can still reach the container.

Every error is a short machine-readable code, never an exception text: the
caller is another service, and whatever it needs to diagnose a failure is in
this process's log, not in the response.
"""

from __future__ import annotations

import hmac
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

import aiosqlite
from aiohttp import web
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StrictBool,
    StrictInt,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from lyvure.billing.apply import apply_snapshot
from lyvure.billing.entitlement import (
    GuildPlan,
    InvoiceStatus,
    PlanBasis,
    PlanTier,
    SubscriptionRecord,
    SubscriptionStatus,
    contract_basis,
    contract_tier,
)
from lyvure.billing.plan_gate import PlanGate
from lyvure.config import require_strong_internal_api_secret
from lyvure.db.ask_state import count_month_answers
from lyvure.db.checkout import reserve_checkout
from lyvure.db.connection import utc_now
from lyvure.db.subscriptions import (
    ApplyOutcome,
    SubscriptionSnapshot,
    get_sync_state,
    read_subscription,
)
from lyvure.internal_access import (
    MEMBER_LOOKUP_TIMEOUT_SECONDS,
    TRANSIENT_REFUSALS,
    AccessRefusal,
    InternalDiscord,
    authorize_manager,
    managed_servers,
)
from lyvure.internal_json import (
    MAX_SQLITE_INTEGER,
    SNOWFLAKE_PATTERN,
    parse_strict_json_object,
    snowflake_to_int,
)
from lyvure.internal_lifetime import ListenerState
from lyvure.knowledge_api import KnowledgeApi, register_knowledge_routes
from lyvure.operations import Incident, alarms_for
from lyvure.plans.calendar import month_window
from lyvure.setup_api import SetupApi, register_setup_routes

logger = logging.getLogger(__name__)

INTERNAL_API_PREFIX = "/internal/v1"

# A snapshot is a few hundred bytes and a 200-guild plan request a few kilobytes.
# 64 KiB is generous for both and still refuses a body big enough to matter.
MAX_REQUEST_BYTES = 64 * 1024
_API_SHUTDOWN_SECONDS = 10.0

# Discord caps a user at 200 guilds, and the web backend only ever asks about
# the guilds one user manages.
MAX_GUILD_IDS_PER_REQUEST = 200

# datetime's own ceiling (9999-12-31T23:59:59Z). A larger Unix time cannot be
# represented, so it is refused at the boundary instead of raising deep inside.
MAX_UNIX_SECONDS = 253_402_300_799


# Stripe object IDs are a prefix and an alphanumeric body. The body is bounded
# so an ID can never become a megabyte of text in a log line or a row.
SUBSCRIPTION_ID_PATTERN = r"^sub_[A-Za-z0-9]{1,200}$"
CUSTOMER_ID_PATTERN = r"^cus_[A-Za-z0-9]{1,200}$"
EVENT_ID_PATTERN = r"^evt_[A-Za-z0-9]{1,200}$"
EVENT_TYPE_PATTERN = r"^[a-z_]{1,50}(\.[a-z_]{1,50}){1,4}$"

_SubscriptionId = Annotated[str, StringConstraints(strict=True, pattern=SUBSCRIPTION_ID_PATTERN)]
_InvoiceId = Annotated[str, StringConstraints(strict=True, pattern=r"^in_[A-Za-z0-9]{1,200}$")]
_CustomerId = Annotated[str, StringConstraints(strict=True, pattern=CUSTOMER_ID_PATTERN)]
_EventId = Annotated[str, StringConstraints(strict=True, pattern=EVENT_ID_PATTERN)]
_EventType = Annotated[str, StringConstraints(strict=True, pattern=EVENT_TYPE_PATTERN)]
_Snowflake = Annotated[str, StringConstraints(strict=True, pattern=SNOWFLAKE_PATTERN)]
_UnixSeconds = Annotated[StrictInt, Field(ge=0, le=MAX_UNIX_SECONDS)]


class InternalApiErrorCode(StrEnum):
    """Every error code this API returns."""

    UNAUTHORIZED = "unauthorized"
    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    NOT_FOUND = "not_found"
    METHOD_NOT_ALLOWED = "method_not_allowed"
    INTERNAL_ERROR = "internal_error"


def _error(code: InternalApiErrorCode, status: int) -> web.Response:
    return web.json_response({"error": code.value}, status=status)


class _RequestModel(BaseModel):
    # extra="forbid": a field this API does not know is a caller that disagrees
    # with it about the contract, and the honest answer to that is a refusal,
    # not a silently ignored key.
    model_config = ConfigDict(extra="forbid", frozen=True)


class SnapshotPayload(_RequestModel):
    """A subscription snapshot on the wire. IDs are strings: snowflakes exceed 2^53."""

    subscription_id: _SubscriptionId
    customer_id: _CustomerId
    guild_id: _Snowflake
    purchaser_user_id: _Snowflake | None
    status: SubscriptionStatus
    cancel_at_period_end: StrictBool
    cancel_at: _UnixSeconds | None
    collection_paused: StrictBool
    latest_invoice_status: InvoiceStatus | None
    latest_is_plan_change: StrictBool = False
    managed_payments: StrictBool | None = None
    paid_invoice_id: _InvoiceId | None = None
    paid_change_invoice_id: _InvoiceId | None = None
    previous_paid_start: _UnixSeconds | None = None
    oldest_open_period_start: _UnixSeconds | None = None
    current_period_start: _UnixSeconds
    current_period_end: _UnixSeconds
    livemode: StrictBool
    # Required, never defaulted: a peer that does not say whether the
    # subscription is on the Pro price is refused rather than assumed to be.
    # Since Stufe 6b it means "on the prices of ONE paid plan", whichever.
    on_pro_price: StrictBool
    # Stufe 6b, optional and additive: which paid plan. A web backend older
    # than Stufe 6b never sends it, and its `on_pro_price` true is Pro; a
    # Stufe 6b web backend sends it only for Pro Plus, so its Pro snapshots
    # stay byte for byte what an older bot accepts (extra="forbid" there).
    plan: Literal["pro", "pro_plus"] | None = None

    @field_validator("guild_id", "purchaser_user_id")
    @classmethod
    def _fits_the_database(cls, value: str | None) -> str | None:
        if value is not None:
            snowflake_to_int(value)
        return value

    @model_validator(mode="after")
    def _period_is_ordered(self) -> SnapshotPayload:
        if self.previous_paid_start is not None and (
            not self.paid_invoice_id
            or self.previous_paid_start >= self.current_period_start
            or self.latest_invoice_status not in {InvoiceStatus.OPEN, InvoiceStatus.DRAFT}
        ):
            raise ValueError("unverified previous service invoice")
        if self.paid_invoice_id is not None and (
            (
                self.latest_invoice_status is not InvoiceStatus.PAID
                and not self.latest_is_plan_change
                and self.previous_paid_start is None
            )
            or not self.on_pro_price
            or self.current_period_start >= self.current_period_end
            or self.managed_payments is None
        ):
            raise ValueError("unverified service invoice")
        if self.paid_change_invoice_id is not None and (
            not self.latest_is_plan_change or not self.on_pro_price
        ):
            raise ValueError("unverified adjustment")
        if self.latest_is_plan_change and self.latest_invoice_status is not None:
            raise ValueError("a plan change invoice cannot describe the service period")
        if self.oldest_open_period_start is not None and (
            self.status is not SubscriptionStatus.PAST_DUE
            or self.oldest_open_period_start > self.current_period_start
        ):
            raise ValueError("the open period cannot follow the past-due period")
        if self.current_period_end < self.current_period_start:
            raise ValueError("current_period_end must not precede current_period_start")
        return self

    @model_validator(mode="after")
    def _plan_agrees_with_price_flag(self) -> SnapshotPayload:
        # A plan on a subscription that is on no plan's prices is a peer that
        # contradicts itself; refused rather than resolved either way.
        if self.plan is not None and not self.on_pro_price:
            raise ValueError("a plan was named for a subscription on no plan's prices")
        return self

    def to_snapshot(self) -> SubscriptionSnapshot:
        """Convert the wire shape into the database layer's snapshot.

        Returns
        -------
        SubscriptionSnapshot
            The same subscription with snowflakes parsed to ints and Unix seconds
            parsed to timezone-aware datetimes. Validation has already happened on
            this model, so the conversion cannot fail here.
        """
        return SubscriptionSnapshot(
            subscription_id=self.subscription_id,
            guild_id=int(self.guild_id),
            customer_id=self.customer_id,
            purchaser_user_id=None
            if self.purchaser_user_id is None
            else int(self.purchaser_user_id),
            status=self.status,
            cancel_at_period_end=self.cancel_at_period_end,
            cancel_at=None if self.cancel_at is None else _datetime_from_unix(self.cancel_at),
            collection_paused=self.collection_paused,
            latest_invoice_status=self.latest_invoice_status,
            latest_is_plan_change=self.latest_is_plan_change,
            managed_payments=self.managed_payments,
            paid_invoice_id=self.paid_invoice_id,
            previous_paid_start=None
            if self.previous_paid_start is None
            else _datetime_from_unix(self.previous_paid_start),
            paid_change_invoice_id=self.paid_change_invoice_id,
            oldest_open_period_start=None
            if self.oldest_open_period_start is None
            else _datetime_from_unix(self.oldest_open_period_start),
            current_period_start=_datetime_from_unix(self.current_period_start),
            current_period_end=_datetime_from_unix(self.current_period_end),
            livemode=self.livemode,
            on_pro_price=self.on_pro_price,
            plan_tier=None if self.plan is None else PlanTier(self.plan),
        )


class SyncStateRequest(_RequestModel):
    """Body of POST /subscriptions/sync-state."""

    subscription_id: _SubscriptionId
    event_id: _EventId | None


class ApplyRequest(_RequestModel):
    """Body of POST /subscriptions/apply. Every key is required, even when its value is null."""

    event_id: _EventId | None
    event_type: _EventType | None
    expected_version: Annotated[StrictInt, Field(ge=0, lt=MAX_SQLITE_INTEGER)]
    snapshot: SnapshotPayload

    @model_validator(mode="after")
    def _event_fields_travel_together(self) -> ApplyRequest:
        if (self.event_id is None) != (self.event_type is None):
            raise ValueError("event_id and event_type must be given together or not at all")
        return self


class PlanUsageRequest(_RequestModel):
    """Body of POST /guilds/plan-usage (Stufe 6b)."""

    guild_id: _Snowflake

    @field_validator("guild_id")
    @classmethod
    def _fits_the_database(cls, value: str) -> str:
        snowflake_to_int(value)
        return value


class BillingAuthorizeRequest(_RequestModel):
    """Body of POST /guilds/billing/authorize (Stufe 6b)."""

    guild_id: _Snowflake
    actor_user_id: _Snowflake

    @field_validator("guild_id", "actor_user_id")
    @classmethod
    def _fits_the_database(cls, value: str) -> str:
        snowflake_to_int(value)
        return value


class CheckoutRequest(BillingAuthorizeRequest):
    """Only the web service chooses the offer and proposed Stripe expiry."""

    offer: Annotated[str, StringConstraints(strict=True, pattern=r"^[a-f0-9]{64}$")]
    expires_at: _UnixSeconds


class PlansRequest(_RequestModel):
    """The service may also supply the acting manager for a dashboard batch."""

    actor_user_id: _Snowflake | None = None

    @field_validator("actor_user_id")
    @classmethod
    def _actor(cls, value: str | None) -> str | None:
        if value is not None:
            snowflake_to_int(value)
        return value

    guild_ids: Annotated[
        list[_Snowflake], Field(min_length=1, max_length=MAX_GUILD_IDS_PER_REQUEST)
    ]

    @field_validator("guild_ids")
    @classmethod
    def _unique_and_representable(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("guild_ids must not repeat")
        for guild_id in value:
            snowflake_to_int(guild_id)
        return value


def _datetime_from_unix(seconds: int) -> datetime:
    return datetime.fromtimestamp(seconds, tz=UTC)


def _unix_or_none(moment: datetime | None) -> int | None:
    return None if moment is None else int(moment.timestamp())


def plan_payload(
    plan: GuildPlan,
    records: tuple[SubscriptionRecord, ...],
    *,
    tiers_enabled: bool = False,
    trial_ends_at: datetime | None = None,
) -> dict[str, Any]:
    """Serialise one guild's plan for the web backend.

    Parameters
    ----------
    plan
        The decided plan and its standing.
    records
        Every subscription known for the guild.
    tiers_enabled
        Whether three plans are in effect (PLAN_TIERS_ENABLED with billing
        enforced), so the web knows whether Pro Plus may be offered.
    trial_ends_at
        A trial end is shown only while the trial decides the plan.

    Returns
    -------
    dict[str, Any]
        A JSON-ready mapping. `tier` stays "free" or "pro" for existing
        consumers (Pro Plus reads as "pro"); Stufe 6b added `plan` -- "free",
        "pro" or "pro_plus" --, `tiers_enabled`, and each subscription's
        `plan` (the paid plan its prices are, or null). The subscriptions list carries the customer ID and
        the purchaser, which the web backend needs to open Stripe's billing
        portal for the right person and MUST NOT forward to a browser -- that
        projection is the web backend's job (`lyvure_web.routes.billing`), stated
        here so it is not mistaken for public data.
    """
    standing = plan.standing
    return {
        "tier": contract_tier(plan.tier),
        "plan": plan.tier.value,
        "tiers_enabled": tiers_enabled,
        "basis": contract_basis(plan.basis),
        **(
            {"trial_ends_at": _unix_or_none(trial_ends_at)} if plan.basis is PlanBasis.TRIAL else {}
        ),
        "standing": standing.standing.value,
        "access_until": _unix_or_none(standing.access_until),
        "paid_through": _unix_or_none(standing.paid_through),
        "in_force_subscription_count": len(standing.granting_subscription_ids),
        **({"first_payment_pending": True} if standing.first_payment_pending else {}),
        **({"billing_review": True} if standing.billing_review else {}),
        "subscriptions": [
            {
                "subscription_id": record.subscription_id,
                "customer_id": record.customer_id,
                "purchaser_user_id": (
                    None if record.purchaser_user_id is None else str(record.purchaser_user_id)
                ),
                "status": record.status.value,
                "grants_access": record.subscription_id in standing.granting_subscription_ids,
                "plan": None if (paid := record.paid_tier) is None else paid.value,
            }
            for record in records
        ],
    }


@dataclass(frozen=True)
class _Dependencies:
    expected: bytes = field(repr=False)
    conn: aiosqlite.Connection
    gate: PlanGate
    clock: Callable[[], datetime]
    discord: InternalDiscord | None = None
    ready: Callable[[], Awaitable[bool]] | None = None


_DEPENDENCIES = web.AppKey[ListenerState[_Dependencies]]("billing_dependencies")


async def _read_json_object(request: web.Request) -> dict[str, Any] | web.Response:
    """Read and parse a JSON object body, or return the refusal to send instead."""
    if request.content_type != "application/json":
        return _error(InternalApiErrorCode.UNSUPPORTED_MEDIA_TYPE, 415)
    try:
        raw = await request.read()
    except web.HTTPRequestEntityTooLarge:
        return _error(InternalApiErrorCode.PAYLOAD_TOO_LARGE, 413)
    payload = parse_strict_json_object(raw)
    if payload is None:
        return _error(InternalApiErrorCode.INVALID_REQUEST, 400)
    return payload


async def _handle_ready(request: web.Request) -> web.Response:
    """Return one bit of authenticated operational state."""
    parsed = await _read_json_object(request)
    if isinstance(parsed, web.Response):
        return parsed
    if parsed:
        return _error(InternalApiErrorCode.INVALID_REQUEST, 400)
    probe = request.app[_DEPENDENCIES].require().ready
    ok = probe is not None and await probe()
    return web.json_response(
        {"status": "ok" if ok else "unavailable"},
        status=200 if ok else 503,
        headers={"Cache-Control": "no-store"},
    )


async def _handle_sync_state(request: web.Request) -> web.Response:
    parsed = await _read_json_object(request)
    if isinstance(parsed, web.Response):
        return parsed
    try:
        body = SyncStateRequest.model_validate(parsed)
    except ValidationError:
        return _error(InternalApiErrorCode.INVALID_REQUEST, 400)
    dependencies = request.app[_DEPENDENCIES].require()
    state = await get_sync_state(
        dependencies.conn, subscription_id=body.subscription_id, event_id=body.event_id
    )
    if state.event_processed:
        # A previous committed write can outlive its HTTP handler. Publish
        # the latest version only, without reapplying a stale event.
        record = await read_subscription(dependencies.conn, body.subscription_id)
        if record is not None:
            dependencies.gate.record_applied(record)
    return web.json_response(
        {
            "event_processed": state.event_processed,
            "version": state.version,
            **({"needs_payment_lookup": True} if state.needs_payment_lookup else {}),
        }
    )


async def _handle_apply(request: web.Request) -> web.Response:
    parsed = await _read_json_object(request)
    if isinstance(parsed, web.Response):
        return parsed
    try:
        body = ApplyRequest.model_validate(parsed)
        snapshot = body.snapshot.to_snapshot()
    except ValidationError:
        return _error(InternalApiErrorCode.INVALID_REQUEST, 400)
    dependencies = request.app[_DEPENDENCIES].require()
    result = await apply_snapshot(
        dependencies.conn,
        dependencies.gate,
        snapshot=snapshot,
        event_id=body.event_id,
        event_type=body.event_type,
        expected_version=body.expected_version,
        now=dependencies.clock(),
    )
    if result.outcome is ApplyOutcome.APPLIED:
        return web.json_response({"outcome": "applied", "version": result.version})
    if result.outcome is ApplyOutcome.DUPLICATE_EVENT:
        return web.json_response({"outcome": "duplicate", "version": result.version})
    return web.json_response({"outcome": "version_conflict", "version": result.version}, status=409)


async def _handle_plans(request: web.Request) -> web.Response:
    parsed = await _read_json_object(request)
    if isinstance(parsed, web.Response):
        return parsed
    try:
        body = PlansRequest.model_validate(parsed)
    except ValidationError:
        return _error(InternalApiErrorCode.INVALID_REQUEST, 400)
    deps = request.app[_DEPENDENCIES].require()
    gate = deps.gate
    visible = body.guild_ids
    if body.actor_user_id is not None:
        checked = (
            await managed_servers(deps.discord, visible, body.actor_user_id)
            if deps.discord
            else None
        )
        if checked is None:
            return web.json_response({"error": "manager_unavailable"}, status=503)
        visible = checked
    tiers_enabled = gate.tiers_enabled and gate.enforced
    plans = {
        guild_id: plan_payload(
            gate.plan_for(int(guild_id)),
            gate.records_for(int(guild_id)),
            tiers_enabled=tiers_enabled,
            trial_ends_at=gate.trial_ends_at(int(guild_id)) if tiers_enabled else None,
        )
        for guild_id in visible
    }
    if body.actor_user_id is not None:
        return web.json_response(
            {"plans": plans, "denied": sorted(set(body.guild_ids) - plans.keys())}
        )
    return web.json_response({"plans": plans})


async def _handle_plan_usage(request: web.Request) -> web.Response:
    """Answer one guild's monthly AI answers: used, its plan's limit, and when it resets.

    `{"usage": null}` while three plans are not in effect (PLAN_TIERS_ENABLED
    off, or billing not enforced): there is no monthly limit to show then.
    Counts only -- no member, no content.
    """
    parsed = await _read_json_object(request)
    if isinstance(parsed, web.Response):
        return parsed
    try:
        body = PlanUsageRequest.model_validate(parsed)
    except ValidationError:
        return _error(InternalApiErrorCode.INVALID_REQUEST, 400)
    dependencies = request.app[_DEPENDENCIES].require()
    gate = dependencies.gate
    if not (gate.tiers_enabled and gate.enforced):
        return web.json_response({"usage": None})
    guild_id = int(body.guild_id)
    window = month_window(dependencies.clock())
    used = await count_month_answers(
        dependencies.conn, guild_id=guild_id, first_day=window.first_day, last_day=window.last_day
    )
    return web.json_response(
        {
            "usage": {
                "month_used": used,
                "month_limit": gate.safe_limits_for(guild_id).monthly_answers,
                "resets_at": int(window.resets_at.timestamp()),
            }
        }
    )


async def _handle_billing_authorize(request: web.Request) -> web.Response:
    """Check, freshly, that a user may change a guild's plan: Lyvure is there, they manage it.

    The web backend asks this before every plan change it sends to Stripe
    (Stufe 6b), after its own check -- the same two checks as the setup and
    knowledge routes, through the same `authorize_manager`. 200
    `{"authorized": true}`, or 403 with the refusal's code; 503
    `bot_not_ready` while the bot has no Discord client to ask.
    """
    parsed = await _read_json_object(request)
    if isinstance(parsed, web.Response):
        return parsed
    try:
        body = BillingAuthorizeRequest.model_validate(parsed)
    except ValidationError:
        return _error(InternalApiErrorCode.INVALID_REQUEST, 400)
    refused = await _require_manager(request.app[_DEPENDENCIES].require(), body)
    return refused if refused is not None else web.json_response({"authorized": True})


async def _require_manager(
    deps: _Dependencies, body: BillingAuthorizeRequest
) -> web.Response | None:
    """Reject the action if current membership cannot be confirmed."""
    if deps.discord is None:
        return web.json_response({"error": AccessRefusal.BOT_NOT_READY.value}, status=503)
    outcome = await authorize_manager(
        deps.discord,
        guild_id=int(body.guild_id),
        actor_user_id=int(body.actor_user_id),
        timeout_seconds=MEMBER_LOOKUP_TIMEOUT_SECONDS,
    )
    if isinstance(outcome, AccessRefusal):
        return web.json_response(
            {"error": outcome.value}, status=503 if outcome in TRANSIENT_REFUSALS else 403
        )
    return None


async def _handle_checkout(request: web.Request) -> web.Response:
    """Reserve after fresh authorization and a final in-transaction plan decision."""
    parsed = await _read_json_object(request)
    if isinstance(parsed, web.Response):
        return parsed
    try:
        body = CheckoutRequest.model_validate(parsed)
    except ValidationError:
        return _error(InternalApiErrorCode.INVALID_REQUEST, 400)
    deps = request.app[_DEPENDENCIES].require()
    refused = await _require_manager(deps, body)
    if refused is not None:
        return refused
    guild_id = int(body.guild_id)

    def available() -> bool:
        plan = deps.gate.plan_for(guild_id)
        return (
            contract_basis(plan.basis) == "subscription"
            and not plan.standing.granting_subscription_ids
            and not plan.standing.billing_review
        )

    try:
        lease = await reserve_checkout(
            deps.conn,
            guild_id=guild_id,
            actor=int(body.actor_user_id),
            offer=body.offer,
            now=deps.clock(),
            expires_at=body.expires_at,
            available=available,
        )
    except ValueError:
        return _error(InternalApiErrorCode.INVALID_REQUEST, 400)
    if lease.granted:
        return web.json_response({"attempt": lease.attempt, "expires_at": lease.expires_at})
    return web.json_response({"minutes": lease.minutes_left}, status=409)


def _authentication_middleware() -> Callable[..., Awaitable[web.StreamResponse]]:

    # Static route handlers only. A healthy read cannot clear a failed write.
    failed: set[Callable[[web.Request], Awaitable[web.StreamResponse]]] = set()

    @web.middleware
    async def middleware(
        request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        """Authenticate one request, then run it with every failure mapped to JSON.

        Parameters
        ----------
        request
            The incoming request.
        handler
            The route handler to run once the secret checks out.

        Returns
        -------
        web.StreamResponse
            The handler's response, or a JSON error body: 401 for a missing or
            wrong secret, 404/405/413 for the routing and size failures aiohttp
            raises, and 500 for anything else, logged by type only.

        Notes
        -----
        The secret is compared with `hmac.compare_digest` against the fully
        encoded header value, so the comparison is constant-time and a header
        that is not valid UTF-8 compares as empty rather than raising. Exactly
        one Authorization header is accepted; zero or several compare as empty.
        """
        services = request.app[_DEPENDENCIES].value
        if services is None:
            return _error(InternalApiErrorCode.INTERNAL_ERROR, 503)
        presented_values = request.headers.getall("Authorization", [])
        presented = presented_values[0] if len(presented_values) == 1 else ""
        try:
            presented_bytes = presented.encode("utf-8")
        except UnicodeEncodeError:
            presented_bytes = b""
        if not hmac.compare_digest(presented_bytes, services.expected):
            logger.warning("Internal API authentication declined")
            return _error(InternalApiErrorCode.UNAUTHORIZED, 401)

        alarms = alarms_for(services.conn)
        try:
            response = await handler(request)
            if response.status < 400 and handler in failed:
                failed.remove(handler)
                if not failed:
                    alarms.healthy(Incident.INTERNAL)
            return response
        except web.HTTPNotFound:
            return _error(InternalApiErrorCode.NOT_FOUND, 404)
        except web.HTTPMethodNotAllowed:
            return _error(InternalApiErrorCode.METHOD_NOT_ALLOWED, 405)
        except web.HTTPRequestEntityTooLarge:
            return _error(InternalApiErrorCode.PAYLOAD_TOO_LARGE, 413)
        except web.HTTPException as exc:
            return web.json_response({"error": "http_error"}, status=exc.status)
        except Exception:
            failed.add(handler)
            alarms.failed(Incident.INTERNAL)
            return _error(InternalApiErrorCode.INTERNAL_ERROR, 500)

    return middleware


def create_internal_api_app(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    secret: SecretStr,
    clock: Callable[[], datetime] = utc_now,
    setup: SetupApi | None = None,
    knowledge: KnowledgeApi | None = None,
    discord: InternalDiscord | None = None,
    ready: Callable[[], Awaitable[bool]] | None = None,
) -> web.Application:
    """Build the aiohttp application, without starting a listener.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate to read and write through.
    secret
        The shared secret every request must present.
    clock
        Reads the current time.
    setup
        The web dashboard's setup service (lyvure.setup_api). None, the default,
        registers the setup routes answering `setup_disabled`.
    knowledge
        The web dashboard's knowledge and review service (lyvure.knowledge_api).
        None, the default, registers its routes answering `knowledge_disabled`.
    discord
        The bot's Discord client, for the plan-change permission check. None,
        the default, answers that route with `bot_not_ready`.

    Returns
    -------
    web.Application
        A fully routed application behind the authentication middleware.

    Raises
    ------
    TypeError
        If `secret` is not a SecretStr.
    ValueError
        If the secret is shorter than lyvure.config.MIN_INTERNAL_API_SECRET_LENGTH
        or is not printable ASCII without spaces -- the same rule the
        INTERNAL_API_SECRET setting applies. The message never contains it.

    Notes
    -----
    Separate from starting it so tests can drive it directly, with no socket.

    The secret is checked HERE, not only in the configuration, because this is
    the function every listener is built by. Checked only upstream, an empty
    secret handed in by any other caller would make the expected header
    "Bearer " -- which aiohttp delivers intact -- and the API would serve every
    guild's customer and purchaser IDs to anyone who sent it.
    """
    if not isinstance(secret, SecretStr):
        raise TypeError("the internal API secret must be a pydantic SecretStr")
    require_strong_internal_api_secret(secret.get_secret_value())
    app = web.Application(
        middlewares=[_authentication_middleware()],
        client_max_size=MAX_REQUEST_BYTES,
    )
    dependencies = _Dependencies(
        expected=f"Bearer {secret.get_secret_value()}".encode("ascii"),
        conn=conn,
        gate=gate,
        clock=clock,
        discord=discord,
        ready=ready,
    )
    app[_DEPENDENCIES] = ListenerState(app, dependencies)
    app.router.add_post(f"{INTERNAL_API_PREFIX}/ready", _handle_ready)
    app.router.add_post(f"{INTERNAL_API_PREFIX}/subscriptions/sync-state", _handle_sync_state)
    app.router.add_post(f"{INTERNAL_API_PREFIX}/subscriptions/apply", _handle_apply)
    app.router.add_post(f"{INTERNAL_API_PREFIX}/guilds/plans", _handle_plans)
    app.router.add_post(f"{INTERNAL_API_PREFIX}/guilds/plan-usage", _handle_plan_usage)
    app.router.add_post(
        f"{INTERNAL_API_PREFIX}/guilds/billing/authorize", _handle_billing_authorize
    )
    app.router.add_post(f"{INTERNAL_API_PREFIX}/guilds/billing/checkout", _handle_checkout)
    register_setup_routes(app, setup)
    register_knowledge_routes(app, knowledge)
    return app


@dataclass
class InternalApiServer:
    """A running internal API listener, owned by the bot client for its lifetime."""

    runner: web.AppRunner

    @property
    def bound_port(self) -> int:
        """Return the port actually bound.

        Returns
        -------
        int
            The listening port. Meaningful when started on port 0, which is what the
            tests do to avoid colliding with anything on the host.
        """
        address = self.runner.addresses[0]
        return int(address[1])

    async def stop(self) -> None:
        """Stop accepting requests and release the socket.

        Returns
        -------
        None

        Notes
        -----
        Idempotent in the sense that aiohttp's cleanup is: calling it on an already
        stopped runner does nothing.
        """
        await self.runner.cleanup()


async def start_internal_api(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    secret: SecretStr,
    host: str,
    port: int,
    clock: Callable[[], datetime] = utc_now,
    setup: SetupApi | None = None,
    knowledge: KnowledgeApi | None = None,
    discord: InternalDiscord | None = None,
    ready: Callable[[], Awaitable[bool]] | None = None,
) -> InternalApiServer:
    """Start listening on the configured address.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate to read and write through.
    secret
        The shared secret every request must present.
    host, port
        Address to bind. Port 0 binds an arbitrary free port.
    clock
        Reads the current time.
    setup
        The web dashboard's setup service, or None (its routes then answer
        `setup_disabled`).
    knowledge
        The web dashboard's knowledge and review service, or None (its routes
        then answer `knowledge_disabled`).
    discord
        The bot's Discord client, for the plan-change permission check.

    Returns
    -------
    InternalApiServer
        The running listener, owned by the bot client for its lifetime.

    Raises
    ------
    TypeError, ValueError
        For a secret create_internal_api_app refuses -- before anything is
        bound, so a refused secret never leaves a socket open.
    OSError
        If the address cannot be bound. Deliberately not swallowed: a bot that
        cannot accept subscription updates should fail visibly at startup rather
        than run looking healthy while every guild silently stays on Free.
    """
    app = create_internal_api_app(
        conn,
        gate,
        secret=secret,
        clock=clock,
        setup=setup,
        knowledge=knowledge,
        discord=discord,
        ready=ready,
    )
    # aiohttp's access log is off: every request here is service-to-service,
    # and the apply path already logs each state change with its reason.
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=_API_SHUTDOWN_SECONDS)
    await runner.setup()
    site = web.TCPSite(runner, host=host, port=port)
    try:
        await site.start()
    except BaseException:
        await runner.cleanup()
        raise
    return InternalApiServer(runner=runner)
