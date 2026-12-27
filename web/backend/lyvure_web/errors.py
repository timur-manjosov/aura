"""Machine-readable error codes, and the JSON envelope that carries them.

This service never returns user-facing prose. CLAUDE.md forbids hardcoded
user-facing text inside business logic and requires every string a user reads
to come from a locale file with en-US as a mandatory fallback -- so the
backend emits a stable code and the frontend resolves it through the same
translation-key mechanism the bot's commands use (web/frontend/lib/i18n.ts).

The practical payoff is the same one the bot's t() seam already has: adding
a language is a new locale file and no backend change, and an error the
frontend has never heard of degrades to a visible key rather than a blank
screen.
"""

from __future__ import annotations

from enum import StrEnum

from fastapi.responses import JSONResponse


class ErrorCode(StrEnum):
    """Every error this service can return to a browser."""

    NOT_AUTHENTICATED = "not_authenticated"
    INVALID_STATE = "invalid_state"
    OAUTH_DENIED = "oauth_denied"
    OAUTH_FAILED = "oauth_failed"
    DISCORD_UNAVAILABLE = "discord_unavailable"
    # Phase 4c: billing.
    INTERNAL_ERROR = "internal_error"
    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    FORBIDDEN_ORIGIN = "forbidden_origin"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    GUILD_NOT_MANAGEABLE = "guild_not_manageable"
    ALREADY_SUBSCRIBED = "already_subscribed"
    # A checkout for a guild whose plan no subscription decides: billing is not
    # enforced, or the operator made the guild complimentary.
    NOTHING_TO_BUY = "nothing_to_buy"
    NOT_BILLING_OWNER = "not_billing_owner"
    BILLING_UNAVAILABLE = "billing_unavailable"
    PAYMENT_PROVIDER_UNAVAILABLE = "payment_provider_unavailable"
    PAYMENT_PROVIDER_ERROR = "payment_provider_error"
    INVALID_SIGNATURE = "invalid_signature"
    INVALID_EVENT = "invalid_event"
    LIVEMODE_MISMATCH = "livemode_mismatch"
    # Web deployment: a client over its request-rate limit (lyvure_web.rate_limit).
    RATE_LIMITED = "rate_limited"
    # Stage 4: setting a server up in the dashboard (lyvure_web.routes.setup).
    # The bot's setup routes are switched off (INTERNAL_SETUP_API_ENABLED).
    SETUP_DISABLED = "setup_disabled"
    # The bot could not be reached, timed out, answered nonsense, was still
    # starting, or could not finish its own permission check.
    SETUP_UNAVAILABLE = "setup_unavailable"
    # The bot is older than this service and has no setup routes yet.
    SETUP_UNSUPPORTED = "setup_unsupported"
    # The setup changed since the page read it; nothing was written.
    SETUP_STALE = "setup_stale"
    # Another change for the same server is still being applied.
    SETUP_BUSY = "setup_busy"
    # A change would switch a Pro feature on and the server is on Free.
    PRO_REQUIRED = "pro_required"
    CAPTURE_CHANNEL_LIMIT = "capture_channel_limit"
    # The user manages the server, but Lyvure is not in it.
    LYVURE_NOT_IN_GUILD = "lyvure_not_in_guild"
    # A write without the request header only this frontend sends.
    MISSING_REQUEST_HEADER = "missing_request_header"
    # Stage 5: knowledge and review in the dashboard (lyvure_web.routes.knowledge).
    # The bot's knowledge routes are switched off (INTERNAL_KNOWLEDGE_API_ENABLED).
    KNOWLEDGE_DISABLED = "knowledge_disabled"
    # Deciding candidates is switched off (INTERNAL_REVIEW_API_ENABLED).
    REVIEW_DISABLED = "review_disabled"
    # The bot could not be reached, timed out, answered nonsense, was still
    # starting, or could not finish its own permission check.
    KNOWLEDGE_UNAVAILABLE = "knowledge_unavailable"
    # The bot is older than this service and has no knowledge routes yet.
    KNOWLEDGE_UNSUPPORTED = "knowledge_unsupported"
    # Another decision for the same server is still being written.
    KNOWLEDGE_BUSY = "knowledge_busy"
    # The server has no such fact (or it belongs to another server).
    FACT_NOT_FOUND = "fact_not_found"
    # The candidate was already decided, or is not this server's.
    CANDIDATE_RESOLVED = "candidate_resolved"
    # A contradiction was to be confirmed without the explicit acknowledgement.
    CONTRADICTION_UNCONFIRMED = "contradiction_unconfirmed"
    # Stufe 6b. The prices cannot be read from Stripe right now (or are
    # misconfigured): nothing is sold until they can.
    PRICES_UNAVAILABLE = "prices_unavailable"
    # The plan or interval asked for is not for sale to this server now (Pro
    # Plus while three plans are off, a founder price outside its window).
    PLAN_NOT_OFFERED = "plan_not_offered"
    # The subscription is already on the plan asked for.
    ALREADY_ON_PLAN = "already_on_plan"
    # Another admin started a checkout for this server minutes ago; the
    # answer carries "minutes" and a second request with confirmation goes on.
    CHECKOUT_IN_PROGRESS = "checkout_in_progress"
    # The subscription cannot change plan now: it is ending, not active, has
    # more than one item, or another change is already planned.
    PLAN_CHANGE_CONFLICT = "plan_change_conflict"
    # Taking back a planned change when none is planned.
    NO_PLANNED_CHANGE = "no_planned_change"
    # Account readiness, payment in progress and a definitive rejection
    # require different guidance. None of these authorizes a fallback charge.
    CHECKOUT_COUNTRIES_UNCONFIRMED = "checkout_countries_unconfirmed"
    FIRST_PAYMENT_PENDING = "first_payment_pending"
    PORTAL_UNSAFE = "portal_unsafe"
    UPGRADE_PAYMENT_PENDING = "upgrade_payment_pending"
    UPGRADE_METHOD_UNSUPPORTED = "upgrade_method_unsupported"
    UPGRADE_PAYMENT_FAILED = "upgrade_payment_failed"


def error_response(code: ErrorCode, status_code: int) -> JSONResponse:
    """Build the one error shape this service emits.

    Parameters
    ----------
    code
        The machine-readable error code.
    status_code
        The HTTP status to send.

    Returns
    -------
    JSONResponse
        The one error shape this service emits: a body carrying only `code`,
        never a message that could leak internal detail.

    Notes
    -----
    Deliberately just the code -- no message, no exception text, no upstream
    status. Everything a reader needs to diagnose a failure is in this
    process's logs, where it is not also handed to whoever triggered it.
    """
    return JSONResponse(status_code=status_code, content={"error": str(code)})
