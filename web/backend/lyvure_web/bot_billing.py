"""The web backend's client for the bot's internal billing API.

This service never opens Lyvure's database (web/README.md, Phase 4b). Subscription
state is handed to the bot process, which stays the only writer of its own
file: this module is the whole of that conversation. Three calls, each
answered by a strictly validated shape -- the bot is a trusted peer, but a
peer on the other side of a network hop, and "trusted" is not a reason to let
a malformed answer become a plausible-looking plan.

Every failure -- unreachable, a 5xx, a refused secret, a body that makes no
sense -- is one exception type. The callers' answer is the same in each case:
do not act on billing state this service could not establish.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import httpx
from pydantic import SecretStr

from lyvure_web.stripe_api import SubscriptionSnapshot

logger = logging.getLogger(__name__)

INTERNAL_API_PREFIX = "/internal/v1"

_KNOWN_TIERS = frozenset({"free", "pro"})
# Stufe 6b: the plan beside the two-valued tier, and a subscription's plan.
_KNOWN_PLANS = frozenset({"free", "pro", "pro_plus"})
_KNOWN_PAID_PLANS = frozenset({"pro", "pro_plus"})
_KNOWN_BASES = frozenset({"billing_not_enforced", "complimentary", "subscription"})
_KNOWN_STANDINGS = frozenset(
    {
        "no_subscription",
        "ended",
        "active",
        "renewal_pending",
        "payment_pending",
        "canceling",
        "payment_grace",
    }
)


class BotBillingError(Exception):
    """The bot's billing state could not be read or changed."""


@dataclass(frozen=True)
class CheckoutDecision:
    """One reusable attempt, a wait until expiry, or an unavailable plan."""

    attempt: int | None = None
    expires_at: int | None = None
    minutes: int = 0


class ApplyOutcome(StrEnum):
    """What the bot did with one snapshot."""

    APPLIED = "applied"
    DUPLICATE = "duplicate"
    VERSION_CONFLICT = "version_conflict"


@dataclass(frozen=True)
class SyncState:
    """Whether an event was already applied, and the subscription's stored version."""

    event_processed: bool
    version: int
    needs_payment_lookup: bool = False


@dataclass(frozen=True)
class ApplyResult:
    """The bot's answer to one apply request."""

    outcome: ApplyOutcome
    version: int


@dataclass(frozen=True)
class SubscriptionView:
    """One of a guild's subscriptions, as the bot reports it. Never sent to a browser as is."""

    subscription_id: str
    customer_id: str
    purchaser_user_id: str | None
    status: str
    grants_access: bool
    # Stufe 6b: the paid plan its prices are, or None (on no plan's prices).
    # A bot older than Stufe 6b does not say: such a subscription reads as Pro
    # while it grants access, which is all an older bot can sell.
    plan: str | None = None


@dataclass(frozen=True)
class PlanUsage:
    """A guild's AI answers this month, as the bot counts them (Stufe 6b)."""

    month_used: int
    month_limit: int
    resets_at: int


@dataclass(frozen=True)
class GuildPlanView:
    """One guild's plan, as the bot decided it."""

    tier: str
    basis: str
    standing: str
    access_until: int | None
    paid_through: int | None
    in_force_subscription_count: int
    subscriptions: tuple[SubscriptionView, ...]
    # Stufe 6b: "free", "pro" or "pro_plus" (an older bot: the tier), and
    # whether three plans are in effect -- Pro Plus is offered only then, and
    # an older bot never says so.
    plan: str = "free"
    tiers_enabled: bool = False
    trial_ends_at: int | None = None
    billing_review: bool = False
    first_payment_pending: bool = False

    @property
    def can_subscribe(self) -> bool:
        """A new purchase must change the plan and be the only collection."""
        return (
            self.decided_by_subscription
            and not self.in_force_subscription_count
            and not self.billing_review
        )

    @property
    def decided_by_subscription(self) -> bool:
        """Report whether a subscription decides this guild's plan.

        Returns
        -------
        bool
            True only for the `subscription` basis. False when billing is not
            enforced or the operator made the guild complimentary: on either
            basis the guild has every feature, and paying would change nothing.

        Notes
        -----
        The one predicate both the dashboard's offer (`can_subscribe`) and the
        checkout route's refusal read, so the button and the route cannot
        disagree about where a payment buys something.
        """
        return self.basis == "subscription"


def _strict_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _parse_plan(raw: object) -> GuildPlanView:
    if not isinstance(raw, dict):
        raise BotBillingError("a plan in the bot's answer was not an object")
    tier, basis, standing = raw.get("tier"), raw.get("basis"), raw.get("standing")
    if tier not in _KNOWN_TIERS or basis not in _KNOWN_BASES or standing not in _KNOWN_STANDINGS:
        raise BotBillingError(
            "a plan in the bot's answer has an unrecognised tier, basis or standing"
        )
    count = _strict_int(raw.get("in_force_subscription_count"))
    if count is None or count < 0:
        raise BotBillingError("a plan in the bot's answer has no usable subscription count")
    access_until = raw.get("access_until")
    paid_through = raw.get("paid_through")
    if (access_until is not None and _strict_int(access_until) is None) or (
        paid_through is not None and _strict_int(paid_through) is None
    ):
        raise BotBillingError("a plan in the bot's answer has a malformed date")
    raw_subscriptions = raw.get("subscriptions")
    if not isinstance(raw_subscriptions, list):
        raise BotBillingError("a plan in the bot's answer has no subscription list")
    subscriptions: list[SubscriptionView] = []
    for entry in raw_subscriptions:
        if not isinstance(entry, dict):
            raise BotBillingError("a subscription in the bot's answer was not an object")
        subscription_id, customer_id = entry.get("subscription_id"), entry.get("customer_id")
        purchaser, status, grants = (
            entry.get("purchaser_user_id"),
            entry.get("status"),
            entry.get("grants_access"),
        )
        if (
            not isinstance(subscription_id, str)
            or not isinstance(customer_id, str)
            or not (purchaser is None or isinstance(purchaser, str))
            or not isinstance(status, str)
            or not isinstance(grants, bool)
        ):
            raise BotBillingError("a subscription in the bot's answer is malformed")
        if "plan" in entry:
            subscription_plan = entry["plan"]
            if subscription_plan is not None and subscription_plan not in _KNOWN_PAID_PLANS:
                raise BotBillingError("a subscription in the bot's answer has an unknown plan")
        else:
            subscription_plan = "pro" if grants else None
        subscriptions.append(
            SubscriptionView(
                subscription_id, customer_id, purchaser, status, grants, subscription_plan
            )
        )
    plan = raw.get("plan", tier)
    tiers_enabled = raw.get("tiers_enabled", False)
    if plan not in _KNOWN_PLANS or not isinstance(tiers_enabled, bool):
        raise BotBillingError("a plan in the bot's answer has an unknown plan")
    if (plan == "free") != (tier == "free"):
        raise BotBillingError("a plan in the bot's answer contradicts its tier")
    review = raw.get("billing_review", False)
    if not isinstance(review, bool) or (review and count):
        raise BotBillingError("a plan in the bot's answer has an inconsistent billing state")
    pending = raw.get("first_payment_pending", False)
    if not isinstance(pending, bool) or (pending and not review):
        raise BotBillingError("a plan has inconsistent first payment information")
    trial = raw.get("trial_ends_at")
    if trial is not None and (_strict_int(trial) is None or trial <= 0 or plan != "pro" or count):
        raise BotBillingError("a plan in the bot's answer has an inconsistent trial")
    return GuildPlanView(
        plan=plan,
        trial_ends_at=trial,
        billing_review=review,
        first_payment_pending=pending,
        tiers_enabled=tiers_enabled,
        tier=tier,
        basis=basis,
        standing=standing,
        access_until=access_until,
        paid_through=paid_through,
        in_force_subscription_count=count,
        subscriptions=tuple(subscriptions),
    )


class BotBillingClient:
    """Calls the bot's internal billing API with the shared secret."""

    def __init__(self, http: httpx.AsyncClient, *, base_url: str, secret: SecretStr) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._secret = secret

    async def ready(self) -> bool:
        """Require the exact success envelope on the authenticated internal route."""
        return await self._post("/ready", {}, accepted_statuses=(200,)) == {"status": "ok"}

    async def get_sync_state(self, *, subscription_id: str, event_id: str | None) -> SyncState:
        """Ask whether an event was applied and which version of the subscription is stored.

        Parameters
        ----------
        subscription_id
            Stripe's subscription identifier.
        event_id
            The event about to be processed, or None for a reconciliation read.

        Returns
        -------
        SyncState
            Whether that event was already applied, and the version the bot has
            stored.

        Raises
        ------
        BotBillingError
            For a transport failure, a rejected shared secret, or a body the bot's
            internal API returned in an unexpected shape.
        """
        body = await self._post(
            "/subscriptions/sync-state",
            {"subscription_id": subscription_id, "event_id": event_id},
            accepted_statuses=(200,),
        )
        event_processed = body.get("event_processed")
        version = _strict_int(body.get("version"))
        if not isinstance(event_processed, bool) or version is None or version < 0:
            raise BotBillingError("the bot's sync state answer is malformed")
        return SyncState(
            event_processed=event_processed,
            version=version,
            needs_payment_lookup=body.get("needs_payment_lookup") is True,
        )

    async def apply_snapshot(
        self,
        *,
        event_id: str | None,
        event_type: str | None,
        expected_version: int,
        snapshot: SubscriptionSnapshot,
    ) -> ApplyResult:
        """Hand the bot one snapshot, to be stored only if the version is still expected_version.

        Parameters
        ----------
        event_id, event_type
            The Stripe event driving this write, or None for reconciliation.
        expected_version
            The version read before fetching from Stripe. The bot stores the
            snapshot only if its stored version still matches.
        snapshot
            What Stripe says about the subscription.

        Returns
        -------
        ApplyResult
            Applied, duplicate, or version conflict -- the bot's own verdict,
            relayed unchanged.

        Raises
        ------
        BotBillingError
            For a transport failure, a rejected shared secret, or a body the bot's
            internal API returned in an unexpected shape.
        """
        body = await self._post(
            "/subscriptions/apply",
            {
                "event_id": event_id,
                "event_type": event_type,
                "expected_version": expected_version,
                "snapshot": snapshot.internal_api_payload(),
            },
            accepted_statuses=(200, 409),
        )
        outcome = body.get("outcome")
        version = _strict_int(body.get("version"))
        if (
            outcome not in {member.value for member in ApplyOutcome}
            or version is None
            or version < 0
        ):
            raise BotBillingError("the bot's apply answer is malformed")
        return ApplyResult(outcome=ApplyOutcome(outcome), version=version)

    async def reserve_checkout(
        self, *, guild_id: str, actor_user_id: str, offer: str, expires_at: int
    ) -> CheckoutDecision | None:
        """Reserve on the bot. Return None only on a manager refusal."""
        body = await self._post(
            "/guilds/billing/checkout",
            {
                "guild_id": guild_id,
                "actor_user_id": actor_user_id,
                "offer": offer,
                "expires_at": expires_at,
            },
            accepted_statuses=(200, 403, 409),
        )
        if isinstance(body.get("error"), str):
            return None
        minutes = _strict_int(body.get("minutes"))
        if minutes is not None and 0 <= minutes <= 24 * 60 and set(body) == {"minutes"}:
            return CheckoutDecision(minutes=minutes)
        attempt, expiry = _strict_int(body.get("attempt")), _strict_int(body.get("expires_at"))
        if (
            attempt is None
            or expiry is None
            or min(attempt, expiry) <= 0
            or set(body) != {"attempt", "expires_at"}
        ):
            raise BotBillingError("Invalid checkout reservation")
        return CheckoutDecision(attempt=attempt, expires_at=expiry)

    async def get_guild_plans(
        self, guild_ids: list[str], *, actor_user_id: str | None = None
    ) -> dict[str, GuildPlanView]:
        """Plans for the given guilds (at most 200), keyed by guild ID.

        Parameters
        ----------
        guild_ids
            The guilds to ask about. At most 200, which is the bot's own limit.
        actor_user_id
            Have the bot filter a manager's view and account for every omitted guild.

        Returns
        -------
        dict[str, GuildPlanView]
            One entry per requested guild, keyed by guild ID.

        Raises
        ------
        BotBillingError
            For a transport failure, a rejected shared secret, or a body the bot's
            internal API returned in an unexpected shape.
        """
        if not guild_ids:
            return {}
        payload: dict[str, object] = {"guild_ids": guild_ids}
        if actor_user_id is not None:
            payload["actor_user_id"] = actor_user_id
        body = await self._post("/guilds/plans", payload, accepted_statuses=(200,))
        raw_plans = body.get("plans")
        denied = [] if actor_user_id is None else body.get("denied")
        if (
            not isinstance(raw_plans, dict)
            or not isinstance(denied, list)
            or not all(isinstance(s, str) for s in denied)
            or set(raw_plans) & set(denied)
            or set(raw_plans) | set(denied) != set(guild_ids)
        ):
            raise BotBillingError(
                "the bot's plan answer does not cover exactly the guilds asked about"
            )
        return {guild_id: _parse_plan(view) for guild_id, view in raw_plans.items()}

    async def get_plan_usage(self, guild_id: str) -> PlanUsage | None:
        """One guild's AI answers this month, or None when the bot has none to report.

        Parameters
        ----------
        guild_id
            The guild, canonical.

        Returns
        -------
        PlanUsage or None
            None while three plans are not in effect, and for a bot older than
            Stufe 6b (which answers 404): usage is shown only when the bot
            delivers it.

        Raises
        ------
        BotBillingError
            For a transport failure, a refused secret, or a malformed answer.
        """
        body = await self._post(
            "/guilds/plan-usage", {"guild_id": guild_id}, accepted_statuses=(200, 404)
        )
        if "usage" not in body:
            return None  # the 404 of an older bot: {"error": "not_found"}
        raw = body["usage"]
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise BotBillingError("the bot's usage answer is malformed")
        used, limit, resets = (
            _strict_int(raw.get("month_used")),
            _strict_int(raw.get("month_limit")),
            _strict_int(raw.get("resets_at")),
        )
        if used is None or limit is None or resets is None or min(used, limit, resets) < 0:
            raise BotBillingError("the bot's usage answer is malformed")
        return PlanUsage(month_used=used, month_limit=limit, resets_at=resets)

    async def authorize_plan_change(self, *, guild_id: str, actor_user_id: str) -> bool:
        """Ask the bot to check, freshly, that this user may change this guild's plan.

        Parameters
        ----------
        guild_id
            The guild, canonical.
        actor_user_id
            The signed-in user.

        Returns
        -------
        bool
            True only for the bot's explicit yes. A refusal (403) is False.

        Raises
        ------
        BotBillingError
            When the bot cannot decide now -- unreachable, not ready, an older
            bot without the route (404), a malformed answer. The caller
            refuses: a check that cannot finish is never a pass.
        """
        body = await self._post(
            "/guilds/billing/authorize",
            {"guild_id": guild_id, "actor_user_id": actor_user_id},
            accepted_statuses=(200, 403),
        )
        if body.get("authorized") is True and set(body) == {"authorized"}:
            return True
        if isinstance(body.get("error"), str):
            return False
        raise BotBillingError("the bot's authorization answer is malformed")

    async def _post(
        self, path: str, payload: dict[str, Any], *, accepted_statuses: tuple[int, ...]
    ) -> dict[str, Any]:
        try:
            response = await self._http.post(
                f"{self._base_url}{INTERNAL_API_PREFIX}{path}",
                json=payload,
                headers={"Authorization": f"Bearer {self._secret.get_secret_value()}"},
            )
        except httpx.HTTPError as exc:
            raise BotBillingError(
                f"Could not reach the bot's billing API ({type(exc).__name__})"
            ) from exc

        if response.status_code == 401:
            # Not an outage: the two services disagree about the shared secret.
            # Logged at ERROR because nothing but an operator fixes it.
            logger.error(
                "The bot's billing API refused this service's shared secret: "
                "LYVURE_WEB_BOT_INTERNAL_API_SECRET must equal the bot's INTERNAL_API_SECRET"
            )
            raise BotBillingError("the bot's billing API refused the shared secret")
        if response.status_code not in accepted_statuses:
            raise BotBillingError(f"the bot's billing API returned HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError as exc:
            raise BotBillingError("the bot's billing API returned a non-JSON body") from exc
        if not isinstance(body, dict):
            raise BotBillingError("the bot's billing API returned a non-object body")
        return body
