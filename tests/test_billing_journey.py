"""6i. Browser, Stripe stand-in, bot writer and live gate with one test clock."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Final
from unittest.mock import patch

import aiosqlite
import pytest

from fake_stripe import FakeSubscription
from lyvure.billing import PlanGate
from lyvure.billing.entitlement import PlanTier
from lyvure.commands.ask import _claim_paid_answer_on_plan
from lyvure.config import Settings
from lyvure.db.ask_state import AskCallOutcome
from lyvure.db.digest_config import get_digest_config, set_digest_config
from lyvure.db.extraction_channel_config import set_extraction_enabled
from lyvure.db.proactive_channel_config import is_channel_enabled, set_channel_enabled
from lyvure.db.repository import create_fact, get_active_facts
from lyvure.db.subscriptions import load_subscription_records
from lyvure.plans.answers import proactive_answer_allowed
from lyvure.plans.capture import capture_runs_in, enabled_capture_channels
from lyvure.plans.limits import Capability
from lyvure_web.stripe_api import PURCHASER_METADATA_KEY
from tests.local_dashboard import OFFER_IDS, Dashboard, dashboard
from tests.test_audit_4c_whole_path import manager_client
from tests.test_plan_boundaries import DBPair, _seed, database_pair  # noqa:F401
from tests.test_plans_cost_brakes import _settings

GUILD: Final = 1000
MANAGERS: Final = (5000, 7000)
CHECKOUT: Final = "billing/checkout"
UPGRADE: Final = "billing/plan/upgrade"
DOWNGRADE: Final = "billing/plan/downgrade"
INITIAL: Final = datetime(2031, 1, 15, 12, tzinfo=UTC)


@dataclass
class Journey:
    """The provider, web actions and bot decisions use the same synthetic billing time."""

    db: aiosqlite.Connection
    gate: PlanGate
    settings: Settings
    web: Dashboard
    now: datetime = INITIAL

    def time(self) -> float:
        return self.now.timestamp()

    def time_ns(self) -> int:
        return int(self.time()) * 1_000_000_000

    def jump(self, instant: int) -> None:
        self.now = datetime.fromtimestamp(instant, tz=UTC)

    def plan(self) -> PlanTier:
        return self.gate.plan_for(GUILD).tier

    async def claim(self) -> AskCallOutcome:
        return await _claim_paid_answer_on_plan(
            self.db,
            settings=self.settings,
            plan_gate=self.gate,
            guild_id=GUILD,
            user_id=9999,
            now=self.now,
        )

    async def buy(
        self, plan: str = "pro", interval: str = "month", currency: str = "eur"
    ) -> FakeSubscription:
        assert self.plan() is PlanTier.FREE
        response = await self.web.post(CHECKOUT, plan=plan, interval=interval)
        assert response.status_code == 200
        stripe = self.web.stripe
        [session] = stripe.checkout_sessions
        assert (
            stripe.checkout_sessions[session]["form"]["line_items[0][price]"]
            == OFFER_IDS[plan, interval]
        )
        subscription = stripe.complete_checkout(session, now=int(self.time()), currency=currency)
        assert subscription.currency == currency
        assert self.plan() is PlanTier.FREE
        completion = stripe.checkout_completed_event(session)
        assert await self.web.deliver(completion) == "applied"
        assert self.plan() is PlanTier(plan)
        assert await self.web.deliver(completion) == "duplicate"
        assert not await self.db.execute_fetchall("SELECT 1 FROM checkout_leases")
        return subscription


@pytest.fixture
async def journey(pair: DBPair) -> AsyncIterator[Journey]:
    settings = _settings()

    def now() -> datetime:
        return run.now if created else INITIAL

    created = False
    gate = PlanGate.from_settings(settings, records=[], clock=now)
    async with dashboard(
        pair[0], gate, guild_id=GUILD, managers=MANAGERS, discord=manager_client(), clock=now
    ) as web:
        run = Journey(pair[0], gate, settings, web)
        created = True
        with (
            patch("lyvure_web.routes.billing.time", run),
            patch("lyvure_web.routes.plans.time", run),
        ):
            yield run


@pytest.mark.parametrize("plan,interval", OFFER_IDS)
@pytest.mark.parametrize("currency", ["eur", "usd"])
async def test_all_offers_to_first_renewal(
    journey: Journey, plan: str, interval: str, currency: str
) -> None:
    run = journey
    web = run.web
    start = await web.plan()
    assert start["plan"]["plan"] == "free"
    assert all(currency in offer["amounts"] for offer in start["offers"])
    sub = await run.buy(plan, interval, currency)
    info = await web.plan()
    assert info["plan"]["plan"] == plan
    assert info["usage"]["month_limit"] == (750 if plan == "pro" else 2500)
    assert info["own_subscription"]["interval"] == interval
    assert (await web.post(CHECKOUT, user=1)).status_code == 409
    # Deliver the oldest event last, including a duplicate concurrently.
    created = web.stripe.subscription_event("customer.subscription.created", sub.id)
    run.jump(sub.current_period_end)
    sub.renew()
    sub.settle_renewal(paid=True)
    update = web.stripe.subscription_event("customer.subscription.updated", sub.id)
    assert sorted(await asyncio.gather(web.deliver(update), web.deliver(update))) == [
        "applied",
        "duplicate",
    ]
    assert await web.deliver(created) == "applied"
    [record] = await load_subscription_records(run.db)
    assert record.version == 3
    assert int(record.current_period_end.timestamp()) == sub.current_period_end
    assert run.plan() is PlanTier(plan)


async def test_paid_upgrade_downgrade_and_period_end_keep_knowledge(journey: Journey) -> None:
    """A paid upgrade unlocks the existing month's headroom without resetting usage."""
    run = journey
    web = run.web
    stripe = web.stripe
    sub = await run.buy()
    await _seed(run.db, GUILD, 750, run.now - timedelta(days=1))
    assert await run.claim() is AskCallOutcome.MONTH_CAP_REACHED
    stripe.decline_upgrade_payment = True
    assert (await web.post(UPGRADE)).status_code == 409
    failed = stripe.invoice_event("invoice.payment_failed", sub.id)
    assert await web.deliver(failed) == "applied"
    assert run.plan() is PlanTier.PRO
    payer = await web.plan()
    assert payer["own_subscription"]["upgrade_payment_pending"]
    assert not payer["actions"]["upgrade"]
    admin = await web.plan(user=1)
    assert admin["own_subscription"] is None
    for page in (payer, admin):
        assert page["plan"]["plan"] == run.plan().value
        assert page["usage"]["month_limit"] == run.gate.limits_for(GUILD).monthly_answers
    assert await run.claim() is AskCallOutcome.MONTH_CAP_REACHED
    sub.expire_pending_update()
    stripe.decline_upgrade_payment = False
    assert (await web.post(UPGRADE)).status_code == 200
    assert run.plan() is PlanTier.PRO_PLUS
    assert await run.claim() is AskCallOutcome.GRANTED
    assert (await web.plan())["usage"]["month_used"] == 751
    assert (await web.post(DOWNGRADE)).json()["at"] == sub.current_period_end
    payer = await web.plan()
    assert payer["plan"]["plan"] == run.plan().value
    assert payer["own_subscription"]["pending_change"] == {
        "plan": "pro",
        "at": sub.current_period_end,
    }
    assert (await web.plan(user=1))["own_subscription"] is None
    assert (await web.post(DOWNGRADE + "/cancel")).status_code == 200
    assert (await web.plan())["own_subscription"]["pending_change"] is None
    assert sub.schedule is None and run.plan() is PlanTier.PRO_PLUS
    assert (await web.post(DOWNGRADE)).status_code == 200
    assert run.plan() is PlanTier.PRO_PLUS
    run.jump(sub.current_period_end)
    await _seed(run.db, GUILD, 751, run.now - timedelta(days=1))
    stripe.advance_to_next_phase(sub.id)
    assert await web.deliver(stripe.invoice_event("invoice.paid", sub.id)) == "applied"
    assert run.plan() is PlanTier.PRO
    assert await run.claim() is AskCallOutcome.MONTH_CAP_REACHED
    assert (await web.plan())["usage"]["month_used"] == 751
    for channel in (11, 12, 13):
        await set_extraction_enabled(
            run.db, guild_id=GUILD, channel_id=channel, enabled=True, updated_by_id=MANAGERS[0]
        )
    await set_channel_enabled(
        run.db, guild_id=GUILD, channel_id=11, enabled=True, updated_by_id=MANAGERS[0]
    )
    await set_digest_config(
        run.db,
        guild_id=GUILD,
        channel_id=11,
        interval_seconds=86400,
        enabled=True,
        updated_by_id=MANAGERS[0],
    )
    fact = await create_fact(
        run.db,
        guild_id=GUILD,
        channel_id=11,
        message_id=88,
        content="Return books here.",
        embedding=b"abcd",
    )
    assert (await web.post("billing/portal")).status_code == 200
    assert stripe.portal_sessions[-1]["customer"] == sub.customer
    sub.cancel_at_period_end = True
    assert (
        await web.deliver(stripe.subscription_event("customer.subscription.updated", sub.id))
        == "applied"
    )
    run.jump(sub.current_period_end - 1)
    assert run.plan() is PlanTier.PRO
    view = (await web.plan())["plan"]
    assert view["standing"] == "canceling" and view["access_until"] == sub.current_period_end
    run.jump(sub.current_period_end)
    assert run.plan() is PlanTier.FREE
    assert not (await web.plan())["actions"]["cancel"]
    sub.status = "canceled"
    assert (
        await web.deliver(stripe.subscription_event("customer.subscription.deleted", sub.id))
        == "applied"
    )
    assert (await web.plan())["actions"]["buy"] is True
    assert await get_active_facts(run.db, GUILD) == [fact]
    assert await enabled_capture_channels(run.db, guild_id=GUILD) == [11, 12, 13]
    assert await is_channel_enabled(run.db, channel_id=11)
    digest = await get_digest_config(run.db, guild_id=GUILD)
    assert digest and digest.digest_enabled
    assert not run.gate.allows(GUILD, Capability.DIGEST)
    assert not await proactive_answer_allowed(
        run.db, run.gate, guild_id=GUILD, settings=run.settings, now=run.now
    )
    limits = run.gate.limits_for(GUILD)
    assert [
        await capture_runs_in(run.db, guild_id=GUILD, channel_id=channel, limits=limits)
        for channel in (11, 12, 13)
    ] == [True, True, False]
    assert await run.claim() is AskCallOutcome.GRANTED


async def test_failed_renewal_keeps_exactly_seven_days(journey: Journey) -> None:
    run = journey
    sub = await run.buy("pro_plus", "year", "usd")
    stripe = run.web.stripe
    prior = stripe.invoice_event("invoice.paid", sub.id)
    run.jump(sub.current_period_end)
    sub.renew()
    sub.settle_renewal(paid=False)
    assert (
        await run.web.deliver(stripe.invoice_event("invoice.payment_failed", sub.id)) == "applied"
    )
    assert await run.web.deliver(prior) == "applied"
    run.now += timedelta(days=7, seconds=-1)
    assert run.plan() is PlanTier.PRO_PLUS
    view = (await run.web.plan())["plan"]
    assert view["standing"] == "payment_grace"
    assert view["access_until"] == int(run.now.timestamp()) + 1
    run.now += timedelta(seconds=1)
    assert run.plan() is PlanTier.FREE
    # Recovery can still settle the original renewal. There must be no second sale.
    page = await run.web.plan()
    assert page["plan"]["can_subscribe"] is False
    assert page["actions"]["buy"] is False
    assert (await run.web.post(CHECKOUT, user=1)).status_code == 409
    assert len(stripe.checkout_sessions) == 1
    sub.settle_renewal(paid=True)
    assert await run.web.deliver(stripe.invoice_event("invoice.paid", sub.id)) == "applied"
    assert run.plan() is PlanTier.PRO_PLUS


async def test_two_payers_one_session_and_fixed_expiry(journey: Journey) -> None:
    run = journey
    web = run.web
    replies = await asyncio.gather(web.post(CHECKOUT), web.post(CHECKOUT, user=1))
    assert sorted(r.status_code for r in replies) == [200, 409]
    winner = next(i for i, r in enumerate(replies) if r.status_code == 200)
    [session] = web.stripe.checkout_sessions.values()
    end = int(session["form"]["expires_at"])
    run.jump(end - 1)
    assert (await web.post(CHECKOUT, user=winner)).status_code == 200
    assert (await web.post(CHECKOUT, user=1 - winner)).status_code == 409
    assert len(web.stripe.checkout_sessions) == 1
    run.jump(end)
    assert (await web.post(CHECKOUT, user=1 - winner)).status_code == 200
    assert len(web.stripe.checkout_sessions) == 2


@pytest.mark.parametrize("interval", ["month", "year"])
@pytest.mark.parametrize("declined", [False, True])
async def test_upgrade_does_not_forget_the_paid_period(
    journey: Journey, interval: str, declined: bool
) -> None:
    """The change has its own invoice. Only a paid period can set paid_through."""
    web = journey.web
    sub = await journey.buy(interval=interval, currency="usd")
    assert (await web.plan())["plan"]["paid_through"] == sub.current_period_end
    web.stripe.decline_upgrade_payment = declined
    response = await web.post(UPGRADE)
    assert response.status_code == (409 if declined else 200)
    if declined:
        assert (
            await web.deliver(web.stripe.invoice_event("invoice.payment_failed", sub.id))
            == "applied"
        )
    for _ in range(2):
        view = await web.plan()
        assert view["own_subscription"]["upgrade_payment_pending"] is declined
        assert view["plan"]["plan"] == ("pro" if declined else "pro_plus")
        assert view["plan"]["standing"] == "active"
        assert view["plan"]["paid_through"] == sub.current_period_end
        assert (
            await web.deliver(
                web.stripe.subscription_event("customer.subscription.updated", sub.id)
            )
            == "applied"
        )
    [saved] = await load_subscription_records(journey.db)
    assert saved.latest_invoice_status == "paid"


@pytest.mark.parametrize("paid", [True, False])
async def test_async_first_payment_blocks_repurchase_even_after_lease_expiry(
    journey: Journey, paid: bool
) -> None:
    web = journey.web
    assert (await web.post(CHECKOUT)).status_code == 200
    stripe = web.stripe
    [session] = stripe.checkout_sessions
    with pytest.raises(ValueError, match="blocked"):
        stripe.complete_checkout(session, now=int(journey.time()), country="BR")
    assert not stripe.subscriptions
    sub = stripe.complete_checkout(session, now=int(journey.time()), delayed=True)
    stale = stripe.invoice_event("invoice.payment_failed", sub.id)
    completion = stripe.checkout_completed_event(session)
    assert await web.deliver(completion) == "applied"
    assert journey.plan() is PlanTier.FREE
    page = await web.plan()
    assert page["plan"]["first_payment_pending"] and page["plan"]["plan"] == "free"
    assert not page["actions"]["buy"]
    assert page["usage"]["month_limit"] == journey.gate.limits_for(GUILD).monthly_answers
    journey.now += timedelta(hours=25)
    assert (await web.post(CHECKOUT, user=1)).json()["error"] == "first_payment_pending"
    assert len(stripe.checkout_sessions) == 1
    event = stripe.settle_checkout(session, paid=paid)
    assert await web.deliver(event) == "applied"
    assert await web.deliver(event) == "duplicate"
    assert await web.deliver(stale) == "applied"
    assert journey.plan() is (PlanTier.PRO if paid else PlanTier.FREE)
    [stored] = await load_subscription_records(journey.db)
    assert stored.managed_payments
    assert stored.paid_invoice_id == (sub.latest_invoice_id if paid else None)
    if not paid:
        assert not stored.has_payment
        assert (await web.post(CHECKOUT)).status_code == 409


async def test_open_renewal_never_extends_access_beyond_paid_end_plus_72_hours(
    journey: Journey,
) -> None:
    web = journey.web
    sub = await journey.buy()
    paid_end = sub.current_period_end
    sub.renew()
    for hour in (0, 60, 72):
        journey.jump(paid_end + 3600 * hour)
        await web.deliver(web.stripe.subscription_event("customer.subscription.updated", sub.id))
        [row] = await load_subscription_records(journey.db)
        assert row.paid_through == datetime.fromtimestamp(paid_end, tz=UTC)
        assert row.paid_through < row.current_period_end
        assert journey.plan() is (PlanTier.PRO if hour < 72 else PlanTier.FREE)
        view = (await web.plan())["plan"]
        assert view["plan"] == journey.plan().value
        if hour < 72:
            assert view["standing"] == "renewal_pending"
            assert view["access_until"] == paid_end + 72 * 3600
        else:
            assert view["billing_review"] and view["access_until"] is None
    sub.settle_renewal(paid=True)
    await web.deliver(web.stripe.invoice_event("invoice.payment_succeeded", sub.id))
    assert journey.plan() is PlanTier.PRO


async def test_upgrade_method_rejection_has_no_fallback_or_new_rights(journey: Journey) -> None:
    sub = await journey.buy()
    stripe = journey.web.stripe
    stripe.reject_upgrade_method = True
    response = await journey.web.post(UPGRADE)
    assert response.status_code == 409
    assert response.json() == {"error": "upgrade_method_unsupported"}
    assert journey.plan() is PlanTier.PRO
    page = await journey.web.plan()
    assert page["plan"]["plan"] == "pro" and not page["own_subscription"]["upgrade_payment_pending"]
    assert stripe.request_log.count(f"POST /v1/subscriptions/{sub.id}") == 1
    assert not stripe.schedules and len(stripe.checkout_sessions) == 1


async def test_unsettled_adjustment_cannot_raise_the_confirmed_tier(journey: Journey) -> None:
    sub = await journey.buy()
    stripe = journey.web.stripe
    sub.price_id = OFFER_IDS["pro_plus", "month"]
    sub.latest_invoice_id = "in_adjustment"
    sub.latest_invoice_billing_reason = "subscription_update"
    sub.amount_remaining = 1
    await journey.web.deliver(stripe.subscription_event("customer.subscription.updated", sub.id))
    assert journey.plan() is PlanTier.PRO
    sub.amount_remaining = 0
    await journey.web.deliver(
        stripe.subscription_event("customer.subscription.pending_update_applied", sub.id)
    )
    assert journey.plan() is PlanTier.PRO_PLUS


@pytest.mark.parametrize("adjustment", [False, True])
async def test_cold_sync_reconstructs_only_a_matching_paid_service_invoice(
    journey: Journey, adjustment: bool
) -> None:
    stripe = journey.web.stripe
    sub = stripe.add_subscription(
        guild_id=str(GUILD),
        purchaser_user_id=str(MANAGERS[0]),
        price_id=OFFER_IDS["pro", "month"],
        now=int(journey.time()),
        managed_payments=True,
    )
    base = sub.invoice_object()
    if adjustment:
        sub.latest_invoice_id = "in_proration"
        sub.latest_invoice_billing_reason = "subscription_update"
        sub.price_id = OFFER_IDS["pro_plus", "month"]
    else:
        journey.jump(sub.current_period_end)
        sub.renew()
        sub.settle_renewal(paid=False)
    sub.earlier_invoices = [base | {"customer": "cus_other"}]
    await journey.web.deliver(stripe.subscription_event("customer.subscription.updated", sub.id))
    assert journey.plan() is PlanTier.FREE
    sub.earlier_invoices = [base]
    await journey.web.deliver(stripe.subscription_event("customer.subscription.updated", sub.id))
    assert journey.plan() is (PlanTier.PRO_PLUS if adjustment else PlanTier.PRO)
    [stored] = await load_subscription_records(journey.db)
    assert stored.paid_invoice_id == base["id"]
    assert stored.paid_through == datetime.fromtimestamp(
        base["lines"]["data"][0]["period"]["end"], tz=UTC
    )
    if not adjustment:
        journey.now += timedelta(days=7)
        assert journey.plan() is PlanTier.FREE


async def test_invalid_paid_label_cannot_clear_a_failed_renewal(journey: Journey) -> None:
    sub = await journey.buy()
    journey.jump(sub.current_period_end)
    sub.renew()
    sub.settle_renewal(paid=False)
    stripe = journey.web.stripe
    await journey.web.deliver(stripe.invoice_event("invoice.payment_failed", sub.id))
    sub.status = "active"
    sub.latest_invoice_status = "paid"
    sub.amount_remaining = 1
    await journey.web.deliver(stripe.invoice_event("invoice.paid", sub.id))
    [row] = await load_subscription_records(journey.db)
    assert row.past_due_since is not None
    assert journey.plan() is PlanTier.FREE
    sub.amount_remaining = 0
    await journey.web.deliver(stripe.invoice_event("invoice.payment_succeeded", sub.id))
    assert journey.plan() is PlanTier.PRO


@pytest.mark.parametrize("identity", ["customer", "managed_payments", "purchaser"])
async def test_payment_history_is_never_transferred_between_agreements(
    journey: Journey, identity: str
) -> None:
    sub = await journey.buy()
    assert journey.plan() is PlanTier.PRO
    if identity == "customer":
        sub.customer = "cus_replacement"
    elif identity == "managed_payments":
        sub.managed_payments = False
    else:
        sub.metadata[PURCHASER_METADATA_KEY] = str(MANAGERS[1])
    sub.latest_invoice_status = "open"
    await journey.web.deliver(
        journey.web.stripe.subscription_event("customer.subscription.updated", sub.id)
    )
    assert journey.plan() is PlanTier.FREE
    [stored] = await load_subscription_records(journey.db)
    assert not stored.has_payment
