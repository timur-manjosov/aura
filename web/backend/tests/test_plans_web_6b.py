"""Stufe 6b in the web: buying a plan and an interval, the plan page, upgrade and downgrade.

Every test drives the production application over HTTP against the Discord,
Stripe and bot stand-ins. The prices and their amounts are invented: Lyvure's
real amounts live in Stripe only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from fake_bot_billing import FakeBotBillingState, create_fake_bot_billing
from fake_discord import PERMISSION_MANAGE_GUILD, FakeDiscordState, FakeUser, create_fake_discord
from fake_stripe import FakeStripeState, FakeSubscription, create_fake_stripe
from helpers import (
    FAKE_BOT_BASE,
    FAKE_DISCORD_BASE,
    FAKE_STRIPE_BASE,
    FRONTEND_BASE,
    build_app,
    logout_after_read,
)
from helpers import complete_login as login
from lyvure_web.config import WebSettings
from lyvure_web.routes.billing import (
    CHECKOUT_IDEMPOTENCY_WINDOW_SECONDS,
    checkout_expires_at,
    parse_checkout_request,
)

CHECKOUT = "/api/billing/checkout"
UPGRADE = "/api/billing/plan/upgrade"
DOWNGRADE = "/api/billing/plan/downgrade"
CANCEL_DOWNGRADE = "/api/billing/plan/downgrade/cancel"
PLAN_PAGE = "/api/billing/guilds/1000/plan"

PRO_MONTH = "price_testProMonth"
PRO_YEAR = "price_testProYear"
PLUS_MONTH = "price_testPlusMonth"
PLUS_YEAR = "price_testPlusYear"
FOUNDER_MONTH = "price_testFounderMonth"
FOUNDER_YEAR = "price_testFounderYear"
PRICES = f"pro:month={PRO_MONTH},pro:year={PRO_YEAR},pro_plus:month={PLUS_MONTH},pro_plus:year={PLUS_YEAR}"
FOUNDER = f"pro:month={FOUNDER_MONTH},pro:year={FOUNDER_YEAR}"

# A second admin of guild 1000.
OTHER_ADMIN = "7000"


def stock_prices(state: FakeStripeState, *, founder: bool = False) -> None:
    """Invented amounts in EUR with a USD option each; Pro Plus above Pro."""
    state.prices.clear()
    state.price_id = PRO_MONTH
    state.add_price(PRO_MONTH, interval="month", unit_amount=500, usd_amount=600)
    state.add_price(PRO_YEAR, interval="year", unit_amount=5000, usd_amount=6000)
    state.add_price(PLUS_MONTH, interval="month", unit_amount=900, usd_amount=1000)
    state.add_price(PLUS_YEAR, interval="year", unit_amount=9000, usd_amount=10000)
    if founder:
        state.add_price(FOUNDER_MONTH, interval="month", unit_amount=300, usd_amount=400)
        state.add_price(FOUNDER_YEAR, interval="year", unit_amount=3000, usd_amount=4000)


def settings_for(
    discord_state: FakeDiscordState,
    stripe_state: FakeStripeState,
    bot_state: FakeBotBillingState,
    **overrides: Any,
) -> WebSettings:
    values: dict[str, Any] = {
        "_env_file": None,
        "discord_client_id": discord_state.client_id,
        "discord_client_secret": discord_state.client_secret,
        "discord_bot_token": discord_state.bot_token,
        "discord_api_base": FAKE_DISCORD_BASE,
        "oauth_redirect_uri": f"{FRONTEND_BASE}/api/auth/callback",
        "post_login_redirect_url": f"{FRONTEND_BASE}/",
        "stripe_portal_configuration_id": "bpc_safe",
        "stripe_managed_payments_country_block": "test",
        "stripe_secret_key": stripe_state.secret_key,
        "stripe_webhook_secret": stripe_state.webhook_secret,
        "stripe_prices": PRICES,
        "stripe_api_base": FAKE_STRIPE_BASE,
        "checkout_success_url": f"{FRONTEND_BASE}/?checkout=success",
        "checkout_cancel_url": f"{FRONTEND_BASE}/?checkout=cancelled",
        "billing_portal_return_url": f"{FRONTEND_BASE}/",
        "bot_internal_api_url": FAKE_BOT_BASE,
        "bot_internal_api_secret": bot_state.secret,
    }
    values.update(overrides)
    return WebSettings(**values)


def bot_plan(
    plan: str = "free",
    *,
    tiers_enabled: bool = True,
    purchaser: str | None = None,
    subscription_id: str = "sub_unknown",
    customer: str = "cus_unknown",
    count: int | None = None,
    basis: str = "subscription",
) -> dict[str, Any]:
    """The bot's plan answer, Stufe 6b shape."""
    subscriptions = []
    if purchaser is not None:
        subscriptions.append(
            {
                "subscription_id": subscription_id,
                "customer_id": customer,
                "purchaser_user_id": purchaser,
                "status": "active",
                "grants_access": True,
                "plan": plan,
            }
        )
    return {
        "tier": "free" if plan == "free" else "pro",
        "plan": plan,
        "tiers_enabled": tiers_enabled,
        "basis": basis,
        "standing": "no_subscription" if plan == "free" else "active",
        "access_until": None if plan == "free" else 1_900_000_000,
        "paid_through": None if plan == "free" else 1_900_000_000,
        "in_force_subscription_count": len(subscriptions) if count is None else count,
        "subscriptions": subscriptions,
    }


class Stack:
    """The application and its stand-ins, with one browser per signed-in user."""

    def __init__(
        self,
        app: Any,
        discord_state: FakeDiscordState,
        stripe: FakeStripeState,
        bot: FakeBotBillingState,
    ) -> None:
        self.app = app
        self.discord_state = discord_state
        self.stripe = stripe
        self.bot = bot
        self._browsers: list[httpx.AsyncClient] = []

    async def browser(self, user_id: str) -> httpx.AsyncClient:
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="https://testserver"
        )
        self._browsers.append(client)
        await login(client, self.discord_state, user_id)
        return client

    async def close(self) -> None:
        for client in self._browsers:
            await client.aclose()

    def subscribe(
        self, plan_price: str, *, purchaser: str = "5000", guild: str = "1000", **overrides: Any
    ) -> FakeSubscription:
        """A paid subscription in Stripe, and the bot's matching view of it."""
        subscription = self.stripe.add_subscription(
            guild_id=guild,
            purchaser_user_id=purchaser,
            now=int(time.time()) - 3600,
            price_id=plan_price,
            **overrides,
        )
        plan = "pro_plus" if plan_price in {PLUS_MONTH, PLUS_YEAR} else "pro"
        self.bot.plans[guild] = bot_plan(
            plan,
            purchaser=purchaser,
            subscription_id=subscription.id,
            customer=subscription.customer,
        )
        self.bot.plans[guild]["paid_through"] = subscription.current_period_end
        return subscription


StackFactory = Callable[..., Awaitable[Stack]]


@pytest.fixture
def discord_with_two_admins(discord_state: FakeDiscordState) -> FakeDiscordState:
    discord_state.users[OTHER_ADMIN] = FakeUser(
        id=OTHER_ADMIN,
        username="secondadmin",
        global_name=None,
        avatar=None,
        guild_permissions={"1000": PERMISSION_MANAGE_GUILD},
    )
    return discord_state


@pytest.fixture
async def make_stack(
    discord_with_two_admins: FakeDiscordState,
) -> AsyncIterator[StackFactory]:
    stacks: list[tuple[Stack, Any]] = []

    @asynccontextmanager
    async def running(settings: WebSettings, stripe: FakeStripeState, bot: FakeBotBillingState):
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_fake_discord(discord_with_two_admins)),
                base_url="https://discord.test",
            ) as discord_http,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_fake_stripe(stripe)),
                base_url=FAKE_STRIPE_BASE,
            ) as stripe_http,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_fake_bot_billing(bot)),
                base_url=FAKE_BOT_BASE,
            ) as bot_http,
        ):
            app = build_app(settings, discord_http, stripe_http, bot_http)
            async with app.router.lifespan_context(app):
                yield app

    async def make(
        *,
        founder: bool = False,
        prepare: Callable[[FakeStripeState], None] | None = None,
        **overrides: Any,
    ) -> Stack:
        stripe = FakeStripeState()
        stock_prices(stripe, founder=founder)
        if prepare is not None:
            prepare(stripe)
        bot = FakeBotBillingState()
        settings = settings_for(discord_with_two_admins, stripe, bot, **overrides)
        context = running(settings, stripe, bot)
        app = await context.__aenter__()
        stack = Stack(app, discord_with_two_admins, stripe, bot)
        stacks.append((stack, context))
        return stack

    yield make
    for stack, context in reversed(stacks):
        await stack.close()
        await context.__aexit__(None, None, None)


async def post_json(client: httpx.AsyncClient, path: str, body: object, **headers: str):
    return await client.post(
        path,
        content=json.dumps(body) if not isinstance(body, bytes) else body,
        headers={"Content-Type": "application/json", "Origin": FRONTEND_BASE, **headers},
    )


async def change(client: httpx.AsyncClient, path: str, body: object = None, **headers: str):
    """A plan change as the page sends it: JSON, the request header, its origin."""
    return await post_json(
        client,
        path,
        {"guild_id": "1000"} if body is None else body,
        **{"X-Lyvure-Request": "setup", **headers},
    )


def stripe_writes(stripe: FakeStripeState) -> list[str]:
    return [entry for entry in stripe.request_log if entry.startswith("POST")]


# --- the checkout body ------------------------------------------------------------


class TestTheCheckoutBody:
    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ({"guild_id": "1000"}, ("pro", "month", False)),
            ({"guild_id": "1000", "plan": "pro", "interval": "year"}, ("pro", "year", False)),
            (
                {
                    "guild_id": "1000",
                    "plan": "pro_plus",
                    "interval": "month",
                    "confirm_concurrent": True,
                },
                ("pro_plus", "month", True),
            ),
        ],
    )
    def test_the_fixed_shapes_are_read(self, body, expected) -> None:
        parsed = parse_checkout_request(body)
        assert parsed is not None
        assert (parsed.plan, parsed.interval, parsed.confirm_concurrent) == expected

    @pytest.mark.parametrize(
        "body",
        [
            {"guild_id": "1000", "price_id": PLUS_MONTH},
            {"guild_id": "1000", "plan": "pro"},
            {"guild_id": "1000", "interval": "year"},
            {"guild_id": "1000", "plan": "PRO", "interval": "month"},
            {"guild_id": "1000", "plan": "pro ", "interval": "month"},
            {"guild_id": "1000", "plan": "free", "interval": "month"},
            {"guild_id": "1000", "plan": "enterprise", "interval": "month"},
            {"guild_id": "1000", "plan": "pro", "interval": "week"},
            {"guild_id": "1000", "plan": "pro", "interval": "Month"},
            {"guild_id": "1000", "plan": "prо", "interval": "month"},  # Cyrillic о
            {"guild_id": "1000", "plan": ["pro"], "interval": "month"},
            {"guild_id": "1000", "plan": None, "interval": None},
            {"guild_id": "1000", "plan": "pro", "interval": "month", "confirm_concurrent": 1},
            {"guild_id": "1000", "plan": "pro", "interval": "month", "confirm_concurrent": "yes"},
            {"guild_id": 1000},
            {"guild_id": "01000"},
            {},
        ],
    )
    def test_anything_else_is_refused(self, body) -> None:
        assert parse_checkout_request(body) is None


# --- buying -----------------------------------------------------------------------


class TestBuyingAPlanAndAnInterval:
    @pytest.mark.parametrize(
        ("plan", "interval", "price"),
        [
            ("pro", "month", PRO_MONTH),
            ("pro", "year", PRO_YEAR),
            ("pro_plus", "month", PLUS_MONTH),
            ("pro_plus", "year", PLUS_YEAR),
        ],
    )
    async def test_the_server_maps_plan_and_interval_to_the_configured_price(
        self, make_stack, plan: str, interval: str, price: str
    ) -> None:
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        response = await post_json(
            admin, CHECKOUT, {"guild_id": "1000", "plan": plan, "interval": interval}
        )
        assert response.status_code == 200
        assert stack.stripe.received_forms[-1]["line_items[0][price]"] == price
        assert len(stack.stripe.checkout_sessions) == 1

    async def test_the_phase_4c_body_still_buys_pro_monthly(self, make_stack):
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        response = await post_json(admin, CHECKOUT, {"guild_id": "1000"})
        assert response.status_code == 200
        assert stack.stripe.received_forms[-1]["line_items[0][price]"] == PRO_MONTH

    async def test_a_price_id_in_the_body_is_refused_before_stripe(self, make_stack):
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        response = await post_json(
            admin, CHECKOUT, {"guild_id": "1000", "price_id": "price_attackerCheap"}
        )
        assert response.status_code == 400
        assert stack.stripe.checkout_sessions == {}

    async def test_pro_plus_is_not_sold_while_three_plans_are_off(self, make_stack):
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan(tiers_enabled=False)
        admin = await stack.browser("5000")
        response = await post_json(
            admin, CHECKOUT, {"guild_id": "1000", "plan": "pro_plus", "interval": "month"}
        )
        assert response.status_code == 409
        assert response.json() == {"error": "plan_not_offered"}
        assert stack.stripe.checkout_sessions == {}

    async def test_an_older_bot_that_does_not_say_never_gets_pro_plus_sold(self, make_stack):
        stack = await make_stack()
        plan = bot_plan()
        del plan["plan"], plan["tiers_enabled"]
        stack.bot.plans["1000"] = plan
        admin = await stack.browser("5000")
        response = await post_json(
            admin, CHECKOUT, {"guild_id": "1000", "plan": "pro_plus", "interval": "year"}
        )
        assert response.json() == {"error": "plan_not_offered"}

    async def test_the_expiry_is_fixed_for_a_window_so_a_double_click_is_one_session(
        self, make_stack
    ):
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        body = {"guild_id": "1000", "plan": "pro", "interval": "year"}
        first = await post_json(admin, CHECKOUT, body)
        second = await post_json(admin, CHECKOUT, body)
        assert first.json()["url"] == second.json()["url"]
        assert len(stack.stripe.checkout_sessions) == 1
        expires = int(stack.stripe.received_forms[-1]["expires_at"])
        now = time.time()
        assert 30 * 60 < expires - now <= 30 * 60 + CHECKOUT_IDEMPOTENCY_WINDOW_SECONDS

    @pytest.mark.parametrize("minutes", [30, 1430])
    def test_the_expiry_stays_inside_stripes_bounds(self, minutes: int) -> None:
        for offset in (0.0, 1.0, CHECKOUT_IDEMPOTENCY_WINDOW_SECONDS - 0.001):
            now = 1_800_000_000 + offset
            ahead = checkout_expires_at(now=now, session_minutes=minutes) - now
            assert 30 * 60 <= ahead <= 24 * 3600

    async def test_nothing_is_sold_while_the_prices_cannot_be_read(self, make_stack):
        stack = await make_stack(
            stripe_price_cache_ttl_seconds=10.0, stripe_price_max_age_seconds=10.0
        )
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        stack.stripe.fail_price_status = 500
        price_book = stack.app.state.context.price_book
        price_book._fetched_at -= 3600  # the last good read is an hour old
        response = await post_json(admin, CHECKOUT, {"guild_id": "1000"})
        assert response.status_code == 503
        assert response.json() == {"error": "prices_unavailable"}
        assert stack.stripe.checkout_sessions == {}

    async def test_a_stripe_refusal_reaches_the_browser_as_a_fixed_code_only(
        self, make_stack, caplog
    ):
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        stack.stripe.fail_checkout_status = 400
        with caplog.at_level(logging.INFO):
            response = await post_json(admin, CHECKOUT, {"guild_id": "1000"})
        assert response.json() == {"error": "payment_provider_error"}
        assert "stand-in" not in response.text


# --- two admins -------------------------------------------------------------------


class TestTwoAdminsPayingAtOnce:
    async def test_parallel_administrators_share_one_checkout(self, make_stack) -> None:
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        browsers = [await stack.browser(actor) for actor in ("5000", OTHER_ADMIN)]
        results = await asyncio.gather(
            *(post_json(browser, CHECKOUT, {"guild_id": "1000"}) for browser in browsers)
        )
        assert sorted(r.status_code for r in results) == [200, 409]
        winner = next(i for i, result in enumerate(results) if result.status_code == 200)
        for override in (False, True):
            held = await post_json(
                browsers[1 - winner],
                CHECKOUT,
                {"guild_id": "1000", "confirm_concurrent": override},
            )
            assert held.status_code == 409
            assert held.json()["error"] == "checkout_in_progress"
            assert 1 <= held.json()["minutes"] <= 40
        again = await post_json(browsers[winner], CHECKOUT, {"guild_id": "1000"})
        assert again.json() == results[winner].json()
        assert len(stack.stripe.checkout_sessions) == 1

    async def test_same_offer_retains_expiry_and_key_across_clock_windows(self, make_stack) -> None:
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        start = time.time()
        first = await post_json(admin, CHECKOUT, {"guild_id": "1000"})
        with patch("lyvure_web.routes.billing.time.time", return_value=start + 660):
            again = await post_json(admin, CHECKOUT, {"guild_id": "1000"})
            changed = await post_json(
                admin, CHECKOUT, {"guild_id": "1000", "plan": "pro", "interval": "year"}
            )
        assert first.status_code == again.status_code == 200
        assert first.json() == again.json()
        assert changed.status_code == 409
        assert len(stack.stripe.checkout_sessions) == 1
        expires = int(stack.stripe.received_forms[-1]["expires_at"])
        with patch("lyvure_web.routes.billing.time.time", return_value=expires):
            replaced = await post_json(
                admin, CHECKOUT, {"guild_id": "1000", "plan": "pro", "interval": "year"}
            )
        assert replaced.status_code == 200
        assert len(stack.stripe.checkout_sessions) == 2

    async def test_uncertain_provider_result_is_bounded_by_expiry(self, make_stack) -> None:
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        first = await stack.browser("5000")
        second = await stack.browser(OTHER_ADMIN)
        stack.stripe.fail_checkout_status = 500
        failed = await post_json(first, CHECKOUT, {"guild_id": "1000"})
        assert failed.status_code == 503
        stack.stripe.fail_checkout_status = None
        assert (await post_json(second, CHECKOUT, {"guild_id": "1000"})).status_code == 409
        with patch("lyvure_web.routes.billing.time.time", return_value=time.time() + 3600):
            assert (await post_json(second, CHECKOUT, {"guild_id": "1000"})).status_code == 200


# --- the plan page ----------------------------------------------------------------


class TestThePlanPage:
    async def test_a_free_server_sees_every_offer_with_amounts_and_may_buy(self, make_stack):
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        stack.bot.usage["1000"] = {"month_used": 3, "month_limit": 50, "resets_at": 1_900_000_000}
        admin = await stack.browser("5000")
        page = (await admin.get(PLAN_PAGE)).json()
        assert page["plan"]["plan"] == "free"
        assert page["usage"] == {"month_used": 3, "month_limit": 50, "resets_at": 1_900_000_000}
        assert [(o["plan"], o["interval"]) for o in page["offers"]] == [
            ("pro", "month"),
            ("pro", "year"),
            ("pro_plus", "month"),
            ("pro_plus", "year"),
        ]
        assert page["offers"][0]["amounts"] == {"eur": 500, "usd": 600}
        assert "founder" not in json.dumps(page)
        assert page["own_subscription"] is None
        assert page["actions"] == {
            "buy": True,
            "upgrade": False,
            "downgrade": False,
            "cancel_downgrade": False,
            "cancel": False,
        }
        # Never a price ID, a customer or a purchaser in what the browser gets.
        assert "price_" not in json.dumps(page)
        assert "cus_" not in json.dumps(page)

    async def test_free_with_receipts_offers_no_cancellation(self, make_stack) -> None:
        stack = await make_stack()
        plan = bot_plan("free", purchaser="5000", count=0)
        plan["subscriptions"][0].update(status="canceled", grants_access=False, plan="pro")
        stack.bot.plans["1000"] = plan
        page = (await (await stack.browser("5000")).get(PLAN_PAGE)).json()
        assert page["plan"]["is_billing_owner"]
        assert not page["actions"]["cancel"]

    async def test_pro_plus_is_not_offered_while_three_plans_are_off(self, make_stack):
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan(tiers_enabled=False)
        admin = await stack.browser("5000")
        page = (await admin.get(PLAN_PAGE)).json()
        assert {offer["plan"] for offer in page["offers"]} == {"pro"}

    async def test_without_readable_prices_the_page_names_plans_and_sells_nothing(self, make_stack):
        stack = await make_stack(prepare=lambda s: setattr(s, "fail_price_status", 500))
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        page = (await admin.get(PLAN_PAGE)).json()
        assert page["offers"] is None
        assert page["actions"]["buy"] is False

    async def test_the_payer_sees_their_subscription_another_admin_does_not(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_YEAR)
        payer = await stack.browser("5000")
        other = await stack.browser(OTHER_ADMIN)

        mine = (await payer.get(PLAN_PAGE)).json()
        assert mine["own_subscription"]["plan"] == "pro"
        assert mine["own_subscription"]["interval"] == "year"
        assert mine["own_subscription"]["pending_change"] is None
        assert mine["actions"]["upgrade"] is True
        assert mine["actions"]["cancel"] is True
        assert mine["actions"]["buy"] is False

        theirs = (await other.get(PLAN_PAGE)).json()
        assert theirs["own_subscription"] is None
        assert theirs["actions"] == {
            "buy": False,
            "upgrade": False,
            "downgrade": False,
            "cancel_downgrade": False,
            "cancel": False,
        }

    async def test_a_member_without_the_right_gets_nothing(self, make_stack):
        stack = await make_stack()
        member = await stack.browser("6000")
        response = await member.get(PLAN_PAGE)
        assert response.status_code == 403
        assert response.json() == {"error": "guild_not_manageable"}

    @pytest.mark.parametrize(
        "path",
        [
            "/api/billing/guilds/01000/plan",
            "/api/billing/guilds/abc/plan",
            "/api/billing/guilds/%D9%A1%D9%A0%D9%A0%D9%A0/plan",
            "/api/billing/guilds/1000/plan?plan=pro_plus",
        ],
    )
    async def test_a_malformed_request_is_refused(self, make_stack, path):
        stack = await make_stack()
        admin = await stack.browser("5000")
        assert (await admin.get(path)).status_code == 400

    async def test_the_plan_page_requires_the_bots_manager_check(self, make_stack):
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        stack.bot.without_stufe_6b_routes = True
        admin = await stack.browser("5000")
        assert (await admin.get(PLAN_PAGE)).status_code == 503


# --- the founder price ------------------------------------------------------------


def iso(moment: datetime) -> str:
    return moment.isoformat()


class TestTheFounderPrice:
    async def test_inside_the_window_pro_is_sold_at_the_founder_price(self, make_stack):
        until = datetime.now(UTC) + timedelta(days=10)
        stack = await make_stack(
            founder=True, stripe_founder_prices=FOUNDER, founder_until=iso(until)
        )
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        page = (await admin.get(PLAN_PAGE)).json()
        founder = {(o["plan"], o["interval"]): o.get("founder", False) for o in page["offers"]}
        assert founder == {
            ("pro", "month"): True,
            ("pro", "year"): True,
            ("pro_plus", "month"): False,
            ("pro_plus", "year"): False,
        }
        assert page["founder_until"] == int(until.timestamp())
        await post_json(admin, CHECKOUT, {"guild_id": "1000", "plan": "pro", "interval": "year"})
        assert stack.stripe.received_forms[-1]["line_items[0][price]"] == FOUNDER_YEAR
        expiry = int(stack.stripe.received_forms[-1]["expires_at"])
        with patch("lyvure_web.routes.billing.time.time", return_value=expiry):
            next_checkout = await post_json(
                admin, CHECKOUT, {"guild_id": "1000", "plan": "pro_plus", "interval": "year"}
            )
        assert next_checkout.status_code == 200
        assert stack.stripe.received_forms[-1]["line_items[0][price]"] == PLUS_YEAR

    async def test_after_the_window_the_founder_price_appears_nowhere(self, make_stack):
        until = datetime.now(UTC) - timedelta(seconds=1)
        stack = await make_stack(
            founder=True, stripe_founder_prices=FOUNDER, founder_until=iso(until)
        )
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        response = await admin.get(PLAN_PAGE)
        assert "founder" not in response.text
        await post_json(admin, CHECKOUT, {"guild_id": "1000", "plan": "pro", "interval": "month"})
        assert stack.stripe.received_forms[-1]["line_items[0][price]"] == PRO_MONTH

    async def test_without_the_settings_there_is_no_founder_anything(self, make_stack):
        stack = await make_stack()
        stack.bot.plans["1000"] = bot_plan()
        admin = await stack.browser("5000")
        assert "founder" not in (await admin.get(PLAN_PAGE)).text

    async def test_a_founder_subscription_is_pro_inside_and_after_the_window(self, make_stack):
        until = datetime.now(UTC) - timedelta(days=1)
        stack = await make_stack(
            founder=True, stripe_founder_prices=FOUNDER, founder_until=iso(until)
        )
        subscription = stack.subscribe(FOUNDER_MONTH)
        snapshot = await stack.app.state.context.stripe.retrieve_subscription(subscription.id)
        assert snapshot.plan == "pro"
        assert snapshot.internal_api_payload()["on_pro_price"] is True
        assert "plan" not in snapshot.internal_api_payload()


# --- upgrading --------------------------------------------------------------------


class TestUpgrading:
    async def test_the_payer_moves_pro_to_pro_plus_now_with_proration(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PRO_MONTH)
        payer = await stack.browser("5000")
        response = await change(payer, UPGRADE)
        assert response.status_code == 200
        assert response.json() == {"status": "upgrade_requested"}
        form = stack.stripe.received_forms[-1]
        assert form == {
            "items[0][id]": subscription.item_id,
            "items[0][price]": PLUS_MONTH,
            "items[0][quantity]": "1",
            "proration_behavior": "always_invoice",
            "payment_behavior": "pending_if_incomplete",
            "expand[]": "latest_invoice",
        }
        assert subscription.price_id == PLUS_MONTH
        [update] = stack.bot.applied_snapshots
        assert update["snapshot"]["plan"] == "pro_plus"
        assert update["event_id"] is None

    async def test_accepted_payment_with_deferred_sync_never_repeats_the_write(
        self, make_stack
    ) -> None:
        from lyvure_web.bot_billing import BotBillingError

        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        payer = await stack.browser("5000")
        with patch(
            "lyvure_web.routes.plans.sync_subscription", side_effect=BotBillingError("busy")
        ):
            result = await change(payer, UPGRADE)
        assert result.status_code == 202
        assert result.json() == {"status": "upgrade_sync_pending"}
        assert len(stripe_writes(stack.stripe)) == 1

    async def test_required_authentication_is_pending_without_a_fallback_charge(self, make_stack):
        stack = await make_stack()
        sub = stack.subscribe(PRO_MONTH)
        stack.stripe.upgrade_requires_action = True
        result = await change(await stack.browser("5000"), UPGRADE)
        assert result.status_code == 409
        assert result.json() == {"error": "upgrade_payment_pending"}
        assert sub.price_id == PRO_MONTH
        assert len(stripe_writes(stack.stripe)) == 1
        assert not stack.bot.applied_snapshots

    async def test_provider_payment_required_is_a_decline(self, make_stack) -> None:
        stack = await make_stack()
        subscription = stack.subscribe(PRO_MONTH)
        stack.stripe.fail_update_status = 402
        result = await change(await stack.browser("5000"), UPGRADE)
        assert result.status_code == 402
        assert result.json() == {"error": "upgrade_payment_failed"}
        assert subscription.price_id == PRO_MONTH
        assert not stack.bot.applied_snapshots

    async def test_a_yearly_subscription_stays_yearly(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PRO_YEAR)
        payer = await stack.browser("5000")
        assert (await change(payer, UPGRADE)).status_code == 200
        assert subscription.price_id == PLUS_YEAR

    async def test_a_declined_card_leaves_the_plan_where_it_was(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PRO_MONTH)
        stack.stripe.decline_upgrade_payment = True
        payer = await stack.browser("5000")
        response = await change(payer, UPGRADE)
        assert response.status_code == 409
        assert response.json() == {"error": "upgrade_payment_pending"}
        snapshot = await stack.app.state.context.stripe.retrieve_subscription(subscription.id)
        assert snapshot.plan == "pro"
        page = (await payer.get(PLAN_PAGE)).json()
        assert page["own_subscription"]["upgrade_payment_pending"] is True
        assert page["actions"]["upgrade"] is False

    @pytest.mark.parametrize("kind", ["customer", "period", "tier", "invoice"])
    async def test_unsettled_or_mismatched_change_is_not_repeated(self, make_stack, kind):
        stack = await make_stack()
        sub = stack.subscribe(PRO_MONTH)
        sub.latest_invoice_billing_reason = "subscription_update"
        if kind == "customer":
            sub.customer = "cus_other"
        elif kind == "period":
            sub.current_period_end += 3600
        elif kind == "tier":
            sub.price_id = PLUS_MONTH
        else:
            sub.latest_invoice_status = "open"
        payer = await stack.browser("5000")
        page = (await payer.get(PLAN_PAGE)).json()
        assert not page["actions"]["upgrade"] and not page["actions"]["downgrade"]
        response = await change(payer, DOWNGRADE if kind == "tier" else UPGRADE)
        if kind == "invoice":
            assert page["own_subscription"]["upgrade_payment_pending"]
            assert response.json()["error"] == "upgrade_payment_pending"
        assert response.status_code in {403, 409}
        assert stripe_writes(stack.stripe) == []

    async def test_pending_upgrade_blocks_another_attempt(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PRO_MONTH)
        stack.stripe.decline_upgrade_payment = True
        payer = await stack.browser("5000")
        assert (await change(payer, UPGRADE)).status_code == 409
        stack.stripe.decline_upgrade_payment = False
        response = await change(payer, UPGRADE)
        assert response.status_code == 409
        assert subscription.price_id == PRO_MONTH
        assert subscription.pending_update is not None

    async def test_an_expired_pending_upgrade_can_be_tried_again(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PRO_MONTH)
        stack.stripe.decline_upgrade_payment = True
        payer = await stack.browser("5000")
        assert (await change(payer, UPGRADE)).status_code == 409
        subscription.expire_pending_update()
        stack.stripe.decline_upgrade_payment = False
        page = (await payer.get(PLAN_PAGE)).json()
        assert page["own_subscription"]["upgrade_payment_pending"] is False
        assert page["actions"]["upgrade"] is True
        assert (await change(payer, UPGRADE)).status_code == 200
        assert subscription.price_id == PLUS_MONTH

    async def test_an_upgraded_subscription_can_be_downgraded_before_it_renews(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PRO_MONTH)
        payer = await stack.browser("5000")
        assert (await change(payer, UPGRADE)).status_code == 200
        # The upgrade billed its own invoice; the webhook brings Pro Plus to the bot.
        stack.bot.plans["1000"] = bot_plan(
            "pro_plus",
            purchaser="5000",
            subscription_id=subscription.id,
            customer=subscription.customer,
        )
        stack.bot.plans["1000"]["paid_through"] = subscription.current_period_end
        page = (await payer.get(PLAN_PAGE)).json()
        assert page["actions"]["downgrade"] is True
        response = await change(payer, DOWNGRADE)
        assert response.status_code == 200, response.text

    async def test_another_admin_cannot_upgrade_someone_elses_subscription(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        other = await stack.browser(OTHER_ADMIN)
        response = await change(other, UPGRADE)
        assert response.status_code == 403
        assert response.json() == {"error": "not_billing_owner"}
        assert stripe_writes(stack.stripe) == []

    async def test_a_payer_who_lost_manage_server_cannot_change_the_plan(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH, purchaser="6000")
        member = await stack.browser("6000")
        response = await change(member, UPGRADE)
        assert response.status_code == 403
        assert response.json() == {"error": "guild_not_manageable"}
        assert stripe_writes(stack.stripe) == []

    async def test_the_bots_own_check_can_still_say_no(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        stack.bot.authorize_refusals.add(("1000", "5000"))
        payer = await stack.browser("5000")
        response = await change(payer, UPGRADE)
        assert response.status_code == 403
        assert stripe_writes(stack.stripe) == []

    async def test_a_bot_without_the_check_refuses_every_change(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        stack.bot.without_stufe_6b_routes = True
        payer = await stack.browser("5000")
        response = await change(payer, UPGRADE)
        assert response.status_code == 503
        assert stripe_writes(stack.stripe) == []

    async def test_no_upgrade_while_three_plans_are_off(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        stack.bot.plans["1000"]["tiers_enabled"] = False
        payer = await stack.browser("5000")
        response = await change(payer, UPGRADE)
        assert response.json() == {"error": "plan_not_offered"}
        assert stripe_writes(stack.stripe) == []

    async def test_pro_plus_is_already_pro_plus(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PLUS_MONTH)
        payer = await stack.browser("5000")
        assert (await change(payer, UPGRADE)).json() == {"error": "already_on_plan"}

    @pytest.mark.parametrize(
        "overrides",
        [
            {"cancel_at_period_end": True},
            {"status": "past_due"},
            {"latest_invoice_status": "open"},
            {"pause_collection": {"behavior": "void"}},
        ],
    )
    async def test_a_subscription_that_is_ending_or_unpaid_does_not_change(
        self, make_stack, overrides
    ):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH, **overrides)
        payer = await stack.browser("5000")
        response = await change(payer, UPGRADE)
        assert response.status_code == 409
        assert response.json() == {"error": "plan_change_conflict"}
        assert stripe_writes(stack.stripe) == []

    async def test_two_subscriptions_in_force_change_nothing(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        stack.bot.plans["1000"]["in_force_subscription_count"] = 2
        payer = await stack.browser("5000")
        assert (await change(payer, UPGRADE)).json() == {"error": "plan_change_conflict"}

    async def test_stripes_word_wins_over_the_bots_copy_about_whose_it_is(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PRO_MONTH)
        subscription.metadata["aura_discord_user_id"] = "9999"
        payer = await stack.browser("5000")
        response = await change(payer, UPGRADE)
        assert response.json() == {"error": "not_billing_owner"}
        assert stripe_writes(stack.stripe) == []

    async def test_a_subscription_of_another_server_is_not_changed_through_this_one(
        self, make_stack
    ):
        stack = await make_stack()
        subscription = stack.subscribe(PRO_MONTH)
        subscription.metadata["aura_guild_id"] = "3000"
        payer = await stack.browser("5000")
        assert (await change(payer, UPGRADE)).json() == {"error": "not_billing_owner"}

    @pytest.mark.parametrize(
        "body",
        [
            {"guild_id": "1000", "price_id": PLUS_MONTH},
            {"guild_id": "1000", "plan": "pro_plus"},
            {"guild_id": "01000"},
            {"guild_id": 1000},
            [],
        ],
    )
    async def test_the_body_is_exactly_one_guild(self, make_stack, body):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        payer = await stack.browser("5000")
        assert (await change(payer, UPGRADE, body)).status_code == 400
        assert stripe_writes(stack.stripe) == []

    async def test_a_cross_site_request_is_refused(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        payer = await stack.browser("5000")
        without_header = await post_json(payer, UPGRADE, {"guild_id": "1000"})
        assert without_header.status_code == 403
        foreign = await change(payer, UPGRADE, Origin="https://evil.example")
        assert foreign.status_code == 403
        form = await payer.post(
            UPGRADE,
            data={"guild_id": "1000"},
            headers={"Origin": FRONTEND_BASE, "X-Lyvure-Request": "setup"},
        )
        assert form.status_code == 415
        assert stripe_writes(stack.stripe) == []

    async def test_without_a_session_nothing_happens(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        anonymous = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=stack.app), base_url="https://testserver"
        )
        async with anonymous:
            assert (await change(anonymous, UPGRADE)).status_code == 401

    async def test_a_quick_back_and_forth_is_limited(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        stack.bot.plans["1000"]["tiers_enabled"] = False  # refused late, after the limiter
        payer = await stack.browser("5000")
        statuses = [(await change(payer, UPGRADE)).status_code for _ in range(6)]
        assert statuses[:4] == [409] * 4
        assert statuses[4] == 429

    async def test_a_stripe_failure_answers_a_fixed_code_without_stripes_text(
        self, make_stack, caplog
    ):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        stack.stripe.fail_update_status = 400
        payer = await stack.browser("5000")
        with caplog.at_level(logging.INFO):
            response = await change(payer, UPGRADE)
        assert response.status_code == 502
        assert response.json() == {"error": "payment_provider_error"}
        assert "5000" not in "\n".join(
            r.getMessage() for r in caplog.records if r.name == "lyvure_web.routes.plans"
        )


# --- downgrading ------------------------------------------------------------------


class TestDowngrading:
    async def test_pro_plus_becomes_pro_at_the_period_end_through_a_schedule(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PLUS_YEAR)
        payer = await stack.browser("5000")
        response = await change(payer, DOWNGRADE)
        assert response.status_code == 200
        assert response.json() == {
            "status": "downgrade_planned",
            "at": subscription.current_period_end,
        }
        # Nothing changed now: still Pro Plus until the period ends.
        assert subscription.price_id == PLUS_YEAR
        form = stack.stripe.received_forms[-1]
        assert form["phases[0][items][0][price]"] == PLUS_YEAR
        assert form["phases[0][end_date]"] == str(subscription.current_period_end)
        assert form["phases[1][items][0][price]"] == PRO_YEAR
        assert form["phases[1][duration][interval]"] == "year"
        assert form["proration_behavior"] == "none"
        assert form["end_behavior"] == "release"
        for index in (0, 1):
            assert form[f"phases[{index}][metadata][aura_guild_id]"] == "1000"
            assert form[f"phases[{index}][metadata][aura_discord_user_id]"] == "5000"

        page = (await payer.get(PLAN_PAGE)).json()
        assert page["own_subscription"]["pending_change"] == {
            "plan": "pro",
            "at": subscription.current_period_end,
        }
        assert page["actions"]["downgrade"] is False
        assert page["actions"]["cancel_downgrade"] is True

        stack.stripe.advance_to_next_phase(subscription.id)
        snapshot = await stack.app.state.context.stripe.retrieve_subscription(subscription.id)
        assert snapshot.plan == "pro"
        assert snapshot.interval == "year"

    async def test_a_second_click_plans_nothing_twice(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PLUS_MONTH)
        payer = await stack.browser("5000")
        await change(payer, DOWNGRADE)
        writes = len(stripe_writes(stack.stripe))
        again = await change(payer, DOWNGRADE)
        assert again.json() == {
            "status": "downgrade_planned",
            "at": subscription.current_period_end,
        }
        assert len(stripe_writes(stack.stripe)) == writes
        assert len(stack.stripe.schedules) == 1

    async def test_taking_it_back_keeps_pro_plus(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PLUS_MONTH)
        payer = await stack.browser("5000")
        await change(payer, DOWNGRADE)
        response = await change(payer, CANCEL_DOWNGRADE)
        assert response.json() == {"status": "downgrade_cancelled"}
        assert subscription.schedule is None
        stack.stripe.advance_to_next_phase(subscription.id)
        assert subscription.price_id == PLUS_MONTH

    async def test_downgrade_take_back_downgrade_within_minutes_works(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PLUS_MONTH)
        payer = await stack.browser("5000")
        assert (await change(payer, DOWNGRADE)).status_code == 200
        assert (await change(payer, CANCEL_DOWNGRADE)).status_code == 200
        again = await change(payer, DOWNGRADE)
        assert again.status_code == 200, again.text
        assert subscription.schedule is not None
        live = stack.stripe.schedules[subscription.schedule]
        assert live["status"] == "active"
        assert live["phases"][1]["items"][0]["price"] == PRO_MONTH

    async def test_a_failed_second_step_is_completed_by_the_next_click(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PLUS_MONTH)
        payer = await stack.browser("5000")
        stack.stripe.fail_schedule_update_status = 500
        failed = await change(payer, DOWNGRADE)
        assert failed.status_code == 503
        assert subscription.schedule is not None  # the half state
        page = (await payer.get(PLAN_PAGE)).json()
        assert page["own_subscription"]["pending_change"] is None
        stack.stripe.fail_schedule_update_status = None
        done = await change(payer, DOWNGRADE)
        assert done.status_code == 200
        assert len(stack.stripe.schedules) == 1

    @pytest.mark.parametrize("price", [PLUS_MONTH, PLUS_YEAR])
    async def test_interrupted_switch_can_be_retried_or_released(
        self, make_stack: StackFactory, price: str
    ) -> None:
        stack = await make_stack()
        sub = stack.subscribe(price)
        payer = await stack.browser("5000")
        stack.stripe.fail_schedule_update_status = 500
        assert (await change(payer, DOWNGRADE)).status_code == 503
        page = (await payer.get(PLAN_PAGE)).json()
        assert page["own_subscription"]["pending_change"] is None
        assert page["actions"]["downgrade"]
        assert page["actions"]["cancel_downgrade"]
        assert (await change(payer, CANCEL_DOWNGRADE)).status_code == 200
        assert sub.schedule is None and sub.price_id == price
        page = (await payer.get(PLAN_PAGE)).json()
        assert page["actions"]["downgrade"]
        assert not page["actions"]["cancel_downgrade"]
        assert (await change(payer, CANCEL_DOWNGRADE)).status_code == 409
        assert sub.price_id == price

    @pytest.mark.parametrize(
        "variant", ["empty", "over", "overlap", "quantity", "interval", "period", "ending"]
    )
    async def test_only_a_matching_period_and_price_can_be_confirmed(
        self, make_stack: StackFactory, variant: str
    ) -> None:
        stack = await make_stack()
        sub = stack.subscribe(PLUS_MONTH)
        payer = await stack.browser("5000")
        assert (await change(payer, DOWNGRADE)).status_code == 200
        assert sub.schedule is not None
        view = stack.stripe.schedules[sub.schedule]
        current, future = view["phases"]
        if variant == "empty":
            view["phases"] = []
        elif variant == "over":
            current["end_date"] = int(time.time()) - 1
            view["phases"] = [current]
        elif variant == "overlap":
            view["phases"] = [current, current]
        elif variant == "quantity":
            future["items"][0]["quantity"] = 2
        elif variant == "interval":
            future["items"][0]["price"] = PRO_YEAR
        elif variant == "period":
            future["start_date"] += 1
        else:
            view["end_behavior"] = "cancel"
        events = stripe_writes(stack.stripe)
        page = (await payer.get(PLAN_PAGE)).json()
        assert not page["actions"]["downgrade"]
        assert not page["actions"]["cancel_downgrade"]
        assert (await change(payer, DOWNGRADE)).status_code == 409
        assert (await change(payer, CANCEL_DOWNGRADE)).status_code == 409
        assert sub.price_id == PLUS_MONTH
        assert stripe_writes(stack.stripe) == events

    async def test_a_schedule_lyvure_did_not_make_is_never_overwritten(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PLUS_MONTH)
        foreign_id = "sub_sched_foreign"
        stack.stripe.schedules[foreign_id] = {
            "id": foreign_id,
            "object": "subscription_schedule",
            "status": "active",
            "subscription": subscription.id,
            "end_behavior": "release",
            "phases": [
                {
                    "start_date": subscription.current_period_start,
                    "end_date": subscription.current_period_end,
                    "items": [{"price": PLUS_MONTH, "quantity": 1}],
                    "metadata": {},
                },
                {
                    "start_date": subscription.current_period_end,
                    "end_date": subscription.current_period_end + 86400 * 30,
                    "items": [{"price": "price_somethingElse", "quantity": 1}],
                    "metadata": {},
                },
            ],
        }
        subscription.schedule = foreign_id
        payer = await stack.browser("5000")
        page = (await payer.get(PLAN_PAGE)).json()
        assert not page["actions"]["downgrade"]
        assert not page["actions"]["cancel_downgrade"]
        assert (await change(payer, DOWNGRADE)).json() == {"error": "plan_change_conflict"}
        assert (await change(payer, CANCEL_DOWNGRADE)).json() == {"error": "no_planned_change"}
        assert stack.stripe.schedules[foreign_id]["status"] == "active"

    async def test_pro_cannot_go_down(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PRO_MONTH)
        payer = await stack.browser("5000")
        assert (await change(payer, DOWNGRADE)).json() == {"error": "already_on_plan"}

    async def test_taking_back_nothing_is_refused(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PLUS_MONTH)
        payer = await stack.browser("5000")
        assert (await change(payer, CANCEL_DOWNGRADE)).json() == {"error": "no_planned_change"}

    async def test_downgrading_is_allowed_while_three_plans_are_off(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PLUS_MONTH)
        stack.bot.plans["1000"]["tiers_enabled"] = False
        payer = await stack.browser("5000")
        assert (await change(payer, DOWNGRADE)).status_code == 200

    async def test_an_upgrade_is_refused_while_a_downgrade_is_planned(self, make_stack):
        stack = await make_stack()
        stack.subscribe(PLUS_MONTH)
        payer = await stack.browser("5000")
        await change(payer, DOWNGRADE)
        assert (await change(payer, UPGRADE)).json() == {"error": "already_on_plan"}


# --- the snapshot to the bot ------------------------------------------------------


class TestWhatTheBotIsSent:
    async def test_a_pro_plus_subscription_is_sent_with_its_plan(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PLUS_YEAR)
        snapshot = await stack.app.state.context.stripe.retrieve_subscription(subscription.id)
        payload = snapshot.internal_api_payload()
        assert payload["plan"] == "pro_plus"
        assert payload["on_pro_price"] is True

    async def test_a_pro_subscription_includes_payment_evidence(self, make_stack):
        stack = await make_stack()
        subscription = stack.subscribe(PRO_YEAR)
        snapshot = await stack.app.state.context.stripe.retrieve_subscription(subscription.id)
        assert set(snapshot.internal_api_payload()) == {
            "paid_invoice_id",
            "managed_payments",
            "subscription_id",
            "customer_id",
            "guild_id",
            "purchaser_user_id",
            "status",
            "cancel_at_period_end",
            "cancel_at",
            "collection_paused",
            "latest_invoice_status",
            "current_period_start",
            "current_period_end",
            "livemode",
            "on_pro_price",
        }

    @pytest.mark.parametrize(
        "items",
        [
            [(PRO_MONTH, 1), (PLUS_MONTH, 1)],  # two plans mixed
            [("price_notOurs", 1)],
            [(PLUS_MONTH, 0)],
        ],
    )
    async def test_anything_but_one_plans_prices_is_no_plan(self, make_stack, items):
        stack = await make_stack()
        subscription = stack.subscribe(PRO_MONTH)
        payload = subscription.to_object(expand_invoice=True)
        payload["items"]["data"] = [
            {
                "id": f"si_item{index}",
                "object": "subscription_item",
                "price": {"id": price, "object": "price"},
                "quantity": quantity,
                "current_period_start": subscription.current_period_start,
                "current_period_end": subscription.current_period_end,
            }
            for index, (price, quantity) in enumerate(items)
        ]
        from lyvure_web.stripe_api import parse_subscription

        snapshot = parse_subscription(payload, catalog=stack.app.state.context.stripe.catalog)
        assert snapshot.plan is None
        assert snapshot.internal_api_payload()["on_pro_price"] is False


async def test_two_upgrades_on_one_invoice_straddling_a_clock_boundary(make_stack: Any) -> None:
    """Only a new invoice can turn concurrent clicks into distinct attempts."""
    from contextvars import ContextVar
    from types import SimpleNamespace

    stack = await make_stack()
    original = stack.subscribe(PRO_MONTH)
    payer = await stack.browser("5000")
    client = stack.app.state.context.stripe
    send = client.change_subscription_price
    start = asyncio.Barrier(2)
    clock = ContextVar[float]("time")
    calls: list[str] = []

    async def paired(**kwargs: str) -> bool:
        calls.append(kwargs["idempotency_key"])
        await start.wait()
        return await send(**kwargs)

    async def click(now: float) -> httpx.Response:
        clock.set(now)
        return await change(payer, UPGRADE)

    with (
        patch("lyvure_web.routes.plans.time", SimpleNamespace(time=clock.get)),
        patch.object(client, "change_subscription_price", side_effect=paired),
    ):
        async with asyncio.timeout(10):
            results = await asyncio.gather(click(1799999999.95), click(1800000000.05))
    assert [result.status_code for result in results] == [200, 200]
    assert len(calls) == 2 and calls[0] == calls[1]
    assert len(stack.stripe.idempotency) == 1
    assert original.price_id == PLUS_MONTH


@pytest.mark.parametrize(
    ("price", "target", "expected"),
    [(PLUS_YEAR, "pro", 5000), (PRO_YEAR, "pro", 5000), (FOUNDER_YEAR, "pro", 3000)],
)
@pytest.mark.parametrize("open_window", [False, True])
async def test_existing_customer_sees_their_interval_and_actual_change_price(
    make_stack, price: str, target: str, expected: int, open_window: bool
) -> None:
    until = datetime.now(UTC) + timedelta(days=1 if open_window else -1)
    stack = await make_stack(founder=True, stripe_founder_prices=FOUNDER, founder_until=iso(until))
    stack.subscribe(price)
    payer = await stack.browser("5000")
    page = (await payer.get(PLAN_PAGE)).json()
    assert page["own_subscription"]["interval"] == "year"
    assert "founder_until" not in page
    assert {o["interval"] for o in page["offers"]} == {"year"}
    offers = {o["plan"]: o for o in page["offers"]}
    assert offers[target]["amounts"]["eur"] == expected
    assert offers["pro_plus"]["amounts"]["usd"] == 10_000
    assert offers["pro"].get("founder", False) is (price == FOUNDER_YEAR)
    assert "price_" not in json.dumps(page)


async def test_two_downgrades_share_the_confirmed_period(make_stack: StackFactory) -> None:
    """Let one request finish between the other's subscription and schedule reads."""
    from lyvure_web.stripe_schedules import ScheduleView

    stack = await make_stack()
    sub = stack.subscribe(PLUS_MONTH)
    payer = await stack.browser("5000")
    client = stack.app.state.context.stripe
    create = client.create_schedule_from_subscription
    first_ready, resume = asyncio.Event(), asyncio.Event()

    async def paired(**kwargs: str) -> ScheduleView:
        if not first_ready.is_set():
            first_ready.set()
            await resume.wait()
        return await create(**kwargs)

    with patch.object(client, "create_schedule_from_subscription", side_effect=paired):
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            delayed = group.create_task(change(payer, DOWNGRADE))
            await first_ready.wait()
            first = await change(payer, DOWNGRADE)
            resume.set()
    assert first.status_code == delayed.result().status_code == 200
    assert (
        first.json()
        == delayed.result().json()
        == {"status": "downgrade_planned", "at": sub.current_period_end}
    )
    assert len(stack.stripe.schedules) == 1
    assert len(stack.stripe.idempotency) == 2
    assert sub.price_id == PLUS_MONTH


@pytest.mark.parametrize(
    ("path", "read"),
    [
        (CHECKOUT, "price_book.current"),
        (CHECKOUT, "bot_billing.reserve_checkout"),
        ("/api/billing/portal", "bot_billing.get_guild_plans"),
        (UPGRADE, "price_book.current"),
        (DOWNGRADE, "price_book.current"),
        (CANCEL_DOWNGRADE, "stripe.retrieve_schedule"),
    ],
)
async def test_logout_overlaps_the_last_billing_read(
    make_stack: StackFactory, path: str, read: str
) -> None:
    stack = await make_stack()
    client = await stack.browser("5000")
    if path != CHECKOUT:
        stack.subscribe(PLUS_MONTH if path in {DOWNGRADE, CANCEL_DOWNGRADE} else PRO_MONTH)
    if path == CANCEL_DOWNGRADE:
        assert (await change(client, DOWNGRADE)).status_code == 200
        stack.stripe.request_log.clear()
    await logout_after_read(client, read, change(client, path))
    assert not stripe_writes(stack.stripe)


async def test_an_accepted_upgrade_reconciles_even_when_the_browser_leaves(
    make_stack: StackFactory,
) -> None:
    stack = await make_stack()
    subscription = stack.subscribe(PRO_MONTH)
    client = await stack.browser("5000")
    stripe = stack.app.state.context.stripe
    original = stripe.change_subscription_price

    async def leave(**kwargs: object) -> object:
        result: object = await original(**kwargs)
        assert (await client.post("/api/auth/logout")).status_code == 204
        return result

    with patch.object(stripe, "change_subscription_price", leave):
        response = await change(client, UPGRADE)
    assert response.status_code == 200
    assert subscription.price_id == PLUS_MONTH
    assert len(stripe_writes(stack.stripe)) == 1
    [update] = stack.bot.applied_snapshots
    assert update["snapshot"]["plan"] == "pro_plus"
    assert (await client.get(PLAN_PAGE)).status_code == 401


async def test_checkout_and_plan_page_use_the_same_view(make_stack: StackFactory) -> None:
    stack = await make_stack()
    stack.subscribe(PRO_MONTH)
    client = await stack.browser("5000")
    stack.bot.authorize_refusals.add(("1000", "5000"))
    for response in (
        await client.get(PLAN_PAGE),
        await change(client, CHECKOUT),
    ):
        assert response.status_code == 403
        assert response.json() == {"error": "guild_not_manageable"}
    assert not stripe_writes(stack.stripe)


@pytest.mark.parametrize(
    ("path", "stage"),
    [
        (UPGRADE, "price_book.current"),
        (DOWNGRADE, "price_book.current"),
        (CANCEL_DOWNGRADE, "stripe.retrieve_schedule"),
    ],
)
async def test_the_final_plan_decision_uses_current_membership(
    make_stack: StackFactory, path: str, stage: str
) -> None:
    stack = await make_stack()
    stack.subscribe(PRO_MONTH if path == UPGRADE else PLUS_MONTH)
    client = await stack.browser("5000")
    if path == CANCEL_DOWNGRADE:
        assert (await change(client, DOWNGRADE)).status_code == 200
        stack.stripe.request_log.clear()

    name, method = stage.split(".")
    service = getattr(stack.app.state.context, name)
    read = getattr(service, method)

    async def updated(*args: object, **kwargs: object) -> object:
        result: object = await read(*args, **kwargs)
        stack.bot.authorize_refusals.add(("1000", "5000"))
        return result

    with patch.object(service, method, updated):
        reply = await change(client, path)
    assert reply.status_code == 403
    assert not stripe_writes(stack.stripe)
