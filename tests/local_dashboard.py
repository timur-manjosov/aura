"""Exercise browser contracts against the real web app and bot on loopback."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final

import aiosqlite
import httpx
from fastapi import FastAPI
from pydantic import SecretStr
from web.backend.tests.helpers import (
    FAKE_DISCORD_BASE,
    FAKE_STRIPE_BASE,
    FRONTEND_BASE,
    build_app,
    complete_login,
)

from fake_discord import (
    PERMISSION_MANAGE_GUILD,
    FakeDiscordState,
    FakeGuild,
    FakeUser,
    create_fake_discord,
)
from fake_stripe import FakeStripeState, create_fake_stripe
from lyvure.billing import PlanGate
from lyvure.billing.internal_api import start_internal_api
from lyvure.internal_access import InternalDiscord
from lyvure.knowledge_api import KnowledgeApi
from lyvure.setup_api import SetupApi
from lyvure_web.config import WebSettings
from lyvure_web.rate_limit import rate_limiter_from_settings

OFFER_IDS: Final = {
    ("pro", "month"): "price_localProMonth",
    ("pro", "year"): "price_localProYear",
    ("pro_plus", "month"): "price_localPlusMonth",
    ("pro_plus", "year"): "price_localPlusYear",
}


@dataclass
class Dashboard:
    """No client ever follows a redirect to a hosted site."""

    stripe: FakeStripeState
    discord: FakeDiscordState
    browsers: list[httpx.AsyncClient]
    guild_id: int
    app: FastAPI

    async def post(self, path: str, *, user: int = 0, **body: object) -> httpx.Response:
        """Submit one action with a separate session per manager."""
        return await self.browsers[user].post(
            "/api/" + path,
            headers={"Origin": FRONTEND_BASE, "X-Lyvure-Request": "setup"},
            json={"guild_id": str(self.guild_id), **body},
        )

    async def deliver(self, event: dict[str, Any]) -> str:
        """Drive a synthetic delivery through the public handler and real sync."""
        body, signature = self.stripe.signed(event)
        response = await self.browsers[0].post(
            "/api/stripe/webhook", content=body, headers={"Stripe-Signature": signature}
        )
        assert response.status_code == 200
        return str(response.json()["status"])

    async def plan(self, user: int = 0) -> dict[str, Any]:
        """Get the browser projection without consulting the test database."""
        response = await self.browsers[user].get(f"/api/billing/guilds/{self.guild_id}/plan")
        assert response.status_code == 200
        result: dict[str, Any] = response.json()
        return result


@asynccontextmanager
async def dashboard(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    managers: tuple[int, ...],
    discord: InternalDiscord,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    setup: SetupApi | None = None,
    knowledge: KnowledgeApi | None = None,
    ready: Callable[[], Awaitable[bool]] | None = None,
    managed: Mapping[int, tuple[int, ...]] | None = None,
) -> AsyncIterator[Dashboard]:
    """Start the bot on an ephemeral port with in-process provider fakes.

    Notes
    -----
    Only the private bot protocol uses sockets. Manager sessions, hosted
    checkout, prices, gateway events and clocks are all synthetic.
    """
    shared = SecretStr("local-dashboard-" + "x" * 32)
    roster = managed if managed is not None else {member: (guild_id,) for member in managers}
    identifiers = {str(g) for guilds in roster.values() for g in guilds}
    gateway = FakeDiscordState()
    gateway.guilds = {gid: FakeGuild(id=gid, name="Library") for gid in identifiers}
    gateway.bot_guild_ids = identifiers
    gateway.users = {
        str(member): FakeUser(
            id=str(member),
            username="manager",
            guild_permissions={str(gid): PERMISSION_MANAGE_GUILD for gid in roster[member]},
        )
        for member in managers
    }
    stripe = FakeStripeState()
    stripe.prices.clear()
    for (plan, interval), identifier in OFFER_IDS.items():
        amount = (500 if plan == "pro" else 900) * (10 if interval == "year" else 1)
        stripe.add_price(identifier, interval=interval, unit_amount=amount, usd_amount=amount + 100)
    async with AsyncExitStack() as stack:
        bot = await start_internal_api(
            conn,
            gate,
            secret=shared,
            host="127.0.0.1",
            port=0,
            discord=discord,
            clock=clock,
            setup=setup,
            knowledge=knowledge,
            ready=ready,
        )
        stack.push_async_callback(bot.stop)
        settings = WebSettings(  # type: ignore[call-arg]  # BaseSettings accepts _env_file.
            _env_file=None,
            discord_client_id=gateway.client_id,
            discord_client_secret=SecretStr(gateway.client_secret),
            discord_bot_token=SecretStr(gateway.bot_token),
            discord_api_base=FAKE_DISCORD_BASE,
            oauth_redirect_uri=f"{FRONTEND_BASE}/api/auth/callback",
            post_login_redirect_url=f"{FRONTEND_BASE}/",
            stripe_portal_configuration_id="bpc_safe",
            stripe_managed_payments_country_block="test",
            stripe_secret_key=SecretStr(stripe.secret_key),
            stripe_webhook_secret=SecretStr(stripe.webhook_secret),
            stripe_prices=",".join(
                f"{plan}:{period}={price}" for (plan, period), price in OFFER_IDS.items()
            ),
            stripe_api_base=FAKE_STRIPE_BASE,
            checkout_success_url=f"{FRONTEND_BASE}/?checkout=success",
            checkout_cancel_url=f"{FRONTEND_BASE}/?checkout=cancelled",
            billing_portal_return_url=f"{FRONTEND_BASE}/",
            bot_internal_api_url=f"http://127.0.0.1:{bot.bound_port}",
            bot_internal_api_secret=shared,
            # Several months of actions are compressed into one second.
            rate_limit_plan_change_user_burst=12,
            rate_limit_plan_change_guild_burst=12,
            rate_limit_plan_read_burst=24,
        )

        async def local(app: Any, *, host: str = "127.0.0.1") -> httpx.AsyncClient:
            return await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app, client=(host, 0)),
                    base_url="https://testserver",
                    trust_env=False,
                )
            )

        # Use the same deadline as the real web-to-bot client.
        bot_http = await stack.enter_async_context(
            httpx.AsyncClient(timeout=settings.http_timeout_seconds, trust_env=False)
        )
        app = build_app(
            settings,
            await local(create_fake_discord(gateway)),
            await local(create_fake_stripe(stripe)),
            bot_http,
            rate_limiter=rate_limiter_from_settings(settings, clock=lambda: clock().timestamp()),
        )
        await stack.enter_async_context(app.router.lifespan_context(app))
        browsers = []
        # Independent in-process browser peers keep their own IP allowance.
        # A burst from one browser still uses the real shared rate limiter.
        for n, member in enumerate(managers, 1):
            browser = await local(app, host=f"127.0.0.{n}")
            login = await complete_login(browser, gateway, str(member))
            assert login.is_redirect
            browsers.append(browser)
        yield Dashboard(stripe, gateway, browsers, guild_id, app)
