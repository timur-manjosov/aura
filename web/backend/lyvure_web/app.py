"""FastAPI application factory and process lifetime.

The factory takes its settings and, optionally, its Discord client as
arguments. That is what lets the verification this sub-phase's brief asks for
exist at all: the same application object, wired to a stand-in Discord, can be
driven through a complete OAuth2 round trip over real HTTP, with real cookies
and real headers to inspect -- rather than a test that reads the code and
believes it.

There is deliberately no CORS middleware. The frontend reaches this service
through a same-origin path (Next.js rewrites /api/* to this container), so the
browser never makes a cross-origin request and no cross-origin request needs
to be allowed. That is not a shortcut: it is what lets the session cookie stay
SameSite=Lax instead of SameSite=None, which is the flag that actually keeps a
third-party page from riding the session.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from lyvure_web.access_log import configure_web_logging
from lyvure_web.billing_sync import run_reconciler
from lyvure_web.bot_billing import BotBillingClient
from lyvure_web.bot_guilds import BotGuildCache
from lyvure_web.bot_knowledge import BotKnowledgeClient
from lyvure_web.bot_setup import BotSetupClient
from lyvure_web.client_address import ClientAddressMiddleware
from lyvure_web.config import WebConfigurationError, WebSettings, load_web_settings
from lyvure_web.context import ServiceContext
from lyvure_web.discord_api import DiscordClient
from lyvure_web.errors import ErrorCode, error_response
from lyvure_web.price_book import PriceBook
from lyvure_web.rate_limit import (
    BucketPolicy,
    RateLimiter,
    RateLimitMiddleware,
    rate_limiter_from_settings,
)
from lyvure_web.routes import (
    auth_router,
    billing_router,
    dashboard_router,
    knowledge_router,
    plans_router,
    setup_router,
    stripe_webhook_router,
)
from lyvure_web.sessions import OAuthStateStore, SessionStore
from lyvure_web.setup_limits import SetupLimiter
from lyvure_web.stripe_api import StripeClient
from lyvure_web.upstream_http import (
    MAX_UPSTREAM_RESPONSE_BYTES,
    UPSTREAM_DEADLINE_TIMEOUT_MULTIPLE,
    bound_responses,
)
from lyvure_web.user_guilds import UserGuildCache

logger = logging.getLogger(__name__)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add the response headers every answer from this service should carry.

    ``Cache-Control: no-store`` is the load-bearing one. /api/me and
    /api/guilds are per-session answers behind a cookie; without it a shared
    proxy, or the browser's own back/forward cache, may hand one user's guild
    list to the next person on the same machine. The other two are cheap
    hardening: nosniff stops a JSON body being re-interpreted as script, and
    DENY keeps the page out of a framing clickjack.
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Run one request and add the security headers to its response.

        Parameters
        ----------
        request
            The incoming request.
        call_next
            The rest of the middleware chain.

        Returns
        -------
        Response
            The handler's response with the four headers added. Each is set
            with `setdefault`, so a route that deliberately chose its own
            value keeps it.
        """
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error("Request failed (%s)", type(exc).__name__)
            response = error_response(ErrorCode.INTERNAL_ERROR, status_code=500)
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response


async def check_stripe_key(stripe_client: StripeClient) -> None:
    """Run the Stripe key's permission probe, and never let it fail the service.

    Parameters
    ----------
    stripe_client
        The client whose configured key is probed.

    Returns
    -------
    None
        The finding is logged by StripeClient.check_key_permissions; any
        unexpected exception is logged here by type only and swallowed.

    Notes
    -----
    The probe already turns every Stripe failure into a log line. This wrapper
    is for everything else: an exception escaping a background task would only
    surface as "Task exception was never retrieved" at shutdown, with a
    traceback, instead of as one line at the time it happened.
    """
    try:
        await stripe_client.check_key_permissions()
    except Exception as exc:
        logger.warning(
            "Stripe key self-check failed unexpectedly (%s); startup continues",
            type(exc).__name__,
        )


_SESSION_SWEEP_SECONDS = 60


async def _expire_sessions(context: ServiceContext, limiter: RateLimiter) -> None:
    """Bound credentials, idle snapshots and request state on a quiet service.

    Notes
    -----
    A failure is visible until the next complete pass. Keep the cleanup
    loop alive and use its ordinary cadence even during an outage.
    """
    while True:
        await asyncio.sleep(_SESSION_SWEEP_SECONDS)
        await _expire_once(context, limiter)


async def _expire_once(context: ServiceContext, limiter: RateLimiter) -> None:
    """Check all independent stores even when one cleanup step fails."""
    healthy = True
    for cache in (context.sessions, context.oauth_states, context.user_guilds):
        try:
            cache.expire()
        except Exception:
            healthy = False
    for group in (limiter, context.setup_limiter, context.knowledge_limiter, context.plan_limiter):
        try:
            await group.expire()
        except Exception:
            healthy = False
    context.health.maintained(healthy)


def create_app(
    settings: WebSettings,
    *,
    discord_client_factory: Callable[[httpx.AsyncClient, WebSettings], DiscordClient] | None = None,
    stripe_client_factory: Callable[[httpx.AsyncClient, WebSettings], StripeClient] | None = None,
    bot_billing_client_factory: Callable[[httpx.AsyncClient, WebSettings], BotBillingClient]
    | None = None,
    bot_setup_client_factory: Callable[[httpx.AsyncClient, WebSettings], BotSetupClient]
    | None = None,
    bot_knowledge_client_factory: Callable[[httpx.AsyncClient, WebSettings], BotKnowledgeClient]
    | None = None,
    check_stripe_key_at_startup: bool = True,
    verify_stripe_prices_at_startup: bool = True,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    """Build the application, deferring every network-owning object to startup.

    Parameters
    ----------
    settings
        Validated web configuration.
    discord_client_factory, stripe_client_factory, bot_billing_client_factory, \
    bot_setup_client_factory, bot_knowledge_client_factory
        Build each network-owning client from the shared httpx client and the
        settings. Each defaults to the real implementation; tests pass fakes, so
        the whole application can be driven with no socket.
    check_stripe_key_at_startup
        Whether to probe the Stripe key's permissions once, in the background,
        right after startup (StripeClient.check_key_permissions). On in
        production; tests that count Stripe requests turn it off, and the tests
        of the probe itself turn it on.
    verify_stripe_prices_at_startup
        Whether to read every configured Price once before serving
        (PriceBook.verify_at_startup) and refuse to start when Stripe says the
        configuration is wrong. On in production; tests that count Stripe
        requests or start without Stripe turn it off.
    rate_limiter
        The per-client request limits. Defaults to the ones `settings`
        describes, on the real monotonic clock; tests pass one built with
        rate_limiter_from_settings and a fake clock.

    Returns
    -------
    FastAPI
        The application, with no connection opened yet -- every client is
        built in the lifespan handler, at startup.

    Notes
    -----
    The middleware order is load-bearing, outermost first: the client address
    is resolved before anything else reads ``scope["client"]``; the security
    headers wrap everything below them, the limiter's 429 included; the limiter
    decides before any route reads a body.

    Nothing that holds a socket or an asyncio primitive is constructed here.
    The httpx pool and the guild cache's refresh lock are created inside the
    lifespan, i.e. inside the running event loop, for the reason
    lyvure.db.connection spells out for the bot: an asyncio object built under
    one loop and used under another fails late, intermittently, and in tests
    before production.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Build every network-owning object at startup and close it at shutdown.

        Parameters
        ----------
        app
            The application to attach the shared context to.

        Yields
        ------
        None
            For the life of the running service.

        Notes
        -----
        Everything constructed here -- the httpx pool, the guild cache's
        refresh lock, the background reconciler -- is created inside the
        running event loop and torn down when it exits, which is what keeps
        an asyncio object from being built under one loop and used under
        another.
        """
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(settings.http_timeout_seconds),
            # Redirects are not followed: every URL here is a fixed Discord
            # endpoint, so a redirect means something has been substituted for
            # it, and following one would forward a bearer token to wherever
            # it pointed.
            follow_redirects=False,
        ) as http:
            # Every outbound call shares this client. On top of the
            # per-operation timeout, each answer, body included, must arrive
            # within a deadline and under a size ceiling (lyvure_web.upstream_http).
            bound_responses(
                http,
                max_response_bytes=MAX_UPSTREAM_RESPONSE_BYTES,
                deadline_seconds=settings.http_timeout_seconds * UPSTREAM_DEADLINE_TIMEOUT_MULTIPLE,
            )
            discord = (
                discord_client_factory(http, settings)
                if discord_client_factory is not None
                else DiscordClient(
                    http,
                    api_base=settings.discord_api_base,
                    client_id=settings.discord_client_id,
                    client_secret=settings.discord_client_secret,
                    bot_token=settings.discord_bot_token,
                )
            )
            stripe_client = (
                stripe_client_factory(http, settings)
                if stripe_client_factory is not None
                else StripeClient(
                    http,
                    api_base=settings.stripe_api_base,
                    secret_key=settings.stripe_secret_key,
                    catalog=settings.price_catalog,
                    checkout_success_url=settings.checkout_success_url,
                    checkout_cancel_url=settings.checkout_cancel_url,
                    portal_return_url=settings.billing_portal_return_url,
                    portal_configuration_id=settings.stripe_portal_configuration_id,
                )
            )
            bot_billing = (
                bot_billing_client_factory(http, settings)
                if bot_billing_client_factory is not None
                else BotBillingClient(
                    http,
                    base_url=settings.bot_internal_api_url,
                    secret=settings.bot_internal_api_secret,
                )
            )
            bot_setup = (
                bot_setup_client_factory(http, settings)
                if bot_setup_client_factory is not None
                else BotSetupClient(
                    http,
                    base_url=settings.bot_internal_api_url,
                    secret=settings.bot_internal_api_secret,
                )
            )
            bot_knowledge = (
                bot_knowledge_client_factory(http, settings)
                if bot_knowledge_client_factory is not None
                else BotKnowledgeClient(
                    http,
                    base_url=settings.bot_internal_api_url,
                    secret=settings.bot_internal_api_secret,
                )
            )
            price_book = PriceBook(
                stripe_client,
                ttl_seconds=settings.stripe_price_cache_ttl_seconds,
                max_age_seconds=settings.stripe_price_max_age_seconds,
                startup_deadline_seconds=settings.http_timeout_seconds
                * UPSTREAM_DEADLINE_TIMEOUT_MULTIPLE,
            )
            if verify_stripe_prices_at_startup:
                # Awaited, unlike the key probe: a price Stripe says is wrong
                # (missing, archived, another interval, not EUR) refuses the
                # start, before anyone can be sold the wrong thing. Stripe
                # being unreachable does not; see PriceBook.
                await price_book.verify_at_startup()
            user_guilds = UserGuildCache(
                discord,
                ttl_seconds=settings.user_guilds_cache_ttl_seconds,
                stale_tolerance_seconds=settings.user_guilds_stale_tolerance_seconds,
                max_entries=settings.max_sessions,
            )
            app.state.context = ServiceContext(
                settings=settings,
                discord=discord,
                sessions=SessionStore(
                    ttl_seconds=settings.session_ttl_seconds,
                    max_sessions=settings.max_sessions,
                    on_discard=user_guilds.forget,
                ),
                oauth_states=OAuthStateStore(
                    ttl_seconds=settings.oauth_state_ttl_seconds,
                    max_states=settings.max_pending_states,
                ),
                bot_guilds=BotGuildCache(
                    discord,
                    ttl_seconds=settings.bot_guilds_cache_ttl_seconds,
                    stale_tolerance_seconds=settings.bot_guilds_stale_tolerance_seconds,
                ),
                user_guilds=user_guilds,
                stripe=stripe_client,
                bot_billing=bot_billing,
                bot_setup=bot_setup,
                setup_limiter=SetupLimiter(
                    user_policy=BucketPolicy(
                        burst=settings.rate_limit_setup_user_burst,
                        per_minute=settings.rate_limit_setup_user_per_minute,
                    ),
                    guild_policy=BucketPolicy(
                        burst=settings.rate_limit_setup_guild_burst,
                        per_minute=settings.rate_limit_setup_guild_per_minute,
                    ),
                    read_policy=BucketPolicy(
                        burst=settings.rate_limit_setup_read_burst,
                        per_minute=settings.rate_limit_setup_read_per_minute,
                    ),
                    max_tracked_keys=settings.rate_limit_max_tracked_clients,
                ),
                bot_knowledge=bot_knowledge,
                knowledge_limiter=SetupLimiter(
                    user_policy=BucketPolicy(
                        burst=settings.rate_limit_review_user_burst,
                        per_minute=settings.rate_limit_review_user_per_minute,
                    ),
                    guild_policy=BucketPolicy(
                        burst=settings.rate_limit_review_guild_burst,
                        per_minute=settings.rate_limit_review_guild_per_minute,
                    ),
                    read_policy=BucketPolicy(
                        burst=settings.rate_limit_knowledge_read_burst,
                        per_minute=settings.rate_limit_knowledge_read_per_minute,
                    ),
                    max_tracked_keys=settings.rate_limit_max_tracked_clients,
                ),
                price_book=price_book,
                plan_limiter=SetupLimiter(
                    user_policy=BucketPolicy(
                        burst=settings.rate_limit_plan_change_user_burst,
                        per_minute=settings.rate_limit_plan_change_user_per_minute,
                    ),
                    guild_policy=BucketPolicy(
                        burst=settings.rate_limit_plan_change_guild_burst,
                        per_minute=settings.rate_limit_plan_change_guild_per_minute,
                    ),
                    read_policy=BucketPolicy(
                        burst=settings.rate_limit_plan_read_burst,
                        per_minute=settings.rate_limit_plan_read_per_minute,
                    ),
                    max_tracked_keys=settings.rate_limit_max_tracked_clients,
                ),
            )
            logger.info(
                "Lyvure web backend ready. Cookie secure=%s, samesite=%s, "
                "session TTL %ds, bot-guild cache %.0fs, user-guild cache %.0fs",
                settings.session_cookie_secure,
                settings.session_cookie_samesite,
                settings.session_ttl_seconds,
                settings.bot_guilds_cache_ttl_seconds,
                settings.user_guilds_cache_ttl_seconds,
            )
            # Never the key itself: its mode and the prices are all an
            # operator needs to confirm the right configuration is live (each
            # price's plan, interval and amount: PriceBook's own line).
            logger.info(
                "Stripe billing configured: %s mode, prices %s, portal configuration %s, "
                "reconciliation every %.0fs",
                "LIVE" if settings.stripe_live_mode else "test",
                settings.price_catalog.describe(),
                "custom" if settings.stripe_portal_configuration_id else "account default",
                settings.stripe_reconcile_interval_seconds,
            )
            logger.info(
                "Request limits per client (burst, then per minute): auth %d/%g, billing %d/%g, "
                "webhook %d/%g (failed verifications only), global %d/%g; "
                "forwarding headers trusted from %d proxy address(es)",
                settings.rate_limit_auth_burst,
                settings.rate_limit_auth_per_minute,
                settings.rate_limit_billing_burst,
                settings.rate_limit_billing_per_minute,
                settings.rate_limit_webhook_burst,
                settings.rate_limit_webhook_per_minute,
                settings.rate_limit_global_burst,
                settings.rate_limit_global_per_minute,
                len(settings.trusted_proxies),
            )
            reconciler = asyncio.create_task(
                run_reconciler(
                    stripe=stripe_client,
                    bot=bot_billing,
                    live_mode=settings.stripe_live_mode,
                    interval_seconds=settings.stripe_reconcile_interval_seconds,
                    observed=app.state.context.health.reconciled,
                )
            )
            # A background task, not an awaited call: the probe is advisory,
            # and a Stripe that is slow or unreachable at the moment the
            # container starts must not hold the service back from serving.
            key_check = (
                asyncio.create_task(check_stripe_key(stripe_client))
                if check_stripe_key_at_startup
                else None
            )
            app.state.stripe_key_check = key_check
            context: ServiceContext = app.state.context
            expiry = asyncio.create_task(_expire_sessions(context, limiter))
            context.health.supervise(reconciler, expiry)
            try:
                yield
            finally:
                context.health.stopping()
                background = [reconciler, expiry]
                if key_check is not None:
                    background.append(key_check)
                for task in background:
                    task.cancel()
                await asyncio.gather(*background, return_exceptions=True)
                try:
                    await user_guilds.close()
                finally:
                    context.sessions.clear()
                    context.oauth_states.clear()
                    context.bot_guilds.invalidate()
                    for group in (
                        limiter,
                        context.setup_limiter,
                        context.knowledge_limiter,
                        context.plan_limiter,
                    ):
                        group.clear()

    app = FastAPI(
        title="Lyvure Web Backend",
        version="4b",
        lifespan=lifespan,
        # The interactive docs and the OpenAPI schema are off. They describe
        # an authenticated API to anyone who asks, and nothing in 4b needs
        # them; a deployment that wants them should have to turn them on.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_input(_request: Request, _error: RequestValidationError) -> Response:
        """FastAPI's default validation response includes the original input."""
        return error_response(ErrorCode.INVALID_REQUEST, status_code=422)

    limiter = rate_limiter if rate_limiter is not None else rate_limiter_from_settings(settings)
    app.state.rate_limiter = limiter
    # add_middleware wraps what is already there, so the last one added runs
    # first: ClientAddress, then SecurityHeaders, then RateLimit, then routes.
    app.add_middleware(RateLimitMiddleware, limiter=limiter)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(ClientAddressMiddleware, trusted_proxies=settings.trusted_proxies)
    app.include_router(auth_router)
    app.include_router(dashboard_router)
    app.include_router(billing_router)
    app.include_router(plans_router)
    app.include_router(setup_router)
    app.include_router(knowledge_router)
    app.include_router(stripe_webhook_router)
    return app


def build_app() -> FastAPI:
    """Load settings from the environment and build the application.

    Returns
    -------
    FastAPI
        The application, configured from the process environment.

    Raises
    ------
    WebConfigurationError
        If the environment is missing or contradicts itself. Deliberately
        not caught: a misconfigured service should refuse to start.

    Notes
    -----
    The uvicorn entry point. Configuration failures exit with a readable line
    rather than a pydantic traceback surfacing through the ASGI loader, the
    same contract lyvure.main gives the bot process.
    """
    configure_web_logging()
    try:
        settings = load_web_settings()
    except WebConfigurationError:
        logger.critical("Startup aborted. Check web service settings before restart.")
        sys.exit(1)

    logging.getLogger().setLevel(settings.log_level.upper())
    return create_app(settings)
