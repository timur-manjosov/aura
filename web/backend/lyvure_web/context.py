"""The service's long-lived collaborators, built once and shared by every request.

Held on ``app.state`` and reached through a FastAPI dependency rather than
imported as module globals. Two reasons, both learned from the bot process:
a module global outlives the event loop that created it (the trap
lyvure.db.connection documents at length for asyncio locks), and a global makes
"construct the whole service against a fake Discord" impossible without
patching, which is exactly the kind of test this sub-phase's verification
needs to be able to write.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta

from fastapi import Request
from fastapi.responses import JSONResponse

from lyvure_web.bot_billing import BotBillingClient
from lyvure_web.bot_guilds import BotGuildCache
from lyvure_web.bot_knowledge import BotKnowledgeClient
from lyvure_web.bot_setup import BotSetupClient
from lyvure_web.config import WebSettings
from lyvure_web.discord_api import DiscordAPIError, DiscordAuthError, DiscordClient
from lyvure_web.errors import ErrorCode, error_response
from lyvure_web.health import WebHealth
from lyvure_web.price_book import PriceBook
from lyvure_web.sessions import (
    OAuthStateStore,
    Session,
    SessionStore,
    utc_now,
)
from lyvure_web.setup_limits import SetupLimiter
from lyvure_web.stripe_api import StripeClient
from lyvure_web.user_guilds import UserGuildCache

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServiceContext:
    """Everything a request handler needs, with nothing request-scoped in it."""

    settings: WebSettings
    discord: DiscordClient
    sessions: SessionStore
    oauth_states: OAuthStateStore
    bot_guilds: BotGuildCache
    user_guilds: UserGuildCache
    stripe: StripeClient
    bot_billing: BotBillingClient
    bot_setup: BotSetupClient
    setup_limiter: SetupLimiter
    bot_knowledge: BotKnowledgeClient
    # The same token buckets as setup, with their own limits: knowledge reads
    # per user, review decisions per user and per server.
    knowledge_limiter: SetupLimiter
    # Stufe 6b: the configured prices as Stripe holds them (cached), the
    # "another admin is paying" hint, and the same token buckets once more for
    # plan changes (per user and per server) and plan page reads.
    price_book: PriceBook
    plan_limiter: SetupLimiter
    health: WebHealth = field(default_factory=WebHealth)


def get_context(request: Request) -> ServiceContext:
    """FastAPI dependency resolving the shared context off the application.

    Parameters
    ----------
    request
        The incoming request; the context hangs off its application.

    Returns
    -------
    ServiceContext
        The shared, process-wide context: settings, stores and clients.
    """
    context: ServiceContext = request.app.state.context
    return context


def read_session_cookie(request: Request, settings: WebSettings) -> str | None:
    """Read the raw session identifier out of the request's cookies.

    Parameters
    ----------
    request
        The incoming request.
    settings
        Supplies the cookie's configured name.

    Returns
    -------
    str or None
        The raw session identifier, or None when the cookie is absent.

    Notes
    -----
    One place, so no handler reaches for ``request.cookies`` with a literal
    name and quietly misses a configured rename.
    """
    return request.cookies.get(settings.session_cookie_name)


def session_refusal(request: Request) -> JSONResponse | None:
    """Check that the original session still exists at the point of use.

    Notes
    -----
    A request keeps its original cookie after logout in another tab. Look
    it up synchronously after the last awaited read and before dispatch.
    A token refresh stays in the same session. Once a multi-step write
    starts, finish its reconciliation even if the browser leaves.
    """
    context = get_context(request)
    if context.sessions.get(read_session_cookie(request, context.settings)) is not None:
        return None
    response = error_response(ErrorCode.NOT_AUTHENTICATED, status_code=401)
    response.headers["Cache-Control"] = "no-store"
    return response


def session_json(request: Request, payload: object) -> JSONResponse:
    """Publish a private view only within the session that requested it.

    Notes
    -----
    A request can complete after the session is retired. Check again
    after the last await and keep private responses out of caches.
    """
    if (refusal := session_refusal(request)) is not None:
        return refusal
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


async def resolve_active_session(
    request: Request, context: ServiceContext
) -> tuple[str, Session] | None:
    """Resolve the caller's session, refreshing its Discord token if needed.

    Parameters
    ----------
    request
        The incoming request.
    context
        The shared context: the session store and the Discord client.

    Returns
    -------
    tuple[str, Session] or None
        The session identifier and the live session, or None when there is no
        usable session -- no cookie, an unknown or expired one, or one whose
        Discord token could not be refreshed.

    Notes
    -----
    Returns None for every way a caller can fail to be logged in -- no
    cookie, an unknown or expired identifier, or a refresh Discord refuses --
    so callers have one "not authenticated" branch instead of four.

    A session whose refresh is rejected is deleted rather than left in place:
    it can no longer do anything, and keeping it would let the user sit on a
    page that appears logged in while every action behind it fails.
    """
    token = read_session_cookie(request, context.settings)
    session = context.sessions.get(token)
    if token is None or session is None:
        return None

    if not session.tokens.is_expired(now=utc_now()):
        return token, session

    previous = session.tokens
    async with session.refresh_lock:
        if context.sessions.get(token) is not session:
            return None
        if session.tokens is not previous:
            return token, session
        return await _refresh(context, token, session)


async def _refresh(
    context: ServiceContext, token: str, session: Session
) -> tuple[str, Session] | None:
    """Rotate a single login while unrelated sessions proceed independently.

    Notes
    -----
    A refresh grant can be single-use. The store can retire its session
    during the HTTP call, in which case the new grant must also be retired.
    """
    if session.tokens.refresh_token is None:
        logger.info("Session's access token expired with no refresh token; ending it")
        context.sessions.delete(token)
        return None

    try:
        refreshed = await context.discord.refresh_tokens(session.tokens.refresh_token)
    except DiscordAuthError as exc:
        logger.info("Discord refused a token refresh (%s); ending the session", type(exc).__name__)
        context.sessions.delete(token)
        return None
    except DiscordAPIError as exc:
        # Unavailability is NOT a reason to destroy a session -- the
        # credential is probably still good and we simply could not ask.
        # The request fails; the login survives the outage.
        logger.warning(
            "Could not refresh a Discord token (%s); failing this request", type(exc).__name__
        )
        raise

    if not context.sessions.replace_tokens(token, refreshed):
        await context.discord.revoke_token(refreshed.access_token)
        return None
    return token, session


def session_cookie_max_age(settings: WebSettings) -> int:
    """The session cookie's lifetime, in seconds, matched to the server-side TTL.

    Parameters
    ----------
    settings
        Supplies the server-side session TTL.

    Returns
    -------
    int
        The cookie lifetime in seconds, matched to the server-side TTL so a
        browser never holds a cookie the store has already forgotten.

    Notes
    -----
    Kept equal on purpose. A cookie outliving its record leaves the browser
    presenting an identifier the server has already forgotten; a record
    outliving its cookie leaks memory the user can never reclaim by logging
    out.
    """
    return int(timedelta(seconds=settings.session_ttl_seconds).total_seconds())
