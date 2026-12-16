"""Setting a server up from the dashboard: list, read, change.

WHO MAY DO WHAT, decided twice and both times per request:

  * GET  /api/setup/guilds                -- every server the signed-in user
    may manage (Manage Server or Administrator), and whether Aura is in it.
  * GET  /api/setup/guilds/{id}           -- one server's setup, for a server
    the user manages and Aura is in.
  * POST /api/setup/guilds/{id}/apply     -- change it.

This service checks the user's permission from Discord's own answer about the
user (aura_web.permissions.has_manage_guild): for a read the short-lived cache
of that answer is enough, for a change it must be at most
`setup_write_permission_max_age_seconds` old and a Discord failure is never
bridged by an older answer, so a permission taken away stops writes within
seconds. The bot then checks the same thing again on its own side, with a
fresh member lookup, before it reads or writes anything (aura.setup_api). The
shared secret alone never decides for whom a write happens.

A CHANGE is refused before anything is asked of Discord or the bot when it
could have come from another site (aura_web.cross_site), when its body is not
exactly the expected shape (aura_web.bot_setup.ApplyBody), and when the user is
over their own limit; and before the bot is asked when the server is over its
limit, which only someone who manages the server can spend
(aura_web.setup_limits) -- on top of the per-address limit every route has.

The browser receives only what the page shows: names cleaned and bounded,
codes from closed sets, never a token, a secret or a raw answer from Discord
or the bot. Every refusal is a code from aura_web.errors.ErrorCode. Log lines
name the reason, never a user, a server or a channel.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from aura_web.bot_setup import (
    ApplyBody,
    ApplyView,
    BotSetupError,
    BotSetupErrorCode,
    SetupStateView,
)
from aura_web.context import ServiceContext, get_context, resolve_active_session
from aura_web.cross_site import refuse_cross_site_write
from aura_web.discord_api import DiscordAPIError, DiscordAuthError, PartialGuild
from aura_web.errors import ErrorCode, error_response
from aura_web.permissions import has_manage_guild, parse_snowflake
from aura_web.request_bodies import BodyTooLargeError, parse_json_object, read_bounded_body
from aura_web.sessions import Session

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/setup", tags=["setup"])

# A desired state names at most 500 + 500 channels of about 22 bytes each;
# 64 KiB holds that with room, and refuses anything meant to cost memory.
MAX_SETUP_REQUEST_BYTES: Final = 64 * 1024

# Every snowflake this service stores fits a signed 64-bit integer.
_MAX_SNOWFLAKE: Final = 2**63 - 1

_BOT_ERRORS: Final[Mapping[BotSetupErrorCode, tuple[ErrorCode, int]]] = {
    BotSetupErrorCode.SETUP_DISABLED: (ErrorCode.SETUP_DISABLED, 503),
    BotSetupErrorCode.INVALID_REQUEST: (ErrorCode.INVALID_REQUEST, 400),
    BotSetupErrorCode.BOT_NOT_READY: (ErrorCode.SETUP_UNAVAILABLE, 503),
    BotSetupErrorCode.AURA_NOT_IN_GUILD: (ErrorCode.AURA_NOT_IN_GUILD, 404),
    BotSetupErrorCode.GUILD_UNAVAILABLE: (ErrorCode.SETUP_UNAVAILABLE, 503),
    BotSetupErrorCode.ACTOR_NOT_MEMBER: (ErrorCode.GUILD_NOT_MANAGEABLE, 403),
    BotSetupErrorCode.ACTOR_NOT_PERMITTED: (ErrorCode.GUILD_NOT_MANAGEABLE, 403),
    BotSetupErrorCode.PERMISSION_CHECK_FAILED: (ErrorCode.SETUP_UNAVAILABLE, 503),
    BotSetupErrorCode.STALE_REVISION: (ErrorCode.SETUP_STALE, 409),
    BotSetupErrorCode.PRO_REQUIRED: (ErrorCode.PRO_REQUIRED, 403),
    BotSetupErrorCode.BUSY: (ErrorCode.SETUP_BUSY, 503),
    BotSetupErrorCode.UNREACHABLE: (ErrorCode.SETUP_UNAVAILABLE, 503),
    BotSetupErrorCode.UNSUPPORTED: (ErrorCode.SETUP_UNSUPPORTED, 503),
    BotSetupErrorCode.MALFORMED: (ErrorCode.SETUP_UNAVAILABLE, 503),
}


def _bot_refusal(error: BotSetupError) -> Response:
    code, status = _BOT_ERRORS[error.code]
    logger.info("A setup request ended with the bot's answer: %s", error.code.value)
    return error_response(code, status_code=status)


def _rate_limited(wait_seconds: int) -> Response:
    response = error_response(ErrorCode.RATE_LIMITED, status_code=429)
    response.headers["Retry-After"] = str(wait_seconds)
    return response


def canonical_guild_id(raw: str) -> str | None:
    """Return a server ID from a URL path, only in its one canonical spelling.

    Parameters
    ----------
    raw
        The path segment.

    Returns
    -------
    str or None
        The ID, or None for anything that is not literally a positive decimal
        snowflake fitting 64 signed bits: leading zeros, spaces, signs and
        non-ASCII digits all normalise in `parse_snowflake`, and a value that
        is not already its own normal form is a caller that is not the page.
    """
    parsed = parse_snowflake(raw)
    if parsed is None or parsed != raw or not 0 < int(parsed) <= _MAX_SNOWFLAKE:
        return None
    return parsed


@dataclass(frozen=True)
class _Caller:
    session: Session
    guilds: list[PartialGuild] = field(repr=False)


async def _resolve_caller(
    request: Request, context: ServiceContext, *, max_age_seconds: float | None
) -> _Caller | Response:
    """The signed-in user and their guilds from Discord, at most `max_age_seconds` old."""
    try:
        resolved = await resolve_active_session(request, context)
        if resolved is None:
            return error_response(ErrorCode.NOT_AUTHENTICATED, status_code=401)
        _, session = resolved
        guilds = await context.user_guilds.get(
            session.tokens.access_token, max_age_seconds=max_age_seconds
        )
    except DiscordAuthError:
        context.sessions.delete(request.cookies.get(context.settings.session_cookie_name))
        return error_response(ErrorCode.NOT_AUTHENTICATED, status_code=401)
    except DiscordAPIError:
        # Fails closed: without Discord's answer nobody may act for any server.
        logger.warning("Could not read the caller's servers from Discord; refusing the request")
        return error_response(ErrorCode.DISCORD_UNAVAILABLE, status_code=503)
    return _Caller(session, guilds)


async def _managed_guild_with_aura(
    caller: _Caller, guild_id: str, context: ServiceContext
) -> PartialGuild | Response:
    """The server, if the caller manages it and Aura is in it; otherwise the refusal."""
    guild = next(
        (g for g in caller.guilds if g.id == guild_id and has_manage_guild(g.permissions)), None
    )
    if guild is None:
        # One answer for "does not exist" and "you do not manage it".
        logger.info("Refused a setup request: not a server the caller manages")
        return error_response(ErrorCode.GUILD_NOT_MANAGEABLE, status_code=403)
    try:
        bot_guild_ids = await context.bot_guilds.get()
    except DiscordAPIError:
        logger.warning("Could not read Aura's servers from Discord; refusing the request")
        return error_response(ErrorCode.DISCORD_UNAVAILABLE, status_code=503)
    if guild_id not in bot_guild_ids:
        return error_response(ErrorCode.AURA_NOT_IN_GUILD, status_code=404)
    return guild


def _channels_payload(view: SetupStateView) -> list[dict[str, object]]:
    return [
        {
            "id": channel.id,
            "name": channel.name,
            "kind": channel.kind,
            "problems": {feature: list(problems) for feature, problems in channel.problems.items()},
        }
        for channel in view.channels
    ]


def state_payload(guild: PartialGuild, view: SetupStateView) -> dict[str, object]:
    """What a browser may see of one server's setup.

    Parameters
    ----------
    guild
        The server as Discord described it to the user (name already cleaned).
    view
        The bot's validated answer.

    Returns
    -------
    dict[str, object]
        The server's name and icon, the revision, the four settings, the
        channels with their problems, the plan's tier and whether Pro features
        may be switched on, whether the capture notice is on, and the digest
        cadences on offer.
    """
    return {
        "guild": {"id": guild.id, "name": guild.name, "icon": guild.icon},
        "revision": view.revision,
        "state": view.state,
        "channels": _channels_payload(view),
        "plan": {"tier": view.tier, "pro_allowed": view.pro_allowed},
        "capture_notice": view.capture_notice,
        "digest_intervals": list(view.digest_intervals),
    }


def apply_payload(view: ApplyView) -> dict[str, object]:
    """What a browser may see of one apply.

    Parameters
    ----------
    view
        The bot's validated answer.

    Returns
    -------
    dict[str, object]
        The outcome, one result per change, the new revision and the new
        settings.
    """
    return {
        "outcome": view.outcome,
        "results": [
            {
                "kind": result.kind,
                "channel_id": result.channel_id,
                "interval_seconds": result.interval_seconds,
                "status": result.status,
                "problems": list(result.problems),
            }
            for result in view.results
        ],
        "revision": view.revision,
        "state": view.state,
    }


@router.get("/guilds")
async def setup_guilds(
    request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """List every server the caller may manage, and whether Aura is in it.

    Parameters
    ----------
    request
        The incoming request.
    context
        The shared context.

    Returns
    -------
    Response
        A list of `{id, name, icon, aura_present}`, name-sorted, possibly
        empty; 401 without a session, 503 when Discord cannot be asked.

    Notes
    -----
    Unlike /api/guilds this includes servers Aura is not in, so the overview
    can say so. Fails closed like /api/guilds: without Aura's own membership
    list nothing is reported rather than every server as "not in it".
    """
    caller = await _resolve_caller(request, context, max_age_seconds=None)
    if isinstance(caller, Response):
        return caller
    try:
        bot_guild_ids = await context.bot_guilds.get()
    except DiscordAPIError:
        logger.warning("Could not read Aura's servers from Discord; refusing the request")
        return error_response(ErrorCode.DISCORD_UNAVAILABLE, status_code=503)
    manageable = sorted(
        (guild for guild in caller.guilds if has_manage_guild(guild.permissions)),
        key=lambda guild: (guild.name.casefold(), guild.id),
    )
    return JSONResponse(
        [
            {
                "id": guild.id,
                "name": guild.name,
                "icon": guild.icon,
                "aura_present": guild.id in bot_guild_ids,
            }
            for guild in manageable
        ]
    )


@router.get("/guilds/{guild_id}")
async def setup_state(
    guild_id: str, request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Read one server's setup for a caller who manages it.

    Parameters
    ----------
    guild_id
        The server, in its canonical spelling.
    request
        The incoming request.
    context
        The shared context.

    Returns
    -------
    Response
        `state_payload`, or a JSON error: 400 for a malformed ID, 401, 403
        `guild_not_manageable`, 404 `aura_not_in_guild`, 503 for Discord or the
        bot (`setup_disabled`, `setup_unavailable`, `setup_unsupported`).
    """
    canonical = canonical_guild_id(guild_id)
    if canonical is None:
        return error_response(ErrorCode.INVALID_REQUEST, status_code=400)
    caller = await _resolve_caller(request, context, max_age_seconds=None)
    if isinstance(caller, Response):
        return caller
    guild = await _managed_guild_with_aura(caller, canonical, context)
    if isinstance(guild, Response):
        return guild
    wait = context.setup_limiter.acquire_read(caller.session.user.id)
    if wait is not None:
        logger.info("Refused a setup read: over the user's limit")
        return _rate_limited(wait)
    try:
        view = await context.bot_setup.get_state(
            guild_id=canonical, actor_user_id=caller.session.user.id
        )
    except BotSetupError as exc:
        return _bot_refusal(exc)
    return JSONResponse(state_payload(guild, view))


@router.post("/guilds/{guild_id}/apply")
async def apply_setup(
    guild_id: str, request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Change one server's setup for a caller who manages it, right now.

    Parameters
    ----------
    guild_id
        The server, in its canonical spelling.
    request
        The incoming request: `{expected_revision, desired}` as JSON.
    context
        The shared context.

    Returns
    -------
    Response
        `apply_payload`, or a JSON error: 415/403 for a request that could have
        come from another site, 400/413 for a malformed body, 401, 429 over the
        user's or the server's limit (with Retry-After), 403
        `guild_not_manageable` or `pro_required`, 404 `aura_not_in_guild`, 409
        `setup_stale`, 503 for Discord or the bot.

    Notes
    -----
    The checks run cheapest first, and nothing that costs a Discord or a bot
    call happens for a request that a cheaper check already refuses.
    """
    refusal = refuse_cross_site_write(request, context.settings.frontend_origin)
    if refusal is not None:
        return refusal
    canonical = canonical_guild_id(guild_id)
    if canonical is None:
        return error_response(ErrorCode.INVALID_REQUEST, status_code=400)
    try:
        raw = await read_bounded_body(request, MAX_SETUP_REQUEST_BYTES)
    except BodyTooLargeError:
        return error_response(ErrorCode.PAYLOAD_TOO_LARGE, status_code=413)
    parsed = parse_json_object(raw)
    if parsed is None:
        return error_response(ErrorCode.INVALID_REQUEST, status_code=400)
    try:
        body = ApplyBody.model_validate(parsed)
    except ValidationError:
        return error_response(ErrorCode.INVALID_REQUEST, status_code=400)

    try:
        resolved = await resolve_active_session(request, context)
    except DiscordAPIError:
        return error_response(ErrorCode.DISCORD_UNAVAILABLE, status_code=503)
    if resolved is None:
        return error_response(ErrorCode.NOT_AUTHENTICATED, status_code=401)
    wait = context.setup_limiter.acquire_user(resolved[1].user.id)
    if wait is not None:
        logger.info("Refused a setup change: over the user's limit")
        return _rate_limited(wait)

    caller = await _resolve_caller(
        request,
        context,
        max_age_seconds=context.settings.setup_write_permission_max_age_seconds,
    )
    if isinstance(caller, Response):
        return caller
    guild = await _managed_guild_with_aura(caller, canonical, context)
    if isinstance(guild, Response):
        return guild
    wait = context.setup_limiter.acquire_guild(canonical)
    if wait is not None:
        logger.info("Refused a setup change: over the server's limit")
        return _rate_limited(wait)
    try:
        view = await context.bot_setup.apply(
            guild_id=canonical, actor_user_id=caller.session.user.id, request=body
        )
    except BotSetupError as exc:
        return _bot_refusal(exc)
    logger.info(
        "Setup changed through the dashboard: %s (%d change(s))", view.outcome, len(view.results)
    )
    return JSONResponse(apply_payload(view))
