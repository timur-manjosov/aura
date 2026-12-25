"""Who is calling, and may they act for this server: the checks every dashboard route shares.

The setup routes (lyvure_web.routes.setup) and the knowledge and review routes
(lyvure_web.routes.knowledge) answer for one signed-in user acting for one
server, and must decide that the same way. So it is decided here once, moved
unchanged from the setup routes in Stufe 5:

* `canonical_guild_id` accepts a server ID from a URL only in its one
  canonical spelling;
* `resolve_caller` reads the session and the user's servers from Discord, at
  most a given age old, and fails closed when Discord cannot answer;
* `managed_guild_with_lyvure` keeps only a server the user manages (Manage
  Server or Administrator) and Lyvure is in, with one answer for "does not
  exist" and "you do not manage it".

The bot checks the same thing again on its own side, with a fresh member
lookup, before it reads or writes anything (lyvure.internal_access).

Log lines name the reason, never a user, a server or a channel.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Final

from fastapi import Request, Response

from lyvure_web.context import ServiceContext, resolve_active_session
from lyvure_web.discord_api import DiscordAPIError, DiscordAuthError, PartialGuild
from lyvure_web.errors import ErrorCode, error_response
from lyvure_web.permissions import has_manage_guild, parse_snowflake
from lyvure_web.sessions import Session

logger = logging.getLogger(__name__)

# Every snowflake this service stores fits a signed 64-bit integer.
_MAX_SNOWFLAKE: Final = 2**63 - 1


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


def rate_limited_response(wait_seconds: int) -> Response:
    """Return the 429 answer with its Retry-After header.

    Parameters
    ----------
    wait_seconds
        Whole seconds until the bucket has a token again.

    Returns
    -------
    Response
        `rate_limited`, status 429.
    """
    response = error_response(ErrorCode.RATE_LIMITED, status_code=429)
    response.headers["Retry-After"] = str(wait_seconds)
    return response


@dataclass(frozen=True)
class Caller:
    """The signed-in user and the servers Discord says they are in.

    Attributes
    ----------
    session
        The user's session.
    guilds
        Their servers, with their permissions in each.
    """

    session: Session
    guilds: list[PartialGuild] = field(repr=False)


async def resolve_caller(
    request: Request, context: ServiceContext, *, max_age_seconds: float | None
) -> Caller | Response:
    """Return the signed-in user and their servers from Discord, at most `max_age_seconds` old.

    Parameters
    ----------
    request
        The incoming request.
    context
        The shared context.
    max_age_seconds
        The oldest the server list may be; None accepts the cache's own age.

    Returns
    -------
    Caller or Response
        The caller, or 401 without a session (a token Discord rejects ends the
        session too), or 503 `discord_unavailable` when Discord cannot answer.
    """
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
    return Caller(session, guilds)


async def managed_guild_with_lyvure(
    caller: Caller, guild_id: str, context: ServiceContext
) -> PartialGuild | Response:
    """Return the server, if the caller manages it and Lyvure is in it.

    Parameters
    ----------
    caller
        The signed-in user.
    guild_id
        The server, canonical.
    context
        The shared context.

    Returns
    -------
    PartialGuild or Response
        The server, or 403 `guild_not_manageable` (one answer for "does not
        exist" and "you do not manage it"), 404 `lyvure_not_in_guild`, or 503
        `discord_unavailable` when Lyvure's own server list cannot be read.
    """
    guild = next(
        (g for g in caller.guilds if g.id == guild_id and has_manage_guild(g.permissions)), None
    )
    if guild is None:
        logger.info("Refused a dashboard request: not a server the caller manages")
        return error_response(ErrorCode.GUILD_NOT_MANAGEABLE, status_code=403)
    try:
        bot_guild_ids = await context.bot_guilds.get()
    except DiscordAPIError:
        logger.warning("Could not read Lyvure's servers from Discord; refusing the request")
        return error_response(ErrorCode.DISCORD_UNAVAILABLE, status_code=503)
    if guild_id not in bot_guild_ids:
        return error_response(ErrorCode.LYVURE_NOT_IN_GUILD, status_code=404)
    return guild
