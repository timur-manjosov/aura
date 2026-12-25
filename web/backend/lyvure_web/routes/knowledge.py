"""What Lyvure knows about a server, in the dashboard: read the facts, decide candidates.

WHO MAY DO WHAT, decided twice and both times per request, exactly as for
setup (lyvure_web.routes.setup):

  * GET  /api/knowledge/guilds/{id}/facts                      -- a page of facts
  * GET  /api/knowledge/guilds/{id}/facts/{fact_id}            -- one fact
  * GET  /api/knowledge/guilds/{id}/candidates                 -- open candidates
  * GET  /api/knowledge/guilds/{id}/data                       -- the data overview
  * POST /api/knowledge/guilds/{id}/candidates/{pid}/confirm   -- confirm one
  * POST /api/knowledge/guilds/{id}/candidates/{pid}/discard   -- discard one

This service checks the user's Manage Server or Administrator permission from
Discord's own answer (lyvure_web.guild_access): for a read the short-lived cache
is enough, for a decision it must be at most
`setup_write_permission_max_age_seconds` old. The bot then checks the same
again with a fresh member lookup (lyvure.knowledge_api). Facts are for admins
only; nobody else sees them here.

The web changes no fact except through these two decisions -- confirming a
candidate creates exactly one fact, with `/lyvure-pending`'s own function;
discarding writes none. Nothing supersedes, links, edits or deletes a fact.

A DECISION is refused before Discord or the bot is asked when it could have
come from another site (lyvure_web.cross_site), when its body is not exactly the
expected shape, and when the user is over their own limit; and before the bot
is asked when the server is over its limit.

Every answer is validated (lyvure_web.bot_knowledge) and carries
``Cache-Control: no-store``: facts must never land in a shared cache. Every
refusal is a code from lyvure_web.errors.ErrorCode. Log lines name the reason,
never a user, a server, a fact or its text.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Mapping
from typing import Final, Literal

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from lyvure_web.bot_knowledge import (
    FACT_FILTERS,
    MAX_ROW_ID,
    MAX_SEARCH_LENGTH,
    BotKnowledgeError,
    BotKnowledgeErrorCode,
    CandidatePageView,
    CandidateView,
    DataView,
    FactDetailView,
    FactView,
)
from lyvure_web.context import (
    ServiceContext,
    get_context,
    resolve_active_session,
    session_json,
    session_refusal,
)
from lyvure_web.cross_site import refuse_cross_site_write
from lyvure_web.discord_api import DiscordAPIError, PartialGuild
from lyvure_web.errors import ErrorCode, error_response
from lyvure_web.guild_access import (
    canonical_guild_id,
    managed_guild_with_lyvure,
    rate_limited_response,
    resolve_caller,
)
from lyvure_web.request_bodies import BodyTooLargeError, parse_json_object, read_bounded_body

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])

# Facts per page in the knowledge list; candidates per page in the review
# queue, which shows one at a time and reads a few ahead.
FACT_PAGE_SIZE: Final = 25
CANDIDATE_PAGE_SIZE: Final = 10

# A decision's body is one boolean at most.
MAX_DECISION_REQUEST_BYTES: Final = 1024

# A row ID in a URL or a query: its one canonical spelling, within what a
# browser can hold exactly.
_ROW_ID: Final = re.compile(r"[1-9][0-9]{0,15}")

# The query parameters the fact list accepts; any other is a caller that is
# not the page.
_FACT_QUERY_KEYS: Final = frozenset({"status", "q", "cursor"})
_CANDIDATE_QUERY_KEYS: Final = frozenset({"cursor"})

# Refused in a search outright, as the bot refuses them.
_REFUSED_SEARCH_CATEGORIES: Final = frozenset({"Cc", "Cs"})

_NO_STORE: Final = {"Cache-Control": "no-store"}

_BOT_ERRORS: Final[Mapping[BotKnowledgeErrorCode, tuple[ErrorCode, int]]] = {
    BotKnowledgeErrorCode.KNOWLEDGE_DISABLED: (ErrorCode.KNOWLEDGE_DISABLED, 503),
    BotKnowledgeErrorCode.REVIEW_DISABLED: (ErrorCode.REVIEW_DISABLED, 503),
    BotKnowledgeErrorCode.INVALID_REQUEST: (ErrorCode.INVALID_REQUEST, 400),
    BotKnowledgeErrorCode.BOT_NOT_READY: (ErrorCode.KNOWLEDGE_UNAVAILABLE, 503),
    BotKnowledgeErrorCode.LYVURE_NOT_IN_GUILD: (ErrorCode.LYVURE_NOT_IN_GUILD, 404),
    BotKnowledgeErrorCode.GUILD_UNAVAILABLE: (ErrorCode.KNOWLEDGE_UNAVAILABLE, 503),
    BotKnowledgeErrorCode.ACTOR_NOT_MEMBER: (ErrorCode.GUILD_NOT_MANAGEABLE, 403),
    BotKnowledgeErrorCode.ACTOR_NOT_PERMITTED: (ErrorCode.GUILD_NOT_MANAGEABLE, 403),
    BotKnowledgeErrorCode.PERMISSION_CHECK_FAILED: (ErrorCode.KNOWLEDGE_UNAVAILABLE, 503),
    BotKnowledgeErrorCode.FACT_NOT_FOUND: (ErrorCode.FACT_NOT_FOUND, 404),
    BotKnowledgeErrorCode.CANDIDATE_RESOLVED: (ErrorCode.CANDIDATE_RESOLVED, 409),
    BotKnowledgeErrorCode.CONTRADICTION_UNCONFIRMED: (ErrorCode.CONTRADICTION_UNCONFIRMED, 409),
    BotKnowledgeErrorCode.BUSY: (ErrorCode.KNOWLEDGE_BUSY, 503),
    BotKnowledgeErrorCode.UNREACHABLE: (ErrorCode.KNOWLEDGE_UNAVAILABLE, 503),
    BotKnowledgeErrorCode.UNSUPPORTED: (ErrorCode.KNOWLEDGE_UNSUPPORTED, 503),
    BotKnowledgeErrorCode.MALFORMED: (ErrorCode.KNOWLEDGE_UNAVAILABLE, 503),
}


def _refusal(code: ErrorCode, status: int) -> Response:
    response = error_response(code, status_code=status)
    response.headers.update(_NO_STORE)
    return response


def _bot_refusal(error: BotKnowledgeError) -> Response:
    code, status = _BOT_ERRORS[error.code]
    logger.info("A knowledge request ended with the bot's answer: %s", error.code.value)
    return _refusal(code, status)


def _no_store(response: Response) -> Response:
    response.headers.update(_NO_STORE)
    return response


def canonical_row_id(raw: str | None) -> int | None:
    """Return a fact or candidate ID only in its one canonical spelling.

    Parameters
    ----------
    raw
        A path segment or query value.

    Returns
    -------
    int or None
        The ID, or None for anything that is not a positive decimal number
        without sign, space, leading zero or non-ASCII digit, at most
        2^53 - 1.
    """
    if raw is None or _ROW_ID.fullmatch(raw) is None:
        return None
    value = int(raw)
    return value if value <= MAX_ROW_ID else None


def _single_query_values(request: Request, allowed: frozenset[str]) -> dict[str, str] | None:
    """Each allowed query parameter at most once, and no other; None otherwise."""
    values: dict[str, str] = {}
    for key, value in request.query_params.multi_items():
        if key not in allowed or key in values:
            return None
        values[key] = value
    return values


def _search_text(raw: str | None) -> str | Literal[False] | None:
    """The search text, None for none, or False when it is not one."""
    if raw is None:
        return None
    if len(raw) > MAX_SEARCH_LENGTH or any(
        unicodedata.category(ch) in _REFUSED_SEARCH_CATEGORIES for ch in raw
    ):
        return False
    stripped = raw.strip()
    return stripped or None


def guild_payload(guild: PartialGuild) -> dict[str, object]:
    """The server as the page's header shows it.

    Parameters
    ----------
    guild
        The server as Discord described it to the user (name already cleaned).

    Returns
    -------
    dict[str, object]
        ID, name and icon hash.
    """
    return {"id": guild.id, "name": guild.name, "icon": guild.icon}


def fact_payload(fact: FactView) -> dict[str, object]:
    """What a browser may see of one fact.

    Parameters
    ----------
    fact
        The validated fact.

    Returns
    -------
    dict[str, object]
        Every field of the validated view; never an author, never an ID of a
        member.
    """
    return {
        "id": fact.id,
        "content": fact.content,
        "status": fact.status,
        "created_at": fact.created_at,
        "superseded_at": fact.superseded_at,
        "category": fact.category,
        "successor_id": fact.successor_id,
        "predecessor_ids": list(fact.predecessor_ids),
        "source_url": fact.source_url,
    }


def candidate_payload(candidate: CandidateView) -> dict[str, object]:
    """What a browser may see of one candidate.

    Parameters
    ----------
    candidate
        The validated candidate.

    Returns
    -------
    dict[str, object]
        Its sentence, category, time and source, the fact it may restate and
        the judge's verdict with its reasoning.
    """
    relationship = candidate.relationship
    return {
        "id": candidate.id,
        "content": candidate.content,
        "category": candidate.category,
        "created_at": candidate.created_at,
        "source_url": candidate.source_url,
        "similar_fact": (
            None if candidate.similar_fact is None else fact_payload(candidate.similar_fact)
        ),
        "relationship": (
            None
            if relationship is None
            else {"kind": relationship.kind, "reasoning": relationship.reasoning}
        ),
    }


def candidates_payload(guild: PartialGuild, view: CandidatePageView) -> dict[str, object]:
    """What a browser may see of a page of the review queue.

    Parameters
    ----------
    guild
        The server.
    view
        The validated page.

    Returns
    -------
    dict[str, object]
        The server, the open count, the candidates and the next cursor.
    """
    return {
        "guild": guild_payload(guild),
        "pending_count": view.pending_count,
        "candidates": [candidate_payload(candidate) for candidate in view.candidates],
        "next_cursor": view.next_cursor,
    }


def detail_payload(view: FactDetailView) -> dict[str, object]:
    """What a browser may see of one fact's detail.

    Parameters
    ----------
    view
        The validated detail.

    Returns
    -------
    dict[str, object]
        The fact, its history and its linked facts.
    """
    return {
        "fact": fact_payload(view.fact),
        "history": [fact_payload(item) for item in view.history],
        "linked": [fact_payload(item) for item in view.linked],
    }


def data_payload(guild: PartialGuild, view: DataView) -> dict[str, object]:
    """What a browser may see of the data overview.

    Parameters
    ----------
    guild
        The server.
    view
        The validated overview.

    Returns
    -------
    dict[str, object]
        The server, the counts, the capture state, the retention periods and
        the privacy switches as booleans.
    """
    return {
        "guild": guild_payload(guild),
        "counts": view.counts,
        "capture": view.capture,
        "retention": view.retention,
        "privacy": view.privacy,
    }


async def _readable_guild(
    guild_id: str, request: Request, context: ServiceContext
) -> tuple[str, str, PartialGuild] | Response:
    """For a read: the canonical server, the caller and the server, or the refusal."""
    canonical = canonical_guild_id(guild_id)
    if canonical is None:
        return _refusal(ErrorCode.INVALID_REQUEST, 400)
    caller = await resolve_caller(request, context, max_age_seconds=None)
    if isinstance(caller, Response):
        return _no_store(caller)
    guild = await managed_guild_with_lyvure(caller, canonical, context)
    if isinstance(guild, Response):
        return _no_store(guild)
    wait = context.knowledge_limiter.acquire_read(caller.session.user.id)
    if wait is not None:
        logger.info("Refused a knowledge read: over the user's limit")
        return _no_store(rate_limited_response(wait))
    return canonical, caller.session.user.id, guild


@router.get("/guilds/{guild_id}/facts")
async def knowledge_facts(
    guild_id: str, request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Read one page of a server's facts for a caller who manages it.

    Parameters
    ----------
    guild_id
        The server, in its canonical spelling.
    request
        The incoming request; query `status` (`active`, the default,
        `superseded` or `all`), `q` (a search text) and `cursor`.
    context
        The shared context.

    Returns
    -------
    Response
        ``{guild, facts, next_cursor}``, or a JSON error: 400 for a malformed
        ID or query, 401, 403 `guild_not_manageable`, 404 `lyvure_not_in_guild`,
        429, 503 for Discord or the bot.
    """
    query = _single_query_values(request, _FACT_QUERY_KEYS)
    if query is None:
        return _refusal(ErrorCode.INVALID_REQUEST, 400)
    status = query.get("status", "active")
    search = _search_text(query.get("q"))
    cursor_raw = query.get("cursor")
    cursor = canonical_row_id(cursor_raw)
    if status not in FACT_FILTERS or search is False or (cursor_raw is not None and cursor is None):
        return _refusal(ErrorCode.INVALID_REQUEST, 400)
    checked = await _readable_guild(guild_id, request, context)
    if isinstance(checked, Response):
        return checked
    canonical, actor, guild = checked
    try:
        view = await context.bot_knowledge.fact_page(
            guild_id=canonical,
            actor_user_id=actor,
            status=status,
            query=search,
            cursor=cursor,
            limit=FACT_PAGE_SIZE,
        )
    except BotKnowledgeError as exc:
        return _bot_refusal(exc)
    return session_json(
        request,
        {
            "guild": guild_payload(guild),
            "facts": [fact_payload(fact) for fact in view.facts],
            "next_cursor": view.next_cursor,
        },
    )


@router.get("/guilds/{guild_id}/facts/{fact_id}")
async def knowledge_fact(
    guild_id: str, fact_id: str, request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Read one fact, its history and its linked facts for a caller who manages the server.

    Parameters
    ----------
    guild_id
        The server, in its canonical spelling.
    fact_id
        The fact, in its canonical spelling.
    request
        The incoming request.
    context
        The shared context.

    Returns
    -------
    Response
        ``{fact, history, linked}``, or a JSON error as `knowledge_facts`, and
        404 `fact_not_found` for a fact this server does not have.
    """
    parsed_fact_id = canonical_row_id(fact_id)
    if parsed_fact_id is None or request.query_params:
        return _refusal(ErrorCode.INVALID_REQUEST, 400)
    checked = await _readable_guild(guild_id, request, context)
    if isinstance(checked, Response):
        return checked
    canonical, actor, _ = checked
    try:
        view = await context.bot_knowledge.fact_detail(
            guild_id=canonical, actor_user_id=actor, fact_id=parsed_fact_id
        )
    except BotKnowledgeError as exc:
        return _bot_refusal(exc)
    return session_json(request, detail_payload(view))


@router.get("/guilds/{guild_id}/candidates")
async def review_candidates(
    guild_id: str, request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Read one page of a server's open candidates for a caller who manages it.

    Parameters
    ----------
    guild_id
        The server, in its canonical spelling.
    request
        The incoming request; query `cursor`.
    context
        The shared context.

    Returns
    -------
    Response
        `candidates_payload`, or a JSON error as `knowledge_facts`.
    """
    query = _single_query_values(request, _CANDIDATE_QUERY_KEYS)
    cursor_raw = None if query is None else query.get("cursor")
    cursor = canonical_row_id(cursor_raw)
    if query is None or (cursor_raw is not None and cursor is None):
        return _refusal(ErrorCode.INVALID_REQUEST, 400)
    checked = await _readable_guild(guild_id, request, context)
    if isinstance(checked, Response):
        return checked
    canonical, actor, guild = checked
    try:
        view = await context.bot_knowledge.candidate_page(
            guild_id=canonical, actor_user_id=actor, cursor=cursor, limit=CANDIDATE_PAGE_SIZE
        )
    except BotKnowledgeError as exc:
        return _bot_refusal(exc)
    return session_json(request, candidates_payload(guild, view))


@router.get("/guilds/{guild_id}/digest-preview")
async def digest_preview(
    guild_id: str, request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Read only the saved schedule. No caller-supplied target or time range."""
    if request.query_params:
        return _refusal(ErrorCode.INVALID_REQUEST, 400)
    checked = await _readable_guild(guild_id, request, context)
    if isinstance(checked, Response):
        return checked
    canonical, actor, _ = checked
    try:
        view = await context.bot_knowledge.digest_preview(guild_id=canonical, actor_user_id=actor)
    except BotKnowledgeError as exc:
        return _bot_refusal(exc)
    return session_json(request, view)


@router.get("/guilds/{guild_id}/data")
async def knowledge_data(
    guild_id: str, request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Read what Lyvure keeps for a server, for a caller who manages it.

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
        `data_payload`, or a JSON error as `knowledge_facts`.
    """
    if request.query_params:
        return _refusal(ErrorCode.INVALID_REQUEST, 400)
    checked = await _readable_guild(guild_id, request, context)
    if isinstance(checked, Response):
        return checked
    canonical, actor, guild = checked
    try:
        view = await context.bot_knowledge.data(guild_id=canonical, actor_user_id=actor)
    except BotKnowledgeError as exc:
        return _bot_refusal(exc)
    return session_json(request, data_payload(guild, view))


class ConfirmBody(BaseModel):
    """The body of a confirmation: whether a contradiction was explicitly acknowledged."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    acknowledge_contradiction: StrictBool


class DiscardBody(BaseModel):
    """The body of a discard: an empty JSON object."""

    model_config = ConfigDict(extra="forbid", frozen=True)


_Decision = Literal["confirm", "discard"]


async def _decide(
    decision: _Decision,
    guild_id: str,
    pending_id: str,
    request: Request,
    context: ServiceContext,
) -> Response:
    """The shared order of checks of both decisions, cheapest first."""
    refusal = refuse_cross_site_write(request, context.settings.frontend_origin)
    if refusal is not None:
        return _no_store(refusal)
    canonical = canonical_guild_id(guild_id)
    parsed_pending_id = canonical_row_id(pending_id)
    if canonical is None or parsed_pending_id is None or request.query_params:
        return _refusal(ErrorCode.INVALID_REQUEST, 400)
    try:
        raw = await read_bounded_body(request, MAX_DECISION_REQUEST_BYTES)
    except BodyTooLargeError:
        return _refusal(ErrorCode.PAYLOAD_TOO_LARGE, 413)
    parsed = parse_json_object(raw)
    if parsed is None:
        return _refusal(ErrorCode.INVALID_REQUEST, 400)
    try:
        body = ConfirmBody.model_validate(parsed) if decision == "confirm" else None
        if decision == "discard":
            DiscardBody.model_validate(parsed)
    except ValidationError:
        return _refusal(ErrorCode.INVALID_REQUEST, 400)

    try:
        resolved = await resolve_active_session(request, context)
    except DiscordAPIError:
        return _refusal(ErrorCode.DISCORD_UNAVAILABLE, 503)
    if resolved is None:
        return _refusal(ErrorCode.NOT_AUTHENTICATED, 401)
    wait = context.knowledge_limiter.acquire_user(resolved[1].user.id)
    if wait is not None:
        logger.info("Refused a review decision: over the user's limit")
        return _no_store(rate_limited_response(wait))

    caller = await resolve_caller(
        request,
        context,
        max_age_seconds=context.settings.setup_write_permission_max_age_seconds,
    )
    if isinstance(caller, Response):
        return _no_store(caller)
    guild = await managed_guild_with_lyvure(caller, canonical, context)
    if isinstance(guild, Response):
        return _no_store(guild)
    wait = context.knowledge_limiter.acquire_guild(canonical)
    if wait is not None:
        logger.info("Refused a review decision: over the server's limit")
        return _no_store(rate_limited_response(wait))
    if (retired := session_refusal(request)) is not None:
        return retired
    try:
        if body is not None:
            view = await context.bot_knowledge.confirm(
                guild_id=canonical,
                actor_user_id=caller.session.user.id,
                pending_id=parsed_pending_id,
                acknowledge_contradiction=body.acknowledge_contradiction,
            )
        else:
            view = await context.bot_knowledge.discard(
                guild_id=canonical,
                actor_user_id=caller.session.user.id,
                pending_id=parsed_pending_id,
            )
    except BotKnowledgeError as exc:
        return _bot_refusal(exc)
    logger.info("A candidate was decided through the dashboard: %s", decision)
    return session_json(request, {"pending_count": view.pending_count, "fact_id": view.fact_id})


@router.post("/guilds/{guild_id}/candidates/{pending_id}/confirm")
async def confirm_candidate(
    guild_id: str, pending_id: str, request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Confirm one candidate for a caller who manages the server, right now.

    Parameters
    ----------
    guild_id
        The server, in its canonical spelling.
    pending_id
        The candidate, in its canonical spelling.
    request
        The incoming request: ``{"acknowledge_contradiction": bool}`` as JSON.
    context
        The shared context.

    Returns
    -------
    Response
        ``{pending_count, fact_id}``, or a JSON error: 415/403 for a request
        that could have come from another site, 400/413 for a malformed one,
        401, 429 (with Retry-After), 403 `guild_not_manageable`, 404
        `lyvure_not_in_guild`, 409 `candidate_resolved` or
        `contradiction_unconfirmed`, 503 for Discord or the bot
        (`knowledge_disabled`, `review_disabled`, ...).
    """
    return await _decide("confirm", guild_id, pending_id, request, context)


@router.post("/guilds/{guild_id}/candidates/{pending_id}/discard")
async def discard_candidate(
    guild_id: str, pending_id: str, request: Request, context: ServiceContext = Depends(get_context)
) -> Response:
    """Discard one candidate for a caller who manages the server, right now.

    Parameters
    ----------
    guild_id
        The server, in its canonical spelling.
    pending_id
        The candidate, in its canonical spelling.
    request
        The incoming request: ``{}`` as JSON.
    context
        The shared context.

    Returns
    -------
    Response
        ``{pending_count, fact_id: null}``, or a JSON error as
        `confirm_candidate`.
    """
    return await _decide("discard", guild_id, pending_id, request, context)
