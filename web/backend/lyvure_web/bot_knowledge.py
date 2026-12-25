"""The web backend's client for the bot's internal knowledge and review API.

This service never opens Lyvure's database (web/README.md). A server's facts,
its open candidates and its data overview are read, and a candidate is
confirmed or discarded, through six routes on the bot's internal API
(lyvure.knowledge_api in the bot), which apply exactly the rules `/lyvure-facts`
and `/lyvure-pending` apply. The bot is treated as bot_setup treats it: a trusted
peer on the other side of a network hop, whose every answer is validated field
by field before any of it reaches a browser. Texts are cleaned again and
bounded, numbers range-checked, codes checked against closed sets, unknown
fields dropped, and a source link is kept only in its one exact shape, for
this server.

Every failure is a `BotKnowledgeError` carrying one `BotKnowledgeErrorCode`:
the bot's own refusal when it gave a known one, otherwise `unreachable` (no
answer, a timeout, a refused secret, a status that makes no sense),
`unsupported` (an older bot without these routes) or `malformed` (an answer of
the wrong shape).

Imports httpx, pydantic and nothing else from this service.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Final

import httpx
from pydantic import SecretStr

logger = logging.getLogger(__name__)

INTERNAL_KNOWLEDGE_PREFIX: Final = "/internal/v1/guilds"

# The bot's bounds (lyvure.knowledge_api); an answer past them is malformed.
MAX_PAGE_SIZE: Final = 50
MAX_FACT_TEXT_LENGTH: Final = 1000
MAX_REASONING_LENGTH: Final = 600
MAX_HISTORY_LENGTH: Final = 41
MAX_LINKED_FACTS: Final = 50
MAX_PREDECESSOR_IDS: Final = 10
MAX_SEARCH_LENGTH: Final = 100

# The largest ID a browser can hold exactly (2^53 - 1). Fact and candidate IDs
# are SQLite row IDs counted from 1; one past this would be rounded by
# JavaScript, so it is refused rather than shown as another ID.
MAX_ROW_ID: Final = 2**53 - 1

# No server has more facts, candidates or links than this; a count beyond it
# is not an answer.
MAX_COUNT: Final = 10**9

# A retention period, in days, as the bot's settings bound it.
MAX_RETENTION_DAYS: Final = 3650

# Discord's ceiling on channels in one server.
MAX_CHANNELS: Final = 500

# An ISO 8601 timestamp is never longer than this.
MAX_TIMESTAMP_LENGTH: Final = 40

FACT_STATUSES: Final = frozenset({"active", "superseded"})
CATEGORIES: Final = frozenset(
    {"announcement", "rule", "decision", "event", "status_change", "milestone"}
)
RELATIONSHIPS: Final = frozenset({"supersession", "complementary", "contradiction", "independent"})
FACT_FILTERS: Final = frozenset({"active", "superseded", "all"})

_DISCORD_LINK: Final = re.compile(
    r"https://discord\.com/channels/([1-9][0-9]{0,18})/([1-9][0-9]{0,18})/([1-9][0-9]{0,18})"
)
_ELLIPSIS: Final = "…"

# Removed from any text before it leaves this service: format characters
# (bidirectional overrides, zero-width), surrogates, private-use and
# unassigned code points. Control characters and line separators become a
# space.
_DROPPED_CATEGORIES: Final = frozenset({"Cf", "Cs", "Co", "Cn"})
_SPACED_CATEGORIES: Final = frozenset({"Cc", "Zl", "Zp"})


class BotKnowledgeErrorCode(StrEnum):
    """Why reading knowledge or deciding a candidate through the bot did not succeed."""

    # The bot's own refusals (lyvure.knowledge_api.KnowledgeApiErrorCode).
    KNOWLEDGE_DISABLED = "knowledge_disabled"
    REVIEW_DISABLED = "review_disabled"
    INVALID_REQUEST = "invalid_request"
    BOT_NOT_READY = "bot_not_ready"
    LYVURE_NOT_IN_GUILD = "lyvure_not_in_guild"
    GUILD_UNAVAILABLE = "guild_unavailable"
    ACTOR_NOT_MEMBER = "actor_not_member"
    ACTOR_NOT_PERMITTED = "actor_not_permitted"
    PERMISSION_CHECK_FAILED = "permission_check_failed"
    FACT_NOT_FOUND = "fact_not_found"
    CANDIDATE_RESOLVED = "candidate_resolved"
    CONTRADICTION_UNCONFIRMED = "contradiction_unconfirmed"
    BUSY = "busy"
    # This side's own findings.
    UNREACHABLE = "unreachable"
    UNSUPPORTED = "unsupported"
    MALFORMED = "malformed"


_BOT_REFUSALS: Final = frozenset(
    code
    for code in BotKnowledgeErrorCode
    if code
    not in {
        BotKnowledgeErrorCode.UNREACHABLE,
        BotKnowledgeErrorCode.UNSUPPORTED,
        BotKnowledgeErrorCode.MALFORMED,
    }
)


class BotKnowledgeError(Exception):
    """The bot's knowledge could not be read, or a candidate not decided.

    Parameters
    ----------
    code
        Why.
    """

    def __init__(self, code: BotKnowledgeErrorCode) -> None:
        super().__init__(code.value)
        self.code = code


def clean_text(raw: object, limit: int) -> str:
    """Clean a fact's or candidate's text so it is plain, bounded text.

    Parameters
    ----------
    raw
        The text as received.
    limit
        The most characters kept, ellipsis included.

    Returns
    -------
    str
        Without format, surrogate, private-use or unassigned characters;
        control characters and line separators as spaces; stripped; cut to
        `limit` with an ellipsis when longer. Empty for anything but a string.
    """
    if not isinstance(raw, str):
        return ""
    kept: list[str] = []
    for ch in raw:
        category = unicodedata.category(ch)
        if category in _DROPPED_CATEGORIES:
            continue
        kept.append(" " if category in _SPACED_CATEGORIES else ch)
    text = "".join(kept).strip()
    if len(text) <= limit:
        return text
    return text[: limit - len(_ELLIPSIS)].rstrip() + _ELLIPSIS


def source_link(raw: object, guild_id: str) -> str | None:
    """Keep a source link only in its one exact shape, pointing into this server.

    Parameters
    ----------
    raw
        The link the bot sent, or null.
    guild_id
        The server the request was for.

    Returns
    -------
    str or None
        ``https://discord.com/channels/<guild>/<channel>/<message>`` with three
        canonical IDs, the first equal to `guild_id`; None for anything else --
        a link that leads elsewhere is never shown.
    """
    if not isinstance(raw, str):
        return None
    match = _DISCORD_LINK.fullmatch(raw)
    if match is None or match.group(1) != guild_id:
        return None
    return raw


# --- the validated answers ----------------------------------------------------------


@dataclass(frozen=True)
class FactView:
    """One fact as the page shows it."""

    id: int
    content: str
    status: str
    created_at: str
    superseded_at: str | None
    category: str | None
    successor_id: int | None
    predecessor_ids: tuple[int, ...]
    source_url: str | None


@dataclass(frozen=True)
class FactPageView:
    """One page of facts."""

    facts: tuple[FactView, ...]
    next_cursor: int | None


@dataclass(frozen=True)
class FactDetailView:
    """One fact, its replacement history and its linked facts."""

    fact: FactView
    history: tuple[FactView, ...]
    linked: tuple[FactView, ...]


@dataclass(frozen=True)
class RelationshipView:
    """What the supersession judge said about a candidate and an existing fact."""

    kind: str
    reasoning: str


@dataclass(frozen=True)
class CandidateView:
    """One open candidate as the review card shows it."""

    id: int
    content: str
    category: str
    created_at: str
    source_url: str | None
    similar_fact: FactView | None
    relationship: RelationshipView | None


@dataclass(frozen=True)
class CandidatePageView:
    """One page of open candidates and how many are open in all."""

    pending_count: int
    candidates: tuple[CandidateView, ...]
    next_cursor: int | None


@dataclass(frozen=True)
class DecisionView:
    """What a confirmation or discard left behind."""

    pending_count: int
    fact_id: int | None


@dataclass(frozen=True)
class DataView:
    """What Lyvure keeps for a server, in numbers and switches."""

    counts: dict[str, int]
    capture: dict[str, int | bool]
    retention: dict[str, int | bool]
    privacy: dict[str, bool]


_DATA_COUNTS: Final = (
    "facts_active",
    "facts_superseded",
    "links",
    "candidates_open",
    "candidates_confirmed",
    "candidates_discarded",
)
_DATA_CAPTURE_COUNTS: Final = ("extraction_channels", "proactive_channels")
_DATA_CAPTURE_FLAGS: Final = ("digest_on", "onboarding_on")
_DATA_RETENTION_DAYS: Final = (
    "guild_purge_grace_days",
    "proactive_signal_days",
    "ask_member_id_days",
    "onboarding_send_days",
)
_DATA_PRIVACY_FLAGS: Final = (
    "privacy_info",
    "data_deletion",
    "data_export",
    "ai_label",
    "encryption_at_rest",
)


def _malformed(what: str) -> BotKnowledgeError:
    logger.warning("The bot's knowledge answer is malformed: %s", what)
    return BotKnowledgeError(BotKnowledgeErrorCode.MALFORMED)


def _int_in(raw: object, low: int, high: int, what: str) -> int:
    if not isinstance(raw, int) or isinstance(raw, bool) or not low <= raw <= high:
        raise _malformed(what)
    return raw


def _row_id(raw: object, what: str) -> int:
    return _int_in(raw, 1, MAX_ROW_ID, what)


def _optional_row_id(raw: object, what: str) -> int | None:
    return None if raw is None else _row_id(raw, what)


def _bool(raw: object, what: str) -> bool:
    if not isinstance(raw, bool):
        raise _malformed(what)
    return raw


def _timestamp(raw: object, what: str) -> str:
    if not isinstance(raw, str) or len(raw) > MAX_TIMESTAMP_LENGTH:
        raise _malformed(what)
    try:
        return datetime.fromisoformat(raw).isoformat()
    except ValueError as exc:
        raise _malformed(what) from exc


def _object(raw: object, what: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise _malformed(what)
    return raw


def _list_of[Item](
    raw: object, limit: int, parse: Callable[[object], Item], what: str
) -> tuple[Item, ...]:
    if not isinstance(raw, list) or len(raw) > limit:
        raise _malformed(what)
    return tuple(parse(item) for item in raw)


def parse_fact(raw: object, guild_id: str) -> FactView:
    """Validate one fact from the bot.

    Parameters
    ----------
    raw
        The fact object.
    guild_id
        The server the request was for; a source link elsewhere is dropped.

    Returns
    -------
    FactView
        The validated fact.

    Raises
    ------
    BotKnowledgeError
        `malformed` for any field of the wrong type, size or value.
    """
    body = _object(raw, "fact")
    status = body.get("status")
    category = body.get("category")
    if status not in FACT_STATUSES or (category is not None and category not in CATEGORIES):
        raise _malformed("fact status")
    content = body.get("content")
    if not isinstance(content, str):
        raise _malformed("fact content")
    superseded_at = body.get("superseded_at")
    return FactView(
        id=_row_id(body.get("id"), "fact id"),
        content=clean_text(content, MAX_FACT_TEXT_LENGTH),
        status=str(status),
        created_at=_timestamp(body.get("created_at"), "fact time"),
        superseded_at=None if superseded_at is None else _timestamp(superseded_at, "fact time"),
        category=None if category is None else str(category),
        successor_id=_optional_row_id(body.get("successor_id"), "successor"),
        predecessor_ids=_list_of(
            body.get("predecessor_ids"),
            MAX_PREDECESSOR_IDS,
            lambda item: _row_id(item, "predecessor"),
            "predecessors",
        ),
        source_url=source_link(body.get("source_url"), guild_id),
    )


def parse_fact_page(body: dict[str, Any], guild_id: str) -> FactPageView:
    """Validate the bot's answer to a fact page.

    Parameters
    ----------
    body
        The JSON object the bot returned with status 200.
    guild_id
        The server the request was for.

    Returns
    -------
    FactPageView
        The validated page.

    Raises
    ------
    BotKnowledgeError
        `malformed` for any field of the wrong type, size or value.
    """
    return FactPageView(
        facts=_list_of(
            body.get("facts"), MAX_PAGE_SIZE, lambda item: parse_fact(item, guild_id), "facts"
        ),
        next_cursor=_optional_row_id(body.get("next_cursor"), "cursor"),
    )


def parse_fact_detail(body: dict[str, Any], guild_id: str) -> FactDetailView:
    """Validate the bot's answer to one fact.

    Parameters
    ----------
    body
        The JSON object the bot returned with status 200.
    guild_id
        The server the request was for.

    Returns
    -------
    FactDetailView
        The validated fact, history and links.

    Raises
    ------
    BotKnowledgeError
        `malformed` for any field of the wrong type, size or value.
    """
    return FactDetailView(
        fact=parse_fact(body.get("fact"), guild_id),
        history=_list_of(
            body.get("history"),
            MAX_HISTORY_LENGTH,
            lambda item: parse_fact(item, guild_id),
            "history",
        ),
        linked=_list_of(
            body.get("linked"), MAX_LINKED_FACTS, lambda item: parse_fact(item, guild_id), "linked"
        ),
    )


def _parse_relationship(raw: object) -> RelationshipView | None:
    if raw is None:
        return None
    body = _object(raw, "relationship")
    kind = body.get("kind")
    if kind not in RELATIONSHIPS or not isinstance(body.get("reasoning"), str):
        raise _malformed("relationship")
    return RelationshipView(
        kind=str(kind), reasoning=clean_text(body.get("reasoning"), MAX_REASONING_LENGTH)
    )


def parse_candidate(raw: object, guild_id: str) -> CandidateView:
    """Validate one candidate from the bot.

    Parameters
    ----------
    raw
        The candidate object.
    guild_id
        The server the request was for.

    Returns
    -------
    CandidateView
        The validated candidate. A judgement without the fact it is about is
        refused, as the bot never sends one.

    Raises
    ------
    BotKnowledgeError
        `malformed` for any field of the wrong type, size or value.
    """
    body = _object(raw, "candidate")
    category = body.get("category")
    content = body.get("content")
    if category not in CATEGORIES or not isinstance(content, str):
        raise _malformed("candidate")
    similar_raw = body.get("similar_fact")
    similar = None if similar_raw is None else parse_fact(similar_raw, guild_id)
    relationship = _parse_relationship(body.get("relationship"))
    if relationship is not None and similar is None:
        raise _malformed("relationship without a fact")
    return CandidateView(
        id=_row_id(body.get("id"), "candidate id"),
        content=clean_text(content, MAX_FACT_TEXT_LENGTH),
        category=str(category),
        created_at=_timestamp(body.get("created_at"), "candidate time"),
        source_url=source_link(body.get("source_url"), guild_id),
        similar_fact=similar,
        relationship=relationship,
    )


def parse_candidate_page(body: dict[str, Any], guild_id: str) -> CandidatePageView:
    """Validate the bot's answer to a candidate page.

    Parameters
    ----------
    body
        The JSON object the bot returned with status 200.
    guild_id
        The server the request was for.

    Returns
    -------
    CandidatePageView
        The validated page.

    Raises
    ------
    BotKnowledgeError
        `malformed` for any field of the wrong type, size or value.
    """
    return CandidatePageView(
        pending_count=_int_in(body.get("pending_count"), 0, MAX_COUNT, "pending count"),
        candidates=_list_of(
            body.get("candidates"),
            MAX_PAGE_SIZE,
            lambda item: parse_candidate(item, guild_id),
            "candidates",
        ),
        next_cursor=_optional_row_id(body.get("next_cursor"), "cursor"),
    )


def parse_decision(body: dict[str, Any], *, confirmed: bool) -> DecisionView:
    """Validate the bot's answer to a confirmation or a discard.

    Parameters
    ----------
    body
        The JSON object the bot returned with status 200.
    confirmed
        Whether it answers a confirmation, which also names the new fact.

    Returns
    -------
    DecisionView
        The validated answer.

    Raises
    ------
    BotKnowledgeError
        `malformed` for any field of the wrong type or value.
    """
    return DecisionView(
        pending_count=_int_in(body.get("pending_count"), 0, MAX_COUNT, "pending count"),
        fact_id=_row_id(body.get("fact_id"), "fact id") if confirmed else None,
    )


def parse_data(body: dict[str, Any]) -> DataView:
    """Validate the bot's data overview.

    Parameters
    ----------
    body
        The JSON object the bot returned with status 200.

    Returns
    -------
    DataView
        Exactly the known counts, switches and retention periods.

    Raises
    ------
    BotKnowledgeError
        `malformed` for any missing field, or one of the wrong type or range.
    """
    counts = _object(body.get("counts"), "counts")
    capture = _object(body.get("capture"), "capture")
    retention = _object(body.get("retention"), "retention")
    privacy = _object(body.get("privacy"), "privacy")
    parsed_capture: dict[str, int | bool] = {
        key: _int_in(capture.get(key), 0, MAX_CHANNELS, key) for key in _DATA_CAPTURE_COUNTS
    }
    parsed_capture.update({key: _bool(capture.get(key), key) for key in _DATA_CAPTURE_FLAGS})
    parsed_retention: dict[str, int | bool] = {
        key: _int_in(retention.get(key), 1, MAX_RETENTION_DAYS, key) for key in _DATA_RETENTION_DAYS
    }
    parsed_retention["departure_purge_active"] = _bool(
        retention.get("departure_purge_active"), "departure purge"
    )
    return DataView(
        counts={key: _int_in(counts.get(key), 0, MAX_COUNT, key) for key in _DATA_COUNTS},
        capture=parsed_capture,
        retention=parsed_retention,
        privacy={key: _bool(privacy.get(key), key) for key in _DATA_PRIVACY_FLAGS},
    )


# --- the client ----------------------------------------------------------------------


# One embed has at most 25 field names and values plus its frame.
_MAX_PREVIEW_BLOCKS: Final = 2 * 25 + 4
_MAX_PREVIEW_CHARS: Final = 6000


class BotKnowledgeClient:
    """Calls the bot's internal knowledge and review routes with the shared secret.

    Parameters
    ----------
    http
        The shared, bounded httpx client.
    base_url
        The bot's internal API.
    secret
        The shared secret.
    """

    def __init__(self, http: httpx.AsyncClient, *, base_url: str, secret: SecretStr) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._secret = secret

    async def fact_page(
        self,
        *,
        guild_id: str,
        actor_user_id: str,
        status: str,
        query: str | None,
        cursor: int | None,
        limit: int,
    ) -> FactPageView:
        """Read one page of a server's facts on behalf of one user.

        Parameters
        ----------
        guild_id
            The server, already checked by the caller.
        actor_user_id
            The signed-in user; the bot checks their permission itself.
        status
            `active`, `superseded` or `all`.
        query
            A search text, or None.
        cursor
            The last ID of the previous page, or None.
        limit
            The page size.

        Returns
        -------
        FactPageView
            The validated page.

        Raises
        ------
        BotKnowledgeError
            On any failure.
        """
        body = await self._post(
            "/knowledge/facts",
            {
                "guild_id": guild_id,
                "actor_user_id": actor_user_id,
                "status": status,
                "query": query,
                "cursor": cursor,
                "limit": limit,
            },
        )
        return parse_fact_page(body, guild_id)

    async def fact_detail(
        self, *, guild_id: str, actor_user_id: str, fact_id: int
    ) -> FactDetailView:
        """Read one fact with its history and links on behalf of one user.

        Parameters
        ----------
        guild_id
            The server, already checked by the caller.
        actor_user_id
            The signed-in user.
        fact_id
            The fact.

        Returns
        -------
        FactDetailView
            The validated detail.

        Raises
        ------
        BotKnowledgeError
            On any failure, `fact_not_found` included.
        """
        body = await self._post(
            "/knowledge/fact",
            {"guild_id": guild_id, "actor_user_id": actor_user_id, "fact_id": fact_id},
        )
        return parse_fact_detail(body, guild_id)

    async def digest_preview(self, *, guild_id: str, actor_user_id: str) -> dict[str, object]:
        """Accept only a bounded Discord summary of the requested server."""
        body = await self._post(
            "/knowledge/digest-preview",
            {
                "guild_id": guild_id,
                "actor_user_id": actor_user_id,
            },
        )
        blocks, status = body.get("blocks"), body.get("status")
        if (
            body.get("guild_id") != guild_id
            or not isinstance(status, str)
            or status not in {"ready", "plan", "empty", "off", "changed"}
            or not isinstance(blocks, list)
            or bool(blocks) != (status == "ready")
            or len(blocks) > _MAX_PREVIEW_BLOCKS
            or not all(isinstance(item, str) and item.strip() for item in blocks)
            or sum(map(len, blocks)) > _MAX_PREVIEW_CHARS
        ):
            raise _malformed("digest preview")
        return {"guild_id": guild_id, "status": status, "blocks": blocks}

    async def data(self, *, guild_id: str, actor_user_id: str) -> DataView:
        """Read the data overview of a server on behalf of one user.

        Parameters
        ----------
        guild_id
            The server, already checked by the caller.
        actor_user_id
            The signed-in user.

        Returns
        -------
        DataView
            The validated overview.

        Raises
        ------
        BotKnowledgeError
            On any failure.
        """
        body = await self._post(
            "/knowledge/data", {"guild_id": guild_id, "actor_user_id": actor_user_id}
        )
        return parse_data(body)

    async def candidate_page(
        self, *, guild_id: str, actor_user_id: str, cursor: int | None, limit: int
    ) -> CandidatePageView:
        """Read one page of a server's open candidates on behalf of one user.

        Parameters
        ----------
        guild_id
            The server, already checked by the caller.
        actor_user_id
            The signed-in user.
        cursor
            The last ID of the previous page, or None.
        limit
            The page size.

        Returns
        -------
        CandidatePageView
            The validated page.

        Raises
        ------
        BotKnowledgeError
            On any failure.
        """
        body = await self._post(
            "/review/candidates",
            {
                "guild_id": guild_id,
                "actor_user_id": actor_user_id,
                "cursor": cursor,
                "limit": limit,
            },
        )
        return parse_candidate_page(body, guild_id)

    async def confirm(
        self, *, guild_id: str, actor_user_id: str, pending_id: int, acknowledge_contradiction: bool
    ) -> DecisionView:
        """Confirm one candidate on behalf of one user.

        Parameters
        ----------
        guild_id
            The server, already checked by the caller.
        actor_user_id
            The signed-in user; the bot checks their permission itself.
        pending_id
            The candidate.
        acknowledge_contradiction
            Whether the user explicitly confirmed a contradiction.

        Returns
        -------
        DecisionView
            The new fact and how many candidates are still open.

        Raises
        ------
        BotKnowledgeError
            On any failure, `candidate_resolved` and `contradiction_unconfirmed`
            included.
        """
        body = await self._post(
            "/review/confirm",
            {
                "guild_id": guild_id,
                "actor_user_id": actor_user_id,
                "pending_id": pending_id,
                "acknowledge_contradiction": acknowledge_contradiction,
            },
        )
        return parse_decision(body, confirmed=True)

    async def discard(self, *, guild_id: str, actor_user_id: str, pending_id: int) -> DecisionView:
        """Discard one candidate on behalf of one user.

        Parameters
        ----------
        guild_id
            The server, already checked by the caller.
        actor_user_id
            The signed-in user.
        pending_id
            The candidate.

        Returns
        -------
        DecisionView
            How many candidates are still open.

        Raises
        ------
        BotKnowledgeError
            On any failure, `candidate_resolved` included.
        """
        body = await self._post(
            "/review/discard",
            {"guild_id": guild_id, "actor_user_id": actor_user_id, "pending_id": pending_id},
        )
        return parse_decision(body, confirmed=False)

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._http.post(
                f"{self._base_url}{INTERNAL_KNOWLEDGE_PREFIX}{path}",
                json=payload,
                headers={"Authorization": f"Bearer {self._secret.get_secret_value()}"},
            )
        except httpx.HTTPError as exc:
            logger.warning("Could not reach the bot's knowledge API (%s)", type(exc).__name__)
            raise BotKnowledgeError(BotKnowledgeErrorCode.UNREACHABLE) from exc

        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code == 200:
            if not isinstance(body, dict):
                raise _malformed("not an object")
            return body
        if response.status_code == 401:
            logger.error(
                "The bot's internal API refused this service's shared secret: "
                "LYVURE_WEB_BOT_INTERNAL_API_SECRET must equal the bot's INTERNAL_API_SECRET"
            )
            raise BotKnowledgeError(BotKnowledgeErrorCode.UNREACHABLE)
        code = body.get("error") if isinstance(body, dict) else None
        if response.status_code == 404 and code == "not_found":
            # The route itself is missing: a bot older than this service.
            raise BotKnowledgeError(BotKnowledgeErrorCode.UNSUPPORTED)
        for known in _BOT_REFUSALS:
            if code == known.value:
                raise BotKnowledgeError(known)
        logger.warning("The bot's knowledge API answered HTTP %d", response.status_code)
        raise BotKnowledgeError(BotKnowledgeErrorCode.UNREACHABLE)
