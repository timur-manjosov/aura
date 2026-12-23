"""The internal knowledge and review API: what the web dashboard may read and decide.

`/aura-facts list`, `/aura-pending` and the web dashboard are surfaces over ONE
knowledge model. This module is the dashboard's bot half (Stufe 5): six routes
on the internal API (aura.billing.internal_api), behind its shared secret, that
read through the repository's own functions and decide a candidate exactly as
`/aura-pending` does -- `aura.facts_service.confirm_fact` to confirm,
`aura.db.pending_facts.discard_pending_fact` to discard. No rule about facts
is written a second time here.

  POST /internal/v1/guilds/knowledge/facts       -- one page of facts
  POST /internal/v1/guilds/knowledge/fact        -- one fact, its history, its links
  POST /internal/v1/guilds/knowledge/data        -- what Aura keeps, in numbers
  POST /internal/v1/guilds/review/candidates     -- the open candidates, one page
  POST /internal/v1/guilds/review/confirm        -- confirm one candidate
  POST /internal/v1/guilds/review/discard        -- discard one candidate

DARK BY DEFAULT, TWO SWITCHES. INTERNAL_KNOWLEDGE_API_ENABLED opens the four
reads; INTERNAL_REVIEW_API_ENABLED the two writes, which also need the first.
While a switch is off its routes answer `knowledge_disabled` or
`review_disabled` without reading the body (the shared secret is checked
before, by the API's middleware).

THE SECRET IS NEVER ENOUGH. Every request names the Discord user acting, and
this process checks, freshly on every request, that Aura is in the server and
that the user is a member there with Administrator or Manage Server
(aura.internal_access.authorize_manager) -- the permission `/aura-facts` and
`/aura-pending` require. Every statement is scoped by the server of the
checked request: a fact or candidate of another server reads exactly like one
that does not exist.

STRICTER THAN THE COMMAND IN ONE PLACE. A candidate the supersession judge
called a contradiction -- the one case where confirming without looking is
harmful -- is confirmed only when the request carries
`acknowledge_contradiction: true`; otherwise `contradiction_unconfirmed`.
`/aura-pending` relies on its red card instead.

WHAT NEVER LEAVES. No member ID (no author, no `resolved_by_id`), no message
text: a source is a Discord link built from three IDs, or null when the link
was removed by a deletion request. Fact texts are cleaned of control and
format characters and cut to a fixed length. Log lines carry counts and kinds,
never a server, channel, member or fact text.

COST. Nothing here calls a model or claims a ledger slot. Confirming schedules
the same background variant generation as `/aura-pending`
(aura.facts_service), bounded by that call's own daily cap and the cross-guild
budget; the embedding is the one computed when the candidate was staged, so no
CPU-bound work runs on the event loop.

Imports: aiohttp, discord.py, pydantic, fastembed (the type), aura.config,
aura.internal_access, aura.internal_json, aura.db.*, aura.facts_service and
aura.setup_flow (to read the setup). Nothing from aura.commands.
"""

from __future__ import annotations

import asyncio
import logging
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Final, Literal, TypedDict

import aiosqlite
import discord
from aiohttp import web
from fastembed import TextEmbedding
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    ValidationError,
    field_validator,
)

from aura.billing import PlanGate
from aura.config import DataPurgeMode, Settings
from aura.db.connection import utc_now
from aura.db.models import Fact, FactStatus
from aura.db.pending_facts import (
    PendingFact,
    PendingFactAlreadyResolvedError,
    PendingFactNotFoundError,
    PendingFactStatus,
    SupersessionRelationship,
    count_pending_facts,
    count_pending_facts_by_status,
    discard_pending_fact,
    get_confirmed_fact_categories,
    get_pending_fact,
    get_pending_facts,
)
from aura.db.repository import (
    count_guild_facts,
    count_guild_links,
    get_fact_by_id,
    get_fact_page,
    get_facts_by_ids,
    get_linked_facts,
    get_predecessor_ids,
)
from aura.digest.scheduler import preview_digest
from aura.facts_service import confirm_fact
from aura.internal_access import (
    MEMBER_LOOKUP_TIMEOUT_SECONDS,
    AccessRefusal,
    GuildBusyError,
    GuildLocks,
    InternalDiscord,
    authorize_manager,
)
from aura.internal_json import (
    MAX_SQLITE_INTEGER,
    SNOWFLAKE_PATTERN,
    parse_strict_json_object,
    snowflake_to_int,
)
from aura.setup_store import load_current_setup

logger = logging.getLogger(__name__)

KNOWLEDGE_DIGEST_PATH: Final = "/internal/v1/guilds/knowledge/digest-preview"
KNOWLEDGE_FACTS_PATH: Final = "/internal/v1/guilds/knowledge/facts"
KNOWLEDGE_FACT_PATH: Final = "/internal/v1/guilds/knowledge/fact"
KNOWLEDGE_DATA_PATH: Final = "/internal/v1/guilds/knowledge/data"
REVIEW_CANDIDATES_PATH: Final = "/internal/v1/guilds/review/candidates"
REVIEW_CONFIRM_PATH: Final = "/internal/v1/guilds/review/confirm"
REVIEW_DISCARD_PATH: Final = "/internal/v1/guilds/review/discard"

# The largest page either list returns. A page is what one screen shows; the
# bound is what keeps a response small whatever a caller asks for.
MAX_PAGE_SIZE: Final = 50

# The longest search text. A fact is a distilled sentence; a search longer
# than this is not looking for one.
MAX_SEARCH_LENGTH: Final = 100

# How many characters of a fact's or candidate's text leave this process. Every
# distilled candidate is at most 500 (aura.extraction.distiller); a fact typed
# by hand can be up to 4000, and the dashboard shows a summary, not an archive.
MAX_FACT_TEXT_LENGTH: Final = 1000

# The judge's reasoning is capped at 600 characters where it is produced
# (aura.extraction.supersession) and shown at that length by /aura-pending.
MAX_REASONING_LENGTH: Final = 600

# How many facts a fact's history shows before and after it, and how many
# linked facts. Real chains are one or two long; the bounds are what keep a
# hand-edited database from growing a response.
MAX_HISTORY_EACH_WAY: Final = 20
MAX_LINKED_FACTS: Final = 50

# How many predecessor IDs a list entry carries. More than a handful is not a
# history a list row can show; the detail view has the whole chain.
MAX_PREDECESSOR_IDS: Final = 10

# How many knowledge reads may run at once across all servers, so the
# dashboard cannot crowd the one database connection every server shares.
KNOWLEDGE_READ_CONCURRENCY: Final = 4

# The ellipsis appended to a text that was cut.
_ELLIPSIS: Final = "…"

# Removed from any text that leaves this process: format characters
# (bidirectional overrides, zero-width characters), surrogates, private-use and
# unassigned code points. Control characters and line or paragraph separators
# become a space instead, so words on two lines stay two words.
_DROPPED_CATEGORIES: Final = frozenset({"Cf", "Cs", "Co", "Cn"})
_SPACED_CATEGORIES: Final = frozenset({"Cc", "Zl", "Zp"})

# Refused in a search text outright: a control character or a lone surrogate
# is not something a person types, and a lone surrogate cannot be bound as
# SQLite text at all.
_REFUSED_SEARCH_CATEGORIES: Final = frozenset({"Cc", "Cs"})

_DISCORD_MESSAGE_LINK: Final = "https://discord.com/channels/{guild}/{channel}/{message}"

_Snowflake = Annotated[str, StringConstraints(strict=True, pattern=SNOWFLAKE_PATTERN)]
_RowId = Annotated[StrictInt, Field(ge=1, le=MAX_SQLITE_INTEGER)]
_PageSize = Annotated[StrictInt, Field(ge=1, le=MAX_PAGE_SIZE)]


class KnowledgeApiErrorCode(StrEnum):
    """Every error the knowledge and review routes return, each with one meaning."""

    KNOWLEDGE_DISABLED = "knowledge_disabled"
    REVIEW_DISABLED = "review_disabled"
    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    BOT_NOT_READY = "bot_not_ready"
    AURA_NOT_IN_GUILD = "aura_not_in_guild"
    GUILD_UNAVAILABLE = "guild_unavailable"
    ACTOR_NOT_MEMBER = "actor_not_member"
    ACTOR_NOT_PERMITTED = "actor_not_permitted"
    PERMISSION_CHECK_FAILED = "permission_check_failed"
    FACT_NOT_FOUND = "fact_not_found"
    # Unknown, of another server, or already confirmed or discarded: one code,
    # so the answer never says which.
    CANDIDATE_RESOLVED = "candidate_resolved"
    CONTRADICTION_UNCONFIRMED = "contradiction_unconfirmed"
    BUSY = "busy"


ERROR_STATUS: Final[Mapping[KnowledgeApiErrorCode, int]] = {
    KnowledgeApiErrorCode.KNOWLEDGE_DISABLED: 503,
    KnowledgeApiErrorCode.REVIEW_DISABLED: 503,
    KnowledgeApiErrorCode.INVALID_REQUEST: 400,
    KnowledgeApiErrorCode.UNSUPPORTED_MEDIA_TYPE: 415,
    KnowledgeApiErrorCode.PAYLOAD_TOO_LARGE: 413,
    KnowledgeApiErrorCode.BOT_NOT_READY: 503,
    KnowledgeApiErrorCode.AURA_NOT_IN_GUILD: 404,
    KnowledgeApiErrorCode.GUILD_UNAVAILABLE: 503,
    KnowledgeApiErrorCode.ACTOR_NOT_MEMBER: 403,
    KnowledgeApiErrorCode.ACTOR_NOT_PERMITTED: 403,
    KnowledgeApiErrorCode.PERMISSION_CHECK_FAILED: 503,
    KnowledgeApiErrorCode.FACT_NOT_FOUND: 404,
    KnowledgeApiErrorCode.CANDIDATE_RESOLVED: 409,
    KnowledgeApiErrorCode.CONTRADICTION_UNCONFIRMED: 409,
    KnowledgeApiErrorCode.BUSY: 503,
}


def _error(code: KnowledgeApiErrorCode) -> web.Response:
    return web.json_response({"error": code.value}, status=ERROR_STATUS[code])


def _refused(code: KnowledgeApiErrorCode) -> web.Response:
    logger.info("Knowledge request refused: %s", code.value)
    return _error(code)


# --- the wire -------------------------------------------------------------------


class _RequestModel(BaseModel):
    # extra="forbid": a field this API does not know is a caller that disagrees
    # with it about the contract; the answer is a refusal, not a guess.
    model_config = ConfigDict(extra="forbid", frozen=True)

    guild_id: _Snowflake
    actor_user_id: _Snowflake

    @field_validator("guild_id", "actor_user_id")
    @classmethod
    def _fits_the_database(cls, value: str) -> str:
        snowflake_to_int(value)
        return value


FactFilter = Literal["active", "superseded", "all"]

_STATUS_OF_FILTER: Final[Mapping[str, FactStatus | None]] = {
    "active": FactStatus.ACTIVE,
    "superseded": FactStatus.SUPERSEDED,
    "all": None,
}


class FactPageRequest(_RequestModel):
    """Body of POST /guilds/knowledge/facts. Every key is required."""

    status: FactFilter
    query: Annotated[str, StringConstraints(strict=True, max_length=MAX_SEARCH_LENGTH)] | None
    cursor: _RowId | None
    limit: _PageSize

    @field_validator("query")
    @classmethod
    def _plain_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if any(unicodedata.category(ch) in _REFUSED_SEARCH_CATEGORIES for ch in value):
            raise ValueError("a search text must not contain control characters")
        stripped = value.strip()
        return stripped or None


class FactRequest(_RequestModel):
    """Body of POST /guilds/knowledge/fact."""

    fact_id: _RowId


class DataRequest(_RequestModel):
    """Body of POST /guilds/knowledge/data."""


class CandidatePageRequest(_RequestModel):
    """Body of POST /guilds/review/candidates. Every key is required."""

    cursor: _RowId | None
    limit: _PageSize


class ConfirmRequest(_RequestModel):
    """Body of POST /guilds/review/confirm. Every key is required."""

    pending_id: _RowId
    acknowledge_contradiction: StrictBool


class DiscardRequest(_RequestModel):
    """Body of POST /guilds/review/discard."""

    pending_id: _RowId


# --- what leaves this process -------------------------------------------------------


def clean_text(raw: object, limit: int) -> str:
    """Make a fact's or candidate's text safe to hand to another service.

    Parameters
    ----------
    raw
        The stored text; written by a model or a moderator.
    limit
        The most characters returned, ellipsis included.

    Returns
    -------
    str
        Without format (bidirectional, zero-width), surrogate, private-use or
        unassigned characters; control characters and line separators as
        spaces; stripped, and cut to `limit` with an ellipsis when longer.
        Empty when nothing is left.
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


def message_link(guild_id: int, channel_id: int, message_id: int) -> str | None:
    """Return the Discord link of a source message, or None when there is none.

    Parameters
    ----------
    guild_id, channel_id, message_id
        The stored origin reference.

    Returns
    -------
    str or None
        ``https://discord.com/channels/<guild>/<channel>/<message>``, or None
        when the channel or message ID is not a positive ID -- a deletion
        request that kept the fact without its link sets both to 0
        (aura.db.deletion.REMOVED_ID), and a link is never invented.
    """
    if channel_id <= 0 or message_id <= 0 or guild_id <= 0:
        return None
    return _DISCORD_MESSAGE_LINK.format(guild=guild_id, channel=channel_id, message=message_id)


def _iso(value: datetime | None) -> str | None:
    return None if value is None else value.isoformat()


class FactPayload(TypedDict):
    """One fact on the wire."""

    id: int
    content: str
    status: str
    created_at: str
    superseded_at: str | None
    category: str | None
    successor_id: int | None
    predecessor_ids: list[int]
    source_url: str | None


def fact_payload(fact: Fact, *, category: str | None, predecessor_ids: list[int]) -> FactPayload:
    """Serialise one fact for the dashboard.

    Parameters
    ----------
    fact
        The fact.
    category
        What extraction judged it to be, or None for a fact entered by hand.
    predecessor_ids
        The facts it replaced.

    Returns
    -------
    FactPayload
        Its text cleaned and bounded, its status, its timestamps in ISO 8601,
        its neighbours in the replacement chain and its source link. Never the
        author, never the embedding.
    """
    return {
        "id": fact.id,
        "content": clean_text(fact.content, MAX_FACT_TEXT_LENGTH),
        "status": fact.status.value,
        "created_at": fact.created_at.isoformat(),
        "superseded_at": _iso(fact.superseded_at),
        "category": category,
        "successor_id": fact.superseded_by_id,
        "predecessor_ids": predecessor_ids[:MAX_PREDECESSOR_IDS],
        "source_url": message_link(fact.guild_id, fact.channel_id, fact.message_id),
    }


class RelationshipPayload(TypedDict):
    """What the supersession judge said about a candidate and an existing fact."""

    kind: str
    reasoning: str


class CandidatePayload(TypedDict):
    """One open candidate on the wire."""

    id: int
    content: str
    category: str
    created_at: str
    source_url: str | None
    similar_fact: FactPayload | None
    relationship: RelationshipPayload | None


def candidate_payload(candidate: PendingFact, *, similar: FactPayload | None) -> CandidatePayload:
    """Serialise one candidate as `/aura-pending` shows it.

    Parameters
    ----------
    candidate
        The candidate.
    similar
        The existing fact it may restate, already serialised, or None.

    Returns
    -------
    CandidatePayload
        The proposed sentence, its category and source, and -- as in the
        command, only beside a similar fact that still exists -- the judge's
        verdict and reasoning, cleaned and cut to `MAX_REASONING_LENGTH`.
    """
    relationship: RelationshipPayload | None = None
    if similar is not None and candidate.relationship is not None:
        relationship = {
            "kind": candidate.relationship.value,
            "reasoning": clean_text(candidate.relationship_reasoning, MAX_REASONING_LENGTH),
        }
    return {
        "id": candidate.id,
        "content": clean_text(candidate.content, MAX_FACT_TEXT_LENGTH),
        "category": candidate.category.value,
        "created_at": candidate.created_at.isoformat(),
        "source_url": message_link(candidate.guild_id, candidate.channel_id, candidate.message_id),
        "similar_fact": similar,
        "relationship": relationship,
    }


@dataclass(frozen=True)
class DataPolicy:
    """What the data page says about retention and the privacy switches.

    Read from the bot's settings once, at start; never a path, a key or any
    other operator setting.

    Attributes
    ----------
    guild_purge_grace_days
        Days between Aura leaving a server and that server's data being deleted.
    departure_purge_active
        Whether that deletion actually runs (DATA_PURGE_MODE=delete), or is only
        reported.
    proactive_signal_retention_days, ask_member_id_retention_days, \
    onboarding_send_retention_days
        The retention of the three kinds of diagnostic rows.
    privacy_info, data_deletion, data_export, ai_label, encryption_at_rest
        Whether each privacy feature is switched on.
    """

    guild_purge_grace_days: int
    departure_purge_active: bool
    proactive_signal_retention_days: int
    ask_member_id_retention_days: int
    onboarding_send_retention_days: int
    privacy_info: bool
    data_deletion: bool
    data_export: bool
    ai_label: bool
    encryption_at_rest: bool


def data_policy_from_settings(settings: Settings) -> DataPolicy:
    """Read the data page's retention rules and privacy switches from the settings.

    Parameters
    ----------
    settings
        The bot's settings.

    Returns
    -------
    DataPolicy
        Numbers and booleans only.
    """
    return DataPolicy(
        guild_purge_grace_days=settings.guild_purge_grace_days,
        departure_purge_active=settings.data_purge_mode is DataPurgeMode.DELETE,
        proactive_signal_retention_days=settings.proactive_signal_retention_days,
        ask_member_id_retention_days=settings.ask_member_id_retention_days,
        onboarding_send_retention_days=settings.onboarding_send_retention_days,
        privacy_info=settings.privacy_info_enabled,
        data_deletion=settings.data_deletion_enabled,
        data_export=settings.data_export_enabled,
        ai_label=settings.ai_label_enabled,
        encryption_at_rest=settings.database_encryption_key is not None,
    )


# --- the service ----------------------------------------------------------------------


@dataclass
class KnowledgeApi:
    """What the knowledge and review routes need, built once by the bot client.

    Attributes
    ----------
    conn
        The main database.
    client
        The bot's Discord client.
    embedding_model
        Returns the loaded embedding model, or None while the bot is starting;
        `confirm_fact` hands it to the background variant generation.
    knowledge_enabled
        INTERNAL_KNOWLEDGE_API_ENABLED: the four reads.
    review_enabled
        INTERNAL_REVIEW_API_ENABLED: the two writes (with the reads on too).
    policy
        What the data page reports about retention and privacy switches.
    member_lookup_timeout_seconds
        Bound on each permission lookup.
    locks
        The per-server locks of the two writes.
    reading
        Bounds concurrent reads.
    """

    conn: aiosqlite.Connection
    client: InternalDiscord
    embedding_model: Callable[[], TextEmbedding | None]
    knowledge_enabled: bool
    review_enabled: bool
    policy: DataPolicy
    digest_settings: Settings | None = field(default=None, repr=False)
    digest_gate: PlanGate | None = None
    member_lookup_timeout_seconds: float = MEMBER_LOOKUP_TIMEOUT_SECONDS
    locks: GuildLocks = field(default_factory=GuildLocks)
    reading: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(KNOWLEDGE_READ_CONCURRENCY)
    )

    async def fact_page(self, guild_id: int, request: FactPageRequest) -> dict[str, Any]:
        """Read one page of a server's facts.

        Parameters
        ----------
        guild_id
            The server of the checked request.
        request
            The filter, search, cursor and page size.

        Returns
        -------
        dict[str, Any]
            ``facts`` (newest first) and ``next_cursor``: the ID to pass for the
            next page, or None when this was the last.
        """
        async with self.reading:
            facts = await get_fact_page(
                self.conn,
                guild_id=guild_id,
                status=_STATUS_OF_FILTER[request.status],
                contains=request.query,
                before_id=request.cursor,
                limit=request.limit + 1,
                predecessor_limit=MAX_PREDECESSOR_IDS,
            )
            page = facts[: request.limit]
            payloads = [
                fact_payload(row.fact, category=row.category, predecessor_ids=row.predecessor_ids)
                for row in page
            ]
        has_more = len(facts) > request.limit
        return {"facts": payloads, "next_cursor": page[-1].fact.id if has_more and page else None}

    async def fact_detail(self, guild_id: int, fact_id: int) -> dict[str, Any] | None:
        """Read one fact with its replacement history and its linked facts.

        Parameters
        ----------
        guild_id
            The server of the checked request.
        fact_id
            The fact.

        Returns
        -------
        dict[str, Any] or None
            ``fact``, ``history`` (every fact of its replacement chain within
            `MAX_HISTORY_EACH_WAY` steps either way, this one included, oldest
            ID first) and ``linked`` (at most `MAX_LINKED_FACTS`, by ID); None
            when this server has no such fact.
        """
        async with self.reading:
            fact = await get_fact_by_id(self.conn, guild_id=guild_id, fact_id=fact_id)
            if fact is None:
                return None
            history = await self._history(guild_id, fact)
            linked = (await get_linked_facts(self.conn, guild_id=guild_id, fact_id=fact_id))[
                :MAX_LINKED_FACTS
            ]
            payloads = await self._fact_payloads(guild_id, [fact, *history, *linked])
        by_id = {payload["id"]: payload for payload in payloads}
        return {
            "fact": by_id[fact.id],
            "history": [by_id[item.id] for item in sorted(history, key=lambda item: item.id)],
            "linked": [by_id[item.id] for item in linked],
        }

    async def _history(self, guild_id: int, fact: Fact) -> list[Fact]:
        """The fact's replacement chain, bounded each way, the fact itself included."""
        seen: dict[int, Fact] = {fact.id: fact}
        # Forwards: each fact has at most one successor.
        current = fact
        for _ in range(MAX_HISTORY_EACH_WAY):
            successor_id = current.superseded_by_id
            if successor_id is None or successor_id in seen:
                break
            found = await get_facts_by_ids(self.conn, guild_id=guild_id, fact_ids=[successor_id])
            successor = found.get(successor_id)
            if successor is None:
                break
            seen[successor.id] = successor
            current = successor
        # Backwards: a fact may have replaced several; breadth first, bounded.
        frontier = [fact.id]
        added = 0
        while frontier and added < MAX_HISTORY_EACH_WAY:
            predecessors = await get_predecessor_ids(
                self.conn, guild_id=guild_id, fact_ids=frontier
            )
            new_ids = [pid for ids in predecessors.values() for pid in ids if pid not in seen][
                : MAX_HISTORY_EACH_WAY - added
            ]
            if not new_ids:
                break
            found = await get_facts_by_ids(self.conn, guild_id=guild_id, fact_ids=new_ids)
            seen.update(found)
            added += len(found)
            frontier = list(found)
        return list(seen.values())

    async def _fact_payloads(self, guild_id: int, facts: list[Fact]) -> list[FactPayload]:
        if not facts:
            return []
        categories = await get_confirmed_fact_categories(self.conn, guild_id=guild_id)
        predecessors = await get_predecessor_ids(
            self.conn, guild_id=guild_id, fact_ids=[fact.id for fact in facts]
        )
        return [
            fact_payload(
                fact,
                category=(category.value if (category := categories.get(fact.id)) else None),
                predecessor_ids=predecessors.get(fact.id, []),
            )
            for fact in facts
        ]

    async def candidate_page(self, guild_id: int, request: CandidatePageRequest) -> dict[str, Any]:
        """Read one page of a server's open candidates, oldest first.

        Parameters
        ----------
        guild_id
            The server of the checked request.
        request
            The cursor and page size.

        Returns
        -------
        dict[str, Any]
            ``pending_count`` (every open candidate of the server),
            ``candidates`` and ``next_cursor``.
        """
        async with self.reading:
            candidates = await get_pending_facts(
                self.conn, guild_id=guild_id, limit=request.limit + 1, after_id=request.cursor
            )
            page = candidates[: request.limit]
            similar_ids = [c.similar_fact_id for c in page if c.similar_fact_id is not None]
            similar_facts = await get_facts_by_ids(
                self.conn, guild_id=guild_id, fact_ids=similar_ids
            )
            similar_payloads = {
                payload["id"]: payload
                for payload in await self._fact_payloads(guild_id, list(similar_facts.values()))
            }
            remaining = await count_pending_facts(self.conn, guild_id=guild_id)
        has_more = len(candidates) > request.limit
        return {
            "pending_count": remaining,
            "candidates": [
                candidate_payload(
                    candidate,
                    similar=(
                        similar_payloads.get(candidate.similar_fact_id)
                        if candidate.similar_fact_id is not None
                        else None
                    ),
                )
                for candidate in page
            ],
            "next_cursor": page[-1].id if has_more and page else None,
        }

    async def data_overview(self, guild: discord.Guild) -> dict[str, Any]:
        """Count what Aura keeps for a server, and report the retention rules.

        Parameters
        ----------
        guild
            The server of the checked request.

        Returns
        -------
        dict[str, Any]
            ``counts`` (facts by status, links, candidates by status),
            ``capture`` (in how many channels learning and proactive answers
            are on, whether the digest and the welcome are), ``retention`` and
            ``privacy`` (each switch as true or false).
        """
        async with self.reading:
            facts = await count_guild_facts(self.conn, guild.id)
            links = await count_guild_links(self.conn, guild.id)
            candidates = await count_pending_facts_by_status(self.conn, guild_id=guild.id)
            setup = await load_current_setup(
                self.conn,
                guild_id=guild.id,
                channel_ids=[channel.id for channel in guild.text_channels],
            )
        policy = self.policy
        return {
            "counts": {
                "facts_active": facts[FactStatus.ACTIVE],
                "facts_superseded": facts[FactStatus.SUPERSEDED],
                "links": links,
                "candidates_open": candidates[PendingFactStatus.PENDING],
                "candidates_confirmed": candidates[PendingFactStatus.CONFIRMED],
                "candidates_discarded": candidates[PendingFactStatus.DISCARDED],
            },
            "capture": {
                "extraction_channels": len(setup.extraction_channel_ids),
                "proactive_channels": len(setup.proactive_channel_ids),
                "digest_on": setup.digest_channel_id is not None,
                "onboarding_on": setup.onboarding_channel_id is not None,
            },
            "retention": {
                "guild_purge_grace_days": policy.guild_purge_grace_days,
                "departure_purge_active": policy.departure_purge_active,
                "proactive_signal_days": policy.proactive_signal_retention_days,
                "ask_member_id_days": policy.ask_member_id_retention_days,
                "onboarding_send_days": policy.onboarding_send_retention_days,
            },
            "privacy": {
                "privacy_info": policy.privacy_info,
                "data_deletion": policy.data_deletion,
                "data_export": policy.data_export,
                "ai_label": policy.ai_label,
                "encryption_at_rest": policy.encryption_at_rest,
            },
        }


# --- the routes --------------------------------------------------------------------------


@dataclass(frozen=True)
class _KnowledgeRoutes:
    api: KnowledgeApi | None


_KNOWLEDGE_ROUTES = web.AppKey("knowledge_routes", _KnowledgeRoutes)


async def _read_body(request: web.Request) -> dict[str, Any] | KnowledgeApiErrorCode:
    if request.content_type != "application/json":
        return KnowledgeApiErrorCode.UNSUPPORTED_MEDIA_TYPE
    try:
        raw = await request.read()
    except web.HTTPRequestEntityTooLarge:
        return KnowledgeApiErrorCode.PAYLOAD_TOO_LARGE
    parsed = parse_strict_json_object(raw)
    return KnowledgeApiErrorCode.INVALID_REQUEST if parsed is None else parsed


def _api(request: web.Request, *, write: bool) -> KnowledgeApi | KnowledgeApiErrorCode:
    api = request.app[_KNOWLEDGE_ROUTES].api
    if api is None or not api.knowledge_enabled:
        return KnowledgeApiErrorCode.KNOWLEDGE_DISABLED
    if write and not api.review_enabled:
        return KnowledgeApiErrorCode.REVIEW_DISABLED
    return api


async def _checked[RequestT: _RequestModel](
    request: web.Request, model: type[RequestT], *, write: bool
) -> tuple[KnowledgeApi, RequestT, discord.Guild] | web.Response:
    """Switch, body, shape, then the actor's permission -- in that order."""
    api = _api(request, write=write)
    if isinstance(api, KnowledgeApiErrorCode):
        return _error(api)
    body = await _read_body(request)
    if isinstance(body, KnowledgeApiErrorCode):
        return _error(body)
    try:
        parsed = model.model_validate(body)
    except ValidationError:
        return _error(KnowledgeApiErrorCode.INVALID_REQUEST)
    guild = await authorize_manager(
        api.client,
        guild_id=int(parsed.guild_id),
        actor_user_id=int(parsed.actor_user_id),
        timeout_seconds=api.member_lookup_timeout_seconds,
    )
    if isinstance(guild, AccessRefusal):
        return _refused(KnowledgeApiErrorCode(guild.value))
    return api, parsed, guild


async def _handle_facts(request: web.Request) -> web.Response:
    checked = await _checked(request, FactPageRequest, write=False)
    if isinstance(checked, web.Response):
        return checked
    api, parsed, guild = checked
    return web.json_response(await api.fact_page(guild.id, parsed))


async def _handle_fact(request: web.Request) -> web.Response:
    checked = await _checked(request, FactRequest, write=False)
    if isinstance(checked, web.Response):
        return checked
    api, parsed, guild = checked
    detail = await api.fact_detail(guild.id, parsed.fact_id)
    if detail is None:
        return _error(KnowledgeApiErrorCode.FACT_NOT_FOUND)
    return web.json_response(detail)


async def _handle_digest_preview(request: web.Request) -> web.Response:
    """Expose the private projection only through authorized knowledge reads."""
    checked = await _checked(request, _RequestModel, write=False)
    if isinstance(checked, web.Response):
        return checked
    api, _, guild = checked
    if api.digest_settings is None or api.digest_gate is None:
        return _error(KnowledgeApiErrorCode.KNOWLEDGE_DISABLED)
    async with api.reading:
        preview = await preview_digest(
            api.conn,
            guild=guild,
            plan_gate=api.digest_gate,
            settings=api.digest_settings,
            now=utc_now(),
        )
    return web.json_response(
        {"guild_id": str(guild.id), "status": preview.status, "blocks": preview.blocks()},
        headers={"Cache-Control": "no-store"},
    )


async def _handle_data(request: web.Request) -> web.Response:
    checked = await _checked(request, DataRequest, write=False)
    if isinstance(checked, web.Response):
        return checked
    api, _, guild = checked
    return web.json_response(await api.data_overview(guild))


async def _handle_candidates(request: web.Request) -> web.Response:
    checked = await _checked(request, CandidatePageRequest, write=False)
    if isinstance(checked, web.Response):
        return checked
    api, parsed, guild = checked
    return web.json_response(await api.candidate_page(guild.id, parsed))


async def _handle_confirm(request: web.Request) -> web.Response:
    checked = await _checked(request, ConfirmRequest, write=True)
    if isinstance(checked, web.Response):
        return checked
    api, parsed, guild = checked
    try:
        async with api.locks.hold(guild.id):
            return await _confirm_locked(api, guild.id, parsed)
    except GuildBusyError:
        return _refused(KnowledgeApiErrorCode.BUSY)


async def _confirm_locked(api: KnowledgeApi, guild_id: int, parsed: ConfirmRequest) -> web.Response:
    candidate = await get_pending_fact(api.conn, guild_id=guild_id, pending_id=parsed.pending_id)
    if candidate is None or candidate.status is not PendingFactStatus.PENDING:
        return _refused(KnowledgeApiErrorCode.CANDIDATE_RESOLVED)
    if (
        candidate.relationship is SupersessionRelationship.CONTRADICTION
        and not parsed.acknowledge_contradiction
    ):
        return _refused(KnowledgeApiErrorCode.CONTRADICTION_UNCONFIRMED)
    model = api.embedding_model()
    if model is None:
        return _refused(KnowledgeApiErrorCode.BOT_NOT_READY)
    try:
        fact = await confirm_fact(
            api.conn,
            model,
            guild_id=guild_id,
            pending_id=parsed.pending_id,
            resolved_by_id=int(parsed.actor_user_id),
        )
    except (PendingFactAlreadyResolvedError, PendingFactNotFoundError):
        # A decision made in Discord between the check above and the guarded
        # UPDATE: nothing was written by this call.
        return _refused(KnowledgeApiErrorCode.CANDIDATE_RESOLVED)
    logger.info(
        "Candidate confirmed through the web dashboard (%s)",
        candidate.relationship.value if candidate.relationship else "no judgement",
    )
    remaining = await count_pending_facts(api.conn, guild_id=guild_id)
    return web.json_response({"fact_id": fact.id, "pending_count": remaining})


async def _handle_discard(request: web.Request) -> web.Response:
    checked = await _checked(request, DiscardRequest, write=True)
    if isinstance(checked, web.Response):
        return checked
    api, parsed, guild = checked
    try:
        async with api.locks.hold(guild.id):
            try:
                await discard_pending_fact(
                    api.conn,
                    guild_id=guild.id,
                    pending_id=parsed.pending_id,
                    resolved_by_id=int(parsed.actor_user_id),
                )
            except (PendingFactAlreadyResolvedError, PendingFactNotFoundError):
                return _refused(KnowledgeApiErrorCode.CANDIDATE_RESOLVED)
            remaining = await count_pending_facts(api.conn, guild_id=guild.id)
    except GuildBusyError:
        return _refused(KnowledgeApiErrorCode.BUSY)
    logger.info("Candidate discarded through the web dashboard")
    return web.json_response({"pending_count": remaining})


def register_knowledge_routes(app: web.Application, api: KnowledgeApi | None) -> None:
    """Add the six knowledge and review routes to the internal API application.

    Parameters
    ----------
    app
        The internal API application, already behind its authentication
        middleware.
    api
        The knowledge service, or None -- every route then answers
        `knowledge_disabled`, as it does while `api.knowledge_enabled` is False.

    Returns
    -------
    None
    """
    app[_KNOWLEDGE_ROUTES] = _KnowledgeRoutes(api)
    app.router.add_post(KNOWLEDGE_FACTS_PATH, _handle_facts)
    app.router.add_post(KNOWLEDGE_FACT_PATH, _handle_fact)
    app.router.add_post(KNOWLEDGE_DATA_PATH, _handle_data)
    app.router.add_post(KNOWLEDGE_DIGEST_PATH, _handle_digest_preview)
    app.router.add_post(REVIEW_CANDIDATES_PATH, _handle_candidates)
    app.router.add_post(REVIEW_CONFIRM_PATH, _handle_confirm)
    app.router.add_post(REVIEW_DISCARD_PATH, _handle_discard)
