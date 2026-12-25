"""The internal setup API: how the web dashboard reads and changes a server's setup.

`/lyvure-setup` (lyvure.commands.setup) and the web dashboard are two surfaces over
ONE setup logic. This module is the second surface's bot half: three routes on
the internal API (lyvure.billing.internal_api), behind its shared secret, that
call exactly the functions the assistant calls -- `load_current_setup`,
`compute_changes`, `check_changes`, `apply_setup`,
`channel_problems`, the plan's capability rules and
`post_capture_notice_once`. No setup rule is written a second time here.

  POST /internal/v1/guilds/setup/overview -- plan and feature counts only
  POST /internal/v1/guilds/setup/state  -- the server's setup, its text
                                           channels with the problems Lyvure
                                           has in each, the plan, a revision
  POST /internal/v1/guilds/setup/apply  -- change the setup to a desired
                                           state, if the revision still holds

DARK BY DEFAULT. All routes answer `setup_disabled` until
INTERNAL_SETUP_API_ENABLED is set; the shared secret is checked before that
(by the API's middleware), and the body is not read while it is off.

THE SECRET IS NEVER ENOUGH TO WRITE FOR SOMEONE. Every request names the
Discord user acting, and this process checks -- itself, on every request, with
a fresh member lookup for individual reads and changes and gateway
permissions or a lookup for overview badges -- that Lyvure is in the server and that this user is a
member there with Administrator or Manage Server. A lookup that fails for any
reason refuses. What remains (whoever holds the secret can name a real admin)
is recorded in CLAUDE.md, beside the billing API's own residual.

NEVER OVERWRITE WHAT SOMEONE ELSE CHANGED. The state carries a revision, a
hash of the canonical state. Applying re-reads the state and refuses with
`stale_revision` when it no longer matches, so a change made in Discord (the
assistant, `/lyvure-config`, ...) after the page was loaded is never silently
replaced. Applies for one server are serialised by a per-server lock whose
wait is bounded and whose table is bounded.

Every error is a code from `SetupApiErrorCode`, never an exception text. Log
lines carry counts and change kinds, never a server, channel or member ID or
name (P7a).

Imports: aiohttp, discord.py, pydantic, lyvure.setup_flow, lyvure.setup_discord,
lyvure.internal_access (the actor check and the per-server locks, shared with
lyvure.knowledge_api),
lyvure.privacy.notices, lyvure.billing.plan_gate (the type), lyvure.digest.intervals,
lyvure.db.digest_config (its bounds) and lyvure.internal_json. Nothing from lyvure.commands and nothing that calls a
model.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import unicodedata
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any, Final, TypedDict

import aiosqlite
import discord
from aiohttp import web
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    ValidationError,
    field_validator,
)

from lyvure.billing.entitlement import PlanBasis
from lyvure.billing.plan_gate import PlanGate
from lyvure.config import Settings
from lyvure.db.connection import connection_lock, utc_now
from lyvure.db.digest_config import MAX_INTERVAL_SECONDS, MIN_INTERVAL_SECONDS
from lyvure.db.guild_locale import effective_locale
from lyvure.digest.intervals import DigestInterval
from lyvure.i18n import SUPPORTED_LOCALES
from lyvure.internal_access import (
    MEMBER_LOOKUP_TIMEOUT_SECONDS,
    AccessRefusal,
    GuildBusyError,
    GuildLocks,
    InternalDiscord,
    authorize_manager,
    managed_servers,
)
from lyvure.internal_json import SNOWFLAKE_PATTERN, parse_strict_json_object, snowflake_to_int
from lyvure.internal_lifetime import ListenerState
from lyvure.plans.setup_rules import SetupPlan, plan_for_setup
from lyvure.privacy.notices import post_capture_notice_once
from lyvure.setup_discord import CHANNEL_BATCH, channel_facts, read_channel_facts
from lyvure.setup_flow import (
    ApplyOutcome,
    ChangeKind,
    ChangeStatus,
    ChannelFacts,
    Feature,
    PlanRefusal,
    SetupChange,
    SetupState,
    channel_problems,
    compute_changes,
)
from lyvure.setup_health import (
    HealthReadings,
    configured_channels,
    read_health_locked,
    server_health,
)
from lyvure.setup_store import (
    active_feature_counts,
    apply_setup,
    load_current_setup,
    load_current_setup_locked,
)

logger = logging.getLogger(__name__)

SETUP_OVERVIEW_PATH: Final = "/internal/v1/guilds/setup/overview"
OVERVIEW_LIMIT: Final = 12
SETUP_STATE_PATH: Final = "/internal/v1/guilds/setup/state"
SETUP_APPLY_PATH: Final = "/internal/v1/guilds/setup/apply"

# Discord's own ceiling on channels in one server. A desired state naming more
# channels than a server can have is not a request a page can produce.
MAX_SETUP_CHANNELS: Final = 500

# Discord caps a channel name at 100 characters. Anything longer is cut, so a
# malformed name cannot grow a response.
MAX_CHANNEL_NAME_LENGTH: Final = 100

# A revision is a SHA-256 digest in lower-case hex.
REVISION_PATTERN: Final = r"^[0-9a-f]{64}$"

# Bound permission and channel projections independently of the single DB queue.
SETUP_API_LOAD_CONCURRENCY: Final = 2

# Unicode categories removed from a channel name before it leaves this
# process: control characters, format characters (bidirectional overrides,
# zero-width characters), surrogates, private-use and unassigned code points.
_STRIPPED_CATEGORIES: Final = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})

_Snowflake = Annotated[str, StringConstraints(strict=True, pattern=SNOWFLAKE_PATTERN)]
_Revision = Annotated[str, StringConstraints(strict=True, pattern=REVISION_PATTERN)]
_ChannelList = Annotated[list[_Snowflake], Field(max_length=MAX_SETUP_CHANNELS)]


class SetupApiErrorCode(StrEnum):
    """Every error the setup routes return, each with one meaning."""

    SETUP_DISABLED = "setup_disabled"
    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    BOT_NOT_READY = "bot_not_ready"
    LYVURE_NOT_IN_GUILD = "lyvure_not_in_guild"
    GUILD_UNAVAILABLE = "guild_unavailable"
    ACTOR_NOT_MEMBER = "actor_not_member"
    ACTOR_NOT_PERMITTED = "actor_not_permitted"
    PERMISSION_CHECK_FAILED = "permission_check_failed"
    STALE_REVISION = "stale_revision"
    PRO_REQUIRED = "pro_required"
    CAPTURE_CHANNEL_LIMIT = "capture_channel_limit"
    BUSY = "busy"


ERROR_STATUS: Final[Mapping[SetupApiErrorCode, int]] = {
    SetupApiErrorCode.SETUP_DISABLED: 503,
    SetupApiErrorCode.INVALID_REQUEST: 400,
    SetupApiErrorCode.UNSUPPORTED_MEDIA_TYPE: 415,
    SetupApiErrorCode.PAYLOAD_TOO_LARGE: 413,
    SetupApiErrorCode.BOT_NOT_READY: 503,
    SetupApiErrorCode.LYVURE_NOT_IN_GUILD: 404,
    SetupApiErrorCode.GUILD_UNAVAILABLE: 503,
    SetupApiErrorCode.ACTOR_NOT_MEMBER: 403,
    SetupApiErrorCode.ACTOR_NOT_PERMITTED: 403,
    SetupApiErrorCode.PERMISSION_CHECK_FAILED: 503,
    SetupApiErrorCode.STALE_REVISION: 409,
    SetupApiErrorCode.PRO_REQUIRED: 403,
    SetupApiErrorCode.CAPTURE_CHANNEL_LIMIT: 403,
    SetupApiErrorCode.BUSY: 503,
}


def _error(code: SetupApiErrorCode) -> web.Response:
    return web.json_response({"error": code.value}, status=ERROR_STATUS[code])


# --- the wire -------------------------------------------------------------------


class _RequestModel(BaseModel):
    # extra="forbid": a field this API does not know is a caller that disagrees
    # with it about the contract; the answer is a refusal, not a guess.
    model_config = ConfigDict(extra="forbid", frozen=True)


def _fits(value: str | None) -> str | None:
    if value is not None:
        snowflake_to_int(value)
    return value


class OverviewRequest(_RequestModel):
    """The same bounded set of cards as the setup overview."""

    actor_user_id: _Snowflake
    guild_ids: Annotated[list[_Snowflake], Field(min_length=1, max_length=OVERVIEW_LIMIT)]

    @field_validator("actor_user_id")
    @classmethod
    def _actor(cls, value: str) -> str:
        _fits(value)
        return value

    @field_validator("guild_ids")
    @classmethod
    def _distinct(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("Duplicate overview entry")
        for value in values:
            _fits(value)
        return values


class SetupStateRequest(_RequestModel):
    """Body of POST /guilds/setup/state."""

    guild_id: _Snowflake
    actor_user_id: _Snowflake

    @field_validator("guild_id", "actor_user_id")
    @classmethod
    def _fits_the_database(cls, value: str) -> str:
        _fits(value)
        return value


class DesiredSetup(_RequestModel):
    """The desired settings and optional server language from the dashboard."""

    extraction_channel_ids: _ChannelList
    proactive_channel_ids: _ChannelList
    digest_channel_id: _Snowflake | None
    # Bounded by what the database accepts, so a stored cadence can always be
    # sent back unchanged; whether a NEW cadence is acceptable is decided by
    # DigestInterval, exactly as in the assistant (_new_interval_is_allowed).
    digest_interval_seconds: Annotated[
        StrictInt, Field(ge=MIN_INTERVAL_SECONDS, le=MAX_INTERVAL_SECONDS)
    ]
    onboarding_channel_id: _Snowflake | None
    locale: str | None = None

    @field_validator("locale")
    @classmethod
    def _supported_locale(cls, value: str | None) -> str | None:
        if value is not None and value not in SUPPORTED_LOCALES:
            raise ValueError("Unsupported server language")
        return value

    @field_validator("extraction_channel_ids", "proactive_channel_ids")
    @classmethod
    def _distinct_and_representable(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("a channel must not be listed twice")
        for channel_id in value:
            _fits(channel_id)
        return value

    @field_validator("digest_channel_id", "onboarding_channel_id")
    @classmethod
    def _optional_fits_the_database(cls, value: str | None) -> str | None:
        return _fits(value)

    def to_state(self) -> SetupState:
        """Return the desired state as the setup logic's own type.

        Returns
        -------
        SetupState
            Snowflakes parsed to ints; validation already happened here.
        """
        return SetupState(
            extraction_channel_ids=frozenset(int(cid) for cid in self.extraction_channel_ids),
            proactive_channel_ids=frozenset(int(cid) for cid in self.proactive_channel_ids),
            digest_channel_id=_optional_int(self.digest_channel_id),
            digest_interval_seconds=self.digest_interval_seconds,
            onboarding_channel_id=_optional_int(self.onboarding_channel_id),
            locale=self.locale,
        )


class SetupApplyRequest(_RequestModel):
    """Body of POST /guilds/setup/apply. Every key is required."""

    guild_id: _Snowflake
    actor_user_id: _Snowflake
    expected_revision: _Revision
    desired: DesiredSetup

    @field_validator("guild_id", "actor_user_id")
    @classmethod
    def _fits_the_database(cls, value: str) -> str:
        _fits(value)
        return value


def _optional_int(value: str | None) -> int | None:
    return None if value is None else int(value)


class SetupStatePayload(TypedDict):
    """A `SetupState` on the wire: IDs as strings, channel lists sorted."""

    extraction_channel_ids: list[str]
    proactive_channel_ids: list[str]
    digest_channel_id: str | None
    digest_interval_seconds: int
    onboarding_channel_id: str | None
    locale: str | None


def _sorted_ids(ids: frozenset[int]) -> list[str]:
    return [str(channel_id) for channel_id in sorted(ids)]


def _optional_id(value: int | None) -> str | None:
    return None if value is None else str(value)


def state_payload(state: SetupState) -> SetupStatePayload:
    """Serialise a server's setup for the wire.

    Parameters
    ----------
    state
        The setup.

    Returns
    -------
    SetupStatePayload
        Snowflakes as strings (they exceed JavaScript's 2^53), channel lists
        sorted by ID, so one state has exactly one serialisation.
    """
    return {
        "extraction_channel_ids": _sorted_ids(state.extraction_channel_ids),
        "proactive_channel_ids": _sorted_ids(state.proactive_channel_ids),
        "digest_channel_id": _optional_id(state.digest_channel_id),
        "digest_interval_seconds": state.digest_interval_seconds,
        "onboarding_channel_id": _optional_id(state.onboarding_channel_id),
        "locale": state.locale if state.locale in SUPPORTED_LOCALES else None,
    }


def state_revision(state: SetupState) -> str:
    """Return the revision of a setup: a hash of its canonical serialisation.

    Parameters
    ----------
    state
        The setup.

    Returns
    -------
    str
        64 lower-case hex digits. Equal states give equal revisions, and any
        change to a feature or the server language yields a new revision.

    Notes
    -----
    Derived from the state itself rather than stored, so no table and no
    migration is needed, and a change made through any path -- the assistant,
    an expert command, a hand edit -- changes it.
    """
    # Existing unmodified setups keep their pre-language revision.
    values: dict[str, object] = dict(state_payload(state))
    if state.locale is None:
        values.pop("locale")
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def clean_channel_name(raw: object) -> str:
    """Make a channel name safe to hand to another service as plain text.

    Parameters
    ----------
    raw
        The name discord.py reports; user-controlled text.

    Returns
    -------
    str
        The name without control, format (bidirectional, zero-width),
        surrogate, private-use or unassigned characters, stripped and cut to
        `MAX_CHANNEL_NAME_LENGTH` characters. Empty when nothing is left; the
        dashboard then shows the channel by its ID.
    """
    if not isinstance(raw, str):
        return ""
    kept = "".join(ch for ch in raw if unicodedata.category(ch) not in _STRIPPED_CATEGORIES)
    return kept.strip()[:MAX_CHANNEL_NAME_LENGTH]


class ChannelPayload(TypedDict):
    """One text channel the dashboard may offer, and what stops each feature there."""

    id: str
    name: str
    kind: str
    problems: Mapping[str, tuple[str, ...]]


async def channel_payloads(
    channels: list[discord.TextChannel], facts: Mapping[int, ChannelFacts]
) -> list[ChannelPayload]:
    """Describe text channels using the same snapshot as the server check.

    Notes
    -----
    Keep Discord order and yield between batches of permission summaries.
    The input is capped by the state handler. Reuse equal permission
    summaries only within this request. ChannelFacts contains booleans
    only, so the number of summaries is bounded independently of guild size.
    """
    grouped: dict[ChannelFacts | None, Mapping[str, tuple[str, ...]]] = {}
    payloads: list[ChannelPayload] = []
    for index, channel in enumerate(channels):
        if index and index % CHANNEL_BATCH == 0:
            await asyncio.sleep(0)
        permissions = facts.get(channel.id)
        if permissions not in grouped:
            grouped[permissions] = {
                feature.value: tuple(p.value for p in channel_problems(permissions, feature))
                for feature in Feature
            }
        payloads.append(
            {
                "id": str(channel.id),
                "name": clean_channel_name(getattr(channel, "name", None)),
                "kind": "news" if channel.type is discord.ChannelType.news else "text",
                "problems": grouped[permissions],
            }
        )
    return payloads


# --- authorisation ----------------------------------------------------------------

# The Discord client's part these routes use; shared with lyvure.knowledge_api.
SetupDiscord = InternalDiscord


async def authorize_actor(
    client: SetupDiscord, *, guild_id: int, actor_user_id: int, timeout_seconds: float
) -> discord.Guild | SetupApiErrorCode:
    """Check, now, that Lyvure is in the server and the actor may manage it.

    Parameters
    ----------
    client
        The bot's Discord client.
    guild_id
        The server.
    actor_user_id
        The Discord user the web dashboard says is acting.
    timeout_seconds
        The longest the member lookup may take.

    Returns
    -------
    discord.Guild or SetupApiErrorCode
        The server when every check passes; otherwise why not. Never raises.

    Notes
    -----
    `lyvure.internal_access.authorize_manager` decides; this only names its
    refusal in this API's own codes, which carry the same values.
    """
    result = await authorize_manager(
        client, guild_id=guild_id, actor_user_id=actor_user_id, timeout_seconds=timeout_seconds
    )
    if isinstance(result, AccessRefusal):
        return SetupApiErrorCode(result.value)
    return result


# --- the service ----------------------------------------------------------------------


@dataclass
class SetupApi:
    """What the setup routes need, built once by the bot client.

    Attributes
    ----------
    conn
        The main database.
    gate
        The plan gate (the same one every Pro trigger asks).
    client
        The bot's Discord client.
    enabled
        INTERNAL_SETUP_API_ENABLED. False makes all routes answer
        `setup_disabled` without reading the body.
    capture_notice
        PRIVACY_INFO_ENABLED: whether a channel whose learning is switched on
        gets the P7a notice, exactly as through `/lyvure-config`.
    member_lookup_timeout_seconds
        Bound on each permission lookup.
    locks
        The per-server locks.
    loading
        Bounds concurrent channel projections.
    notice_tasks
        Capture notices still being posted (kept so they are not collected).
    """

    conn: aiosqlite.Connection
    gate: PlanGate
    client: SetupDiscord
    enabled: bool
    capture_notice: bool
    settings: Settings | None = None
    intents: discord.Intents | None = None
    member_lookup_timeout_seconds: float = MEMBER_LOOKUP_TIMEOUT_SECONDS
    locks: GuildLocks = field(default_factory=GuildLocks)
    loading: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(SETUP_API_LOAD_CONCURRENCY)
    )
    notice_tasks: set[asyncio.Task[None]] = field(default_factory=set)

    async def read_state(self, guild: discord.Guild) -> SetupState:
        """Read a server's setup exactly as the assistant does.

        Parameters
        ----------
        guild
            The server.

        Returns
        -------
        SetupState
            The complete setup, including any channels that no longer exist.
        """
        return await load_current_setup(self.conn, guild_id=guild.id)

    async def dashboard_snapshot(
        self, guild: discord.Guild
    ) -> tuple[SetupState, SetupPlan, HealthReadings | None]:
        """Read one revision, plan and optional diagnosis in the same writer turn.

        Notes
        -----
        A second wait under the channel semaphore serializes unrelated servers
        during join bursts and can mix revisions. Keep Discord work outside.
        """
        async with connection_lock(self.conn):
            state = await load_current_setup_locked(self.conn, guild.id)
            decision = plan_for_setup(
                self.gate, guild_id=guild.id, enabled=state.extraction_channel_ids
            )
            readings = None
            if self.settings is not None and self.intents is not None:
                try:
                    readings = await read_health_locked(
                        self.conn,
                        guild_id=guild.id,
                        gate=self.gate,
                        state=state,
                        settings=self.settings,
                        now=utc_now(),
                        decision=decision,
                    )
                except Exception as exc:
                    logger.warning("Setup health unavailable (%s)", type(exc).__name__)
        return state, decision, readings

    async def health(
        self,
        guild: discord.Guild,
        state: SetupState,
        facts: Mapping[int, ChannelFacts] | None = None,
        decision: SetupPlan | None = None,
        readings: HealthReadings | None = None,
    ) -> dict[str, object] | None:
        """Share the Discord diagnosis without making a successful write depend on it."""
        if self.settings is None or self.intents is None:
            return None
        try:
            result = await server_health(
                self.conn,
                gate=self.gate,
                guild=guild,
                state=state,
                settings=self.settings,
                intents=self.intents,
                now=utc_now(),
                channels=facts,
                decision=decision,
                readings=readings,
            )
        except Exception as exc:
            logger.warning("Setup health unavailable (%s)", type(exc).__name__)
            return None
        return result.payload()

    def schedule_capture_notices(
        self, guild: discord.Guild, applied: tuple[SetupChange, ...], override: str | None
    ) -> None:
        """Post the P7a capture notice where learning was just switched on.

        Parameters
        ----------
        guild
            The server.
        applied
            The EXTRACTION_ON changes that were applied.

        Notes
        -----
        After the answer, in the background, like the assistant posts them
        after its result screen: a slow or refused post never delays or fails
        the apply. `post_capture_notice_once` claims the channel in the
        database first, so a notice is never posted twice, and only a channel
        of this server is ever posted in.
        """
        if not self.capture_notice or not applied:
            return
        locale = effective_locale(override, getattr(guild, "preferred_locale", None))
        channels = [guild.get_channel(change.channel_id) for change in applied]
        targets = [channel for channel in channels if isinstance(channel, discord.TextChannel)]
        if not targets:
            return
        task = asyncio.create_task(self._post_notices(targets, locale))
        self.notice_tasks.add(task)
        task.add_done_callback(self.notice_tasks.discard)

    async def _post_notices(self, channels: list[discord.TextChannel], locale: str) -> None:
        for channel in channels:
            try:
                await post_capture_notice_once(self.conn, channel, locale=locale)
            except Exception as exc:
                logger.warning("Could not record a capture notice: %s", type(exc).__name__)


# --- the routes --------------------------------------------------------------------------


_SETUP_ROUTES = web.AppKey[ListenerState[SetupApi]]("setup_routes")


async def _read_body(request: web.Request) -> dict[str, Any] | SetupApiErrorCode:
    if request.content_type != "application/json":
        return SetupApiErrorCode.UNSUPPORTED_MEDIA_TYPE
    try:
        raw = await request.read()
    except web.HTTPRequestEntityTooLarge:
        return SetupApiErrorCode.PAYLOAD_TOO_LARGE
    parsed = parse_strict_json_object(raw)
    return SetupApiErrorCode.INVALID_REQUEST if parsed is None else parsed


def _enabled_api(request: web.Request) -> SetupApi | None:
    api = request.app[_SETUP_ROUTES].value
    return api if api is not None and api.enabled else None


def _refused(code: SetupApiErrorCode) -> web.Response:
    logger.info("Setup request refused: %s", code.value)
    return _error(code)


async def _handle_overview(request: web.Request) -> web.Response:
    """Load the badges on the setup overview with one bot request."""
    api = _enabled_api(request)
    if api is None:
        return _error(SetupApiErrorCode.SETUP_DISABLED)
    body = await _read_body(request)
    if isinstance(body, SetupApiErrorCode):
        return _error(body)
    try:
        parsed = OverviewRequest.model_validate(body)
    except ValidationError:
        return _error(SetupApiErrorCode.INVALID_REQUEST)
    visible = await managed_servers(api.client, parsed.guild_ids, parsed.actor_user_id)
    if visible is None:
        return _refused(SetupApiErrorCode.PERMISSION_CHECK_FAILED)
    counts = await active_feature_counts(api.conn, visible)
    summaries = {}
    for gid, count in counts.items():
        plan, _ = api.gate.plan_with_limits(int(gid))
        summaries[gid] = {
            "features": count,
            "tier": plan.tier.value,
            "trial": plan.basis is PlanBasis.TRIAL,
        }
    return web.json_response({"summaries": summaries})


async def _handle_state(request: web.Request) -> web.Response:
    api = _enabled_api(request)
    if api is None:
        return _error(SetupApiErrorCode.SETUP_DISABLED)
    body = await _read_body(request)
    if isinstance(body, SetupApiErrorCode):
        return _error(body)
    try:
        parsed = SetupStateRequest.model_validate(body)
    except ValidationError:
        return _error(SetupApiErrorCode.INVALID_REQUEST)
    guild_id = int(parsed.guild_id)
    guild = await authorize_actor(
        api.client,
        guild_id=guild_id,
        actor_user_id=int(parsed.actor_user_id),
        timeout_seconds=api.member_lookup_timeout_seconds,
    )
    if isinstance(guild, SetupApiErrorCode):
        return _refused(guild)
    state, decision, readings = await api.dashboard_snapshot(guild)
    async with api.loading:
        channels = list(guild.text_channels)[:MAX_SETUP_CHANNELS]
        targets = {channel.id for channel in channels} | configured_channels(state)
        facts = await read_channel_facts(guild, targets)
        options = await channel_payloads(channels, facts)
        health = (
            await api.health(guild, state, facts, decision, readings)
            if readings is not None
            else None
        )
    plan, rules = decision.plan, decision.rules
    return web.json_response(
        {
            "revision": state_revision(state),
            "state": state_payload(state),
            "channels": options,
            "health": health,
            "plan": {
                "tier": plan.tier.value,
                "trial": plan.basis is PlanBasis.TRIAL,
                "allowed_features": [
                    feature.value for feature in Feature if feature in rules.allowed_features
                ],
                "capture_channel_limit": rules.capture_channel_limit,
            },
            "capture_notice": api.capture_notice,
            # The cadences a NEW digest may have, so the dashboard offers
            # exactly the assistant's choices without a copy of them.
            "digest_intervals": [int(interval) for interval in DigestInterval],
        }
    )


def _new_interval_is_allowed(current: SetupState, desired: SetupState) -> bool:
    """A cadence may stay as stored; a NEW one must be one the assistant offers."""
    if desired.digest_interval_seconds == current.digest_interval_seconds:
        return True
    return desired.digest_interval_seconds in {int(interval) for interval in DigestInterval}


def _result_payload(
    change: SetupChange, status: ChangeStatus, problems: tuple[Any, ...]
) -> dict[str, Any]:
    return {
        "kind": change.kind.value,
        "channel_id": str(change.channel_id),
        "interval_seconds": change.interval_seconds,
        "status": status.value,
        "problems": [problem.value for problem in problems],
    }


async def _handle_apply(request: web.Request) -> web.Response:
    api = _enabled_api(request)
    if api is None:
        return _error(SetupApiErrorCode.SETUP_DISABLED)
    body = await _read_body(request)
    if isinstance(body, SetupApiErrorCode):
        return _error(body)
    try:
        parsed = SetupApplyRequest.model_validate(body)
    except ValidationError:
        return _error(SetupApiErrorCode.INVALID_REQUEST)
    guild_id = int(parsed.guild_id)
    actor_user_id = int(parsed.actor_user_id)
    guild = await authorize_actor(
        api.client,
        guild_id=guild_id,
        actor_user_id=actor_user_id,
        timeout_seconds=api.member_lookup_timeout_seconds,
    )
    if isinstance(guild, SetupApiErrorCode):
        return _refused(guild)
    try:
        async with api.locks.hold(guild_id):
            return await _apply_locked(api, guild, parsed, actor_user_id)
    except GuildBusyError:
        return _refused(SetupApiErrorCode.BUSY)


async def _apply_locked(
    api: SetupApi, guild: discord.Guild, parsed: SetupApplyRequest, actor_user_id: int
) -> web.Response:
    current = await api.read_state(guild)
    if state_revision(current) != parsed.expected_revision:
        return _refused(SetupApiErrorCode.STALE_REVISION)
    desired = parsed.desired.to_state()
    if not _new_interval_is_allowed(current, desired):
        return _error(SetupApiErrorCode.INVALID_REQUEST)

    report = await apply_setup(
        api.conn,
        guild_id=guild.id,
        actor_id=actor_user_id,
        gate=api.gate,
        confirmed=compute_changes(current, desired),
        resolve=lambda ids: channel_facts(guild, ids),
        expected=current,
        locale=desired.locale if "locale" in parsed.desired.model_fields_set else current.locale,
    )
    if report.outcome is ApplyOutcome.STALE:
        return _refused(SetupApiErrorCode.STALE_REVISION)
    if report.outcome is ApplyOutcome.REFUSED_PRO:
        if report.plan_refusal is PlanRefusal.CAPTURE_LIMIT:
            return _refused(SetupApiErrorCode.CAPTURE_CHANNEL_LIMIT)
        return _refused(SetupApiErrorCode.PRO_REQUIRED)

    results = [_result_payload(r.change, r.status, r.problems) for r in report.results]
    statuses = Counter(r.status.value for r in report.results)
    kinds = Counter(r.change.kind.value for r in report.results if r.status is ChangeStatus.APPLIED)
    outcome = report.outcome
    logger.info(
        "Setup applied through the web dashboard: %s (%d applied, %d skipped, %d failed; %s)",
        outcome.value,
        statuses[ChangeStatus.APPLIED.value],
        statuses[ChangeStatus.SKIPPED.value],
        statuses[ChangeStatus.FAILED.value],
        ", ".join(f"{kind}={count}" for kind, count in sorted(kinds.items())) or "no writes",
    )
    after = report.saved or await api.read_state(guild)
    api.schedule_capture_notices(guild, report.applied(ChangeKind.EXTRACTION_ON), after.locale)
    return web.json_response(
        {
            "outcome": outcome.value,
            "results": results,
            "revision": state_revision(after),
            "state": state_payload(after),
            "health": await api.health(guild, after),
        }
    )


def register_setup_routes(app: web.Application, api: SetupApi | None) -> None:
    """Add the overview, state and apply routes to the internal API application.

    Parameters
    ----------
    app
        The internal API application, already behind its authentication
        middleware.
    api
        The setup service. With None, all three routes answer
        `setup_disabled`, as they do while `api.enabled` is False.

    Returns
    -------
    None
    """
    app[_SETUP_ROUTES] = ListenerState(app, api)
    app.router.add_post(SETUP_OVERVIEW_PATH, _handle_overview)
    app.router.add_post(SETUP_STATE_PATH, _handle_state)
    app.router.add_post(SETUP_APPLY_PATH, _handle_apply)
