"""The internal setup API: how the web dashboard reads and changes a server's setup.

`/aura-setup` (aura.commands.setup) and the web dashboard are two surfaces over
ONE setup logic. This module is the second surface's bot half: two routes on
the internal API (aura.billing.internal_api), behind its shared secret, that
call exactly the functions the assistant calls -- `load_current_setup`,
`compute_changes`, `check_changes`, `apply_setup` with `DatabaseSetupWriter`,
`channel_problems`, the plan gate's `allows_pro` and
`post_capture_notice_once`. No setup rule is written a second time here.

  POST /internal/v1/guilds/setup/state  -- the server's setup, its text
                                           channels with the problems Aura
                                           has in each, the plan, a revision
  POST /internal/v1/guilds/setup/apply  -- change the setup to a desired
                                           state, if the revision still holds

DARK BY DEFAULT. Both routes answer `setup_disabled` until
INTERNAL_SETUP_API_ENABLED is set; the shared secret is checked before that
(by the API's middleware), and the body is not read while it is off.

THE SECRET IS NEVER ENOUGH TO WRITE FOR SOMEONE. Every request names the
Discord user acting, and this process checks -- itself, on every request, with
a fresh member lookup -- that Aura is in the server and that this user is a
member there with Administrator or Manage Server. A lookup that fails for any
reason refuses. What remains (whoever holds the secret can name a real admin)
is recorded in CLAUDE.md, beside the billing API's own residual.

NEVER OVERWRITE WHAT SOMEONE ELSE CHANGED. The state carries a revision, a
hash of the canonical state. Applying re-reads the state and refuses with
`stale_revision` when it no longer matches, so a change made in Discord (the
assistant, `/aura-config`, ...) after the page was loaded is never silently
replaced. Applies for one server are serialised by a per-server lock whose
wait is bounded and whose table is bounded.

Every error is a code from `SetupApiErrorCode`, never an exception text. Log
lines carry counts and change kinds, never a server, channel or member ID or
name (P7a).

Imports: aiohttp, discord.py, pydantic, aura.setup_flow, aura.setup_discord,
aura.privacy.notices, aura.billing.plan_gate (the type), aura.digest.intervals,
aura.db.digest_config (its bounds) and aura.internal_json. Nothing from aura.commands and nothing that calls a
model.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import unicodedata
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any, Final, Protocol, TypedDict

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

from aura.billing.plan_gate import PlanGate
from aura.db.digest_config import MAX_INTERVAL_SECONDS, MIN_INTERVAL_SECONDS
from aura.digest.intervals import DigestInterval
from aura.internal_json import SNOWFLAKE_PATTERN, parse_strict_json_object, snowflake_to_int
from aura.privacy.notices import post_capture_notice_once
from aura.setup_discord import channel_facts
from aura.setup_flow import (
    ApplyOutcome,
    ChangeKind,
    ChangeStatus,
    DatabaseSetupWriter,
    Feature,
    SetupChange,
    SetupState,
    apply_setup,
    channel_problems,
    check_changes,
    compute_changes,
    load_current_setup,
)

logger = logging.getLogger(__name__)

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

# How long one member lookup at Discord may take before the request is
# refused. A permission check that cannot finish is a refusal, never a pass.
MEMBER_LOOKUP_TIMEOUT_SECONDS: Final = 5.0

# How long an apply waits for another apply in the same server to finish. One
# apply is a few hundred local writes at most; waiting longer than this means
# something is wrong, and the caller is told `busy` rather than queued forever.
GUILD_LOCK_WAIT_SECONDS: Final = 10.0

# How many servers' locks are remembered. A lock nobody holds or waits for is
# forgotten first; if every remembered lock is in use, a new server is told
# `busy` rather than growing the table.
GUILD_LOCK_CAPACITY: Final = 1024

# How many state reads (each up to two lookups per text channel) may run at
# once across all servers, so the dashboard cannot crowd the one database
# connection every server shares.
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
    AURA_NOT_IN_GUILD = "aura_not_in_guild"
    GUILD_UNAVAILABLE = "guild_unavailable"
    ACTOR_NOT_MEMBER = "actor_not_member"
    ACTOR_NOT_PERMITTED = "actor_not_permitted"
    PERMISSION_CHECK_FAILED = "permission_check_failed"
    STALE_REVISION = "stale_revision"
    PRO_REQUIRED = "pro_required"
    BUSY = "busy"


ERROR_STATUS: Final[Mapping[SetupApiErrorCode, int]] = {
    SetupApiErrorCode.SETUP_DISABLED: 503,
    SetupApiErrorCode.INVALID_REQUEST: 400,
    SetupApiErrorCode.UNSUPPORTED_MEDIA_TYPE: 415,
    SetupApiErrorCode.PAYLOAD_TOO_LARGE: 413,
    SetupApiErrorCode.BOT_NOT_READY: 503,
    SetupApiErrorCode.AURA_NOT_IN_GUILD: 404,
    SetupApiErrorCode.GUILD_UNAVAILABLE: 503,
    SetupApiErrorCode.ACTOR_NOT_MEMBER: 403,
    SetupApiErrorCode.ACTOR_NOT_PERMITTED: 403,
    SetupApiErrorCode.PERMISSION_CHECK_FAILED: 503,
    SetupApiErrorCode.STALE_REVISION: 409,
    SetupApiErrorCode.PRO_REQUIRED: 403,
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
    """A server's four settings as the dashboard wants them; the shape of `SetupState`."""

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
        difference in any of the four settings gives a different one.

    Notes
    -----
    Derived from the state itself rather than stored, so no table and no
    migration is needed, and a change made through any path -- the assistant,
    an expert command, a hand edit -- changes it.
    """
    canonical = json.dumps(state_payload(state), sort_keys=True, separators=(",", ":"))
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
    problems: dict[str, list[str]]


def channel_payloads(guild: discord.Guild) -> list[ChannelPayload]:
    """Describe a server's text channels for the dashboard's choices.

    Parameters
    ----------
    guild
        The server.

    Returns
    -------
    list[ChannelPayload]
        Text and announcement channels only (the kinds every setting accepts),
        in Discord's order, at most `MAX_SETUP_CHANNELS`, each with the
        problems `channel_problems` finds for every feature -- empty lists
        where the channel can take it.
    """
    channels = list(guild.text_channels)[:MAX_SETUP_CHANNELS]
    facts = channel_facts(guild, [channel.id for channel in channels])
    payloads: list[ChannelPayload] = []
    for channel in channels:
        payloads.append(
            {
                "id": str(channel.id),
                "name": clean_channel_name(getattr(channel, "name", None)),
                "kind": "news" if channel.type is discord.ChannelType.news else "text",
                "problems": {
                    feature.value: [
                        problem.value
                        for problem in channel_problems(facts.get(channel.id), feature)
                    ]
                    for feature in Feature
                },
            }
        )
    return payloads


# --- authorisation ----------------------------------------------------------------


class SetupDiscord(Protocol):
    """The part of the bot's Discord client the setup routes use."""

    def is_ready(self) -> bool:
        """Report whether the gateway has delivered the server list."""
        ...

    def get_guild(self, guild_id: int, /) -> discord.Guild | None:
        """Return a server Aura is in, from the gateway cache."""
        ...


async def authorize_actor(
    client: SetupDiscord, *, guild_id: int, actor_user_id: int, timeout_seconds: float
) -> discord.Guild | SetupApiErrorCode:
    """Check, now, that Aura is in the server and the actor may manage it.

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
    The member is fetched from Discord on every request rather than read from
    the cache, so a role taken away a second ago counts. Administrator counts
    as well as Manage Server, as in the web dashboard's own check
    (aura_web.permissions.has_manage_guild). A lookup that times out, is
    forbidden or fails in any other way refuses: a permission check that
    cannot finish is never a pass.
    """
    if not client.is_ready():
        return SetupApiErrorCode.BOT_NOT_READY
    guild = client.get_guild(guild_id)
    if guild is None:
        return SetupApiErrorCode.AURA_NOT_IN_GUILD
    if guild.unavailable:
        return SetupApiErrorCode.GUILD_UNAVAILABLE
    try:
        async with asyncio.timeout(timeout_seconds):
            member = await guild.fetch_member(actor_user_id)
    except discord.NotFound:
        return SetupApiErrorCode.ACTOR_NOT_MEMBER
    except Exception as exc:
        logger.warning("Setup request refused: the member lookup failed (%s)", type(exc).__name__)
        return SetupApiErrorCode.PERMISSION_CHECK_FAILED
    if member.bot:
        # A setup change is always a person's; no bot account acts for one.
        return SetupApiErrorCode.ACTOR_NOT_PERMITTED
    permissions = member.guild_permissions
    if not (permissions.administrator or permissions.manage_guild):
        return SetupApiErrorCode.ACTOR_NOT_PERMITTED
    return guild


# --- the per-server lock ------------------------------------------------------------


class GuildBusyError(Exception):
    """Another apply holds the server's lock for too long, or the lock table is full."""


class GuildLocks:
    """One asyncio lock per server, with a bounded wait and a bounded table.

    Parameters
    ----------
    capacity
        How many servers' locks are remembered at most.
    wait_seconds
        The longest `hold` waits for a lock.

    Notes
    -----
    A lock is forgotten only while nobody holds it or waits for it (counted in
    `_users`), so two requests for one server can never end up holding two
    different locks. Construct inside the running event loop.
    """

    def __init__(
        self, *, capacity: int = GUILD_LOCK_CAPACITY, wait_seconds: float = GUILD_LOCK_WAIT_SECONDS
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if wait_seconds <= 0:
            raise ValueError("wait_seconds must be positive")
        self._capacity = capacity
        self._wait = wait_seconds
        self._locks: OrderedDict[int, asyncio.Lock] = OrderedDict()
        self._users: Counter[int] = Counter()

    def __len__(self) -> int:
        """Return how many servers' locks are remembered."""
        return len(self._locks)

    def _lock_for(self, guild_id: int) -> asyncio.Lock:
        lock = self._locks.get(guild_id)
        if lock is not None:
            self._locks.move_to_end(guild_id)
            return lock
        if len(self._locks) >= self._capacity:
            idle = next((gid for gid in self._locks if self._users[gid] == 0), None)
            if idle is None:
                raise GuildBusyError
            del self._locks[idle]
            del self._users[idle]
        lock = asyncio.Lock()
        self._locks[guild_id] = lock
        return lock

    @asynccontextmanager
    async def hold(self, guild_id: int) -> AsyncIterator[None]:
        """Hold the server's lock for the body of a `with` block.

        Parameters
        ----------
        guild_id
            The server.

        Yields
        ------
        None
            While the lock is held.

        Raises
        ------
        GuildBusyError
            If the lock is not free within the wait, or the table is full of
            locks in use. Nothing is held then.
        """
        lock = self._lock_for(guild_id)
        self._users[guild_id] += 1
        try:
            try:
                async with asyncio.timeout(self._wait):
                    await lock.acquire()
            except TimeoutError as exc:
                raise GuildBusyError from exc
            try:
                yield
            finally:
                lock.release()
        finally:
            self._users[guild_id] -= 1
            if self._users[guild_id] <= 0:
                del self._users[guild_id]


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
        INTERNAL_SETUP_API_ENABLED. False makes both routes answer
        `setup_disabled` without reading the body.
    capture_notice
        PRIVACY_INFO_ENABLED: whether a channel whose learning is switched on
        gets the P7a notice, exactly as through `/aura-config`.
    member_lookup_timeout_seconds
        Bound on each permission lookup.
    locks
        The per-server locks.
    loading
        Bounds concurrent state reads.
    notice_tasks
        Capture notices still being posted (kept so they are not collected).
    """

    conn: aiosqlite.Connection
    gate: PlanGate
    client: SetupDiscord
    enabled: bool
    capture_notice: bool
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
            The current setup, over the server's text channels.
        """
        async with self.loading:
            return await load_current_setup(
                self.conn,
                guild_id=guild.id,
                channel_ids=[channel.id for channel in guild.text_channels],
            )

    def schedule_capture_notices(
        self, guild: discord.Guild, applied: tuple[SetupChange, ...]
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
        locale = str(getattr(guild, "preferred_locale", None) or "en-US")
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


@dataclass(frozen=True)
class _SetupRoutes:
    api: SetupApi | None


_SETUP_ROUTES = web.AppKey("setup_routes", _SetupRoutes)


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
    api = request.app[_SETUP_ROUTES].api
    return api if api is not None and api.enabled else None


def _refused(code: SetupApiErrorCode) -> web.Response:
    logger.info("Setup request refused: %s", code.value)
    return _error(code)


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
    state = await api.read_state(guild)
    plan = api.gate.plan_for(guild_id)
    return web.json_response(
        {
            "revision": state_revision(state),
            "state": state_payload(state),
            "channels": channel_payloads(guild),
            "plan": {"tier": plan.tier.value, "pro_allowed": api.gate.allows_pro(guild_id)},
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

    changes = compute_changes(current, desired)
    facts = channel_facts(guild, {change.channel_id for change in changes})
    checked = check_changes(changes, facts)
    report = await apply_setup(
        checked.accepted,
        facts_by_channel=facts,
        pro_allowed=api.gate.allows_pro(guild.id),
        writer=DatabaseSetupWriter(api.conn, guild_id=guild.id, actor_id=actor_user_id),
    )
    if report.outcome is ApplyOutcome.REFUSED_PRO:
        return _refused(SetupApiErrorCode.PRO_REQUIRED)

    rejected = {item.change: item.problems for item in checked.rejected}
    applied_results = iter(report.results)
    results: list[dict[str, Any]] = []
    statuses: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    for change in changes:
        if change in rejected:
            status, problems = ChangeStatus.SKIPPED, rejected[change]
        else:
            result = next(applied_results)
            status, problems = result.status, result.problems
        results.append(_result_payload(change, status, problems))
        statuses[status.value] += 1
        if status is ChangeStatus.APPLIED:
            kinds[change.kind.value] += 1

    if not changes:
        outcome = ApplyOutcome.NOTHING_TO_DO
    elif statuses[ChangeStatus.APPLIED.value] == len(changes):
        outcome = ApplyOutcome.COMPLETE
    else:
        outcome = ApplyOutcome.PARTIAL
    logger.info(
        "Setup applied through the web dashboard: %s (%d applied, %d skipped, %d failed; %s)",
        outcome.value,
        statuses[ChangeStatus.APPLIED.value],
        statuses[ChangeStatus.SKIPPED.value],
        statuses[ChangeStatus.FAILED.value],
        ", ".join(f"{kind}={count}" for kind, count in sorted(kinds.items())) or "no writes",
    )
    after = await api.read_state(guild)
    api.schedule_capture_notices(guild, report.applied(ChangeKind.EXTRACTION_ON))
    return web.json_response(
        {
            "outcome": outcome.value,
            "results": results,
            "revision": state_revision(after),
            "state": state_payload(after),
        }
    )


def register_setup_routes(app: web.Application, api: SetupApi | None) -> None:
    """Add the two setup routes to the internal API application.

    Parameters
    ----------
    app
        The internal API application, already behind its authentication
        middleware.
    api
        The setup service, or None -- both routes then answer
        `setup_disabled`, as they do while `api.enabled` is False.

    Returns
    -------
    None
    """
    app[_SETUP_ROUTES] = _SetupRoutes(api)
    app.router.add_post(SETUP_STATE_PATH, _handle_state)
    app.router.add_post(SETUP_APPLY_PATH, _handle_apply)
