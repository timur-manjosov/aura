"""The web backend's client for the bot's internal setup API, and the shapes it accepts.

This service never opens Aura's database (web/README.md). Reading a server's
setup and changing it go through two routes on the bot's internal API
(aura.setup_api in the bot), which apply exactly the rules `/aura-setup`
applies. This module is the whole of that conversation, and the bot is treated
the way bot_billing treats it: a trusted peer on the other side of a network
hop, whose every answer is validated field by field before any of it reaches a
browser. Names are cleaned again, lengths and counts bounded, unknown fields
dropped, every code checked against the known set.

Every failure is a `BotSetupError` carrying one `BotSetupErrorCode`: the bot's
own refusal when it gave a known one, otherwise `unreachable` (no answer, a
timeout, a refused secret, a status that makes no sense), `unsupported` (an
older bot without these routes) or `malformed` (an answer of the wrong shape).

Imports httpx, pydantic and nothing else from this service.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Final

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StrictInt,
    StringConstraints,
    field_validator,
)

logger = logging.getLogger(__name__)

INTERNAL_SETUP_PREFIX: Final = "/internal/v1/guilds/setup"

# Discord's ceiling on channels per server; the bot never sends more.
MAX_SETUP_CHANNELS: Final = 500

# The bot offers a handful of named digest cadences; more is not an answer.
MAX_DIGEST_INTERVAL_CHOICES: Final = 12

# Discord's ceiling on a channel name.
MAX_CHANNEL_NAME_LENGTH: Final = 100

# The digest cadence bounds the bot's database accepts (aura.db.digest_config).
MIN_DIGEST_INTERVAL_SECONDS: Final = 60
MAX_DIGEST_INTERVAL_SECONDS: Final = 10 * 365 * 24 * 60 * 60

# A snowflake in its one canonical spelling, and a revision (SHA-256, hex).
SNOWFLAKE_PATTERN: Final = r"^[1-9][0-9]{0,18}$"
REVISION_PATTERN: Final = r"^[0-9a-f]{64}$"
_SNOWFLAKE: Final = re.compile(SNOWFLAKE_PATTERN)
_REVISION: Final = re.compile(REVISION_PATTERN)
_MAX_SQLITE_INTEGER: Final = 2**63 - 1

FEATURES: Final = ("extraction", "digest", "onboarding", "proactive")
CHANNEL_PROBLEMS: Final = frozenset(
    {"not_found", "not_text", "view_channel", "send_messages", "embed_links"}
)
CHANGE_KINDS: Final = frozenset(
    {
        "extraction_on",
        "extraction_off",
        "digest_on",
        "digest_update",
        "digest_off",
        "onboarding_on",
        "onboarding_update",
        "onboarding_off",
        "proactive_on",
        "proactive_off",
    }
)
CHANGE_STATUSES: Final = frozenset({"applied", "skipped", "failed"})
APPLY_OUTCOMES: Final = frozenset({"complete", "partial", "nothing_to_do"})
CHANNEL_KINDS: Final = frozenset({"text", "news"})
PLAN_TIERS: Final = frozenset({"free", "pro", "pro_plus"})
MAX_PLAN_LIMIT: Final = 1_000_000  # Same configuration bound as aura.plans.limits.

# Unicode categories removed from any name before it leaves this service:
# control and format characters (bidirectional overrides, zero-width), and
# surrogate, private-use and unassigned code points.
_STRIPPED_CATEGORIES: Final = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})


class BotSetupErrorCode(StrEnum):
    """Why reading or changing a setup through the bot did not succeed."""

    # The bot's own refusals (aura.setup_api.SetupApiErrorCode).
    SETUP_DISABLED = "setup_disabled"
    INVALID_REQUEST = "invalid_request"
    BOT_NOT_READY = "bot_not_ready"
    AURA_NOT_IN_GUILD = "aura_not_in_guild"
    GUILD_UNAVAILABLE = "guild_unavailable"
    ACTOR_NOT_MEMBER = "actor_not_member"
    ACTOR_NOT_PERMITTED = "actor_not_permitted"
    PERMISSION_CHECK_FAILED = "permission_check_failed"
    STALE_REVISION = "stale_revision"
    PRO_REQUIRED = "pro_required"
    CAPTURE_CHANNEL_LIMIT = "capture_channel_limit"
    BUSY = "busy"
    # This side's own findings.
    UNREACHABLE = "unreachable"
    UNSUPPORTED = "unsupported"
    MALFORMED = "malformed"


_BOT_REFUSALS: Final = frozenset(
    code
    for code in BotSetupErrorCode
    if code
    not in {
        BotSetupErrorCode.UNREACHABLE,
        BotSetupErrorCode.UNSUPPORTED,
        BotSetupErrorCode.MALFORMED,
    }
)


class BotSetupError(Exception):
    """The bot's setup could not be read or changed.

    Parameters
    ----------
    code
        Why.
    """

    def __init__(self, code: BotSetupErrorCode) -> None:
        super().__init__(code.value)
        self.code = code


def clean_name(raw: object) -> str:
    """Clean a name from Discord so it is plain, bounded text.

    Parameters
    ----------
    raw
        The name as received.

    Returns
    -------
    str
        Without control, format, surrogate, private-use or unassigned
        characters, stripped and cut to `MAX_CHANNEL_NAME_LENGTH`. Empty when
        nothing usable is left (the page then shows the ID).
    """
    if not isinstance(raw, str):
        return ""
    kept = "".join(ch for ch in raw if unicodedata.category(ch) not in _STRIPPED_CATEGORIES)
    return kept.strip()[:MAX_CHANNEL_NAME_LENGTH]


# --- the request a browser sends ----------------------------------------------------


def _fits(value: str) -> str:
    if int(value) > _MAX_SQLITE_INTEGER:
        raise ValueError("a Discord ID must fit a signed 64-bit integer")
    return value


_Snowflake = Annotated[str, StringConstraints(strict=True, pattern=SNOWFLAKE_PATTERN)]
_ChannelList = Annotated[list[_Snowflake], Field(max_length=MAX_SETUP_CHANNELS)]


class DesiredSetup(BaseModel):
    """A server's four settings as a browser asks for them.

    The same shape and bounds the bot enforces, checked here first so a
    malformed request never costs a Discord or a bot call.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    extraction_channel_ids: _ChannelList
    proactive_channel_ids: _ChannelList
    digest_channel_id: _Snowflake | None
    digest_interval_seconds: Annotated[
        StrictInt, Field(ge=MIN_DIGEST_INTERVAL_SECONDS, le=MAX_DIGEST_INTERVAL_SECONDS)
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
    def _optional_fits(cls, value: str | None) -> str | None:
        return None if value is None else _fits(value)


class ApplyBody(BaseModel):
    """The body of POST /api/setup/guilds/{guild_id}/apply."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    expected_revision: Annotated[str, StringConstraints(strict=True, pattern=REVISION_PATTERN)]
    desired: DesiredSetup


# --- the answers the bot gives ----------------------------------------------------------


@dataclass(frozen=True)
class ChannelView:
    """One channel a setting may be switched on in, and what stops each feature there."""

    id: str
    name: str
    kind: str
    problems: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class SetupStateView:
    """A server's setup as the bot reported it, validated."""

    revision: str
    state: dict[str, Any]
    channels: tuple[ChannelView, ...]
    tier: str
    trial: bool
    allowed_features: tuple[str, ...]
    capture_channel_limit: int | None
    capture_notice: bool
    digest_intervals: tuple[int, ...]


@dataclass(frozen=True)
class ChangeResultView:
    """What happened to one change."""

    kind: str
    channel_id: str
    interval_seconds: int | None
    status: str
    problems: tuple[str, ...]


@dataclass(frozen=True)
class ApplyView:
    """The bot's answer to one apply, validated."""

    outcome: str
    results: tuple[ChangeResultView, ...]
    revision: str
    state: dict[str, Any]


def _is_snowflake(value: object) -> bool:
    return isinstance(value, str) and _SNOWFLAKE.fullmatch(value) is not None


def _is_revision(value: object) -> bool:
    return isinstance(value, str) and _REVISION.fullmatch(value) is not None


def _strict_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _malformed(what: str) -> BotSetupError:
    logger.warning("The bot's setup answer is malformed: %s", what)
    return BotSetupError(BotSetupErrorCode.MALFORMED)


def _parse_id_list(raw: object, what: str) -> list[str]:
    if not isinstance(raw, list) or len(raw) > MAX_SETUP_CHANNELS:
        raise _malformed(what)
    if not all(_is_snowflake(item) for item in raw) or len(set(raw)) != len(raw):
        raise _malformed(what)
    return list(raw)


def _parse_optional_id(raw: object, what: str) -> str | None:
    if raw is None:
        return None
    if not _is_snowflake(raw):
        raise _malformed(what)
    assert isinstance(raw, str)
    return raw


def parse_state(raw: object) -> dict[str, Any]:
    """Validate a setup state from the bot.

    Parameters
    ----------
    raw
        The `state` object of an answer.

    Returns
    -------
    dict[str, Any]
        Exactly the five known fields, validated.

    Raises
    ------
    BotSetupError
        `malformed` for anything else.
    """
    if not isinstance(raw, dict):
        raise _malformed("state")
    interval = _strict_int(raw.get("digest_interval_seconds"))
    if interval is None or not (
        MIN_DIGEST_INTERVAL_SECONDS <= interval <= MAX_DIGEST_INTERVAL_SECONDS
    ):
        raise _malformed("digest interval")
    return {
        "extraction_channel_ids": _parse_id_list(raw.get("extraction_channel_ids"), "extraction"),
        "proactive_channel_ids": _parse_id_list(raw.get("proactive_channel_ids"), "proactive"),
        "digest_channel_id": _parse_optional_id(raw.get("digest_channel_id"), "digest channel"),
        "digest_interval_seconds": interval,
        "onboarding_channel_id": _parse_optional_id(
            raw.get("onboarding_channel_id"), "onboarding channel"
        ),
    }


def _parse_problems(raw: object) -> tuple[str, ...]:
    if (
        not isinstance(raw, list)
        or len(raw) > len(CHANNEL_PROBLEMS)
        or not all(isinstance(p, str) and p in CHANNEL_PROBLEMS for p in raw)
    ):
        raise _malformed("problems")
    return tuple(raw)


def _parse_channel(raw: object) -> ChannelView:
    if not isinstance(raw, dict) or not _is_snowflake(raw.get("id")):
        raise _malformed("channel")
    kind = raw.get("kind")
    problems = raw.get("problems")
    if (
        kind not in CHANNEL_KINDS
        or not isinstance(problems, dict)
        or set(problems) != set(FEATURES)
    ):
        raise _malformed("channel")
    return ChannelView(
        id=str(raw["id"]),
        name=clean_name(raw.get("name")),
        kind=str(kind),
        problems={feature: _parse_problems(problems[feature]) for feature in FEATURES},
    )


def parse_state_answer(body: dict[str, Any]) -> SetupStateView:
    """Validate the bot's answer to a state read.

    Parameters
    ----------
    body
        The JSON object the bot returned with status 200.

    Returns
    -------
    SetupStateView
        The validated answer; unknown fields are dropped.

    Raises
    ------
    BotSetupError
        `malformed` for any field of the wrong type, size or value.
    """
    revision = body.get("revision")
    channels = body.get("channels")
    plan = body.get("plan")
    capture_notice = body.get("capture_notice")
    if not _is_revision(revision) or not isinstance(capture_notice, bool):
        raise _malformed("revision")
    if not isinstance(channels, list) or len(channels) > MAX_SETUP_CHANNELS:
        raise _malformed("channels")
    if not isinstance(plan, dict):
        raise _malformed("plan")
    features = plan.get("allowed_features")
    limit = plan.get("capture_channel_limit")
    if (
        not isinstance(plan.get("tier"), str)
        or plan["tier"] not in PLAN_TIERS
        or not isinstance(plan.get("trial"), bool)
        or (plan["trial"] and plan["tier"] != "pro")
        or not isinstance(features, list)
        or len(features) > len(FEATURES)
        or not all(isinstance(item, str) and item in FEATURES for item in features)
        or len(set(features)) != len(features)
        or "capture_channel_limit" not in plan
        or (limit is not None and (_strict_int(limit) is None or not 0 <= limit <= MAX_PLAN_LIMIT))
    ):
        raise _malformed("plan")
    intervals = body.get("digest_intervals")
    if (
        not isinstance(intervals, list)
        or not 0 < len(intervals) <= MAX_DIGEST_INTERVAL_CHOICES
        or not all(
            (value := _strict_int(item)) is not None
            and MIN_DIGEST_INTERVAL_SECONDS <= value <= MAX_DIGEST_INTERVAL_SECONDS
            for item in intervals
        )
        or len(set(intervals)) != len(intervals)
    ):
        raise _malformed("digest intervals")
    parsed_channels = tuple(_parse_channel(channel) for channel in channels)
    if len({channel.id for channel in parsed_channels}) != len(parsed_channels):
        raise _malformed("channels")
    assert isinstance(revision, str)
    return SetupStateView(
        revision=revision,
        state=parse_state(body.get("state")),
        channels=parsed_channels,
        tier=str(plan["tier"]),
        trial=plan["trial"],
        allowed_features=tuple(features),
        capture_channel_limit=limit,
        capture_notice=capture_notice,
        digest_intervals=tuple(intervals),
    )


def _parse_result(raw: object) -> ChangeResultView:
    if not isinstance(raw, dict):
        raise _malformed("result")
    kind, status = raw.get("kind"), raw.get("status")
    interval = raw.get("interval_seconds")
    if kind not in CHANGE_KINDS or status not in CHANGE_STATUSES:
        raise _malformed("result")
    if not _is_snowflake(raw.get("channel_id")):
        raise _malformed("result")
    if interval is not None and _strict_int(interval) is None:
        raise _malformed("result")
    return ChangeResultView(
        kind=str(kind),
        channel_id=str(raw["channel_id"]),
        interval_seconds=interval,
        status=str(status),
        problems=_parse_problems(raw.get("problems")),
    )


def parse_apply_answer(body: dict[str, Any]) -> ApplyView:
    """Validate the bot's answer to an apply.

    Parameters
    ----------
    body
        The JSON object the bot returned with status 200.

    Returns
    -------
    ApplyView
        The validated answer.

    Raises
    ------
    BotSetupError
        `malformed` for any field of the wrong type, size or value.
    """
    outcome = body.get("outcome")
    results = body.get("results")
    revision = body.get("revision")
    if outcome not in APPLY_OUTCOMES or not _is_revision(revision):
        raise _malformed("outcome")
    # Every change touches one channel of at most four settings' worth.
    if not isinstance(results, list) or len(results) > 2 * MAX_SETUP_CHANNELS + 4:
        raise _malformed("results")
    assert isinstance(revision, str)
    return ApplyView(
        outcome=str(outcome),
        results=tuple(_parse_result(result) for result in results),
        revision=revision,
        state=parse_state(body.get("state")),
    )


class BotSetupClient:
    """Calls the bot's internal setup routes with the shared secret.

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

    async def get_state(self, *, guild_id: str, actor_user_id: str) -> SetupStateView:
        """Read one server's setup on behalf of one user.

        Parameters
        ----------
        guild_id
            The server, already checked by the caller.
        actor_user_id
            The signed-in user; the bot checks their permission itself.

        Returns
        -------
        SetupStateView
            The validated state.

        Raises
        ------
        BotSetupError
            On any failure.
        """
        body = await self._post("/state", {"guild_id": guild_id, "actor_user_id": actor_user_id})
        return parse_state_answer(body)

    async def apply(self, *, guild_id: str, actor_user_id: str, request: ApplyBody) -> ApplyView:
        """Ask the bot to change one server's setup on behalf of one user.

        Parameters
        ----------
        guild_id
            The server, already checked by the caller.
        actor_user_id
            The signed-in user; the bot checks their permission itself.
        request
            The validated desired state and the revision it was based on.

        Returns
        -------
        ApplyView
            What happened to each change.

        Raises
        ------
        BotSetupError
            On any failure, `stale_revision` and `pro_required` included.
        """
        body = await self._post(
            "/apply",
            {
                "guild_id": guild_id,
                "actor_user_id": actor_user_id,
                "expected_revision": request.expected_revision,
                "desired": request.desired.model_dump(),
            },
        )
        return parse_apply_answer(body)

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._http.post(
                f"{self._base_url}{INTERNAL_SETUP_PREFIX}{path}",
                json=payload,
                headers={"Authorization": f"Bearer {self._secret.get_secret_value()}"},
            )
        except httpx.HTTPError as exc:
            logger.warning("Could not reach the bot's setup API (%s)", type(exc).__name__)
            raise BotSetupError(BotSetupErrorCode.UNREACHABLE) from exc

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
                "AURA_WEB_BOT_INTERNAL_API_SECRET must equal the bot's INTERNAL_API_SECRET"
            )
            raise BotSetupError(BotSetupErrorCode.UNREACHABLE)
        code = body.get("error") if isinstance(body, dict) else None
        if response.status_code == 404 and code == "not_found":
            # The route itself is missing: a bot older than this service.
            raise BotSetupError(BotSetupErrorCode.UNSUPPORTED)
        for known in _BOT_REFUSALS:
            if code == known.value:
                raise BotSetupError(known)
        logger.warning("The bot's setup API answered HTTP %d", response.status_code)
        raise BotSetupError(BotSetupErrorCode.UNREACHABLE)
