"""The setup feature's parts on their own: the write limiter, fresh guild lists, the bot client.

Each part makes one promise the routes rely on, tested here without a
request: the limiter takes both tokens or neither and forgets the oldest key
first; a guild list asked for "at most this old" is never answered by an older
one, even when Discord fails; and the bot client turns every way the bot can
answer badly -- or not at all -- into one code.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr, ValidationError
from test_user_guilds_cache import FakeClock, RecordingClient, guild, make_cache

from fake_bot_setup import DIGEST_INTERVALS, empty_state, revision_of, text_channel
from lyvure_web.bot_setup import (
    ApplyBody,
    BotSetupClient,
    BotSetupError,
    BotSetupErrorCode,
    clean_name,
    parse_apply_answer,
    parse_state_answer,
)
from lyvure_web.discord_api import DiscordUnavailableError
from lyvure_web.rate_limit import BucketPolicy
from lyvure_web.setup_limits import SetupLimiter
from lyvure_web.upstream_http import bound_responses

SECRET = SecretStr("s" * 48)


def limiter(clock: FakeClock, *, user: int = 2, guild_burst: int = 3, keys: int = 100):
    return SetupLimiter(
        user_policy=BucketPolicy(burst=user, per_minute=6.0),
        guild_policy=BucketPolicy(burst=guild_burst, per_minute=6.0),
        read_policy=BucketPolicy(burst=user, per_minute=6.0),
        max_tracked_keys=keys,
        clock=clock,
    )


class TestSetupLimiter:
    def test_a_user_is_limited_across_servers(self) -> None:
        clock = FakeClock()
        limits = limiter(clock)

        assert limits.acquire_user("u") is None
        assert limits.acquire_user("u") is None
        assert limits.acquire_user("u") == 10

    def test_a_server_is_limited_across_users(self) -> None:
        clock = FakeClock()
        limits = limiter(clock, user=10, guild_burst=2)

        assert limits.acquire_guild("1") is None
        assert limits.acquire_guild("1") is None
        assert limits.acquire_guild("1") is not None

    def test_the_two_buckets_are_independent(self) -> None:
        clock = FakeClock()
        limits = limiter(clock, user=10, guild_burst=1)
        assert limits.acquire_guild("1") is None
        for _ in range(20):
            assert limits.acquire_guild("1") is not None

        # A server's refusals never drain a user's bucket, or another server's.
        assert limits.acquire_user("a") is None
        assert limits.acquire_guild("2") is None

    def test_tokens_come_back_with_time(self) -> None:
        clock = FakeClock()
        limits = limiter(clock, user=1)
        assert limits.acquire_user("u") is None
        clock.advance(10)

        assert limits.acquire_user("u") is None

    def test_a_clock_stepping_backwards_refills_nothing(self) -> None:
        clock = FakeClock()
        limits = limiter(clock, user=1)
        assert limits.acquire_user("u") is None
        clock.advance(-1000)

        assert limits.acquire_user("u") is not None

    def test_memory_is_bounded(self) -> None:
        limits = limiter(FakeClock(), keys=5)
        for n in range(1000):
            limits.acquire_user(str(n))
            limits.acquire_guild(str(n))
            limits.acquire_read(str(n))

        assert limits.tracked() == (5, 5, 5)

    def test_reads_have_their_own_bucket(self) -> None:
        limits = limiter(FakeClock(), user=1)
        assert limits.acquire_read("u") is None
        assert limits.acquire_read("u") is not None

        assert limits.acquire_user("u") is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_tracked_keys": 0},
            {"user_policy": BucketPolicy(burst=0, per_minute=1.0)},
            {"guild_policy": BucketPolicy(burst=1, per_minute=0.0)},
            {"read_policy": BucketPolicy(burst=0, per_minute=1.0)},
        ],
    )
    def test_nonsense_limits_are_refused(self, kwargs: dict[str, Any]) -> None:
        values: dict[str, Any] = {
            "user_policy": BucketPolicy(burst=1, per_minute=1.0),
            "guild_policy": BucketPolicy(burst=1, per_minute=1.0),
            "read_policy": BucketPolicy(burst=1, per_minute=1.0),
            "max_tracked_keys": 1,
        } | kwargs
        with pytest.raises(ValueError):
            SetupLimiter(**values)


class TestFreshGuildLists:
    async def test_a_young_enough_entry_is_used(self) -> None:
        client, clock = RecordingClient(), FakeClock()
        client.guilds["t"] = [guild("1")]
        cache = make_cache(client, clock)
        await cache.get("t")
        clock.advance(2)

        await cache.get("t", max_age_seconds=5)

        assert client.calls == ["t"]

    async def test_an_older_entry_is_fetched_again_although_the_ttl_holds(self) -> None:
        client, clock = RecordingClient(), FakeClock()
        client.guilds["t"] = [guild("1")]
        cache = make_cache(client, clock)
        await cache.get("t")
        clock.advance(6)
        client.guilds["t"] = []

        assert await cache.get("t", max_age_seconds=5) == []
        assert client.calls == ["t", "t"]

    async def test_a_failure_is_never_bridged_by_an_older_list(self) -> None:
        client, clock = RecordingClient(), FakeClock()
        client.guilds["t"] = [guild("1")]
        cache = make_cache(client, clock)
        await cache.get("t")
        clock.advance(6)
        client.failure = DiscordUnavailableError("down")

        with pytest.raises(DiscordUnavailableError):
            await cache.get("t", max_age_seconds=5)
        # A plain read still may be bridged, as before.
        assert await cache.get("t") == [guild("1")]

    async def test_a_cold_failure_raises(self) -> None:
        client, clock = RecordingClient(), FakeClock()
        client.failure = DiscordUnavailableError("down")

        with pytest.raises(DiscordUnavailableError):
            await make_cache(client, clock).get("t", max_age_seconds=5)


def state_answer(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "revision": revision_of(empty_state()),
        "state": empty_state(),
        "channels": [text_channel("11", "general")],
        "plan": {
            "tier": "free",
            "trial": False,
            "allowed_features": [],
            "capture_channel_limit": None,
        },
        "capture_notice": True,
        "digest_intervals": DIGEST_INTERVALS,
    }
    values.update(overrides)
    return values


def apply_answer(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "outcome": "partial",
        "results": [
            {
                "kind": "digest_on",
                "channel_id": "12",
                "interval_seconds": 604800,
                "status": "skipped",
                "problems": ["send_messages"],
            }
        ],
        "revision": "b" * 64,
        "state": empty_state(),
    }
    values.update(overrides)
    return values


class TestParsingTheBotsAnswers:
    def test_a_good_state_answer_is_accepted(self) -> None:
        view = parse_state_answer(state_answer())

        assert view.tier == "free" and not view.allowed_features and view.capture_notice
        assert view.channels[0].problems["digest"] == ()

    @pytest.mark.parametrize(
        "overrides",
        [
            {"revision": "x"},
            {"revision": None},
            {"capture_notice": "yes"},
            {
                "plan": {
                    "tier": "gold",
                    "trial": False,
                    "allowed_features": [],
                    "capture_channel_limit": None,
                }
            },
            {
                "plan": {
                    "tier": "pro",
                    "trial": False,
                    "allowed_features": ["other"],
                    "capture_channel_limit": None,
                }
            },
            {"channels": "11"},
            {"channels": [text_channel("11", "a"), text_channel("11", "b")]},
            {"state": None},
            {"state": {**empty_state(), "digest_interval_seconds": True}},
            {"state": {**empty_state(), "digest_interval_seconds": 10**12}},
            {"state": {**empty_state(), "extraction_channel_ids": ["11", "11"]}},
            {"state": {**empty_state(), "onboarding_channel_id": 11}},
            {"digest_intervals": []},
            {"digest_intervals": [1]},
            {"digest_intervals": list(range(86400, 86400 + 20))},
            {"digest_intervals": [86400, 86400]},
        ],
    )
    def test_a_malformed_state_answer_is_refused(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(BotSetupError) as caught:
            parse_state_answer(state_answer(**overrides))

        assert caught.value.code is BotSetupErrorCode.MALFORMED

    @pytest.mark.parametrize(
        "overrides",
        [
            {"outcome": "done"},
            {"results": [{"kind": "nuke", "channel_id": "1", "status": "applied", "problems": []}]},
            {"results": [{"kind": "digest_on", "channel_id": "1", "status": "?", "problems": []}]},
            {
                "results": [
                    {
                        "kind": "digest_on",
                        "channel_id": "1",
                        "interval_seconds": "7",
                        "status": "applied",
                        "problems": [],
                    }
                ]
            },
            {"results": [None]},
            {"results": [{}] * 2000},
        ],
    )
    def test_a_malformed_apply_answer_is_refused(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(BotSetupError):
            parse_apply_answer(apply_answer(**overrides))

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("general", "general"),
            ("‮⁦evil⁩", "evil"),
            ("a\x00b\x1bc", "abc"),
            ("🎉 party", "🎉 party"),
            (None, ""),
            ("y" * 1000, "y" * 100),
        ],
    )
    def test_names_are_cleaned(self, raw: object, expected: str) -> None:
        assert clean_name(raw) == expected

    def test_the_request_shape_is_strict(self) -> None:
        good = {"expected_revision": "a" * 64, "desired": empty_state()}
        ApplyBody.model_validate(good)
        with pytest.raises(ValidationError):
            ApplyBody.model_validate({**good, "extra": 1})


def scripted_client(handler: Any, *, deadline: float = 5.0) -> BotSetupClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    bound_responses(http, max_response_bytes=1024 * 1024, deadline_seconds=deadline)
    return BotSetupClient(http, base_url="https://bot.test", secret=SECRET)


class TestTheBotClient:
    async def test_it_sends_the_secret_and_the_actor(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json=state_answer())

        await scripted_client(handler).get_state(guild_id="1", actor_user_id="2")

        assert seen[0].headers["authorization"] == "Bearer " + "s" * 48
        assert json.loads(seen[0].content) == {"guild_id": "1", "actor_user_id": "2"}
        assert seen[0].url.path == "/internal/v1/guilds/setup/state"

    async def test_a_bot_that_never_answers_is_given_up_on(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            await asyncio.Event().wait()
            raise AssertionError("The hanging lookup must be cancelled")

        with pytest.raises(BotSetupError) as caught:
            await asyncio.wait_for(
                scripted_client(handler, deadline=0.05).get_state(guild_id="1", actor_user_id="2"),
                timeout=5,
            )

        assert caught.value.code is BotSetupErrorCode.UNREACHABLE

    async def test_a_bot_that_cannot_be_reached_is_unreachable(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        with pytest.raises(BotSetupError) as caught:
            await scripted_client(handler).get_state(guild_id="1", actor_user_id="2")

        assert caught.value.code is BotSetupErrorCode.UNREACHABLE

    @pytest.mark.parametrize(
        ("status", "payload", "code"),
        [
            (404, {"error": "not_found"}, BotSetupErrorCode.UNSUPPORTED),
            (404, {"error": "lyvure_not_in_guild"}, BotSetupErrorCode.LYVURE_NOT_IN_GUILD),
            (409, {"error": "stale_revision"}, BotSetupErrorCode.STALE_REVISION),
            (403, {"error": "pro_required"}, BotSetupErrorCode.PRO_REQUIRED),
            (401, {"error": "unauthorized"}, BotSetupErrorCode.UNREACHABLE),
            (500, {"error": "internal_error"}, BotSetupErrorCode.UNREACHABLE),
            (403, {"error": "unreachable"}, BotSetupErrorCode.UNREACHABLE),
            (403, {"error": "malformed"}, BotSetupErrorCode.UNREACHABLE),
            (502, "not json", BotSetupErrorCode.UNREACHABLE),
            (200, [], BotSetupErrorCode.MALFORMED),
        ],
    )
    async def test_every_answer_becomes_one_known_code(
        self, status: int, payload: Any, code: BotSetupErrorCode
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if isinstance(payload, str):
                return httpx.Response(status, content=payload.encode())
            return httpx.Response(status, json=payload)

        with pytest.raises(BotSetupError) as caught:
            await scripted_client(handler).get_state(guild_id="1", actor_user_id="2")

        assert caught.value.code is code
