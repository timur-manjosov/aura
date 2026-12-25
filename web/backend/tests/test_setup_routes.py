"""The setup routes: who may read and change a server's setup, and what a browser learns.

A real login against the Discord stand-in, the real application, and the bot's
setup API stand-in (fake_bot_setup.py). Every refusal that must happen before
the bot is asked is asserted by the bot's own request log staying empty, not
merely by the status code.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from fake_bot_billing import FakeBotBillingState, create_fake_bot_billing
from fake_bot_setup import (
    FakeBotSetupState,
    FakeSetupGuild,
    add_fake_bot_setup_routes,
    empty_state,
    revision_of,
    text_channel,
)
from fake_discord import (
    PERMISSION_ADMINISTRATOR,
    PERMISSION_MANAGE_GUILD,
    FakeDiscordState,
    FakeUser,
    create_fake_discord,
)
from helpers import FAKE_BOT_BASE, FRONTEND_BASE, build_app, complete_login, logout_after_read
from lyvure_web.config import WebSettings
from lyvure_web.cross_site import SETUP_REQUEST_HEADER, SETUP_REQUEST_HEADER_VALUE

GUILD = "1000"
MODERATOR = "5000"
MEMBER = "6000"
STATE = f"/api/setup/guilds/{GUILD}"
APPLY = f"/api/setup/guilds/{GUILD}/apply"
WRITE_HEADERS = {
    "Content-Type": "application/json",
    "Origin": FRONTEND_BASE,
    SETUP_REQUEST_HEADER: SETUP_REQUEST_HEADER_VALUE,
}


@pytest.fixture
def bot_setup_state(bot_billing_state: FakeBotBillingState) -> FakeBotSetupState:
    state = FakeBotSetupState(secret=bot_billing_state.secret)
    state.guilds[GUILD] = FakeSetupGuild(
        channels=[
            text_channel("11", "general"),
            text_channel("12", "announcements", can_post=False),
        ],
        admins={MODERATOR},
        members={MEMBER},
    )
    return state


@asynccontextmanager
async def running(
    settings: WebSettings,
    discord_state: FakeDiscordState,
    bot_billing_state: FakeBotBillingState,
    bot_setup_state: FakeBotSetupState,
) -> AsyncIterator[httpx.AsyncClient]:
    bot_app = create_fake_bot_billing(bot_billing_state)
    add_fake_bot_setup_routes(bot_app, bot_setup_state)
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_fake_discord(discord_state)),
            base_url="https://discord.test",
        ) as discord_http,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=bot_app), base_url=FAKE_BOT_BASE
        ) as bot_http,
    ):
        app = build_app(settings, discord_http, None, bot_http)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="https://testserver"
            ) as client:
                yield client


@pytest.fixture
async def moderator(
    web_settings: WebSettings,
    discord_state: FakeDiscordState,
    bot_billing_state: FakeBotBillingState,
    bot_setup_state: FakeBotSetupState,
) -> AsyncIterator[httpx.AsyncClient]:
    async with running(web_settings, discord_state, bot_billing_state, bot_setup_state) as client:
        await complete_login(client, discord_state, MODERATOR)
        yield client


def body(revision: str | None = None, **wanted: Any) -> dict[str, Any]:
    desired = empty_state()
    desired.update(wanted)
    return {"expected_revision": revision or revision_of(empty_state()), "desired": desired}


async def apply(client: httpx.AsyncClient, payload: Any, **headers: str) -> httpx.Response:
    content = payload if isinstance(payload, (bytes, str)) else json.dumps(payload)
    return await client.post(APPLY, content=content, headers={**WRITE_HEADERS, **headers})


# --- listing ------------------------------------------------------------------------


class TestGuildList:
    async def test_it_lists_every_managed_server_and_says_where_lyvure_is(
        self, moderator: httpx.AsyncClient
    ) -> None:
        response = await moderator.get("/api/setup/guilds")

        assert response.status_code == 200
        assert response.json() == [
            {"id": "1000", "name": "Lyvure Test Server", "icon": "a1b2c3", "lyvure_present": True},
            {"id": "2000", "name": "Server Without Lyvure", "icon": None, "lyvure_present": False},
        ]

    async def test_one_summary_replaces_individual_setup_lookups(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        response = await moderator.get("/api/setup/guilds?summary=true")
        assert response.status_code == 200
        assert response.json()[0]["summary"] == {"tier": "pro", "trial": False, "features": 0}
        assert "summary" not in response.json()[1]
        assert [path for path, _ in bot_setup_state.requests] == ["overview"]

    async def test_without_a_session_nothing_is_listed(self, app_client: httpx.AsyncClient) -> None:
        assert (await app_client.get("/api/setup/guilds")).status_code == 401

    async def test_a_discord_outage_lists_nothing(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_setup_state: FakeBotSetupState,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from functools import partial

        from lyvure_web.bot_guilds import BotGuildCache

        now = 0.0
        monkeypatch.setattr(
            "lyvure_web.app.BotGuildCache", partial(BotGuildCache, monotonic=lambda: now)
        )
        async with running(
            web_settings, discord_state, bot_billing_state, bot_setup_state
        ) as client:
            await complete_login(client, discord_state, MODERATOR)
            assert (await client.get("/api/setup/guilds")).status_code == 200
            discord_state.fail_bot_guilds_status = 503
            now += (
                web_settings.bot_guilds_cache_ttl_seconds
                + web_settings.bot_guilds_stale_tolerance_seconds
                + 1
            )
            response = await client.get("/api/setup/guilds")

        assert response.status_code == 503
        assert response.json() == {"error": "discord_unavailable"}


# --- reading ------------------------------------------------------------------------


class TestReadState:
    async def test_it_returns_the_setup_with_the_servers_name(
        self, moderator: httpx.AsyncClient
    ) -> None:
        response = await moderator.get(STATE)
        payload = response.json()

        assert response.status_code == 200
        assert payload["guild"] == {"id": GUILD, "name": "Lyvure Test Server", "icon": "a1b2c3"}
        assert payload["revision"] == revision_of(empty_state())
        assert payload["state"] == empty_state()
        assert [c["id"] for c in payload["channels"]] == ["11", "12"]
        assert payload["plan"] == {
            "tier": "pro",
            "trial": False,
            "allowed_features": ["extraction", "digest", "onboarding", "proactive"],
            "capture_channel_limit": None,
        }
        assert payload["digest_intervals"] == [86400, 604800, 1209600, 2592000]

    @pytest.mark.parametrize(
        ("guild", "status", "code"),
        [
            ("2000", 404, "lyvure_not_in_guild"),
            ("3000", 403, "guild_not_manageable"),
            ("4000", 403, "guild_not_manageable"),
        ],
    )
    async def test_only_managed_servers_with_lyvure_are_read(
        self,
        moderator: httpx.AsyncClient,
        bot_setup_state: FakeBotSetupState,
        guild: str,
        status: int,
        code: str,
    ) -> None:
        response = await moderator.get(f"/api/setup/guilds/{guild}")

        assert (response.status_code, response.json()) == (status, {"error": code})
        assert bot_setup_state.requests == []

    @pytest.mark.parametrize(
        "guild",
        ["01000", " 1000", "1000 ", "١٠٠٠", "+1000", "abc", "0", "9" * 25, "9223372036854775808"],
    )
    async def test_a_server_id_in_any_other_spelling_is_refused(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState, guild: str
    ) -> None:
        response = await moderator.get(f"/api/setup/guilds/{guild}")

        assert response.status_code in {400, 404}
        assert bot_setup_state.requests == []

    async def test_the_bot_is_told_who_is_asking(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        await moderator.get(STATE)

        assert bot_setup_state.requests == [
            ("state", {"guild_id": GUILD, "actor_user_id": MODERATOR})
        ]

    async def test_names_from_the_bot_are_cleaned_and_extra_fields_dropped(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        channel = text_channel("11", "‮evil\u0000" + "x" * 300)
        channel["secret"] = "do-not-forward"
        bot_setup_state.guilds[GUILD].channels = [channel]

        payload = (await moderator.get(STATE)).json()

        assert payload["channels"][0]["name"] == ("evil" + "x" * 300)[:100]
        assert "secret" not in payload["channels"][0]
        assert "do-not-forward" not in json.dumps(payload)


class TestBotFailures:
    @pytest.mark.parametrize(
        ("arrange", "status", "code"),
        [
            ({"enabled": False}, 503, "setup_disabled"),
            ({"routes_missing": True}, 503, "setup_unsupported"),
            ({"fail_status": 500}, 503, "setup_unavailable"),
            ({"fail_status": 503, "fail_code": "bot_not_ready"}, 503, "setup_unavailable"),
            (
                {"fail_status": 503, "fail_code": "permission_check_failed"},
                503,
                "setup_unavailable",
            ),
            ({"fail_status": 503, "fail_code": "busy"}, 503, "setup_busy"),
            ({"fail_status": 418, "fail_code": "teapot"}, 503, "setup_unavailable"),
            ({"garbage_body": b"<html>proxy error</html>"}, 503, "setup_unavailable"),
            ({"garbage_body": b"[]"}, 503, "setup_unavailable"),
            ({"garbage_body": b'{"revision": "x"}'}, 503, "setup_unavailable"),
            ({"secret": "a-different-secret-entirely-000000000000000"}, 503, "setup_unavailable"),
        ],
    )
    async def test_every_bot_failure_is_a_code_never_a_trace(
        self,
        moderator: httpx.AsyncClient,
        bot_setup_state: FakeBotSetupState,
        arrange: dict[str, Any],
        status: int,
        code: str,
    ) -> None:
        for name, value in arrange.items():
            setattr(bot_setup_state, name, value)

        response = await moderator.get(STATE)

        assert (response.status_code, response.json()) == (status, {"error": code})

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda c: c.update(kind="voice"),
            lambda c: c.update(id="011"),
            lambda c: c["problems"].update(extraction=["something_new"]),
            lambda c: c["problems"].pop("digest"),
            lambda c: c["problems"].update(digest="send_messages"),
        ],
    )
    async def test_a_channel_of_the_wrong_shape_is_refused(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState, mutate: Any
    ) -> None:
        channel = text_channel("11", "general")
        mutate(channel)
        bot_setup_state.guilds[GUILD].channels = [channel]

        response = await moderator.get(STATE)

        assert response.json() == {"error": "setup_unavailable"}

    async def test_too_many_channels_are_refused(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        bot_setup_state.guilds[GUILD].channels = [
            text_channel(str(100 + n), f"c{n}") for n in range(501)
        ]

        assert (await moderator.get(STATE)).json() == {"error": "setup_unavailable"}


# --- changing ------------------------------------------------------------------------


class TestApply:
    async def test_a_change_is_applied_and_reported(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        response = await apply(moderator, body(extraction_channel_ids=["11"]))
        payload = response.json()

        assert response.status_code == 200, payload
        assert payload["outcome"] == "complete"
        assert payload["results"] == [
            {
                "kind": "extraction_on",
                "channel_id": "11",
                "interval_seconds": None,
                "status": "applied",
                "problems": [],
            }
        ]
        assert bot_setup_state.guilds[GUILD].state["extraction_channel_ids"] == ["11"]
        assert bot_setup_state.requests[-1][1]["actor_user_id"] == MODERATOR

    async def test_a_stale_revision_is_reported_and_nothing_is_written(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        bot_setup_state.guilds[GUILD].state["proactive_channel_ids"] = ["11"]

        response = await apply(moderator, body(extraction_channel_ids=["11"]))

        assert (response.status_code, response.json()) == (409, {"error": "setup_stale"})
        assert bot_setup_state.guilds[GUILD].state["extraction_channel_ids"] == []

    async def test_pro_is_reported(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        bot_setup_state.guilds[GUILD].tier = "free"

        response = await apply(moderator, body(extraction_channel_ids=["11"]))

        assert (response.status_code, response.json()) == (403, {"error": "pro_required"})

    async def test_the_bots_own_permission_refusal_is_honoured(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        bot_setup_state.guilds[GUILD].admins = set()

        response = await apply(moderator, body(extraction_channel_ids=["11"]))

        assert (response.status_code, response.json()) == (403, {"error": "guild_not_manageable"})

    async def test_another_server_is_refused_before_the_bot_is_asked(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        for guild in ("3000", "4000", "2000"):
            response = await moderator.post(
                f"/api/setup/guilds/{guild}/apply",
                content=json.dumps(body(extraction_channel_ids=["11"])),
                headers=WRITE_HEADERS,
            )
            assert response.status_code in {403, 404}
        assert bot_setup_state.requests == []


class TestPermissionFreshness:
    async def test_a_right_taken_away_after_reading_stops_the_write(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_setup_state: FakeBotSetupState,
    ) -> None:
        settings = web_settings.model_copy(update={"setup_write_permission_max_age_seconds": 0.05})
        async with running(settings, discord_state, bot_billing_state, bot_setup_state) as client:
            await complete_login(client, discord_state, MODERATOR)
            assert (await client.get(STATE)).status_code == 200
            discord_state.users[MODERATOR].guild_permissions[GUILD] = 2048

            response = await apply(client, body(extraction_channel_ids=["11"]))
            # The next read must perform its own permission check too.
            read_after = await client.get(STATE)

        assert (response.status_code, response.json()) == (403, {"error": "guild_not_manageable"})
        assert read_after.status_code == 403
        assert [path for path, _ in bot_setup_state.requests] == ["state"]

    async def test_a_discord_failure_at_write_time_is_not_bridged_by_an_older_answer(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_setup_state: FakeBotSetupState,
    ) -> None:
        settings = web_settings.model_copy(update={"setup_write_permission_max_age_seconds": 0.05})
        async with running(settings, discord_state, bot_billing_state, bot_setup_state) as client:
            await complete_login(client, discord_state, MODERATOR)
            assert (await client.get(STATE)).status_code == 200
            discord_state.fail_user_guilds_status = 503

            response = await apply(client, body(extraction_channel_ids=["11"]))

        assert (response.status_code, response.json()) == (503, {"error": "discord_unavailable"})
        assert [path for path, _ in bot_setup_state.requests] == ["state"]

    async def test_administrator_counts_as_managing(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_setup_state: FakeBotSetupState,
    ) -> None:
        discord_state.users[MODERATOR].guild_permissions[GUILD] = PERMISSION_ADMINISTRATOR
        async with running(
            web_settings, discord_state, bot_billing_state, bot_setup_state
        ) as client:
            await complete_login(client, discord_state, MODERATOR)
            response = await apply(client, body(extraction_channel_ids=["11"]))

        assert response.status_code == 200


class TestCrossSite:
    @pytest.mark.parametrize(
        ("headers", "status"),
        [
            ({"Origin": "https://evil.test"}, 403),
            ({"Origin": "null"}, 403),
            ({"Origin": FRONTEND_BASE + ".evil.test"}, 403),
            ({SETUP_REQUEST_HEADER: "other"}, 403),
            ({"Content-Type": "text/plain"}, 415),
            ({"Content-Type": "application/x-www-form-urlencoded"}, 415),
            ({"Content-Type": "multipart/form-data; boundary=x"}, 415),
            ({"Sec-Fetch-Site": "cross-site"}, 403),
            ({"Sec-Fetch-Site": "same-site"}, 403),
        ],
    )
    async def test_a_write_another_site_could_send_is_refused_unread(
        self,
        moderator: httpx.AsyncClient,
        bot_setup_state: FakeBotSetupState,
        headers: dict[str, str],
        status: int,
    ) -> None:
        response = await apply(moderator, body(extraction_channel_ids=["11"]), **headers)

        assert response.status_code == status
        assert bot_setup_state.requests == []

    @pytest.mark.parametrize("missing", ["Origin", SETUP_REQUEST_HEADER])
    async def test_a_write_without_origin_or_marker_is_refused(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState, missing: str
    ) -> None:
        headers = {k: v for k, v in WRITE_HEADERS.items() if k != missing}
        response = await moderator.post(
            APPLY, content=json.dumps(body(extraction_channel_ids=["11"])), headers=headers
        )

        assert response.status_code == 403
        assert bot_setup_state.requests == []

    async def test_a_legacy_request_marker_is_refused(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        headers = {k: v for k, v in WRITE_HEADERS.items() if k != SETUP_REQUEST_HEADER}
        headers["X-Aura-Request"] = "setup"
        response = await moderator.post(
            APPLY, content=json.dumps(body(extraction_channel_ids=["11"])), headers=headers
        )
        assert response.status_code == 403
        assert bot_setup_state.requests == []

    async def test_a_repeated_origin_or_marker_is_refused(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        for name, value in (("Origin", FRONTEND_BASE), (SETUP_REQUEST_HEADER, "setup")):
            headers = [*WRITE_HEADERS.items(), (name, value)]
            response = await moderator.post(
                APPLY, content=json.dumps(body(extraction_channel_ids=["11"])), headers=headers
            )
            assert response.status_code == 403
        assert bot_setup_state.requests == []

    async def test_a_get_cannot_write(self, moderator: httpx.AsyncClient) -> None:
        assert (await moderator.get(APPLY)).status_code == 405


class TestHostileBodies:
    @pytest.mark.parametrize(
        "payload",
        [
            {"expected_revision": "a" * 64},
            {**body(), "guild_id": "2000"},
            {**body(), "expected_revision": "A" * 64},
            body(extraction_channel_ids=[11]),
            body(extraction_channel_ids=["011"]),
            body(extraction_channel_ids=["11", "11"]),
            body(extraction_channel_ids=[str(n) for n in range(1, 502)]),
            body(digest_interval_seconds=-1),
            body(digest_interval_seconds=1.5),
            body(digest_interval_seconds="604800"),
            body(onboarding_channel_id="\u0000"),
            body(onboarding_channel_id="9223372036854775808"),
            [body()],
            "null",
        ],
    )
    async def test_a_malformed_body_is_refused_before_anyone_is_asked(
        self,
        moderator: httpx.AsyncClient,
        bot_setup_state: FakeBotSetupState,
        discord_state: FakeDiscordState,
        payload: Any,
    ) -> None:
        discord_state.request_log.clear()

        response = await apply(moderator, payload)

        assert (response.status_code, response.json()) == (400, {"error": "invalid_request"})
        assert bot_setup_state.requests == []
        assert discord_state.request_log == []

    @pytest.mark.parametrize(
        "raw",
        [
            b'{"expected_revision": "a", "expected_revision": "b", "desired": {}}',
            b'{"expected_revision": NaN}',
            b"[" * 5000 + b"]" * 5000,
            b"\xff\xfe",
        ],
    )
    async def test_ambiguous_json_is_refused(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState, raw: bytes
    ) -> None:
        response = await apply(moderator, raw)

        assert response.status_code == 400
        assert bot_setup_state.requests == []

    async def test_a_body_over_the_ceiling_is_refused(
        self, moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        response = await apply(moderator, b"{" + b" " * (64 * 1024) + b"}")

        assert response.status_code == 413
        assert bot_setup_state.requests == []


class TestSessionsAndLimits:
    async def test_without_a_session_nothing_is_written(
        self, app_client: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
    ) -> None:
        response = await apply(app_client, body(extraction_channel_ids=["11"]))

        assert response.status_code == 401
        assert bot_setup_state.requests == []

    async def test_a_forged_session_is_not_a_session(
        self, app_client: httpx.AsyncClient, web_settings: WebSettings
    ) -> None:
        app_client.cookies.set(web_settings.session_cookie_name, "forged-session-id")

        assert (await apply(app_client, body())).status_code == 401
        assert (await app_client.get(STATE)).status_code == 401

    async def test_one_user_is_limited_however_many_sessions_they_use(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_setup_state: FakeBotSetupState,
    ) -> None:
        settings = web_settings.model_copy(
            update={"rate_limit_setup_user_burst": 2, "rate_limit_setup_user_per_minute": 0.5}
        )
        async with running(settings, discord_state, bot_billing_state, bot_setup_state) as client:
            await complete_login(client, discord_state, MODERATOR)
            first = await apply(client, body())
            client.cookies.clear()
            await complete_login(client, discord_state, MODERATOR)
            second = await apply(client, body())
            third = await apply(client, body())

        assert [first.status_code, second.status_code, third.status_code] == [200, 200, 429]
        assert third.json() == {"error": "rate_limited"}
        assert int(third.headers["Retry-After"]) >= 1

    async def test_one_server_is_limited_however_many_admins_act(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_setup_state: FakeBotSetupState,
    ) -> None:
        settings = web_settings.model_copy(
            update={"rate_limit_setup_guild_burst": 1, "rate_limit_setup_guild_per_minute": 0.5}
        )
        discord_state.users["7000"] = FakeUser(
            id="7000", username="second", guild_permissions={GUILD: PERMISSION_MANAGE_GUILD}
        )
        bot_setup_state.guilds[GUILD].admins.add("7000")
        async with running(settings, discord_state, bot_billing_state, bot_setup_state) as client:
            await complete_login(client, discord_state, MODERATOR)
            first = await apply(client, body())
            client.cookies.clear()
            await complete_login(client, discord_state, "7000")
            second = await apply(client, body())

        assert (first.status_code, second.status_code) == (200, 429)

    async def test_reads_are_limited_per_user(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_setup_state: FakeBotSetupState,
    ) -> None:
        settings = web_settings.model_copy(
            update={"rate_limit_setup_read_burst": 2, "rate_limit_setup_read_per_minute": 0.5}
        )
        async with running(settings, discord_state, bot_billing_state, bot_setup_state) as client:
            await complete_login(client, discord_state, MODERATOR)
            codes = [(await client.get(STATE)).status_code for _ in range(3)]

        assert codes == [200, 200, 429]
        assert [kind for kind, _ in bot_setup_state.requests] == ["state", "state"]

    async def test_a_server_limit_is_only_spent_by_people_who_manage_it(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_setup_state: FakeBotSetupState,
    ) -> None:
        settings = web_settings.model_copy(
            update={"rate_limit_setup_guild_burst": 1, "rate_limit_setup_guild_per_minute": 0.5}
        )
        async with running(settings, discord_state, bot_billing_state, bot_setup_state) as client:
            await complete_login(client, discord_state, MEMBER)
            refused = [(await apply(client, body())).status_code for _ in range(3)]
            client.cookies.clear()
            await complete_login(client, discord_state, MODERATOR)
            admin = await apply(client, body())

        assert refused == [403, 403, 403]
        assert admin.status_code == 200


class TestNothingLeaks:
    async def test_no_secret_token_or_id_reaches_a_response_or_a_log(
        self,
        moderator: httpx.AsyncClient,
        bot_setup_state: FakeBotSetupState,
        discord_state: FakeDiscordState,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.DEBUG, logger="lyvure_web")
        responses = [
            await moderator.get(STATE),
            await apply(moderator, body(extraction_channel_ids=["11"])),
            await apply(moderator, body(extraction_channel_ids=["11"])),
            await moderator.get("/api/setup/guilds/3000"),
        ]
        bot_setup_state.fail_status = 500
        responses.append(await moderator.get(STATE))

        text = "\n".join(response.text for response in responses)
        assert bot_setup_state.secret not in text
        for token in discord_state.access_tokens:
            assert token not in text
        setup_lines = [
            record.getMessage()
            for record in caplog.records
            if record.name.startswith(
                ("lyvure_web.routes.setup", "lyvure_web.bot_setup", "lyvure_web.cross_site")
            )
        ]
        assert setup_lines
        for line in setup_lines:
            assert MODERATOR not in line and GUILD not in line and "general" not in line


async def test_logout_overlaps_setup_preparation(
    moderator: httpx.AsyncClient, bot_setup_state: FakeBotSetupState
) -> None:
    await logout_after_read(moderator, "bot_guilds.get", apply(moderator, body(locale="de")))
    assert not bot_setup_state.requests


async def test_logout_overlaps_the_return_of_a_setup_view(moderator: httpx.AsyncClient) -> None:
    await logout_after_read(moderator, "bot_setup.get_state", moderator.get(STATE))
