"""The knowledge and review routes: who may read and decide, and what a browser learns.

A real login against the Discord stand-in, the real application, and the bot's
knowledge API stand-in (fake_bot_knowledge.py). Every refusal that must happen
before the bot is asked is asserted by the bot's own request log staying empty,
not merely by the status code.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from fake_bot_billing import FakeBotBillingState, create_fake_bot_billing
from fake_bot_knowledge import (
    FakeBotKnowledgeState,
    FakeKnowledgeGuild,
    add_fake_bot_knowledge_routes,
    candidate,
    fact,
)
from fake_discord import FakeDiscordState, create_fake_discord
from helpers import FAKE_BOT_BASE, FRONTEND_BASE, build_app, complete_login, logout_after_read
from lyvure_web.bot_knowledge import (
    BotKnowledgeClient,
    BotKnowledgeError,
    BotKnowledgeErrorCode,
    clean_text,
    source_link,
)
from lyvure_web.config import WebSettings
from lyvure_web.cross_site import SETUP_REQUEST_HEADER, SETUP_REQUEST_HEADER_VALUE
from lyvure_web.errors import ErrorCode
from lyvure_web.routes.knowledge import FACT_PAGE_SIZE, canonical_row_id

GUILD = "1000"
MODERATOR = "5000"
MEMBER = "6000"
BASE = f"/api/knowledge/guilds/{GUILD}"
FACTS = f"{BASE}/facts"
CANDIDATES = f"{BASE}/candidates"
DATA = f"{BASE}/data"
WRITE_HEADERS = {
    "Content-Type": "application/json",
    "Origin": FRONTEND_BASE,
    SETUP_REQUEST_HEADER: SETUP_REQUEST_HEADER_VALUE,
}


def confirm_path(pending_id: int | str) -> str:
    return f"{CANDIDATES}/{pending_id}/confirm"


def discard_path(pending_id: int | str) -> str:
    return f"{CANDIDATES}/{pending_id}/discard"


@pytest.fixture
def bot_knowledge_state(bot_billing_state: FakeBotBillingState) -> FakeBotKnowledgeState:
    state = FakeBotKnowledgeState(secret=bot_billing_state.secret)
    old = fact(1, "Raids are on Friday.", guild_id=GUILD, status="superseded", successor_id=2)
    state.guilds[GUILD] = FakeKnowledgeGuild(
        admins={MODERATOR},
        members={MEMBER},
        facts=[
            old,
            fact(2, "Raids are on Saturday.", guild_id=GUILD, predecessor_ids=[1], message_id=55),
        ],
        candidates=[
            candidate(10, "Bring potions to raids.", guild_id=GUILD),
            candidate(
                11,
                "Raids are on Sunday.",
                guild_id=GUILD,
                similar=old,
                relationship="contradiction",
            ),
        ],
    )
    return state


@asynccontextmanager
async def running(
    settings: WebSettings,
    discord_state: FakeDiscordState,
    bot_billing_state: FakeBotBillingState,
    bot_knowledge_state: FakeBotKnowledgeState,
) -> AsyncIterator[httpx.AsyncClient]:
    bot_app = create_fake_bot_billing(bot_billing_state)
    add_fake_bot_knowledge_routes(bot_app, bot_knowledge_state)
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
    bot_knowledge_state: FakeBotKnowledgeState,
) -> AsyncIterator[httpx.AsyncClient]:
    async with running(
        web_settings, discord_state, bot_billing_state, bot_knowledge_state
    ) as client:
        await complete_login(client, discord_state, MODERATOR)
        yield client


async def post(
    client: httpx.AsyncClient, path: str, payload: Any, **headers: str
) -> httpx.Response:
    content = payload if isinstance(payload, (bytes, str)) else json.dumps(payload)
    return await client.post(path, content=content, headers={**WRITE_HEADERS, **headers})


# --- reading -----------------------------------------------------------------------


class TestReading:
    async def test_the_fact_list_shows_active_facts_by_default(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        response = await moderator.get(FACTS)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        body = response.json()
        assert body["guild"] == {"id": GUILD, "name": "Lyvure Test Server", "icon": "a1b2c3"}
        assert [item["content"] for item in body["facts"]] == ["Raids are on Saturday."]
        assert body["facts"][0]["source_url"] == f"https://discord.com/channels/{GUILD}/11/55"
        path, sent = bot_knowledge_state.requests[-1]
        assert path == "facts"
        assert sent == {
            "guild_id": GUILD,
            "actor_user_id": MODERATOR,
            "status": "active",
            "query": None,
            "cursor": None,
            "limit": FACT_PAGE_SIZE,
        }

    async def test_filter_search_and_cursor_are_passed_on(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        response = await moderator.get(
            FACTS, params={"status": "all", "q": "  50% _off\\ ", "cursor": "7"}
        )
        assert response.status_code == 200
        _, sent = bot_knowledge_state.requests[-1]
        assert (sent["status"], sent["query"], sent["cursor"]) == ("all", "50% _off\\", 7)

    @pytest.mark.parametrize(
        "params",
        [
            {"status": "pending"},
            {"status": "ACTIVE"},
            {"cursor": "0"},
            {"cursor": "-1"},
            {"cursor": "007"},
            {"cursor": " 7"},
            {"cursor": "abc"},
            {"cursor": "١٢"},
            {"cursor": str(2**53)},
            {"cursor": "9" * 40},
            {"q": "x" * 101},
            {"q": "a\x00b"},
            {"q": "line\nbreak"},
            {"limit": "10000"},
            {"offset": "5"},
        ],
    )
    async def test_a_malformed_query_never_reaches_the_bot(
        self,
        moderator: httpx.AsyncClient,
        bot_knowledge_state: FakeBotKnowledgeState,
        params: dict[str, str],
    ) -> None:
        response = await moderator.get(FACTS, params=params)
        assert response.status_code == 400
        assert response.json() == {"error": "invalid_request"}
        assert bot_knowledge_state.requests == []

    async def test_a_repeated_parameter_is_refused(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        response = await moderator.get(f"{FACTS}?status=all&status=active")
        assert response.status_code == 400
        assert bot_knowledge_state.requests == []

    async def test_one_fact(self, moderator: httpx.AsyncClient) -> None:
        response = await moderator.get(f"{FACTS}/2")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["fact"]["predecessor_ids"] == [1]

    async def test_an_unknown_fact_is_not_found(self, moderator: httpx.AsyncClient) -> None:
        response = await moderator.get(f"{FACTS}/999")
        assert response.status_code == 404
        assert response.json() == {"error": "fact_not_found"}
        assert response.headers["cache-control"] == "no-store"

    @pytest.mark.parametrize("fact_id", ["0", "01", "-1", "1.0", "x", str(2**53)])
    async def test_a_malformed_fact_id_never_reaches_the_bot(
        self,
        moderator: httpx.AsyncClient,
        bot_knowledge_state: FakeBotKnowledgeState,
        fact_id: str,
    ) -> None:
        response = await moderator.get(f"{FACTS}/{fact_id}")
        assert response.status_code == 400
        assert bot_knowledge_state.requests == []

    async def test_the_review_queue(self, moderator: httpx.AsyncClient) -> None:
        response = await moderator.get(CANDIDATES)
        body = response.json()
        assert response.headers["cache-control"] == "no-store"
        assert body["pending_count"] == 2
        assert [item["id"] for item in body["candidates"]] == [10, 11]
        assert body["candidates"][1]["relationship"]["kind"] == "contradiction"
        assert body["candidates"][1]["similar_fact"]["id"] == 1

    async def test_the_data_page(self, moderator: httpx.AsyncClient) -> None:
        response = await moderator.get(DATA)
        body = response.json()
        assert response.headers["cache-control"] == "no-store"
        assert body["counts"]["facts_active"] == 2
        assert body["retention"]["guild_purge_grace_days"] == 30
        assert set(body["privacy"]) == {
            "privacy_info",
            "data_deletion",
            "data_export",
            "ai_label",
            "encryption_at_rest",
        }


# --- who may ------------------------------------------------------------------------


class TestWhoMay:
    @pytest.mark.parametrize(
        "path", [FACTS, f"{FACTS}/2", CANDIDATES, DATA, f"{BASE}/digest-preview"]
    )
    async def test_without_a_session_nothing_is_read(
        self, app_client: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState, path: str
    ) -> None:
        response = await app_client.get(path)
        assert response.status_code == 401
        assert response.headers["cache-control"] == "no-store"
        assert bot_knowledge_state.requests == []

    @pytest.mark.parametrize("path", [FACTS, CANDIDATES, DATA, f"{BASE}/digest-preview"])
    async def test_a_plain_member_sees_no_facts(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_knowledge_state: FakeBotKnowledgeState,
        path: str,
    ) -> None:
        async with running(
            web_settings, discord_state, bot_billing_state, bot_knowledge_state
        ) as client:
            await complete_login(client, discord_state, MEMBER)
            response = await client.get(path)
        assert response.status_code == 403
        assert response.json() == {"error": "guild_not_manageable"}
        assert bot_knowledge_state.requests == []

    @pytest.mark.parametrize(
        "guild_id", ["3000", "2000", "999", "01000", "1000 ", "１０００", str(2**64)]
    )
    async def test_another_or_misspelled_server_is_refused_before_the_bot(
        self,
        moderator: httpx.AsyncClient,
        bot_knowledge_state: FakeBotKnowledgeState,
        guild_id: str,
    ) -> None:
        response = await moderator.get(f"/api/knowledge/guilds/{guild_id}/facts")
        assert response.status_code in {400, 403, 404}
        assert bot_knowledge_state.requests == []

    async def test_the_bot_refusing_the_actor_is_a_plain_refusal(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        bot_knowledge_state.guilds[GUILD].admins.clear()
        bot_knowledge_state.guilds[GUILD].members.add(MODERATOR)
        response = await moderator.get(FACTS)
        assert response.status_code == 403
        assert response.json() == {"error": "guild_not_manageable"}

    async def test_permission_taken_away_stops_the_next_decision(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_knowledge_state: FakeBotKnowledgeState,
    ) -> None:
        settings = web_settings.model_copy(update={"setup_write_permission_max_age_seconds": 0.05})
        async with running(
            settings, discord_state, bot_billing_state, bot_knowledge_state
        ) as client:
            await complete_login(client, discord_state, MODERATOR)
            assert (await client.get(CANDIDATES)).status_code == 200
            discord_state.users[MODERATOR].guild_permissions[GUILD] = 2048
            await asyncio.sleep(0.1)
            response = await post(client, confirm_path(10), {"acknowledge_contradiction": False})
            read_after = await client.get(CANDIDATES)
        assert response.status_code == 403
        assert read_after.status_code == 403
        assert all(path != "confirm" for path, _ in bot_knowledge_state.requests)


# --- deciding ------------------------------------------------------------------------


class TestDeciding:
    async def test_confirming_creates_the_fact(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        response = await post(moderator, confirm_path(10), {"acknowledge_contradiction": False})
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == {"pending_count": 1, "fact_id": 1001}
        _, sent = bot_knowledge_state.requests[-1]
        assert sent == {
            "guild_id": GUILD,
            "actor_user_id": MODERATOR,
            "pending_id": 10,
            "acknowledge_contradiction": False,
        }

    async def test_discarding(self, moderator: httpx.AsyncClient) -> None:
        response = await post(moderator, discard_path(10), {})
        assert response.json() == {"pending_count": 1, "fact_id": None}

    async def test_a_contradiction_needs_the_second_step(
        self, moderator: httpx.AsyncClient
    ) -> None:
        refused = await post(moderator, confirm_path(11), {"acknowledge_contradiction": False})
        assert refused.status_code == 409
        assert refused.json() == {"error": "contradiction_unconfirmed"}
        accepted = await post(moderator, confirm_path(11), {"acknowledge_contradiction": True})
        assert accepted.status_code == 200

    async def test_a_second_decision_is_already_resolved(
        self, moderator: httpx.AsyncClient
    ) -> None:
        first = await post(moderator, discard_path(10), {})
        second = await post(moderator, confirm_path(10), {"acknowledge_contradiction": False})
        assert first.status_code == 200
        assert second.status_code == 409
        assert second.json() == {"error": "candidate_resolved"}

    @pytest.mark.parametrize(
        "payload",
        [
            b"",
            b"[]",
            b"{bad",
            {"acknowledge_contradiction": "true"},
            {"acknowledge_contradiction": 1},
            {},
            {"acknowledge_contradiction": False, "extra": 1},
            b'{"acknowledge_contradiction": false, "acknowledge_contradiction": true}',
        ],
    )
    async def test_a_malformed_confirmation_never_reaches_the_bot(
        self,
        moderator: httpx.AsyncClient,
        bot_knowledge_state: FakeBotKnowledgeState,
        payload: Any,
    ) -> None:
        response = await post(moderator, confirm_path(10), payload)
        assert response.status_code == 400
        assert bot_knowledge_state.requests == []

    async def test_a_discard_must_be_an_empty_object(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        response = await post(moderator, discard_path(10), {"acknowledge_contradiction": True})
        assert response.status_code == 400
        assert bot_knowledge_state.requests == []

    async def test_an_oversized_body_is_refused(self, moderator: httpx.AsyncClient) -> None:
        response = await post(moderator, discard_path(10), b"{" + b" " * 5000 + b"}")
        assert response.status_code == 413

    @pytest.mark.parametrize("pending_id", ["0", "010", "x", str(2**53), "-3"])
    async def test_a_malformed_candidate_id_never_reaches_the_bot(
        self,
        moderator: httpx.AsyncClient,
        bot_knowledge_state: FakeBotKnowledgeState,
        pending_id: str,
    ) -> None:
        response = await post(moderator, discard_path(pending_id), {})
        assert response.status_code == 400
        assert bot_knowledge_state.requests == []


class TestCrossSite:
    @pytest.mark.parametrize(
        ("headers", "status"),
        [
            ({"Origin": "https://evil.test"}, 403),
            ({"Origin": ""}, 403),
            ({SETUP_REQUEST_HEADER: "other"}, 403),
            ({"Content-Type": "application/x-www-form-urlencoded"}, 415),
            ({"Content-Type": "text/plain"}, 415),
            ({"Sec-Fetch-Site": "cross-site"}, 403),
            ({"Sec-Fetch-Site": "same-site"}, 403),
        ],
    )
    async def test_a_request_another_site_could_send_is_refused(
        self,
        moderator: httpx.AsyncClient,
        bot_knowledge_state: FakeBotKnowledgeState,
        headers: dict[str, str],
        status: int,
    ) -> None:
        response = await post(
            moderator, confirm_path(10), {"acknowledge_contradiction": False}, **headers
        )
        assert response.status_code == status
        assert response.headers["cache-control"] == "no-store"
        assert bot_knowledge_state.requests == []

    async def test_a_plain_form_post_is_refused(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        response = await moderator.post(
            discard_path(10), data={"a": "b"}, headers={"Origin": FRONTEND_BASE}
        )
        assert response.status_code == 415
        assert bot_knowledge_state.requests == []

    async def test_a_get_cannot_decide(self, moderator: httpx.AsyncClient) -> None:
        response = await moderator.get(confirm_path(10))
        assert response.status_code == 405


class TestRateLimits:
    async def test_decisions_are_limited_per_user_after_authentication(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_knowledge_state: FakeBotKnowledgeState,
    ) -> None:
        settings = web_settings.model_copy(
            update={"rate_limit_review_user_burst": 2, "rate_limit_review_user_per_minute": 0.01}
        )
        async with running(
            settings, discord_state, bot_billing_state, bot_knowledge_state
        ) as client:
            unauthenticated = await post(client, discard_path(10), {})
            assert unauthenticated.status_code == 401
            await complete_login(client, discord_state, MODERATOR)
            statuses = [
                (await post(client, discard_path(pid), {})).status_code for pid in (10, 99, 98)
            ]
        assert statuses == [200, 409, 429]

    async def test_reads_are_limited_per_user(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_knowledge_state: FakeBotKnowledgeState,
    ) -> None:
        settings = web_settings.model_copy(
            update={
                "rate_limit_knowledge_read_burst": 2,
                "rate_limit_knowledge_read_per_minute": 0.01,
            }
        )
        async with running(
            settings, discord_state, bot_billing_state, bot_knowledge_state
        ) as client:
            await complete_login(client, discord_state, MODERATOR)
            statuses = [(await client.get(DATA)).status_code for _ in range(3)]
            last = await client.get(DATA)
        assert statuses == [200, 200, 429]
        assert "retry-after" in last.headers
        assert last.headers["cache-control"] == "no-store"

    async def test_a_server_limit_cannot_be_spent_by_a_non_admin(
        self,
        web_settings: WebSettings,
        discord_state: FakeDiscordState,
        bot_billing_state: FakeBotBillingState,
        bot_knowledge_state: FakeBotKnowledgeState,
    ) -> None:
        settings = web_settings.model_copy(
            update={"rate_limit_review_guild_burst": 1, "rate_limit_review_guild_per_minute": 0.01}
        )
        async with running(
            settings, discord_state, bot_billing_state, bot_knowledge_state
        ) as client:
            await complete_login(client, discord_state, MEMBER)
            for _ in range(3):
                assert (await post(client, discard_path(10), {})).status_code == 403
        async with running(
            settings, discord_state, bot_billing_state, bot_knowledge_state
        ) as client:
            await complete_login(client, discord_state, MODERATOR)
            assert (await post(client, discard_path(10), {})).status_code == 200


# --- the bot failing -----------------------------------------------------------------


class TestTheBotFailing:
    @pytest.mark.parametrize(
        ("setup", "code", "status"),
        [
            ({"knowledge_enabled": False}, "knowledge_disabled", 503),
            ({"routes_missing": True}, "knowledge_unsupported", 503),
            ({"garbage_body": b"<html>"}, "knowledge_unavailable", 503),
            ({"fail_status": 500}, "knowledge_unavailable", 503),
            ({"fail_status": 418, "fail_code": "teapot"}, "knowledge_unavailable", 503),
            ({"fail_status": 503, "fail_code": "busy"}, "knowledge_busy", 503),
            ({"fail_status": 503, "fail_code": "bot_not_ready"}, "knowledge_unavailable", 503),
            (
                {"fail_status": 503, "fail_code": "permission_check_failed"},
                "knowledge_unavailable",
                503,
            ),
            ({"override_body": {"facts": "nope"}}, "knowledge_unavailable", 503),
            ({"secret": "a-different-secret-entirely-000000000000"}, "knowledge_unavailable", 503),
        ],
    )
    async def test_every_failure_is_a_clear_code(
        self,
        moderator: httpx.AsyncClient,
        bot_knowledge_state: FakeBotKnowledgeState,
        setup: dict[str, Any],
        code: str,
        status: int,
    ) -> None:
        for key, value in setup.items():
            setattr(bot_knowledge_state, key, value)
        response = await moderator.get(FACTS)
        assert response.status_code == status
        assert response.json() == {"error": code}
        assert response.headers["cache-control"] == "no-store"

    async def test_review_off_with_knowledge_on(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        bot_knowledge_state.review_enabled = False
        assert (await moderator.get(CANDIDATES)).status_code == 200
        response = await post(moderator, discard_path(10), {})
        assert response.json() == {"error": "review_disabled"}

    @pytest.mark.parametrize(
        "failure",
        [httpx.ReadTimeout("slow"), httpx.ConnectError("down"), httpx.RemoteProtocolError("x")],
    )
    async def test_a_timeout_or_dropped_connection_is_unreachable(
        self, failure: httpx.HTTPError
    ) -> None:
        def handler(_: httpx.Request) -> httpx.Response:
            raise failure

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = BotKnowledgeClient(http, base_url=FAKE_BOT_BASE, secret=SecretStr("s" * 40))
            with pytest.raises(BotKnowledgeError) as caught:
                await client.data(guild_id=GUILD, actor_user_id=MODERATOR)
        assert caught.value.code is BotKnowledgeErrorCode.UNREACHABLE


class TestValidation:
    @pytest.mark.parametrize(
        "url",
        [
            "https://discord.com/channels/1000/11/55",
        ],
    )
    def test_a_good_link_is_kept(self, url: str) -> None:
        assert source_link(url, GUILD) == url

    @pytest.mark.parametrize(
        "url",
        [
            "https://discord.com/channels/2000/11/55",
            "http://discord.com/channels/1000/11/55",
            "https://discord.com.evil.test/channels/1000/11/55",
            "https://discord.com/channels/1000/11/55?x=1",
            "https://discord.com/channels/1000/11/55#frag",
            "https://discord.com/channels/1000/11",
            "https://discord.com/channels/1000/011/55",
            "javascript:alert(1)",
            "https://discord.com/channels/1000/11/55\n",
            " https://discord.com/channels/1000/11/55",
            "https://discord.com/channels/@me/11/55",
            5,
            None,
        ],
    )
    def test_any_other_link_is_dropped(self, url: object) -> None:
        assert source_link(url, GUILD) is None

    async def test_answers_are_cleaned_and_bounded(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        hostile = "‮<img src=x onerror=alert(1)>\u200b" + "x" * 5000
        row = fact(3, hostile, guild_id=GUILD)
        row["source_url"] = "https://discord.com/channels/3000/11/55"
        row["author_id"] = MEMBER
        bot_knowledge_state.guilds[GUILD].facts.append(row)
        body = (await moderator.get(FACTS)).json()
        shown = body["facts"][0]
        assert shown["content"].startswith("<img src=x onerror=alert(1)>x")
        assert "\u202e" not in shown["content"] and "\u200b" not in shown["content"]
        assert len(shown["content"]) == 1000
        assert shown["source_url"] is None
        assert "author_id" not in shown
        assert MEMBER not in json.dumps(body)

    @pytest.mark.parametrize(
        "mutation",
        [
            {"id": 0},
            {"id": 2**53},
            {"id": "2"},
            {"id": True},
            {"status": "pending"},
            {"category": "gossip"},
            {"created_at": "yesterday"},
            {"created_at": "x" * 100},
            {"predecessor_ids": list(range(1, 20))},
            {"content": None},
        ],
    )
    async def test_a_malformed_fact_is_refused_whole(
        self,
        moderator: httpx.AsyncClient,
        bot_knowledge_state: FakeBotKnowledgeState,
        mutation: dict[str, Any],
    ) -> None:
        row = fact(3, "Fine.", guild_id=GUILD)
        row.update(mutation)
        bot_knowledge_state.override_body = {"facts": [row], "next_cursor": None}
        response = await moderator.get(FACTS)
        assert response.json() == {"error": "knowledge_unavailable"}

    async def test_too_many_facts_are_refused(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        rows = [fact(i, "F.", guild_id=GUILD) for i in range(1, 60)]
        bot_knowledge_state.override_body = {"facts": rows, "next_cursor": None}
        assert (await moderator.get(FACTS)).json() == {"error": "knowledge_unavailable"}

    async def test_a_judgement_without_its_fact_is_refused(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        row = candidate(1, "C.", guild_id=GUILD, relationship="contradiction")
        bot_knowledge_state.override_body = {
            "pending_count": 1,
            "candidates": [row],
            "next_cursor": None,
        }
        assert (await moderator.get(CANDIDATES)).json() == {"error": "knowledge_unavailable"}

    async def test_a_data_page_with_a_missing_switch_is_refused(
        self, moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState
    ) -> None:
        from fake_bot_knowledge import data_overview

        overview = data_overview()
        del overview["privacy"]["ai_label"]
        bot_knowledge_state.override_body = overview
        assert (await moderator.get(DATA)).json() == {"error": "knowledge_unavailable"}

    def test_clean_text(self) -> None:
        assert clean_text("a\u2028b\x07c\u202ed", 100) == "a b cd"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("1", 1), ("9007199254740991", 2**53 - 1), ("0", None), ("01", None), (None, None)],
    )
    def test_canonical_row_id(self, raw: str | None, expected: int | None) -> None:
        assert canonical_row_id(raw) == expected


def test_every_new_error_code_is_known() -> None:
    for code in (
        "knowledge_disabled",
        "review_disabled",
        "knowledge_unavailable",
        "knowledge_unsupported",
        "knowledge_busy",
        "fact_not_found",
        "candidate_resolved",
        "contradiction_unconfirmed",
    ):
        assert ErrorCode(code)


async def test_digest_preview_uses_the_knowledge_read_path(
    moderator: httpx.AsyncClient,
    bot_knowledge_state: FakeBotKnowledgeState,
) -> None:
    path = f"{BASE}/digest-preview"
    response = await moderator.get(path)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "guild_id": GUILD,
        "status": "ready",
        "blocks": ["Summary", "Play at six."],
    }
    bot_knowledge_state.guilds[GUILD].admins.clear()
    assert (await moderator.get(path)).status_code == 403


@pytest.mark.parametrize("confirm", [True, False])
async def test_logout_overlaps_review_preparation(
    moderator: httpx.AsyncClient, bot_knowledge_state: FakeBotKnowledgeState, confirm: bool
) -> None:
    decision = (
        post(moderator, confirm_path(10), {"acknowledge_contradiction": False})
        if confirm
        else post(moderator, discard_path(10), {})
    )
    await logout_after_read(moderator, "bot_guilds.get", decision)
    assert not bot_knowledge_state.requests


async def test_logout_overlaps_the_return_of_a_fact_page(moderator: httpx.AsyncClient) -> None:
    await logout_after_read(moderator, "bot_knowledge.fact_page", moderator.get(FACTS))
