"""lyvure.knowledge_api: the dashboard's knowledge and review routes, over HTTP against fakes.

Attacked the way the internal network and a compromised or mistaken web
backend could: no secret, each switch off, actors who are not members or not
admins, a member lookup that fails, facts and candidates of another server,
cursors and page sizes at and past every edge, search texts full of wildcards,
two admins deciding one candidate at once, a contradiction confirmed without
the acknowledgement, and every malformed body. The database is a real
temporary SQLite file; Discord is stand-ins.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import numpy as np
import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer
from pydantic import SecretStr

from lyvure.billing import GracePolicy, PlanGate
from lyvure.billing.internal_api import create_internal_api_app
from lyvure.db.extraction_channel_config import set_extraction_enabled
from lyvure.db.models import FactStatus
from lyvure.db.pending_facts import (
    FactCategory,
    PendingFactStatus,
    SupersessionRelationship,
    get_pending_fact,
    record_relationship_judgement,
    stage_pending_fact,
)
from lyvure.db.repository import (
    create_fact,
    get_active_facts,
    init_schema,
    link_facts,
    supersede_fact,
    supersede_fact_with_existing_successor,
)
from lyvure.knowledge_api import (
    KNOWLEDGE_DATA_PATH,
    KNOWLEDGE_FACT_PATH,
    KNOWLEDGE_FACTS_PATH,
    MAX_FACT_TEXT_LENGTH,
    MAX_HISTORY_EACH_WAY,
    MAX_PAGE_SIZE,
    REVIEW_CANDIDATES_PATH,
    REVIEW_CONFIRM_PATH,
    REVIEW_DISCARD_PATH,
    DataPolicy,
    KnowledgeApi,
    clean_text,
    message_link,
)

NOW = datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC)
SECRET = "internal-knowledge-test-secret-" + "z" * 30
AUTH = {"Authorization": f"Bearer {SECRET}"}
POLICY = GracePolicy(renewal_grace=timedelta(hours=72), payment_failure_grace=timedelta(days=7))

GUILD = 800000000000000001
OTHER_GUILD = 800000000000000002
ADMIN = 4242
MANAGER = 4343
MEMBER = 5353
BOT_ACCOUNT = 7575
CHANNEL = 11
EMBEDDING = np.zeros(4, dtype=np.float32).tobytes()
READ_PATHS = (
    "/internal/v1/guilds/knowledge/digest-preview",
    KNOWLEDGE_FACTS_PATH,
    KNOWLEDGE_FACT_PATH,
    KNOWLEDGE_DATA_PATH,
    REVIEW_CANDIDATES_PATH,
)
WRITE_PATHS = (REVIEW_CONFIRM_PATH, REVIEW_DISCARD_PATH)
ALL_PATHS = (*READ_PATHS, *WRITE_PATHS)
DATA_POLICY = DataPolicy(
    guild_purge_grace_days=30,
    departure_purge_active=False,
    proactive_signal_retention_days=90,
    ask_member_id_retention_days=2,
    onboarding_send_retention_days=30,
    privacy_info=True,
    data_deletion=False,
    data_export=True,
    ai_label=False,
    encryption_at_rest=False,
)


def _not_found() -> discord.NotFound:
    return discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Member")


def _forbidden() -> discord.Forbidden:
    return discord.Forbidden(MagicMock(status=403, reason="Forbidden"), "Missing Access")


@dataclass
class FakeDiscord:
    ready: bool = True
    guilds: dict[int, Any] = field(default_factory=dict)

    def is_ready(self) -> bool:
        return self.ready

    def get_guild(self, guild_id: int, /) -> Any:
        return self.guilds.get(guild_id)


def _guild(guild_id: int, roster: dict[int, Any] | None = None) -> MagicMock:
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = CHANNEL
    guild = MagicMock(spec=discord.Guild)
    guild.id = guild_id
    guild.unavailable = False
    guild.text_channels = [channel]
    members: dict[int, Any] = (
        roster
        if roster is not None
        else {
            ADMIN: discord.Permissions(administrator=True),
            MANAGER: discord.Permissions(manage_guild=True),
            MEMBER: discord.Permissions(send_messages=True),
            BOT_ACCOUNT: discord.Permissions(administrator=True),
        }
    )

    async def fetch_member(user_id: int) -> Any:
        found = members.get(user_id)
        if found is None:
            raise _not_found()
        if isinstance(found, BaseException):
            raise found
        member = MagicMock(spec=discord.Member)
        member.bot = user_id == BOT_ACCOUNT
        member.guild_permissions = found
        return member

    guild.fetch_member = AsyncMock(side_effect=fetch_member)
    return guild


@dataclass
class Harness:
    client: TestClient
    conn: aiosqlite.Connection
    discord: FakeDiscord
    api: KnowledgeApi

    async def post(self, path: str, body: Any, **kwargs: Any) -> Any:
        headers = {**AUTH, **kwargs.pop("headers", {})}
        if isinstance(body, (bytes, str)):
            return await self.client.post(path, data=body, headers=headers, **kwargs)
        return await self.client.post(path, json=body, headers=headers, **kwargs)

    async def ok(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        response = await self.post(path, body)
        assert response.status == 200, await response.text()
        result: dict[str, Any] = await response.json()
        return result


def _gate() -> PlanGate:
    return PlanGate(enforced=False, policy=POLICY, complimentary_guild_ids=frozenset(), records=[])


async def _harness(
    tmp_path: Path, *, knowledge: bool = True, review: bool = True, model: object = "model"
) -> Harness:
    conn = await aiosqlite.connect(tmp_path / "lyvure.db")
    await init_schema(conn)
    fake = FakeDiscord(guilds={GUILD: _guild(GUILD), OTHER_GUILD: _guild(OTHER_GUILD)})
    api = KnowledgeApi(
        conn=conn,
        client=fake,
        embedding_model=lambda: model,  # type: ignore[arg-type,return-value]
        knowledge_enabled=knowledge,
        review_enabled=review,
        policy=DATA_POLICY,
        member_lookup_timeout_seconds=0.2,
    )
    app = create_internal_api_app(conn, _gate(), secret=SecretStr(SECRET), knowledge=api)
    client = TestClient(TestServer(app))
    await client.start_server()
    return Harness(client, conn, fake, api)


@pytest_asyncio.fixture
async def harness(tmp_path: Path) -> AsyncIterator[Harness]:
    built = await _harness(tmp_path)
    try:
        yield built
    finally:
        await built.client.close()
        await built.conn.close()


@pytest.fixture(autouse=True)
def no_variant_generation() -> Any:
    with patch(
        "lyvure.facts_service.generate_variants_for_fact", AsyncMock(return_value=[])
    ) as mocked:
        yield mocked


def page(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "guild_id": str(GUILD),
        "actor_user_id": str(ADMIN),
        "status": "all",
        "query": None,
        "cursor": None,
        "limit": 10,
    }
    body.update(overrides)
    return body


def ident(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"guild_id": str(GUILD), "actor_user_id": str(ADMIN)}
    body.update(overrides)
    return body


def candidates(**overrides: Any) -> dict[str, Any]:
    return ident(**{"cursor": None, "limit": 10, **overrides})


def confirm(pending_id: int, *, acknowledge: bool = False, **overrides: Any) -> dict[str, Any]:
    return ident(pending_id=pending_id, acknowledge_contradiction=acknowledge, **overrides)


async def add_fact(conn: aiosqlite.Connection, content: str, *, guild: int = GUILD, msg: int = 1):
    return await create_fact(
        conn,
        guild_id=guild,
        channel_id=CHANNEL,
        message_id=msg,
        content=content,
        embedding=EMBEDDING,
        source_author_id=ADMIN,
    )


async def add_candidate(
    conn: aiosqlite.Connection,
    content: str,
    *,
    guild: int = GUILD,
    msg: int = 100,
    similar: int | None = None,
    relationship: SupersessionRelationship | None = None,
):
    candidate = await stage_pending_fact(
        conn,
        guild_id=guild,
        channel_id=CHANNEL,
        message_id=msg,
        content=content,
        embedding=EMBEDDING,
        category=FactCategory.RULE,
        similar_fact_id=similar,
        similar_fact_score=0.8 if similar is not None else None,
        source_author_id=MEMBER,
    )
    assert candidate is not None
    if relationship is not None:
        assert await record_relationship_judgement(
            conn,
            guild_id=guild,
            pending_id=candidate.id,
            relationship=relationship,
            reasoning="Both name a different day\u202e for the same raid.",
        )
    return candidate


# --- the switches and the secret ---------------------------------------------------------


class TestDarkByDefault:
    async def test_without_a_service_every_route_says_disabled(self) -> None:
        conn = await aiosqlite.connect(":memory:")
        await init_schema(conn)
        app = create_internal_api_app(conn, _gate(), secret=SecretStr(SECRET))
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            for path in ALL_PATHS:
                response = await client.post(path, json={}, headers=AUTH)
                assert response.status == 503
                assert await response.json() == {"error": "knowledge_disabled"}
        finally:
            await client.close()
            await conn.close()

    @pytest.mark.parametrize("path", ALL_PATHS)
    async def test_knowledge_off_closes_every_route_without_reading_the_body(
        self, tmp_path: Path, path: str
    ) -> None:
        harness = await _harness(tmp_path, knowledge=False, review=True)
        try:
            response = await harness.post(path, b"{not json")
            assert response.status == 503
            assert await response.json() == {"error": "knowledge_disabled"}
        finally:
            await harness.client.close()
            await harness.conn.close()

    async def test_review_off_closes_only_the_writes(self, tmp_path: Path) -> None:
        harness = await _harness(tmp_path, knowledge=True, review=False)
        try:
            candidate = await add_candidate(harness.conn, "Raids start at 8.")
            for path in WRITE_PATHS:
                response = await harness.post(path, confirm(candidate.id))
                assert response.status == 503
                assert await response.json() == {"error": "review_disabled"}
            listed = await harness.ok(REVIEW_CANDIDATES_PATH, candidates())
            assert listed["pending_count"] == 1
            stored = await get_pending_fact(harness.conn, guild_id=GUILD, pending_id=candidate.id)
            assert stored is not None and stored.status is PendingFactStatus.PENDING
        finally:
            await harness.client.close()
            await harness.conn.close()

    @pytest.mark.parametrize("path", ALL_PATHS)
    @pytest.mark.parametrize(
        "headers", [{}, {"Authorization": ""}, {"Authorization": f"Bearer {SECRET[:-1]}"}]
    )
    async def test_the_secret_is_checked_before_anything(
        self, harness: Harness, path: str, headers: dict[str, str]
    ) -> None:
        response = await harness.client.post(path, json=page(), headers=headers)
        assert response.status == 401
        assert await response.json() == {"error": "unauthorized"}

    async def test_two_authorization_headers_are_refused(self, harness: Harness) -> None:
        response = await harness.client.post(
            KNOWLEDGE_FACTS_PATH,
            json=page(),
            headers=[("Authorization", AUTH["Authorization"])] * 2,
        )
        assert response.status == 401


# --- who may read ------------------------------------------------------------------------


class TestWhoMayAct:
    @pytest.mark.parametrize("actor", [ADMIN, MANAGER])
    async def test_administrator_and_manage_server_may_read(
        self, harness: Harness, actor: int
    ) -> None:
        await add_fact(harness.conn, "The server opens at 9.")
        body = await harness.ok(KNOWLEDGE_FACTS_PATH, page(actor_user_id=str(actor)))
        assert [fact["content"] for fact in body["facts"]] == ["The server opens at 9."]

    @pytest.mark.parametrize(
        ("actor", "code", "status"),
        [
            (MEMBER, "actor_not_permitted", 403),
            (BOT_ACCOUNT, "actor_not_permitted", 403),
            (999, "actor_not_member", 403),
        ],
    )
    @pytest.mark.parametrize("path", ALL_PATHS)
    async def test_anyone_else_is_refused_on_every_route(
        self, harness: Harness, actor: int, code: str, status: int, path: str
    ) -> None:
        candidate = await add_candidate(harness.conn, "Raids start at 8.")
        bodies = {
            KNOWLEDGE_FACTS_PATH: page(actor_user_id=str(actor)),
            KNOWLEDGE_FACT_PATH: ident(actor_user_id=str(actor), fact_id=1),
            KNOWLEDGE_DATA_PATH: ident(actor_user_id=str(actor)),
            "/internal/v1/guilds/knowledge/digest-preview": ident(actor_user_id=str(actor)),
            REVIEW_CANDIDATES_PATH: candidates(actor_user_id=str(actor)),
            REVIEW_CONFIRM_PATH: confirm(candidate.id, actor_user_id=str(actor)),
            REVIEW_DISCARD_PATH: ident(actor_user_id=str(actor), pending_id=candidate.id),
        }
        response = await harness.post(path, bodies[path])
        assert response.status == status
        assert await response.json() == {"error": code}
        stored = await get_pending_fact(harness.conn, guild_id=GUILD, pending_id=candidate.id)
        assert stored is not None and stored.status is PendingFactStatus.PENDING

    @pytest.mark.parametrize("failure", [_forbidden(), TimeoutError(), RuntimeError("boom")])
    async def test_a_failing_member_lookup_refuses(
        self, harness: Harness, failure: BaseException
    ) -> None:
        harness.discord.guilds[GUILD] = _guild(GUILD, {ADMIN: failure})
        response = await harness.post(KNOWLEDGE_FACTS_PATH, page())
        assert response.status == 503
        assert await response.json() == {"error": "permission_check_failed"}

    async def test_a_hanging_member_lookup_refuses_in_time(self, harness: Harness) -> None:
        guild = _guild(GUILD)

        async def hang(_: int) -> Any:
            await asyncio.sleep(5)

        guild.fetch_member = AsyncMock(side_effect=hang)
        harness.discord.guilds[GUILD] = guild
        response = await harness.post(KNOWLEDGE_FACTS_PATH, page())
        assert await response.json() == {"error": "permission_check_failed"}

    async def test_a_bot_that_is_not_ready_refuses(self, harness: Harness) -> None:
        harness.discord.ready = False
        response = await harness.post(KNOWLEDGE_DATA_PATH, ident())
        assert await response.json() == {"error": "bot_not_ready"}

    async def test_a_server_lyvure_is_not_in_is_refused(self, harness: Harness) -> None:
        response = await harness.post(KNOWLEDGE_FACTS_PATH, page(guild_id="900000000000000009"))
        assert response.status == 404
        assert await response.json() == {"error": "lyvure_not_in_guild"}

    async def test_the_admin_of_one_server_cannot_read_another(self, harness: Harness) -> None:
        harness.discord.guilds[OTHER_GUILD] = _guild(OTHER_GUILD, {MEMBER: discord.Permissions()})
        await add_fact(harness.conn, "Secret of the other server.", guild=OTHER_GUILD)
        response = await harness.post(KNOWLEDGE_FACTS_PATH, page(guild_id=str(OTHER_GUILD)))
        assert await response.json() == {"error": "actor_not_member"}


# --- the fact list -----------------------------------------------------------------------


class TestFactPage:
    async def test_an_empty_server_has_an_empty_first_page(self, harness: Harness) -> None:
        body = await harness.ok(KNOWLEDGE_FACTS_PATH, page())
        assert body == {"facts": [], "next_cursor": None}

    async def test_a_fact_carries_exactly_the_documented_fields(self, harness: Harness) -> None:
        fact = await add_fact(harness.conn, "The server opens at 9.", msg=77)
        body = await harness.ok(KNOWLEDGE_FACTS_PATH, page())
        assert body["facts"] == [
            {
                "id": fact.id,
                "content": "The server opens at 9.",
                "status": "active",
                "created_at": fact.created_at.isoformat(),
                "superseded_at": None,
                "category": None,
                "successor_id": None,
                "predecessor_ids": [],
                "source_url": f"https://discord.com/channels/{GUILD}/{CHANNEL}/77",
            }
        ]

    async def test_no_member_id_ever_appears(self, harness: Harness) -> None:
        candidate = await add_candidate(harness.conn, "Raids start at 8.")
        await harness.ok(REVIEW_CONFIRM_PATH, confirm(candidate.id))
        for path, body in (
            (KNOWLEDGE_FACTS_PATH, page()),
            (KNOWLEDGE_FACT_PATH, ident(fact_id=1)),
            (KNOWLEDGE_DATA_PATH, ident()),
            (REVIEW_CANDIDATES_PATH, candidates()),
        ):
            text = await (await harness.post(path, body)).text()
            for member_id in (ADMIN, MEMBER):
                assert str(member_id) not in text

    async def test_pages_follow_one_another_without_repeats_or_gaps(self, harness: Harness) -> None:
        for index in range(23):
            await add_fact(harness.conn, f"Fact number {index}.", msg=index + 1)
        seen: list[int] = []
        cursor = None
        while True:
            body = await harness.ok(KNOWLEDGE_FACTS_PATH, page(cursor=cursor, limit=10))
            seen.extend(fact["id"] for fact in body["facts"])
            cursor = body["next_cursor"]
            if cursor is None:
                break
        assert seen == sorted(seen, reverse=True)
        assert len(seen) == len(set(seen)) == 23

    async def test_an_exactly_full_last_page_says_it_is_the_last(self, harness: Harness) -> None:
        for index in range(10):
            await add_fact(harness.conn, f"Fact {index}.", msg=index + 1)
        body = await harness.ok(KNOWLEDGE_FACTS_PATH, page(limit=10))
        assert len(body["facts"]) == 10
        assert body["next_cursor"] is None

    async def test_a_page_of_one(self, harness: Harness) -> None:
        for index in range(3):
            await add_fact(harness.conn, f"Fact {index}.", msg=index + 1)
        body = await harness.ok(KNOWLEDGE_FACTS_PATH, page(limit=1))
        assert len(body["facts"]) == 1
        assert body["next_cursor"] == body["facts"][0]["id"]

    @pytest.mark.parametrize("limit", [0, -1, MAX_PAGE_SIZE + 1, 10_000, 1.5, "10", True, None])
    async def test_a_page_size_out_of_bounds_is_refused(self, harness: Harness, limit: Any) -> None:
        response = await harness.post(KNOWLEDGE_FACTS_PATH, page(limit=limit))
        assert response.status == 400
        assert await response.json() == {"error": "invalid_request"}

    @pytest.mark.parametrize("cursor", [0, -5, 2**63, 10**30, "12", 1.0, True, [1], {"id": 1}])
    async def test_a_malformed_cursor_is_refused(self, harness: Harness, cursor: Any) -> None:
        response = await harness.post(KNOWLEDGE_FACTS_PATH, page(cursor=cursor))
        assert response.status == 400

    async def test_a_cursor_from_another_server_reveals_nothing(self, harness: Harness) -> None:
        mine = await add_fact(harness.conn, "Mine.", msg=1)
        theirs = await add_fact(harness.conn, "Theirs.", guild=OTHER_GUILD, msg=2)
        body = await harness.ok(KNOWLEDGE_FACTS_PATH, page(cursor=theirs.id + 1000))
        assert [fact["id"] for fact in body["facts"]] == [mine.id]

    async def test_the_status_filter(self, harness: Harness) -> None:
        old = await add_fact(harness.conn, "Raids are on Friday.", msg=1)
        new = await supersede_fact(
            harness.conn,
            old_fact_id=old.id,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=2,
            content="Raids are on Saturday.",
            embedding=EMBEDDING,
        )
        active = await harness.ok(KNOWLEDGE_FACTS_PATH, page(status="active"))
        superseded = await harness.ok(KNOWLEDGE_FACTS_PATH, page(status="superseded"))
        both = await harness.ok(KNOWLEDGE_FACTS_PATH, page(status="all"))
        assert [fact["id"] for fact in active["facts"]] == [new.id]
        assert [fact["id"] for fact in superseded["facts"]] == [old.id]
        assert superseded["facts"][0]["successor_id"] == new.id
        assert active["facts"][0]["predecessor_ids"] == [old.id]
        assert [fact["id"] for fact in both["facts"]] == [new.id, old.id]

    @pytest.mark.parametrize("status", ["ACTIVE", "pending", "", None, 1])
    async def test_an_unknown_filter_is_refused(self, harness: Harness, status: Any) -> None:
        response = await harness.post(KNOWLEDGE_FACTS_PATH, page(status=status))
        assert response.status == 400

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("100%", ["Discount is 100% today."]),
            ("%", ["Discount is 100% today."]),
            ("_", ["Use snake_case names."]),
            ("\\", ["Paths use a \\ separator."]),
            ("raid", ["Raids are on Friday 🐉."]),
            ("🐉", ["Raids are on Friday 🐉."]),
            ("Prüfung", ["Die Prüfung ist am Montag."]),
            ("  ", None),
            ("nothing matches", []),
        ],
    )
    async def test_search_matches_literally(
        self, harness: Harness, query: str, expected: list[str] | None
    ) -> None:
        texts = [
            "Discount is 100% today.",
            "Use snake_case names.",
            "Paths use a \\ separator.",
            "Raids are on Friday 🐉.",
            "Die Prüfung ist am Montag.",
        ]
        for index, text in enumerate(texts):
            await add_fact(harness.conn, text, msg=index + 1)
        body = await harness.ok(KNOWLEDGE_FACTS_PATH, page(query=query))
        found = [fact["content"] for fact in body["facts"]]
        if expected is None:
            assert sorted(found) == sorted(texts)
        else:
            assert found == expected

    @pytest.mark.parametrize("query", ["a\x00b", "line\nbreak", "\ud800", "x" * 101, 5, ["a"]])
    async def test_a_search_text_that_is_not_plain_text_is_refused(
        self, harness: Harness, query: Any
    ) -> None:
        response = await harness.post(KNOWLEDGE_FACTS_PATH, page(query=query))
        assert response.status == 400

    async def test_a_bidirectional_mark_in_a_search_is_harmless(self, harness: Harness) -> None:
        await add_fact(harness.conn, "Plain text.")
        body = await harness.ok(KNOWLEDGE_FACTS_PATH, page(query="\u202eText"))
        assert body["facts"] == []

    async def test_a_search_over_many_rows_stays_one_bounded_page(self, harness: Harness) -> None:
        rows = [
            (
                GUILD,
                CHANNEL,
                index + 1,
                f"Rule {index} applies.",
                EMBEDDING,
                "active",
                NOW.isoformat(),
            )
            for index in range(5000)
        ]
        await harness.conn.executemany(
            "INSERT INTO facts (guild_id, channel_id, message_id, content, embedding, status, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        await harness.conn.commit()
        body = await harness.ok(KNOWLEDGE_FACTS_PATH, page(query="Rule", limit=MAX_PAGE_SIZE))
        assert len(body["facts"]) == MAX_PAGE_SIZE
        assert body["next_cursor"] is not None


# --- the text that leaves --------------------------------------------------------------


class TestCleanText:
    def test_format_characters_are_removed_and_controls_become_spaces(self) -> None:
        assert clean_text("a\u202eb\u200bc\x00d\ne", 100) == "abc d e"

    def test_a_long_text_is_cut_with_an_ellipsis(self) -> None:
        cut = clean_text("x" * 5000, MAX_FACT_TEXT_LENGTH)
        assert len(cut) == MAX_FACT_TEXT_LENGTH
        assert cut.endswith("…")

    def test_markup_is_left_as_text_for_the_page_to_escape(self) -> None:
        assert clean_text("<script>alert(1)</script>", 100) == "<script>alert(1)</script>"

    @pytest.mark.parametrize("raw", [None, 5, b"bytes"])
    def test_anything_but_text_is_empty(self, raw: object) -> None:
        assert clean_text(raw, 10) == ""


class TestMessageLink:
    def test_a_full_reference_is_a_discord_link(self) -> None:
        assert message_link(1, 2, 3) == "https://discord.com/channels/1/2/3"

    @pytest.mark.parametrize(("channel", "message"), [(0, 0), (0, 5), (5, 0), (-1, 5)])
    def test_a_removed_reference_has_no_link(self, channel: int, message: int) -> None:
        assert message_link(1, channel, message) is None

    async def test_a_fact_whose_link_was_removed_has_a_null_source(self, harness: Harness) -> None:
        fact = await add_fact(harness.conn, "Kept without its link.")
        await harness.conn.execute(
            "UPDATE facts SET channel_id = 0, message_id = 0 WHERE id = ?", (fact.id,)
        )
        await harness.conn.commit()
        body = await harness.ok(KNOWLEDGE_FACTS_PATH, page())
        assert body["facts"][0]["source_url"] is None


# --- one fact ----------------------------------------------------------------------------


class TestFactDetail:
    async def test_it_shows_the_history_in_order_and_the_links(self, harness: Harness) -> None:
        first = await add_fact(harness.conn, "Raids are on Friday.", msg=1)
        second = await supersede_fact(
            harness.conn,
            old_fact_id=first.id,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=2,
            content="Raids are on Saturday.",
            embedding=EMBEDDING,
        )
        third = await supersede_fact(
            harness.conn,
            old_fact_id=second.id,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=3,
            content="Raids are on Sunday.",
            embedding=EMBEDDING,
        )
        other = await add_fact(harness.conn, "Bring potions to raids.", msg=4)
        assert await link_facts(
            harness.conn, guild_id=GUILD, fact_id_1=third.id, fact_id_2=other.id
        )

        body = await harness.ok(KNOWLEDGE_FACT_PATH, ident(fact_id=second.id))
        assert body["fact"]["id"] == second.id
        assert body["fact"]["status"] == "superseded"
        assert [item["id"] for item in body["history"]] == [first.id, second.id, third.id]
        assert body["linked"] == []
        linked = await harness.ok(KNOWLEDGE_FACT_PATH, ident(fact_id=third.id))
        assert [item["id"] for item in linked["linked"]] == [other.id]

    async def test_several_predecessors_are_all_in_the_history(self, harness: Harness) -> None:
        one = await add_fact(harness.conn, "A.", msg=1)
        two = await add_fact(harness.conn, "B.", msg=2)
        merged = await add_fact(harness.conn, "A and B.", msg=3)
        for old in (one, two):
            await supersede_fact_with_existing_successor(
                harness.conn, old_fact_id=old.id, new_fact_id=merged.id, guild_id=GUILD
            )
        body = await harness.ok(KNOWLEDGE_FACT_PATH, ident(fact_id=merged.id))
        assert [item["id"] for item in body["history"]] == [one.id, two.id, merged.id]
        assert body["fact"]["predecessor_ids"] == [one.id, two.id]

    async def test_a_cyclic_or_endless_chain_stays_bounded(self, harness: Harness) -> None:
        facts = [await add_fact(harness.conn, f"F{index}.", msg=index + 1) for index in range(60)]
        for older, newer in itertools.pairwise(facts):
            await harness.conn.execute(
                "UPDATE facts SET status = 'superseded', superseded_by_id = ? WHERE id = ?",
                (newer.id, older.id),
            )
        await harness.conn.execute(
            "UPDATE facts SET status = 'superseded', superseded_by_id = ? WHERE id = ?",
            (facts[0].id, facts[-1].id),
        )
        await harness.conn.commit()
        body = await harness.ok(KNOWLEDGE_FACT_PATH, ident(fact_id=facts[30].id))
        assert len(body["history"]) <= 2 * MAX_HISTORY_EACH_WAY + 1

    async def test_a_fact_of_another_server_is_simply_not_found(self, harness: Harness) -> None:
        theirs = await add_fact(harness.conn, "Theirs.", guild=OTHER_GUILD)
        response = await harness.post(KNOWLEDGE_FACT_PATH, ident(fact_id=theirs.id))
        missing = await harness.post(KNOWLEDGE_FACT_PATH, ident(fact_id=theirs.id + 999))
        assert response.status == missing.status == 404
        assert await response.json() == await missing.json() == {"error": "fact_not_found"}

    @pytest.mark.parametrize("fact_id", [0, -1, "1", 2**63, None, 1.5])
    async def test_a_malformed_fact_id_is_refused(self, harness: Harness, fact_id: Any) -> None:
        response = await harness.post(KNOWLEDGE_FACT_PATH, ident(fact_id=fact_id))
        assert response.status == 400


# --- the review queue ----------------------------------------------------------------


class TestCandidatePage:
    async def test_candidates_come_oldest_first_with_the_judgement(self, harness: Harness) -> None:
        old = await add_fact(harness.conn, "Raids are on Friday.", msg=1)
        plain = await add_candidate(harness.conn, "Bring potions.", msg=101)
        judged = await add_candidate(
            harness.conn,
            "Raids are on Saturday.",
            msg=102,
            similar=old.id,
            relationship=SupersessionRelationship.CONTRADICTION,
        )
        body = await harness.ok(REVIEW_CANDIDATES_PATH, candidates())
        assert body["pending_count"] == 2
        assert [c["id"] for c in body["candidates"]] == [plain.id, judged.id]
        first, second = body["candidates"]
        assert first["similar_fact"] is None and first["relationship"] is None
        assert first["category"] == "rule"
        assert first["source_url"] == f"https://discord.com/channels/{GUILD}/{CHANNEL}/101"
        assert second["similar_fact"]["id"] == old.id
        assert second["relationship"] == {
            "kind": "contradiction",
            "reasoning": "Both name a different day for the same raid.",
        }

    async def test_a_judgement_without_its_fact_is_not_shown(self, harness: Harness) -> None:
        old = await add_fact(harness.conn, "Raids are on Friday.", msg=1)
        await add_candidate(
            harness.conn,
            "Raids are on Saturday.",
            similar=old.id,
            relationship=SupersessionRelationship.SUPERSESSION,
        )
        await harness.conn.execute("PRAGMA foreign_keys = OFF")
        await harness.conn.execute("DELETE FROM facts WHERE id = ?", (old.id,))
        await harness.conn.commit()
        body = await harness.ok(REVIEW_CANDIDATES_PATH, candidates())
        assert body["candidates"][0]["similar_fact"] is None
        assert body["candidates"][0]["relationship"] is None

    async def test_pages_and_other_servers(self, harness: Harness) -> None:
        mine = [await add_candidate(harness.conn, f"C{i}.", msg=200 + i) for i in range(5)]
        await add_candidate(harness.conn, "Theirs.", guild=OTHER_GUILD, msg=300)
        first = await harness.ok(REVIEW_CANDIDATES_PATH, candidates(limit=3))
        second = await harness.ok(
            REVIEW_CANDIDATES_PATH, candidates(limit=3, cursor=first["next_cursor"])
        )
        assert [c["id"] for c in first["candidates"] + second["candidates"]] == [c.id for c in mine]
        assert second["next_cursor"] is None
        assert first["pending_count"] == 5


# --- deciding ----------------------------------------------------------------------------


class TestDecide:
    async def test_confirming_creates_exactly_one_fact(
        self, harness: Harness, no_variant_generation: AsyncMock
    ) -> None:
        candidate = await add_candidate(harness.conn, "Raids start at 8.")
        body = await harness.ok(REVIEW_CONFIRM_PATH, confirm(candidate.id))
        facts = await get_active_facts(harness.conn, GUILD)
        assert [fact.content for fact in facts] == ["Raids start at 8."]
        assert body == {"fact_id": facts[0].id, "pending_count": 0}
        stored = await get_pending_fact(harness.conn, guild_id=GUILD, pending_id=candidate.id)
        assert stored is not None
        assert stored.status is PendingFactStatus.CONFIRMED
        assert stored.resolved_by_id == ADMIN
        await asyncio.sleep(0)
        no_variant_generation.assert_awaited_once()

    async def test_discarding_writes_no_fact(self, harness: Harness) -> None:
        candidate = await add_candidate(harness.conn, "Raids start at 8.")
        body = await harness.ok(REVIEW_DISCARD_PATH, ident(pending_id=candidate.id))
        assert body == {"pending_count": 0}
        assert await get_active_facts(harness.conn, GUILD) == []
        stored = await get_pending_fact(harness.conn, guild_id=GUILD, pending_id=candidate.id)
        assert stored is not None and stored.status is PendingFactStatus.DISCARDED

    async def test_a_contradiction_needs_the_acknowledgement(self, harness: Harness) -> None:
        old = await add_fact(harness.conn, "Raids are on Friday.", msg=1)
        candidate = await add_candidate(
            harness.conn,
            "Raids are on Saturday.",
            similar=old.id,
            relationship=SupersessionRelationship.CONTRADICTION,
        )
        refused = await harness.post(REVIEW_CONFIRM_PATH, confirm(candidate.id))
        assert refused.status == 409
        assert await refused.json() == {"error": "contradiction_unconfirmed"}
        assert len(await get_active_facts(harness.conn, GUILD)) == 1
        await harness.ok(REVIEW_CONFIRM_PATH, confirm(candidate.id, acknowledge=True))
        assert len(await get_active_facts(harness.conn, GUILD)) == 2

    async def test_a_contradiction_may_be_discarded_without_it(self, harness: Harness) -> None:
        old = await add_fact(harness.conn, "Raids are on Friday.", msg=1)
        candidate = await add_candidate(
            harness.conn, "x", similar=old.id, relationship=SupersessionRelationship.CONTRADICTION
        )
        await harness.ok(REVIEW_DISCARD_PATH, ident(pending_id=candidate.id))

    @pytest.mark.parametrize("acknowledge", ["true", 1, None])
    async def test_the_acknowledgement_must_be_a_real_boolean(
        self, harness: Harness, acknowledge: Any
    ) -> None:
        candidate = await add_candidate(harness.conn, "Raids start at 8.")
        body = confirm(candidate.id)
        body["acknowledge_contradiction"] = acknowledge
        response = await harness.post(REVIEW_CONFIRM_PATH, body)
        assert response.status == 400

    async def test_the_acknowledgement_is_required(self, harness: Harness) -> None:
        candidate = await add_candidate(harness.conn, "Raids start at 8.")
        response = await harness.post(REVIEW_CONFIRM_PATH, ident(pending_id=candidate.id))
        assert response.status == 400

    @pytest.mark.parametrize("path", WRITE_PATHS)
    async def test_unknown_foreign_and_decided_candidates_look_the_same(
        self, harness: Harness, path: str
    ) -> None:
        theirs = await add_candidate(harness.conn, "Theirs.", guild=OTHER_GUILD, msg=1)
        decided = await add_candidate(harness.conn, "Mine.", msg=2)
        await harness.ok(REVIEW_DISCARD_PATH, ident(pending_id=decided.id))
        answers = []
        for pending_id in (theirs.id, decided.id, 999_999):
            body = (
                confirm(pending_id) if path == REVIEW_CONFIRM_PATH else ident(pending_id=pending_id)
            )
            response = await harness.post(path, body)
            answers.append((response.status, await response.json()))
        assert answers == [(409, {"error": "candidate_resolved"})] * 3
        stored = await get_pending_fact(harness.conn, guild_id=OTHER_GUILD, pending_id=theirs.id)
        assert stored is not None and stored.status is PendingFactStatus.PENDING

    async def test_two_admins_confirming_at_once_create_one_fact(self, harness: Harness) -> None:
        candidate = await add_candidate(harness.conn, "Raids start at 8.")
        responses = await asyncio.gather(
            harness.post(REVIEW_CONFIRM_PATH, confirm(candidate.id)),
            harness.post(REVIEW_CONFIRM_PATH, confirm(candidate.id, actor_user_id=str(MANAGER))),
            harness.post(REVIEW_DISCARD_PATH, ident(pending_id=candidate.id)),
        )
        statuses = sorted(response.status for response in responses)
        assert statuses == [200, 409, 409]
        assert len(await get_active_facts(harness.conn, GUILD)) <= 1

    async def test_a_decision_made_in_discord_meanwhile_wins(self, harness: Harness) -> None:
        candidate = await add_candidate(harness.conn, "Raids start at 8.")
        real_get = get_pending_fact

        async def stale_read(conn: aiosqlite.Connection, **kwargs: Any) -> Any:
            snapshot = await real_get(conn, **kwargs)
            await conn.execute(
                "UPDATE pending_facts SET status = 'discarded' WHERE id = ?", (candidate.id,)
            )
            await conn.commit()
            return snapshot

        with patch("lyvure.knowledge_api.get_pending_fact", stale_read):
            response = await harness.post(REVIEW_CONFIRM_PATH, confirm(candidate.id))
        assert await response.json() == {"error": "candidate_resolved"}
        assert await get_active_facts(harness.conn, GUILD) == []

    async def test_a_failure_while_confirming_leaves_no_half_state(self, harness: Harness) -> None:
        candidate = await add_candidate(harness.conn, "Raids start at 8.")
        with (
            patch(
                "lyvure.db.pending_facts.insert_fact_within_transaction",
                AsyncMock(side_effect=RuntimeError("disk gone")),
            ),
            pytest.raises(RuntimeError),
        ):
            from lyvure.db.pending_facts import confirm_pending_fact

            await confirm_pending_fact(
                harness.conn, guild_id=GUILD, pending_id=candidate.id, resolved_by_id=ADMIN
            )
        stored = await get_pending_fact(harness.conn, guild_id=GUILD, pending_id=candidate.id)
        assert stored is not None and stored.status is PendingFactStatus.PENDING
        assert await get_active_facts(harness.conn, GUILD) == []
        await harness.ok(REVIEW_CONFIRM_PATH, confirm(candidate.id))

    async def test_without_the_embedding_model_nothing_is_written(self, tmp_path: Path) -> None:
        harness = await _harness(tmp_path, model=None)
        try:
            candidate = await add_candidate(harness.conn, "Raids start at 8.")
            response = await harness.post(REVIEW_CONFIRM_PATH, confirm(candidate.id))
            assert await response.json() == {"error": "bot_not_ready"}
            assert await get_active_facts(harness.conn, GUILD) == []
        finally:
            await harness.client.close()
            await harness.conn.close()

    async def test_a_busy_server_is_told_so(self, harness: Harness) -> None:
        from lyvure.internal_access import GuildLocks

        harness.api.locks = GuildLocks(wait_seconds=0.05)
        candidate = await add_candidate(harness.conn, "Raids start at 8.")
        async with harness.api.locks.hold(GUILD):
            response = await harness.post(REVIEW_CONFIRM_PATH, confirm(candidate.id))
        assert await response.json() == {"error": "busy"}

    async def test_the_log_names_no_member_server_or_text(
        self, harness: Harness, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG, logger="lyvure")
        candidate = await add_candidate(harness.conn, "Raids start at eight sharp.")
        await harness.ok(REVIEW_CONFIRM_PATH, confirm(candidate.id))
        await harness.post(REVIEW_CONFIRM_PATH, confirm(candidate.id, actor_user_id=str(MEMBER)))
        text = "\n".join(record.getMessage() for record in caplog.records)
        for secret in (str(ADMIN), str(MEMBER), str(GUILD), "eight sharp"):
            assert secret not in text


# --- the data overview -----------------------------------------------------------------


class TestDataOverview:
    async def test_it_counts_and_reports_switches_as_booleans(self, harness: Harness) -> None:
        old = await add_fact(harness.conn, "A.", msg=1)
        await supersede_fact(
            harness.conn,
            old_fact_id=old.id,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=2,
            content="B.",
            embedding=EMBEDDING,
        )
        third = await add_fact(harness.conn, "C.", msg=3)
        fourth = await add_fact(harness.conn, "D.", msg=4)
        await link_facts(harness.conn, guild_id=GUILD, fact_id_1=third.id, fact_id_2=fourth.id)
        await add_candidate(harness.conn, "Open.", msg=10)
        decided = await add_candidate(harness.conn, "Gone.", msg=11)
        await harness.ok(REVIEW_DISCARD_PATH, ident(pending_id=decided.id))
        await add_fact(harness.conn, "Other server.", guild=OTHER_GUILD, msg=5)
        await set_extraction_enabled(
            harness.conn, guild_id=GUILD, channel_id=CHANNEL, enabled=True, updated_by_id=ADMIN
        )

        body = await harness.ok(KNOWLEDGE_DATA_PATH, ident())
        assert body["counts"] == {
            "facts_active": 3,
            "facts_superseded": 1,
            "links": 1,
            "candidates_open": 1,
            "candidates_confirmed": 0,
            "candidates_discarded": 1,
        }
        assert body["capture"] == {
            "extraction_channels": 1,
            "proactive_channels": 0,
            "digest_on": False,
            "onboarding_on": False,
        }
        assert body["retention"]["guild_purge_grace_days"] == 30
        assert body["retention"]["departure_purge_active"] is False
        assert all(isinstance(value, bool) for value in body["privacy"].values())
        assert body["privacy"]["data_export"] is True

    async def test_an_empty_server_counts_zero(self, harness: Harness) -> None:
        body = await harness.ok(KNOWLEDGE_DATA_PATH, ident())
        assert set(body["counts"].values()) == {0}


# --- malformed requests ----------------------------------------------------------------


class TestMalformed:
    @pytest.mark.parametrize("path", ALL_PATHS)
    @pytest.mark.parametrize(
        "raw",
        [
            b"",
            b"[]",
            b"{not json",
            b'{"guild_id": "1", "guild_id": "2"}',
            b'{"limit": NaN}',
            b"\xff\xfe",
        ],
    )
    async def test_ambiguous_or_broken_json_is_refused(
        self, harness: Harness, path: str, raw: bytes
    ) -> None:
        response = await harness.post(path, raw, headers={"Content-Type": "application/json"})
        assert response.status == 400

    @pytest.mark.parametrize("path", ALL_PATHS)
    async def test_a_form_is_refused(self, harness: Harness, path: str) -> None:
        response = await harness.post(
            path, "guild_id=1", headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        assert response.status == 415

    @pytest.mark.parametrize(
        "guild_id",
        [
            GUILD,
            f"0{GUILD}",
            f" {GUILD}",
            "８００",
            "9" * 20,
            str(2**63),
            "-1",
            "",
        ],
    )
    async def test_a_server_id_in_any_other_spelling_is_refused(
        self, harness: Harness, guild_id: Any
    ) -> None:
        response = await harness.post(KNOWLEDGE_FACTS_PATH, page(guild_id=guild_id))
        assert response.status == 400

    async def test_an_unknown_field_is_refused(self, harness: Harness) -> None:
        response = await harness.post(KNOWLEDGE_FACTS_PATH, {**page(), "offset": 5})
        assert response.status == 400

    async def test_a_body_over_the_ceiling_is_refused(self, harness: Harness) -> None:
        response = await harness.post(
            KNOWLEDGE_FACTS_PATH,
            b'{"query": "' + b"x" * (70 * 1024) + b'"}',
            headers={"Content-Type": "application/json"},
        )
        assert response.status == 413


def test_status_values_match_the_model() -> None:
    assert {status.value for status in FactStatus} == {"active", "superseded"}


async def test_digest_preview_is_a_gated_read_of_the_saved_window(harness: Harness) -> None:
    from lyvure.config import MessageLook
    from lyvure.db.connection import utc_now
    from lyvure.db.digest_state import get_digest_runs
    from tests.test_digest_scheduler import FakeGateway, add_fact, ready_guild
    from tests.test_plans_cost_brakes import _gate as tiered_gate
    from tests.test_plans_cost_brakes import _settings

    path = "/internal/v1/guilds/knowledge/digest-preview"
    body = {"actor_user_id": str(MANAGER), "guild_id": str(GUILD)}
    assert (await harness.post(path, body)).status == 503
    settings = _settings(digest_look=MessageLook.CLASSIC)
    harness.api.digest_settings = settings
    harness.api.digest_gate = tiered_gate(settings)
    assert (await harness.ok(path, body))["status"] == "plan"
    harness.api.digest_gate = _gate()
    assert (await harness.ok(path, body))["status"] == "off"
    await ready_guild(
        harness.conn, FakeGateway(), guild_id=GUILD, channel_id=CHANNEL, with_content=False
    )
    assert (await harness.ok(path, body))["status"] == "empty"
    await add_fact(harness.conn, guild_id=GUILD, content="Play at six.", created_at=utc_now())
    await add_fact(harness.conn, guild_id=OTHER_GUILD, content="Separate.", created_at=utc_now())
    result = await harness.ok(path, body)
    assert result["guild_id"] == str(GUILD) and result["status"] == "ready"
    assert "Play at six." in str(result["blocks"]) and "Separate." not in str(result["blocks"])
    assert await get_digest_runs(harness.conn, guild_id=GUILD, limit=1) == []
    assert (await harness.post(path, dict(body, actor_user_id=str(MEMBER)))).status == 403


async def test_fact_page_is_one_vector_free_snapshot(harness: Harness) -> None:
    """The dashboard must not fetch every category or wait three times per page."""
    from unittest.mock import patch

    from lyvure.db.connection import connection_lock
    from lyvure.knowledge_api import MAX_PREDECESSOR_IDS

    target = await add_fact(harness.conn, "Current auditorium.", msg=1000)
    predecessors: list[int] = []
    for i in range(MAX_PREDECESSOR_IDS + 3):
        old = await add_fact(harness.conn, f"Room {i}.", msg=i + 1)
        await supersede_fact_with_existing_successor(
            harness.conn, guild_id=GUILD, old_fact_id=old.id, new_fact_id=target.id
        )
        predecessors.append(old.id)
    lock = connection_lock(harness.conn)
    selects: list[str] = []
    await harness.conn.set_trace_callback(
        lambda s: selects.append(s.lower()) if s.lstrip().lower().startswith("select") else None
    )
    try:
        with patch.object(lock, "acquire", wraps=lock.acquire) as queued:
            data = await harness.ok(KNOWLEDGE_FACTS_PATH, page(status="active"))
    finally:
        await harness.conn.set_trace_callback(None)
    (record,) = data["facts"]
    assert record["predecessor_ids"] == predecessors[:MAX_PREDECESSOR_IDS]
    assert queued.await_count == 1
    assert len(selects) == 1 and "embedding" not in selects[0]
    plan = await harness.conn.execute_fetchall("EXPLAIN QUERY PLAN " + selects[0])
    details = " ".join(row[-1] for row in plan)
    assert "idx_pending_confirmed_category" in details and "idx_successor" in details
