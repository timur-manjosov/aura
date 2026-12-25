"""The web backend's knowledge client against the REAL bot API, and against its stand-in.

web/backend/tests drives the knowledge routes against fake_bot_knowledge.py,
and tests/test_knowledge_api.py drives the bot's routes on their own. This
file proves the two ends agree: the production BotKnowledgeClient talks to the
real aiohttp API over a real socket (Discord replaced by stand-ins, the
database a real SQLite file), every answer passes the client's strict
validation, and the same scripted calls give the same codes from the real bot
as from the stand-in.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import aiosqlite
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from pydantic import SecretStr

from fake_bot_knowledge import (
    FakeBotKnowledgeState,
    FakeKnowledgeGuild,
    add_fake_bot_knowledge_routes,
)
from fake_bot_knowledge import candidate as fake_candidate
from fake_bot_knowledge import fact as fake_fact
from lyvure.billing import GracePolicy, PlanGate
from lyvure.billing.internal_api import InternalApiServer, start_internal_api
from lyvure.db.pending_facts import SupersessionRelationship
from lyvure.db.repository import init_schema, link_facts, supersede_fact
from lyvure.knowledge_api import KnowledgeApi
from lyvure_web.bot_knowledge import BotKnowledgeClient, BotKnowledgeError, BotKnowledgeErrorCode
from tests.test_knowledge_api import (
    ADMIN,
    CHANNEL,
    DATA_POLICY,
    EMBEDDING,
    GUILD,
    MEMBER,
    OTHER_GUILD,
    FakeDiscord,
    _guild,
    add_candidate,
    add_fact,
)

SECRET = "knowledge-contract-internal-api-secret-" + "0" * 20
POLICY = GracePolicy(renewal_grace=timedelta(hours=72), payment_failure_grace=timedelta(days=7))
G = str(GUILD)


@dataclass
class Ends:
    real: BotKnowledgeClient
    fake: BotKnowledgeClient
    conn: aiosqlite.Connection
    api: KnowledgeApi
    fake_state: FakeBotKnowledgeState


@pytest_asyncio.fixture
async def ends(tmp_path: Path) -> AsyncIterator[Ends]:
    conn = await aiosqlite.connect(tmp_path / "lyvure.db")
    await init_schema(conn)
    gate = PlanGate(enforced=False, policy=POLICY, complimentary_guild_ids=frozenset(), records=[])
    api = KnowledgeApi(
        conn=conn,
        client=FakeDiscord(guilds={GUILD: _guild(GUILD), OTHER_GUILD: _guild(OTHER_GUILD)}),
        embedding_model=lambda: "model",  # type: ignore[arg-type,return-value]
        knowledge_enabled=True,
        review_enabled=True,
        policy=DATA_POLICY,
    )
    server: InternalApiServer = await start_internal_api(
        conn, gate, secret=SecretStr(SECRET), host="127.0.0.1", port=0, knowledge=api
    )
    fake_state = FakeBotKnowledgeState(secret=SECRET)
    fake_state.guilds[G] = FakeKnowledgeGuild(admins={str(ADMIN)}, members={str(MEMBER)})
    fake_app = FastAPI()
    add_fake_bot_knowledge_routes(fake_app, fake_state)
    with patch("lyvure.facts_service.generate_variants_for_fact", AsyncMock(return_value=[])):
        async with (
            httpx.AsyncClient() as real_http,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=fake_app), base_url="https://bot.test"
            ) as fake_http,
        ):
            yield Ends(
                real=BotKnowledgeClient(
                    real_http,
                    base_url=f"http://127.0.0.1:{server.bound_port}",
                    secret=SecretStr(SECRET),
                ),
                fake=BotKnowledgeClient(
                    fake_http, base_url="https://bot.test", secret=SecretStr(SECRET)
                ),
                conn=conn,
                api=api,
                fake_state=fake_state,
            )
    await server.stop()
    await conn.close()


async def code_of(call: Any) -> BotKnowledgeErrorCode:
    with pytest.raises(BotKnowledgeError) as caught:
        await call
    return caught.value.code


class TestRealAnswersPassValidation:
    async def test_a_full_knowledge_model_reads_cleanly(self, ends: Ends) -> None:
        old = await add_fact(ends.conn, "Raids are on Friday.", msg=1)
        new = await supersede_fact(
            ends.conn,
            old_fact_id=old.id,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=2,
            content="Raids are on Saturday.",
            embedding=EMBEDDING,
        )
        other = await add_fact(ends.conn, "Bring potions.", msg=3)
        await link_facts(ends.conn, guild_id=GUILD, fact_id_1=new.id, fact_id_2=other.id)
        await add_candidate(
            ends.conn,
            "Raids are on Sunday.",
            similar=new.id,
            relationship=SupersessionRelationship.CONTRADICTION,
        )

        page = await ends.real.fact_page(
            guild_id=G, actor_user_id=str(ADMIN), status="all", query=None, cursor=None, limit=2
        )
        assert [fact.id for fact in page.facts] == [other.id, new.id]
        assert page.next_cursor == new.id
        assert page.facts[1].source_url == f"https://discord.com/channels/{G}/{CHANNEL}/2"

        detail = await ends.real.fact_detail(guild_id=G, actor_user_id=str(ADMIN), fact_id=new.id)
        assert [fact.id for fact in detail.history] == [old.id, new.id]
        assert [fact.id for fact in detail.linked] == [other.id]

        queue = await ends.real.candidate_page(
            guild_id=G, actor_user_id=str(ADMIN), cursor=None, limit=10
        )
        assert queue.pending_count == 1
        assert queue.candidates[0].relationship is not None
        assert queue.candidates[0].relationship.kind == "contradiction"

        data = await ends.real.data(guild_id=G, actor_user_id=str(ADMIN))
        assert data.counts["facts_superseded"] == 1
        assert data.counts["links"] == 1


class TestTheEndsAgree:
    async def test_the_same_refusals_from_both(self, ends: Ends) -> None:
        mine = await add_candidate(ends.conn, "Raids are on Sunday.", msg=5)
        old = await add_fact(ends.conn, "Raids are on Friday.", msg=6)
        judged = await add_candidate(
            ends.conn,
            "Raids are on Monday.",
            msg=7,
            similar=old.id,
            relationship=SupersessionRelationship.CONTRADICTION,
        )
        fake_old = fake_fact(old.id, "Raids are on Friday.", guild_id=G)
        ends.fake_state.guilds[G].candidates = [
            fake_candidate(mine.id, "Raids are on Sunday.", guild_id=G),
            fake_candidate(
                judged.id,
                "Raids are on Monday.",
                guild_id=G,
                similar=fake_old,
                relationship="contradiction",
            ),
        ]
        scripted = [
            lambda c: c.fact_detail(guild_id=G, actor_user_id=str(ADMIN), fact_id=999_999),
            lambda c: c.data(guild_id=G, actor_user_id=str(MEMBER)),
            lambda c: c.data(guild_id=G, actor_user_id="123456"),
            lambda c: c.confirm(
                guild_id=G,
                actor_user_id=str(ADMIN),
                pending_id=judged.id,
                acknowledge_contradiction=False,
            ),
            lambda c: c.discard(guild_id=G, actor_user_id=str(ADMIN), pending_id=999_999),
        ]
        for call in scripted:
            assert await code_of(call(ends.real)) == await code_of(call(ends.fake))

    async def test_a_decision_gives_the_same_shape_from_both(self, ends: Ends) -> None:
        mine = await add_candidate(ends.conn, "Raids are on Sunday.", msg=5)
        ends.fake_state.guilds[G].candidates = [
            fake_candidate(mine.id, "Raids are on Sunday.", guild_id=G)
        ]
        for client in (ends.real, ends.fake):
            decided = await client.confirm(
                guild_id=G,
                actor_user_id=str(ADMIN),
                pending_id=mine.id,
                acknowledge_contradiction=False,
            )
            assert decided.pending_count == 0 and decided.fact_id is not None
            again = await code_of(
                client.discard(guild_id=G, actor_user_id=str(ADMIN), pending_id=mine.id)
            )
            assert again is BotKnowledgeErrorCode.CANDIDATE_RESOLVED

    async def test_switches_off_give_the_same_codes(self, ends: Ends) -> None:
        ends.api.review_enabled = False
        ends.fake_state.review_enabled = False
        for client in (ends.real, ends.fake):
            assert (
                await code_of(client.discard(guild_id=G, actor_user_id=str(ADMIN), pending_id=1))
                is BotKnowledgeErrorCode.REVIEW_DISABLED
            )
        ends.api.knowledge_enabled = False
        ends.fake_state.knowledge_enabled = False
        for client in (ends.real, ends.fake):
            assert (
                await code_of(client.data(guild_id=G, actor_user_id=str(ADMIN)))
                is BotKnowledgeErrorCode.KNOWLEDGE_DISABLED
            )
