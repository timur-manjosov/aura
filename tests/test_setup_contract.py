"""The web backend's setup client against the REAL bot setup API, and against its stand-in.

web/backend/tests drives the setup routes against fake_bot_setup.py, and
tests/test_setup_api.py drives the bot's routes on their own. This file proves
the two ends agree: the production BotSetupClient talks to the real aiohttp
API over a real socket (Discord replaced by stand-ins, the database a real
SQLite file), every answer passes the client's strict validation, and the same
scripted calls give the same codes and the same revisions from the real bot as
from the stand-in -- so the stand-in cannot drift from what it stands in for.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import aiosqlite
import discord
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from pydantic import SecretStr

from fake_bot_setup import (
    FakeBotSetupState,
    FakeSetupGuild,
    add_fake_bot_setup_routes,
    empty_state,
    text_channel,
)
from lyvure.billing import GracePolicy, PlanGate
from lyvure.billing.internal_api import InternalApiServer, start_internal_api
from lyvure.db.extraction_channel_config import is_extraction_enabled, set_extraction_enabled
from lyvure.db.repository import init_schema
from lyvure.i18n import SUPPORTED_LOCALES
from lyvure.setup_api import OVERVIEW_LIMIT, SetupApi
from lyvure.setup_health import Issue
from lyvure_web import bot_setup
from lyvure_web.bot_setup import ApplyBody, BotSetupClient, BotSetupError, BotSetupErrorCode
from tests.test_setup_api import ADMIN, GUILD, MEMBER, STRANGER, FakeDiscord, _guild
from tests.test_setup_health import healthy_settings

SECRET = "setup-contract-internal-api-secret-" + "0" * 20
POLICY = GracePolicy(renewal_grace=timedelta(hours=72), payment_failure_grace=timedelta(days=7))


@dataclass
class Ends:
    real: BotSetupClient
    fake: BotSetupClient
    conn: aiosqlite.Connection
    api: SetupApi
    fake_state: FakeBotSetupState


@pytest_asyncio.fixture
async def ends(tmp_path: Path) -> AsyncIterator[Ends]:
    conn = await aiosqlite.connect(tmp_path / "lyvure.db")
    await init_schema(conn)
    gate = PlanGate(
        enforced=True, policy=POLICY, complimentary_guild_ids=frozenset({GUILD}), records=[]
    )
    api = SetupApi(
        conn=conn,
        gate=gate,
        client=FakeDiscord(guilds={GUILD: _guild()}),
        enabled=True,
        capture_notice=False,
    )
    server: InternalApiServer = await start_internal_api(
        conn, gate, secret=SecretStr(SECRET), host="127.0.0.1", port=0, setup=api
    )
    fake_state = FakeBotSetupState(secret=SECRET)
    fake_state.guilds[str(GUILD)] = FakeSetupGuild(
        channels=[text_channel("11", "general")], admins={str(ADMIN)}, members={str(MEMBER)}
    )
    fake_app = FastAPI()
    add_fake_bot_setup_routes(fake_app, fake_state)
    async with (
        httpx.AsyncClient() as real_http,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=fake_app), base_url="https://bot.test"
        ) as fake_http,
    ):
        yield Ends(
            real=BotSetupClient(
                real_http,
                base_url=f"http://127.0.0.1:{server.bound_port}",
                secret=SecretStr(SECRET),
            ),
            fake=BotSetupClient(fake_http, base_url="https://bot.test", secret=SecretStr(SECRET)),
            conn=conn,
            api=api,
            fake_state=fake_state,
        )
    await server.stop()
    await conn.close()


def request(revision: str, **wanted: Any) -> ApplyBody:
    desired = empty_state()
    desired.update(wanted)
    return ApplyBody.model_validate({"expected_revision": revision, "desired": desired})


async def code_of(call: Any) -> BotSetupErrorCode:
    with pytest.raises(BotSetupError) as caught:
        await call
    return caught.value.code


def test_server_check_and_language_vocabularies_are_closed() -> None:
    assert {issue.value for issue in Issue} == bot_setup.HEALTH_ISSUES
    assert set(SUPPORTED_LOCALES) == bot_setup.LOCALES
    assert OVERVIEW_LIMIT == bot_setup.OVERVIEW_LIMIT


class TestTheEndsAgree:
    async def test_real_and_fake_badges_include_only_configured_features(self, ends: Ends) -> None:
        for bot in (ends.real, ends.fake):
            options = {"guild_id": str(GUILD), "actor_user_id": str(ADMIN)}
            loaded = await bot.get_state(**options)
            await bot.apply(
                **options,
                request=request(loaded.revision, extraction_channel_ids=["11"], locale="pl"),
            )
            badges = await bot.overview(guild_ids=[str(GUILD)], actor_user_id=str(ADMIN))
            assert badges == {str(GUILD): {"tier": "pro", "trial": False, "features": 1}}
            assert await bot.overview(guild_ids=[str(GUILD)], actor_user_id=str(MEMBER)) == {}

    async def test_real_health_round_trip_includes_language_only_writes(self, ends: Ends) -> None:
        ends.api.settings = healthy_settings()
        ends.api.intents = discord.Intents.all()
        options = {"guild_id": str(GUILD), "actor_user_id": str(ADMIN)}
        loaded = await ends.real.get_state(**options)
        assert loaded.health is not None
        assert {"no_channels", "no_facts"} <= loaded.health["issues"].keys()
        changed = await ends.real.apply(**options, request=request(loaded.revision, locale="ja"))
        assert changed.outcome == "complete" and changed.results == ()
        assert changed.health is not None and changed.health["language"] == "ja"
        assert changed.state["locale"] == "ja"
        assert changed.revision != loaded.revision
        kept = await ends.real.apply(
            **options,
            request=ApplyBody.model_validate(
                {
                    "expected_revision": changed.revision,
                    "desired": {k: v for k, v in empty_state().items() if k != "locale"},
                }
            ),
        )
        assert kept.outcome == "nothing_to_do" and kept.state["locale"] == "ja"
        reset = await ends.real.apply(**options, request=request(kept.revision, locale=None))
        assert reset.health is not None and reset.health["language"] == "de"
        assert reset.revision == loaded.revision

    async def test_an_empty_setup_has_the_same_revision_at_both_ends(self, ends: Ends) -> None:
        real = await ends.real.get_state(guild_id=str(GUILD), actor_user_id=str(ADMIN))
        fake = await ends.fake.get_state(guild_id=str(GUILD), actor_user_id=str(ADMIN))

        assert real.revision == fake.revision
        assert real.state == fake.state == empty_state()
        assert real.digest_intervals == fake.digest_intervals

    async def test_a_real_apply_passes_the_clients_validation_and_writes(self, ends: Ends) -> None:
        state = await ends.real.get_state(guild_id=str(GUILD), actor_user_id=str(ADMIN))

        view = await ends.real.apply(
            guild_id=str(GUILD),
            actor_user_id=str(ADMIN),
            request=request(state.revision, extraction_channel_ids=["11"]),
        )

        assert view.outcome == "complete"
        assert [(r.kind, r.status) for r in view.results] == [("extraction_on", "applied")]
        assert await is_extraction_enabled(ends.conn, channel_id=11)

    @pytest.mark.parametrize(
        ("actor", "code"),
        [
            (MEMBER, BotSetupErrorCode.ACTOR_NOT_PERMITTED),
            (STRANGER, BotSetupErrorCode.ACTOR_NOT_MEMBER),
        ],
    )
    async def test_both_ends_refuse_the_same_actors_the_same_way(
        self, ends: Ends, actor: int, code: BotSetupErrorCode
    ) -> None:
        for client in (ends.real, ends.fake):
            assert (
                await code_of(client.get_state(guild_id=str(GUILD), actor_user_id=str(actor)))
                is code
            )

    async def test_both_ends_refuse_a_stale_revision(self, ends: Ends) -> None:
        stale = "0" * 64
        for client in (ends.real, ends.fake):
            call = client.apply(
                guild_id=str(GUILD),
                actor_user_id=str(ADMIN),
                request=request(stale, extraction_channel_ids=["11"]),
            )
            assert await code_of(call) is BotSetupErrorCode.STALE_REVISION

    async def test_both_ends_say_disabled_the_same_way(self, ends: Ends) -> None:
        ends.api.enabled = False
        ends.fake_state.enabled = False

        for client in (ends.real, ends.fake):
            call = client.get_state(guild_id=str(GUILD), actor_user_id=str(ADMIN))
            assert await code_of(call) is BotSetupErrorCode.SETUP_DISABLED

    async def test_both_ends_refuse_pro_on_a_free_server(self, ends: Ends) -> None:
        ends.api.gate = PlanGate(
            enforced=True, policy=POLICY, complimentary_guild_ids=frozenset(), records=[]
        )
        ends.fake_state.guilds[str(GUILD)].tier = "free"
        for client in (ends.real, ends.fake):
            state = await client.get_state(guild_id=str(GUILD), actor_user_id=str(ADMIN))
            call = client.apply(
                guild_id=str(GUILD),
                actor_user_id=str(ADMIN),
                request=request(state.revision, extraction_channel_ids=["11"]),
            )
            assert await code_of(call) is BotSetupErrorCode.PRO_REQUIRED

    async def test_a_change_made_in_discord_meanwhile_is_stale_at_the_real_end(
        self, ends: Ends
    ) -> None:
        state = await ends.real.get_state(guild_id=str(GUILD), actor_user_id=str(ADMIN))
        await set_extraction_enabled(
            ends.conn, guild_id=GUILD, channel_id=12, enabled=True, updated_by_id=ADMIN
        )

        call = ends.real.apply(
            guild_id=str(GUILD),
            actor_user_id=str(ADMIN),
            request=request(state.revision, extraction_channel_ids=["11"]),
        )

        assert await code_of(call) is BotSetupErrorCode.STALE_REVISION

    async def test_a_server_lyvure_left_is_reported_as_such(self, ends: Ends) -> None:
        ends.api.client = FakeDiscord(guilds={})

        call = ends.real.get_state(guild_id=str(GUILD), actor_user_id=str(ADMIN))

        assert await code_of(call) is BotSetupErrorCode.LYVURE_NOT_IN_GUILD

    async def test_the_bot_refuses_a_wrong_secret_and_the_client_reports_it(
        self, ends: Ends
    ) -> None:
        wrong = BotSetupClient(
            httpx.AsyncClient(),
            base_url=ends.real._base_url,
            secret=SecretStr("not-the-secret-" + "x" * 40),
        )

        call = wrong.get_state(guild_id=str(GUILD), actor_user_id=str(ADMIN))

        assert await code_of(call) is BotSetupErrorCode.UNREACHABLE
        assert isinstance(discord.Permissions.none(), discord.Permissions)
