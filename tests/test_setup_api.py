"""lyvure.setup_api: the web dashboard's setup routes, driven over HTTP against fakes.

The routes are attacked the way the internal network and a compromised or
mistaken web backend could: no secret, the switch off, actors who are not
members or not admins, a member lookup that fails or hangs, a stale revision,
Pro switched on from a Free server, channels of other servers and of the wrong
kind, write failures half-way through, concurrent applies, and every malformed
body. Discord is a set of stand-ins for `Guild`, `Member` and `Permissions`; the
database is a real temporary SQLite file.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import discord
import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer
from pydantic import SecretStr

from lyvure.billing import GracePolicy, PlanGate
from lyvure.billing.internal_api import MAX_REQUEST_BYTES, create_internal_api_app
from lyvure.config import BillingMode, Settings
from lyvure.db.digest_config import get_digest_config, set_digest_config
from lyvure.db.extraction_channel_config import is_extraction_enabled, set_extraction_enabled
from lyvure.db.onboarding_config import get_onboarding_config
from lyvure.db.proactive_channel_config import is_channel_enabled
from lyvure.db.repository import init_schema
from lyvure.digest.intervals import DigestInterval
from lyvure.i18n import SUPPORTED_LOCALES
from lyvure.setup_api import (
    MAX_CHANNEL_NAME_LENGTH,
    MAX_SETUP_CHANNELS,
    SETUP_APPLY_PATH,
    SETUP_STATE_PATH,
    GuildBusyError,
    GuildLocks,
    SetupApi,
    clean_channel_name,
    state_revision,
)
from lyvure.setup_flow import SetupState

NOW = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)
SECRET = "internal-setup-test-secret-" + "y" * 30
AUTH = {"Authorization": f"Bearer {SECRET}"}
POLICY = GracePolicy(renewal_grace=timedelta(hours=72), payment_failure_grace=timedelta(days=7))

GUILD = 800000000000000001
OTHER_GUILD = 800000000000000002
ADMIN = 4242
MANAGER = 4343
MEMBER = 5353
STRANGER = 6464
BOT_ACCOUNT = 7575
TEXT_IDS = (11, 12, 13, 14)
NEWS_ID = 15
VOICE_ID = 21
OTHER_GUILD_CHANNEL = 31
NO_SEND_ID = 14
WEEKLY = int(DigestInterval.WEEKLY)
DAILY = int(DigestInterval.DAILY)


# --- stand-ins ----------------------------------------------------------------------


def _not_found() -> discord.NotFound:
    return discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Member")


def _forbidden() -> discord.Forbidden:
    return discord.Forbidden(MagicMock(status=403, reason="Forbidden"), "Missing Access")


def _channel(channel_id: int, name: str, permissions: discord.Permissions, *, news: bool = False):
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.name = name
    channel.type = discord.ChannelType.news if news else discord.ChannelType.text
    channel.permissions_for = MagicMock(return_value=permissions)
    channel.send = AsyncMock()
    return channel


@dataclass
class FakeDiscord:
    """The bot's Discord client: which servers it is in, and who is a member where."""

    ready: bool = True
    guilds: dict[int, Any] = field(default_factory=dict)

    def is_ready(self) -> bool:
        return self.ready

    def get_guild(self, guild_id: int, /) -> Any:
        return self.guilds.get(guild_id)


def _guild(
    guild_id: int = GUILD,
    *,
    members: dict[int, Any] | None = None,
    names: dict[int, str] | None = None,
    channel_count: int | None = None,
) -> MagicMock:
    full = discord.Permissions(view_channel=True, send_messages=True, embed_links=True)
    read_only = discord.Permissions(view_channel=True)
    channels: dict[int, Any] = {}
    ids = list(TEXT_IDS) if channel_count is None else list(range(1000, 1000 + channel_count))
    for cid in ids:
        name = (names or {}).get(cid, f"channel-{cid}")
        channels[cid] = _channel(cid, name, read_only if cid == NO_SEND_ID else full)
    if channel_count is None:
        channels[NEWS_ID] = _channel(NEWS_ID, "announcements", full, news=True)
    channels[VOICE_ID] = MagicMock(spec=discord.VoiceChannel, id=VOICE_ID)
    guild = MagicMock(spec=discord.Guild)
    guild.id = guild_id
    guild.unavailable = False
    guild.me = MagicMock()
    guild.preferred_locale = "de"
    guild.get_channel = MagicMock(side_effect=channels.get)
    guild.text_channels = [c for c in channels.values() if isinstance(c, discord.TextChannel)]
    guild.channels_by_id = channels
    roster: dict[int, Any] = (
        members
        if members is not None
        else {
            ADMIN: discord.Permissions(administrator=True),
            MANAGER: discord.Permissions(manage_guild=True),
            MEMBER: discord.Permissions(send_messages=True),
            BOT_ACCOUNT: discord.Permissions(administrator=True),
        }
    )

    async def fetch_member(user_id: int) -> Any:
        found = roster.get(user_id)
        if found is None:
            raise _not_found()
        if isinstance(found, BaseException):
            raise found
        if callable(found):
            return await found()
        member = MagicMock(spec=discord.Member)
        member.id = user_id
        member.bot = user_id == BOT_ACCOUNT
        member.guild_permissions = found
        return member

    guild.get_member.return_value = None
    guild.fetch_member = AsyncMock(side_effect=fetch_member)
    return guild


@dataclass
class Harness:
    client: TestClient
    conn: aiosqlite.Connection
    discord: FakeDiscord
    api: SetupApi
    gate: PlanGate

    async def post(self, path: str, body: Any, **kwargs: Any) -> Any:
        headers = {**AUTH, **kwargs.pop("headers", {})}
        if isinstance(body, (bytes, str)):
            return await self.client.post(path, data=body, headers=headers, **kwargs)
        return await self.client.post(path, json=body, headers=headers, **kwargs)

    async def state(self, actor: int = ADMIN, guild: int = GUILD) -> dict[str, Any]:
        response = await self.post(
            SETUP_STATE_PATH, {"guild_id": str(guild), "actor_user_id": str(actor)}
        )
        assert response.status == 200, await response.text()
        body: dict[str, Any] = await response.json()
        return body


def _gate(*, pro: bool) -> PlanGate:
    return PlanGate(
        enforced=True,
        policy=POLICY,
        complimentary_guild_ids=frozenset({GUILD}) if pro else frozenset(),
        records=[],
        clock=lambda: NOW,
    )


async def _harness(
    tmp_path: Path, *, enabled: bool = True, pro: bool = True, capture_notice: bool = False
) -> tuple[Harness, aiosqlite.Connection]:
    conn = await aiosqlite.connect(tmp_path / "lyvure.db")
    await init_schema(conn)
    fake = FakeDiscord(guilds={GUILD: _guild(), OTHER_GUILD: _guild(OTHER_GUILD)})
    gate = _gate(pro=pro)
    api = SetupApi(
        conn=conn,
        gate=gate,
        client=fake,
        enabled=enabled,
        capture_notice=capture_notice,
        member_lookup_timeout_seconds=0.2,
    )
    app = create_internal_api_app(
        conn, gate, secret=SecretStr(SECRET), clock=lambda: NOW, setup=api
    )
    client = TestClient(TestServer(app))
    await client.start_server()
    return Harness(client, conn, fake, api, gate), conn


@pytest_asyncio.fixture
async def harness(tmp_path: Path) -> AsyncIterator[Harness]:
    built, conn = await _harness(tmp_path)
    try:
        yield built
    finally:
        await built.client.close()
        await conn.close()


def desired(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "extraction_channel_ids": [],
        "proactive_channel_ids": [],
        "digest_channel_id": None,
        "digest_interval_seconds": WEEKLY,
        "onboarding_channel_id": None,
    }
    values.update(overrides)
    return values


def apply_body(revision: str, *, actor: int = ADMIN, guild: int = GUILD, **wanted: Any) -> dict:
    return {
        "guild_id": str(guild),
        "actor_user_id": str(actor),
        "expected_revision": revision,
        "desired": desired(**wanted),
    }


async def nothing_configured(conn: aiosqlite.Connection) -> bool:
    for cid in (*TEXT_IDS, NEWS_ID):
        if await is_extraction_enabled(conn, channel_id=cid):
            return False
        if await is_channel_enabled(conn, channel_id=cid):
            return False
    digest = await get_digest_config(conn, guild_id=GUILD)
    onboarding = await get_onboarding_config(conn, guild_id=GUILD)
    return (digest is None or not digest.digest_enabled) and (
        onboarding is None or not onboarding.onboarding_enabled
    )


# --- the switch and the secret -----------------------------------------------------------


class TestDarkByDefault:
    async def test_without_a_setup_service_both_routes_say_disabled(self) -> None:
        conn = await aiosqlite.connect(":memory:")
        await init_schema(conn)
        app = create_internal_api_app(conn, _gate(pro=True), secret=SecretStr(SECRET))
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            for path in (SETUP_STATE_PATH, SETUP_APPLY_PATH):
                response = await client.post(path, json={}, headers=AUTH)
                assert response.status == 503
                assert await response.json() == {"error": "setup_disabled"}
        finally:
            await client.close()
            await conn.close()

    async def test_switched_off_the_body_is_not_even_read(self, tmp_path: Path) -> None:
        harness, conn = await _harness(tmp_path, enabled=False)
        try:
            response = await harness.post(SETUP_APPLY_PATH, b"{not json", headers={})
            assert response.status == 503
            assert await response.json() == {"error": "setup_disabled"}
            assert await nothing_configured(conn)
        finally:
            await harness.client.close()
            await conn.close()

    @pytest.mark.parametrize("path", [SETUP_STATE_PATH, SETUP_APPLY_PATH])
    @pytest.mark.parametrize(
        "headers",
        [{}, {"Authorization": ""}, {"Authorization": f"Bearer {SECRET[:-1]}"}],
    )
    async def test_the_secret_is_checked_before_anything(
        self, harness: Harness, path: str, headers: dict[str, str]
    ) -> None:
        response = await harness.client.post(path, json={}, headers=headers)

        assert response.status == 401
        assert await response.json() == {"error": "unauthorized"}

    async def test_two_authorization_headers_are_refused(self, harness: Harness) -> None:
        response = await harness.client.post(
            SETUP_STATE_PATH,
            json={},
            headers=[("Authorization", AUTH["Authorization"])] * 2,
        )

        assert response.status == 401


# --- reading -----------------------------------------------------------------------


class TestOverview:
    async def test_one_indexed_read_for_every_confirmed_server(self, harness: Harness) -> None:
        await set_extraction_enabled(
            harness.conn, guild_id=GUILD, channel_id=11, enabled=True, updated_by_id=ADMIN
        )
        await set_digest_config(
            harness.conn,
            guild_id=GUILD,
            channel_id=12,
            enabled=True,
            interval_seconds=WEEKLY,
            updated_by_id=ADMIN,
        )
        statements: list[str] = []
        await harness.conn.set_trace_callback(statements.append)
        try:
            response = await harness.post(
                "/internal/v1/guilds/setup/overview",
                {"actor_user_id": str(ADMIN), "guild_ids": [str(GUILD), str(OTHER_GUILD)]},
            )
        finally:
            await harness.conn.set_trace_callback(None)
        assert response.status == 200
        data = await response.json()
        assert len(statements) == 1
        assert data["summaries"][str(GUILD)] == {"features": 2, "tier": "pro", "trial": False}
        assert all(
            set(summary) == {"tier", "trial", "features"} for summary in data["summaries"].values()
        )


class TestState:
    async def test_it_reports_the_setup_the_channels_and_the_plan(self, harness: Harness) -> None:
        body = await harness.state()

        assert body["state"] == desired(digest_interval_seconds=WEEKLY, locale=None)
        assert len(body["revision"]) == 64
        assert body["plan"] == {
            "tier": "pro",
            "trial": False,
            "allowed_features": ["extraction", "digest", "onboarding", "proactive"],
            "capture_channel_limit": None,
        }
        assert body["capture_notice"] is False
        assert body["digest_intervals"] == [int(interval) for interval in DigestInterval]
        ids = [channel["id"] for channel in body["channels"]]
        assert ids == [str(cid) for cid in (*TEXT_IDS, NEWS_ID)]
        assert str(VOICE_ID) not in ids
        by_id = {channel["id"]: channel for channel in body["channels"]}
        assert by_id[str(NEWS_ID)]["kind"] == "news"
        assert by_id["11"]["problems"] == {
            "extraction": [],
            "digest": [],
            "onboarding": [],
            "proactive": [],
        }
        assert by_id[str(NO_SEND_ID)]["problems"]["extraction"] == []
        assert by_id[str(NO_SEND_ID)]["problems"]["digest"] == ["send_messages", "embed_links"]

    async def test_the_revision_follows_the_state_and_nothing_else(self, harness: Harness) -> None:
        first = await harness.state()
        again = await harness.state(actor=MANAGER)
        await set_extraction_enabled(
            harness.conn, guild_id=GUILD, channel_id=11, enabled=True, updated_by_id=ADMIN
        )
        changed = await harness.state()

        assert first["revision"] == again["revision"]
        assert changed["revision"] != first["revision"]
        assert changed["state"]["extraction_channel_ids"] == ["11"]

    async def test_a_free_server_is_told_so(self, tmp_path: Path) -> None:
        harness, conn = await _harness(tmp_path, pro=False)
        try:
            body = await harness.state()
            assert body["plan"] == {
                "tier": "free",
                "trial": False,
                "allowed_features": [],
                "capture_channel_limit": None,
            }
        finally:
            await harness.client.close()
            await conn.close()

    async def test_channel_names_are_plain_text(self, harness: Harness) -> None:
        hostile = "‮gnp.exe​<script>" + "x" * 300
        harness.discord.guilds[GUILD] = _guild(names={11: hostile, 12: "\x00\x07", 13: "fun-🎉"})

        body = await harness.state()
        names = {channel["id"]: channel["name"] for channel in body["channels"]}

        assert "‮" not in names["11"] and "​" not in names["11"]
        assert names["11"].startswith("gnp.exe<script>")
        assert len(names["11"]) == MAX_CHANNEL_NAME_LENGTH
        assert names["12"] == ""
        assert names["13"] == "fun-🎉"

    async def test_a_huge_server_is_bounded(self, harness: Harness) -> None:
        harness.discord.guilds[GUILD] = _guild(channel_count=MAX_SETUP_CHANNELS + 20)

        body = await harness.state()

        assert len(body["channels"]) == MAX_SETUP_CHANNELS


class TestWhoMayAsk:
    @pytest.mark.parametrize(
        ("actor", "status", "code"),
        [
            (MEMBER, 403, "actor_not_permitted"),
            (STRANGER, 403, "actor_not_member"),
            (BOT_ACCOUNT, 403, "actor_not_permitted"),
        ],
    )
    async def test_only_admins_and_managers_are_answered(
        self, harness: Harness, actor: int, status: int, code: str
    ) -> None:
        for path, body in (
            (SETUP_STATE_PATH, {"guild_id": str(GUILD), "actor_user_id": str(actor)}),
            (SETUP_APPLY_PATH, apply_body("0" * 64, actor=actor, extraction_channel_ids=["11"])),
        ):
            response = await harness.post(path, body)
            assert response.status == status
            assert await response.json() == {"error": code}
        assert await nothing_configured(harness.conn)

    @pytest.mark.parametrize("actor", [ADMIN, MANAGER])
    async def test_administrator_and_manage_server_both_count(
        self, harness: Harness, actor: int
    ) -> None:
        assert (await harness.state(actor=actor))["state"]["extraction_channel_ids"] == []

    async def test_a_server_lyvure_is_not_in_is_refused(self, harness: Harness) -> None:
        response = await harness.post(
            SETUP_STATE_PATH, {"guild_id": "900000000000000009", "actor_user_id": str(ADMIN)}
        )

        assert response.status == 404
        assert await response.json() == {"error": "lyvure_not_in_guild"}

    async def test_an_admin_of_one_server_cannot_act_in_another(self, harness: Harness) -> None:
        harness.discord.guilds[OTHER_GUILD] = _guild(
            OTHER_GUILD, members={MEMBER: discord.Permissions(manage_guild=True)}
        )
        revision = (await harness.state())["revision"]

        response = await harness.post(
            SETUP_APPLY_PATH,
            apply_body(revision, guild=OTHER_GUILD, extraction_channel_ids=["11"]),
        )

        assert response.status == 403
        assert await response.json() == {"error": "actor_not_member"}
        assert not await is_extraction_enabled(harness.conn, channel_id=11)

    async def test_before_the_gateway_is_ready_nothing_is_answered(self, harness: Harness) -> None:
        harness.discord.ready = False

        response = await harness.post(
            SETUP_STATE_PATH, {"guild_id": str(GUILD), "actor_user_id": str(ADMIN)}
        )

        assert response.status == 503
        assert await response.json() == {"error": "bot_not_ready"}

    async def test_an_unavailable_server_is_not_answered(self, harness: Harness) -> None:
        harness.discord.guilds[GUILD].unavailable = True

        response = await harness.post(
            SETUP_STATE_PATH, {"guild_id": str(GUILD), "actor_user_id": str(ADMIN)}
        )

        assert await response.json() == {"error": "guild_unavailable"}

    @pytest.mark.parametrize(
        "failure",
        [
            _forbidden(),
            discord.HTTPException(MagicMock(status=500, reason="x"), "x"),
            RuntimeError(),
        ],
    )
    async def test_a_member_lookup_that_fails_refuses(
        self, harness: Harness, failure: BaseException
    ) -> None:
        harness.discord.guilds[GUILD] = _guild(members={ADMIN: failure})
        revision = state_revision(SetupState(frozenset(), frozenset(), None, WEEKLY, None))

        response = await harness.post(
            SETUP_APPLY_PATH, apply_body(revision, extraction_channel_ids=["11"])
        )

        assert response.status == 503
        assert await response.json() == {"error": "permission_check_failed"}
        assert await nothing_configured(harness.conn)

    async def test_a_member_lookup_that_hangs_refuses_in_time(self, harness: Harness) -> None:
        async def hang() -> None:
            await asyncio.Event().wait()

        harness.discord.guilds[GUILD] = _guild(members={ADMIN: hang})

        response = await asyncio.wait_for(
            harness.post(SETUP_STATE_PATH, {"guild_id": str(GUILD), "actor_user_id": str(ADMIN)}),
            timeout=5,
        )

        assert await response.json() == {"error": "permission_check_failed"}

    async def test_a_right_taken_away_after_reading_stops_the_write(self, harness: Harness) -> None:
        revision = (await harness.state(actor=MANAGER))["revision"]
        harness.discord.guilds[GUILD] = _guild(
            members={MANAGER: discord.Permissions(send_messages=True)}
        )

        response = await harness.post(
            SETUP_APPLY_PATH, apply_body(revision, actor=MANAGER, extraction_channel_ids=["11"])
        )

        assert await response.json() == {"error": "actor_not_permitted"}
        assert await nothing_configured(harness.conn)


# --- applying ------------------------------------------------------------------------


class TestApply:
    async def test_every_setting_is_written_through_the_existing_writers(
        self, harness: Harness
    ) -> None:
        revision = (await harness.state())["revision"]

        response = await harness.post(
            SETUP_APPLY_PATH,
            apply_body(
                revision,
                extraction_channel_ids=["11", "12"],
                proactive_channel_ids=["13"],
                digest_channel_id="12",
                digest_interval_seconds=DAILY,
                onboarding_channel_id=str(NEWS_ID),
            ),
        )
        body = await response.json()

        assert response.status == 200, body
        assert body["outcome"] == "complete"
        assert [result["kind"] for result in body["results"]] == [
            "extraction_on",
            "extraction_on",
            "digest_on",
            "onboarding_on",
            "proactive_on",
        ]
        assert all(result["status"] == "applied" for result in body["results"])
        assert await is_extraction_enabled(harness.conn, channel_id=11)
        assert await is_channel_enabled(harness.conn, channel_id=13)
        digest = await get_digest_config(harness.conn, guild_id=GUILD)
        assert digest is not None and digest.channel_id == 12
        assert digest.interval_seconds == DAILY and digest.digest_enabled
        assert body["revision"] == (await harness.state())["revision"] != revision
        assert body["state"]["onboarding_channel_id"] == str(NEWS_ID)

    async def test_switching_off_keeps_the_channel_and_needs_no_permission(
        self, harness: Harness
    ) -> None:
        await set_digest_config(
            harness.conn,
            guild_id=GUILD,
            channel_id=NO_SEND_ID,
            interval_seconds=WEEKLY,
            enabled=True,
            updated_by_id=ADMIN,
        )
        revision = (await harness.state())["revision"]

        body = await (await harness.post(SETUP_APPLY_PATH, apply_body(revision))).json()

        assert body["results"] == [
            {
                "kind": "digest_off",
                "channel_id": str(NO_SEND_ID),
                "interval_seconds": WEEKLY,
                "status": "applied",
                "problems": [],
            }
        ]
        digest = await get_digest_config(harness.conn, guild_id=GUILD)
        assert digest is not None and not digest.digest_enabled and digest.channel_id == NO_SEND_ID

    async def test_nothing_to_do_writes_nothing(self, harness: Harness) -> None:
        revision = (await harness.state())["revision"]

        body = await (await harness.post(SETUP_APPLY_PATH, apply_body(revision))).json()

        assert body["outcome"] == "nothing_to_do"
        assert body["results"] == []
        assert body["revision"] == revision

    @pytest.mark.parametrize(
        ("wanted", "problems"),
        [
            ({"digest_channel_id": str(NO_SEND_ID)}, ["send_messages", "embed_links"]),
            ({"extraction_channel_ids": ["11", str(VOICE_ID)]}, ["not_text"]),
            ({"proactive_channel_ids": [str(OTHER_GUILD_CHANNEL)]}, ["not_found"]),
            ({"onboarding_channel_id": "999999999999999999"}, ["not_found"]),
        ],
    )
    async def test_a_channel_that_cannot_take_a_setting_is_skipped_with_its_reason(
        self, harness: Harness, wanted: dict[str, Any], problems: list[str]
    ) -> None:
        revision = (await harness.state())["revision"]

        body = await (
            await harness.post(
                SETUP_APPLY_PATH,
                apply_body(revision, **{"extraction_channel_ids": ["11"], **wanted}),
            )
        ).json()

        assert body["outcome"] == "partial"
        skipped = [r for r in body["results"] if r["status"] == "skipped"]
        assert len(skipped) == 1 and skipped[0]["problems"] == problems
        assert any(r["status"] == "applied" for r in body["results"])
        assert await is_extraction_enabled(harness.conn, channel_id=11)

    async def test_a_channel_of_another_server_is_never_written(self, harness: Harness) -> None:
        revision = (await harness.state())["revision"]

        await harness.post(
            SETUP_APPLY_PATH,
            apply_body(revision, extraction_channel_ids=[str(OTHER_GUILD_CHANNEL)]),
        )

        assert not await is_extraction_enabled(harness.conn, channel_id=OTHER_GUILD_CHANNEL)

    async def test_a_write_that_fails_rolls_back_the_confirmed_batch(
        self, harness: Harness
    ) -> None:
        revision = (await harness.state())["revision"]
        await harness.conn.execute(
            "CREATE TEMP TRIGGER reject_update BEFORE INSERT ON digest_config "
            "BEGIN SELECT RAISE(ABORT, 'synthetic write failure'); END"
        )
        body = await (
            await harness.post(
                SETUP_APPLY_PATH,
                apply_body(revision, extraction_channel_ids=["11"], digest_channel_id="12"),
            )
        ).json()

        assert body["outcome"] == "partial"
        assert {r["kind"]: r["status"] for r in body["results"]} == {
            "extraction_on": "failed",
            "digest_on": "failed",
        }
        assert body["state"]["digest_channel_id"] is None
        assert body["state"]["extraction_channel_ids"] == []
        assert body["revision"] == revision
        assert not harness.conn.in_transaction


class TestStaleRevision:
    async def test_a_change_made_in_discord_meanwhile_is_never_overwritten(
        self, harness: Harness
    ) -> None:
        revision = (await harness.state())["revision"]
        await set_extraction_enabled(
            harness.conn, guild_id=GUILD, channel_id=12, enabled=True, updated_by_id=MANAGER
        )

        response = await harness.post(
            SETUP_APPLY_PATH, apply_body(revision, extraction_channel_ids=["11"])
        )

        assert response.status == 409
        assert await response.json() == {"error": "stale_revision"}
        assert not await is_extraction_enabled(harness.conn, channel_id=11)
        assert await is_extraction_enabled(harness.conn, channel_id=12)

    async def test_replaying_an_applied_request_is_refused(self, harness: Harness) -> None:
        revision = (await harness.state())["revision"]
        request = apply_body(revision, extraction_channel_ids=["11"])
        assert (await harness.post(SETUP_APPLY_PATH, request)).status == 200

        replay = await harness.post(SETUP_APPLY_PATH, request)

        assert replay.status == 409

    async def test_two_simultaneous_applies_write_once(self, harness: Harness) -> None:
        revision = (await harness.state())["revision"]

        responses = await asyncio.gather(
            harness.post(SETUP_APPLY_PATH, apply_body(revision, extraction_channel_ids=["11"])),
            harness.post(SETUP_APPLY_PATH, apply_body(revision, proactive_channel_ids=["12"])),
        )

        assert sorted(response.status for response in responses) == [200, 409]
        on = [
            await is_extraction_enabled(harness.conn, channel_id=11),
            await is_channel_enabled(harness.conn, channel_id=12),
        ]
        assert on.count(True) == 1


class TestPro:
    @pytest.mark.parametrize("trial", [False, True])
    async def test_real_capabilities_drive_setup_preview_and_apply(
        self, harness: Harness, trial: bool
    ) -> None:
        harness.api.gate = PlanGate.from_settings(
            Settings(
                _env_file=None,
                discord_token="test",
                billing_mode=BillingMode.ENFORCED,
                internal_api_secret=SECRET,
                plan_tiers_enabled=True,
            ),
            records=[],
            clock=lambda: NOW,
            trials={GUILD: NOW + timedelta(days=1)} if trial else {},
        )
        view = await harness.state()
        assert view["plan"] == {
            "tier": "pro" if trial else "free",
            "trial": trial,
            "allowed_features": ["extraction", "digest", "onboarding", "proactive"]
            if trial
            else ["extraction", "onboarding"],
            "capture_channel_limit": None if trial else 2,
        }

        def channels(*ids: str) -> dict[str, Any]:
            return apply_body(
                view["revision"], extraction_channel_ids=list(ids), onboarding_channel_id="12"
            )

        response = await harness.post(SETUP_APPLY_PATH, channels("11", "12", "13"))
        if trial:
            assert response.status == 200
        else:
            assert response.status == 403
            assert (await response.json())["error"] == "capture_channel_limit"
            assert await nothing_configured(harness.conn)
            response = await harness.post(SETUP_APPLY_PATH, channels("11", "12"))
            assert response.status == 200
        actual = await harness.state()
        assert actual["state"]["onboarding_channel_id"] == "12"
        assert len(actual["state"]["extraction_channel_ids"]) == (3 if trial else 2)

    async def test_switching_on_from_a_free_server_writes_nothing(self, tmp_path: Path) -> None:
        harness, conn = await _harness(tmp_path, pro=False)
        try:
            await set_digest_config(
                conn,
                guild_id=GUILD,
                channel_id=12,
                interval_seconds=WEEKLY,
                enabled=True,
                updated_by_id=ADMIN,
            )
            revision = (await harness.state())["revision"]
            # A mixed request: switching the digest off alone would be allowed.
            response = await harness.post(
                SETUP_APPLY_PATH, apply_body(revision, extraction_channel_ids=["11"])
            )
            assert response.status == 403
            assert await response.json() == {"error": "pro_required"}
            assert not await is_extraction_enabled(conn, channel_id=11)
            digest = await get_digest_config(conn, guild_id=GUILD)
            assert digest is not None and digest.digest_enabled
        finally:
            await harness.client.close()
            await conn.close()

    async def test_switching_off_on_a_free_server_works(self, tmp_path: Path) -> None:
        harness, conn = await _harness(tmp_path, pro=False)
        try:
            await set_extraction_enabled(
                conn, guild_id=GUILD, channel_id=11, enabled=True, updated_by_id=ADMIN
            )
            revision = (await harness.state())["revision"]
            body = await (await harness.post(SETUP_APPLY_PATH, apply_body(revision))).json()
            assert body["outcome"] == "complete"
            assert not await is_extraction_enabled(conn, channel_id=11)
        finally:
            await harness.client.close()
            await conn.close()

    async def test_a_plan_lost_between_reading_and_writing_is_honoured(
        self, harness: Harness
    ) -> None:
        revision = (await harness.state())["revision"]
        harness.api.gate = _gate(pro=False)

        response = await harness.post(
            SETUP_APPLY_PATH, apply_body(revision, extraction_channel_ids=["11"])
        )

        assert await response.json() == {"error": "pro_required"}
        assert not await is_extraction_enabled(harness.conn, channel_id=11)


class TestCaptureNotice:
    async def test_it_is_posted_once_and_only_where_learning_was_switched_on(
        self, tmp_path: Path
    ) -> None:
        harness, conn = await _harness(tmp_path, capture_notice=True)
        try:
            guild = harness.discord.guilds[GUILD]
            revision = (await harness.state())["revision"]
            await harness.post(
                SETUP_APPLY_PATH,
                apply_body(
                    revision,
                    extraction_channel_ids=["11", str(OTHER_GUILD_CHANNEL)],
                    proactive_channel_ids=["12"],
                ),
            )
            await asyncio.gather(*harness.api.notice_tasks)
            # Off and on again: the notice is not repeated.
            revision = (await harness.state())["revision"]
            await harness.post(SETUP_APPLY_PATH, apply_body(revision, proactive_channel_ids=["12"]))
            revision = (await harness.state())["revision"]
            await harness.post(
                SETUP_APPLY_PATH,
                apply_body(revision, extraction_channel_ids=["11"], proactive_channel_ids=["12"]),
            )
            await asyncio.gather(*harness.api.notice_tasks)

            assert guild.channels_by_id[11].send.await_count == 1
            assert guild.channels_by_id[12].send.await_count == 0
            other = harness.discord.guilds[OTHER_GUILD]
            assert all(
                getattr(channel, "send", AsyncMock()).await_count == 0
                for channel in other.channels_by_id.values()
            )
        finally:
            await harness.client.close()
            await conn.close()

    async def test_switched_off_no_notice_is_posted(self, harness: Harness) -> None:
        revision = (await harness.state())["revision"]

        await harness.post(SETUP_APPLY_PATH, apply_body(revision, extraction_channel_ids=["11"]))

        assert not harness.api.notice_tasks
        assert harness.discord.guilds[GUILD].channels_by_id[11].send.await_count == 0


# --- hostile input -----------------------------------------------------------------------


def _valid() -> dict[str, Any]:
    return apply_body("a" * 64, extraction_channel_ids=["11"])


def _with(path: list[str], value: Any) -> dict[str, Any]:
    body = _valid()
    target = body
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return body


class TestHostileInput:
    @pytest.mark.parametrize(
        "body",
        [
            _with(["guild_id"], GUILD),
            _with(["guild_id"], "0" + str(GUILD)),
            _with(["guild_id"], " " + str(GUILD)),
            _with(["guild_id"], "٨٠٠٠٠٠٠٠٠٠٠٠٠٠٠٠٠١"),
            _with(["guild_id"], str(2**64)),
            _with(["guild_id"], "9223372036854775808"),
            _with(["guild_id"], ""),
            _with(["actor_user_id"], ADMIN),
            _with(["actor_user_id"], None),
            _with(["expected_revision"], "A" * 64),
            _with(["expected_revision"], "a" * 63),
            _with(["desired", "extraction_channel_ids"], [11]),
            _with(["desired", "extraction_channel_ids"], ["11", "11"]),
            _with(["desired", "extraction_channel_ids"], "11"),
            _with(["desired", "extraction_channel_ids"], [str(n) for n in range(1, 502)]),
            _with(["desired", "digest_interval_seconds"], -1),
            _with(["desired", "digest_interval_seconds"], 10**12),
            _with(["desired", "digest_interval_seconds"], "604800"),
            _with(["desired", "digest_interval_seconds"], 604800.0),
            _with(["desired", "digest_interval_seconds"], True),
            _with(["desired", "onboarding_channel_id"], "\x0011"),
            _with(["desired", "unexpected"], True),
            _with(["unexpected"], True),
            {k: v for k, v in _valid().items() if k != "desired"},
            [],
            "string",
        ],
    )
    async def test_a_malformed_apply_is_refused_and_writes_nothing(
        self, harness: Harness, body: Any
    ) -> None:
        response = await harness.client.post(
            SETUP_APPLY_PATH,
            data=json.dumps(body),
            headers={**AUTH, "Content-Type": "application/json"},
        )

        assert response.status == 400
        assert await response.json() == {"error": "invalid_request"}
        assert await nothing_configured(harness.conn)

    @pytest.mark.parametrize(
        "raw",
        [
            b'{"guild_id": "1", "guild_id": "2", "actor_user_id": "3"}',
            b'{"guild_id": NaN, "actor_user_id": "3"}',
            b'{"guild_id": "1", "actor_user_id": Infinity}',
            b"[" * 50_000 + b"]" * 50_000,
            b"\xff\xfe",
            b"",
        ],
    )
    async def test_ambiguous_or_broken_json_is_refused(self, harness: Harness, raw: bytes) -> None:
        response = await harness.client.post(
            SETUP_STATE_PATH, data=raw, headers={**AUTH, "Content-Type": "application/json"}
        )

        assert response.status in {400, 413}

    async def test_a_body_over_the_ceiling_is_refused(self, harness: Harness) -> None:
        response = await harness.client.post(
            SETUP_APPLY_PATH,
            data=b"{" + b" " * (MAX_REQUEST_BYTES + 1) + b"}",
            headers={**AUTH, "Content-Type": "application/json"},
        )

        assert response.status == 413

    async def test_a_form_is_refused(self, harness: Harness) -> None:
        response = await harness.client.post(
            SETUP_APPLY_PATH, data={"guild_id": str(GUILD)}, headers=AUTH
        )

        assert response.status == 415
        assert await response.json() == {"error": "unsupported_media_type"}

    async def test_a_new_cadence_must_be_one_the_assistant_offers(self, harness: Harness) -> None:
        revision = (await harness.state())["revision"]

        response = await harness.post(
            SETUP_APPLY_PATH,
            apply_body(revision, digest_channel_id="12", digest_interval_seconds=3600),
        )

        assert response.status == 400
        assert await nothing_configured(harness.conn)

    async def test_a_stored_cadence_may_be_sent_back_unchanged(self, harness: Harness) -> None:
        await set_digest_config(
            harness.conn,
            guild_id=GUILD,
            channel_id=12,
            interval_seconds=3600,
            enabled=True,
            updated_by_id=ADMIN,
        )
        revision = (await harness.state())["revision"]

        response = await harness.post(
            SETUP_APPLY_PATH,
            apply_body(
                revision,
                digest_channel_id="12",
                digest_interval_seconds=3600,
                extraction_channel_ids=["11"],
            ),
        )

        assert (await response.json())["outcome"] == "complete"


# --- the lock -----------------------------------------------------------------------------


class TestGuildLocks:
    async def test_a_held_lock_makes_the_next_wait_then_give_up(self) -> None:
        locks = GuildLocks(wait_seconds=0.05)
        async with locks.hold(GUILD):
            with pytest.raises(GuildBusyError):
                async with locks.hold(GUILD):
                    pass

    async def test_the_lock_is_released_when_the_body_raises(self) -> None:
        locks = GuildLocks(wait_seconds=0.05)
        with pytest.raises(RuntimeError):
            async with locks.hold(GUILD):
                raise RuntimeError
        async with locks.hold(GUILD):
            pass

    async def test_the_table_is_bounded_and_forgets_idle_locks(self) -> None:
        locks = GuildLocks(capacity=3, wait_seconds=0.05)
        for guild_id in range(10):
            async with locks.hold(guild_id):
                pass

        assert len(locks) == 0

    async def test_a_full_table_of_locks_in_use_refuses_a_new_server(self) -> None:
        locks = GuildLocks(capacity=1, wait_seconds=0.05)
        async with locks.hold(1):
            with pytest.raises(GuildBusyError):
                async with locks.hold(2):
                    pass

    async def test_a_cancelled_waiter_does_not_leak_a_user(self) -> None:
        locks = GuildLocks(wait_seconds=5)

        waiting = asyncio.Event()

        async def wait_for_it() -> None:
            waiting.set()
            async with locks.hold(GUILD):
                pytest.fail("The original holder has not released the lock")

        async with locks.hold(GUILD):
            waiter = asyncio.create_task(wait_for_it())
            await waiting.wait()
            assert locks._users[GUILD] == 2
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        assert not locks._users  # every user counted out again

    async def test_a_busy_server_answers_busy(self, harness: Harness) -> None:
        harness.api.locks = GuildLocks(wait_seconds=0.05)
        revision = (await harness.state())["revision"]
        async with harness.api.locks.hold(GUILD):
            response = await harness.post(
                SETUP_APPLY_PATH, apply_body(revision, extraction_channel_ids=["11"])
            )

        assert await response.json() == {"error": "busy"}
        assert not await is_extraction_enabled(harness.conn, channel_id=11)

    @pytest.mark.parametrize(("capacity", "wait"), [(0, 1.0), (1, 0.0)])
    def test_a_lock_table_needs_room_and_a_wait(self, capacity: int, wait: float) -> None:
        with pytest.raises(ValueError):
            GuildLocks(capacity=capacity, wait_seconds=wait)


# --- pure parts and logs ---------------------------------------------------------------------


class TestPureParts:
    def test_equal_states_share_a_revision_whatever_their_order(self) -> None:
        a = SetupState(frozenset({1, 2, 3}), frozenset(), 5, WEEKLY, None)
        b = SetupState(frozenset({3, 2, 1}), frozenset(), 5, WEEKLY, None)

        assert state_revision(a) == state_revision(b)
        assert state_revision(a) != state_revision(
            SetupState(frozenset({1, 2}), frozenset(), 5, WEEKLY, None)
        )

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("general", "general"),
            ("‮evil", "evil"),
            ("a‍b", "ab"),
            ("  spaced  ", "spaced"),
            (None, ""),
            (42, ""),
            ("x" * 500, "x" * MAX_CHANNEL_NAME_LENGTH),
        ],
    )
    def test_channel_names_are_cleaned(self, raw: object, expected: str) -> None:
        assert clean_channel_name(raw) == expected


class TestLogs:
    async def test_no_id_or_name_reaches_the_log(
        self, harness: Harness, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG, logger="lyvure")
        revision = (await harness.state())["revision"]
        await harness.post(
            SETUP_APPLY_PATH,
            apply_body(revision, extraction_channel_ids=["11"], digest_channel_id=str(NO_SEND_ID)),
        )
        await harness.post(SETUP_APPLY_PATH, apply_body(revision, actor=MEMBER))
        await harness.post(SETUP_APPLY_PATH, apply_body(revision))

        text = "\n".join(record.getMessage() for record in caplog.records)
        assert "Setup applied through the web dashboard: partial" in text
        assert "extraction_on=1" in text
        for secret_ish in (str(GUILD), str(ADMIN), str(MEMBER), "channel-11", "11,", SECRET):
            assert secret_ish not in text


@pytest.mark.parametrize("language", sorted(SUPPORTED_LOCALES))
async def test_setup_language_and_health_match_the_saved_revision(
    harness: Harness, language: str
) -> None:
    harness.api.settings = Settings(_env_file=None, discord_token="test")
    harness.api.intents = discord.Intents.none()
    harness.discord.guilds[GUILD].preferred_locale = "unsupported"
    view = await harness.state()
    assert {"locale", "content", "no_channels", "no_facts"} <= view["health"]["issues"].keys()
    assert view["health"]["language"] == "en-US"

    response = await harness.post(SETUP_APPLY_PATH, apply_body(view["revision"], locale=language))
    assert response.status == 200
    applied = await response.json()
    assert applied["results"] == [] and applied["outcome"] == "complete"
    assert applied["health"]["language"] == language
    assert "locale" not in applied["health"]["issues"]
    assert applied["revision"] != view["revision"]
    assert (await harness.state())["state"]["locale"] == language

    older = await harness.post(
        SETUP_APPLY_PATH, apply_body(applied["revision"], extraction_channel_ids=["11"])
    )
    changed = await older.json()
    assert changed["state"]["locale"] == language
    restored = await harness.post(SETUP_APPLY_PATH, apply_body(changed["revision"], locale=None))
    assert (await restored.json())["state"]["locale"] is None


@pytest.mark.parametrize("locale", ["", "unknown", "ja\n", 42, ["en-US"], "a" * 5000])
async def test_invalid_language_never_changes_setup(harness: Harness, locale: object) -> None:
    before = await harness.state()
    response = await harness.post(SETUP_APPLY_PATH, apply_body(before["revision"], locale=locale))
    assert response.status == 400
    assert (await harness.state())["revision"] == before["revision"]


async def test_health_and_plan_share_one_trial_decision(harness: Harness) -> None:
    """A read crossing the trial boundary gets one coherent set of capabilities."""
    from tests.test_setup_health import active, healthy_settings

    state = await harness.state()
    saved = await harness.post(
        SETUP_APPLY_PATH, apply_body(state["revision"], proactive_channel_ids=["11"])
    )
    assert saved.status == 200
    reads = 0

    def clock() -> datetime:
        nonlocal reads
        reads += 1
        return NOW + timedelta(seconds=reads)

    await active(harness.conn, GUILD)
    settings = healthy_settings(proactive_follow_threads=False)
    harness.api.gate = PlanGate.from_settings(
        settings, records=[], trials={GUILD: NOW + timedelta(seconds=2)}, clock=clock
    )
    harness.api.settings = settings
    harness.api.intents = discord.Intents.all()
    first = await harness.state()
    assert first["plan"]["trial"] and first["plan"]["tier"] == "pro"
    assert "plan_proactive" not in first["health"]["issues"]
    assert first["health"]["show_thread_hint"]
    second = await harness.state()
    assert not second["plan"]["trial"] and second["plan"]["tier"] == "free"
    assert "plan_proactive" in second["health"]["issues"]
    assert not second["health"]["show_thread_hint"]


async def test_channel_preview_work_depends_on_permission_sets() -> None:
    """A long list has few permission patterns. Never reuse a previous request."""
    from unittest.mock import patch

    from lyvure import setup_api
    from lyvure.setup_flow import ChannelFacts, Feature, channel_problems

    guild = _guild(channel_count=500)
    enabled = ChannelFacts(True, True, True, True)
    muted = ChannelFacts(True, True, False, True)
    facts = {c.id: enabled if i % 2 else muted for i, c in enumerate(guild.text_channels)}
    with patch.object(setup_api, "channel_problems", wraps=channel_problems) as calls:
        rows = await setup_api.channel_payloads(guild.text_channels, facts)
        assert len(rows) == len(guild.text_channels)
        assert calls.call_count == len(Feature) * 2
        assert rows[0]["problems"]["proactive"] and not rows[1]["problems"]["proactive"]
        facts[guild.text_channels[0].id] = enabled
        again = await setup_api.channel_payloads(guild.text_channels, facts)
        assert not again[0]["problems"]["proactive"]
        assert rows[0]["problems"]["proactive"]


async def test_dashboard_waits_for_the_writer_once_without_occupying_channel_workers(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Queued database readers must not occupy the limited permission workers."""
    from lyvure.db.connection import connection_lock
    from tests.test_setup_health import healthy_settings

    harness.api.settings = healthy_settings()
    harness.api.intents = discord.Intents.all()
    harness.api.loading = asyncio.Semaphore(1)
    writer = connection_lock(harness.conn)
    acquire = writer.acquire
    queued_with_channel_worker: list[bool] = []

    async def observed() -> bool:
        queued_with_channel_worker.append(harness.api.loading.locked())
        return await acquire()

    monkeypatch.setattr(writer, "acquire", observed)
    assert (await harness.state())["health"] is not None
    assert queued_with_channel_worker == [False]
    assert not writer.locked() and not harness.api.loading.locked()


async def test_dashboard_health_and_switches_precede_permission_projection(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later commit belongs to the next view, with no writer held over the gateway."""
    from lyvure import setup_api
    from lyvure.db.connection import connection_lock
    from lyvure.setup_flow import ChannelFacts
    from tests.test_setup_health import active, healthy_settings

    harness.api.settings = healthy_settings()
    harness.api.intents = discord.Intents.all()
    original = setup_api.read_channel_facts

    async def project(guild: discord.Guild, ids: set[int]) -> dict[int, ChannelFacts]:
        assert not connection_lock(harness.conn).locked()
        await active(harness.conn, GUILD)
        return await original(guild, ids)

    with monkeypatch.context() as context:
        context.setattr(setup_api, "read_channel_facts", project)
        first = await harness.state()
    second = await harness.state()
    assert "no_facts" in first["health"]["issues"]
    assert "no_facts" not in second["health"]["issues"]


async def test_optional_health_read_failure_preserves_the_setup(harness: Harness) -> None:
    """An unavailable diagnosis never turns a readable setup into a success claim."""
    from unittest.mock import patch

    from tests.test_setup_health import healthy_settings

    harness.api.settings = healthy_settings()
    harness.api.intents = discord.Intents.all()
    with patch("lyvure.setup_health._pauses_locked", side_effect=RuntimeError) as failed:
        view = await harness.state()
    failed.assert_awaited_once()
    assert view["health"] is None
    next_view = await harness.state()
    assert view["state"] == next_view["state"] and next_view["health"] is not None
