"""Private, read-only server checks with real plan gates and Discord stand-ins."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import timedelta
from unittest.mock import MagicMock

import aiosqlite
import discord
import pytest

from lyvure.config import Settings
from lyvure.db.connection import utc_iso
from lyvure.db.repository import create_fact, init_schema
from lyvure.i18n import SUPPORTED_LOCALES
from lyvure.setup_flow import DEFAULT_DIGEST_INTERVAL_SECONDS, SetupState
from lyvure.setup_health import ServerHealth, server_health
from tests.test_plans_cost_brakes import FREE_A, NOW, PRO, _asks, _gate, _settings
from tests.test_setup_command import _guild, _text_channel

STATE = SetupState(frozenset({11}), frozenset({11}), 11, DEFAULT_DIGEST_INTERVAL_SECONDS, 11)
EMPTY = SetupState(frozenset(), frozenset(), None, DEFAULT_DIGEST_INTERVAL_SECONDS, None)


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        yield db


async def active(db: aiosqlite.Connection, guild_id: int) -> None:
    await create_fact(
        db,
        guild_id=guild_id,
        channel_id=11,
        message_id=1,
        content="A synthetic fact",
        embedding=b"synthetic",
    )


def ready_guild(guild_id: int = PRO) -> MagicMock:
    guild = _guild(permissions=discord.Permissions.all())
    guild.id = guild_id
    return guild


def healthy_settings(**options: object) -> Settings:
    return _settings(llm_api_key="test", synthesis_model="test", **options)


async def test_ready_server_and_mandatory_fallback(conn: aiosqlite.Connection) -> None:
    guild = ready_guild()
    settings = healthy_settings()
    await active(conn, PRO)

    async def read(state: SetupState) -> ServerHealth:
        return await server_health(
            conn,
            gate=_gate(settings),
            guild=guild,
            state=state,
            settings=settings,
            intents=discord.Intents.all(),
            now=NOW,
        )

    ready = await read(STATE)
    assert ready.ready and ready.language == "de" and not ready.issues
    guild.preferred_locale = "unsupported"
    fallback = await read(STATE)
    assert set(fallback.issues) == {"locale"} and fallback.language == "en-US"
    assert (await read(replace(STATE, locale="ko"))).ready
    invalid = await read(replace(STATE, locale="unknown"))
    assert not invalid.ready and invalid.language == "en-US"


async def test_setup_gaps_and_permissions_are_actionable(conn: aiosqlite.Connection) -> None:
    guild = ready_guild()
    guild.channels_by_id[11] = _text_channel(11, discord.Permissions.none())
    guild.channels_by_id[12] = _text_channel(12, discord.Permissions(view_channel=True))
    guild.channels_by_id[13].archived = True
    intents = discord.Intents.none()
    settings = _settings(proactive_follow_threads=True)

    async def read(state: SetupState) -> ServerHealth:
        return await server_health(
            conn,
            gate=_gate(settings),
            guild=guild,
            state=state,
            settings=settings,
            intents=intents,
            now=NOW,
        )

    missing = await read(EMPTY)
    assert {"no_channels", "no_facts", "ask_off"} <= missing.issues.keys()
    checks = await read(
        replace(
            STATE,
            extraction_channel_ids=frozenset({11, 12, 13, 16}),
            proactive_channel_ids=frozenset({12}),
        )
    )
    assert {"content", "members", "capture_off", "proactive_off"} <= checks.issues.keys()
    assert checks.issues["missing"] == (16,)
    assert checks.issues["archived"] == (13,)
    assert checks.issues["view"] == (11,)
    for code in ("history", "threads", "send", "embed"):
        assert 12 in checks.issues[code]


async def test_free_plan_limits_are_read_only(conn: aiosqlite.Connection) -> None:
    settings = healthy_settings(plan_free_full_use_cost_eur=0.1, plan_typical_cost_ask_eur=1)
    guild = ready_guild(FREE_A)
    await active(conn, FREE_A)
    await _asks(conn, FREE_A, 10, NOW)
    await conn.execute(
        "INSERT INTO pending_facts (guild_id,channel_id,message_id,content,embedding,category,created_at,status) "
        "VALUES (?,11,2,'synthetic',X'00','event',?,'pending')",
        (FREE_A, utc_iso(NOW - timedelta(days=14))),
    )
    await conn.commit()
    before = conn.total_changes
    health = await server_health(
        conn,
        gate=_gate(settings),
        guild=guild,
        state=replace(STATE, extraction_channel_ids=frozenset({11, 12, 13})),
        settings=settings,
        intents=discord.Intents.all(),
        now=NOW,
    )
    assert health.issues["capture_limit"] == (13,)
    assert {
        "plan_proactive",
        "plan_digest",
        "review",
        "month_brake",
        "ask_day",
    } <= health.issues.keys()
    assert conn.total_changes == before


async def test_large_server_permission_reads_yield_and_use_constant_sql(
    conn: aiosqlite.Connection,
) -> None:
    guild = ready_guild()
    settings = healthy_settings(proactive_follow_threads=True)
    await active(conn, PRO)
    ids = frozenset(range(100, 600))
    channel = _text_channel(1, discord.Permissions.all())
    visited: list[int] = []
    yields: list[int] = []

    def lookup(cid: int) -> MagicMock:
        visited.append(cid)
        if len(visited) == 1:
            asyncio.get_running_loop().call_soon(lambda: yields.append(len(visited)))
        return channel

    guild.get_channel.side_effect = lookup
    queries: list[str] = []
    await conn.set_trace_callback(queries.append)
    try:
        for channels in (ids, frozenset({101})):
            report = await server_health(
                conn,
                gate=_gate(settings),
                guild=guild,
                state=replace(
                    STATE,
                    extraction_channel_ids=channels,
                    proactive_channel_ids=channels,
                    digest_channel_id=101,
                    onboarding_channel_id=101,
                ),
                settings=settings,
                intents=discord.Intents.all(),
                now=NOW,
            )
            assert report.ready
            if len(channels) > 1:
                assert len(visited) == len(ids) and 0 < yields[0] < len(ids)
                baseline = len(queries)
                queries.clear()
        assert len(queries) == baseline
    finally:
        await conn.set_trace_callback(None)


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
async def test_every_reason_fits_and_keeps_all_channel_references(locale: str) -> None:
    from lyvure.commands.health import HealthPages, health_pages
    from lyvure.setup_health import Issue

    ids = tuple(10**18 + i for i in range(500))
    status = ServerHealth(
        locale,
        {code: (ids if code in {Issue.MISSING, Issue.SEND} else ()) for code in Issue},
        14,
        False,
    )
    pages = health_pages(status, locale)
    text = "\n".join(pages)
    assert len(pages) > 1 and all(0 < len(p) <= 4096 for p in pages)
    assert all(text.count(str(cid)) == 2 for cid in ids)
    assert "health_" not in text and "{days}" not in text
    assert "/lyvure-pending" in text and "14" in text
    view = HealthPages(pages=pages, locale=locale, actor=1, guild_id=PRO)
    for i in range(len(pages)):
        view.page = i
        assert len(view.render()) <= 6000
        assert view.forward.disabled is (i == len(pages) - 1)
        assert view.back.disabled is (i == 0)


@pytest.mark.parametrize("mode,paused", [("warn", False), ("hard", True)])
async def test_budget_checks_are_observational(
    conn: aiosqlite.Connection, mode: str, paused: bool, caplog: pytest.LogCaptureFixture
) -> None:
    settings = healthy_settings(
        cross_guild_budget_mode=mode,
        cross_guild_daily_budget_usd=0,
        proactive_daily_cap=0,
        onboarding_daily_cap=0,
    )
    guild = ready_guild()
    await active(conn, PRO)
    before = conn.total_changes
    health = await server_health(
        conn,
        gate=_gate(settings),
        guild=guild,
        state=STATE,
        settings=settings,
        intents=discord.Intents.all(),
        now=NOW,
    )
    for key in ("ask_budget", "proactive_budget", "capture_budget"):
        assert (key in health.issues) is paused
    assert {"proactive_day", "welcome_day"} <= health.issues.keys()
    assert conn.total_changes == before
    assert "operator budget exceeded" not in caplog.text


async def test_server_check_and_page_permissions(conn: aiosqlite.Connection) -> None:
    from lyvure.commands.health import HealthPages, health_command
    from tests.test_setup_command import _interaction

    guild = ready_guild()
    settings = healthy_settings()
    client = MagicMock(
        db=conn, settings=settings, plan_gate=_gate(settings), intents=discord.Intents.all()
    )
    interaction = _interaction(client, guild, guild_id=PRO, user_id=101)
    await health_command.callback(interaction)
    assert interaction.response.defer.call_args.kwargs["ephemeral"]
    response = interaction.followup.send.call_args.kwargs
    assert (
        response["ephemeral"]
        and response["allowed_mentions"].to_dict() == discord.AllowedMentions.none().to_dict()
    )
    assert "Add as Lyvure Fact" in response["embed"].description
    assert "/lyvure-setup" in response["embed"].description
    view = HealthPages(pages=("one", "two"), locale="en-US", actor=101, guild_id=PRO)
    assert await view.interaction_check(interaction)
    for actor, can_manage in ((101, False), (102, True)):
        click = _interaction(client, guild, guild_id=PRO, user_id=actor, manage_guild=can_manage)
        assert not await view.interaction_check(click)
        assert click.response.send_message.call_args.kwargs["ephemeral"]
    assert view.page == 0
    with pytest.raises(discord.app_commands.MissingPermissions):
        for check in health_command.checks:
            check(_interaction(client, guild, guild_id=PRO, user_id=101, manage_guild=False))


async def test_capture_alone_never_recommends_a_proactive_question(
    conn: aiosqlite.Connection,
) -> None:
    from lyvure.commands.health import health_pages
    from lyvure.i18n import t

    settings = healthy_settings(proactive_follow_threads=False)
    await active(conn, FREE_A)
    health = await server_health(
        conn,
        gate=_gate(settings),
        guild=ready_guild(FREE_A),
        state=replace(EMPTY, extraction_channel_ids=frozenset({11})),
        settings=settings,
        intents=discord.Intents.all(),
        now=NOW,
    )
    assert health.ready
    assert t("health_threads_off", "en-US") not in health_pages(health, "en-US")[0]


async def test_enabled_notices_need_a_working_private_destination(
    conn: aiosqlite.Connection,
) -> None:
    from lyvure.db.plan_notices import configure_notices
    from lyvure.setup_health import Issue
    from tests.test_plan_notices import _guild

    guild, channel = _guild()
    guild.id = PRO
    settings = healthy_settings()
    await active(conn, PRO)

    async def issues() -> set[Issue]:
        health = await server_health(
            conn,
            gate=_gate(settings),
            guild=guild,
            state=STATE,
            settings=settings,
            intents=discord.Intents.all(),
            now=NOW,
        )
        return set(health.issues)

    await configure_notices(conn, PRO, channel.id, now=NOW)
    assert await issues() == set()
    channel.overwrites_for.return_value = discord.PermissionOverwrite()
    assert await issues() == {Issue.NOTICES}
    guild.get_channel.side_effect = lambda cid: None if cid == channel.id else channel
    assert await issues() == {Issue.NOTICES}
    await configure_notices(conn, PRO, None, now=NOW)
    assert await issues() == set()
    channel.send.assert_not_awaited()


@pytest.mark.parametrize("guild_id", [FREE_A, PRO])
async def test_health_queues_once_for_all_database_readings(
    conn: aiosqlite.Connection, guild_id: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy writer must not make every individual counter wait its turn again."""
    from lyvure.db.connection import connection_lock

    settings = healthy_settings(cross_guild_budget_mode="hard")
    await active(conn, guild_id)
    lock = connection_lock(conn)
    acquire = lock.acquire
    admissions = 0

    async def counted() -> bool:
        nonlocal admissions
        admissions += 1
        return await acquire()

    monkeypatch.setattr(lock, "acquire", counted)
    report = await server_health(
        conn,
        gate=_gate(settings),
        guild=ready_guild(guild_id),
        state=STATE,
        settings=settings,
        intents=discord.Intents.all(),
        now=NOW,
    )
    assert "no_facts" not in report.issues
    assert admissions == 1
    assert not lock.locked() and not conn.in_transaction
