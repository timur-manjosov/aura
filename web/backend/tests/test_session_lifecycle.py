"""Lifetime boundaries for the web process's independent, in-memory state."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import httpx
import pytest
from starlette.requests import Request

from fake_discord import FakeDiscordState
from helpers import complete_login, logout_after_read
from lyvure_web.bot_guilds import BotGuildCache
from lyvure_web.context import ServiceContext, resolve_active_session
from lyvure_web.discord_api import DiscordClient, DiscordUnavailableError, PartialGuild
from lyvure_web.sessions import DiscordTokens, DiscordUser, OAuthStateStore, SessionStore
from lyvure_web.user_guilds import UserGuildCache


def context(client: httpx.AsyncClient) -> ServiceContext:
    """Get the production stores from the in-process transport."""
    return client._transport.app.state.context


def guild(value: str) -> PartialGuild:
    return PartialGuild(id=value, name=value, icon=None, permissions="0")


@pytest.mark.parametrize("reason", ["explicit", "ttl", "capacity", "refresh"])
def test_discard_runs_for_each_retirement_path(reason: str) -> None:
    now = datetime.now(UTC)
    discarded: list[str] = []
    sessions = SessionStore(
        ttl_seconds=60, max_sessions=1, clock=lambda: now, on_discard=discarded.append
    )
    states = OAuthStateStore(ttl_seconds=60, max_states=1, clock=lambda: now)
    states.issue()
    visitor = DiscordUser("1", "test", None, None)
    first = DiscordTokens("old", None, now)
    second = DiscordTokens("next", None, now)
    sid = sessions.create(visitor, first)
    if reason == "explicit":
        sessions.delete(sid)
        sessions.delete(sid)
    elif reason == "ttl":
        now += timedelta(seconds=60)
        sessions.expire()
        states.expire()
        assert len(states) == len(sessions) == 0
    elif reason == "capacity":
        sessions.create(visitor, second)
    else:
        assert sessions.replace_tokens(sid, second)
    assert discarded == ["old"]


async def test_retirement_precedes_completion_of_old_read() -> None:
    client = AsyncMock(spec=DiscordClient)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def lookup(_: str) -> list[PartialGuild]:
        if not entered.is_set():
            entered.set()
            # A transport may already have the response in hand.
            with suppress(asyncio.CancelledError):
                await finish.wait()
            return [guild("1")]
        return [guild("2")]

    client.fetch_user_guilds.side_effect = lookup
    cache = UserGuildCache(client, ttl_seconds=60, stale_tolerance_seconds=1, max_entries=1)
    first = asyncio.create_task(cache.get("a"))
    await entered.wait()
    cache.forget("a")
    finish.set()
    with pytest.raises(DiscordUnavailableError):
        await first
    assert len(cache) == 0
    assert await cache.get("a") == [guild("2")]


async def test_cache_capacity_includes_pending_reads() -> None:
    client = AsyncMock(spec=DiscordClient)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def lookup(key: str) -> list[PartialGuild]:
        if key == "a":
            entered.set()
            await finish.wait()
        return [guild(key)]

    client.fetch_user_guilds.side_effect = lookup
    cache = UserGuildCache(client, ttl_seconds=60, stale_tolerance_seconds=1, max_entries=1)
    first = asyncio.create_task(cache.get("a"))
    await entered.wait()
    try:
        with pytest.raises(DiscordUnavailableError):
            await cache.get("b")
    finally:
        finish.set()
        await first
    assert await cache.get("b") == [guild("b")]


async def test_invalidated_bot_snapshot_is_not_published() -> None:
    client = AsyncMock(spec=DiscordClient)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def lookup() -> frozenset[str]:
        if not entered.is_set():
            entered.set()
            await finish.wait()
            return frozenset({"1"})
        return frozenset({"2"})

    client.fetch_bot_guild_ids.side_effect = lookup
    cache = BotGuildCache(client, ttl_seconds=60, stale_tolerance_seconds=1)
    task = asyncio.create_task(cache.get())
    await entered.wait()
    cache.invalidate()
    finish.set()
    with pytest.raises(DiscordUnavailableError):
        await task
    assert await cache.get() == {"2"}


async def test_logout_during_refresh_retires_both_results(
    app_client: httpx.AsyncClient, discord_state: FakeDiscordState, monkeypatch: pytest.MonkeyPatch
) -> None:
    discord_state.token_lifetime_seconds = 10
    await complete_login(app_client, discord_state, "5000")
    ctx = context(app_client)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def refresh(_: str) -> DiscordTokens:
        entered.set()
        await finish.wait()
        return DiscordTokens("new", None, datetime.now(UTC) + timedelta(hours=1))

    monkeypatch.setattr(ctx.discord, "refresh_tokens", refresh)
    revoke = AsyncMock()
    monkeypatch.setattr(ctx.discord, "revoke_token", revoke)
    first = asyncio.create_task(app_client.get("/api/me"))
    await entered.wait()
    assert (await app_client.post("/api/auth/logout")).status_code == 204
    finish.set()
    assert (await first).status_code == 401
    assert len(ctx.sessions) == 0
    assert revoke.await_count == 2


async def test_concurrent_refresh_uses_one_grant(
    app_client: httpx.AsyncClient, discord_state: FakeDiscordState, monkeypatch: pytest.MonkeyPatch
) -> None:
    discord_state.token_lifetime_seconds = 10
    await complete_login(app_client, discord_state, "5000")
    ctx = context(app_client)
    calls = 0
    entered = asyncio.Event()
    finish = asyncio.Event()

    async def refresh(_: str) -> DiscordTokens:
        nonlocal calls
        calls += 1
        entered.set()
        await finish.wait()
        return DiscordTokens("new", None, datetime.now(UTC) + timedelta(hours=1))

    monkeypatch.setattr(ctx.discord, "refresh_tokens", refresh)
    cookie = ("lyvure_session=" + app_client.cookies["lyvure_session"]).encode()
    request = Request({"type": "http", "headers": [(b"cookie", cookie)]})
    first = asyncio.create_task(resolve_active_session(request, ctx))
    await entered.wait()
    queued = asyncio.Event()

    async def also_read() -> bool:
        queued.set()
        return await resolve_active_session(request, ctx) is not None

    second = asyncio.create_task(also_read())
    await queued.wait()
    finish.set()
    responses = await asyncio.gather(first, second)
    assert responses[0] is not None and responses[1] is True
    assert calls == 1


async def test_session_removal_retires_guilds(
    app_client: httpx.AsyncClient, discord_state: FakeDiscordState
) -> None:
    await complete_login(app_client, discord_state, "5000")
    ctx = context(app_client)
    assert (await app_client.get("/api/guilds")).status_code == 200
    assert len(ctx.user_guilds) == 1
    ctx.sessions.delete(app_client.cookies[ctx.settings.session_cookie_name])
    assert len(ctx.user_guilds) == 0


async def test_logout_overlaps_the_last_membership_read(
    app_client: httpx.AsyncClient, discord_state: FakeDiscordState
) -> None:
    await complete_login(app_client, discord_state, "5000")
    await logout_after_read(app_client, "bot_guilds.get", app_client.get("/api/guilds"))
