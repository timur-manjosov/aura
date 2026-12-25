"""Resource bounds and supervision through a real ASGI lifespan with offline doubles."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Final
from unittest.mock import AsyncMock

import httpx
import pytest

from helpers import build_app
from lyvure_web import app as service
from lyvure_web.config import WebSettings
from lyvure_web.context import ServiceContext
from lyvure_web.discord_api import DiscordClient, DiscordUnavailableError, PartialGuild
from lyvure_web.rate_limit import BucketPolicy, RateLimitBucket, RateLimiter
from lyvure_web.sessions import DiscordTokens, DiscordUser, OAuthStateStore, SessionStore
from lyvure_web.setup_limits import SetupLimiter
from lyvure_web.user_guilds import UserGuildCache

_POLICY: Final = BucketPolicy(burst=2, per_minute=1)
_BUCKET: Final = RateLimitBucket.WEBHOOK
_CLIENT: Final = "192.0.2.15"
_ACCOUNT: Final = "890000000000000000"
_CAPACITY: Final = 2_000


@pytest.mark.parametrize("role", ["review", "address"])
async def test_rate_bucket_keys_are_local_and_retire_only_after_refill(role: str) -> None:
    now = 0.0
    setup = SetupLimiter(
        user_policy=_POLICY,
        read_policy=_POLICY,
        guild_policy=_POLICY,
        max_tracked_keys=_CAPACITY,
        clock=lambda: now,
    )
    public = RateLimiter(
        dict.fromkeys(RateLimitBucket, _POLICY), max_tracked_clients=_CAPACITY, clock=lambda: now
    )
    if role == "address":
        assert public.acquire(_BUCKET, _CLIENT).allowed
        public.refund(_BUCKET, _CLIENT)
        assert public.acquire(_BUCKET, _CLIENT).allowed
        assert public.acquire(_BUCKET, _CLIENT).allowed
        assert not public.acquire(_BUCKET, _CLIENT).allowed
        assert _CLIENT not in repr(public._groups[_BUCKET]._entries)
    else:
        for _ in range(2):
            assert setup.acquire_user(_ACCOUNT) is None
            assert setup.acquire_guild(_ACCOUNT) is None
            assert setup.acquire_read(_ACCOUNT) is None
        assert setup.acquire_user(_ACCOUNT) == 60
        for group in (setup._users, setup._guilds, setup._reads):
            assert _ACCOUNT not in repr(group._entries)

    now = 119.999
    await setup.expire()
    await public.expire()
    assert public.tracked_clients(_BUCKET) == int(role == "address")
    assert setup.tracked() == ((1, 1, 1) if role == "review" else (0, 0, 0))
    now = 120
    await setup.expire()
    await public.expire()
    assert public.tracked_clients(_BUCKET) == 0
    assert setup.tracked() == (0, 0, 0)
    assert public.acquire(_BUCKET, _CLIENT).allowed
    assert setup.acquire_user(_ACCOUNT) is None


async def test_retirement_yields_and_preserves_a_new_arrival() -> None:
    now = 0.0
    public = RateLimiter(
        dict.fromkeys(RateLimitBucket, _POLICY), max_tracked_clients=_CAPACITY, clock=lambda: now
    )
    for i in range(_CAPACITY):
        assert public.acquire(_BUCKET, str(i)).allowed
    now = 121
    observed = []

    def inspect() -> None:
        observed.append(public.tracked_clients(_BUCKET))
        assert public.acquire(_BUCKET, _CLIENT).allowed

    asyncio.get_running_loop().call_soon(inspect)
    await public.expire()
    assert len(observed) == 1 and 0 < observed[0] < _CAPACITY
    assert public.tracked_clients(_BUCKET) == 1
    assert public.acquire(_BUCKET, _CLIENT).allowed
    assert not public.acquire(_BUCKET, _CLIENT).allowed


async def test_retiring_reader_stays_within_capacity_until_it_finishes() -> None:
    entered, retiring, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def lookup(_: str) -> list[PartialGuild]:
        if not entered.is_set():
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                retiring.set()
                await release.wait()
        return []

    client = AsyncMock(spec=DiscordClient)
    client.fetch_user_guilds.side_effect = lookup
    cache = UserGuildCache(client, ttl_seconds=60, stale_tolerance_seconds=1, max_entries=1)
    first = asyncio.create_task(cache.get("first"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        cache.forget("first")
        await asyncio.wait_for(retiring.wait(), timeout=3)
        with pytest.raises(DiscordUnavailableError):
            await cache.get("second")
    finally:
        release.set()
        with pytest.raises(DiscordUnavailableError):
            await first
        await cache.close()
    assert client.fetch_user_guilds.await_count == 1


async def test_shutdown_releases_application_stores(web_settings: WebSettings) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(AsyncMock())) as local:
        app = build_app(
            web_settings,
            local,
            bot_http=local,
            stripe_http=local,
            verify_stripe_prices_at_startup=False,
        )
        async with app.router.lifespan_context(app):
            ctx: ServiceContext = app.state.context
            ctx.sessions.create(
                DiscordUser("1", "test", None, None), DiscordTokens("fake", None, datetime.now(UTC))
            )
            ctx.oauth_states.issue()
            ctx.plan_limiter.acquire_user(_ACCOUNT)
            app.state.rate_limiter.acquire(_BUCKET, _CLIENT)
            assert len(ctx.sessions) == len(ctx.oauth_states) == 1
    assert not len(ctx.sessions) and not len(ctx.oauth_states)
    assert ctx.plan_limiter.tracked() == (0, 0, 0)
    assert app.state.rate_limiter.tracked_clients(_BUCKET) == 0


@pytest.mark.parametrize("job", ["run_reconciler", "_expire_sessions"])
async def test_stopped_service_task_affects_readiness_without_external_probe(
    job: str,
    web_settings: WebSettings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    finished = asyncio.Event()

    async def stop(*args: object, **kwargs: object) -> None:
        finished.set()
        raise RuntimeError("local marker")

    monkeypatch.setattr(service, job, stop)
    async with httpx.AsyncClient(transport=httpx.MockTransport(AsyncMock())) as local:
        app = build_app(
            web_settings,
            local,
            bot_http=local,
            stripe_http=local,
            verify_stripe_prices_at_startup=False,
        )
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(finished.wait(), timeout=3)
            ctx: ServiceContext = app.state.context
            probe = AsyncMock(return_value=True)
            monkeypatch.setattr(ctx.bot_billing, "ready", probe)
            for _ in range(100):
                assert not await ctx.health.ready(ctx.bot_billing)
            probe.assert_not_awaited()
    alarms = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(alarms) == 1 and "OPERATOR ALARM" in alarms[0]
    assert "local marker" not in caplog.text


async def test_one_failed_cleanup_is_visible_until_next_complete_pass(
    app_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = app_client._transport.app
    ctx: ServiceContext = app.state.context
    expiration = AsyncMock()
    with caplog.at_level(logging.INFO, logger="lyvure_web.health"):
        with monkeypatch.context() as local:

            def unavailable() -> None:
                raise RuntimeError("local marker")

            local.setattr(ctx.sessions, "expire", unavailable)
            local.setattr(ctx.plan_limiter, "expire", expiration)
            for _ in range(100):
                await service._expire_once(ctx, app.state.rate_limiter)
            assert expiration.await_count == 100
            assert (await app_client.get("/api/health")).status_code == 200
            assert (await app_client.get("/api/health?ready=1")).status_code == 503
        await service._expire_once(ctx, app.state.rate_limiter)
        assert (await app_client.get("/api/health?ready=1")).status_code == 200
    events = [r.getMessage() for r in caplog.records if r.name == "lyvure_web.health"]
    assert len(events) == 2 and "99" in events[1]
    assert "local marker" not in caplog.text


def test_quiet_session_creation_has_linear_total_deadline_checks() -> None:
    """Instrument comparisons instead of turning a wall-clock duration into a threshold."""
    checks = 0

    class Measured(datetime):
        def __ge__(self, other: datetime, /) -> bool:
            nonlocal checks
            checks += 1
            return super().__ge__(other)

    origin = Measured(2026, 1, 1, tzinfo=UTC)
    sessions = SessionStore(ttl_seconds=60, max_sessions=_CAPACITY, clock=lambda: origin)
    states = OAuthStateStore(ttl_seconds=60, max_states=_CAPACITY, clock=lambda: origin)
    for _ in range(100):
        sessions.create(DiscordUser("1", "test", None, None), DiscordTokens("fake", None, origin))
        states.issue()
    assert checks <= 4 * (len(sessions) + len(states))


def test_deadline_order_recovers_after_a_clock_step() -> None:
    """The oldest login can still be valid when later sessions have expired."""
    start = datetime(2026, 1, 1, tzinfo=UTC)
    now = start
    sessions = SessionStore(ttl_seconds=60, max_sessions=4, clock=lambda: now)
    states = OAuthStateStore(ttl_seconds=60, max_states=4, clock=lambda: now)

    def enroll(offset: int) -> tuple[str, str]:
        nonlocal now
        now = start + timedelta(seconds=offset)
        return sessions.create(
            DiscordUser("1", "test", None, None), DiscordTokens("fake", None, now)
        ), states.issue()

    first = enroll(50)
    bad_order = enroll(10)
    next_pair = enroll(20)
    another = enroll(5)
    assert sessions.delete(another[0]) is not None and states.consume(another[1])
    enroll(65)
    assert len(sessions) == len(states) == 4
    enroll(70)
    assert len(sessions) == len(states) == 4
    assert sessions.get(bad_order[0]) is None and not states.consume(bad_order[1])
    now = start + timedelta(seconds=80)
    sessions.expire()
    states.expire()
    assert len(sessions) == len(states) == 3
    assert sessions.get(next_pair[0]) is None and not states.consume(next_pair[1])
    assert sessions.get(first[0]) is not None and states.consume(first[1])


def test_expiry_matches_full_scan_through_clock_changes_and_partial_removal() -> None:
    """Compare the incremental ordering against a direct scan after every mutation."""
    import random

    rng = random.Random(6)
    now = datetime(2026, 1, 1, tzinfo=UTC)
    states = OAuthStateStore(ttl_seconds=60, max_states=_CAPACITY, clock=lambda: now)
    expected: dict[str, datetime] = {}
    for _ in range(1_000):
        now += timedelta(seconds=rng.choice((-4, -1, 0, 1, 2, 6)))
        expected = {key: deadline for key, deadline in expected.items() if deadline > now}
        if rng.randrange(5) == 0:
            states.expire()
        else:
            expected[states.issue()] = now + timedelta(seconds=60)
        if expected and rng.randrange(3) == 0:
            key = rng.choice(tuple(expected))
            del expected[key]
            assert states.consume(key)
        assert len(states) == len(expected)
    assert all(states.consume(key) for key in expected)
