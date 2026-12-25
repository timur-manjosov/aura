"""Liveness stays local. A bounded readiness probe includes the internal service."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock

import httpx
import pytest

from fake_bot_billing import FakeBotBillingState
from lyvure_web.context import ServiceContext


def _ctx(client: httpx.AsyncClient) -> ServiceContext:
    return client._transport.app.state.context


async def test_status_is_minimal_on_success_outage_and_return(
    app_client: httpx.AsyncClient,
    bot_billing_state: FakeBotBillingState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = 1.0
    health = _ctx(app_client).health
    monkeypatch.setattr(health, "monotonic", lambda: clock)
    for code in (None, 503, 401, None):
        clock += 2
        bot_billing_state.fail_status = code
        bot_billing_state.request_log.clear()
        assert (await app_client.get("/api/health")).json() == {"status": "ok"}
        assert not bot_billing_state.request_log
        responses = await asyncio.gather(*(app_client.get("/api/health?ready=1") for _ in range(3)))
        for response in responses:
            assert response.status_code == (503 if code else 200)
            assert response.json() == {"status": "unavailable" if code else "ok"}
            assert response.headers["cache-control"] == "no-store"
        assert bot_billing_state.request_log == ["ready"]


async def test_probe_deadline_and_recovery(
    app_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(app_client)
    gate = asyncio.Event()
    monkeypatch.setattr(ctx.health, "ttl", 0)
    monkeypatch.setattr(ctx.health, "deadline", 0.05)
    with monkeypatch.context() as local:
        local.setattr(ctx.bot_billing, "ready", gate.wait)
        assert (await app_client.get("/api/health?ready=1")).status_code == 503
    assert (await app_client.get("/api/health?ready=1")).status_code == 200


async def test_failed_reconciler_visible_until_success(
    app_client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = _ctx(app_client)
    with caplog.at_level(logging.INFO, logger="lyvure_web.health"):
        for _ in range(100):
            ctx.health.reconciled(False)
        assert (await app_client.get("/api/health?ready=1")).status_code == 503
        ctx.health.reconciled(True)
        ctx.health.reconciled(True)
        assert (await app_client.get("/api/health?ready=1")).status_code == 200
    events = [r.message for r in caplog.records if r.name == "lyvure_web.health"]
    assert len(events) == 2 and "recovered" in events[1]


async def test_malformed_probe_and_upstream_timeout(
    app_client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(app_client)
    monkeypatch.setattr(ctx.health, "ttl", 0)
    stub = AsyncMock(
        side_effect=[
            httpx.ConnectTimeout("private value"),
            httpx.Response(200, json={"status": "ok", "detail": "private value"}),
            httpx.Response(200, json={"status": "ok"}),
        ]
    )
    monkeypatch.setattr(ctx.bot_billing._http, "post", stub)
    for expected in [503, 503, 200]:
        response = await app_client.get("/api/health?ready=1")
        assert response.status_code == expected and "private value" not in response.text
    assert stub.await_count == 3


def test_warning_storm_has_one_content_free_reminder() -> None:
    from lyvure_web.access_log import ServiceEvents

    clock = 1.0
    handler = ServiceEvents(monotonic=lambda: clock)

    def record() -> logging.LogRecord:
        return logging.LogRecord("httpx", logging.ERROR, "", 100, "private %s", ("value",), None)

    assert sum(handler.filter(record()) for _ in range(100)) == 1
    clock += 300
    reminder = record()
    assert handler.filter(reminder)
    assert "99" in reminder.getMessage() and "private" not in reminder.getMessage()
