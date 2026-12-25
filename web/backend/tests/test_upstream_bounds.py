"""Every outbound call has a total deadline and a response size ceiling.

The service's shared httpx client is bounded by lyvure_web.upstream_http: an
upstream answer that is too large, or that trickles in past the deadline, is
refused as an httpx error, which each client module already turns into its
"upstream unavailable" error.
"""

from __future__ import annotations

import asyncio
import gzip
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from lyvure_web.app import create_app
from lyvure_web.config import WebSettings
from lyvure_web.discord_api import DiscordClient, DiscordUnavailableError
from lyvure_web.upstream_http import (
    MAX_UPSTREAM_RESPONSE_BYTES,
    UpstreamDeadlineExceededError,
    UpstreamResponseTooLargeError,
    bound_responses,
)

LIMIT = 1024


class TrickleStream(httpx.AsyncByteStream):
    """A body that sends one byte, then stalls longer than any test deadline."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"{"
        await asyncio.sleep(10)
        yield b"}"


def bounded_client(handler: httpx.MockTransport, *, deadline: float = 5.0) -> httpx.AsyncClient:
    client = httpx.AsyncClient(transport=handler)
    bound_responses(client, max_response_bytes=LIMIT, deadline_seconds=deadline)
    return client


async def test_a_response_within_the_limit_is_returned_whole() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True}))
    async with bounded_client(transport) as client:
        response = await client.get("https://upstream.test/")

    assert response.status_code == 200
    assert response.json() == {"ok": True}


async def test_a_compressed_response_within_the_limit_is_decoded_once() -> None:
    body = gzip.compress(b'{"ok": true}')
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=body, headers={"Content-Encoding": "gzip"})
    )
    async with bounded_client(transport) as client:
        response = await client.get("https://upstream.test/")

    assert response.json() == {"ok": True}
    assert "content-encoding" not in response.headers


async def test_an_oversized_upstream_response_is_rejected() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"x" * (LIMIT + 1)))
    async with bounded_client(transport) as client:
        with pytest.raises(UpstreamResponseTooLargeError):
            await client.get("https://upstream.test/")


async def test_an_oversized_response_without_a_declared_length_is_rejected() -> None:
    async def chunks() -> AsyncIterator[bytes]:
        for _ in range(LIMIT):
            yield b"xx"

    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=chunks()))
    async with bounded_client(transport) as client:
        with pytest.raises(UpstreamResponseTooLargeError):
            await client.get("https://upstream.test/")


async def test_a_small_compressed_response_that_expands_past_the_limit_is_rejected() -> None:
    bomb = gzip.compress(b"0" * (LIMIT * 64))
    assert len(bomb) < LIMIT
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=bomb, headers={"Content-Encoding": "gzip"})
    )
    async with bounded_client(transport) as client:
        with pytest.raises(UpstreamResponseTooLargeError):
            await client.get("https://upstream.test/")


async def test_a_response_that_trickles_past_the_deadline_is_cut_off() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=TrickleStream()))
    async with bounded_client(transport, deadline=0.2) as client:
        with pytest.raises(UpstreamDeadlineExceededError):
            await client.get("https://upstream.test/")


async def test_both_failures_are_httpx_errors_the_callers_already_handle() -> None:
    assert issubclass(UpstreamResponseTooLargeError, httpx.HTTPError)
    assert issubclass(UpstreamDeadlineExceededError, httpx.HTTPError)


async def test_an_oversized_discord_answer_is_an_outage_not_a_crash() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"[" + b" " * LIMIT + b"]")
    )
    async with bounded_client(transport) as http:
        discord = DiscordClient(
            http,
            api_base="https://discord.test/api/v10",
            client_id="123456789012345678",
            client_secret=SecretStr("unused-in-this-test"),
            bot_token=SecretStr("unused-in-this-test"),
        )
        with pytest.raises(DiscordUnavailableError):
            await discord.fetch_bot_guild_ids()


@pytest.mark.parametrize("bad", [0, -1])
def test_a_non_positive_bound_is_refused(bad: int) -> None:
    client = httpx.AsyncClient()
    with pytest.raises(ValueError):
        bound_responses(client, max_response_bytes=bad, deadline_seconds=1.0)
    with pytest.raises(ValueError):
        bound_responses(client, max_response_bytes=1, deadline_seconds=bad)


async def test_the_service_bounds_the_client_every_outbound_call_shares(
    web_settings: WebSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    oversized = httpx.Response(200, content=b"x" * (MAX_UPSTREAM_RESPONSE_BYTES + 1))
    real_client = httpx.AsyncClient

    def client_with_oversized_upstream(*args: object, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(lambda request: oversized)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("lyvure_web.app.httpx.AsyncClient", client_with_oversized_upstream)
    captured: list[httpx.AsyncClient] = []

    def discord_factory(http: httpx.AsyncClient, settings: WebSettings) -> DiscordClient:
        captured.append(http)
        return DiscordClient(
            http,
            api_base=settings.discord_api_base,
            client_id=settings.discord_client_id,
            client_secret=settings.discord_client_secret,
            bot_token=settings.discord_bot_token,
        )

    app = create_app(
        web_settings, discord_client_factory=discord_factory, check_stripe_key_at_startup=False
    )
    async with app.router.lifespan_context(app):
        (http,) = captured
        with pytest.raises(UpstreamResponseTooLargeError):
            await http.get("https://upstream.test/")
