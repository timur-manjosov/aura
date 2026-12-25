"""The declared size and individual frames have the same local buffer contract."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from typing import Final, SupportsIndex

import httpx
import pytest
from starlette.requests import Request

from lyvure_web import request_bodies, upstream_http
from lyvure_web.request_bodies import BodyTooLargeError, parse_json_object, read_bounded_body
from lyvure_web.stripe_events import InvalidEventError, parse_verified_event
from lyvure_web.upstream_http import UpstreamResponseTooLargeError, bound_responses

_LIMIT: Final = 128
_FRAMES: Final = (b"a" * (_LIMIT - 1), b"b" * 2)
_LONG: Final = 5000
_EVENT: Final = {
    "object": "event",
    "type": "invoice.paid",
    "id": "evt_local",
    "livemode": False,
    "data": {"object": {}},
}


@pytest.mark.parametrize("item", [b"1e309", b"-1e999", rb'"\ud800"', rb'{"\udc00":0}'])
def test_all_event_values_must_survive_an_ordinary_round_trip(item: bytes) -> None:
    raw = json.dumps(_EVENT).encode()[:-1] + b',"metadata":[' + item + b"]}"
    assert parse_json_object(raw) is None
    with pytest.raises(InvalidEventError):
        parse_verified_event(raw)


def test_normalized_unicode_and_finite_values_remain_valid() -> None:
    raw = json.dumps({**_EVENT, "detail": ["🍎", {"☆": 1.25e200}]}).encode()
    assert parse_verified_event(raw).event_type == "invoice.paid"
    assert parse_json_object(raw) == json.loads(raw)


class _Frames(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in _FRAMES:
            yield chunk


class _Buffer(bytearray):
    def extend(self, chunk: Iterable[SupportsIndex], /) -> None:
        assert isinstance(chunk, bytes)
        assert len(self) + len(chunk) <= _LIMIT
        super().extend(chunk)


@pytest.mark.parametrize("declared", [None, str(_LIMIT), "0" * _LONG + str(_LIMIT), "9" * _LONG])
async def test_request_rejects_the_excess_before_copying_the_frame(
    monkeypatch: pytest.MonkeyPatch, declared: str | None
) -> None:
    frames = iter(_FRAMES)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": next(frames), "more_body": True}

    headers = [] if declared is None else [(b"content-length", declared.encode())]
    request = Request({"type": "http", "headers": headers}, receive=receive)
    monkeypatch.setattr(request_bodies, "bytearray", _Buffer, raising=False)
    with pytest.raises(BodyTooLargeError):
        await read_bounded_body(request, _LIMIT)
    if declared and declared.startswith("9"):
        assert next(frames) == _FRAMES[0]
    else:
        assert not list(frames)


@pytest.mark.parametrize("declared", [None, str(_LIMIT), "0" * _LONG + str(_LIMIT), "9" * _LONG])
async def test_response_rejects_the_excess_before_copying_the_frame(
    monkeypatch: pytest.MonkeyPatch, declared: str | None
) -> None:
    headers = {} if declared is None else {"content-length": declared}
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, headers=headers, stream=_Frames())
    )
    monkeypatch.setattr(upstream_http, "bytearray", _Buffer, raising=False)
    async with httpx.AsyncClient(transport=transport) as client:
        bound_responses(client, max_response_bytes=_LIMIT, deadline_seconds=5)
        with pytest.raises(UpstreamResponseTooLargeError):
            await client.get("https://upstream.test/fixture")
