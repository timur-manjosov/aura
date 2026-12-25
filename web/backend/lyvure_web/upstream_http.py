"""The HTTP client every outbound call of this service goes through, with hard bounds.

Discord, Stripe and the bot's internal API are fixed, configured hosts, and
each client module already sets a per-operation timeout and validates the
shape of every answer. Two things were still left to the upstream: how long a
whole response may take, and how large it may be. httpx's ``timeout`` bounds
each connect, read and write separately, so a peer that sends a byte just
inside every read timeout keeps a request handler waiting indefinitely; and a
plain ``client.get`` buffers the whole body, decompressed, before any caller
can look at it.

`bound_responses` closes both for every non-streaming request: the request
and its body share one deadline, and the decoded body is refused as soon as it
passes a byte ceiling. Both failures are raised as httpx errors, so every
caller's existing ``except httpx.HTTPError`` already turns them into its own
"upstream unavailable" error and the request fails closed.

Only the decimal length check is shared with the inbound transport.
"""

from __future__ import annotations

import asyncio
from typing import Any, Final

import httpx

from lyvure_web.body_limits import declared_over_limit

# Far above any answer this service expects -- a full page of 200 Discord
# guilds is about 60 KB, a page of 100 Stripe subscriptions a few hundred --
# and far below anything that would strain the container's memory.
MAX_UPSTREAM_RESPONSE_BYTES: Final[int] = 8 * 1024 * 1024

# The whole request, body included, may take this many per-operation timeouts:
# enough for a slow connect, a slow first byte and a slow body in a row.
UPSTREAM_DEADLINE_TIMEOUT_MULTIPLE: Final[int] = 3


class UpstreamResponseTooLargeError(httpx.TransportError):
    """An upstream response body exceeded the client's byte ceiling."""


class UpstreamDeadlineExceededError(httpx.TimeoutException):
    """An upstream request did not complete, body included, within the client's deadline."""


def bound_responses(
    client: httpx.AsyncClient, *, max_response_bytes: int, deadline_seconds: float
) -> None:
    """Give every non-streaming request `client` sends a deadline and a body size ceiling.

    Parameters
    ----------
    client
        The client to bound. Its ``send`` is wrapped in place; every other
        setting (timeouts, redirects, transport, proxies) is left as built.
    max_response_bytes
        The most decoded body bytes a response may have.
    deadline_seconds
        The longest a request may take from sending to its last body byte.

    Returns
    -------
    None
        After the call, ``client.get``, ``client.post`` and ``client.request``
        (which all go through ``send``) return responses whose body is already
        read within both bounds, or raise `UpstreamDeadlineExceededError` or
        `UpstreamResponseTooLargeError`. Streaming requests (``client.stream``)
        are passed through untouched; this service makes none.

    Raises
    ------
    ValueError
        If either bound is not positive.

    Notes
    -----
    The client is wrapped rather than replaced by a subclass so the service
    keeps building it with one plain ``httpx.AsyncClient(...)`` call, which is
    also where the tests substitute their stand-in transport.

    The body is counted after decoding, so a small compressed answer that
    expands into a large one is refused like a large plain one.
    """
    if max_response_bytes <= 0:
        raise ValueError("max_response_bytes must be positive")
    if deadline_seconds <= 0:
        raise ValueError("deadline_seconds must be positive")
    unbounded_send = client.send

    async def bounded_send(
        request: httpx.Request, *, stream: bool = False, **kwargs: Any
    ) -> httpx.Response:
        if stream:
            return await unbounded_send(request, stream=True, **kwargs)
        try:
            async with asyncio.timeout(deadline_seconds):
                response = await unbounded_send(request, stream=True, **kwargs)
                try:
                    body = await _read_bounded(response, request, max_response_bytes)
                finally:
                    await response.aclose()
        except TimeoutError as exc:
            raise UpstreamDeadlineExceededError(
                f"no complete answer within {deadline_seconds:g}s", request=request
            ) from exc
        # The body is already decoded, so the new response must not claim an
        # encoding (it would be decoded twice) or the encoded length.
        headers = [
            (name, value)
            for name, value in response.headers.multi_items()
            if name.lower() not in ("content-encoding", "content-length", "transfer-encoding")
        ]
        return httpx.Response(
            status_code=response.status_code,
            headers=headers,
            content=body,
            request=request,
            extensions=response.extensions,
        )

    # An instance attribute shadows the class's method for this client only;
    # AsyncClient.request, get and post all call self.send.
    client.send = bounded_send  # type: ignore[method-assign]


async def _read_bounded(response: httpx.Response, request: httpx.Request, limit: int) -> bytes:
    declared = response.headers.get("content-length", "")
    if declared_over_limit(declared, limit):
        raise UpstreamResponseTooLargeError(f"declared body exceeds {limit} bytes", request=request)
    received = bytearray()
    async for chunk in response.aiter_bytes():
        if len(chunk) > limit - len(received):
            raise UpstreamResponseTooLargeError(f"body exceeds {limit} bytes", request=request)
        received.extend(chunk)
    return bytes(received)
