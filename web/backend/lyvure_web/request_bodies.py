"""Reading request bodies with a hard size ceiling, and parsing JSON without ambiguity.

The browser endpoints and signed webhook share the same size checks.
Validate the raw signature before interpreting an event as JSON.
"""

from __future__ import annotations

import json
import math
from typing import Any

from starlette.requests import Request

from lyvure_web.body_limits import declared_over_limit


class BodyTooLargeError(Exception):
    """The request body exceeds the route's ceiling."""


async def read_bounded_body(request: Request, limit: int) -> bytes:
    """Read the raw body, refusing it the moment it exceeds `limit` bytes.

    Parameters
    ----------
    request
        The incoming request.
    limit
        Maximum bytes to accept.

    Returns
    -------
    bytes
        The raw body.

    Raises
    ------
    BodyTooLargeError
        The moment the stream exceeds `limit`, so an oversized body is never
        fully buffered.

    Notes
    -----
    A declared Content-Length over the limit is refused before a byte is read;
    a body that lies about its length, or streams without one, is refused as
    soon as it crosses the limit rather than after being buffered in full.
    """
    declared = request.headers.get("content-length")
    if declared_over_limit(declared, limit):
        raise BodyTooLargeError
    received = bytearray()
    async for chunk in request.stream():
        if len(chunk) > limit - len(received):
            raise BodyTooLargeError
        received.extend(chunk)
    return bytes(received)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            # {"guild_id": "a", "guild_id": "b"} is last-one-wins in Python and
            # first-one-wins in other parsers; a proxy validating one reading
            # and this service acting on the other is the textbook smuggling
            # shape. Neither reading is honoured.
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def _wire_object(value: object) -> dict[str, Any] | None:
    """Validate decoded scalars including nested keys.

    Notes
    -----
    JSON escapes can create an isolated surrogate even from ASCII bytes.
    A decimal exponent can also overflow without using a named constant.
    Walk the bounded tree once without consuming the call stack.
    """
    if not isinstance(value, dict):
        return None
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, float) and not math.isfinite(item):
            return None
        elif isinstance(item, str) and not item.isascii():
            item.encode("utf-8")
    return value


def parse_json_object(raw: bytes) -> dict[str, Any] | None:
    """Parse a JSON object strictly: UTF-8, no duplicate keys, no NaN/Infinity. None if not.

    Parameters
    ----------
    raw
        The raw request body.

    Returns
    -------
    dict[str, Any] or None
        The parsed object, or None when it is not valid UTF-8, not JSON, not a
        JSON *object*, carries duplicate keys, or contains NaN/Infinity.
    """
    try:
        parsed = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
        return _wire_object(parsed)
    except (ValueError, RecursionError):
        return None
