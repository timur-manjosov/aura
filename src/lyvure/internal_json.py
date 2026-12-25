"""Strict JSON for the bot's internal API: one reading of every body, never two.

Shared by the internal billing API (lyvure.billing.internal_api) and the internal
setup API (lyvure.setup_api), so both refuse exactly the same bodies: anything
that is not UTF-8, not JSON, not a JSON *object*, carries a key twice, or
contains `NaN`/`Infinity`. Two parsers disagreeing about which duplicate counts
is the textbook request-smuggling shape; refusing both readings removes the
question.

Imports the standard library only.
"""

from __future__ import annotations

import json
import math
from typing import Any, Final

# A Discord snowflake on the wire: a decimal string without a sign, leading
# zero, whitespace or non-ASCII digit, so one ID has exactly one spelling.
SNOWFLAKE_PATTERN: Final = r"^[1-9][0-9]{0,18}$"

# Every Discord ID is stored in a SQLite INTEGER, which is signed 64-bit.
MAX_SQLITE_INTEGER: Final = 2**63 - 1


def snowflake_to_int(value: str) -> int:
    """Parse a snowflake already matched by `SNOWFLAKE_PATTERN`.

    Parameters
    ----------
    value
        The decimal string.

    Returns
    -------
    int
        The ID.

    Raises
    ------
    ValueError
        If it does not fit a signed 64-bit integer.
    """
    number = int(value)
    if number > MAX_SQLITE_INTEGER:
        raise ValueError("a Discord ID must fit a signed 64-bit integer")
    return number


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, refusing a key given twice.

    Parameters
    ----------
    pairs
        The object's key/value pairs in document order (`json.loads` hook).

    Returns
    -------
    dict[str, Any]
        The object.

    Raises
    ------
    ValueError
        On the first repeated key.
    """
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def reject_non_finite_constant(name: str) -> Any:
    """Refuse `NaN`, `Infinity` and `-Infinity` (`json.loads` hook).

    Parameters
    ----------
    name
        The constant's spelling.

    Returns
    -------
    Any
        Never returns.

    Raises
    ------
    ValueError
        Always.
    """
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


def parse_strict_json_object(raw: bytes) -> dict[str, Any] | None:
    """Parse a body as one strict JSON object.

    Parameters
    ----------
    raw
        The request body.

    Returns
    -------
    dict[str, Any] or None
        The object, or None when the body is not UTF-8, not JSON, not an
        object, repeats a key, contains a non-finite constant, or nests deeply
        enough to exhaust the parser.
    """
    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_non_finite_constant,
        )
        return _wire_object(payload)
    except (ValueError, RecursionError):
        return None
