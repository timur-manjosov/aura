"""Literal clock readings for the v2 calendar check, independent of server locale."""

from __future__ import annotations

import re
from datetime import time
from typing import Final

_HALF_DAY: Final = 12
_HALF_HOUR: Final = 30
_PM: Final = frozenset({"pm", "午後", "오후"})
# Bare numbers, dates (including dot notation) and named time zones do not
# authorize a conversion. Keep the time as written on the original schedule.
# German "am Freitag" after a clock is a preposition, including at noon.
_MERIDIEM: Final = (
    r"(?!am\s+(?:montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonnabend|sonntag|"
    r"wochenende|abend|morgen|nachmittag|nachsten|kommenden|ersten|zweiten|\d))"
    r"[ap]\.?\s*m\.?(?![a-z])"
)
_CLOCK: Final = re.compile(
    r"(?<![\d:])(?:(?P<prefix>午[前後]|오[전후])\s*)?"
    r"(?P<hour>[01]?\d|2[0-3])"
    r"(?:"
    r":(?P<colon>[0-5]\d)(?!\d)"
    r"|\s*h\s*(?P<h>[0-5]\d)(?!\d)"
    r"|\s*(?:uhr|h)\b"
    r"|\s*[時시](?:\s*(?P<cjk>[0-5]?\d)\s*[分분]|\s*(?P<half>半|반))?"
    rf"|(?=\s*{_MERIDIEM})"
    rf")(?:\s*(?P<suffix>{_MERIDIEM}))?"
)
_DOT: Final = re.compile(
    r"(?P<hour>\bsaat\s+\d{1,2}|(?<!\d)\d{1,2}"
    rf"(?=\.\d{{2}}\s*(?:uhr\b|{_MERIDIEM})))\.(?=\d\d)"
)
_BREAK: Final = re.compile(
    r"[;。、|]|\.\s+|,(?!\s*\d{4}\b)|\b(?:and|und|et|y|e|ve|i)\b|そして|그리고"
)


def normalize_hours(text: str) -> str:
    """Distinguish marked clock times from dot dates."""
    return _DOT.sub(r"\g<hour>:", text)


def numeric_hours(text: str) -> frozenset[time]:
    """Collect explicit local times from folded text.

    Notes
    -----
    Equivalent 12-hour and 24-hour notation can agree without guessing a
    time zone. Leave prose descriptions for the independent answer check.
    """
    readings: set[time] = set()
    for match in _CLOCK.finditer(text):
        hour = int(match["hour"])
        minute = int(match["colon"] or match["h"] or match["cjk"] or 0)
        if match["half"]:
            minute = _HALF_HOUR
        period = match["prefix"] or match["suffix"]
        if period:
            if not 1 <= hour <= _HALF_DAY:
                raise ValueError("invalid 12-hour clock")
            if re.sub(r"[.\s]", "", period) in _PM:
                hour = hour % _HALF_DAY + _HALF_DAY
            else:
                hour %= _HALF_DAY
        readings.add(time(hour, minute))
    return frozenset(readings)


def schedule_parts(text: str) -> list[str]:
    """Isolate clock-bearing clauses of a multi-day, multi-time schedule."""
    return [part for part in _BREAK.split(text) if _CLOCK.search(part)]
