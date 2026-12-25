"""Literal clock readings for the v2 calendar check, independent of server locale."""

from __future__ import annotations

import re
from datetime import time
from enum import IntEnum
from typing import Final

from lyvure.text_normalization import comparable


class DayPeriod(IntEnum):
    """Extent of explicit availability within a day, independent of recurrence."""

    UNSPECIFIED = 0
    DAYTIME = 1
    ALL_DAY = 2


_DAYTIME: Final = re.compile(
    r"\b(?:tagsuber|daytime|during the day|de dia|durante (?:el|o) dia|en journee|"
    r"pendant la journee|gunduz|w ciagu dnia)\b|昼間|(?<!\d)日中|낮에|낮 동안"
)
_ALL_DAY: Final = re.compile(
    r"\b(?:den ganzen tag|ganztagig|rund um die uhr|all day|around the clock|"
    r"todo el dia|o dia inteiro|toute la journee|tum gun|caly dzien)\b|終日|하루 종일"
)


def day_period(text: str) -> DayPeriod:
    """Do not infer a broad period of access from an event's start time.

    Notes
    -----
    A request for a specific hour can be answered from a corresponding
    occurrence. UTC provides no server timezone or daylight boundaries.
    """
    if _ALL_DAY.search(text):
        return DayPeriod.ALL_DAY
    if _DAYTIME.search(text):
        return DayPeriod.DAYTIME
    return DayPeriod.UNSPECIFIED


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
# Turkish time labels can introduce a list. A final full stop must not turn
# its last HH.MM into a day.month. Never consume a dot followed by a year.
_READING: Final = r"(?:[01]?\d|2[0-3])[.:][0-5]\d(?!\d|\.\d)"
_MARKED_TIMES: Final = re.compile(
    r"\bsaat(?:i|ler|leri)?\b(?:\s+kayitli)?\s*+(?::\s*)?"
    rf"{_READING}(?:(?:\s*,\s*|\s+(?:ve|ile|veya|ya da)\s+){_READING})*"
)
_DOT: Final = re.compile(
    r"(?P<hour>(?<![\d.])\d{1,2}"
    rf"(?=\.\d{{2}}\s*(?:uhr\b|['’](?:da|de|ta|te|dan|den|tan|ten)\b|{_MERIDIEM})))\.(?=\d\d)"
)
_BREAK: Final = re.compile(
    r"[;。、|]|\.\s+|,(?!\s*\d{4}\b)|\b(?:and|und|et|y|e|ve|i)\b|そして|그리고"
)


def normalize_hours(text: str) -> str:
    """Distinguish marked clock times from dot dates.

    Notes
    -----
    Only an explicit time marker licenses this conversion. Keep both
    alternatives in a dispute so the checker needs both sources.
    """
    if "." not in text:
        return text
    if "saat" in text:
        text = _MARKED_TIMES.sub(lambda match: match[0].replace(".", ":"), text)
    return _DOT.sub(r"\g<hour>:", text)


def numeric_hours(text: str) -> frozenset[time]:
    """Collect explicit local times from folded text.

    Notes
    -----
    Equivalent 12-hour and 24-hour notation can agree without guessing a
    time zone. Leave prose descriptions for the independent answer check.
    """
    return frozenset(_reading(match) for match in _CLOCK.finditer(text))


def _reading(match: re.Match[str]) -> time:
    """Resolve one unambiguous reading without inferring a time zone."""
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
    return time(hour, minute)


def single_clock(text: str) -> tuple[tuple[str, str], time] | None:
    """Separate one clock from the assertion on either side of it.

    Notes
    -----
    Compare only literal peers. Preserve accents, conditions, day, place,
    other numbers and question marks. Turkish locative suffixes inflect
    with the hour. Ranges and multi-slot schedules need interpretation.
    """
    folded = normalize_hours(" ".join(comparable(text).split()).replace("’", "'"))
    matches = _CLOCK.finditer(folded)
    match = next(matches, None)
    if not match or next(matches, None):
        return None
    left = folded[: match.start()].rstrip()
    right = re.sub(r"^'[dt][ae]\b", "", folded[match.end() :]).lstrip().rstrip(".。")
    if not any(char.isalpha() for char in left + right):
        return None
    try:
        return (left, right), _reading(match)
    except ValueError:
        return None


def schedule_parts(text: str, *, first_weekday: int | None) -> list[str]:
    """Isolate time-bearing clauses in a multi-day schedule.

    Notes
    -----
    A time preceding the entire day list can apply to all its members.
    Splitting it at the first comma would lose all but the first binding.
    """
    parts = [part for part in _BREAK.split(text) if _CLOCK.search(part)]
    if len(parts) != 1:
        return parts
    # In "Monday and Tuesday at 17:00" the time applies to the list.
    # In "Monday at 17:00, Tuesday by appointment" it stops at the comma.
    first = _CLOCK.search(text)
    if first is None:
        return []
    if first_weekday is not None and first.start() < first_weekday:
        return [text]
    boundary = _BREAK.search(text, first.end())
    return [text[: boundary.start()] if boundary else text]
