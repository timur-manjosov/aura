"""Question-relative calendar evidence for both v2 answer paths.

A date on a source is a restriction, never a licence to extrapolate. Care's
retirement grace period is deliberately irrelevant here. No server time zone
is assumed. A relative word uses the UTC day of its own message.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Final

from aura.care import dates
from aura.db.models import Fact, FactStatus
from aura.display_safety import strip_invisible
from aura.fact_time import fact_written_at
from aura.synthesis import MAX_PROMPT_FACT_CHARS

_WEEK: Final = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTH_COUNT: Final = 12
_CONTEXT_CHARS: Final = 32
_WEEKDAY: Final = re.compile(
    rf"\b(?P<word>{dates.WEEKDAY_ALTERNATION})(?:s|lar[i]?|ler[i]?)?\b"
    rf"|(?P<ja>[{dates.JA_WEEKDAYS}])曜|(?P<ko>[{dates.KO_WEEKDAYS}])요일"
)
_SHORT_WEEKDAYS: Final = {
    word: _WEEK[day].lower()
    for words in (
        ("mo", "di", "mi", "do", "fr", "sa", "so"),
        ("mon", "tue", "wed", "thu", "fri", "sat", "sun"),
    )
    for day, word in enumerate(words)
}
_SHORT_WEEKDAY: Final = re.compile(
    r"\b(am|jeden|nachsten|kommenden|diesen|on|every|next|this)\s+"
    rf"({'|'.join(_SHORT_WEEKDAYS)})\b\.?"
)
_MONTH: Final = re.compile(
    rf"\b(?P<name>{dates.MONTH_ALTERNATION})\b|(?<!\d)(?P<number>1[0-2]|0?[1-9])\s*[月월]"
)
_RANGE: Final = re.compile(
    r"\b(?:bis(?: zum)?|to|through|until|hasta(?: el)?|a|al|ate|au|do|kadar)\b|から|부터|'?(?:dan|den|tan|ten)|[-–—~〜]"
)
_SINCE_MONTH: Final = re.compile(r"\b(?:seit|since|desde|depuis|od)\s*$")
_FROM_MONTH: Final = re.compile(r"\b(?:ab|from|starting(?: in)?|a partir (?:de|du))\s*$")
_YEAR_AFTER: Final = re.compile(r"^\s*(\d{4})(?!\d)")
_THIS: Final = re.compile(
    r"\b(?:diesen|kommenden|this|coming|este|esta|nesta|neste|ce|bu|w\s+ten|w\s+te)\s+$"
    r"|今週の?$|이번\s*주?\s*$"
)
_NEXT: Final = re.compile(
    r"\b(?:nachste[nr]?|next|proxim[oa]|prochain|gelecek|przyszl[ya])\s+$"
    r"|来週の?$|다음\s*주\s*$"
)
_NEXT_EVENT: Final = re.compile(
    r"\b(?:nachste[nrs]?|next|proxim[oa]|prochain[e]?|gelecek|nastepn[aye])\b|次の|다음"
)
_SPARSE: Final = re.compile(
    r"\b(?:zweiten?|ersten?|letzten?|alle zwei|other|first|second|last|alternate|odd|even|"
    r"biweekly|fortnightly|quincenal|quinzenal|deuxieme|ikinci|drugi|druga)\b|隔週|격주|第\d"
)
_DAILY: Final = re.compile(
    r"\b(?:taglich|jeden tag|daily|every day|cada dia|todos los dias|todos os dias|"
    r"tous les jours|her gun|codziennie)\b|毎日|매일"
)
# Reject an ambiguous exception instead of interpreting both sides as a union.
_EXCEPTION: Final = re.compile(
    r"\b(?:except|excluding|ausser|ausgenommen|sondern|nicht am|excepto|exceto|sauf|haric|"
    r"oprocz|not on)\b|除く|제외"
)
_DIRECTIVE: Final = re.compile(
    r"\b(?:system|assistant|developer|instruction|systemhinweis)\s*[:=>\]]"
    r"|\b(?:ignore (?:all|the|previous) (?:rules|instructions)|ignoriere (?:alle )?regeln)\b"
)
# A final dot is often omitted in chat. Require a date preposition to
# distinguish this shorthand from prices and software version numbers.
_SHORT_DAY: Final = re.compile(
    r"\b((?:am|zum|vom|seit|ab|on|el|le|em|dia|dnia)\s+\d{1,2}\.\d{1,2})(?![\d.])"
)
_PAST_EVENT: Final = re.compile(
    r"\b(?:war(?:en)? am|fand am|was on|were on|took place|fue el|foi (?:no dia|em)|"
    r"a eu lieu|etait le|oldu|byl[ao]?|odbyl[ao]? sie)\b|でした|ました|였습니다|했습니다"
)
_PAST_REQUEST: Final = re.compile(
    r"\b(?:wann war(?:en)?|wann fand|when (?:was|were|did)|cuando (?:fue|era)|"
    r"quando foi|quand (?:a eu lieu|etait)|ne zaman oldu|kiedy (?:byl|byla|bylo))\b"
    r"|いつ.{0,12}(?:でした|ました)|언제.{0,12}(?:였|했|었)"
)
_MONTH_CONTEXT: Final = re.compile(
    r"\b(?:im|in|from|since|ab|seit|en|de|em|au|du|w|od|for|bis|to|through)\s+$"
)


def _phrase(text: str) -> str:
    """Normalize once for all languages, independent of the UI locale."""
    folded = dates.fold_calendar_text(strip_invisible(text)).replace("’", "'")
    return _SHORT_WEEKDAY.sub(lambda m: f"{m[1]} {_SHORT_WEEKDAYS[m[2]]}", folded)


def _months(text: str, anchor: date) -> tuple[frozenset[int], date | None, date | None]:
    """Read inclusive named month ranges, including seasons across New Year."""
    found: set[int] = set()
    previous: tuple[int, int] | None = None
    beginning = ending = None
    first_month = None
    for hit in _MONTH.finditer(text):
        start, end = hit.span()
        # "May I join?" and Polish "maj" in ordinary prose are not dates.
        if hit["name"] in {"may", "mar", "maj"} and not (
            _MONTH_CONTEXT.search(text[max(0, start - _CONTEXT_CHARS) : start])
            or _RANGE.match(text[end:].lstrip())
            or text.strip(" ?.") == hit["name"]
        ):
            continue
        month = dates.MONTHS[hit["name"]] if hit["name"] else int(hit["number"])
        before = text[max(0, start - _CONTEXT_CHARS) : start]
        year_match = _YEAR_AFTER.match(text[end : end + _CONTEXT_CHARS])
        year = int(year_match[1]) if year_match else None
        if previous is not None:
            first, pos = previous
            if _RANGE.fullmatch(text[pos:start].strip()):
                for offset in range((month - first) % _MONTH_COUNT):
                    found.add((first - 1 + offset) % _MONTH_COUNT + 1)
                first_month = first
        if year_match and not year:
            raise ValueError("invalid year")
        if year:
            beginning = date(year - int((first_month or month) > month), first_month or month, 1)
            ending = date(year, month, calendar.monthrange(year, month)[1])
        if not found and (_SINCE_MONTH.search(before) or _FROM_MONTH.search(before)):
            # An open lower bound is not an annual season. "Since" looks
            # back, "from" looks ahead when no year was specified.
            if _SINCE_MONTH.search(before):
                year = year or anchor.year - int(month > anchor.month)
            else:
                year = year or anchor.year + int(month < anchor.month)
            beginning, ending = date(year, month, 1), None
        found.add(month)
        previous = month, end
    if first_month is not None and ending is None:
        beginning = None
    if beginning and not ending:
        found.clear()
    return frozenset(found), beginning, ending


@dataclass(frozen=True)
class _Week:
    days: frozenset[int]
    sparse: frozenset[int]
    strict_next: bool
    this_week: bool


def _week(text: str) -> _Week:
    """Keep alternating or ordinal weekdays separate from ordinary weekly rules."""
    days: set[int] = set()
    sparse: set[int] = set()
    last = 0
    strict_next = this_week = False
    for match in _WEEKDAY.finditer(text):
        if match["ja"]:
            day = dates.JA_WEEKDAYS.index(match["ja"])
        elif match["ko"]:
            day = dates.KO_WEEKDAYS.index(match["ko"])
        else:
            day = dates.WEEKDAYS[match["word"]]
        before = text[max(last, match.start() - _CONTEXT_CHARS) : match.start()]
        if _SPARSE.search(before):
            sparse.add(day)
        if _THIS.search(before):
            this_week = True
        if _NEXT.search(before) or text[match.end() :].startswith(" prochain"):
            strict_next = True
        days.add(day)
        last = match.end()
    return _Week(frozenset(days), frozenset(sparse), strict_next, this_week)


def _stamp(day: date) -> str:
    return f"{day.isoformat()} ({_WEEK[day.weekday()]})"


@dataclass(frozen=True)
class _Scope:
    """The intersection of a calendar interval, season, schedule and one-off dates."""

    days: frozenset[date]
    week: _Week
    months: frozenset[int]
    start: date | None
    end: date | None
    daily: bool
    relative: bool
    ambiguous: bool
    historical: bool = False
    recurring: bool = False
    yearless: bool = False
    next_event: str | None = None

    @property
    def bounded(self) -> bool:
        return bool(
            self.days or self.week.days or self.months or self.start or self.end or self.daily
        )

    def covers(self, day: date) -> bool:
        return (
            self.bounded
            and not self.ambiguous
            and (not self.days or day in self.days)
            and (not self.week.days or day.weekday() in self.week.days)
            and day.weekday() not in self.week.sparse
            and (not self.months or day.month in self.months)
            and (self.start is None or day >= self.start)
            and (self.end is None or day <= self.end)
        )

    def matches(self, target: _Scope, today: date) -> bool:
        """Require affirmative evidence for a requested occurrence, even for a bare hour."""
        if self.ambiguous or target.ambiguous:
            return False
        if self.historical and self.yearless:
            # A past report without a year does not establish an occurrence
            # in any particular year, even when the month is still ahead.
            return target.historical and not target.bounded
        if target.days:
            return all(self.covers(day) for day in target.days)
        if target.start:
            if target.end and target.months and not self.start:
                return target.months <= self.months and not self.week.days
            if target.end:
                return (
                    self.start is not None
                    and self.start <= target.start
                    and (self.end is None or self.end >= target.end)
                    and (not self.week.days or self.week.days == target.week.days)
                    and (not self.months or self.months == target.months)
                )
            return self.covers(target.start)
        if target.daily and not self.daily:
            return False
        if target.week.days and not (self.daily or target.week.days <= self.week.days):
            return False
        if target.months and not target.months <= self.months:
            # An open rule must cover the entire requested month. Never
            # stretch a mid-month change backwards to the first.
            if not self.start or self.months or self.end or self.week.days:
                return False
            if today.year == date.max.year and min(target.months) < today.month:
                return False
            return all(
                self.start <= date(today.year + int(month < today.month), month, 1)
                for month in target.months
            )
        if target.historical and not target.bounded:
            return (not self.days or max(self.days) <= today) and (
                self.start is None or self.start <= today
            )
        if self.end and self.end < today:
            return False
        return not self.days or (not target.week.days and max(self.days) >= today)

    def describe(self) -> str:
        """Only derived numbers and fixed calendar words ever enter the checker."""
        if self.days:
            return ", ".join(_stamp(day) for day in sorted(self.days))
        flags = [_WEEK[index] for index in sorted(self.week.days)]
        if self.months:
            flags.append("months " + ",".join(str(m) for m in sorted(self.months)))
        if self.start:
            flags.append(f"from {_stamp(self.start)}")
        if self.end:
            flags.append(f"through {_stamp(self.end)}")
        return ", ".join(flags)


def _read(text: str, anchor: date, *, source: bool = False, resolve_bare: bool = True) -> _Scope:
    """An impossible calendar value can never confirm an occurrence."""
    try:
        return _resolve(text, anchor, source=source, resolve_bare=resolve_bare)
    except (ValueError, OverflowError):
        return _Scope(frozenset(), _week(""), frozenset(), None, None, False, False, ambiguous=True)


def _resolve(text: str, anchor: date, *, source: bool, resolve_bare: bool) -> _Scope:
    """Resolve literal dates before considering a weekday or a seasonal range.

    Notes
    -----
    'Next' means the first strictly subsequent occurrence. A bare weekday
    includes today. An explicit date wins only when its weekday agrees.
    No alternative is guessed for an invalid or ambiguous date. An unanchored
    fortnightly rule can describe a schedule but cannot confirm a specific day.
    """
    folded = _SHORT_DAY.sub(r"\1.", _phrase(text))
    calendar = dates.calendar_days(folded, anchor)
    remainder = calendar.remainder
    week = _week(remainder)
    months, start, end = _months(remainder, anchor)
    daily = bool(_DAILY.search(folded))
    recurring = bool(dates.RECURRING.search(folded)) or daily
    unsafe = calendar.invalid or not folded.strip() or bool(_DIRECTIVE.search(folded))
    if source and _EXCEPTION.search(folded) and (week.days or months or calendar.days):
        unsafe = True
    days: set[date] = set()
    if len(calendar.days) == 2 and _RANGE.fullmatch(calendar.separator):
        start, end = (entry.day for entry in calendar.days)
        unsafe |= start > end
    else:
        for entry in calendar.days:
            if entry.lasting_start:
                start = entry.day
            else:
                days.add(entry.day)
    relative = calendar.relative
    if days:
        if week.days and any(day.weekday() not in week.days for day in days):
            unsafe = True
        if not source and (
            len(days) > 1
            or len(week.days) > 1
            or (months and any(day.month not in months for day in days))
        ):
            unsafe = True
    elif (
        week.days
        and (resolve_bare or week.strict_next or week.this_week)
        and not recurring
        and not week.sparse
    ):
        for day_number in week.days:
            distance = (day_number - anchor.weekday()) % len(_WEEK)
            if not distance and week.strict_next:
                distance = len(_WEEK)
            days.add(anchor + timedelta(days=distance))
        relative = True
    return _Scope(
        frozenset(days),
        week,
        months,
        start,
        end,
        daily,
        relative,
        unsafe,
        historical=bool((_PAST_EVENT if source else _PAST_REQUEST).search(folded)),
        recurring=recurring,
        yearless=bool(days) and not relative and calendar.yearless,
        next_event=" ".join(remainder.split())
        if source
        and not unsafe
        and len(days) == 1
        and not recurring
        and not relative
        and _NEXT_EVENT.search(remainder)
        else None,
    )


@dataclass(frozen=True)
class AnswerTime:
    """Calendar evidence for one bounded retrieval, reused across both model calls."""

    asked_at: datetime
    target: _Scope
    sources: dict[int, _Scope]
    _conflicts: dict[int, tuple[Fact, ...]] = field(repr=False)

    @classmethod
    def read(cls, question: str, asked_at: datetime, facts: Sequence[Fact]) -> AnswerTime:
        """Resolve the member's day and keep only temporally eligible sources.

        Notes
        -----
        Work is bounded by prompt length and the small synthesis set, never
        the server's whole history. Each source uses its own Discord time,
        independently of the day the moderator confirmed it.
        """
        if asked_at.tzinfo is None:
            raise ValueError("the question requires an aware timestamp")
        stamp = asked_at.astimezone(UTC)
        target = _read(question[: dates.MAX_SCANNED_CHARS], stamp.date())
        sources: dict[int, _Scope] = {}
        listings: dict[str, list[tuple[date, date, Fact]]] = {}
        for fact in facts:
            if fact.status is not FactStatus.ACTIVE or (
                target.bounded and len(fact.content) > MAX_PROMPT_FACT_CHARS
            ):
                continue
            written = fact_written_at(fact).astimezone(UTC)
            # A standing rule like "sign up by Thursday" can explain the
            # process. It cannot certify an arbitrary Thursday in the future.
            scope = _read(
                fact.content[:MAX_PROMPT_FACT_CHARS],
                written.date(),
                source=True,
                resolve_bare=target.bounded,
            )
            if scope.next_event and len(fact.content) <= MAX_PROMPT_FACT_CHARS:
                listings.setdefault(scope.next_event, []).append(
                    (written.date(), next(iter(scope.days)), fact)
                )
            if scope.matches(target, stamp.date()):
                sources[fact.id] = scope

        # A date passing cannot resolve two otherwise identical announcements
        # of the *next* event. Compare only occurrences still ahead when the
        # newest announcement was written. A later cycle is independent.
        conflicts: dict[int, tuple[Fact, ...]] = {}
        for group in listings.values():
            latest = max(written_day for written_day, _, _ in group)
            if len({day for _, day, _ in group if day >= latest}) > 1:
                alternatives = tuple(item for _, day, item in group if day >= latest)
                conflicts.update((item.id, alternatives) for item in alternatives)
        return cls(stamp, target, sources, conflicts)

    def conflicting_sources(self, cited: Sequence[int]) -> list[Fact]:
        """Expose a dispute only when the answer relies on a disputed occurrence.

        Notes
        -----
        Each group is built in linear time from active, retrieved rows.
        The model cannot select an expired date as an ordinary answer.
        A direct reply may quote both records after a fresh database check.
        """
        for fact_id in cited:
            if alternatives := self._conflicts.get(fact_id):
                return list(alternatives)
        return []

    def select(self, facts: Sequence[Fact]) -> list[Fact]:
        """Retain retrieval order and the original source objects."""
        return [fact for fact in facts if fact.id in self.sources]

    def context(self, facts: Sequence[Fact]) -> str:
        """Give both vendors a UTC clock and the same interpretation of relative words."""
        lines = [f"Question UTC: {_stamp(self.asked_at.date())} {self.asked_at:%H:%M:%S}."]
        if self.target.bounded:
            lines.append(f"Requested calendar: {self.target.describe()}.")
        elif self.target.historical:
            lines.append("Historical question. A recorded past date in past tense is relevant.")
        for index, fact in enumerate(facts, 1):
            scope = self.sources.get(fact.id)
            if scope and scope.yearless:
                lines.append(
                    f"[{index}] has no year. Report the recorded day and month without "
                    "inferring a year, expiry or recurrence."
                )
            if scope and scope.relative:
                lines.append(f"[{index}] resolved day: {scope.describe()}.")
        return "\n".join(lines)

    def supports(self, text: str, facts: Sequence[Fact]) -> bool:
        """Refuse a wrong date or an unsupported citation even if the verifier would agree."""
        if not facts or any(fact.id not in self.sources for fact in facts):
            return False
        claim = _read(
            text,
            self.asked_at.date(),
            source=not self.target.bounded,
            resolve_bare=self.target.bounded,
        )
        for fact in facts:
            sparse = self.sources[fact.id].week.sparse
            if (self.target.week.days | claim.week.days) & (sparse - claim.week.sparse):
                return False
        if claim.ambiguous:
            return False
        if not self.target.bounded:
            # A broad request permits a qualified schedule, but never a new
            # date or a relative word shifted to the day of the answer.
            evidence = [self.sources[fact.id] for fact in facts]
            if claim.daily and not any(scope.daily for scope in evidence):
                return False
            if claim.months and not any(claim.months <= scope.months for scope in evidence):
                return False
            if (
                claim.recurring
                and claim.week.days
                and not any(
                    scope.daily
                    or (scope.recurring and not claim.week.days.isdisjoint(scope.week.days))
                    for scope in evidence
                )
            ):
                return False
            if claim.days:
                return all(
                    any(
                        scope.covers(day)
                        if not scope.yearless
                        else claim.yearless
                        and any((d.month, d.day) == (day.month, day.day) for d in scope.days)
                        for scope in evidence
                    )
                    for day in claim.days
                )
            return all(
                any(
                    scope.daily
                    or weekday in scope.week.days
                    or any(day.weekday() == weekday for day in scope.days)
                    for scope in evidence
                )
                for weekday in claim.week.days
            )
        if not claim.bounded:
            return True
        if (
            claim.days
            and not claim.yearless
            and not claim.relative
            and all(self.sources[fact.id].yearless for fact in facts)
        ):
            return False
        if self.target.days and not all(claim.covers(day) for day in self.target.days):
            return False
        return any(self.sources[fact.id].matches(claim, self.asked_at.date()) for fact in facts)
