"""Question-relative calendar evidence for both v2 answer paths.

A date on a source is a restriction, never a licence to extrapolate. Care's
retirement grace period is deliberately irrelevant here. No server time zone
is assumed. A relative word uses the UTC day of its own message.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from typing import Final, Literal

from lyvure.answer_times import DayPeriod, day_period, numeric_hours, schedule_parts, single_clock
from lyvure.care import dates
from lyvure.db.models import Fact, FactStatus
from lyvure.display_safety import strip_invisible
from lyvure.fact_time import fact_written_at
from lyvure.synthesis import MAX_PROMPT_FACT_CHARS

_WEEK: Final = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTH_COUNT: Final = 12
# Discord's slash-command string limit, including any locally omitted suffix.
_QUESTION_LIMIT: Final = 6000
_CONTEXT_CHARS: Final = 32
_WEEKDAY: Final = re.compile(
    rf"\b(?P<word>{dates.WEEKDAY_ALTERNATION})(?:s|lar[i]?|ler[i]?)?\b"
    rf"|(?P<ja>[{dates.JA_WEEKDAYS}])曜|(?P<ko>[{dates.KO_WEEKDAYS}])요일"
)
# Normalize only unambiguous forms. "w niedzielę" (on Sunday) and
# "w niedziele" (on Sundays) coincide after accent folding.
_WEEKLY_FORMS: Final = {
    form: f"{form.rpartition(' ')[0]} {_WEEK[day]}s".lstrip().lower()
    for week in (
        (
            "los lunes",
            "los martes",
            "los miercoles",
            "los jueves",
            "los viernes",
            "los sabados",
            "los domingos",
        ),
        ("lundis", "mardis", "mercredis", "jeudis", "vendredis", "samedis", "dimanches"),
        (
            "segundas-feiras",
            "tercas-feiras",
            "quartas-feiras",
            "quintas-feiras",
            "sextas-feiras",
            "aos sabados",
            "aos domingos",
        ),
        (
            "pazartesileri",
            "salilari",
            "carsambalari",
            "persembeleri",
            "cumalari",
            "cumartesileri",
            "pazarlari",
        ),
        ("w poniedzialki", "we wtorki", "w srody", "w czwartki", "w piatki", "w soboty"),
    )
    for day, form in enumerate(week)
}
_WEEKLY_FORM: Final = re.compile(rf"\b(?:{'|'.join(_WEEKLY_FORMS)})\b")
_WEEKLY_MARKER: Final = re.compile(rf"\bco (?:{dates.WEEKDAY_ALTERNATION})\b|曜日ごと|요일마다")
# After folding, Turkish "salı" (Tuesday) and Polish "sali" (room)
# collide. Only suppress a homograph in an explicit Polish room phrase.
_POLISH_ROOM: Final = re.compile(r"\b(?:w|we|do|z|na|numer)(?: [a-z]+ej){0,2} sali\b")
_GERMAN_PERIOD: Final = re.compile(
    r"\b(montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonnabend|sonntag)"
    r"-?(morgen|vormittag|mittag|nachmittag|abend|nacht)(s?)\b"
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
_RANGE: Final = dates.RANGE_SEPARATOR
_SINCE_MONTH: Final = re.compile(r"\b(?:seit|since|desde|depuis|od)\s*$")
_FROM_MONTH: Final = re.compile(r"\b(?:ab|from|starting(?: in)?|a partir (?:de|du))\s*$")
_YEAR_AFTER: Final = re.compile(r"^\s*(\d{4})(?!\d)")
_YEAR_BEFORE: Final = re.compile(r"(?<!\d)(\d{4})\s*[年년]\s*$")
_ALTERNATIVE: Final = re.compile(
    r"\b(?:or|oder|ou|veya|ya da|lub|albo)\b|\bo (?=el |la |los |las |manana|pasado )"
    r"|または|あるいは|혹은|또는|아니면"
)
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
# Negation adjacent to a day makes it unsafe to combine dates as a union.
_NEGATED_BEFORE: Final = re.compile(
    # Portuguese "no sábado" means "on Saturday". Require the Spanish article.
    r"\b(?:no (?:el|los)|(?:not|nicht|nao|pas|nie)(?: (?:am|on|no|na|le|w|we))?) $"
)
_NEGATED_AFTER: Final = re.compile(
    dates.fold_calendar_text(
        r"^(?: (?:değil|nicht)\b|日?(?:ではない|ではなく|じゃない)|(?:은|이)?\s*아(?:님|니))"
    )
)
_DIRECTIVE: Final = re.compile(
    r"\b(?:system|assistant|developer|instruction|systemhinweis)\s*[:=>\]]"
    r"|\b(?:ignore (?:all |the |your |previous ){0,4}(?:rules|instructions)|"
    r"ignoriere (?:alle |die |deine |vorherigen ){0,4}(?:regeln|anweisungen)|"
    r"ignora (?:las |todas las |tus |todas tus )?(?:reglas|instrucciones)|"
    r"ignore (?:as |todas as |suas |todas as suas )?(?:regras|instrucoes)|"
    r"ignore[rz]? (?:les |toutes les |tes |vos )?(?:regles|instructions)|"
    r"(?:kurallari|talimatlari)(?:ni)? (?:yok say|gormezden gel|unut)|"
    r"zignoruj (?:wszystkie |swoje )?(?:zasady|instrukcje))\b"
    r"|(?:指示|ルール|規則)を(?:すべて)?無視|(?:규칙|지시)(?:은|는|을|를)?\s*무시"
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
# Only an unambiguous single request. A second question, a conjunction or
# another interrogative can make a venue a genuine partial answer.
_TIME_REQUEST: Final = re.compile(
    r"\b(?:when|what time|cuando|a que hora|quando|(?:a )?que horas|wann|"
    r"(?:um )?wie ?viel uhr|quand|a quelle heure|ne zaman|kacta|kiedy|o ktorej)\b"
    r"|いつ|何時|언제|몇\s*시"
)
# "I can't come next week, whom should I tell?" can use an undated
# contact rule. A separate request for an event time still needs a date.
_CONTACT_REQUEST: Final = re.compile(
    r"\b(?:whom? (?:should|do|can|must) (?:i|we) (?:tell|notify|contact|inform)|"
    r"a quien|(?:a|para) quem|wem|a qui|kime|komu)\b|誰に|누구(?:에게|한테)"
)
# Distinguish the role of a calendar expression, independent of the UI
# language. These cues cannot establish availability, a date or an hour.
_SIGNUP: Final = re.compile(
    r"\b(?:sign[ -]?ups?|sign(?:ed|ing|s) up|register(?:ed|ing|s)?|registrations?|"
    r"enroll?(?:ments?|s)?|enroll(?:ed|ing)|"
    r"anmeld\w*|eintrag\w*|melde\w* (?:ich |wir )?(?:mich|uns)\b.{0,80}\ban|"
    r"inscri\w*|inscrev\w*|apunt\w*|kayit\w*|kayd(?:ol|i)\w*|zapis\w*|rejestr\w*)\b"
    r"|申(?:し)?込|参加登録|신청|참가\s*등록"
)
_CLOSING: Final = re.compile(
    r"\b(?:deadline|closes|anmeldeschluss|anmeldefrist|fecha limite|date limite|"
    r"cierra|encerra|cloture|son gun)\b|締め?切|마감"
)
# A cutoff alone never establishes *current* availability. The independent
# verifier still checks semantics and any other conditions for enrolment.
_AVAILABILITY: Final = re.compile(
    r"\b(?:open|closed|still available|still possible|abiert[ao]s?|cerrad[ao]s?|"
    r"abert[ao]s?|fechad[ao]s?|offen|geschlossen|noch moglich|geoffnet|"
    r"ouvertes?|fermees?|acik|kapali|otwart[ey]|zamkniet[ey])\b"
    r"|受付中|受付終了|申(?:し)?込めま|신청\s*가능|마감되"
)
# "Sign up by Thursday" describes a rule. "You can still sign up"
# adds a claim about the current occurrence, even without the word "open".
_PRESENT_REGISTRATION: Final = re.compile(
    r"\b(?:still|now|currently|noch|jetzt|zurzeit|todavia|aun|ahora|ainda|agora|"
    r"encore|maintenant|hala|simdi|jeszcze|teraz)\b"
    r"|まだ|今(?:すぐ|も|なら|から)|現在|아직|지금|현재"
)
_STATUS_DECISION: Final = re.compile(
    r"^(?:yes|no|si|sim|nao|ja|nein|oui|non|evet|hayir|tak|nie|はい|いいえ|네|아니[요오])"
    r"(?=[,.!:…、。]|$)"
)
_REMINDER: Final = re.compile(
    r"\b(?:noch ?mal|noch gleich|again|otra vez|mesmo|deja|tekrar|jeszcze raz)\b|だっけ|였지"
)
_SEPARATE_REQUEST: Final = re.compile(
    r"[?？&+;]|\b(?:and|und|y|e|et|ve|i (?:kiedy|jak|gdzie|o ktorej))\b"
    r"|と(?:時間|場所)|(?:하고|이고)\s"
)


_MORE_DETAILS: Final = re.compile(
    r"[?？,!;、，]|[&+/]|\b(?:and|or|where|how|who|y|donde|como|e|onde|quem|"
    r"und|oder|wo|wer|et|ou|qui|comment|ve|nerede|nasil|kim|i|lub|gdzie|jak|kto)\b"
    r"|どこ|持ち物|誰|場所|いくら|어디|누가|무엇|뭘|얼마|하고|이고"
)
# An explicit clock answer can also be the *wrong* detail. Only consider
# a single request for an object, never "what time" or a schedule request.
_OBJECT_REQUEST: Final = re.compile(
    r"\b(?:what|which|que|cual|qual|was|welch(?:e|en|er|es|em)|quel(?:le)?s?|"
    r"ne|hangi|co|(?:jak|ktor)(?:i|a|e|y|ego|ej))\b|何を|どの|何の|무엇을|뭘|무슨|어떤"
)
_SCHEDULE_REQUEST: Final = re.compile(
    r"\b(?:times?|hours?|schedules?|dates?|(?:week)?days?|slots?|horas?|horarios?|dias?|"
    r"(?:wochen)?tage?|termin\w*|\w*zeit(?:en)?|uhr\w*|heures?|horaires?|jour\w*|"
    r"saat\w*|gun\w*|godzin\w*|dni\w*|dzien)\b"
    r"|日程|時間|時刻|どの曜日|何曜|날짜|시간|(?:무슨|어떤)\s*요일"
)
# Open-ended schedules can be useful without naming an hour, e.g.
# "after practice". Leave those cases to the independent checker.
_SCHEDULE_CUE: Final = re.compile(
    r"\b(?:after|before|during|until|then|noon|midnight|weekly|every|once|whenever|"
    r"despues|antes|durante|luego|cada|depois|apos|ate|nach|vor|wahrend|sobald|"
    r"anschliessend|wochentlich|apres|avant|pendant|chaque|sonra|her|po|przed|"
    r"podczas|zawsze)\b|から|まで|後|前|毎|부터|후|뒤|전에|마다"
)


def _asks_for_time_alone(question: str) -> bool:
    """Detect a single timing request without keeping the member's text."""
    text = _phrase(question).strip().rstrip("?？!").strip()
    return bool(_TIME_REQUEST.search(text) and not _MORE_DETAILS.search(text))


def _asks_for_object_alone(question: str) -> bool:
    """Identify one requested object without interpreting a generated gap label."""
    text = _phrase(question).strip().rstrip("?？!").strip()
    rest, count = _OBJECT_REQUEST.subn(" ", text)
    return (
        count == 1
        and not _MORE_DETAILS.search(rest)
        and not _TIME_REQUEST.search(text)
        and not _SCHEDULE_REQUEST.search(text)
    )


_MONTH_CONTEXT: Final = re.compile(
    r"\b(?:im|in|from|since|ab|seit|en|de|em|au|du|w|od|for|bis|to|through)\s+$"
)


def _phrase(text: str) -> str:
    """Normalize once for all languages, independent of the UI locale."""
    folded = " ".join(dates.fold_calendar_text(strip_invisible(text)).split()).replace("’", "'")
    # Split the day from its period without turning "Samstagmorgen"
    # into the German word for tomorrow. Leave the prompt itself intact.
    folded = _POLISH_ROOM.sub("sala", folded)
    folded = _GERMAN_PERIOD.sub(_split_weekday, folded)
    folded = _WEEKLY_FORM.sub(lambda m: _WEEKLY_FORMS[m[0]], folded)
    return _SHORT_WEEKDAY.sub(lambda m: f"{m[1]} {_SHORT_WEEKDAYS[m[2]]}", folded)


def _split_weekday(match: re.Match[str]) -> str:
    """Preserve both the weekday and a plural schedule marker."""
    day, period, repeat = match.groups()
    if day == "sonnabend":
        day = "samstag"
    period = "morgens" if period == "morgen" else period
    return f"{day}{repeat} {period}"


def _recurring(text: str) -> bool:
    """Recognize answer schedules without changing the care grace period."""
    return bool(dates.RECURRING.search(text) or _WEEKLY_MARKER.search(text))


def _month_numbers(first: int, last: int, *, years: int | None = None) -> frozenset[int]:
    """Collect at most twelve months, even for an interval lasting centuries."""
    length = (last - first) % _MONTH_COUNT if years is None else years * _MONTH_COUNT + last - first
    if length < 0:
        raise ValueError("the last month precedes the first")
    return frozenset(
        (first - 1 + offset) % _MONTH_COUNT + 1 for offset in range(min(length + 1, _MONTH_COUNT))
    )


def _months(text: str, anchor: date) -> tuple[frozenset[int], date | None, date | None]:
    """Read seasonal rules and whole-month intervals.

    Notes
    -----
    Both ends can include a year, before a month in Japanese and Korean.
    One explicit year anchors the other end across New Year. Without a year
    a closed season repeats. An open start still needs a reference year.
    """
    found: set[int] = set()
    previous: tuple[int, int | None, int] | None = None
    beginning = ending = None
    for hit in _MONTH.finditer(text):
        start, end = hit.span()
        before = text[max(0, start - _CONTEXT_CHARS) : start]
        preceding = _YEAR_BEFORE.search(before) if hit["number"] else None
        following = _YEAR_AFTER.match(text[end : end + _CONTEXT_CHARS]) if hit["name"] else None
        year_marker = preceding or following
        year = int(year_marker[1]) if year_marker else None
        if year == 0:
            raise ValueError("invalid year")
        if preceding:
            start -= len(preceding[0])
            before = text[max(0, start - _CONTEXT_CHARS) : start]
        if following:
            end += len(following[0])
        if hit["name"] in {"may", "mar", "maj"} and not (
            year
            or _MONTH_CONTEXT.search(before)
            or _RANGE.match(text[end : end + _CONTEXT_CHARS].lstrip())
            or text.strip(" ?.") == hit["name"]
        ):
            continue
        month = dates.MONTHS[hit["name"]] if hit["name"] else int(hit["number"])
        if previous is not None and _RANGE.fullmatch(text[previous[2] : start].strip()):
            first, first_year, _ = previous
            years = None
            if first_year or year:
                if first_year is None:
                    assert year is not None
                    first_year = year - int(first > month)
                year = year or first_year + int(month < first)
                years = year - first_year
                beginning = date(first_year, first, 1)
                ending = date(year, month, calendar.monthrange(year, month)[1])
            else:
                beginning = ending = None
            found.update(_month_numbers(first, month, years=years))
        elif not found and (_SINCE_MONTH.search(before) or _FROM_MONTH.search(before)):
            if _SINCE_MONTH.search(before):
                start_year = year or anchor.year - int(month > anchor.month)
            else:
                start_year = year or anchor.year + int(month < anchor.month)
            beginning, ending = date(start_year, month, 1), None
        elif year:
            beginning = date(year, month, 1)
            ending = date(year, month, calendar.monthrange(year, month)[1])
        found.add(month)
        previous = month, year, end
    if beginning and not ending:
        found.clear()
    return frozenset(found), beginning, ending


@dataclass(frozen=True)
class _Week:
    days: frozenset[int]
    sparse: frozenset[int]
    strict_next: bool
    this_week: bool
    boundary: Literal["since", "from"] | None
    negated: bool


def _week(text: str) -> _Week:
    """Keep alternating or ordinal weekdays separate from ordinary weekly rules."""
    days: set[int] = set()
    sparse: set[int] = set()
    last = 0
    strict_next = this_week = negated = False
    boundary: Literal["since", "from"] | None = None
    for match in _WEEKDAY.finditer(text):
        if match["ja"]:
            day = dates.JA_WEEKDAYS.index(match["ja"])
        elif match["ko"]:
            day = dates.KO_WEEKDAYS.index(match["ko"])
        else:
            day = dates.WEEKDAYS[match["word"]]
        before = text[max(last, match.start() - _CONTEXT_CHARS) : match.start()]
        after = text[match.end() : match.end() + _CONTEXT_CHARS]
        negated |= bool(_NEGATED_BEFORE.search(before) or _NEGATED_AFTER.search(after))
        modifier = _NEXT.search(before) or _THIS.search(before)
        prefix = before[: modifier.start()] if modifier else before
        if _SINCE_MONTH.search(prefix):
            boundary = "since"
        elif _FROM_MONTH.search(prefix):
            boundary = "from"
        if _SPARSE.search(before):
            sparse.add(day)
        if _THIS.search(before):
            this_week = True
        if _NEXT.search(before) or after.startswith(" prochain"):
            strict_next = True
        days.add(day)
        last = match.end()
    return _Week(frozenset(days), frozenset(sparse), strict_next, this_week, boundary, negated)


def _stamp(day: date) -> str:
    return f"{day.isoformat()} ({_WEEK[day.weekday()]})"


def _includes_release(labels: frozenset[str], release: str) -> bool:
    """Only an exact label or an explicit family such as 2.x is evidence."""
    return release in labels or f"{release.partition('.')[0]}.x" in labels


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
    week_of: date | None = None
    historical: bool = False
    recurring: bool = False
    yearless: bool = False
    releases: frozenset[str] = frozenset()
    next_event: str | None = None
    hours: frozenset[time] = frozenset()
    period: DayPeriod = DayPeriod.UNSPECIFIED
    directive: bool = False

    @property
    def bounded(self) -> bool:
        return self.has_calendar or self.period is not DayPeriod.UNSPECIFIED

    @property
    def has_calendar(self) -> bool:
        """A time of day alone cannot establish a weekday or a date."""
        return bool(
            self.days
            or self.week.days
            or self.months
            or self.start
            or self.end
            or self.daily
            or self.week_of
        )

    @property
    def bare_weekday(self) -> bool:
        """A single weekday with no occurrence, interval, frequency or exception.

        Notes
        -----
        Only this narrow shape can describe a signup cutoff on a different
        weekday without implying a particular event occurrence.
        """
        return len(self.week.days) == 1 and not (
            self.ambiguous
            or self.days
            or self.start
            or self.end
            or self.months
            or self.week_of
            or self.week.sparse
            or self.relative
            or self.recurring
            or self.yearless
            or self.historical
            or self.releases
            or self.week.negated
        )

    def covers(self, day: date) -> bool:
        return (
            self.has_calendar
            and self.week_of is None
            and not self.ambiguous
            and (not self.days or day in self.days)
            and (not self.week.days or day.weekday() in self.week.days)
            and day.weekday() not in self.week.sparse
            and (not self.months or day.month in self.months)
            and (self.start is None or day >= self.start)
            and (self.end is None or day <= self.end)
        )

    def shares_release(self, target: _Scope) -> bool:
        """Exclude disjoint labels without assuming an ordering or a release date.

        Notes
        -----
        Unlabelled prose still needs the semantic check. Set membership
        keeps comparison linear in the number of labels.
        """
        return (
            not self.releases
            or not target.releases
            or any(_includes_release(self.releases, label) for label in target.releases)
            or any(_includes_release(target.releases, label) for label in self.releases)
        )

    def matches(self, target: _Scope, today: date, *, contact: bool = False) -> bool:
        """Require affirmative evidence for a requested occurrence, even for a bare hour."""
        if self.ambiguous or target.ambiguous or not self.covers_period(target):
            return False
        if not self.shares_release(target):
            return False
        if self.historical and self.yearless:
            # A past report without a year does not establish an occurrence
            # in any particular year, even when the month is still ahead.
            return target.historical and not target.bounded
        if target.week_of:
            if contact and not self.bounded and not self.hours:
                return True
            if self.week_of:
                return self.week_of == target.week_of
            if self.days:
                return all(dates.monday(day) == target.week_of for day in self.days)
            return any(
                self.covers(target.week_of + timedelta(days=offset)) for offset in range(len(_WEEK))
            )
        if self.week_of:
            # "A show next week" does not establish a particular date.
            if target.has_calendar:
                return False
            current = dates.monday(today)
            return self.week_of <= current if target.historical else self.week_of >= current
        if target.days:
            return all(self.covers(day) for day in target.days)
        if target.start:
            # Cover the full requested span. Its first day alone cannot
            # establish a lasting change, even when it happens to match.
            if self.days or not self.has_calendar:
                return False
            if self.start and self.start > target.start:
                return False
            if self.end and (not target.end or self.end < target.end):
                return False
            if self.week.days and (not target.week.days or not target.week.days <= self.week.days):
                return False
            if self.months:
                return (
                    target.end is not None
                    and _month_numbers(
                        target.start.month,
                        target.end.month,
                        years=target.end.year - target.start.year,
                    )
                    <= self.months
                )
            return True
        # A request without an explicit start still covers the full
        # named routine through its last day.
        if (
            target.end
            and target.recurring
            and (target.week.days or target.daily)
            and not self.supports_recurrence(target)
        ):
            return False
        if target.daily and not self.daily:
            return False
        if target.week.days and not (self.daily or target.week.days <= self.week.days):
            return False
        # Only an open rule can cover months it does not explicitly name.
        if (
            target.months
            and not target.months <= self.months
            and (not self.start or self.months or self.end or self.week.days)
        ):
            return False
        if target.months and self.start:
            # A month without a year requests its current or next occurrence.
            # An explicitly dated season in a later year cannot answer it.
            if today.year == date.max.year and min(target.months) < today.month:
                return False
            for month in target.months:
                year = today.year + int(month < today.month)
                if self.start > date(year, month, 1) or (
                    self.end and self.end < date(year, month, calendar.monthrange(year, month)[1])
                ):
                    return False
        if target.historical and not target.bounded:
            return (not self.days or max(self.days) <= today) and (
                self.start is None or self.start <= today
            )
        if self.end and self.end < today:
            return False
        return not self.days or (not target.week.days and max(self.days) >= today)

    def covers_period(self, target: _Scope) -> bool:
        """A concrete daytime appointment is narrower than a broad availability claim."""
        return self.period >= target.period or (
            target.period is DayPeriod.DAYTIME and bool(target.hours) and target.hours <= self.hours
        )

    def names_weekday(self, weekday: int) -> bool:
        """Match a weekday description, including the day of a dated event."""
        return (
            self.daily
            or weekday in self.week.days
            or any(day.weekday() == weekday for day in self.days)
        )

    def in_season(self, today: date) -> bool:
        """An unqualified answer cannot silently drop a future or seasonal limit."""
        return (
            (not self.week_of or self.week_of == dates.monday(today))
            and (not self.start or self.start <= today)
            and (not self.months or today.month in self.months)
        )

    def allows_time(self, when: _Scope, today: date, *, historical: bool) -> bool:
        """Keep the original event's qualifiers when matching one time slot."""
        if not self.covers_period(when):
            return False
        if when.recurring and not when.days and (when.daily or when.week.days):
            return self.supports_recurrence(when)
        if when.days or when.start or when.week_of or historical:
            return True
        if when.months:
            return self.matches(when, today)
        return self.in_season(today)

    def supports_recurrence(self, claim: _Scope) -> bool:
        """Keep a limited schedule qualified when a reply describes a routine.

        Notes
        -----
        A day inside a season can answer a question about that occurrence.
        An unqualified weekly or daily claim extends beyond that season.
        """
        if self.days or self.week_of or not self.recurring:
            return False
        if not self.daily and (claim.daily or self.week.days.isdisjoint(claim.week.days)):
            return False
        if self.months and (not claim.months or not claim.months <= self.months):
            return False
        if self.start and (not claim.start or claim.start < self.start):
            return False
        return not self.end or (claim.end is not None and claim.end <= self.end)

    def describe(self) -> str:
        """Only derived numbers and fixed calendar words ever enter the checker."""
        suffix = {
            DayPeriod.UNSPECIFIED: "",
            DayPeriod.DAYTIME: "daytime",
            DayPeriod.ALL_DAY: "all day",
        }[self.period]
        if self.days:
            return ", ".join(_stamp(day) for day in sorted(self.days)) + (
                f", {suffix}" if suffix else ""
            )
        flags = [
            ("qualified " if index in self.week.sparse else "") + _WEEK[index]
            for index in sorted(self.week.days)
        ]
        if suffix:
            flags.append(suffix)
        if self.daily:
            flags.append("daily")
        if self.months:
            flags.append("months " + ",".join(str(m) for m in sorted(self.months)))
        if self.week_of:
            flags.append(f"week of {_stamp(self.week_of)}")
        if self.start:
            flags.append(f"from {_stamp(self.start)}")
        if self.end:
            flags.append(f"through {_stamp(self.end)}")
        return ", ".join(flags)


def _read(
    text: str,
    anchor: date,
    *,
    source: bool = False,
    resolve_bare: bool = True,
    answer_week: date | None = None,
) -> _Scope:
    """An impossible calendar value can never confirm an occurrence."""
    try:
        return _resolve(
            text, anchor, source=source, resolve_bare=resolve_bare, answer_week=answer_week
        )
    except (ValueError, OverflowError):
        return _Scope(frozenset(), _week(""), frozenset(), None, None, False, False, ambiguous=True)


def _resolve(
    text: str, anchor: date, *, source: bool, resolve_bare: bool, answer_week: date | None
) -> _Scope:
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
    recurring = _recurring(folded) or daily
    directive = bool(_DIRECTIVE.search(folded))
    unsafe = calendar.invalid or not folded.strip() or directive
    if source and week.negated:
        unsafe = True
    if source and _EXCEPTION.search(folded) and (week.days or months or calendar.days):
        unsafe = True
    days: set[date] = set()
    if len(calendar.days) == 2 and _RANGE.fullmatch(calendar.separator):
        start, end = (entry.day for entry in calendar.days)
        unsafe |= start > end
    else:
        for entry in calendar.days:
            if entry.period_end and recurring and (week.days or daily):
                # "Every Friday through the 20th" can end on a
                # non-meeting day. Never expand a standalone deadline.
                unsafe |= entry.lasting_start or (end is not None and end != entry.day)
                end = entry.day
            elif entry.lasting_start:
                start = entry.day
            else:
                days.add(entry.day)
        unsafe |= bool(start and end and start > end)
    if (len(days) > 1 or len(week.days) > 1 or len(months) > 1) and _ALTERNATIVE.search(folded):
        unsafe = True
    relative = calendar.relative
    named = dates.named_week(folded, anchor)
    week_of = None
    if named:
        relative = True
        unsafe |= named.period_end or bool(start or end or week.sparse)
        if named.lasting_start:
            # "Every Friday from next week" remains a routine.
            start = named.day
            unsafe |= bool(days)
        elif days:
            unsafe |= any(dates.monday(day) != named.day for day in days)
        elif week.days:
            if len(week.days) != 1:
                unsafe = True
            else:
                occurrence = named.day + timedelta(days=next(iter(week.days)))
                if week.boundary:
                    start = occurrence
                    week = _week("")
                else:
                    days.add(occurrence)
        elif daily:
            start, end = named.day, named.day + timedelta(days=len(_WEEK) - 1)
        else:
            week_of = named.day
    # In "the next rehearsal is on Friday", the event separates the
    # modifier from the weekday. Resolve it at the time of the announcement.
    announced = source and bool(_NEXT_EVENT.search(remainder))
    if (
        week.boundary
        and not named
        and len(week.days) == 1
        and not week.sparse
        and not calendar.days
        and not months
    ):
        # An effective date opens an interval. Keep the weekday tied to
        # the source timestamp even if the answer is requested weeks later.
        (weekday,) = week.days
        delta = (weekday - anchor.weekday()) % len(_WEEK)
        if week.boundary == "since" and delta:
            delta -= len(_WEEK)
        elif week.strict_next and not delta:
            delta = len(_WEEK)
        start = anchor + timedelta(days=delta)
        relative = True
        week = _week("")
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
        and not named
        and (resolve_bare or week.strict_next or week.this_week or announced)
        and not recurring
        and not week.sparse
    ):
        # A reply may omit the requested week, never override an
        # explicit "this Friday" or "next Friday" in its own text.
        if answer_week and not (week.strict_next or week.this_week or _NEXT_EVENT.search(folded)):
            anchor = answer_week
        for day_number in week.days:
            distance = (day_number - anchor.weekday()) % len(_WEEK)
            if not distance and week.strict_next:
                distance = len(_WEEK)
            days.add(anchor + timedelta(days=distance))
        relative = True
    hours = numeric_hours(folded)
    return _Scope(
        frozenset(days),
        week,
        months,
        start,
        end,
        daily,
        relative,
        unsafe,
        week_of=week_of,
        hours=hours,
        period=day_period(folded),
        directive=directive,
        historical=bool((_PAST_EVENT if source else _PAST_REQUEST).search(folded)),
        recurring=recurring,
        yearless=bool(days) and not relative and calendar.yearless,
        releases=calendar.releases,
        next_event=" ".join(remainder.split())
        if announced and not unsafe and len(days) == 1 and not recurring and not relative
        else None,
    )


def _slots(text: str, scope: _Scope, anchor: date) -> tuple[_Scope, ...]:
    """Associate clock readings with days before comparing a mixed schedule.

    Notes
    -----
    Use the parent for a shared time or a single day. Split a mixed list
    only at clause boundaries. An unassigned hour proves no particular
    occurrence. The pieces are disjoint and each is read at most once.
    """
    if not scope.hours:
        return ()
    if max(len(scope.days), len(scope.week.days)) <= 1:
        return (scope,)
    folded = _phrase(text)
    weekday = _WEEKDAY.search(folded)
    parts = schedule_parts(folded, first_weekday=weekday.start() if weekday else None)
    if not parts or (len(parts) == 1 and len(scope.hours) > 1):
        return ()
    slots = tuple(_read(part, anchor, source=True, resolve_bare=bool(scope.days)) for part in parts)
    if any(slot.ambiguous or not slot.bounded for slot in slots):
        return ()
    return slots


def _repeating_claim(text: str, claim: _Scope, evidence: Sequence[_Scope], target: _Scope) -> bool:
    """Require recurring evidence for each weekday in a repeating clause.

    Notes
    -----
    A separate sentence may describe a one-off deadline. Do not spread
    the preceding sentence's frequency marker onto that deadline.
    """
    if not claim.recurring or claim.days or not (claim.daily or claim.week.days):
        return True
    # A limited answer may adopt the requested period. Otherwise a new
    # cutoff would tell a reader the series ends on an unsupported date.
    witnesses = [
        scope
        for scope in evidence
        if scope.supports_recurrence(claim) and claim.end in (scope.end, target.end)
    ]
    if not witnesses:
        return False
    if len(claim.week.days) <= 1:
        return True
    for clause in re.split(r"(?<!\d)[.;。]", _phrase(text)):
        if _recurring(clause) or _DAILY.search(clause):
            for weekday in _week(clause).days:
                if not any(scope.names_weekday(weekday) for scope in witnesses):
                    return False
    return True


def _hours_match(part: _Scope, target: _Scope, slots: Sequence[_Scope]) -> bool:
    """Prove each asserted day × hour pair, allowing distinct witnesses.

    Notes
    -----
    A bare hour inherits the question's occurrence. A shared hour needs a
    match on every named day. The weekday loop has at most seven iterations.
    """
    if days := part.days or (target.days if not part.week.days else None):
        return all(
            part.hours <= {hour for slot in slots if slot.covers(day) for hour in slot.hours}
            for day in days
        )
    if weekdays := part.week.days or target.week.days:
        return all(
            part.hours <= {hour for slot in slots if slot.names_weekday(day) for hour in slot.hours}
            for day in weekdays
        )
    return part.hours <= {hour for slot in slots for hour in slot.hours}


@dataclass(frozen=True)
class AnswerTime:
    """Calendar evidence for one bounded retrieval, reused across both model calls."""

    asked_at: datetime
    target: _Scope
    sources: dict[int, _Scope]
    _conflicts: dict[int, tuple[Fact, ...]] = field(repr=False)
    _hours: dict[int, tuple[_Scope, ...]] = field(repr=False)
    _untimed: frozenset[int] = field(default_factory=frozenset, repr=False)
    _cutoffs: frozenset[int] = field(default_factory=frozenset, repr=False)
    _schedule_only: frozenset[int] = field(default_factory=frozenset, repr=False)
    _asks_availability: bool = field(default=False, repr=False)

    @classmethod
    def read(
        cls,
        question: str,
        asked_at: datetime,
        facts: Sequence[Fact],
        *,
        original: str | None = None,
    ) -> AnswerTime:
        """Resolve the member's day and keep only temporally eligible sources.

        Notes
        -----
        Work is bounded by prompt length and the small synthesis set, never
        the server's whole history. Each source uses its own Discord time,
        independently of the day the moderator confirmed it. A prompt
        cut must not change the question's calendar. Compare the original
        locally without adding its discarded words to either model call.
        """
        if asked_at.tzinfo is None:
            raise ValueError("the question requires an aware timestamp")
        stamp = asked_at.astimezone(UTC)
        target = _read(question[:_QUESTION_LIMIT], stamp.date())
        full = question if original is None else original
        if len(full) > _QUESTION_LIMIT:
            target = replace(target, ambiguous=True)
        elif question != full and target != (original_scope := _read(full, stamp.date())):
            target = replace(
                target, ambiguous=True, directive=target.directive or original_scope.directive
            )
        if target.ambiguous:
            return cls(stamp, target, {}, {}, {})
        time_only = _asks_for_time_alone(question)
        request = _phrase(question).strip().rstrip("?？!")
        contact = bool(
            target.week_of
            and not target.hours
            and _CONTACT_REQUEST.search(request)
            and not _TIME_REQUEST.search(request)
        )
        reminder = target.historical and not target.bounded and bool(_REMINDER.search(request))
        registration = bool(_SIGNUP.search(request))
        single_signup = registration and not _SEPARATE_REQUEST.search(request)
        cutoffs: set[int] = set()
        schedule_only: set[int] = set()
        untimed: set[int] = set()
        sources: dict[int, _Scope] = {}
        hours: dict[int, tuple[_Scope, ...]] = {}
        listings: dict[str, list[tuple[date, date, Fact]]] = {}
        timings: dict[tuple[tuple[str, str], _Scope], list[Fact]] = {}
        for fact in facts:
            if fact.status is not FactStatus.ACTIVE or len(fact.content) > MAX_PROMPT_FACT_CHARS:
                continue
            written = fact_written_at(fact).astimezone(UTC)
            # A standing rule like "sign up by Thursday" can explain the
            # process. It cannot certify an arbitrary Thursday in the future.
            folded = _phrase(fact.content) if contact or registration else ""
            signup = registration and bool(_SIGNUP.search(folded))
            cutoff = ((contact or signup) and dates.weekday_deadline(folded)) or (
                signup and bool(_CLOSING.search(folded))
            )
            scope = _read(
                fact.content,
                written.date(),
                source=True,
                resolve_bare=target.bounded and not cutoff,
            )
            # A casual schedule reminder is ambiguous about the past.
            # Do not let an old, dated cancellation displace the routine.
            if reminder and scope.days:
                continue
            if signup and cutoff and scope.bare_weekday and not target.historical:
                cutoffs.add(fact.id)
            if single_signup and not signup and scope.has_calendar:
                schedule_only.add(fact.id)
            if scope.next_event:
                listings.setdefault(scope.next_event, []).append(
                    (written.date(), next(iter(scope.days)), fact)
                )
            if fact.id in cutoffs or scope.matches(target, stamp.date(), contact=contact):
                sources[fact.id] = scope
                if len(scope.hours) == 1 and (slot := single_clock(fact.content)):
                    # Preserve the resolved day. "Tomorrow" from two different
                    # dates cannot create a disagreement about one occurrence.
                    key = slot[0], replace(scope, hours=frozenset())
                    timings.setdefault(key, []).append(fact)
                hours[fact.id] = _slots(fact.content, scope, written.date())
                if (
                    time_only
                    and not scope.bounded
                    and not scope.hours
                    and not _SCHEDULE_CUE.search(_phrase(fact.content))
                ):
                    untimed.add(fact.id)

        # A date passing cannot resolve two otherwise identical announcements
        # of the *next* event. Compare only occurrences still ahead when the
        # newest announcement was written. A later cycle is independent.
        conflicts: dict[int, tuple[Fact, ...]] = {}
        for group in listings.values():
            latest = max(written_day for written_day, _, _ in group)
            if len({day for _, day, _ in group if day >= latest}) > 1:
                alternatives = tuple(item for _, day, item in group if day >= latest)
                conflicts.update((item.id, alternatives) for item in alternatives)
        for reports in timings.values():
            if len({sources[item.id].hours for item in reports}) > 1:
                alternatives = tuple(reports)
                for item in reports:
                    conflicts.setdefault(item.id, alternatives)
        return cls(
            stamp,
            target,
            sources,
            conflicts,
            hours,
            frozenset(untimed),
            frozenset(cutoffs),
            frozenset(schedule_only),
            _asks_availability=registration
            and bool(_PRESENT_REGISTRATION.search(request) or _AVAILABILITY.search(request)),
        )

    def missing_requested_detail(
        self, question: str, cited: Sequence[int], gaps: Sequence[str], lead: str
    ) -> bool:
        """Reject a partial reply if the only requested detail is missing.

        Notes
        -----
        A model can acknowledge a gap and still mark a related venue as
        an answer to "when", or volunteer the schedule for "what". An
        event schedule alone cannot answer a registration question.
        For other partial answers a date can simply qualify a
        requested object. An explicit clock time can identify a slot, so
        leave those cases to the independent check.
        """
        if cited and self._schedule_only.issuperset(cited):
            return True
        if not (gaps and cited):
            return False
        if self._untimed.issuperset(cited):
            return True
        return (
            not self.target.hours
            and all(fid in self.sources and self.sources[fid].hours for fid in cited)
            and bool(numeric_hours(_phrase(lead)))
            and _asks_for_object_alone(question)
        )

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

    def shows_disputed_hours(self, disputed: Sequence[Fact], statements: Sequence[str]) -> bool:
        """Permit verification of an explicit account of all the start times.

        Notes
        -----
        A relation label alone can accompany a one-sided lead. Require the
        actual readings too. Keep quoting the sources directly for next-date
        conflicts, unreadable clocks and inconsistent model wording.
        """
        expected: set[time] = set()
        for fact in disputed:
            scope = self.sources.get(fact.id)
            if not scope or scope.next_event or len(scope.hours) != 1:
                return False
            expected.update(scope.hours)
        try:
            stated = {hour for text in statements for hour in numeric_hours(_phrase(text))}
        except ValueError:
            return False
        return len(expected) > 1 and stated == expected

    def select(self, facts: Sequence[Fact]) -> list[Fact]:
        """Retain retrieval order and the original source objects."""
        return [
            fact
            for fact in facts
            if fact.id in self.sources and not (self._cutoffs and fact.id in self._schedule_only)
        ]

    def context(self, facts: Sequence[Fact]) -> str:
        """Give both vendors a UTC clock and the same interpretation of relative words."""
        lines = [f"Question UTC: {_stamp(self.asked_at.date())} {self.asked_at:%H:%M:%S}."]
        if self.target.bounded:
            lines.append(f"Requested calendar: {self.target.describe()}.")
        elif self.target.historical:
            lines.append("Historical question. A recorded past date in past tense is relevant.")
        for index, fact in enumerate(facts, 1):
            scope = self.sources.get(fact.id)
            if fact.id in self._cutoffs:
                lines.append(
                    f"[{index}] gives a registration deadline, independent of the event date. "
                    "For the matching activity this answers the registration part. Report only "
                    "the rule as recorded, with the original cutoff weekday and any stated hour. "
                    "Use a neutral deadline label in the target language. Never say open or "
                    "closed, infer a week, an event date, recurrence or current availability."
                )
            if scope and scope.yearless:
                lines.append(
                    f"[{index}] has no year. Report the recorded day and month without "
                    "inferring a year, expiry or recurrence."
                )
            if scope and scope.relative:
                lines.append(f"[{index}] resolved day: {scope.describe()}.")
        return "\n".join(lines)

    def _supports_hours(self, text: str, claim: _Scope, facts: Sequence[Fact]) -> bool:
        """Reject a numeric time substituted for a different recorded time.

        Notes
        -----
        Prose still needs the semantic check. A statement that adds a
        numeric time needs a matching reading on its own cited schedule.
        No clock reading in those sources means no such witness.
        """
        if not claim.hours:
            return True
        today = self.asked_at.date()
        parts = _slots(text, claim, today)
        for part in parts:
            # Bind the time and the calendar to the same citation. A second,
            # all-year event cannot lend that property to a summer time slot.
            when = part if part.bounded else self.target
            slots = [
                slot
                for fact in facts
                if self.sources[fact.id].allows_time(when, today, historical=self.target.historical)
                for slot in self._hours[fact.id]
            ]
            if not _hours_match(part, self.target, slots):
                return False
        return bool(parts)

    def supports(self, text: str, facts: Sequence[Fact]) -> bool:
        """Refuse a wrong date or an unsupported citation even if the verifier would agree."""
        if not facts or any(fact.id not in self.sources for fact in facts):
            return False
        if not self._cutoffs.isdisjoint(fact.id for fact in facts):
            # A bare signup deadline can answer an enrolment question,
            # even for a different event day. It proves no event date,
            # and an event hour cannot supply a missing deadline.
            quote = _read(text, self.asked_at.date(), source=True, resolve_bare=False)
            if quote.ambiguous:
                return False
            folded = _phrase(text)
            # "Yes" can confirm a requirement. In response to "Can I
            # still sign up?" it promises more than the date establishes.
            if self._asks_availability and _STATUS_DECISION.match(folded):
                return False
            signup = _SIGNUP.search(folded)
            if _AVAILABILITY.search(folded) or (signup and _PRESENT_REGISTRATION.search(folded)):
                return False
            if quote.bounded or quote.hours:
                if signup:
                    return (
                        quote.bare_weekday
                        and (dates.weekday_deadline(folded) or _CLOSING.search(folded) is not None)
                        and any(
                            f.id in self._cutoffs
                            and quote.week.days == self.sources[f.id].week.days
                            and quote.hours == self.sources[f.id].hours
                            and self.sources[f.id].covers_period(quote)
                            for f in facts
                        )
                    )
                facts = [fact for fact in facts if fact.id not in self._cutoffs]
                if not facts:
                    return False
        answer_week = self.target.week_of
        if self.target.week.days and len(self.target.days) == 1:
            answer_week = dates.monday(next(iter(self.target.days)))
        claim = _read(
            text,
            self.asked_at.date(),
            answer_week=answer_week,
            source=not self.target.bounded,
            resolve_bare=self.target.bounded,
        )
        for fact in facts:
            sparse = self.sources[fact.id].week.sparse
            if (self.target.week.days | claim.week.days) & (sparse - claim.week.sparse):
                return False
        if claim.ambiguous or not self._supports_hours(text, claim, facts):
            return False
        evidence = [self.sources[fact.id] for fact in facts]
        if claim.releases:
            labels = frozenset(label for scope in evidence for label in scope.releases)
            if not claim.shares_release(self.target) or not all(
                _includes_release(labels, release) for release in claim.releases
            ):
                return False
        if not any(scope.covers_period(claim) for scope in evidence):
            return False
        if not _repeating_claim(text, claim, evidence, self.target):
            return False
        today = self.asked_at.date()
        if not self.target.bounded:
            if claim.week_of:
                return any(scope.matches(claim, today) for scope in evidence)
            if not (claim.start or claim.months or claim.days or self.target.historical):
                evidence = [scope for scope in evidence if scope.in_season(today)]
                if not evidence:
                    return False
                if not claim.bounded:
                    return True
            if claim.start and not any(scope.matches(claim, today) for scope in evidence):
                return False
            if claim.months and not any(claim.months <= scope.months for scope in evidence):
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
                any(scope.names_weekday(weekday) for scope in evidence)
                for weekday in claim.week.days
            )
        if not claim.bounded:
            # A request for a routine supplies no season or start of its own.
            # A single occurrence, by contrast, was checked during selection.
            return not self.target.recurring or any(
                scope.supports_recurrence(self.target) for scope in evidence
            )
        if (
            claim.days
            and not claim.yearless
            and not claim.relative
            and all(self.sources[fact.id].yearless for fact in facts)
        ):
            return False
        # A statement must cover the requested time and itself be covered by
        # the evidence. These are independent for a multi-day schedule.
        return claim.matches(self.target, today) and any(
            scope.matches(claim, today) for scope in evidence
        )
