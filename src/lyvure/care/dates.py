"""Finding the calendar dates a fact names, in the nine supported languages.

Pure: standard library only, no database, no model, no global state. Used by
the knowledge-care scan to ask "this event's date has passed -- retire the
fact or keep it?" without a model call and without storing anything new about
a fact: every date is recomputed from the fact's own text and the moment its
source message was written.

What counts as a date
---------------------
* ISO dates (``2027-01-15``), day-first numbers with a trailing dot or a year
  (``15.1.``, ``15.01.2027``), slash dates only when unambiguous (a part above
  12, or a four-digit year with a part above 12).
* A day and a month name, in either order, with an optional year
  (``15. Januar``, ``January 22nd``, ``12 de febrero``, ``1er mars``,
  ``5 Mart``, ``12 marca``, ``3月19日``, ``3월 26일``).
* Words that name a day relative to when the message was written: today,
  tomorrow, the day after tomorrow, tonight, and "this <weekday>".

What makes a fact never expire
------------------------------
* A recurring marker ("jeden", "every", "cada", "toda", "chaque", "her",
  "co", "毎週", "매주", ...): a rule that repeats has no last day.
* A date that only says when a lasting state began or begins ("seit dem
  3. März", "since", "a partir de", "itibaren", "od", "から", "부터") is not an
  event date; a fact whose dates are all of that kind has no event to pass.

Notes
-----
A date without a year takes the year that puts it closest to the moment the
message was written, with a future date preferred (an announcement looks
ahead): written on 28 December, "3. Januar" is next January; written on
5 January, "3. Dezember" is last December. A date that exists in no candidate
year (31 April, 29 February outside a leap year) is ignored.

The checks err on the side of NOT calling a fact past: an ambiguous slash date
is ignored, a bare weekday ("am Freitag") is no date, and one date in the
future or one recurring marker keeps the whole fact current. A past-date
suggestion is a question to a moderator, never a change.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Final

from lyvure.answer_times import normalize_hours
from lyvure.text_normalization import normalize

# How many days after an event's date the fact is still treated as current.
# One day absorbs every time zone: a date is past only once it is over
# everywhere.
PAST_GRACE_DAYS: Final = 1

# Dates within this many days before the moment of writing are read as
# "recently" rather than pushed into the next year (a report the day after).
_RECENT_WINDOW_DAYS: Final = 7

# A fact longer than this is cut before scanning: a date past it is not worth
# a regular-expression pass over a pasted blob.
MAX_SCANNED_CHARS: Final = 2000

MONTHS: Final[dict[str, int]] = {}


def _add_months(names: Iterable[tuple[int, Iterable[str]]]) -> None:
    for month, words in names:
        for word in words:
            MONTHS[word] = month


# Lower-case, diacritics removed (see fold_calendar_text). Genitive and inflected forms are
# listed explicitly (Polish "stycznia", German "Jänner").
_add_months(
    [
        (
            1,
            (
                "januar",
                "janner",
                "january",
                "jan",
                "enero",
                "janeiro",
                "janvier",
                "ocak",
                "styczen",
                "stycznia",
            ),
        ),
        (
            2,
            (
                "februar",
                "feber",
                "february",
                "feb",
                "febrero",
                "fevereiro",
                "fevrier",
                "subat",
                "luty",
                "lutego",
            ),
        ),
        (3, ("marz", "march", "mar", "marzo", "marco", "mars", "mart", "marzec", "marca")),
        (4, ("april", "apr", "abril", "avril", "nisan", "kwiecien", "kwietnia")),
        (5, ("mai", "may", "mayo", "maio", "mayis", "maj", "maja")),
        (6, ("juni", "june", "jun", "junio", "junho", "juin", "haziran", "czerwiec", "czerwca")),
        (7, ("juli", "july", "jul", "julio", "julho", "juillet", "temmuz", "lipiec", "lipca")),
        (8, ("august", "aug", "agosto", "aout", "agustos", "sierpien", "sierpnia")),
        (
            9,
            (
                "september",
                "sept",
                "sep",
                "septiembre",
                "setiembre",
                "setembro",
                "septembre",
                "eylul",
                "wrzesien",
                "wrzesnia",
            ),
        ),
        (
            10,
            (
                "oktober",
                "october",
                "oct",
                "okt",
                "octubre",
                "outubro",
                "octobre",
                "ekim",
                "pazdziernik",
                "pazdziernika",
            ),
        ),
        (
            11,
            (
                "november",
                "nov",
                "noviembre",
                "novembro",
                "novembre",
                "kasim",
                "listopad",
                "listopada",
            ),
        ),
        (
            12,
            (
                "dezember",
                "december",
                "dec",
                "dez",
                "diciembre",
                "dezembro",
                "decembre",
                "aralik",
                "grudzien",
                "grudnia",
            ),
        ),
    ]
)

MONTH_ALTERNATION: Final = "|".join(sorted(MONTHS, key=len, reverse=True))

# Weekday words (folded) -> Monday=0 ... Sunday=6, for "this <weekday>" only.
WEEKDAYS: Final[dict[str, int]] = {}
for _index, _words in enumerate(
    (
        (
            "montag",
            "monday",
            "lunes",
            "segunda",
            "segunda-feira",
            "lundi",
            "pazartesi",
            "poniedzialek",
        ),
        ("dienstag", "tuesday", "martes", "terca", "terca-feira", "mardi", "sali", "wtorek"),
        (
            "mittwoch",
            "wednesday",
            "miercoles",
            "quarta",
            "quarta-feira",
            "mercredi",
            "carsamba",
            "sroda",
            "srode",
        ),
        (
            "donnerstag",
            "thursday",
            "jueves",
            "quinta",
            "quinta-feira",
            "jeudi",
            "persembe",
            "czwartek",
        ),
        ("freitag", "friday", "viernes", "sexta", "sexta-feira", "vendredi", "cuma", "piatek"),
        ("samstag", "sonnabend", "saturday", "sabado", "samedi", "cumartesi", "sobota", "sobote"),
        ("sonntag", "sunday", "domingo", "dimanche", "pazar", "niedziela", "niedziele"),
    )
):
    for _word in _words:
        WEEKDAYS[_word] = _index

# Genitives used after "do" (by) in Polish deadlines. Keep a single
# vocabulary for recognizing the cutoff and attributing it to a day.
for _index, _word in enumerate(
    ("poniedzialku", "wtorku", "srody", "czwartku", "piatku", "soboty", "niedzieli")
):
    WEEKDAYS[_word] = _index

WEEKDAY_ALTERNATION: Final = "|".join(sorted(WEEKDAYS, key=len, reverse=True))
JA_WEEKDAYS: Final = "月火水木金土日"
KO_WEEKDAYS: Final = "월화수목금토일"

# "this <weekday>" in each language (folded).
_THIS_WEEKDAY: Final = re.compile(
    r"\b(?:diesen|kommenden|this|coming|este|esta|nesta|neste|ce|bu|w\s+ten|w\s+te)\s+"
    rf"(?P<weekday>{WEEKDAY_ALTERNATION})\b"
)
# "next <weekday>": read as the occurrence a week after the coming one, the
# later of its two readings, so an ambiguity never makes a fact past early.
_NEXT_WEEKDAY: Final = re.compile(
    r"\b(?:nachsten|next|proximo|proxima|prochain|gelecek|w\s+przyszly|w\s+przyszla)\s+"
    rf"(?P<weekday>{WEEKDAY_ALTERNATION})\b"
)
_JA_THIS_WEEKDAY: Final = re.compile(rf"今週の?(?P<weekday>[{JA_WEEKDAYS}])曜")
_KO_THIS_WEEKDAY: Final = re.compile(rf"이번\s*주?\s*(?P<weekday>[{KO_WEEKDAYS}])요일")

# "Friday next week" and "next Friday" need different clocks. Match
# explicit week names independently of word order. In Korean, 주 can
# also start words such as 주제 (topic). In Japanese, 来週末 is a weekend.
_KO_WEEK_END: Final = rf"(?=\b|\d|[{KO_WEEKDAYS}]요일|부터|까지|에|의|은|는|도|로)"
_NAMED_WEEK: Final = re.compile(
    r"(?P<following>\b(?:next week|nachste[nr]? woche|kommende[nr]? woche|"
    r"proxima semana|semana (?:proxima|que viene|que vem|siguiente)|"
    r"semaine prochaine|(?:gelecek|onumuzdeki) hafta(?:ki|dan)?|"
    r"(?:przyszl|nastepn)(?:y tydzien|ym tygodniu|ego tygodnia))\b"
    rf"|(?<!再)来週(?!末)|다음\s*주{_KO_WEEK_END})"
    r"|(?P<current>\b(?:this week|diese[rn]? woche|(?:n?esta|essa) semana|"
    r"cette semaine|bu hafta(?:ki|dan)?|t(?:en tydzien|ym tygodniu|ego tygodnia))\b"
    rf"|今週(?!末)|이번\s*주{_KO_WEEK_END})"
    r"|(?P<previous>\b(?:last week(?! of\b)|letzte[nr]? woche(?! (?:im|des)\b)|"
    r"semana pass?ada|semaine derniere|gecen hafta(?:ki|dan)?|"
    r"zeszl(?:y tydzien|ym tygodniu|ego tygodnia))\b"
    rf"|先週(?!末)|지난\s*주{_KO_WEEK_END})"
)

# A recurrence prevents automatic age suggestions. A welcome must still
# respect any explicit end to the schedule.
RECURRING: Final = re.compile(
    r"\b(?:jeden|jede|jedes|jeder|immer|wochentlich|taglich|monatlich|alle\s+zwei|"
    r"montags|dienstags|mittwochs|donnerstags|freitags|samstags|sonntags|"
    r"every|each|weekly|daily|monthly|biweekly|fortnightly|"
    r"mondays|tuesdays|wednesdays|thursdays|fridays|saturdays|sundays|"
    r"cada|todos\s+los|todas\s+las|semanal|semanalmente|quincenal|"
    r"(?:toda|todo)\s+(?:segunda|terca|quarta|quinta|sexta|sabado|domingo|dia|semana|mes)|"
    r"todas\s+as|todos\s+os|quinzenal|"
    r"chaque|tous\s+les|toutes\s+les|hebdomadaire|"
    r"her\s+(?:pazartesi|sali|carsamba|persembe|cuma|cumartesi|pazar|gun|hafta|ay|aksam|sabah)|"
    r"haftalik|haftada\s+bir|iki\s+haftada|"
    r"co\s+(?:tydzien|tygodnia|miesiac|drugi|druga|drugie|dzien|rano|wieczor)|"
    r"kazdy|kazda|kazde|kazdego|kazdej|cotygodniowo|codziennie)\b"
    r"|毎週|毎日|毎月|隔週|毎朝|毎晩|매주|매일|매달|매월|격주"
)

# A date directly followed or preceded by one of these only says when a
# lasting state began or begins.
_LASTING_BEFORE: Final = re.compile(
    r"(?:\bseit(?:\s+dem)?|\bab(?:\s+dem)?|\bgilt\s+ab|\bsince|\bstarting(?:\s+on|\s+from)?|"
    r"\bas\s+of|\beffective(?:\s+from)?|\bfrom|\bdesde(?:\s+el)?|\ba\s+partir\s+(?:de|del|do|da)|"
    r"\bdepuis(?:\s+le)?|\ba\s+partir\s+du|\bdes\s+le|\bod(?:\s+dnia)?)\s*$"
)
_SINCE_BEFORE: Final = re.compile(
    r"\b(?:seit(?: dem)?|since|desde(?: el)?|depuis(?: le)?|od(?: dnia)?)\s*$"
)
_SINCE_AFTER: Final = re.compile(r"^\s*(?:'?(?:den|dan|ten|tan)\s+beri|以来|이래)")
_LASTING_AFTER: Final = re.compile(
    r"^\s*(?:'?(?:den|dan|ten|tan)\s+itibaren|'?(?:den|dan|ten|tan)\s+beri|itibaren|"
    r"から|以降|より|以来|부터|이후|이래)"
)

RANGE_SEPARATOR: Final = re.compile(
    r"\b(?:bis(?: zum)?|to|through|until|hasta(?: el)?|a|al|ate|au|do|kadar)\b|から|부터|'?(?:dan|den|tan|ten)|[-–—~〜]"
)
_END_BEFORE: Final = re.compile(
    r"\b(?:until|through|hasta(?: el)?|ate(?: (?:o )?dia)?|bis(?: einschliesslich)?(?: zum)?|"
    r"jusqu'(?:au|a)|do(?: dnia)?)\s*$"
)
_END_AFTER: Final = re.compile(r"^\s*(?:まで|까지|(?:'?(?:ya|ye|a|e)\s+)?(?:kadar|dek)\b)")
# A bounded context includes a weekday annotation and a short preposition.
_CONTEXT_BEFORE: Final = 32
_CONTEXT_AFTER: Final = 16

_ISO_DATE: Final = re.compile(r"(?<!\d)(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})(?!\d)")
_DOT_DATE: Final = re.compile(
    r"(?<![\d.])(?P<d>\d{1,2})\.(?P<m>\d{1,2})\.(?:(?P<y>\d{4}|\d{2})(?!\d|\.\d))?"
)
_SLASH_DATE: Final = re.compile(
    r"(?<![\d/])(?P<a>\d{1,2})/(?P<b>\d{1,2})(?:/(?P<y>\d{4}|\d{2}))?(?![\d/])"
)
# A year is optional. Consume each whitespace run once so an absent
# year never tries all partitions of the same padding around the comma.
_ORDINALS: Final = ("er", "st", "nd", "rd", "th", "º", "o")
_DAY_MONTH: Final = re.compile(
    r"(?<!\d)(?<!\d[:h])(?P<d>\d{1,2})"
    rf"(?:\.|{'|'.join(_ORDINALS)})?\s*(?:de\s+|of\s+)?"
    rf"(?P<month>{MONTH_ALTERNATION})\b\.?(?:\s*+(?:de\s++)?,?\s*+(?P<y>\d{{4}})(?!\d))?"
)
_MONTH_DAY: Final = re.compile(
    rf"\b(?P<month>{MONTH_ALTERNATION})\b\.?\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?(?!\d)"
    r"(?:\s*+,?\s*+(?P<y>\d{4})(?!\d))?"
)
_AGE_CONTEXT: Final = 40
_AGE_LIMIT: Final = re.compile(
    r"\b(?:under|over|above|below|aged?|ages|older than|younger than)\s*[-–]?\s*$"
)
_AGE_UNIT: Final = re.compile(r"[-\s]+years?[-\s]+olds?\b")
_CJK_DATE: Final = re.compile(
    r"(?:(?P<y>\d{4})\s*[年년]\s*)?(?P<m>\d{1,2})\s*[月월]\s*(?P<d>\d{1,2})\s*[日일]"
)

_RELATIVE_DAYS: Final[tuple[tuple[re.Pattern[str], int], ...]] = (
    # Longest first: "übermorgen" must not also count as "morgen".
    (
        re.compile(
            r"\b(?:ubermorgen|(?:the\s+)?day\s+after\s+tomorrow|pasado\s+manana|depois\s+de\s+amanha|apres-demain|"
            r"obur\s+gun|pojutrze)\b|明後日|あさって|모레"
        ),
        2,
    ),
    (
        re.compile(
            r"\b(?:tomorrow|tmrw|tmr|amanha|demain|yarin(?:ki)?|jutro|"
            r"morgig(?:e[smnr]?)?|jutrzejsz(?:y|a|e|ego|ej|ym|ych))\b|明日|あした|내일|"
            # Require a time cue for abbreviated chat spellings. English
            # yarn and the Korean verb in 돈 낼 사람 are not dates.
            r"\byarn(?=\s+(?:kacta|saat|ne\s+zaman|sabah|aksam)\b)|"
            r"(?<!\w)낼(?:은|도)?(?=\s*(?:몇\s*시|언제|오전|오후|아침|저녁|밤|\d{1,2}\s*시))"
        ),
        1,
    ),
    (
        re.compile(
            r"\b(?:heute|heutig(?:e[smnr]?)?|today|tonight|hoy|hoje|aujourd'hui|ce\s+soir|bugun(?:ku)?|bu\s+aksam|"
            r"dzis|dzisiaj|dzisiejsz(?:y|a|e|ego|ej|ym|ych))\b|今日|本日|今夜|今晩|오늘"
        ),
        0,
    ),
)
# German "morgen" (tomorrow) vs "Morgen" (morning), Spanish "mañana" (tomorrow)
# vs "la mañana" (the morning): read on the original text, case kept.
_GERMAN_TOMORROW: Final = re.compile(r"(?<![A-Za-zÄÖÜäöüß])morgen\b")
_GERMAN_TOMORROW_EXCLUDED: Final = re.compile(r"\b(?:am|jeden|guten|heute)\s+morgen\b", re.I)
_SPANISH_TOMORROW: Final = re.compile(r"(?<![a-záéíóúñ])mañana\b", re.I)
_SPANISH_MORNING: Final = re.compile(r"\b(?:la|por\s+la|de\s+la|esta|cada)\s+mañana\b", re.I)


def fold_calendar_text(text: str) -> str:
    """Fold calendar markers like search words, preserving kana voicing."""
    return normalize_hours(normalize(text).replace("’", "'"))


# Reserve explicitly labelled version numbers before any date pattern.
# Otherwise punctuation can turn "Wersja 3.2." into an event on February 3.
_RELEASE: Final = re.compile(
    fold_calendar_text(
        r"(?:\b(?:version|versão|wersj[aieu]|sürümü?|ver\.?|v\.?|release|patch)|バージョン|버전)"
    )
    + r"\s*+(?P<number>\d++\.(?:x|\d++(?:\.\d++)*+))"
)


@dataclass(frozen=True)
class FoundDate:
    """One calendar date named in a fact.

    Attributes
    ----------
    day
        The date, its year inferred when the text gave none.
    lasting_start
        True when the text only says a lasting state began or begins then.
    period_end
        An explicit upper bound such as "through January 5".
    """

    day: date
    lasting_start: bool
    period_end: bool = False


@dataclass(frozen=True)
class DateReading:
    """Everything the date scan found in one fact.

    Attributes
    ----------
    dates
        Every date named, in order of appearance, duplicates removed.
    recurring
        Whether a recurring marker occurs anywhere in the fact.
    """

    dates: tuple[FoundDate, ...]
    recurring: bool

    @property
    def event_dates(self) -> tuple[date, ...]:
        """Return the dates that are not mere starts of a lasting state."""
        return tuple(found.day for found in self.dates if not found.lasting_start)


def _resolve_year(month: int, day: int, written: date) -> date | None:
    """Return the date in the year closest to `written`, a future one preferred."""
    best: tuple[int, date] | None = None
    for year in (written.year - 1, written.year, written.year + 1):
        try:
            candidate = date(year, month, day)
        except ValueError:
            continue
        offset = (candidate - written).days
        cost = abs(offset) if offset >= -_RECENT_WINDOW_DAYS else 2 * -offset
        if best is None or cost < best[0]:
            best = (cost, candidate)
    return best[1] if best else None


def _explicit_date(year: str, month: int, day: int) -> date | None:
    """Expand only two-digit years. A literal 0000 must stay invalid."""
    try:
        return date(int("20" + year if len(year) == 2 else year), month, day)
    except ValueError:
        return None


def _context(folded: str, start: int, end: int) -> tuple[str, str]:
    """Read the preposition or particle next to a date."""
    before = folded[max(0, start - _CONTEXT_BEFORE) : start]
    after = folded[end : end + _CONTEXT_AFTER]
    # A Japanese weekday in parentheses can precede the particle.
    return before, re.sub(r"^\s*[（(][^）)]{1,3}[）)]", "", after)


def _is_lasting(folded: str, start: int, end: int) -> bool:
    """Report whether the date at folded[start:end] opens a lasting state."""
    before, after = _context(folded, start, end)
    return bool(_LASTING_BEFORE.search(before) or _LASTING_AFTER.search(after))


def _literal(folded: str, start: int, end: int, value: date) -> FoundDate:
    """Keep the difference between the first day, a single date and the last day."""
    before, after = _context(folded, start, end)
    return FoundDate(
        value,
        bool(_LASTING_BEFORE.search(before) or _LASTING_AFTER.search(after)),
        bool(_END_BEFORE.search(before) or _END_AFTER.search(after)),
    )


def monday(day: date) -> date:
    """Return the first day of the UTC calendar week containing a date."""
    return day - timedelta(days=day.weekday())


def named_week(folded: str, anchor: date) -> FoundDate | None:
    """Resolve an explicit calendar week against this message's UTC day.

    Notes
    -----
    A week label identifies its Monday. It never asserts daily recurrence.
    Two distinct weeks would require associating each event with its clause,
    so the caller treats them as ambiguous.
    """
    result = None
    for hit in _NAMED_WEEK.finditer(folded):
        shift = int(hit["following"] is not None) - int(hit["previous"] is not None)
        first = monday(anchor) + timedelta(weeks=shift)
        if first > date.max - timedelta(days=calendar.SUNDAY):
            raise ValueError("incomplete calendar week")
        candidate = _literal(folded, *hit.span(), first)
        if result is not None and candidate != result:
            raise ValueError("multiple calendar weeks")
        result = candidate
    return result


def _age_permission(match: re.Match[str], text: str) -> bool:
    """Distinguish a modal verb adjacent to an age from a named calendar day.

    Notes
    -----
    An explicit year or ordinal always wins. Only an age marker next to the
    number can disambiguate "under 13 may attend" and "may 13-year-olds".
    Do not mask the verb, since a real date may follow in the same sentence.
    """
    if match["month"] != "may" or match["y"]:
        return False
    start, end = match.span("d")
    if start < match.start("month"):
        return (
            text[end : match.start("month")].isspace()
            and _AGE_LIMIT.search(text[max(0, start - _AGE_CONTEXT) : start]) is not None
        )
    return _AGE_UNIT.match(text, end) is not None


def _numeric_dates(
    folded: str,
    written: date,
    *,
    invalid: list[tuple[int, int]] | None = None,
    releases: set[str] | None = None,
) -> list[tuple[int, int, date]]:
    """Return (start, end, date) for every numeric and month-name date."""
    found: list[tuple[int, int, date]] = []
    taken = bytearray(len(folded))
    for label in _RELEASE.finditer(folded):
        start, end = label.span("number")
        taken[start:end] = b"\1" * (end - start)
        if releases is not None:
            releases.add(label["number"])

    def overlaps(span: tuple[int, int]) -> bool:
        return any(taken[span[0] : span[1]])

    def keep(match: re.Match[str], value: date | None) -> None:
        span = match.span()
        if overlaps(span):
            return
        if value is None:
            if invalid is not None:
                invalid.append(span)
            return
        taken[span[0] : span[1]] = b"\1" * (span[1] - span[0])
        found.append((span[0], span[1], value))

    for match in _ISO_DATE.finditer(folded):
        keep(match, _explicit_date(match["y"], int(match["m"]), int(match["d"])))
    for match in _CJK_DATE.finditer(folded):
        month, day = int(match["m"]), int(match["d"])
        value = (
            _explicit_date(match["y"], month, day)
            if match["y"]
            else _resolve_year(month, day, written)
        )
        keep(match, value)
    for pattern in (_DAY_MONTH, _MONTH_DAY):
        for match in pattern.finditer(folded):
            named_month = MONTHS.get(match["month"])
            if named_month is None or _age_permission(match, folded):
                continue
            day = int(match["d"])
            value = (
                _explicit_date(match["y"], named_month, day)
                if match["y"]
                else _resolve_year(named_month, day, written)
            )
            keep(match, value)
    for match in _DOT_DATE.finditer(folded):
        day, month = int(match["d"]), int(match["m"])
        whole = match.group(0)
        if match["y"] is None and not whole.endswith("."):
            continue
        value = (
            _explicit_date(match["y"], month, day)
            if match["y"]
            else _resolve_year(month, day, written)
        )
        keep(match, value)
    for match in _SLASH_DATE.finditer(folded):
        first, second = int(match["a"]), int(match["b"])
        if first > 12 >= second:
            day, month = first, second
        elif second > 12 >= first:
            month, day = first, second
        else:
            keep(match, None)
            continue  # ambiguous between day-first and month-first: ignored
        value = (
            _explicit_date(match["y"], month, day)
            if match["y"]
            else _resolve_year(month, day, written)
        )
        keep(match, value)
    return found


def _lasting_in_original(original: str, match: re.Match[str]) -> bool:
    """Report whether a word matched on the original text starts a lasting state."""
    before = fold_calendar_text(original[max(0, match.start() - 24) : match.start()])
    return _LASTING_BEFORE.search(before) is not None


def _next_weekday(written: date, weekday: int) -> date:
    """Return the first date on or after `written` that falls on `weekday`."""
    return written + timedelta(days=(weekday - written.weekday()) % 7)


def _relative_dates(
    original: str, folded: str, written: date, *, include_weekdays: bool = True
) -> list[tuple[int, date, bool]]:
    """Return (position, date, lasting start) for every relative day word."""
    found: list[tuple[int, date, bool]] = []
    covered = bytearray(len(folded))
    for pattern, offset in _RELATIVE_DAYS:
        for match in pattern.finditer(folded):
            span = match.span()
            if any(covered[span[0] : span[1]]):
                continue
            covered[span[0] : span[1]] = b"\1" * (span[1] - span[0])
            found.append((span[0], written + timedelta(days=offset), _is_lasting(folded, *span)))
    for match in _GERMAN_TOMORROW.finditer(original):
        if _GERMAN_TOMORROW_EXCLUDED.search(original[max(0, match.start() - 8) : match.end()]):
            continue
        if original[max(0, match.start() - 4) : match.start()].casefold().endswith("ber"):
            continue  # "übermorgen", already counted
        found.append(
            (match.start(), written + timedelta(days=1), _lasting_in_original(original, match))
        )
    for match in _SPANISH_TOMORROW.finditer(original):
        if _SPANISH_MORNING.search(original[max(0, match.start() - 9) : match.end()]):
            continue
        if re.search(r"pasado\s+$", original[max(0, match.start() - 8) : match.start()], re.I):
            continue
        found.append(
            (match.start(), written + timedelta(days=1), _lasting_in_original(original, match))
        )
    if not include_weekdays:
        return found
    for match in _NEXT_WEEKDAY.finditer(folded):
        weekday = WEEKDAYS.get(match["weekday"])
        if weekday is not None:
            day = _next_weekday(written, weekday) + timedelta(days=7)
            found.append((match.start(), day, _is_lasting(folded, *match.span())))
    for pattern, table in (
        (_THIS_WEEKDAY, None),
        (_JA_THIS_WEEKDAY, JA_WEEKDAYS),
        (_KO_THIS_WEEKDAY, KO_WEEKDAYS),
    ):
        for match in pattern.finditer(folded):
            word = match["weekday"]
            weekday = table.index(word) if table is not None else WEEKDAYS.get(word)
            if weekday is not None:
                day = _next_weekday(written, weekday)
                found.append((match.start(), day, _is_lasting(folded, *match.span())))
    return found


@dataclass(frozen=True)
class CalendarDays:
    """Absolute and relative days before interpreting named weekdays or recurrences."""

    days: tuple[FoundDate, ...]
    invalid: bool
    relative: bool
    remainder: str
    separator: str
    yearless: bool
    releases: frozenset[str]


_GIVEN_YEAR: Final = re.compile(r"\d{4}|\d{1,2}[./]\d{1,2}[./]\d{2}")


def calendar_days(folded: str, anchor: date) -> CalendarDays:
    """Resolve literal dates and relative day words on an explicit clock.

    Notes
    -----
    Care can ignore an ambiguous date and leave a fact alone. An answer must
    distinguish ambiguity from no date at all. Mask consumed calendar spans
    so "July 4" cannot also authorize the whole of July. Weekday resolution
    belongs to the caller because care deliberately uses a later bound.
    """
    invalid: list[tuple[int, int]] = []
    rest = list(folded)
    positioned: list[tuple[int, FoundDate]] = []
    releases: set[str] = set()
    numeric = sorted(_numeric_dates(folded, anchor, invalid=invalid, releases=releases))
    for start, end, value in numeric:
        # A yearless "since January 5" cannot begin *after* the message.
        # An explicit year or a future-facing "from" keeps its usual meaning.
        if (
            value > anchor
            and not _GIVEN_YEAR.search(folded[start:end])
            and (
                _SINCE_BEFORE.search(folded[max(0, start - 24) : start])
                or _SINCE_AFTER.search(folded[end : end + 16])
            )
        ):
            value = value.replace(year=value.year - 1)
        positioned.append((start, _literal(folded, start, end, value)))
        rest[start:end] = " " * (end - start)
    # Day names in these two languages can also mean "morning". Reuse
    # their exclusions while accepting sentence-initial and folded spellings.
    original = folded.replace("manana", "mañana")
    relative = _relative_dates(original, folded, anchor, include_weekdays=False)
    for start, day, lasting in relative:
        positioned.append((start, FoundDate(day, lasting)))
    ordered = tuple(dict.fromkeys(found for _, found in sorted(positioned, key=lambda x: x[0])))
    separator = folded[numeric[0][1] : numeric[1][0]].strip() if len(numeric) == 2 else ""
    yearless = len(numeric) == 1 and not _GIVEN_YEAR.search(folded[numeric[0][0] : numeric[0][1]])
    return CalendarDays(
        ordered,
        bool(invalid),
        bool(relative),
        "".join(rest),
        separator,
        yearless,
        frozenset(releases),
    )


def read_dates(text: str, written_at: datetime) -> DateReading:
    """Find every date a fact names and whether it recurs.

    Parameters
    ----------
    text
        The fact's sentence. Any string; only the first `MAX_SCANNED_CHARS`
        characters are read.
    written_at
        When the source message was written (timezone-aware); anchors relative
        words and years left out.

    Returns
    -------
    DateReading
        Never raises on any string.

    Raises
    ------
    ValueError
        If `written_at` is naive.
    """
    if written_at.tzinfo is None:
        raise ValueError("written_at must be timezone-aware")
    original = text[:MAX_SCANNED_CHARS]
    folded = fold_calendar_text(original)
    written = written_at.date()
    recurring = RECURRING.search(folded) is not None

    positioned: list[tuple[int, FoundDate]] = []
    for start, end, value in _numeric_dates(folded, written):
        positioned.append((start, _literal(folded, start, end, value)))
    for start, value, lasting in _relative_dates(original, folded, written):
        positioned.append((start, FoundDate(value, lasting)))
    positioned.sort(key=lambda item: item[0])
    unique: dict[FoundDate, None] = {}
    for _, found in positioned:
        unique.setdefault(found, None)
    return DateReading(dates=tuple(unique), recurring=recurring)


def is_past_event(text: str, *, written_at: datetime, today: date) -> bool:
    """Report whether every event date a fact names is over.

    Parameters
    ----------
    text
        The fact's sentence.
    written_at
        When its source message was written (timezone-aware).
    today
        The current UTC date.

    Returns
    -------
    bool
        True only when the fact names at least one event date, has no
        recurring marker, and every event date lies more than
        `PAST_GRACE_DAYS` before `today`.
    """
    reading = read_dates(text, written_at)
    if reading.recurring:
        return False
    event_dates = reading.event_dates
    if not event_dates:
        return False
    # The event day is day zero. One full UTC day of grace makes d+2 the
    # first eligible scan. Subtract dates to stay safe at date.min/max.
    return (today - max(event_dates)).days > PAST_GRACE_DAYS


def last_event_date(text: str, *, written_at: datetime) -> date | None:
    """Return the latest event date a non-recurring fact names, or None.

    Parameters
    ----------
    text
        The fact's sentence.
    written_at
        When its source message was written (timezone-aware).

    Returns
    -------
    date or None
        None for a recurring fact or one without an event date.
    """
    reading = read_dates(text, written_at)
    if reading.recurring or not reading.event_dates:
        return None
    return max(reading.event_dates)


_LETTERS: Final = re.compile("[a-z]+")
_MONTH_WORDS: Final = frozenset(ordinal + month for ordinal in ("", *_ORDINALS) for month in MONTHS)
_DIGIT: Final = re.compile(r"\d")
_NUMERIC_SHAPE: Final = re.compile(r"\d[-./]\d|\d\s*[月월]")


def _could_name_date(text: str) -> bool:
    """Check necessary conditions before parsing an entire welcome archive.

    Notes
    -----
    Every supported absolute date includes a digit. Numeric forms use
    a separator or month suffix. A named month must occur as a folded
    letter run, possibly joined to an ordinal (1erjanvier). Rule out
    non-members in one pass before trying the two anchored grammars.
    """
    return bool(
        _DIGIT.search(text)
        and (
            _NUMERIC_SHAPE.search(text)
            or (
                not _MONTH_WORDS.isdisjoint(_LETTERS.findall(text))
                and (_DAY_MONTH.search(text) or _MONTH_DAY.search(text))
            )
        )
    )


# Polish "do" denotes a cutoff before a weekday. English "do" by
# itself supplies no timing evidence ("we do register on Monday").
_DEADLINE: Final = re.compile(
    rf"\b(?:by|until|bis|hasta|ate|jusqu|kadar)\b|\bdo\s+(?=(?:{WEEKDAY_ALTERNATION})\b)|まで|까지"
)
_NAMED_WEEKDAY: Final = re.compile(
    rf"\b(?:{WEEKDAY_ALTERNATION})s?\b"
    rf"|[{JA_WEEKDAYS}]曜|[{KO_WEEKDAYS}]요일"
)


def weekday_deadline(folded: str) -> bool:
    """Identify a weekday cutoff in an already normalized instruction.

    Notes
    -----
    A standing reporting rule can say "by Tuesday" every week. Resolving
    an explicit calendar date or relative qualifier still takes priority.
    """
    return bool(_NAMED_WEEKDAY.search(folded) and _DEADLINE.search(folded))


def added_calendar_date(source: str, candidate: str, *, written_at: datetime) -> bool:
    """Detect an invented calendar date for a standing weekday.

    Notes
    -----
    A timestamp anchors "this Thursday" or "tomorrow". It cannot tell
    which week a bare deadline or recurring schedule belongs to. Leave
    other temporal arithmetic to the independent verifier.
    """
    proposal = fold_calendar_text(candidate[:MAX_SCANNED_CHARS])
    if not _could_name_date(proposal) or not _numeric_dates(proposal, written_at.date()):
        return False
    original = fold_calendar_text(source[:MAX_SCANNED_CHARS])
    if not _NAMED_WEEKDAY.search(original):
        return False
    reading = read_dates(source, written_at)
    return not reading.dates and (reading.recurring or bool(_DEADLINE.search(original)))


# Welcome cards only need to know whether a day is relative. These are
# the very same grammars as _relative_dates, without resolving each hit.
_RELATIVE_MARKERS: Final = (
    *(pattern for pattern, _ in _RELATIVE_DAYS),
    _NEXT_WEEKDAY,
    _THIS_WEEKDAY,
    _JA_THIS_WEEKDAY,
    _KO_THIS_WEEKDAY,
)
# Each alternative in _NAMED_WEEK names the week explicitly.
_WEEK: Final = re.compile(r"week|woche|semana|semaine|hafta|tydzien|tygodni|週|주")


def current_for_welcome(text: str, *, written_at: datetime, today: date) -> bool:
    """Check that the original wording is still safe to repeat verbatim.

    Notes
    -----
    Yesterday's "tomorrow" can name today's event but is already misleading
    in a new message. Keep stable recurrences and lasting start dates. The
    review grace period does not extend an event's advertised lifetime.
    """
    if written_at.tzinfo is None:
        raise ValueError("written_at must be timezone-aware")
    original = text[:MAX_SCANNED_CHARS]
    folded = (
        normalize_hours(original.lower()) if original.isascii() else fold_calendar_text(original)
    )
    anchor = written_at.date()
    if anchor != today:
        if any(pattern.search(folded) for pattern in _RELATIVE_MARKERS):
            return False
        # These two words can mean morning. Only those need disambiguation.
        if ("manana" in folded or "morgen" in folded) and _relative_dates(
            folded.replace("manana", "mañana"), folded, anchor
        ):
            return False
        # A following week remains in the future until Monday. A weekday
        # this week may already have passed within the source week.
        if _WEEK.search(folded):
            for marker in _NAMED_WEEK.finditer(" ".join(folded.split())):
                if marker["following"] is None or monday(anchor) != monday(today):
                    return False
    if not _could_name_date(folded):
        return True
    numeric = sorted(_numeric_dates(folded, anchor))
    if not numeric:
        return True
    if RECURRING.search(folded):
        # A first meeting or an anniversary does not end a standing rule.
        # An explicit terminal date or a closed range does.
        previous = None
        for start, end, day in numeric:
            bound = _literal(folded, start, end, day).period_end
            if previous is not None:
                bound |= bool(RANGE_SEPARATOR.fullmatch(folded[previous:start].strip()))
            if bound and day < today:
                return False
            previous = end
        return True
    days = (day for start, end, day in numeric if not _is_lasting(folded, start, end))
    return max(days, default=today) >= today
