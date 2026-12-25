"""Bound welcome selection work without broadening temporal eligibility."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from discord.utils import time_snowflake

from lyvure.care import dates
from lyvure.db.connection import utc_iso
from lyvure.onboarding import builder
from tests.offline_storage import LocalStore, local_store  # noqa: F401

_GUILD = 10
_ISSUED = datetime(2031, 1, 1, 20, tzinfo=UTC)
_NOW = _ISSUED + timedelta(days=14)
_ROWS = 231
_CURRENT = (
    "Meet every Wednesday in the library.",
    "Visits in May are possible.",
    "All helpers submit their choices in March.",
    "毎月第３木曜日に集まります。",
    "월요일에는 체육관을 엽니다.",
    "The group has 99 seats.",
)
_EXPIRED = (
    "El ensayo es mañana.",
    "Torneio em 3 de janeiro de 2031.",
    "Treffen am 4.1.2031.",
    "Rencontre le 1erjanvier.",
    "Atölye 5 Ocak tarihinde.",
    "Próba ２ stycznia.",
    "練習は１月５日です。",
    "모임은 이번 주 목요일입니다.",
    "On January 8, check in at reception.",
    "Tomorrow the doors open at 12.",
)


@pytest.mark.parametrize("limit", [0, 5, _ROWS])
async def test_hydrate_only_shown_facts_with_exact_omission_count(
    store: LocalStore, limit: int
) -> None:
    """Recently approved wording still refers to its old source time."""
    async with store.open() as db:
        current = [f"Club {i}. {_CURRENT[i % len(_CURRENT)]}" for i in range(_ROWS)]
        await db.executemany(
            """INSERT INTO facts(guild_id,channel_id,message_id,content,embedding,created_at)
               VALUES (?,2,?,?,X'',?)""",
            (
                (_GUILD, time_snowflake(_ISSUED) + i, text, utc_iso(_NOW))
                for i, text in enumerate([*current, *_EXPIRED])
            ),
        )
        await db.commit()
        with patch.object(builder, "summary_fact", wraps=builder.summary_fact) as hydrate:
            content = await builder.build_onboarding_content(
                db, guild_id=_GUILD, limit=limit, today=_NOW.date()
            )
        assert content.total_eligible == _ROWS
        assert content.omitted_count == _ROWS - limit
        assert [f.content for f in content.other] == list(reversed(current))[:limit]
        assert hydrate.call_count == content.shown_count


def test_a_month_or_an_ordinary_count_alone_needs_no_literal_date_walk() -> None:
    """Calendar words alone do not form day/month evidence."""
    with patch.object(dates, "_numeric_dates", wraps=dates._numeric_dates) as parse:
        for text in _CURRENT:
            assert dates.current_for_welcome(text, written_at=_ISSUED, today=_NOW.date())
        assert not parse.call_count


def test_undated_archive_does_not_resolve_days_or_scan_month_dictionaries() -> None:
    """An ordinary room number provides neither a relative day nor a month name."""
    with (
        patch.object(dates, "_relative_dates", wraps=dates._relative_dates) as resolve,
        patch.object(dates, "_MONTH_DAY", wraps=dates._MONTH_DAY) as first,
        patch.object(dates, "_DAY_MONTH", wraps=dates._DAY_MONTH) as last,
    ):
        for text in ("Office 17 has 4 desks.", "Salón 42", "部屋３", "모임은 ５층"):
            assert dates.current_for_welcome(text, written_at=_ISSUED, today=_NOW.date())
        assert resolve.call_count == first.search.call_count == last.search.call_count == 0


def test_every_month_spelling_still_reaches_the_calendar_parser() -> None:
    """The quick check must admit compact and spaced names in either order."""
    for name in dates.MONTHS:
        for form in (
            f"{name} 2",
            f"2 de {name}",
            f"2.{name}",
            *(f"2{ordinal}{name}" for ordinal in ("", "er", "nd", "th", "st", "rd", "º", "o")),
        ):
            folded = dates.fold_calendar_text(form)
            assert dates._numeric_dates(folded, _ISSUED.date()), form
            assert dates._could_name_date(folded), form


@pytest.mark.parametrize(
    "text",
    [
        "This Wednesday",
        "next week",
        "am kommenden Freitag",
        "nächste Woche",
        "este jueves",
        "la semana que viene",
        "nesta sexta",
        "semana passada",
        "ce vendredi",
        "la semaine prochaine",
        "bu salı",
        "gelecek haftaki",
        "w przyszły piątek",
        "zeszłego tygodnia",
        "今週の金曜日",
        "来週",
        "이번 주 일요일",
        "다음 주부터",
        "Morgen",
        "mañana",
        "오늘",
        "明日",
    ],
)
def test_welcome_rejects_relative_words_from_another_week(text: str) -> None:
    assert not dates.current_for_welcome(text, written_at=_ISSUED, today=_NOW.date())
