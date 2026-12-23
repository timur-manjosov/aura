"""Bound welcome selection work without broadening temporal eligibility."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from discord.utils import time_snowflake

from aura.care import dates
from aura.db.connection import utc_iso
from aura.onboarding import builder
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
