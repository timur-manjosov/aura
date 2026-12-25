"""Stufe 6a: the monthly AI-answer quota, its calendar and the 1,000-character cut.

The quota is a third ceiling inside /lyvure-ask's one guarded INSERT, so the
race tests use real asyncio.gather on one connection and on several
connections to one database file -- the statement, not a Python lock, must
hold the line. Proactive posts count against the same month.
"""

from __future__ import annotations

import asyncio
import unicodedata
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import aiosqlite
import pytest

from lyvure.db.ask_state import (
    AskCallAttempt,
    AskCallOutcome,
    count_month_answers,
    try_acquire_ask_call_slot,
)
from lyvure.db.proactive_posts import count_proactive_posts, record_proactive_post
from lyvure.db.repository import init_schema
from lyvure.plans.calendar import month_window, next_day_start
from lyvure.plans.text_limit import ELLIPSIS, cut_message

GUILD = 100000000000000001
OTHER = 200000000000000002
ALICE = 111
BOB = 222
NOON = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


async def _acquire(
    conn: aiosqlite.Connection,
    *,
    guild_id: int = GUILD,
    user_id: int = ALICE,
    guild_cap: int = 1000,
    user_cap: int | None = 1000,
    month_cap: int = 3,
    now: datetime = NOON,
) -> AskCallAttempt:
    window = month_window(now)
    return await try_acquire_ask_call_slot(
        conn,
        guild_id=guild_id,
        user_id=user_id,
        guild_cap=guild_cap,
        user_cap=user_cap,
        now=now,
        month_cap=month_cap,
        month_days=(window.first_day, window.last_day),
    )


def _month(conn: aiosqlite.Connection, now: datetime = NOON) -> asyncio.Future[int]:
    window = month_window(now)
    return asyncio.ensure_future(
        count_month_answers(
            conn, guild_id=GUILD, first_day=window.first_day, last_day=window.last_day
        )
    )


class TestTheCalendar:
    @pytest.mark.parametrize(
        ("moment", "first", "last", "resets"),
        [
            (datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC), "2026-12-01", "2026-12-31", 2027),
            (datetime(2027, 1, 1, 0, 0, 0, tzinfo=UTC), "2027-01-01", "2027-01-31", 2027),
            (datetime(2028, 2, 29, 12, 0, tzinfo=UTC), "2028-02-01", "2028-02-29", 2028),
            (datetime(2027, 2, 28, 23, 59, 59, tzinfo=UTC), "2027-02-01", "2027-02-28", 2027),
        ],
    )
    def test_month_boundaries(self, moment: datetime, first: str, last: str, resets: int) -> None:
        window = month_window(moment)
        assert (window.first_day, window.last_day) == (first, last)
        assert window.resets_at.year == resets
        assert window.resets_at.day == 1
        assert window.resets_at.hour == 0
        assert window.starts_at <= moment < window.resets_at

    def test_another_offset_is_read_as_utc(self) -> None:
        # 00:30 on 1 January in UTC+2 is still December in UTC.
        moment = datetime(2027, 1, 1, 0, 30, tzinfo=timezone(timedelta(hours=2)))
        assert month_window(moment).first_day == "2026-12-01"

    def test_naive_times_are_refused(self) -> None:
        with pytest.raises(ValueError):
            month_window(datetime(2026, 12, 17))
        with pytest.raises(ValueError):
            next_day_start(datetime(2026, 12, 17))

    def test_the_next_day_starts_at_midnight_utc(self) -> None:
        assert next_day_start(datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)) == datetime(
            2027, 1, 1, tzinfo=UTC
        )


class TestTheMonthCap:
    async def test_the_cap_holds_and_is_reported(self, conn: aiosqlite.Connection) -> None:
        outcomes = [(await _acquire(conn, user_id=uid)).outcome for uid in range(1, 5)]
        assert outcomes == [AskCallOutcome.GRANTED] * 3 + [AskCallOutcome.MONTH_CAP_REACHED]
        attempt = await _acquire(conn, user_id=9)
        assert (attempt.month_count, attempt.month_cap) == (3, 3)
        assert await _month(conn) == 3

    async def test_proactive_posts_count_against_the_same_month(
        self, conn: aiosqlite.Connection
    ) -> None:
        await record_proactive_post(conn, guild_id=GUILD, now=NOON)
        await record_proactive_post(conn, guild_id=GUILD, now=NOON)
        assert (await _acquire(conn)).outcome is AskCallOutcome.GRANTED
        assert (await _acquire(conn)).outcome is AskCallOutcome.MONTH_CAP_REACHED

    async def test_the_month_is_reported_before_the_day_and_the_member(
        self, conn: aiosqlite.Connection
    ) -> None:
        for _ in range(3):
            await _acquire(conn, guild_cap=3, user_cap=3)
        attempt = await _acquire(conn, guild_cap=3, user_cap=3)
        assert attempt.outcome is AskCallOutcome.MONTH_CAP_REACHED

    async def test_another_guild_has_its_own_month(self, conn: aiosqlite.Connection) -> None:
        for _ in range(3):
            await _acquire(conn)
        assert (await _acquire(conn, guild_id=OTHER)).outcome is AskCallOutcome.GRANTED

    async def test_a_new_month_starts_at_midnight_utc(self, conn: aiosqlite.Connection) -> None:
        last_second = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
        for _ in range(3):
            await _acquire(conn, now=last_second)
        assert (await _acquire(conn, now=last_second)).outcome is (AskCallOutcome.MONTH_CAP_REACHED)
        new_year = datetime(2027, 1, 1, tzinfo=UTC)
        assert (await _acquire(conn, now=new_year)).outcome is AskCallOutcome.GRANTED

    async def test_a_clock_turned_back_gives_nothing_back(self, conn: aiosqlite.Connection) -> None:
        for _ in range(3):
            await _acquire(conn)
        earlier_same_month = NOON - timedelta(days=10)
        assert (await _acquire(conn, now=earlier_same_month)).outcome is (
            AskCallOutcome.MONTH_CAP_REACHED
        )

    async def test_a_zero_cap_grants_nothing(self, conn: aiosqlite.Connection) -> None:
        assert (await _acquire(conn, month_cap=0)).outcome is AskCallOutcome.MONTH_CAP_REACHED
        assert await _month(conn) == 0

    async def test_a_lower_cap_after_a_downgrade_refuses_without_error(
        self, conn: aiosqlite.Connection
    ) -> None:
        for _ in range(5):
            await _acquire(conn, month_cap=750)
        attempt = await _acquire(conn, month_cap=3)
        assert attempt.outcome is AskCallOutcome.MONTH_CAP_REACHED
        assert attempt.month_count == 5

    async def test_a_higher_cap_after_an_upgrade_applies_at_once(
        self, conn: aiosqlite.Connection
    ) -> None:
        for _ in range(3):
            await _acquire(conn)
        assert (await _acquire(conn, month_cap=750)).outcome is AskCallOutcome.GRANTED

    @pytest.mark.parametrize("cap", [-1, 10**12])
    async def test_an_impossible_cap_is_refused(self, conn: aiosqlite.Connection, cap: int) -> None:
        with pytest.raises(ValueError):
            await _acquire(conn, month_cap=cap)

    async def test_a_cap_without_its_month_is_refused(self, conn: aiosqlite.Connection) -> None:
        with pytest.raises(ValueError):
            await try_acquire_ask_call_slot(
                conn,
                guild_id=GUILD,
                user_id=ALICE,
                guild_cap=10,
                user_cap=5,
                now=NOON,
                month_cap=3,
            )

    async def test_a_naive_time_is_refused(self, conn: aiosqlite.Connection) -> None:
        with pytest.raises(ValueError):
            await try_acquire_ask_call_slot(
                conn,
                guild_id=GUILD,
                user_id=ALICE,
                guild_cap=10,
                user_cap=5,
                now=datetime(2026, 12, 17, 12),
                month_cap=3,
                month_days=("2026-12-01", "2026-12-31"),
            )

    async def test_without_a_month_cap_nothing_is_counted_for_it(
        self, conn: aiosqlite.Connection
    ) -> None:
        attempt = await try_acquire_ask_call_slot(
            conn, guild_id=GUILD, user_id=ALICE, guild_cap=10, user_cap=5, now=NOON
        )
        assert attempt.outcome is AskCallOutcome.GRANTED
        assert attempt.month_cap is None


class TestConcurrency:
    @pytest.mark.parametrize(
        ("caps", "expected"),
        [
            ({"month_cap": 5, "guild_cap": 1000, "user_cap": None}, 5),
            ({"month_cap": 1000, "guild_cap": 5, "user_cap": None}, 5),
        ],
    )
    async def test_one_slot_left_is_given_once(
        self, conn: aiosqlite.Connection, caps: dict[str, int | None], expected: int
    ) -> None:
        for uid in range(expected - 1):
            await _acquire(conn, user_id=uid + 1000, **caps)  # type: ignore[arg-type]
        attempts = await asyncio.gather(
            *(_acquire(conn, user_id=uid, **caps) for uid in range(50))  # type: ignore[arg-type]
        )
        granted = [a for a in attempts if a.outcome is AskCallOutcome.GRANTED]
        assert len(granted) == 1

    async def test_a_members_last_slot_is_given_once(self, conn: aiosqlite.Connection) -> None:
        for _ in range(4):
            await _acquire(conn, user_cap=5, month_cap=1000)
        attempts = await asyncio.gather(
            *(_acquire(conn, user_cap=5, month_cap=1000) for _ in range(30))
        )
        assert sum(a.outcome is AskCallOutcome.GRANTED for a in attempts) == 1
        assert {a.outcome for a in attempts} == {
            AskCallOutcome.GRANTED,
            AskCallOutcome.USER_CAP_REACHED,
        }

    async def test_many_members_never_pass_the_month(self, conn: aiosqlite.Connection) -> None:
        attempts = await asyncio.gather(
            *(_acquire(conn, user_id=uid, month_cap=7) for uid in range(200))
        )
        assert sum(a.outcome is AskCallOutcome.GRANTED for a in attempts) == 7
        assert await _month(conn) == 7

    async def test_separate_connections_cannot_pass_the_month(self, tmp_path: Path) -> None:
        path = tmp_path / "lyvure.db"
        setup = await aiosqlite.connect(path)
        await init_schema(setup)
        await setup.close()
        connections = [await aiosqlite.connect(path, timeout=30) for _ in range(6)]
        try:
            attempts = await asyncio.gather(
                *(_acquire(connections[i % 6], user_id=i, month_cap=4) for i in range(36))
            )
        finally:
            for connection in connections:
                await connection.close()
        assert sum(a.outcome is AskCallOutcome.GRANTED for a in attempts) == 4


class TestProactivePosts:
    async def test_posts_are_counted_per_guild_and_month(self, conn: aiosqlite.Connection) -> None:
        await record_proactive_post(conn, guild_id=GUILD, now=NOON)
        await record_proactive_post(conn, guild_id=OTHER, now=NOON)
        await record_proactive_post(conn, guild_id=GUILD, now=datetime(2027, 1, 1, tzinfo=UTC))
        assert (
            await count_proactive_posts(
                conn, guild_id=GUILD, first_day="2026-12-01", last_day="2026-12-31"
            )
            == 1
        )

    async def test_a_naive_time_is_refused(self, conn: aiosqlite.Connection) -> None:
        with pytest.raises(ValueError):
            await record_proactive_post(conn, guild_id=GUILD, now=datetime(2026, 12, 17))


def _is_valid_text(text: str) -> bool:
    text.encode("utf-8")  # raises on a lone surrogate
    return True


class TestTheCharacterCut:
    def test_short_text_is_untouched(self) -> None:
        assert cut_message("hello", 1000) == "hello"
        assert cut_message("", 1000) == ""
        assert cut_message("x" * 1000, 1000) == "x" * 1000

    def test_the_ellipsis_is_counted(self) -> None:
        cut = cut_message("x" * 1001, 1000)
        assert len(cut) == 1000
        assert cut.endswith(ELLIPSIS)

    def test_huge_input(self) -> None:
        cut = cut_message("ab" * 5_000_000, 1000)
        assert len(cut) == 1000

    @pytest.mark.parametrize("position", range(990, 1003))
    def test_a_combining_mark_is_never_separated(self, position: int) -> None:
        text = "a" * position + "e\u0301" * 20
        cut = cut_message(text, 1000)
        assert len(cut) <= 1000
        body = cut.removesuffix(ELLIPSIS)
        assert text.startswith(body)
        assert unicodedata.category(text[len(body)]) != "Mn"

    @pytest.mark.parametrize("position", range(995, 1002))
    def test_a_surrogate_pair_or_emoji_sequence_is_never_split(self, position: int) -> None:
        family = "\U0001f468\u200d\U0001f469\u200d\U0001f467"
        flag = "\U0001f1e9\U0001f1ea"
        text = "a" * position + (family + flag + "\U0001f44d\U0001f3fd") * 10
        cut = cut_message(text, 1000)
        assert len(cut) <= 1000
        assert _is_valid_text(cut)
        body = cut.removesuffix(ELLIPSIS)
        assert not body.endswith("\u200d")
        # A flag is two regional indicators; an odd number at the end means a split.
        trailing = len(body) - len(body.rstrip("\U0001f1e9\U0001f1ea"))
        assert trailing % 2 == 0

    def test_a_lone_surrogate_never_reaches_the_prompt(self) -> None:
        cut = cut_message("a" * 999 + "\ud800" + "b" * 10, 1000)
        assert _is_valid_text(cut)

    @pytest.mark.parametrize("special", ["\u200b", "\u200f", "\u202e", "\ufeff"])
    def test_zero_width_and_direction_marks_are_ordinary_characters(self, special: str) -> None:
        cut = cut_message((special + "a") * 1000, 1000)
        assert len(cut) == 1000
        assert _is_valid_text(cut)

    @pytest.mark.parametrize("limit", [0, -1])
    def test_an_impossible_limit_is_refused(self, limit: int) -> None:
        with pytest.raises(ValueError):
            cut_message("text", limit)
