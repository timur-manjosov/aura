"""Knowledge-care rows obey the deletion rules, and a pre-6h database migrates (Stufe 6h)."""

from __future__ import annotations

import asyncio
import secrets
import sqlite3
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
import pytest

from lyvure.db.care import (
    PairVerdict,
    Resolution,
    ScanOutcome,
    ScanState,
    SuggestionDecisionError,
    SuggestionKind,
    SuggestionSource,
    accept_suggestion,
    dismiss_suggestion,
    open_suggestions,
    pair_digest,
    pair_verdicts,
    read_scan_state,
    record_pair_verdict,
    record_suggestion,
    try_acquire_care_call_slot,
    write_scan_state,
)
from lyvure.db.deletion import MemberDeletionMode, forget_fact, forget_member, purge_guild
from lyvure.db.repository import init_schema
from tests.privacy_data import (
    AFTER,
    BEFORE,
    GUILD_A,
    GUILD_B,
    MEMBER,
    MODERATOR,
    OTHER,
    REQUEST,
    add_fact,
    open_database,
)

CARE_TABLES = ("care_suggestions", "care_pair_verdicts", "care_calls", "care_scan_state")
NOW = datetime(2026, 9, 30, 12, tzinfo=UTC)  # before REQUEST: every row is inside its bound


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_database()
    yield connection
    await connection.close()


async def _count(conn: aiosqlite.Connection, table: str, guild_id: int | None = None) -> int:
    sql = f"SELECT COUNT(*) FROM {table}"
    parameters: tuple[object, ...] = ()
    if guild_id is not None:
        sql += " WHERE guild_id = ?"
        parameters = (guild_id,)
    async with conn.execute(sql, parameters) as cursor:
        row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _care_rows(
    conn: aiosqlite.Connection, guild_id: int, older: int, newer: int
) -> int | None:
    """Give one pair a stored verdict, a suggestion, a spent slot and a scan state."""
    digest = pair_digest(f"old {older}", f"new {newer}")
    await record_pair_verdict(
        conn,
        guild_id=guild_id,
        older_fact_id=older,
        newer_fact_id=newer,
        digest=digest,
        verdict=PairVerdict.SUPERSESSION,
        source=SuggestionSource.JUDGE,
        now=NOW,
    )
    # Preserve coverage of overlapping reviews from the original 6h schema.
    # New scans cannot create these rows through record_suggestion.
    async with conn.execute(
        """INSERT INTO care_suggestions
           (guild_id, kind, older_fact_id, newer_fact_id, pair_digest, source,
            status, created_at, reasoning)
           VALUES (?, 'replace', ?, ?, ?, 'judge', 'open', ?, 'invented')""",
        (guild_id, older, newer, digest, NOW.isoformat()),
    ) as cursor:
        suggestion = cursor.lastrowid
    await conn.commit()
    assert await try_acquire_care_call_slot(
        conn, guild_id=guild_id, daily_cap=10, care_daily_cap=10, now=NOW
    )
    await write_scan_state(
        conn,
        guild_id=guild_id,
        state=ScanState(
            facts_digest="d",
            scanned_day="2026-09-30",
            scanned_at=NOW.isoformat(),
            max_fact_id=newer,
            outcome=ScanOutcome.COMPLETE,
            failure_kind=None,
            pairs_waiting=0,
        ),
    )
    return suggestion


class TestForgetFact:
    async def test_the_facts_suggestions_and_verdicts_go_and_its_neighbours_stay(
        self, conn: aiosqlite.Connection
    ) -> None:
        old = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="old")
        new = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="new")
        third = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="x")
        await _care_rows(conn, GUILD_A, old, new)
        await _care_rows(conn, GUILD_A, new, third)

        await forget_fact(conn, guild_id=GUILD_A, fact_id=old)

        remaining = await open_suggestions(conn, guild_id=GUILD_A)
        assert [(s.older_fact_id, s.newer_fact_id) for s in remaining] == [(new, third)]
        verdicts = await pair_verdicts(conn, guild_id=GUILD_A)
        assert set(verdicts) == {(new, third)}

    async def test_a_decided_suggestion_of_the_fact_goes_too(
        self, conn: aiosqlite.Connection
    ) -> None:
        old = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="old")
        new = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="new")
        suggestion = await _care_rows(conn, GUILD_A, old, new)
        assert suggestion is not None
        await dismiss_suggestion(
            conn, guild_id=GUILD_A, suggestion_id=suggestion, resolved_by_id=MODERATOR, now=NOW
        )
        await forget_fact(conn, guild_id=GUILD_A, fact_id=new)
        assert await _count(conn, "care_suggestions") == 0

    async def test_a_fact_deleted_while_a_moderator_decides_refuses_the_decision(
        self, conn: aiosqlite.Connection
    ) -> None:
        old = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="old")
        new = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="new")
        suggestion = await _care_rows(conn, GUILD_A, old, new)
        assert suggestion is not None
        await forget_fact(conn, guild_id=GUILD_A, fact_id=old)
        with pytest.raises(SuggestionDecisionError):
            await accept_suggestion(
                conn,
                guild_id=GUILD_A,
                suggestion_id=suggestion,
                resolution=Resolution.RETIRE_OLDER,
                resolved_by_id=MODERATOR,
                now=NOW,
            )
        async with conn.execute("SELECT status FROM facts WHERE id = ?", (new,)) as cursor:
            row = await cursor.fetchone()
        assert row is not None and row[0] == "active"


class TestForgetMember:
    async def test_suggestions_on_the_members_facts_go(self, conn: aiosqlite.Connection) -> None:
        theirs = await add_fact(conn, guild_id=GUILD_A, author=MEMBER, when=BEFORE, content="m")
        other = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="o")
        another = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="p")
        await _care_rows(conn, GUILD_A, theirs, other)
        await _care_rows(conn, GUILD_A, other, another)

        counts = await forget_member(
            conn,
            user_id=MEMBER,
            guild_id=None,
            mode=MemberDeletionMode.DELETE_FACTS,
            before=REQUEST,
        )

        assert counts.rows["facts"] == 1
        remaining = await open_suggestions(conn, guild_id=GUILD_A)
        assert [(s.older_fact_id, s.newer_fact_id) for s in remaining] == [(other, another)]

    async def test_the_member_as_deciding_moderator_is_anonymized_only_for_them(
        self, conn: aiosqlite.Connection
    ) -> None:
        first = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="a")
        second = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="b")
        third = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="c")
        mine = await _care_rows(conn, GUILD_A, first, second)
        theirs = await _care_rows(conn, GUILD_A, second, third)
        assert mine is not None and theirs is not None
        await dismiss_suggestion(
            conn, guild_id=GUILD_A, suggestion_id=mine, resolved_by_id=MEMBER, now=NOW
        )
        await dismiss_suggestion(
            conn, guild_id=GUILD_A, suggestion_id=theirs, resolved_by_id=MODERATOR, now=NOW
        )

        await forget_member(
            conn,
            user_id=MEMBER,
            guild_id=None,
            mode=MemberDeletionMode.DELETE_FACTS,
            before=REQUEST,
        )

        async with conn.execute(
            "SELECT id, resolved_by_id FROM care_suggestions ORDER BY id"
        ) as cursor:
            rows = {row[0]: row[1] for row in await cursor.fetchall()}
        assert rows[mine] == 0 and rows[theirs] == MODERATOR
        assert MEMBER not in rows.values()


class TestPurgeGuild:
    async def test_every_care_row_of_the_server_goes_and_the_other_server_keeps_its_own(
        self, conn: aiosqlite.Connection
    ) -> None:
        for guild in (GUILD_A, GUILD_B):
            old = await add_fact(conn, guild_id=guild, author=OTHER, when=BEFORE, content="o")
            new = await add_fact(conn, guild_id=guild, author=OTHER, when=BEFORE, content="n")
            await _care_rows(conn, guild, old, new)

        await purge_guild(conn, guild_id=GUILD_A, before=REQUEST)

        for table in CARE_TABLES:
            assert await _count(conn, table, GUILD_A) == 0, table
            assert await _count(conn, table, GUILD_B) == 1, table
        assert await read_scan_state(conn, guild_id=GUILD_B) is not None

    async def test_a_suggestion_made_after_the_moment_survives_the_purge(
        self, conn: aiosqlite.Connection
    ) -> None:
        old = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=AFTER, content="o")
        new = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=AFTER, content="n")
        digest = pair_digest("o", "n")
        await record_suggestion(
            conn,
            guild_id=GUILD_A,
            kind=SuggestionKind.DUPLICATE,
            older_fact_id=old,
            newer_fact_id=new,
            digest=digest,
            source=SuggestionSource.CODE,
            now=AFTER,
        )
        await purge_guild(conn, guild_id=GUILD_A, before=REQUEST)
        assert await _count(conn, "care_suggestions", GUILD_A) == 1


def _pre_6h_database(path: Path) -> tuple[int, int]:
    """Build today's schema with two facts, then take the 6h tables away again."""

    async def build() -> tuple[int, int]:
        conn = await open_database(str(path))
        first = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="a")
        second = await add_fact(conn, guild_id=GUILD_A, author=OTHER, when=BEFORE, content="b")
        await conn.commit()
        await conn.close()
        return first, second

    ids = asyncio.run(build())
    raw = sqlite3.connect(path)
    for table in CARE_TABLES:
        raw.execute(f"DROP TABLE {table}")
    raw.commit()
    raw.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    raw.close()
    return ids


@pytest.mark.parametrize("encrypted", [False, True])
def test_a_pre_6h_database_migrates_without_losing_a_row(tmp_path: Path, encrypted: bool) -> None:
    from lyvure.db.encryption import connect_database

    plain = tmp_path / "plain.db"
    first, second = _pre_6h_database(plain)
    target, key = plain, None
    if encrypted:
        pytest.importorskip("sqlcipher3")
        from lyvure.db.encryption import export_encrypted

        key = secrets.token_hex(32)
        target = tmp_path / "encrypted.db"
        export_encrypted(plain, target, key)

    async def migrate() -> tuple[set[str], int, list[tuple[int, int | None]]]:
        conn = await connect_database(str(target), key)
        try:
            for _ in range(2):  # every start runs it; the second must change nothing
                await init_schema(conn)
            async with conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ) as cursor:
                tables = {row[0] for row in await cursor.fetchall()}
            async with conn.execute("SELECT COUNT(*) FROM facts") as cursor:
                row = await cursor.fetchone()
            assert row is not None
            await _care_rows(conn, GUILD_A, first, second)
            suggestions = [
                (s.older_fact_id, s.newer_fact_id)
                for s in await open_suggestions(conn, guild_id=GUILD_A)
            ]
            return tables, int(row[0]), suggestions
        finally:
            await conn.close()

    tables, facts, suggestions = asyncio.run(migrate())
    assert set(CARE_TABLES) <= tables
    assert facts == 2
    assert suggestions == [(first, second)]
