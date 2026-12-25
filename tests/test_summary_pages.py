"""Large, vector-free reads should yield the writer and return one revision."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any
from unittest.mock import patch

import aiosqlite
import pytest

from lyvure.db import care, summary_facts
from lyvure.db.connection import connection_lock
from lyvure.db.deletion import forget_fact
from tests.db_observers import watch_progress
from tests.offline_storage import LocalStore, local_store  # noqa: F401

_GUILD = 7
_PAGE = 4
_DATES = ("2030-01-03T00:00:00Z", "2030-01-01T00:00:00Z", "2030-01-02T00:00:00Z")
type _Row = tuple[int, str, str]


async def _seed(db: aiosqlite.Connection, size: int, *, same_day: bool = False) -> list[_Row]:
    """Mix tied dates, out-of-order approvals and gaps between a guild's IDs."""
    data = [
        (2 * i, f"Room {i}", _DATES[0 if same_day else i % len(_DATES)]) for i in range(1, size + 1)
    ]
    await db.executemany(
        """INSERT INTO facts(id,guild_id,channel_id,message_id,content,embedding,created_at)
           VALUES(?,?,1,1,?,x'00',?)""",
        ((key + n, _GUILD + n, text, when) for key, text, when in data for n in (0, 1)),
    )
    await db.commit()
    return data


async def _read(db: aiosqlite.Connection, welcome: bool) -> object:
    if welcome:
        rows = await summary_facts.welcome_facts(db, _GUILD)
        return [(row[0], row[4], row[7]) for row in rows]
    return await care.active_fingerprint(db, guild_id=_GUILD)


def _expected(rows: list[_Row], welcome: bool) -> object:
    if welcome:
        return sorted(rows, key=lambda row: (row[2], row[0]), reverse=True)
    return len(rows), care.facts_digest([(key, text) for key, text, _ in rows])


@pytest.mark.parametrize("welcome", [True, False])
@pytest.mark.parametrize("tail", [0, 1, _PAGE - 1])
async def test_active_texts_yield_between_indexed_pages(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, welcome: bool, tail: int
) -> None:
    monkeypatch.setattr(summary_facts, "_PAGE", _PAGE)
    async with store.open() as db:
        data = await _seed(db, 3 * _PAGE + tail)
        lock = connection_lock(db)
        fetch = db.execute_fetchall
        release = lock.release
        sizes: list[int] = []
        moved = 0

        async def sample(sql: str, parameters: Iterable[Any] = ()) -> Iterable[Any]:
            nonlocal moved
            rows = list(await fetch(sql, parameters))
            if "content" in sql:
                assert "embedding" not in sql and lock.locked()
                moved += len(rows)
            return rows

        def released() -> None:
            nonlocal moved
            if moved:
                sizes.append(moved)
                moved = 0
            release()

        with patch.object(db, "execute_fetchall", sample), patch.object(lock, "release", released):
            assert await _read(db, welcome) == _expected(data, welcome)
        assert sum(sizes) == len(data)
        assert max(sizes) == _PAGE


@pytest.mark.parametrize("welcome", [True, False])
@pytest.mark.parametrize("external", [False, True])
async def test_withdrawal_during_a_projection_restarts_the_read(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, welcome: bool, external: bool
) -> None:
    """A fact already transferred in page one disappears before the next page."""
    monkeypatch.setattr(summary_facts, "_PAGE", _PAGE)
    async with store.open() as db, store.open() as other:
        data = await _seed(db, 3 * _PAGE, same_day=True)
        victim = data.pop(-1 if welcome else 0)
        fetch = db.execute_fetchall
        first, queued = asyncio.Event(), asyncio.Event()

        async def hold(sql: str, parameters: Iterable[Any] = ()) -> Iterable[Any]:
            rows = list(await fetch(sql, parameters))
            if "content" in sql and not first.is_set():
                first.set()
                await queued.wait()
            return rows

        with patch.object(db, "execute_fetchall", hold):
            async with asyncio.TaskGroup() as group:
                read = group.create_task(_read(db, welcome))
                await first.wait()
                if not external:
                    queued.set()
                try:
                    await forget_fact(other if external else db, guild_id=_GUILD, fact_id=victim[0])
                finally:
                    queued.set()
        assert read.result() == _expected(data, welcome)


@pytest.mark.parametrize("same_day", [True, False])
async def test_seek_cost_does_not_grow_with_the_number_of_earlier_pages(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, same_day: bool
) -> None:
    """Long runs of identical timestamps need a seek on both date and ID."""
    page, size, interval, per_row = 64, 4096, 100, 75
    monkeypatch.setattr(summary_facts, "_PAGE", page)
    async with store.open() as db:
        data = await _seed(db, size, same_day=same_day)
        steps = 0

        def progress() -> int:
            nonlocal steps
            steps += interval
            return 0

        async with watch_progress(db, progress, interval):
            assert await _read(db, True) == _expected(data, True)
        assert steps < per_row * size


@pytest.mark.parametrize("welcome", [True, False])
async def test_continuous_revisions_fall_back_to_one_statement(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, welcome: bool
) -> None:
    """Readers make bounded progress even when each first page changes."""
    monkeypatch.setattr(summary_facts, "_PAGE", _PAGE)
    async with store.open() as db, store.open() as writer:
        data = await _seed(db, 3 * _PAGE, same_day=True)
        fetch = db.execute_fetchall
        reads = 0

        async def change(sql: str, parameters: Iterable[Any] = ()) -> Iterable[Any]:
            nonlocal reads
            rows = list(await fetch(sql, parameters))
            if "content" in sql:
                reads += 1
                assert reads <= summary_facts._ATTEMPTS + 1
                if reads <= summary_facts._ATTEMPTS:
                    slot = -1 if welcome else 0
                    key, _, stamp = data[slot]
                    text = f"Updated room {reads}"
                    await writer.execute("UPDATE facts SET content=? WHERE id=?", (text, key))
                    await writer.commit()
                    data[slot] = (key, text, stamp)
            return rows

        with patch.object(db, "execute_fetchall", change):
            found = await _read(db, welcome)
        assert reads == summary_facts._ATTEMPTS + 1
        assert found == _expected(data, welcome)
