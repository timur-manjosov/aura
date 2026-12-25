"""An index can yield the writer without serving a mixture of revisions."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any
from unittest.mock import patch

import aiosqlite
import numpy as np
import pytest

from lyvure import vector_index
from lyvure.db.connection import connection_lock
from lyvure.db.deletion import forget_fact
from lyvure.vector_index import active_index
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.test_vector_cache import _fact, _vector

_GUILD = 7
_WIDTH = 4
_WINDOW = 4
_STAMP = "2030-01-01T00:00:00Z"


async def _seed(db: aiosqlite.Connection, count: int) -> list[int]:
    """Leave holes between the IDs and one variant per selected fact."""
    ids: list[int] = []
    for _ in range(count):
        await _fact(db, _GUILD + 1)
        fact = await _fact(db, _GUILD)
        ids.append(fact.id)
        await db.execute(
            "INSERT INTO fact_variants(fact_id,content,embedding,created_at) VALUES(?,?,?,?)",
            (fact.id, "Alternative", _vector(1, 0), _STAMP),
        )
        await db.commit()
    return ids


@pytest.mark.parametrize("tail", [0, 1, _WINDOW - 1])
async def test_index_moves_both_sources_in_bounded_writer_turns(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, tail: int
) -> None:
    monkeypatch.setattr(vector_index, "_PAGE", _WINDOW)
    async with store.open() as db:
        ids = await _seed(db, _WINDOW * 2 + tail)
        lock = connection_lock(db)
        fetch = db.execute_fetchall
        release = lock.release
        sizes: list[int] = []
        moved = 0

        async def sample(sql: str, parameters: Iterable[Any] = ()) -> Iterable[Any]:
            nonlocal moved
            rows = list(await fetch(sql, parameters))
            if "embedding" in sql:
                assert lock.locked()
                moved += len(rows)
            return rows

        def released() -> None:
            nonlocal moved
            if moved:
                sizes.append(moved)
                moved = 0
            release()

        with patch.object(db, "execute_fetchall", sample), patch.object(lock, "release", released):
            index = await active_index(db, _GUILD, _WIDTH)
        assert [f.id for f in index.facts] == ids
        assert list(index.scores(np.array([1, 0, 0, 0]))) == [1] * len(ids)
        assert sum(sizes) == len(ids) * 2
        assert max(sizes) <= _WINDOW
        assert len(sizes) == 2 * ((len(ids) + _WINDOW - 1) // _WINDOW)


@pytest.mark.parametrize("external", [False, True])
async def test_withdrawal_between_pages_discards_partial_results(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, external: bool
) -> None:
    """A later page must never legitimize an earlier, withdrawn fact."""
    monkeypatch.setattr(vector_index, "_PAGE", _WINDOW)
    async with store.open() as db, store.open() as other:
        ids = await _seed(db, _WINDOW * 2 + 1)
        fetch = db.execute_fetchall
        writer_waiting, read_started = asyncio.Event(), asyncio.Event()
        transfers: list[int] = []

        async def hold(sql: str, parameters: Iterable[Any] = ()) -> Iterable[Any]:
            rows = list(await fetch(sql, parameters))
            if "embedding" in sql:
                transfers.append(len(rows))
                if not read_started.is_set():
                    read_started.set()
                    await writer_waiting.wait()
            return rows

        with patch.object(db, "execute_fetchall", hold):
            async with asyncio.TaskGroup() as group:
                read = group.create_task(active_index(db, _GUILD, _WIDTH))
                await read_started.wait()
                if not external:
                    writer_waiting.set()
                try:
                    await forget_fact(other if external else db, guild_id=_GUILD, fact_id=ids[-1])
                finally:
                    writer_waiting.set()
        index = read.result()
        assert [f.id for f in index.facts] == ids[:-1]
        assert len(index.matrix) == 2 * (len(ids) - 1)
        assert await active_index(db, _GUILD, _WIDTH) is index
        assert transfers[0] == _WINDOW
        if not external:
            # One in-flight page may finish. The local trigger then
            # prevents work on the rest of the abandoned revision.
            assert sum(transfers) <= 2 * _WINDOW + len(index.matrix)


async def test_cold_search_decodes_only_the_results_that_leave_the_index(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank and select from one revision. A returned fact always belongs to its reader."""
    from lyvure.db import repository

    monkeypatch.setattr(vector_index, "_PAGE", _WINDOW)
    async with store.open() as db:
        ids = await _seed(db, _WINDOW * 2 + 1)
        stored = await repository.get_active_facts(db, _GUILD)
        query = np.array([1, 0, 0, 0])
        with patch.object(repository, "_row_to_fact", wraps=repository._row_to_fact) as hydrate:
            index = await active_index(db, _GUILD, _WIDTH)
            candidates = index.compare_all(query)
            assert list(candidates.ids) == ids
            hydrate.assert_not_called()
            winner, score = index.best(query)
            assert score == 1 and winner == stored[0]
            assert winner is not None
            winner.content = "Temporary display label"
            selected = candidates.copy_at(0)
            assert selected == stored[0]
            assert index.rank(query, 2) == [(fact, 1) for fact in stored[:2]]
            assert hydrate.call_count == 4
        assert index.facts == tuple(stored)
        assert await active_index(db, _GUILD, _WIDTH) is index
