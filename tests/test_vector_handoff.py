"""An index larger than the LRU belongs only to its waiting cohort."""

from __future__ import annotations

import asyncio
import gc
from unittest.mock import patch

import aiosqlite
import pytest

from lyvure import vector_index
from lyvure.db.connection import connection_lock
from lyvure.vector_index import VectorIndex, active_index
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.test_vector_cache import _fact, _record_reads

_READERS = 12
_WIDTH = 4
_GUILD = 1


async def _overlap(db: aiosqlite.Connection, *, cancel_one: bool = False) -> list[VectorIndex]:
    """Queue each reader before letting the first begin its storage check."""
    all_queued = asyncio.Event()
    entered = 0

    async def read() -> VectorIndex:
        nonlocal entered
        entered += 1
        if entered == _READERS:
            all_queued.set()
        return await active_index(db, _GUILD, _WIDTH)

    async with asyncio.TaskGroup() as group:
        async with connection_lock(db):
            tasks = [group.create_task(read()) for _ in range(_READERS)]
            await all_queued.wait()
            if cancel_one:
                tasks.pop(1).cancel()
    return [t.result() for t in tasks]


async def test_uncached_index_is_shared_only_by_overlapping_readers(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vector_index, "_MAX_BYTES", 1)
    async with store.open() as db:
        source = await _fact(db, _GUILD)
        queries = await _record_reads(db)
        results = await _overlap(db, cancel_one=True)
        assert len(results) == _READERS - 1
        assert all(r.facts == (source,) for r in results)
        assert len(queries) == 2
        assert all(r is results[0] for r in results)
        cache = vector_index._CACHES[db]
        assert not cache._entries and not cache._size and not cache.builders
        # The first result is still strongly owned here. It cannot be a new hit.
        assert await active_index(db, _GUILD, _WIDTH) is not results[0]
        assert len(queries) == 4


@pytest.mark.parametrize("external", [False, True])
async def test_waiters_recheck_their_generation_after_publication(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, external: bool
) -> None:
    """Commit a change after the first result and before the next reader's stamp."""
    monkeypatch.setattr(vector_index, "_MAX_BYTES", 1)
    async with store.open() as db, store.open() as other:
        old = await _fact(db, _GUILD)
        queries = await _record_reads(db)
        stamp = vector_index.idle_version_locked
        calls = 0

        async def change(conn: aiosqlite.Connection) -> int | None:
            nonlocal calls
            calls += 1
            if calls == 3:  # pre-build, publication, second reader
                writer = other if external else conn
                assert connection_lock(conn).locked()
                await writer.execute("UPDATE facts SET content='Revised' WHERE id=?", (old.id,))
                await writer.commit()
            return await stamp(conn)

        with patch.object(vector_index, "idle_version_locked", change):
            results = await _overlap(db)
        assert results[0].facts == (old,)
        assert all(r.facts[0].content == "Revised" for r in results[1:])
        assert len(queries) == 4
        assert len({id(r) for r in results}) == 2
        assert not vector_index._CACHES[db].builders


async def test_late_arrival_needs_a_new_build_while_old_waiters_finish(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A continuous queue cannot turn the temporary handoff into an unbounded cache."""
    monkeypatch.setattr(vector_index, "_MAX_BYTES", 1)
    async with store.open() as db:
        await _fact(db, _GUILD)
        queries = await _record_reads(db)
        stamp = vector_index.idle_version_locked
        checking = asyncio.Event()
        resume = asyncio.Event()
        calls = 0

        async def hold(conn: aiosqlite.Connection) -> int | None:
            nonlocal calls
            calls += 1
            if calls == 3:
                checking.set()
                await resume.wait()
            return await stamp(conn)

        with patch.object(vector_index, "idle_version_locked", hold):
            async with asyncio.TaskGroup() as group:
                early = group.create_task(_overlap(db))
                await checking.wait()
                late = group.create_task(active_index(db, _GUILD, _WIDTH))
                resume.set()
        assert len({id(r) for r in early.result()}) == 1
        assert early.result()[0] is not late.result()
        assert len(queries) == 4


async def test_overlap_with_different_dimensions_keeps_the_requested_width(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vector_index, "_MAX_BYTES", 1)
    async with store.open() as db:
        await _fact(db, _GUILD)
        widths = [_WIDTH, _WIDTH + 1, _WIDTH + 1, _WIDTH]
        results = await asyncio.gather(*(active_index(db, _GUILD, n) for n in widths))
        assert [r.matrix.shape for r in results] == [
            (1, _WIDTH),
            (0, _WIDTH + 1),
            (0, _WIDTH + 1),
            (1, _WIDTH),
        ]
        assert not vector_index._CACHES[db].builders


@pytest.mark.parametrize("external", [False, True])
async def test_word_index_has_its_own_budget_and_expires_with_oversize_sources(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, external: bool
) -> None:
    """A full vector handoff may outgrow its LRU while its word index still fits.

    Notes
    -----
    Drop the first snapshot entirely. A subsequent build has to reload
    every vector, but needs no new lexical postings for identical text.
    A local write revokes the words immediately, an external write on
    the first version check. Neither previous reader can republish them.
    """
    from weakref import ref

    from lyvure.retrieval.index_cache import LexicalIndexCache

    monkeypatch.setattr(vector_index, "_MAX_BYTES", 1)
    words = LexicalIndexCache()
    async with store.open() as db, store.open() as other:
        fact = await _fact(db, _GUILD)
        queries = await _record_reads(db)
        first = await active_index(db, _GUILD, _WIDTH)
        original = await words.for_snapshot(_GUILD, first.texts)
        previous = ref(first.texts)
        del first
        second = await active_index(db, _GUILD, _WIDTH)
        # Completed futures may await cyclic collection. Only the signal
        # should stay reachable through the separate word cache.
        await asyncio.to_thread(gc.collect)
        assert previous() is None
        assert len(queries) == 4
        assert await words.for_snapshot(_GUILD, second.texts) is original
        assert words.statistics().builds == 1
        writer = other if external else db
        await writer.execute("UPDATE facts SET content='Revised' WHERE id=?", (fact.id,))
        await writer.commit()
        if not external:
            assert words.statistics().guilds == 0
        third = await active_index(db, _GUILD, _WIDTH)
        assert words.statistics().guilds == 0
        await words.for_snapshot(_GUILD, second.texts)
        assert words.statistics().guilds == 0
        fresh = await words.for_snapshot(_GUILD, third.texts)
        assert fresh is not original
        assert fresh.coverage("Revised", frozenset()) == {fact.id: 1.0}
        assert not vector_index._CACHES[db]._entries


async def test_word_budget_still_applies_to_oversize_sources(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failing both admission checks must retain neither representation."""
    from lyvure.retrieval.index_cache import LexicalIndexCache

    monkeypatch.setattr(vector_index, "_MAX_BYTES", 1)
    words = LexicalIndexCache(max_bytes=1)
    async with store.open() as db:
        await _fact(db, _GUILD)
        for _ in range(2):
            snapshot = await active_index(db, _GUILD, _WIDTH)
            await words.for_snapshot(_GUILD, snapshot.texts)
        assert words.statistics().builds == 2
        assert words.statistics().cached_bytes == 0
        assert not vector_index._CACHES[db]._entries
