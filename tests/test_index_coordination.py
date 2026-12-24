"""Share work between concurrent word searches without retaining snapshots."""

from __future__ import annotations

import asyncio
import threading
import weakref
from collections.abc import Iterable
from typing import Final
from unittest.mock import patch

import numpy as np
import pytest

from aura.fact_texts import FactTexts
from aura.retrieval.hybrid import AskRetrieval, retrieve_for_question
from aura.retrieval.index_cache import LexicalIndexCache
from aura.retrieval.lexical import LexicalIndex
from aura.vector_index import SimilarityScores
from tests.test_retrieval_hybrid import CONFIG, GUILD, make_fact

_TIMEOUT: Final = 15


def _scores(activity: str = "Festival", guild: int = GUILD) -> SimilarityScores:
    items = ((1, activity), (2, "Chess"))
    return SimilarityScores(
        FactTexts(items),
        np.array([1, 2]),
        np.array([0.24, 0.24]),
        tuple(make_fact(i, text).model_copy(update={"guild_id": guild}) for i, text in items),
    )


async def _lookup(
    cache: LexicalIndexCache,
    data: SimilarityScores,
    query: str,
    *,
    entered: asyncio.Event | None = None,
    guild_id: int = GUILD,
) -> AskRetrieval:
    if entered is not None:
        entered.set()
    return await retrieve_for_question(
        data, guild_id=guild_id, question=query, config=CONFIG, cache=cache
    )


@pytest.mark.parametrize("fail", [False, True])
async def test_cold_readers_share_only_the_build_even_if_the_leader_leaves(fail: bool) -> None:
    """A cancelled first request must not abandon its peers or cache their input."""
    cache = LexicalIndexCache()
    data = _scores()
    # A vector index larger than its memory budget is passed directly to
    # waiting requests. It must not be stored by the word index either.
    data.texts.expire(GUILD)
    loop = asyncio.get_running_loop()
    building, ready = asyncio.Event(), threading.Event()
    entered = [asyncio.Event(), asyncio.Event()]
    build = LexicalIndex.build

    def hold(pairs: Iterable[tuple[int, str]]) -> LexicalIndex:
        loop.call_soon_threadsafe(building.set)
        assert ready.wait(_TIMEOUT)
        if fail:
            raise ValueError("unavailable")
        return build(pairs)

    async with asyncio.timeout(_TIMEOUT):
        with patch.object(LexicalIndex, "build", side_effect=hold) as observed:
            first = asyncio.create_task(_lookup(cache, data, "Festival"))
            try:
                await building.wait()
                others = [
                    asyncio.create_task(_lookup(cache, data, text, entered=event))
                    for text, event in zip(("Festival", "Chess"), entered, strict=True)
                ]
                await asyncio.gather(*(event.wait() for event in entered))
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
            finally:
                ready.set()
            found = await asyncio.gather(*others)
            assert observed.call_count == 1
        assert [row.lexical_available for row in found] == [not fail, not fail]
        if not fail:
            assert [[f.id for f in row.facts] for row in found] == [[1], [2]]
        assert cache.statistics().guilds == 0
        assert not cache._jobs
        # A later request has no retained result, including after failure.
        assert (await _lookup(cache, data, "Festival")).lexical_available
        assert cache.statistics().builds == 1 + int(not fail)
        assert cache.statistics().guilds == 0


async def test_a_new_generation_and_another_guild_can_finish_during_a_build() -> None:
    cache = LexicalIndexCache()
    old, new = _scores(), _scores("Orchestra")
    other = _scores("Orchestra", GUILD + 1)
    loop = asyncio.get_running_loop()
    building, ready = asyncio.Event(), threading.Event()
    build = LexicalIndex.build

    def hold(pairs: Iterable[tuple[int, str]]) -> LexicalIndex:
        if pairs is old.texts.pairs:
            loop.call_soon_threadsafe(building.set)
            assert ready.wait(_TIMEOUT)
        return build(pairs)

    async with asyncio.timeout(_TIMEOUT):
        with patch.object(LexicalIndex, "build", side_effect=hold):
            first = asyncio.create_task(_lookup(cache, old, "Festival"))
            try:
                await building.wait()
                old.texts.expire(GUILD)
                for guild, rows in ((GUILD, new), (GUILD + 1, other)):
                    current = await _lookup(cache, rows, "Orchestra", guild_id=guild)
                    assert [f.content for f in current.facts] == ["Orchestra"]
                assert cache.statistics().guilds == 2
            finally:
                ready.set()
            await first
        assert (await _lookup(cache, new, "Festival")).facts == []
        assert cache.statistics().builds == 3


def test_identical_text_handoff_subscribes_the_successor_to_invalidation() -> None:
    old, current = _scores().texts, _scores().texts
    cache = LexicalIndexCache()
    assert cache.index_for(GUILD, old) is cache.index_for(GUILD, current)
    current.expire(GUILD)
    assert cache.statistics().guilds == 0


async def test_warm_snapshot_needs_one_worker_turn_and_keeps_no_reference() -> None:
    """Reuse the immutable identity without pinning its source texts."""
    cache = LexicalIndexCache()
    data = _scores()
    with patch.object(asyncio, "to_thread", wraps=asyncio.to_thread) as work:
        assert (await _lookup(cache, data, "Festival")).lexical_available
        work.reset_mock()
        assert (await _lookup(cache, data, "Chess")).lexical_available
        assert work.await_count == 1
    assert cache.statistics().hits == 1

    # An equal, independently materialized snapshot can disappear even when
    # the index is still usable. No task or mock has seen this successor.
    changed = _scores().texts
    cache.index_for(GUILD, changed)
    handle = weakref.ref(changed)
    del changed
    assert handle() is None
    assert cache.statistics().guilds == 1


@pytest.mark.parametrize("reverse", [False, True])
async def test_numeric_coverage_uses_the_same_fact_ids_as_the_scores(reverse: bool) -> None:
    """Compare tied scores on sorted and independently permuted snapshots.

    Notes
    -----
    A normal active index already shares the word index's ID order. Keep
    these numbers in arrays. An independent caller can supply a different
    order, so its coverage must still be aligned by ID.
    """
    from aura.retrieval import hybrid

    facts = tuple(make_fact(i, text) for i, text in ((2, "Chess"), (5, "Music"), (7, "Music")))
    if reverse:
        facts = tuple(reversed(facts))
    texts = FactTexts(tuple((row.id, row.content) for row in facts))
    data = SimilarityScores(
        texts, np.array([f.id for f in facts]), np.full(len(facts), 0.24), facts
    )
    cache = LexicalIndexCache()
    for question in ("Music", "When is chess and where is music?", "", "日時は？ 장소는 어디？"):
        expected = await retrieve_for_question(
            [(fact, 0.24) for fact in facts],
            guild_id=GUILD,
            question=question,
            config=CONFIG,
            cache=cache,
        )
        with patch.object(hybrid, "question_coverage", wraps=hybrid.question_coverage) as mapping:
            found = await _lookup(cache, data, question)
        assert found == expected and found.lexical_available
        if not reverse:
            assert not mapping.called
