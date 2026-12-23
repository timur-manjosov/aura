"""Resolving an old link must not depend on the other links being followed."""

from __future__ import annotations

from unittest.mock import patch

import aiosqlite

from aura.db import repository
from aura.links_service import LINKED_FACT_LIMIT, expand_with_linked_facts
from tests.offline_storage import LocalStore, local_store  # noqa: F401

_ORIGIN = 1
_TARGET = repository._MAX_SUPERSESSION_HOPS + 2
_LEAVES = 1000
_GROUP = 102
_STAMP = "2030-01-01T00:00:00Z"


async def _seed(db: aiosqlite.Connection, size: int) -> None:
    await db.executemany(
        """INSERT INTO facts(id,guild_id,channel_id,message_id,content,embedding,created_at)
           VALUES(?,1,2,3,'Example',X'',?)""",
        ((n, _STAMP) for n in range(1, size + 1)),
    )


async def test_hops_stand_alone_on_both_sides_of_the_limit(store: LocalStore) -> None:
    """The limit counts edges. Fetch a shared destination once, however long the history."""
    async with store.open() as db:
        await _seed(db, _TARGET)
        await db.execute(
            "UPDATE facts SET status='superseded',superseded_at=?,superseded_by_id=id+1 WHERE id<?",
            (_STAMP, _TARGET),
        )
        await db.commit()
        calls: list[str] = []
        ids = [_ORIGIN, _ORIGIN + 1, _ORIGIN + 2, _TARGET]
        expected = dict.fromkeys(ids[1:], _TARGET)
        await db.set_trace_callback(calls.append)
        try:
            with patch.object(
                repository, "_row_to_fact", wraps=repository._row_to_fact
            ) as materialize:
                links = await repository.resolve_active_successors(db, guild_id=1, fact_ids=ids)
            assert {k: v.id for k, v in links.items()} == expected
            assert len(calls) == materialize.call_count == 1
        finally:
            await db.set_trace_callback(None)
        for start in ids:
            single = await repository.resolve_active_successors(db, guild_id=1, fact_ids=[start])
            assert single.get(start) == links.get(start)


async def test_expansion_stops_after_distinct_additions_not_edges(store: LocalStore) -> None:
    """Skip a merged prefix without hydrating hundreds of unused alternatives."""
    async with store.open() as db:
        await _seed(db, _LEAVES + 1)
        await db.executemany(
            "INSERT INTO fact_links VALUES(1, ?, ?)",
            ((n, _STAMP) for n in range(2, _LEAVES + 2)),
        )
        await db.execute(
            "UPDATE facts SET status='superseded',superseded_at=?,superseded_by_id=? "
            "WHERE id>1 AND id<?",
            (_STAMP, _GROUP, _GROUP),
        )
        await db.commit()
        initial = await repository.get_fact_by_id(db, guild_id=1, fact_id=_ORIGIN)
        assert initial
        with patch.object(repository, "_row_to_fact", wraps=repository._row_to_fact) as materialize:
            output = await expand_with_linked_facts(db, guild_id=1, facts=[initial])
        expected = [_ORIGIN, *range(_GROUP, _GROUP + LINKED_FACT_LIMIT)]
        assert [f.id for f in output] == expected
        assert materialize.call_count < _GROUP
