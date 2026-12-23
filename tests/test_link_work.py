"""Bound link reads in VM work, independent of host timing and cache warmth."""

from __future__ import annotations

import pytest

from aura.db import repository
from tests.offline_storage import LocalStore, local_store  # noqa: F401

_ROWS = 512
_VM_STEP = 100
# Allow both drivers room to sort output, fetch IDs and compare both guilds.
_STEPS_PER_FACT = 100
_STEPS_PER_LOOKUP = 2000


@pytest.mark.parametrize("lookup", [False, True], ids=("all_pairs", "neighbours"))
async def test_sparse_graph_work_depends_on_actual_edges(store: LocalStore, lookup: bool) -> None:
    """Listing pairs may touch each fact. Looking up two facts only touches their edges."""
    async with store.open() as db:
        await db.executemany(
            """INSERT INTO facts(id, guild_id, channel_id, message_id, content, embedding, created_at)
               VALUES(?, 1, 2, 3, 'sample', X'', '2026-01-01T00:00:00Z')""",
            ((i,) for i in range(1, _ROWS + 1)),
        )
        pairs = [(i, i + 1) for i in range(1, _ROWS, 2)]
        await db.executemany("INSERT INTO fact_links VALUES(?, ?, '2026-01-01T00:00:00Z')", pairs)
        await db.commit()
        steps = 0

        def tick() -> int:
            nonlocal steps
            steps += _VM_STEP
            return 0

        await db.set_progress_handler(tick, _VM_STEP)
        try:
            if lookup:
                result = await repository.get_linked_fact_ids(db, guild_id=1, fact_ids=[1, 4])
                assert result == {1: [2], 4: [3]}
                assert steps < _STEPS_PER_LOOKUP
            else:
                assert await repository.get_guild_links(db, 1) == pairs
                assert steps < _ROWS * _STEPS_PER_FACT
        finally:
            await db.set_progress_handler(None, _VM_STEP)
