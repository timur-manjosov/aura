"""Bound server knowledge views by their visible rows, even on a busy archive."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import aiosqlite
import pytest

from aura.db.connection import connection_lock
from aura.db.repository import get_fact_page
from aura.knowledge_api import (
    MAX_HISTORY_EACH_WAY,
    MAX_LINKED_FACTS,
    MAX_PREDECESSOR_IDS,
    KnowledgeApi,
)
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.test_knowledge_api import DATA_POLICY, FakeDiscord

_OWNER = 77
_MIDDLE = 2048
_LAST = 2 * _MIDDLE
_STAMP = "2031-02-01T12:00:00+00:00"
_STEPS = 100
# Conservative multiples of the visible records. No host-dependent timeouts.
_PAGE_WORK = 3000
_DETAIL_WORK = 30000
_PAGE_SIZE = 8


async def _archive(db: aiosqlite.Connection) -> None:
    await db.executemany(
        """INSERT INTO facts(id, guild_id, channel_id, message_id, content, embedding, created_at)
           VALUES(?, ?, 2, 3, 'Example', X'', ?)""",
        ((n, _OWNER, _STAMP) for n in range(1, _LAST + 1)),
    )
    # Many earlier facts point to the same one. Beyond that is a long chain.
    await db.execute(
        """UPDATE facts SET superseded_by_id=max(?, id+1),
           status='superseded',superseded_at=? WHERE id < ?""",
        (_MIDDLE, _STAMP, _MIDDLE + 2 * MAX_HISTORY_EACH_WAY),
    )
    await db.executemany(
        "INSERT INTO fact_links VALUES(?, ?, ?)",
        ((n, _MIDDLE, _STAMP) for n in range(1, _MIDDLE)),
    )
    await db.commit()


@contextmanager
def _watch(db: aiosqlite.Connection) -> Iterator[list[str]]:
    """Count admissions without changing connection semantics."""
    lock = connection_lock(db)
    with patch.object(lock, "acquire", wraps=lock.acquire) as queued:
        statements: list[str] = []
        yield statements
    assert queued.await_count == 1


@pytest.mark.parametrize("detail", [False, True], ids=("page", "detail"))
async def test_display_cost_tracks_page_size(store: LocalStore, detail: bool) -> None:
    async with store.open() as db:
        # The additive migration leaves the older reverse index in place.
        await db.execute("CREATE INDEX IF NOT EXISTS idx_links_b ON fact_links(fact_b_id)")
        await _archive(db)
        steps = 0

        def tick() -> int:
            nonlocal steps
            steps += _STEPS
            return 0

        api = KnowledgeApi(db, FakeDiscord(guilds={}), lambda: None, True, True, DATA_POLICY)
        with _watch(db) as statements:
            await db.set_trace_callback(statements.append)
            await db.set_progress_handler(tick, _STEPS)
            try:
                if detail:
                    view = await api.fact_detail(_OWNER, _MIDDLE)
                    assert view is not None
                    assert view["fact"]["predecessor_ids"] == list(
                        range(1, MAX_PREDECESSOR_IDS + 1)
                    )
                    expected = [
                        *range(1, MAX_HISTORY_EACH_WAY + 1),
                        *range(_MIDDLE, _MIDDLE + MAX_HISTORY_EACH_WAY + 1),
                    ]
                    assert [row["id"] for row in view["history"]] == expected
                    assert [row["id"] for row in view["linked"]] == list(
                        range(1, MAX_LINKED_FACTS + 1)
                    )
                else:
                    page = await get_fact_page(
                        db,
                        guild_id=_OWNER,
                        status=None,
                        contains=None,
                        before_id=_MIDDLE + 1,
                        limit=_PAGE_SIZE,
                        predecessor_limit=MAX_PREDECESSOR_IDS,
                    )
                    assert [r.fact.id for r in page] == list(
                        range(_MIDDLE, _MIDDLE - _PAGE_SIZE, -1)
                    )
                assert steps < (_DETAIL_WORK if detail else _PAGE_WORK)
            finally:
                await db.set_progress_handler(None, _STEPS)
                await db.set_trace_callback(None)
        assert len(statements) == 1 and "embedding" not in statements[0].lower()


async def test_review_neighbours_and_count_share_one_selection(store: LocalStore) -> None:
    """Even a cursor past the end must preserve the server's pending count."""
    from aura.knowledge_api import CandidatePageRequest
    from tests.test_knowledge_api import add_candidate, add_fact

    async with store.open() as db:
        fact = await add_fact(db, "Use the library.", guild=_OWNER)
        first = await add_candidate(db, "Library hours.", guild=_OWNER, similar=fact.id)
        second = await add_candidate(db, "Club hours.", guild=_OWNER, msg=101)
        api = KnowledgeApi(db, FakeDiscord(guilds={}), lambda: None, True, True, DATA_POLICY)
        for cursor in (None, first.id, second.id):
            request = CandidatePageRequest(
                guild_id=str(_OWNER), actor_user_id="123", cursor=cursor, limit=1
            )
            with _watch(db) as statements:
                await db.set_trace_callback(statements.append)
                try:
                    page = await api.candidate_page(_OWNER, request)
                finally:
                    await db.set_trace_callback(None)
            assert page["pending_count"] == 2
            assert len(statements) == 1 and "embedding" not in statements[0].lower()
            if cursor is None:
                assert page["next_cursor"] == first.id
                assert page["candidates"][0]["similar_fact"]["id"] == fact.id
            elif cursor == first.id:
                assert page["next_cursor"] is None
                assert page["candidates"][0]["similar_fact"] is None
            else:
                assert not page["candidates"] and page["next_cursor"] is None
