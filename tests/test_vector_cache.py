"""An active-vector snapshot must track the database, never the caller's objects."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import aiosqlite
import numpy as np
import pytest

from lyvure import vector_index
from lyvure.db.care import (
    Resolution,
    SuggestionDecisionError,
    SuggestionKind,
    accept_suggestion,
    undo_accepted_suggestion,
)
from lyvure.db.connection import utc_iso
from lyvure.db.deletion import forget_fact
from lyvure.db.fact_variants import store_fact_variants
from lyvure.db.models import Fact
from lyvure.db.pending_facts import FactCategory, confirm_pending_fact, stage_pending_fact
from lyvure.db.repository import (
    create_fact,
    facts_still_current,
    init_schema,
    reinstate_fact,
    supersede_fact,
    supersede_fact_with_existing_successor,
)
from lyvure.embeddings import best_matches, embed_text, find_similar_facts, message_embeddings
from lyvure.proactive.grace import GraceRegistry, GraceWaitOutcome
from lyvure.proactive.question_detector import QuestionDetector
from lyvure.synthesis import SynthesisResult
from tests.test_care_db import NOW, _suggest
from tests.test_proactive_listener import (
    GUILD_A,
    _configured_settings,
    _handle,
    _make_postable_message,
    _seed_matching_fact,
)


class _Model:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.threads: list[int] = []

    def embed(self, documents: list[str], **_kwargs: object) -> Iterator[np.ndarray]:
        for text in documents:
            self.calls.append(text)
            self.threads.append(threading.get_ident())
            yield np.array([1, 0, 0, 0], np.float32)


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        yield db


def _vector(x: int, y: int) -> bytes:
    return np.array([x, y, 0, 0], np.float32).tobytes()


async def _fact(db: aiosqlite.Connection, guild: int, *, x: int = 0, y: int = 1) -> Fact:
    return await create_fact(
        db,
        guild_id=guild,
        channel_id=guild,
        message_id=100,
        content="A fact.",
        embedding=_vector(x, y),
    )


async def _search(db: aiosqlite.Connection, guild: int = 1) -> list[tuple[Fact, float]]:
    return await find_similar_facts(db, _Model(), guild_id=guild, query="When?", top_k=10)


async def _record_reads(db: aiosqlite.Connection) -> list[str]:
    queries: list[str] = []

    def trace(sql: str) -> None:
        if sql.lstrip().upper().startswith("SELECT") and "embedding" in sql.lower():
            queries.append(sql)

    await db.set_trace_callback(trace)
    return queries


async def test_one_cold_build_per_guild_even_when_callers_race(conn: aiosqlite.Connection) -> None:
    first = await _fact(conn, 1)
    await _fact(conn, 2)
    reads = await _record_reads(conn)
    answers = await asyncio.gather(*(_search(conn) for _ in range(12)))
    assert all(result == [(first, 0.0)] for result in answers)
    assert 0 < len(reads) <= 2
    answers[0][0][0].content = "Caller-local mutation."
    await _search(conn, 2)
    reads.clear()
    await _fact(conn, 2)
    await conn.execute(
        "INSERT INTO care_calls (guild_id, called_at, call_day) VALUES (1, 'a', 'b')"
    )
    await conn.commit()
    assert await _search(conn) == [(first, 0.0)]
    assert not reads
    assert len(await _search(conn, 2)) == 2
    assert 0 < len(reads) <= 2


async def test_cold_search_groups_interleaved_variants_without_sorting_blobs(
    conn: aiosqlite.Connection,
) -> None:
    first, second = await _fact(conn, 1), await _fact(conn, 1)
    for i, owner in enumerate((second, first, second)):
        await store_fact_variants(
            conn, fact_id=owner.id, contents=[f"Variant {i}."], embeddings=[_vector(i, 1)]
        )
    reads = await _record_reads(conn)
    results = await _search(conn)
    assert [fact.id for fact, _ in results] == [second.id, first.id]
    assert [score for _, score in results] == pytest.approx([2 / np.sqrt(5), 1 / np.sqrt(2)])
    [variants] = [query for query in reads if "fact_variants" in query]
    plan = await conn.execute_fetchall("EXPLAIN QUERY PLAN " + variants)
    assert all("TEMP B-TREE" not in row[-1] for row in plan)


async def test_changes_to_the_active_set_and_its_variants_invalidate_cached_hits_and_misses(
    conn: aiosqlite.Connection,
) -> None:
    assert await _search(conn) == []
    old = await _fact(conn, 1)
    assert await _search(conn) == [(old, 0.0)]
    staged = await stage_pending_fact(
        conn,
        guild_id=1,
        channel_id=1,
        message_id=101,
        content="New schedule.",
        embedding=_vector(1, 1),
        category=FactCategory.RULE,
    )
    assert staged is not None
    new = await confirm_pending_fact(conn, guild_id=1, pending_id=staged.id, resolved_by_id=10)
    assert [f.id for f, _ in await _search(conn)] == [new.id, old.id]
    [variant] = await store_fact_variants(
        conn, fact_id=old.id, contents=["Alternate wording."], embeddings=[_vector(1, 0)]
    )
    assert (await _search(conn))[0] == (old, 1.0)
    await supersede_fact_with_existing_successor(
        conn, guild_id=1, old_fact_id=old.id, new_fact_id=new.id
    )
    assert [f.id for f, _ in await _search(conn)] == [new.id]
    await reinstate_fact(conn, guild_id=1, fact_id=old.id)
    assert (await _search(conn))[0] == (old, 1.0)
    await conn.execute(
        "UPDATE fact_variants SET embedding=? WHERE id=?", (_vector(0, 1), variant.id)
    )
    await conn.commit()
    assert (await _search(conn))[0][0].id == new.id
    await conn.execute(
        "UPDATE fact_variants SET embedding=? WHERE id=?", (_vector(1, 0), variant.id)
    )
    await conn.commit()
    assert (await _search(conn))[0] == (old, 1.0)
    await conn.execute("DELETE FROM fact_variants WHERE id=?", (variant.id,))
    await conn.commit()
    assert (await _search(conn))[0][0].id == new.id
    await forget_fact(conn, guild_id=1, fact_id=new.id)
    assert await _search(conn) == [(old, 0.0)]
    await forget_fact(conn, guild_id=1, fact_id=old.id)
    assert await _search(conn) == []


async def test_rollback_and_external_commit_cannot_resurrect_stale_data(tmp_path: Path) -> None:
    path = tmp_path / "vectors.db"
    async with aiosqlite.connect(path) as a, aiosqlite.connect(path) as b:
        await init_schema(a)
        await init_schema(b)
        fact = await _fact(a, 1)
        assert await _search(a) == [(fact, 0.0)]
        await a.execute("UPDATE facts SET content='temporary'")
        assert (await _search(a))[0][0].content == "temporary"
        await a.rollback()
        assert await _search(a) == [(fact, 0.0)]
        await b.execute("UPDATE facts SET embedding=?, content='current'", (_vector(1, 0),))
        await b.commit()
        [(current, score)] = await _search(a)
        assert current.content == "current" and score == 1
        await forget_fact(b, guild_id=1, fact_id=fact.id)
        assert await _search(a) == []


@pytest.mark.parametrize("text", ["where?", "  👩🏾‍🚀 Café é? \n", "я" * 2001])
async def test_one_embedding_per_effective_input_through_grace(
    conn: aiosqlite.Connection, text: str
) -> None:
    await _seed_matching_fact(conn)
    model = _Model()
    question = np.array([1, 0, 0, 0], np.float32)
    detector = QuestionDetector(model, [question], [-question])
    message = _make_postable_message(content=text, channel_id=11, message_id=22)
    result = SynthesisResult(answer="Rules.", used_fact_ids=[1], answers_question=True)
    with patch("lyvure.proactive.responder.synthesize_answer", AsyncMock(return_value=result)):
        await _handle(
            message,
            db=conn,
            model=model,
            detector=detector,
            settings=_configured_settings(),
        )
    message.channel.send.assert_awaited_once()
    expected = list(dict.fromkeys([text.strip()[:2000], text.strip()]))
    assert model.calls == expected
    assert threading.get_ident() not in model.threads


async def test_reusing_the_query_never_reuses_pre_grace_evidence(
    conn: aiosqlite.Connection,
) -> None:
    old = await _fact(conn, GUILD_A, x=1, y=0)
    model = _Model()
    message = _make_postable_message(channel_id=11, message_id=22)
    registry = GraceRegistry()
    wait = registry.wait

    async def replace(**kwargs: Any) -> GraceWaitOutcome:
        result = await wait(**kwargs)
        new = await _fact(conn, GUILD_A, x=1, y=0)
        await supersede_fact_with_existing_successor(
            conn, guild_id=GUILD_A, old_fact_id=old.id, new_fact_id=new.id
        )
        return result

    synth = AsyncMock(
        return_value=SynthesisResult(answer="New.", used_fact_ids=[2], answers_question=True)
    )
    with (
        patch.object(registry, "wait", replace),
        patch("lyvure.proactive.responder.synthesize_answer", synth),
    ):
        await _handle(
            message, db=conn, model=model, registry=registry, settings=_configured_settings()
        )
    assert [f.id for f in synth.await_args.args[0]] == [2]
    message.channel.send.assert_awaited_once()
    assert model.calls == [message.content]


async def test_care_review_and_undo_refresh_the_same_cache(conn: aiosqlite.Connection) -> None:
    old, new = await _fact(conn, 1, x=1, y=0), await _fact(conn, 1)
    row = await _suggest(conn, SuggestionKind.REPLACE, old.id, new.id, guild=1)
    assert (await _search(conn))[0][0] == old
    await accept_suggestion(
        conn,
        guild_id=1,
        suggestion_id=row,
        resolution=Resolution.RETIRE_OLDER,
        resolved_by_id=1,
        now=NOW,
    )
    assert await _search(conn) == [(new, 0)]
    await undo_accepted_suggestion(conn, guild_id=1, suggestion_id=row, resolved_by_id=1, now=NOW)
    assert (await _search(conn))[0][0] == old


async def test_a_failed_or_uncommitted_change_is_never_deliverable(
    conn: aiosqlite.Connection,
) -> None:
    fact = await _fact(conn, 1)
    await conn.execute("UPDATE facts SET content='temporary'")
    [(pending, _)] = await _search(conn)
    assert not await facts_still_current(conn, guild_id=1, facts=[pending])
    await conn.rollback()
    assert await facts_still_current(conn, guild_id=1, facts=[fact])


@pytest.mark.parametrize(
    "operation", ["add", "replace", "supersede", "reinstate", "accept", "undo"]
)
async def test_failed_commits_restore_evidence_and_leave_the_connection_usable(
    conn: aiosqlite.Connection, operation: str
) -> None:
    old, new = await _fact(conn, 1, x=1, y=0), await _fact(conn, 1)
    row = await _suggest(conn, SuggestionKind.REPLACE, old.id, new.id, guild=1)

    async def accept() -> None:
        await accept_suggestion(
            conn,
            guild_id=1,
            suggestion_id=row,
            resolution=Resolution.RETIRE_OLDER,
            resolved_by_id=1,
            now=NOW,
        )

    if operation in ("undo", "reinstate"):
        await accept()
    before = await _search(conn)
    statuses = await conn.execute_fetchall("SELECT status FROM care_suggestions")
    with (
        patch.object(conn, "commit", AsyncMock(side_effect=sqlite3.OperationalError("abort"))),
        pytest.raises(sqlite3.OperationalError, match="abort"),
    ):
        if operation == "add":
            await _fact(conn, 1)
        elif operation == "replace":
            await supersede_fact_with_existing_successor(
                conn, guild_id=1, old_fact_id=old.id, new_fact_id=new.id
            )
        elif operation == "supersede":
            await supersede_fact(
                conn,
                guild_id=1,
                old_fact_id=old.id,
                channel_id=1,
                message_id=3,
                content="Updated",
                embedding=_vector(1, 0),
            )
        elif operation == "reinstate":
            await reinstate_fact(conn, guild_id=1, fact_id=old.id)
        elif operation == "accept":
            await accept()
        else:
            await undo_accepted_suggestion(
                conn, guild_id=1, suggestion_id=row, resolved_by_id=1, now=NOW
            )
    assert not conn.in_transaction
    assert await _search(conn) == before
    assert await conn.execute_fetchall("SELECT status FROM care_suggestions") == statuses
    assert await facts_still_current(conn, guild_id=1, facts=[f for f, _ in before])


async def test_an_old_undo_cannot_reopen_a_later_replacement_by_the_same_successor(
    conn: aiosqlite.Connection,
) -> None:
    old, new = await _fact(conn, 1), await _fact(conn, 1)
    row = await _suggest(conn, SuggestionKind.REPLACE, old.id, new.id, guild=1)
    await accept_suggestion(
        conn,
        guild_id=1,
        suggestion_id=row,
        resolution=Resolution.RETIRE_OLDER,
        resolved_by_id=1,
        now=NOW,
    )
    await reinstate_fact(conn, guild_id=1, fact_id=old.id)
    with patch(
        "lyvure.db.repository.utc_now_iso", return_value=utc_iso(NOW + timedelta(seconds=1))
    ):
        await supersede_fact_with_existing_successor(
            conn, guild_id=1, old_fact_id=old.id, new_fact_id=new.id
        )
    with pytest.raises(SuggestionDecisionError) as error:
        await undo_accepted_suggestion(
            conn, guild_id=1, suggestion_id=row, resolved_by_id=1, now=NOW
        )
    assert error.value.reason == "facts_changed"
    assert await _search(conn) == [(new, 0)]


async def test_the_successor_cannot_change_between_validation_and_retirement(
    tmp_path: Path,
) -> None:
    path = tmp_path / "chain.db"
    async with aiosqlite.connect(path) as db:
        await init_schema(db)
        old, successor = await _fact(db, 1), await _fact(db, 1)
        attempts: list[str] = []

        def intervene(sql: str) -> None:
            if not attempts and sql.strip().upper().startswith("UPDATE FACTS"):
                with closing(sqlite3.connect(path, timeout=0)) as other:
                    try:
                        other.execute(
                            "UPDATE facts SET status='superseded',superseded_by_id=? WHERE id=?",
                            (old.id, successor.id),
                        )
                        other.commit()
                    except sqlite3.OperationalError as error:
                        if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                            attempts.append("serialized")
                    else:
                        attempts.append("interleaved")

        await db.set_trace_callback(intervene)
        await supersede_fact_with_existing_successor(
            db, guild_id=1, old_fact_id=old.id, new_fact_id=successor.id
        )
        assert attempts == ["serialized"]
        assert await _search(db) == [(successor, 0)]


@pytest.mark.parametrize("concurrent", [False, True])
async def test_do_not_publish_a_build_invalidated_in_flight(
    concurrent: bool, tmp_path: Path
) -> None:
    async with aiosqlite.connect(tmp_path / "changing.db") as db:
        await init_schema(db)
        async with aiosqlite.connect(tmp_path / "changing.db") as other:
            await init_schema(other)
            old = await _fact(db, 1)
            entered, resume = asyncio.Event(), asyncio.Event()
            original = vector_index._build

            async def block(*args: Any) -> vector_index.VectorIndex:
                index = await original(*args)
                entered.set()
                await resume.wait()
                return index

            with patch.object(vector_index, "_build", block):
                async with asyncio.TaskGroup() as group:
                    read = group.create_task(_search(db))
                    await entered.wait()
                    await forget_fact(other if concurrent else db, guild_id=1, fact_id=old.id)
                    resume.set()
            assert read.result() == []
            assert await _search(db) == []


async def test_a_cancelled_build_never_poisoned_the_next_reader(conn: aiosqlite.Connection) -> None:
    fact = await _fact(conn, 1)
    entered = asyncio.Event()

    async def block(*args: object) -> None:
        entered.set()
        await asyncio.Event().wait()

    with patch.object(vector_index, "_build", block):
        task = asyncio.create_task(_search(conn))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await _search(conn) == [(fact, 0.0)]


@pytest.mark.parametrize("bound", ["_MAX_GUILDS", "_MAX_BYTES"])
async def test_eviction_and_oversize_bypass_leave_no_false_hits(
    conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    monkeypatch.setattr(vector_index, bound, 1)
    fact = await _fact(conn, 1)
    await _fact(conn, 2)
    assert await _search(conn) == [(fact, 0.0)]
    await _search(conn, 2)
    reads = await _record_reads(conn)
    assert await _search(conn) == [(fact, 0.0)]
    assert reads


async def test_cold_guilds_do_not_evict_unfinished_reads(
    conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even a one-entry cache must return each concurrent guild's own facts."""
    monkeypatch.setattr(vector_index, "_MAX_GUILDS", 1)
    facts = [await _fact(conn, guild) for guild in range(1, 13)]
    reads = await _record_reads(conn)
    matches = await asyncio.gather(*(_search(conn, f.guild_id) for f in facts))
    assert matches == [[(f, 0.0)] for f in facts]
    assert len(reads) == 2 * len(facts)


async def test_query_only_reads_succeed_without_installing_triggers(tmp_path: Path) -> None:
    path = tmp_path / "readonly.db"
    async with aiosqlite.connect(path) as writer, aiosqlite.connect(path) as reader:
        await init_schema(writer)
        first = await _fact(writer, 1)
        await reader.execute("PRAGMA query_only=ON")
        assert await _search(reader) == [(first, 0.0)]
        assert not await reader.execute_fetchall(
            "SELECT name FROM sqlite_temp_master WHERE type='trigger'"
        )
        await forget_fact(writer, guild_id=1, fact_id=first.id)
        assert not await _search(reader)


async def test_worker_scoring_and_mixed_dimensions_for_extraction_and_search(
    conn: aiosqlite.Connection,
) -> None:
    active = await _fact(conn, 1, x=1, y=0)
    await _fact(conn, 2)
    await conn.execute("UPDATE facts SET embedding=? WHERE guild_id=2", (b"odd",))
    await conn.commit()
    queries = [np.empty(0), np.ones(7), np.array([1.0, 0, 0, 0])]
    threads: list[int] = []
    original = vector_index.VectorIndex.scores

    def traced(index: vector_index.VectorIndex, vector: np.ndarray) -> np.ndarray:
        threads.append(threading.get_ident())
        return original(index, vector)

    with patch.object(vector_index.VectorIndex, "scores", traced):
        matches = await best_matches(conn, 1, queries)
        assert matches == [(None, 0.0), (None, 0.0), (active, 1.0)]
        assert await best_matches(conn, 2, queries) == [(None, 0.0)] * 3
        assert await _search(conn) == [(active, 1.0)]
    assert len(threads) == 7 and threading.get_ident() not in threads


async def test_sibling_handlers_only_reuse_the_same_model_text_and_dispatch() -> None:
    left, right = _Model(), _Model()
    question = "☀️?"
    with message_embeddings(object()):
        vectors = await asyncio.gather(*(embed_text(left, question) for _ in range(8)))
        vectors[0][0] = 0
        assert (await embed_text(left, question))[0] == 1
        await embed_text(right, question)
        await embed_text(left, question + "⚡")
        with message_embeddings(object()):
            await embed_text(left, question)
    await embed_text(left, question)
    assert left.calls == [question, question + "⚡", question, question]
    assert right.calls == [question]
