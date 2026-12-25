"""Candidate and care snapshots when their source set changes across awaits."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import numpy as np
import pytest

from lyvure.billing import PlanGate
from lyvure.care import scan
from lyvure.db.deletion import forget_fact, purge_guild
from lyvure.db.encryption import is_integrity_error
from lyvure.db.extraction_queue import clear_batch, read_batch
from lyvure.db.pending_facts import Draft, FactCategory, stage_batch, stage_pending_fact
from lyvure.db.repository import get_fact_by_id
from lyvure.extraction import pipeline
from lyvure.extraction.distiller import DistilledFact
from lyvure.privacy.requests import reapply_ledger
from tests import test_care_scan as care
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import BEFORE, CHANNEL_A, GUILD_A, OTHER, REQUEST, add_fact, snowflake
from tests.test_extraction_pipeline import _settings
from tests.test_privacy_capture import queue


def _proposal(message_id: int, content: str = "A supported fact") -> DistilledFact:
    return DistilledFact(message_id=message_id, content=content, category=FactCategory.RULE)


async def _flush(db: aiosqlite.Connection) -> int:
    return await pipeline.flush_due_batches(
        db, MagicMock(), settings=_settings(), now=REQUEST, plan_gate=PlanGate.unenforced()
    )


async def test_live_batch_is_rebuilt_if_a_source_leaves_during_embedding(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        first, second = snowflake(BEFORE), snowflake(BEFORE)
        for key in (first, second):
            assert await queue(db, key)

        async def change(*args: object) -> list[np.ndarray]:
            await clear_batch(db, channel_id=CHANNEL_A, message_ids=[first])
            return [np.ones(384)]

        with (
            patch.object(pipeline, "distill_facts", AsyncMock(return_value=[_proposal(second)])),
            patch.object(pipeline, "embed_texts", side_effect=change),
            patch.object(pipeline, "best_matches", AsyncMock(return_value=[(None, 0.0)])),
        ):
            assert await _flush(db) == 0
        assert not await db.execute_fetchall("SELECT id FROM pending_facts")
        assert [m.message_id for m in await read_batch(db, channel_id=CHANNEL_A, limit=2)] == [
            second
        ]
        assert await db.execute_fetchall("SELECT count(*) FROM extraction_calls") == [(1,)]


async def test_no_partial_batch_if_a_later_insert_fails(store: LocalStore) -> None:
    async with store.open() as db:
        message = snowflake(BEFORE)
        assert await queue(db, message)
        await db.execute("""
            CREATE TEMP TRIGGER stop_batch BEFORE INSERT ON main.pending_facts
            WHEN NEW.content='second'
            BEGIN SELECT RAISE(ABORT,'aborted'); END
        """)
        with (
            patch.object(
                pipeline,
                "distill_facts",
                AsyncMock(return_value=[_proposal(message, "first"), _proposal(message, "second")]),
            ),
            patch.object(pipeline, "embed_texts", AsyncMock(return_value=[np.ones(384)] * 2)),
            patch.object(pipeline, "best_matches", AsyncMock(return_value=[(None, 0.0)] * 2)),
        ):
            assert await _flush(db) == 0
        assert not await db.execute_fetchall("SELECT id FROM pending_facts")
        assert await db.execute_fetchall("SELECT message_id FROM extraction_queue") == [(message,)]
        assert not db.in_transaction


async def test_judgement_handoff_rechecks_the_committed_hint(store: LocalStore) -> None:
    async with store.open() as db:
        message = snowflake(BEFORE)
        assert await queue(db, message)
        key = await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE)
        fact = await get_fact_by_id(db, guild_id=GUILD_A, fact_id=key)
        reserve = pipeline.try_acquire_supersession_call_slot

        async def changed(*args: object, **kwargs: object) -> object:
            result = await reserve(*args, **kwargs)
            await forget_fact(db, guild_id=GUILD_A, fact_id=key)
            return result

        with (
            patch.object(pipeline, "distill_facts", AsyncMock(return_value=[_proposal(message)])),
            patch.object(pipeline, "embed_texts", AsyncMock(return_value=[np.ones(384)])),
            patch.object(pipeline, "best_matches", AsyncMock(return_value=[(fact, 1.0)])),
            patch.object(
                pipeline, "try_acquire_supersession_call_slot", side_effect=changed
            ) as claim,
            patch.object(pipeline, "judge_relationship", AsyncMock(return_value=None)) as judge,
        ):
            assert await _flush(db) == 1
            claim.assert_awaited_once()
            judge.assert_not_awaited()
        assert await db.execute_fetchall("SELECT similar_fact_id FROM pending_facts") == [(None,)]
        assert await db.execute_fetchall("SELECT count(*) FROM supersession_calls") == [(1,)]


async def test_care_cannot_publish_or_dispatch_a_retired_snapshot(store: LocalStore) -> None:
    async with store.open() as db:
        for content in (care.CANCELLED, care.MOVED):
            await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE, content=content)
        await db.execute(
            "UPDATE facts SET embedding=?", (np.ones(384, dtype=np.float32).tobytes(),)
        )
        await db.commit()
        reserve = scan.try_acquire_care_call_slot

        async def changed(*args: object, **kwargs: object) -> bool:
            result = await reserve(*args, **kwargs)
            await purge_guild(db, guild_id=GUILD_A, before=REQUEST)
            return result

        judge = AsyncMock(return_value=None)
        with patch.object(scan, "try_acquire_care_call_slot", side_effect=changed) as claim:
            await scan.scan_guild(
                db,
                guild_id=GUILD_A,
                settings=care._settings(),
                plan_gate=None,
                now=REQUEST,
                judge=judge,
            )
            claim.assert_awaited_once()
        assert not await db.execute_fetchall("SELECT guild_id FROM care_scan_state")
        judge.assert_not_awaited()
        assert not await db.execute_fetchall("SELECT guild_id FROM care_calls")


async def test_care_checks_its_pair_within_the_reservation(store: LocalStore) -> None:
    async with store.open() as db:
        for content in (care.CANCELLED, care.MOVED):
            await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE, content=content)
        await db.execute(
            "UPDATE facts SET embedding=?", (np.ones(384, dtype=np.float32).tobytes(),)
        )
        await db.commit()
        reserve = scan.try_acquire_care_call_slot

        async def changed(*args: object, **kwargs: object) -> bool:
            await purge_guild(db, guild_id=GUILD_A, before=REQUEST)
            return await reserve(*args, **kwargs)

        judge = AsyncMock(return_value=None)
        with patch.object(scan, "try_acquire_care_call_slot", side_effect=changed) as claim:
            await scan.scan_guild(
                db,
                guild_id=GUILD_A,
                settings=care._settings(),
                plan_gate=None,
                now=REQUEST,
                judge=judge,
            )
            claim.assert_awaited_once()
        assert not await db.execute_fetchall("SELECT guild_id FROM care_calls")
        assert not await db.execute_fetchall("SELECT guild_id FROM care_scan_state")
        judge.assert_not_awaited()


async def test_explicit_and_speculative_predecessors(store: LocalStore) -> None:
    """A missing explicit reference rolls back. A computed hint can expire."""
    async with store.open() as db:
        message = snowflake(BEFORE)
        old_id = await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE)
        await forget_fact(db, guild_id=GUILD_A, fact_id=old_id)
        draft = Draft(message, "Summary", b"vector", FactCategory.RULE, old_id, 0.9)
        with pytest.raises(Exception) as failed:
            await stage_pending_fact(
                db,
                guild_id=GUILD_A,
                channel_id=CHANNEL_A,
                message_id=message,
                content=draft.content,
                embedding=draft.embedding,
                category=draft.category,
                similar_fact_id=old_id,
                similar_fact_score=draft.similar_fact_score,
            )
        assert is_integrity_error(failed.value)
        assert not db.in_transaction
        assert not await db.execute_fetchall("SELECT id FROM pending_facts")
        staged = await stage_batch(
            db,
            guild_id=GUILD_A,
            channel_id=CHANNEL_A,
            authors={message: OTHER},
            drafts=[draft],
            require_queued=False,
        )
        assert staged is not None and len(staged) == 1
        assert staged[0].similar_fact_id is None and staged[0].similar_fact_score is None
        assert not await db.execute_fetchall("PRAGMA foreign_key_check")


async def test_last_reference_checks_the_whole_transaction(store: LocalStore) -> None:
    """A failed insert in a later SQL statement rolls back earlier chunks too."""
    async with store.open() as db:
        message = snowflake(BEFORE)
        current = await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE)
        previous = await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE)
        await forget_fact(db, guild_id=GUILD_A, fact_id=previous)
        drafts = [
            Draft(message, f"Summary {i}", b"vector", FactCategory.RULE, current, 0.9)
            for i in range(120)
        ]
        drafts.append(Draft(message, "Last", b"vector", FactCategory.RULE, previous, 0.8))
        with pytest.raises(Exception) as failed:
            await stage_batch(
                db,
                guild_id=GUILD_A,
                channel_id=CHANNEL_A,
                authors={message: OTHER},
                drafts=drafts,
                require_queued=False,
                require_existing_hints=True,
            )
        assert is_integrity_error(failed.value)
        assert not db.in_transaction
        assert not await db.execute_fetchall("SELECT id FROM pending_facts")
        staged = await stage_batch(
            db,
            guild_id=GUILD_A,
            channel_id=CHANNEL_A,
            authors={message: OTHER},
            drafts=drafts,
            require_queued=False,
        )
        assert staged is not None and len(staged) == len(drafts)
        assert all(
            item.similar_fact_id == current and item.similar_fact_score == 0.9
            for item in staged[:-1]
        )
        assert staged[-1].similar_fact_id is None and staged[-1].similar_fact_score is None


async def test_many_drafts_stay_ordered_idempotent_and_drop_old_hints(store: LocalStore) -> None:
    async with store.open() as db:
        message = snowflake(BEFORE)
        old_id = await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE)
        await forget_fact(db, guild_id=GUILD_A, fact_id=old_id)
        drafts = [
            Draft(message, f"Summary {i}", b"vector", FactCategory.RULE, old_id, 0.9)
            for i in range(239)
        ]
        with patch.object(db, "execute_fetchall", wraps=db.execute_fetchall) as query:
            for expected in (drafts, []):
                result = await stage_batch(
                    db,
                    guild_id=GUILD_A,
                    channel_id=CHANNEL_A,
                    authors={message: OTHER},
                    drafts=drafts,
                    require_queued=False,
                )
                assert result is not None
                assert [item.content for item in result] == [item.content for item in expected]
                assert all(
                    item.similar_fact_id is None and item.similar_fact_score is None
                    for item in result
                )
        assert sum("WITH proposals" in call.args[0] for call in query.call_args_list) == 6
        assert await db.execute_fetchall("SELECT count(*) FROM pending_facts") == [(len(drafts),)]


async def test_live_reservation_requires_its_queue_even_after_source_check(
    store: LocalStore,
) -> None:
    async with store.open() as db:
        message = snowflake(BEFORE)
        assert await queue(db, message)
        reserve = pipeline.try_acquire_extraction_call_slot

        async def changed(*args: object, **kwargs: object) -> object:
            await purge_guild(db, guild_id=GUILD_A, before=REQUEST)
            return await reserve(*args, **kwargs)

        with (
            patch.object(
                pipeline, "try_acquire_extraction_call_slot", side_effect=changed
            ) as claim,
            patch.object(pipeline, "distill_facts", AsyncMock(return_value=[])) as distill,
        ):
            assert await _flush(db) == 0
            claim.assert_awaited_once()
            distill.assert_not_awaited()
        assert not await db.execute_fetchall("SELECT guild_id FROM extraction_calls")
