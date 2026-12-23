"""Lifetime of volatile source text and bounded restart reads."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest

from aura import main
from aura.billing import PlanGate
from aura.db.extraction_channel_config import set_extraction_enabled
from aura.db.extraction_queue import QueuedMessage, count_queued, enqueue_message
from aura.extraction import pipeline, sources
from aura.privacy.requests import reapply_ledger
from aura.readiness import Readiness
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import BEFORE, CHANNEL_A, GUILD_A, MEMBER, OTHER, REQUEST, snowflake
from tests.test_client_wiring import _client
from tests.test_extraction_pipeline import _settings


async def _enqueue(db: aiosqlite.Connection, index: int) -> None:
    channel = CHANNEL_A + index
    await set_extraction_enabled(
        db, channel_id=channel, guild_id=GUILD_A, enabled=True, updated_by_id=OTHER
    )
    assert await enqueue_message(
        db,
        guild_id=GUILD_A,
        channel_id=channel,
        message_id=snowflake(BEFORE),
        channel_name="synthetic",
        content="A live source",
        message_created_at=BEFORE,
        now=BEFORE,
        author_id=MEMBER,
    )


async def test_offline_monitor_cleans_expired_text_independently_of_extraction(
    store: LocalStore,
) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        for index in range(2):
            await _enqueue(db, index)
        await db.execute("UPDATE volatile_sources SET expires=0 WHERE channel_id=?", (CHANNEL_A,))
        await db.commit()
        client = _client()
        client.gateway_online = False
        client.readiness = Readiness(db, ledger, gateway=lambda: False, workers=lambda: True)
        ticks = 0

        async def advance(interval: float) -> None:
            nonlocal ticks
            ticks += 1
            if ticks == 2:
                client.stopping = True

        try:
            with (
                patch("aura.main.asyncio.sleep", side_effect=advance),
                patch("aura.main.check_free_space"),
            ):
                await main._watch(client)
            assert await db.execute_fetchall("SELECT channel_id FROM volatile_sources") == [
                (CHANNEL_A + 1,)
            ]
            assert await count_queued(db) == 2
        finally:
            client.readiness = None
            await client.close()


@pytest.mark.parametrize("outage", ["rate", "timeout"])
async def test_cold_outage_preserves_references_and_warm_progress(
    store: LocalStore, outage: str
) -> None:
    async with store.open() as db:
        for index in range(8):
            await _enqueue(db, index)
    async with store.open() as db:
        await _enqueue(db, 8)
        now = 0.0
        attempts: list[int] = []

        async def blocked(row: QueuedMessage) -> discord.Message | None:
            attempts.append(row.channel_id)
            if outage == "rate":
                raise discord.RateLimited(90.0)
            raise TimeoutError

        async def sweep(loader: sources.SourceLoader) -> int:
            return await pipeline.flush_due_batches(
                db,
                MagicMock(),
                settings=_settings(),
                now=REQUEST,
                plan_gate=PlanGate.unenforced(),
                load_source=loader,
            )

        with (
            patch.object(sources, "monotonic", side_effect=lambda: now, create=True),
            patch.object(pipeline, "distill_facts", AsyncMock(return_value=[])) as distill,
        ):
            assert await sweep(blocked) == 1
            assert len(attempts) == (1 if outage == "rate" else 3)
            assert await count_queued(db) == 8
            first_attempts = attempts.copy()
            now = 15.0
            assert await sweep(blocked) == 0
            assert attempts == first_attempts
            now = 100.0
            assert await sweep(blocked) == 0
            assert not set(attempts[len(first_attempts) :]).intersection(first_attempts)
            now = 200.0
            recovered = AsyncMock(return_value=None)
            assert await sweep(recovered) == 0
            assert recovered.await_count == 8
            assert await count_queued(db) == 0
            distill.assert_awaited_once()
        assert await db.execute_fetchall("SELECT count(*) FROM extraction_calls") == [(1,)]


async def test_live_withdrawal_stops_the_remaining_cold_reads(store: LocalStore) -> None:
    from tests.test_privacy_capture import queue
    from tests.test_privacy_recovery import remove_member

    async with store.open() as db:
        await _enqueue(db, 0)
        assert await queue(db, snowflake(BEFORE))
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)

        async def changed(row: QueuedMessage) -> None:
            await remove_member(db, ledger)

        with patch.object(pipeline, "distill_facts") as distill:
            fetch = AsyncMock(side_effect=changed)
            assert (
                await pipeline.flush_due_batches(
                    db,
                    MagicMock(),
                    settings=_settings(),
                    now=REQUEST,
                    plan_gate=PlanGate.unenforced(),
                    load_source=fetch,
                )
                == 0
            )
            fetch.assert_awaited_once()
            distill.assert_not_awaited()
        assert await count_queued(db) == 0


async def test_cold_budget_resumes_on_the_next_position(store: LocalStore) -> None:
    async with store.open() as db:
        for index in range(7):
            await _enqueue(db, index)
    async with store.open() as db:
        fetch = AsyncMock(return_value=None)
        with patch.object(sources, "_MAX_READS_PER_SWEEP", 3):
            for expected in [4, 1, 0]:
                assert (
                    await pipeline.flush_due_batches(
                        db,
                        MagicMock(),
                        settings=_settings(),
                        now=REQUEST,
                        plan_gate=PlanGate.unenforced(),
                        load_source=fetch,
                    )
                    == 0
                )
                assert await count_queued(db) == expected
        assert fetch.await_count == 7
