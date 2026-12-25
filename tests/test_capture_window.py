"""Lifetime of volatile source text and bounded restart reads."""

from __future__ import annotations

import asyncio
import threading
import weakref
from collections.abc import Sequence
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest

from lyvure import main
from lyvure.billing import PlanGate
from lyvure.db.connection import connection_lock, write_on_worker_locked
from lyvure.db.encryption import is_integrity_error
from lyvure.db.extraction_channel_config import set_extraction_enabled
from lyvure.db.extraction_queue import QueuedMessage, count_queued, enqueue_message
from lyvure.db.proactive_signals import record_signal
from lyvure.db.source_guard import Source, source_allowed
from lyvure.extraction import pipeline, sources
from lyvure.privacy.requests import reapply_ledger, set_automatic_pause
from lyvure.readiness import Readiness
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import (
    BEFORE,
    CHANNEL_A,
    GUILD_A,
    GUILD_B,
    MEMBER,
    OTHER,
    REQUEST,
    snowflake,
)
from tests.test_client_wiring import _client, _make_message, _started_client
from tests.test_extraction_pipeline import _settings
from tests.test_privacy_capture import queue
from tests.test_privacy_recovery import remove_member
from tests.test_proactive_signals import REJECTED_TRAIL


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
                patch("lyvure.main.asyncio.sleep", side_effect=advance),
                patch("lyvure.main.check_free_space"),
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


@pytest.mark.parametrize("capture", [False, True], ids=["signals", "capture"])
async def test_one_worker_request_per_append(store: LocalStore, capture: bool) -> None:
    """Count dispatches, including a cold guild, with a bound privacy ledger."""
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        with patch.object(db, "_execute", wraps=db._execute) as dispatched:
            for _ in range(2):
                message = snowflake(BEFORE)
                if capture:
                    assert await queue(db, message)
                else:
                    await record_signal(
                        db,
                        guild_id=GUILD_A,
                        channel_id=CHANNEL_A,
                        message_id=message,
                        author_id=MEMBER,
                        decision=REJECTED_TRAIL,
                    )
            assert dispatched.await_count == 2
        assert not db.in_transaction


async def test_idle_writer_drops_the_caller_payload(store: LocalStore) -> None:
    """The driver keeps its last callable while idle. It must release the input."""

    class Body(str):
        pass

    async with store.open() as db:
        text = Body("Only the memory window needs this text")
        reference = weakref.ref(text)
        assert await enqueue_message(
            db,
            guild_id=GUILD_A,
            channel_id=CHANNEL_A,
            message_id=snowflake(BEFORE),
            content=text,
            channel_name="notice",
            author_id=MEMBER,
            now=BEFORE,
            message_created_at=BEFORE,
        )
        del text
        assert reference() is None


@pytest.mark.parametrize("failure", ["insert", "commit"])
async def test_window_failure_rolls_back_reference_and_admission(
    store: LocalStore, failure: str
) -> None:
    """A deferred foreign key fails only after every statement has succeeded."""
    async with store.open() as db:
        if failure == "commit":
            await db.executescript("""
                CREATE TEMP TABLE parents (id INTEGER PRIMARY KEY);
                CREATE TEMP TABLE references_pending (
                    parent INTEGER REFERENCES parents(id) DEFERRABLE INITIALLY DEFERRED
                );
                CREATE TEMP TRIGGER fail_window AFTER INSERT ON volatile_sources
                BEGIN INSERT INTO references_pending VALUES (1); END;
            """)
        else:
            await db.executescript("""
                CREATE TEMP TRIGGER fail_window AFTER INSERT ON volatile_sources
                BEGIN SELECT RAISE(FAIL, 'window unavailable'); END;
            """)
        source = snowflake(BEFORE)
        with pytest.raises(Exception) as failed:
            await queue(db, source)
        assert is_integrity_error(failed.value)
        assert not db.in_transaction
        for table in ("volatile_sources", "extraction_queue", "activity_counts"):
            assert not await db.execute_fetchall(f"SELECT 1 FROM {table}")
        await db.execute("DROP TRIGGER fail_window")
        assert await queue(db, source)


async def test_worker_refuses_to_join_a_foreign_transaction(store: LocalStore) -> None:
    async with store.open() as db:
        with pytest.raises(RuntimeError, match="operation lock"):
            await write_on_worker_locked(db, lambda _: True)
        await db.execute("BEGIN")
        try:
            with pytest.raises(RuntimeError, match="idle connection"):
                await queue(db, snowflake(BEFORE))
            assert db.in_transaction
        finally:
            await db.rollback()
        assert await queue(db, snowflake(BEFORE))


async def test_cancellation_and_erasure_wait_for_the_same_admission(store: LocalStore) -> None:
    """Hold the last write on the SQLite thread while the caller is cancelled."""
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()

        def hold() -> int:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(timeout=20)
            return 1

        await db.create_function("hold_admission", 0, hold)
        await db.executescript("""
            CREATE TEMP TRIGGER hold_window AFTER INSERT ON volatile_sources
            BEGIN SELECT hold_admission(); END;
        """)
        source = snowflake(BEFORE)
        appending = asyncio.create_task(queue(db, source))
        try:
            async with asyncio.timeout(20):
                await entered.wait()
            appending.cancel()
            removing = asyncio.create_task(remove_member(db, ledger))
            dispatched = asyncio.Event()
            loop.call_soon(dispatched.set)
            await dispatched.wait()
            assert connection_lock(db).locked()
            assert not appending.done() and not removing.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await appending
        await removing
        assert not db.in_transaction
        assert not await db.execute_fetchall("SELECT 1 FROM extraction_queue")
        assert not await db.execute_fetchall("SELECT 1 FROM volatile_sources")
        assert not await queue(db, source)


async def test_handlers_share_one_source_decision_only_within_the_dispatch(
    store: LocalStore,
) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await set_automatic_pause(
            db, ledger, guild_id=GUILD_A, user_id=OTHER, paused=True, now=REQUEST
        )
        client, message = _started_client(), _make_message()
        client.db = db
        message.guild.id, message.id, message.author.id = GUILD_A, snowflake(BEFORE), MEMBER

        async def handler(*args: object, **kwargs: object) -> None:
            for _ in range(2):
                assert await source_allowed(db, GUILD_A, message.id, MEMBER)

        try:
            with (
                patch("lyvure.main.handle_message", handler),
                patch("lyvure.main.handle_extraction_message", handler),
                patch.object(ledger, "withheld", wraps=ledger.withheld) as decisions,
            ):
                await client.on_message(message)
                assert decisions.await_count == 1
                await client.on_message(message)
                assert decisions.await_count == 2
                assert await source_allowed(db, GUILD_A, message.id, MEMBER)
                assert decisions.await_count == 3
        finally:
            client.db = None
            await client.close()


async def test_a_policy_change_during_lookup_requires_a_new_decision(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await set_automatic_pause(
            db, ledger, guild_id=GUILD_A, user_id=OTHER, paused=True, now=REQUEST
        )
        client, message = _started_client(), _make_message()
        client.db = db
        message.guild.id, message.id, message.author.id = GUILD_A, snowflake(BEFORE), MEMBER
        read = ledger.withheld
        raced = False
        results: list[bool] = []

        async def during_read(guild_id: int, sources: Sequence[Source]) -> set[int]:
            nonlocal raced
            result = await read(guild_id, sources)
            if not raced:
                raced = True
                await remove_member(db, ledger)
            return result

        async def handler(*args: object, **kwargs: object) -> None:
            results.append(await source_allowed(db, GUILD_A, message.id, MEMBER))
            results.append(await queue(db, message.id))
            results.append(await source_allowed(db, GUILD_B, message.id, MEMBER))

        try:
            with (
                patch("lyvure.main.handle_message", handler),
                patch("lyvure.main.handle_extraction_message", AsyncMock()),
                patch.object(ledger, "withheld", during_read),
            ):
                await client.on_message(message)
            assert raced and results == [False, False, True]
            assert await count_queued(db) == 0
        finally:
            client.db = None
            await client.close()


async def test_busy_policy_never_promotes_a_stale_read(store: LocalStore) -> None:
    """A second change during the one retry stops this input, without a loop."""
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        read = ledger.withheld
        attempts = 0

        async def change(guild_id: int, sources: Sequence[Source]) -> set[int]:
            nonlocal attempts
            result = await read(guild_id, sources)
            attempts += 1
            assert attempts <= 2
            await set_automatic_pause(
                db, ledger, guild_id=GUILD_A, user_id=OTHER, paused=attempts == 1, now=REQUEST
            )
            return result

        message = snowflake(BEFORE)
        with patch.object(ledger, "withheld", change):
            assert not await source_allowed(db, GUILD_A, message, MEMBER)
        assert attempts == 2
        assert await source_allowed(db, GUILD_A, message, MEMBER)
