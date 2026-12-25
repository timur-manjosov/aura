"""Repeated cancellation and delayed erasure recovery on both storage drivers."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import aiosqlite
import pytest

from lyvure.db.connection import connection_lock, write_through, write_transaction
from lyvure.db.deletion import DeletionCounts
from lyvure.db.repository import get_active_facts
from lyvure.privacy.ledger import LedgerEntry
from lyvure.privacy.requests import reapply_ledger
from lyvure.readiness import Readiness
from lyvure.vector_index import active_index
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import BEFORE, GUILD_A, MEMBER, add_fact
from tests.test_privacy_recovery import remove_member


async def _deliver_cancel(task: asyncio.Task[None]) -> None:
    """Let one cancellation reach the blocked task before the next arrives."""
    assert task.cancel()
    loop = asyncio.get_running_loop()
    ack = loop.create_future()
    loop.call_soon(ack.set_result, None)
    await ack


async def test_multiple_cancellations_join_publication() -> None:
    blocked = asyncio.Event()
    entered = asyncio.Event()
    published = asyncio.Event()

    async def publish() -> None:
        entered.set()
        await blocked.wait()
        published.set()

    job = asyncio.create_task(write_through(publish()))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        for _ in range(3):
            await _deliver_cancel(job)
            assert not job.done()
    finally:
        blocked.set()
        await asyncio.gather(job, return_exceptions=True)
        await asyncio.wait_for(published.wait(), timeout=5)
    assert job.cancelled()


async def test_rollback_holds_the_lock_through_repeated_cancellation(store: LocalStore) -> None:
    async with store.open() as db:
        entered, release = asyncio.Event(), asyncio.Event()
        rolling = asyncio.Event()
        rollback = db.rollback

        async def hold() -> None:
            rolling.set()
            await release.wait()
            await rollback()

        async def update() -> None:
            async with write_transaction(db, immediate=True):
                entered.set()
                await asyncio.Event().wait()

        with patch.object(db, "rollback", side_effect=hold):
            job = asyncio.create_task(update())
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                await _deliver_cancel(job)
                await asyncio.wait_for(rolling.wait(), timeout=5)
                await _deliver_cancel(job)
                assert connection_lock(db).locked() and not job.done()
            finally:
                release.set()
                await asyncio.gather(job, return_exceptions=True)
        assert not db.in_transaction and job.cancelled()
        assert not connection_lock(db).locked()


async def test_readers_wait_for_recovery_after_a_durable_request(store: LocalStore) -> None:
    """A rejected store operation must not leave the former view available."""
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        assert (await active_index(db, GUILD_A, 384)).facts
        ready = Readiness(
            db, ledger, gateway=lambda: True, workers=lambda: True, monotonic=lambda: 0
        )
        assert await ready.check()
        with patch("lyvure.privacy.requests.reapply_entry", side_effect=OSError("interrupted")):
            with pytest.raises(OSError):
                await remove_member(db, ledger)
            assert (await ledger.entries())[0].completed_at is None
            assert not await ready.check()
            with pytest.raises(RuntimeError, match="replay"):
                await get_active_facts(db, GUILD_A)
            with pytest.raises(RuntimeError, match="replay"):
                await active_index(db, GUILD_A, 384)
            assert not await ready.recover()
            assert not await ready.check()
        assert await ready.recover()
        assert await ready.check()
        assert not await get_active_facts(db, GUILD_A)
        assert not (await active_index(db, GUILD_A, 384)).facts
        assert (await ledger.entries())[0].completed_at
        assert (await reapply_ledger(db, ledger)).total == 0
        await ready.close()


async def test_lock_rechecks_an_existing_waiter_after_replay_failure(store: LocalStore) -> None:
    async with store.open() as db:
        entered = asyncio.Event()

        async def sample() -> None:
            entered.set()
            await get_active_facts(db, GUILD_A)

        lock = connection_lock(db)
        async with lock:
            waiter = asyncio.create_task(sample())
            await asyncio.wait_for(entered.wait(), timeout=5)
            with pytest.raises(OSError), lock.replay():
                raise OSError("interrupted")
        with pytest.raises(RuntimeError, match="replay"):
            await asyncio.wait_for(waiter, timeout=5)
        assert not lock.locked()


async def test_local_monitor_recovers_without_gateway_service(store: LocalStore) -> None:
    from lyvure import main
    from tests.test_client_wiring import _client

    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        with patch("lyvure.privacy.requests.reapply_entry", side_effect=OSError("interrupted")):
            with pytest.raises(OSError):
                await remove_member(db, ledger)
        client = _client()
        client.gateway_online = False
        client.readiness = Readiness(db, ledger, gateway=lambda: False, workers=lambda: True)
        ticks = []

        async def advance(interval: float) -> None:
            ticks.append(interval)
            if len(ticks) == 2:
                client.stopping = True

        with (
            patch("lyvure.main.asyncio.sleep", side_effect=advance),
            patch("lyvure.main.check_free_space"),
        ):
            await main._watch(client)
        assert ticks == [main.PROBE_INTERVAL] * 2
        assert not await get_active_facts(db, GUILD_A)
        assert (await ledger.entries())[0].completed_at
        assert not await client.readiness.check()
        client.readiness = None
        await client.close()


@pytest.mark.parametrize("fails", [False, True])
async def test_storage_observers_wait_through_publication(store: LocalStore, fails: bool) -> None:
    """Readers see either final state or explicit unavailability across all replay steps."""
    from lyvure.privacy.requests import reapply_entry

    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        applying, resume = asyncio.Event(), asyncio.Event()
        waiting, admitted = asyncio.Event(), asyncio.Event()

        async def hold(conn: aiosqlite.Connection, entry: LedgerEntry) -> DeletionCounts:
            applying.set()
            await resume.wait()
            if fails:
                raise OSError("interrupted")
            return await reapply_entry(conn, entry)

        async def read() -> int:
            waiting.set()
            async with connection_lock(db):
                admitted.set()
                [(count,)] = await db.execute_fetchall("SELECT COUNT(*) FROM facts")
                return int(count)

        with patch("lyvure.privacy.requests.reapply_entry", side_effect=hold):
            job = asyncio.create_task(remove_member(db, ledger))
            await asyncio.wait_for(applying.wait(), timeout=5)
            reader = asyncio.create_task(read())
            try:
                await asyncio.wait_for(waiting.wait(), timeout=5)
                early = admitted.is_set()
            finally:
                resume.set()
                outcomes = await asyncio.wait_for(
                    asyncio.gather(job, reader, return_exceptions=True), timeout=10
                )
        assert not early
        if fails:
            assert isinstance(outcomes[0], OSError)
            assert isinstance(outcomes[1], RuntimeError) and not admitted.is_set()
            await reapply_ledger(db, ledger)
        else:
            assert outcomes == [None, 0]
        assert not await get_active_facts(db, GUILD_A)


async def test_live_selection_expires_at_acceptance_before_followup_io(store: LocalStore) -> None:
    from lyvure.db.source_guard import observe
    from lyvure.privacy.history import Head

    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        accepted, resume = asyncio.Event(), asyncio.Event()
        verify = ledger.verify_head

        async def hold(checkpoint: Head | None = None) -> Head:
            head = await verify(checkpoint)
            if head.sequence:
                accepted.set()
                await resume.wait()
            return head

        with (
            observe(db, GUILD_A) as selection,
            patch.object(ledger, "verify_head", side_effect=hold),
        ):
            job = asyncio.create_task(remove_member(db, ledger))
            try:
                await asyncio.wait_for(accepted.wait(), timeout=5)
                assert selection.expired
            finally:
                resume.set()
                await job


async def test_cancellation_during_begin_joins_the_driver_before_unlock(store: LocalStore) -> None:
    """A cancelled BEGIN may still acquire the database writer after cancellation."""
    import threading

    loop = asyncio.get_running_loop()
    entering = asyncio.Event()
    release = threading.Event()
    rolled_back = threading.Event()

    def hold(statement: str) -> None:
        if statement == "BEGIN IMMEDIATE":
            loop.call_soon_threadsafe(entering.set)
            release.wait(timeout=20)
        elif statement == "ROLLBACK":
            rolled_back.set()

    async with store.open() as db:

        async def open_writer() -> None:
            async with write_transaction(db, immediate=True):
                pytest.fail("The cancelled writer must not run")

        await db.set_trace_callback(hold)
        job = asyncio.create_task(open_writer())
        try:
            await asyncio.wait_for(entering.wait(), timeout=10)
            for _ in range(2):
                await _deliver_cancel(job)
                assert connection_lock(db).locked() and not job.done()
        finally:
            release.set()
            await asyncio.gather(job, return_exceptions=True)
            await db.set_trace_callback(None)
        assert job.cancelled() and rolled_back.is_set()
        assert not db.in_transaction and not connection_lock(db).locked()
        async with write_transaction(db, immediate=True):
            await db.execute("SELECT 1")


@pytest.mark.parametrize("report", [False, True])
async def test_server_erasure_batches_regular_and_dependent_tables(
    store: LocalStore, report: bool
) -> None:
    """One unit of work, one commit or rollback and at most one checkpoint."""
    from lyvure.db.deletion import purge_guild
    from tests.privacy_data import REQUEST, populate, snapshot

    async with store.open() as db:
        await populate(db)
        original = await snapshot(db)
        with patch.object(db, "_execute", wraps=db._execute) as dispatched:
            counts = await purge_guild(db, guild_id=GUILD_A, before=REQUEST, dry_run=report)
            assert counts.rows["facts"] and counts.rows["pending_facts"]
            assert dispatched.await_count == (2 if report else 3)
        assert not db.in_transaction
        assert (original == await snapshot(db)) is report
        assert not await db.execute_fetchall("PRAGMA foreign_key_check")


async def test_member_selection_is_one_statement_for_the_entire_set(store: LocalStore) -> None:
    """The driver must never return all affected IDs for individual reinsertion."""
    from lyvure.db.connection import utc_iso
    from lyvure.db.deletion import MemberDeletionMode, forget_member
    from tests.privacy_data import CHANNEL_A, EMBEDDING, REQUEST, snowflake

    async with store.open() as db:
        size = 1_000
        await db.executemany(
            "INSERT INTO facts(guild_id,channel_id,message_id,content,embedding,status,created_at,source_author_id) "
            "VALUES(?,?,?,'rule',?,'active',?,?)",
            [
                (GUILD_A, CHANNEL_A, snowflake(BEFORE), EMBEDDING, utc_iso(BEFORE), MEMBER)
                for _ in range(size)
            ],
        )
        await db.commit()
        selected = 0

        def count(sql: str) -> None:
            nonlocal selected
            if sql.startswith("INSERT") and "INTO doomed_facts" in sql:
                selected += 1

        await db.set_trace_callback(count)
        try:
            result = await forget_member(
                db,
                user_id=MEMBER,
                guild_id=GUILD_A,
                mode=MemberDeletionMode.DELETE_FACTS,
                before=REQUEST,
            )
        finally:
            await db.set_trace_callback(None)
        assert result.rows == {"facts": size}
        assert selected == 1
        assert not await db.execute_fetchall("SELECT 1 FROM facts")


async def test_erasure_refuses_a_foreign_write_without_ending_it(store: LocalStore) -> None:
    """Reject a non-idle connection before assuming ownership of the transaction."""
    from lyvure.db.deletion import purge_guild
    from tests.privacy_data import REQUEST

    async with store.open() as db:
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        await db.execute("UPDATE facts SET content='local change'")
        try:
            with pytest.raises(RuntimeError, match="idle connection"):
                await purge_guild(db, guild_id=GUILD_A, before=REQUEST)
            assert db.in_transaction
            assert await db.execute_fetchall("SELECT content FROM facts") == [("local change",)]
        finally:
            await db.rollback()


async def test_last_purge_step_failure_restores_every_table(store: LocalStore) -> None:
    """The last dependency must be able to veto all preceding work on both drivers."""
    from lyvure.db.deletion import purge_guild
    from lyvure.db.encryption import is_integrity_error
    from lyvure.db.guild_departures import mark_departed
    from tests.privacy_data import REQUEST, populate, snapshot

    async with store.open() as db:
        await populate(db)
        await mark_departed(db, guild_id=GUILD_A, now=BEFORE, grace_days=30)
        original = await snapshot(db)
        await db.executescript("""
            CREATE TEMP TRIGGER stop_final_delete BEFORE DELETE ON guild_departures
            BEGIN SELECT RAISE(ABORT, 'fixture'); END;
        """)
        with pytest.raises(Exception) as failure:
            await purge_guild(db, guild_id=GUILD_A, before=REQUEST)
        assert is_integrity_error(failure.value)
        assert not db.in_transaction and await snapshot(db) == original
        await db.execute("DROP TRIGGER stop_final_delete")
        assert (await purge_guild(db, guild_id=GUILD_A, before=REQUEST)).total
        assert not await db.execute_fetchall("PRAGMA foreign_key_check")


async def test_worker_erasure_finishes_under_repeated_cancellation(store: LocalStore) -> None:
    """Hold the SQL driver and let the loop deliver cancellation before commit."""
    import threading

    from lyvure.db.deletion import purge_guild
    from tests.privacy_data import REQUEST

    loop = asyncio.get_running_loop()
    inside = asyncio.Event()
    release = threading.Event()

    def hold() -> int:
        loop.call_soon_threadsafe(inside.set)
        assert release.wait(timeout=20)
        return 1

    async with store.open() as db:
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        await db.create_function("hold_delete", 0, hold)
        await db.executescript("""
            CREATE TEMP TRIGGER hold_fact BEFORE DELETE ON facts
            BEGIN SELECT hold_delete(); END;
        """)

        async def erase() -> None:
            await purge_guild(db, guild_id=GUILD_A, before=REQUEST)

        job = asyncio.create_task(erase())
        try:
            await asyncio.wait_for(inside.wait(), timeout=10)
            for _ in range(2):
                await _deliver_cancel(job)
                assert connection_lock(db).locked() and not job.done()
        finally:
            release.set()
            await asyncio.gather(job, return_exceptions=True)
        assert job.cancelled() and not db.in_transaction and not connection_lock(db).locked()
        assert not await db.execute_fetchall("SELECT 1 FROM facts")
        assert not await db.execute_fetchall(
            "SELECT 1 FROM temp.sqlite_master WHERE name LIKE 'doomed_%'"
        )
    async with store.open() as db:
        assert not await db.execute_fetchall("SELECT 1 FROM facts")
