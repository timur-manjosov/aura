"""Restore, departure and file-level checks on disposable local stores."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import aiosqlite
import pytest

from lyvure.config import DataPurgeMode
from lyvure.db.connection import utc_iso
from lyvure.db.deletion import DATA_TABLES_WITH_GUILD
from lyvure.db.encryption import create_encrypted_database, open_sync
from lyvure.db.guild_departures import get_departures, mark_departed, reconcile_departures
from lyvure.main import LyvureClient, build_intents
from lyvure.privacy.gateway import ClientGuildPresence
from lyvure.privacy.ledger import DeletionKind, DeletionLedger
from lyvure.privacy.requests import reapply_ledger
from lyvure.privacy.sweeper import run_purge_cycle
from lyvure.vector_index import active_index
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import (
    BEFORE,
    BILLING_TABLES,
    GUILD_A,
    GUILD_B,
    MEMBER,
    OTHER,
    REQUEST,
    add_candidate,
    add_fact,
    populate,
    snapshot,
)
from tests.test_deletion_ledger import FakePresence, _settings
from tests.test_privacy_recovery import remove_member

PERIOD = timedelta(days=30)
MARK = "local-only-sentinel-電子-🧪"
ONE_TICK = timedelta(microseconds=1)


def _images(directory: Path) -> bytes:
    return b"".join(p.read_bytes() for p in directory.iterdir() if p.is_file())


async def _no_live_copy(db: aiosqlite.Connection, directory: Path) -> None:
    for schema in ("main", "temp"):
        tables = await db.execute_fetchall(
            f"SELECT name FROM {schema}.sqlite_master WHERE type='table'"
        )
        for (table,) in tables:
            assert table.isidentifier()
            for row in await db.execute_fetchall(f"SELECT * FROM {schema}.{table}"):
                assert MARK not in str(tuple(row)), table
                assert MARK.encode() not in tuple(row), table
            if table.startswith("doomed_") or table == "departing_actors":
                assert not await db.execute_fetchall(f"SELECT 1 FROM temp.{table}")
    assert MARK.encode() not in await asyncio.to_thread(_images, directory)
    assert not await db.execute_fetchall("PRAGMA foreign_key_check")


async def test_member_erasure_covers_files_and_caches(
    store: LocalStore, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="lyvure")
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await add_candidate(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE, content=MARK)
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE, content=MARK)
        result = await active_index(db, GUILD_A, 384)
        assert result.facts
        if store.key is None:
            assert MARK.encode() in await asyncio.to_thread(_images, store.directory)
        else:
            assert MARK.encode() not in await asyncio.to_thread(_images, store.directory)
        await remove_member(db, ledger)
        assert not (await active_index(db, GUILD_A, 384)).facts
        await _no_live_copy(db, store.directory)
    assert MARK not in caplog.text and str(MEMBER) not in caplog.text


async def test_thirty_day_cycle_with_reinvite_and_exact_boundary(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await populate(db)
        await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE, content=MARK)
        old = await snapshot(db)
        assert (await active_index(db, GUILD_A, 384)).facts
        settings = _settings(DataPurgeMode.DELETE)
        presence = FakePresence(ready=False, members_of={GUILD_B})
        assert await mark_departed(db, guild_id=GUILD_A, now=REQUEST, grace_days=30)
        returned = REQUEST + PERIOD - ONE_TICK
        assert (
            await run_purge_cycle(db, ledger, presence, settings=settings, now=REQUEST + PERIOD)
        ).skipped_not_ready
        assert await ledger.count() == 0
        presence.ready = True
        presence.members_of.add(GUILD_A)
        assert await reconcile_departures(
            db,
            guilds_with_data={GUILD_A, GUILD_B},
            present_guild_ids=presence.members_of,
            now=returned,
            grace_days=30,
        ) == (0, 1)
        assert not await get_departures(db)
        presence.members_of.remove(GUILD_A)
        left = REQUEST + PERIOD
        assert await mark_departed(db, guild_id=GUILD_A, now=left, grace_days=30)
        assert not (
            await run_purge_cycle(
                db, ledger, presence, settings=settings, now=left + PERIOD - ONE_TICK
            )
        ).purged
        assert await ledger.count() == 0
        end = left + PERIOD
        report = await run_purge_cycle(db, ledger, presence, settings=settings, now=end)
        assert list(report.purged) == [GUILD_A]
        assert not (await active_index(db, GUILD_A, 384)).facts
        assert (await active_index(db, GUILD_B, 384)).facts
        assert not (await run_purge_cycle(db, ledger, presence, settings=settings, now=end)).purged
        after = await snapshot(db)
        for table in BILLING_TABLES:
            assert old[table] == after[table]
        for table in (*DATA_TABLES_WITH_GUILD, "guild_departures"):
            assert not await db.execute_fetchall(
                f"SELECT 1 FROM {table} WHERE guild_id=?", (GUILD_A,)
            ), table
        assert len(await ledger.entries()) == 1
        await _no_live_copy(db, store.directory)


async def test_disconnect_freezes_presence_until_resumed() -> None:
    client = LyvureClient(settings=_settings(), intents=build_intents())
    gateway = ClientGuildPresence(client)
    with patch.object(client, "is_ready", return_value=True):
        assert not gateway.is_ready()
        await client.on_ready()
        assert gateway.is_ready()
        await client.on_disconnect()
        assert not gateway.is_ready()
        await client.on_resumed()
        assert gateway.is_ready()


async def test_reconciliation_batches_one_transaction(store: LocalStore) -> None:
    async with store.open() as db:
        statements: list[str] = []
        await db.set_trace_callback(lambda sql: statements.append(sql.partition(" ")[0].strip()))
        try:
            assert await reconcile_departures(
                db, guilds_with_data=range(1, 101), present_guild_ids=(), now=REQUEST, grace_days=30
            ) == (100, 0)
            assert await reconcile_departures(
                db,
                guilds_with_data=range(1, 101),
                present_guild_ids=range(1, 61),
                now=REQUEST,
                grace_days=30,
            ) == (0, 60)
        finally:
            await db.set_trace_callback(None)
        assert statements.count("COMMIT") == 2
        assert len(await get_departures(db)) == 40


async def test_reopen_at_each_commit_boundary(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE, content=MARK)
        with patch.object(DeletionLedger, "complete", side_effect=OSError("interrupted")):
            with pytest.raises(OSError):
                await remove_member(db, ledger)
        assert (await ledger.entries())[0].completed_at is None
        await _no_live_copy(db, store.directory)
    for _ in range(2):
        async with store.open() as db, store.ledger() as ledger:
            await reapply_ledger(db, ledger, bind_empty=True)
            [entry] = await ledger.entries()
            assert entry.completed_at is not None
            await _no_live_copy(db, store.directory)


async def test_previous_journal_keeps_intents_and_completion(store: LocalStore) -> None:
    def previous() -> None:
        if store.key:
            create_encrypted_database(store.journal, store.key)
        journal = open_sync(store.journal, store.key, must_exist=False)
        try:
            journal.execute(
                "CREATE TABLE deletions(id INTEGER PRIMARY KEY AUTOINCREMENT,kind TEXT,reason TEXT,guild_id INTEGER,user_id INTEGER,mode TEXT,fact_id INTEGER,fact_created_at TEXT,requested_at TEXT,completed_at TEXT,counts TEXT)"
            )
            for completed in (False, True):
                journal.execute(
                    "INSERT INTO deletions(kind,reason,guild_id,user_id,mode,requested_at,completed_at,counts) VALUES('member','member_request',?,?,'delete_facts',?,?,?)",
                    (
                        GUILD_A,
                        MEMBER,
                        utc_iso(REQUEST),
                        utc_iso(REQUEST) if completed else None,
                        "{}" if completed else None,
                    ),
                )
            journal.commit()
        finally:
            journal.close()

    await asyncio.to_thread(previous)
    async with store.open() as db, store.ledger() as ledger:
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE, content=MARK)
        await reapply_ledger(db, ledger)
        await _no_live_copy(db, store.directory)
    async with store.ledger() as again:
        entries = await again.entries()
        assert [x.entry_id for x in entries] == [1, 2]
        assert all(x.completed_at and x.kind is DeletionKind.MEMBER for x in entries)


async def test_busy_wal_requires_a_completed_checkpoint(store: LocalStore) -> None:
    """A pinned snapshot prevents a success receipt, even with no rows left to retry."""
    from lyvure.db.encryption import connect_database

    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE, content=MARK)
        await db.execute("PRAGMA busy_timeout=1")
        async with connect_database(str(store.main), store.key) as reader:
            await reader.execute("BEGIN")
            assert await reader.execute_fetchall("SELECT id FROM facts")
            for operation in (remove_member, reapply_ledger):
                with pytest.raises(RuntimeError, match="checkpoint pending"):
                    await operation(db, ledger)
                assert not await db.execute_fetchall("SELECT id FROM facts")
                assert (await ledger.entries())[0].completed_at is None
                assert (await db.execute_fetchall("SELECT sequence FROM privacy_checkpoint"))[0][
                    0
                ] == 0
            await reader.rollback()
        await reapply_ledger(db, ledger)
        assert (await ledger.entries())[0].completed_at is not None
        await _no_live_copy(db, store.directory)


async def test_cancel_during_receipt_waits_for_durability(store: LocalStore) -> None:
    """The UI can disappear while an accepted intent is committing."""
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE, content=MARK)
        complete = ledger.complete
        entered, release = asyncio.Event(), asyncio.Event()

        async def hold(*args: object, **kwargs: object) -> None:
            entered.set()
            await release.wait()
            await complete(*args, **kwargs)  # type: ignore[arg-type]

        with patch.object(ledger, "complete", side_effect=hold):
            task = asyncio.create_task(remove_member(db, ledger))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                task.cancel()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert (await ledger.entries())[0].completed_at is not None
        assert (await db.execute_fetchall("SELECT sequence FROM privacy_checkpoint"))[0][0] == 1
        await _no_live_copy(db, store.directory)


async def test_erasure_can_seek_every_child_reference(store: LocalStore) -> None:
    """Each parent removal can check dependents without scanning unrelated guilds."""
    async with store.open() as db:
        fields = await db.execute_fetchall("""
            SELECT m.name,f."from" FROM sqlite_master m,pragma_foreign_key_list(m.name) f
            WHERE m.type='table'
        """)
        assert fields
        missing = []
        for table, field in fields:
            plan = await db.execute_fetchall(
                f"EXPLAIN QUERY PLAN SELECT rowid FROM {table} WHERE {field}=?", (1,)
            )
            if any(row[-1].startswith("SCAN") for row in plan):
                missing.append((table, field))
        assert not missing


async def test_shared_tail_is_repaired_once_and_in_scope(store: LocalStore) -> None:
    """A large fan-in and an internal cycle must both terminate."""
    async with store.open() as db, store.ledger() as ledger:
        ids = [
            await add_fact(db, guild_id=GUILD_A, author=author, when=BEFORE + timedelta(seconds=i))
            for i, author in enumerate((OTHER, OTHER, OTHER, MEMBER, MEMBER, OTHER, MEMBER, MEMBER))
        ]
        a, b, c, d, e, f, g, h = ids
        await db.executemany(
            "UPDATE facts SET status='superseded',superseded_by_id=? WHERE id=?",
            [(d, a), (d, b), (g, c), (e, d), (f, e), (h, g), (g, h)],
        )
        await db.commit()
        await remove_member(db, ledger)
        assert list(
            await db.execute_fetchall("SELECT id,superseded_by_id FROM facts ORDER BY id")
        ) == [(a, f), (b, f), (c, None), (f, None)]
        assert not await db.execute_fetchall("PRAGMA foreign_key_check")
