"""Source-only recovery, member preferences and in-flight work on both drivers."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest

from lyvure.billing import PlanGate
from lyvure.db.connection import utc_iso, write_transaction
from lyvure.db.encryption import connect_database, create_encrypted_database, is_integrity_error
from lyvure.db.extraction_channel_config import set_extraction_enabled
from lyvure.db.extraction_queue import (
    QueuedMessage,
    count_queued,
    enqueue_message,
    read_batch,
)
from lyvure.db.source_guard import automatic_paused, source_allowed
from lyvure.extraction.pipeline import flush_due_batches
from lyvure.privacy.requests import reapply_ledger, set_automatic_pause
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.privacy_data import (
    AFTER,
    BEFORE,
    CHANNEL_A,
    GUILD_A,
    GUILD_B,
    MEMBER,
    OTHER,
    REQUEST,
    snowflake,
)
from tests.test_extraction_pipeline import _settings
from tests.test_privacy_recovery import remove_member

_RAW = "Synthetic transient batch text"
_NAME = "synthetic-channel-label"


async def queue(db: aiosqlite.Connection, message_id: int) -> bool:
    return await enqueue_message(
        db,
        guild_id=GUILD_A,
        channel_id=CHANNEL_A,
        message_id=message_id,
        channel_name=_NAME,
        content=_RAW,
        message_created_at=BEFORE,
        now=BEFORE,
        author_id=MEMBER,
    )


async def test_live_text_never_enters_a_database_image(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)
        await queue(db, snowflake(BEFORE))
        assert await db.execute_fetchall("PRAGMA temp_store") == [(2,)]
        assert await db.execute_fetchall("SELECT content,channel_name FROM extraction_queue") == [
            ("", "")
        ]
        [row] = await read_batch(db, channel_id=CHANNEL_A, limit=1)
        assert row.content == _RAW and row.channel_name == _NAME
        backup = await store.backup("window.db")
        await remove_member(db, ledger)
        assert await count_queued(db) == 0
        assert not await db.execute_fetchall("SELECT * FROM volatile_sources")

        def inspect() -> None:
            for file in store.directory.iterdir():
                if file.is_file():
                    data = file.read_bytes()
                    assert _RAW.encode() not in data and _NAME.encode() not in data

        await asyncio.to_thread(inspect)
    async with store.open(backup) as db:
        [row] = await read_batch(db, channel_id=CHANNEL_A, limit=1)
        assert row.content == row.channel_name == ""


async def _legacy_batch(store: LocalStore) -> None:
    """Seed the previous queue layout before any current schema code runs."""
    if store.key:
        await asyncio.to_thread(create_encrypted_database, store.main, store.key)
    async with connect_database(str(store.main), store.key) as db:
        await db.execute("""
            CREATE TABLE extraction_queue (
                channel_id INTEGER NOT NULL, message_id INTEGER NOT NULL, guild_id INTEGER NOT NULL,
                channel_name TEXT NOT NULL, content TEXT NOT NULL, message_created_at TEXT NOT NULL,
                enqueued_at TEXT NOT NULL, author_id INTEGER, PRIMARY KEY (channel_id,message_id)
            )
        """)
        await db.execute(
            "INSERT INTO extraction_queue VALUES (?,?,?,?,?,?,?,?)",
            (
                CHANNEL_A,
                snowflake(BEFORE),
                GUILD_A,
                _NAME,
                _RAW,
                utc_iso(BEFORE),
                utc_iso(BEFORE),
                MEMBER,
            ),
        )
        await db.commit()


async def test_legacy_batch_loses_body_but_keeps_reference(store: LocalStore) -> None:
    await _legacy_batch(store)
    async with store.open() as db:
        [row] = await read_batch(db, channel_id=CHANNEL_A, limit=1)
        assert row.content == row.channel_name == ""
        assert await db.execute_fetchall("SELECT content,channel_name FROM extraction_queue") == [
            ("", "")
        ]


@pytest.mark.parametrize("legacy", [False, True], ids=["fresh", "upgraded"])
@pytest.mark.parametrize(("name", "body"), [(_NAME, ""), ("", _RAW)], ids=["name", "body"])
async def test_durable_queue_accepts_references_only(
    store: LocalStore, legacy: bool, name: str, body: str
) -> None:
    """Check both writes on a reopened connection with no process-local guards."""
    if legacy:
        await _legacy_batch(store)
    async with store.open() as db:
        if not legacy:
            assert await queue(db, snowflake(BEFORE))
    async with connect_database(str(store.main), store.key) as db:
        for statement, values in (
            (
                "INSERT INTO extraction_queue "
                "SELECT channel_id,?,guild_id,?,?,message_created_at,enqueued_at,author_id "
                "FROM extraction_queue",
                (snowflake(AFTER), name, body),
            ),
            ("UPDATE extraction_queue SET channel_name=?,content=?", (name, body)),
        ):
            with pytest.raises(Exception) as failed:
                async with write_transaction(db):
                    await db.execute(statement, values)
            assert is_integrity_error(failed.value)
            assert not db.in_transaction
            assert await db.execute_fetchall(
                "SELECT content,channel_name FROM extraction_queue"
            ) == [("", "")]


async def test_pause_resume_and_never_import_the_gap(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await queue(db, snowflake(BEFORE))
        await asyncio.gather(
            *(
                set_automatic_pause(
                    db,
                    ledger,
                    guild_id=GUILD_A,
                    user_id=MEMBER,
                    paused=True,
                    now=REQUEST,
                )
                for _ in range(3)
            )
        )
        assert await ledger.count() == 1
        assert await count_queued(db) == 0
        assert not await queue(db, snowflake(AFTER))
        assert not await automatic_paused(db, GUILD_B, MEMBER)
        assert not await automatic_paused(db, GUILD_A, OTHER)
        await remove_member(db, ledger)
        assert await automatic_paused(db, GUILD_A, MEMBER)
        backup = await store.backup("before-resume.db")
        await set_automatic_pause(
            db, ledger, guild_id=GUILD_A, user_id=MEMBER, paused=False, now=AFTER
        )
    async with store.open(backup) as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)
        assert not await automatic_paused(db, GUILD_A, MEMBER)
        assert not await source_allowed(
            db, GUILD_A, snowflake(REQUEST + timedelta(seconds=5)), MEMBER
        )
        assert await queue(db, snowflake(AFTER + timedelta(seconds=1)))


@pytest.mark.parametrize(
    "outcome", ["fresh", "edited", "absent", "temporary", "withdrawn", "unavailable", "legacy"]
)
async def test_cold_capture_resolves_only_live_evidence(store: LocalStore, outcome: str) -> None:
    message = snowflake(BEFORE)
    async with store.open() as db:
        await set_extraction_enabled(
            db, channel_id=CHANNEL_A, guild_id=GUILD_A, enabled=True, updated_by_id=OTHER
        )
        await queue(db, message)
        if outcome == "legacy":
            await db.execute("UPDATE extraction_queue SET author_id=NULL")
            await db.commit()
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)
        if outcome == "legacy":
            await remove_member(db, ledger)

        async def fetch(row: QueuedMessage) -> discord.Message | None:
            assert row.message_id == message and not row.content
            if outcome == "absent":
                return None
            if outcome == "temporary":
                raise TimeoutError
            if outcome == "withdrawn":
                await remove_member(db, ledger)
            return SimpleNamespace(
                id=message,
                guild=SimpleNamespace(id=GUILD_A),
                channel=SimpleNamespace(id=CHANNEL_A, name=_NAME),
                author=SimpleNamespace(id=MEMBER, bot=False),
                webhook_id=None,
                interaction_metadata=None,
                content=_RAW,
                created_at=BEFORE,
                type=discord.MessageType.default,
                edited_at=REQUEST if outcome == "edited" else None,
            )

        distill = AsyncMock(return_value=[])
        with patch("lyvure.extraction.pipeline.distill_facts", distill):
            await flush_due_batches(
                db,
                MagicMock(),
                settings=_settings(),
                now=REQUEST,
                plan_gate=PlanGate.unenforced(),
                load_source=None if outcome == "unavailable" else fetch,
            )
        assert distill.await_count == int(outcome == "fresh")
        if outcome == "fresh":
            assert distill.await_args.args[0][0].content == _RAW
        assert await count_queued(db) == int(outcome in {"temporary", "unavailable"})
        assert await db.execute_fetchall("SELECT COUNT(*) FROM extraction_calls") == [
            (int(outcome == "fresh"),)
        ]
