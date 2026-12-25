"""Independently exercise cached decisions, late writers and anonymous spend."""

from __future__ import annotations

import asyncio
import threading
from datetime import timedelta
from unittest.mock import patch

import pytest

from lyvure import vector_index
from lyvure.db.connection import utc_day
from lyvure.db.proactive_signals import record_signal
from lyvure.db.proactive_state import count_escalations_on, try_acquire_escalation_slot
from lyvure.db.repository import create_fact
from lyvure.privacy.author_lookup import lookup_missing_authors
from lyvure.privacy.requests import reapply_ledger
from lyvure.retrieval.index_cache import LexicalIndexCache
from lyvure.retrieval.lexical import LexicalIndex
from lyvure.vector_index import active_index
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.privacy_data import (
    BEFORE,
    CHANNEL_A,
    EMBEDDING,
    GUILD_A,
    MEMBER,
    OTHER,
    REQUEST,
    add_fact,
    snowflake,
)
from tests.test_privacy_recovery import remove_member
from tests.test_proactive_signals import REJECTED_TRAIL


@pytest.mark.parametrize("oversize", [False, True])
async def test_cached_text_and_vectors_are_revoked_synchronously(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, oversize: bool
) -> None:
    if oversize:
        monkeypatch.setattr(vector_index, "_MAX_BYTES", 1)
    cache = LexicalIndexCache()
    async with store.open() as db, store.ledger() as ledger:
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        old = await active_index(db, GUILD_A, 384)
        cache.index_for(GUILD_A, old.texts)
        assert cache.statistics().guilds == 1
        await remove_member(db, ledger)
        assert cache.statistics().guilds == 0 and not cache.statistics().cached_bytes
        cache.index_for(GUILD_A, old.texts)
        assert cache.statistics().guilds == 0
        assert not (await active_index(db, GUILD_A, 384)).facts


@pytest.mark.parametrize("oversize", [False, True])
async def test_lexical_build_cannot_republish_an_expired_snapshot(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, oversize: bool
) -> None:
    if oversize:
        monkeypatch.setattr(vector_index, "_MAX_BYTES", 1)
    cache = LexicalIndexCache()
    entered, finish = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    build = LexicalIndex.build

    def blocking(data: tuple[tuple[int, str], ...]) -> LexicalIndex:
        loop.call_soon_threadsafe(entered.set)
        assert finish.wait(timeout=10)
        return build(data)

    async with store.open() as db, store.ledger() as ledger:
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        old = await active_index(db, GUILD_A, 384)
        with patch.object(LexicalIndex, "build", side_effect=blocking):
            task = asyncio.create_task(asyncio.to_thread(cache.index_for, GUILD_A, old.texts))
            try:
                await asyncio.wait_for(entered.wait(), timeout=10)
                await remove_member(db, ledger)
            finally:
                finish.set()
            await task
        assert cache.statistics().guilds == 0


async def test_member_diagnostics_detach_without_refunding_an_escalation(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)
        first, second = snowflake(BEFORE), snowflake(BEFORE)
        for message, actor in ((first, MEMBER), (second, OTHER)):
            await record_signal(
                db,
                guild_id=GUILD_A,
                channel_id=CHANNEL_A,
                message_id=message,
                decision=REJECTED_TRAIL,
                author_id=actor,
            )
            result = await try_acquire_escalation_slot(
                db,
                guild_id=GUILD_A,
                channel_id=CHANNEL_A,
                message_id=message,
                daily_cap=2,
                cooldown_seconds=0,
                now=BEFORE,
                author_id=actor,
            )
            assert result.granted
        await remove_member(db, ledger)
        for table in ("proactive_signals", "proactive_escalations"):
            rows = await db.execute_fetchall(f"SELECT message_id FROM {table} WHERE message_id>0")
            assert rows == [(second,)]
        assert await count_escalations_on(db, guild_id=GUILD_A, day=utc_day(BEFORE)) == 2
        await record_signal(
            db,
            guild_id=GUILD_A,
            channel_id=CHANNEL_A,
            message_id=first,
            decision=REJECTED_TRAIL,
            author_id=MEMBER,
        )
        assert await db.execute_fetchall("SELECT message_id FROM proactive_signals") == [(second,)]


async def test_late_author_resolution_obeys_existing_request(store: LocalStore) -> None:
    class Source:
        async def author_of(self, channel_id: int, message_id: int) -> int:
            return MEMBER

    async with store.open() as db, store.ledger() as ledger:
        await add_fact(db, guild_id=GUILD_A, author=None, when=BEFORE)
        await remove_member(db, ledger)
        await lookup_missing_authors(db, Source(), pause_seconds=0)
        assert not await db.execute_fetchall("SELECT id FROM facts")


async def test_manual_write_obeys_source_boundary(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await remove_member(db, ledger)
        with pytest.raises(ValueError, match="source"):
            await create_fact(
                db,
                guild_id=GUILD_A,
                channel_id=CHANNEL_A,
                message_id=snowflake(BEFORE),
                source_author_id=MEMBER,
                content="note",
                embedding=EMBEDDING,
            )
        await create_fact(
            db,
            guild_id=GUILD_A,
            channel_id=CHANNEL_A,
            message_id=snowflake(REQUEST + timedelta(days=1)),
            source_author_id=MEMBER,
            content="new",
            embedding=EMBEDDING,
        )
        assert await db.execute_fetchall("SELECT content FROM facts") == [("new",)]


async def test_removal_during_a_question_stops_processing(store: LocalStore) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from tests.test_ask_command import _fake_settings, _invoke_ask, _make_interaction

    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)
        caller = _make_interaction(
            db=db,
            embedding_model=MagicMock(),
            settings=_fake_settings(),
            guild_id=GUILD_A,
            user_id=MEMBER,
        )
        entered, release = asyncio.Event(), asyncio.Event()

        async def hold(*args: object, **kwargs: object) -> None:
            entered.set()
            await release.wait()

        caller.delete_original_response = AsyncMock()
        with (
            patch("lyvure.commands.ask.score_active_facts", side_effect=hold),
            patch("lyvure.commands.ask.retrieve_for_question", new_callable=AsyncMock) as ranked,
        ):
            task = asyncio.create_task(_invoke_ask(caller, "Which time?"))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                await remove_member(db, ledger)
                assert not await db.execute_fetchall("SELECT 1 FROM ask_calls")
            finally:
                release.set()
                await task
            ranked.assert_not_awaited()
        caller.delete_original_response.assert_awaited_once()


async def test_purge_retires_pending_and_draining_aggregates(store: LocalStore) -> None:
    from lyvure.db import source_guard
    from lyvure.db.proactive_intake import IntakeReason, add_intake_counts
    from lyvure.privacy.ledger import DeletionReason
    from lyvure.privacy.requests import execute_guild_purge
    from lyvure.proactive.intake import IntakeCounter
    from tests.privacy_data import AFTER, GUILD_B

    async with store.open() as db, store.ledger() as ledger:
        intake = IntakeCounter()
        source_guard.watch_purges(db, intake)
        for guild in (GUILD_A, GUILD_B):
            intake.note(guild, IntakeReason.CHANNEL_OFF, now=BEFORE)
        entered, release = asyncio.Event(), asyncio.Event()

        async def pending(*args: object, **kwargs: object) -> None:
            entered.set()
            await release.wait()
            await add_intake_counts(*args, **kwargs)

        with patch("lyvure.proactive.intake.add_intake_counts", side_effect=pending):
            task = asyncio.create_task(intake.flush(db, now=AFTER))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                intake.note(GUILD_A, IntakeReason.CHANNEL_OFF, now=BEFORE)
                await execute_guild_purge(
                    db, ledger, guild_id=GUILD_A, reason=DeletionReason.ADMIN_REQUEST, now=REQUEST
                )
                assert not intake.pending()
            finally:
                release.set()
                await task
        assert list(await db.execute_fetchall("SELECT guild_id FROM proactive_intake")) == [
            (GUILD_B,)
        ]


def test_speaker_keys_are_transient_buckets() -> None:
    from lyvure.proactive.grace import GraceRegistry

    registry = GraceRegistry()
    with registry.observe(channel_id=CHANNEL_A, asker_id=MEMBER, message_id=1):
        assert str(MEMBER) not in repr(registry._observed)
        registry.notice_human_message(channel_id=CHANNEL_A, author_id=OTHER, message_id=2)
        assert str(OTHER) not in repr(registry._observed)
    assert not registry._observed
