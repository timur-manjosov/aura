"""Replaying a withdrawal against a snapshot taken before author attribution."""

from __future__ import annotations

import asyncio
from typing import Final

import aiosqlite
import pytest

from lyvure.db.deletion import MemberDeletionMode
from lyvure.db.encryption import DatabaseOpenError
from lyvure.db.pending_facts import confirm_pending_fact
from lyvure.privacy.author_lookup import lookup_missing_authors
from lyvure.privacy.ledger import DeletionKind, DeletionLedger, DeletionReason, LedgerEntry
from lyvure.privacy.requests import execute_member_deletion, reapply_ledger
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.privacy_data import (
    AFTER,
    BEFORE,
    GUILD_A,
    GUILD_B,
    MEMBER,
    OTHER,
    REQUEST,
    add_candidate,
    add_fact,
    snowflake,
)

_LABEL: Final = "Legacy reference"
_RETAIN: Final = "Leave intact"


class _Author:
    """Resolve the synthetic source without contacting the gateway."""

    async def author_of(self, channel_id: int, message_id: int) -> int:
        return MEMBER


async def _erase(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    mode: MemberDeletionMode,
    guild_id: int | None = GUILD_A,
) -> None:
    await execute_member_deletion(
        db,
        ledger,
        guild_id=guild_id,
        user_id=MEMBER,
        mode=mode,
        reason=DeletionReason.MEMBER_REQUEST,
        now=REQUEST,
    )


async def _verify(db: aiosqlite.Connection, mode: MemberDeletionMode) -> None:
    expected = [(_RETAIN, OTHER)]
    if mode == MemberDeletionMode.UNLINK:
        expected.insert(0, (_LABEL, None))
        assert await db.execute_fetchall(
            "SELECT channel_id,message_id FROM facts WHERE content=?", (_LABEL,)
        ) == [(0, 0)]
    assert (
        await db.execute_fetchall(
            "SELECT content, source_author_id FROM facts WHERE guild_id=? ORDER BY id", (GUILD_A,)
        )
        == expected
    )
    assert not await db.execute_fetchall("SELECT id FROM pending_facts")
    assert await db.execute_fetchall("SELECT content FROM facts WHERE guild_id=?", (GUILD_B,)) == [
        (_RETAIN,)
    ]
    assert not await db.execute_fetchall("PRAGMA foreign_key_check")


@pytest.mark.parametrize("lookup_first", [False, True])
@pytest.mark.parametrize("mode", list(MemberDeletionMode))
async def test_lookup_and_member_request_commute_on_older_snapshot(
    store: LocalStore, lookup_first: bool, mode: MemberDeletionMode
) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await add_fact(db, guild_id=GUILD_A, author=None, when=BEFORE, content=_LABEL)
        await add_candidate(db, guild_id=GUILD_A, author=None, when=BEFORE, content=_LABEL)
        await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE, content=_RETAIN)
        await add_fact(db, guild_id=GUILD_B, author=MEMBER, when=BEFORE, content=_RETAIN)
        old = await store.backup("pre-lookup.db")
        if lookup_first:
            await lookup_missing_authors(db, _Author(), pause_seconds=0)
        await _erase(db, ledger, mode)
        if not lookup_first:
            await lookup_missing_authors(db, _Author(), pause_seconds=0)
        await _verify(db, mode)
        assert _LABEL not in repr(await ledger.entries())
    for _ in range(2):
        async with store.open(old) as db, store.ledger() as ledger:
            await reapply_ledger(db, ledger)
            await _verify(db, mode)


async def test_global_lookup_still_obeys_message_time(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        for guild in (GUILD_A, GUILD_B):
            await add_fact(db, guild_id=guild, author=None, when=BEFORE, content=_LABEL)
            await add_fact(db, guild_id=guild, author=None, when=AFTER, content=_RETAIN)
        old = await store.backup("both.db")
        await lookup_missing_authors(db, _Author(), pause_seconds=0)
        await _erase(db, ledger, MemberDeletionMode.DELETE_FACTS, guild_id=None)
    async with store.open(old) as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)
        assert await db.execute_fetchall("SELECT content FROM facts") == [(_RETAIN,)] * 2


async def test_lookup_waiting_on_gateway_uses_original_cutoff(store: LocalStore) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class Held:
        async def author_of(self, channel_id: int, message_id: int) -> int:
            started.set()
            await release.wait()
            return MEMBER

    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await add_fact(db, guild_id=GUILD_A, author=None, when=BEFORE, content=_LABEL)
        lookup = asyncio.create_task(lookup_missing_authors(db, Held(), pause_seconds=0))
        await started.wait()
        try:
            await _erase(db, ledger, MemberDeletionMode.DELETE_FACTS)
            await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=AFTER, content=_RETAIN)
            backup = await store.backup("while-waiting.db")
        finally:
            release.set()
            await lookup
        assert await db.execute_fetchall("SELECT content FROM facts") == [(_RETAIN,)]
    async with store.open(backup) as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)
        assert await db.execute_fetchall("SELECT content FROM facts") == [(_RETAIN,)]


async def test_attribution_survives_confirmation_and_only_extends_legacy_origins(
    store: LocalStore,
) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        candidate = await add_candidate(db, guild_id=GUILD_A, author=None, when=BEFORE)
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        backup = await store.backup("candidate.db")
        await lookup_missing_authors(db, _Author(), pause_seconds=0)
        await confirm_pending_fact(db, guild_id=GUILD_A, pending_id=candidate, resolved_by_id=OTHER)
        [(msg,)] = await db.execute_fetchall(
            "SELECT message_id FROM facts WHERE author_looked_up=1"
        )
        await _erase(db, ledger, MemberDeletionMode.DELETE_FACTS)
        [entry] = await ledger.entries()
        assert entry.origins == f"[[{GUILD_A},{msg}]]"
        assert str(msg) not in repr(entry)
    async with store.open(backup) as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)
        assert not await db.execute_fetchall("SELECT id FROM pending_facts")
        assert not await db.execute_fetchall("SELECT id FROM facts")


async def test_lookup_keeps_workset_and_remaining_count_separate(store: LocalStore) -> None:
    async with store.open() as db:
        for _ in range(8):
            await add_fact(db, guild_id=GUILD_A, author=None, when=BEFORE)
        commands: list[str] = []
        await db.set_trace_callback(commands.append)
        try:
            result = await lookup_missing_authors(db, _Author(), limit=2, pause_seconds=0)
        finally:
            await db.set_trace_callback(None)
        assert (result.resolved, result.remaining) == (2, 6)
        batches = [sql.upper() for sql in commands if "SELECT CHANNEL_ID" in sql.upper()]
        assert len(batches) == 2
        assert "LIMIT 2" in batches[0] and "COUNT(*)" in batches[1]


async def test_origin_shape_scope_and_time_are_checked_before_append(store: LocalStore) -> None:
    async with store.ledger() as ledger:
        for encoded in (
            "[]",
            "null",
            "malformed",
            f"[[{GUILD_B},1]]",
            f"[[{GUILD_A},{snowflake(AFTER)}]]",
        ):
            with pytest.raises(DatabaseOpenError, match="origin"):
                await ledger.record(
                    LedgerEntry(
                        kind=DeletionKind.MEMBER,
                        reason=DeletionReason.MEMBER_REQUEST,
                        requested_at=REQUEST,
                        guild_id=GUILD_A,
                        user_id=MEMBER,
                        mode=MemberDeletionMode.DELETE_FACTS,
                        origins=encoded,
                    )
                )
        assert await ledger.entries() == []


async def test_ordinary_erasure_retains_no_origin_extension(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        await add_candidate(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        await _erase(db, ledger, MemberDeletionMode.DELETE_FACTS)
        [entry] = await ledger.entries()
        assert entry.origins is None
