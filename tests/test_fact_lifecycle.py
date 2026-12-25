"""Synthetic fact enrichment across commits, erasure and service shutdown."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest
from fastembed import TextEmbedding

from lyvure import facts_service, variants_service
from lyvure.config import load_settings
from lyvure.db.deletion import MemberDeletionMode, forget_fact, forget_member
from lyvure.db.models import Fact
from lyvure.db.repository import get_fact_by_id
from lyvure.privacy.requests import reapply_ledger
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import BEFORE, GUILD_A, GUILD_B, MEMBER, OTHER, REQUEST, add_fact
from tests.test_client_wiring import _client
from tests.test_privacy_recovery import remove_member
from tests.test_variants_service import AUDIT_MODEL, GENERATION_MODEL, _configured_llm  # noqa:F401


async def _fact(db: aiosqlite.Connection, guild: int, author: int) -> Fact:
    key = await add_fact(db, guild_id=guild, author=author, when=BEFORE)
    fact = await get_fact_by_id(db, guild_id=guild, fact_id=key)
    assert fact is not None
    return fact


@pytest.mark.parametrize("kind", ["member", "single"])
async def test_commit_cancels_only_affected_work(store: LocalStore, kind: str) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        facts = [
            await _fact(db, GUILD_A, MEMBER),
            await _fact(db, GUILD_A, OTHER),
            await _fact(db, GUILD_B, MEMBER),
        ]
        started, release = asyncio.Event(), asyncio.Event()
        tasks: dict[int, asyncio.Task[object]] = {}

        async def hold(
            _db: aiosqlite.Connection, _model: TextEmbedding, fact: Fact
        ) -> list[object]:
            task = asyncio.current_task()
            assert task is not None
            tasks[fact.id] = task
            if len(tasks) == len(facts):
                started.set()
            await release.wait()
            return []

        with patch.object(facts_service, "generate_variants_for_fact", side_effect=hold):
            try:
                for fact in facts:
                    facts_service._schedule_variant_generation(db, MagicMock(), fact)
                await asyncio.wait_for(started.wait(), 5)
                await forget_member(
                    db,
                    user_id=MEMBER,
                    guild_id=GUILD_A,
                    mode=MemberDeletionMode.DELETE_FACTS,
                    before=REQUEST,
                    dry_run=True,
                )
                assert not any(t.cancelling() for t in tasks.values())
                if kind == "member":
                    await remove_member(db, ledger)
                else:
                    await forget_fact(db, guild_id=GUILD_A, fact_id=facts[0].id)
                assert [bool(tasks[f.id].cancelling()) for f in facts] == [True, False, False]
            finally:
                release.set()
                await asyncio.gather(*tasks.values(), return_exceptions=True)


async def test_shutdown_joins_enrichment_before_closing_storage(store: LocalStore) -> None:
    async with store.open() as db:
        client = _client()
        client.db = db
        running, release = asyncio.Event(), asyncio.Event()
        at_cleanup = []
        tasks: list[asyncio.Task[object]] = []

        async def hold(*args: object) -> list[object]:
            task = asyncio.current_task()
            assert task is not None
            tasks.append(task)
            running.set()
            try:
                await release.wait()
            finally:
                at_cleanup.append(
                    client.db is db and await db.execute_fetchall("SELECT 1") == [(1,)]
                )
            return []

        with patch.object(facts_service, "generate_variants_for_fact", side_effect=hold):
            try:
                facts_service._schedule_variant_generation(
                    db, MagicMock(), await _fact(db, GUILD_A, MEMBER)
                )
                await asyncio.wait_for(running.wait(), 5)
                await client.close()
                assert at_cleanup == [True] and tasks[0].cancelled()
            finally:
                release.set()
                await asyncio.gather(*tasks, return_exceptions=True)


async def test_change_during_generation_stops_audit_and_preserves_charge(
    store: LocalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VARIANT_MODEL", GENERATION_MODEL)
    monkeypatch.setenv("VARIANT_AUDIT_MODEL", AUDIT_MODEL)
    settings = load_settings()
    async with store.open() as db:
        fact = await _fact(db, GUILD_A, MEMBER)

        async def generated(*args: object, **kwargs: object) -> list[str]:
            await forget_fact(db, guild_id=GUILD_A, fact_id=fact.id)
            return ["alternate"]

        with (
            patch.object(variants_service, "load_settings", return_value=settings) as config,
            patch.object(variants_service, "_generate_variants", side_effect=generated) as generate,
            patch.object(
                variants_service, "_audit_variants", AsyncMock(return_value=None)
            ) as audit,
        ):
            assert await variants_service.generate_variants_for_fact(db, MagicMock(), fact) == []
            generate.assert_awaited_once()
            audit.assert_not_awaited()
            config.assert_called_once()
            assert await db.execute_fetchall(
                "SELECT count(*) FROM detached_calls WHERE purpose='variant'"
            ) == [(1,)]
            assert not db.in_transaction


async def test_optional_work_never_queues_past_capacity(store: LocalStore) -> None:
    """A full queue must not block commits, instantiate more jobs or delay shutdown."""
    from lyvure.db import fact_work

    async with store.open() as db:
        entered = asyncio.Event()
        stopped = asyncio.Event()

        async def hold() -> None:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        factory = MagicMock(side_effect=hold)
        with patch.object(fact_work, "MAX_JOBS", 1):
            try:
                fact_work.start(db, 1, factory)
                await asyncio.wait_for(entered.wait(), timeout=5)
                for i in range(100):
                    fact_work.start(db, i + 1, factory)
                assert factory.call_count == 1
                assert await _fact(db, GUILD_A, OTHER)
            finally:
                await fact_work.stop(db)
        assert stopped.is_set()
        fact_work.start(db, 2, factory)
        assert factory.call_count == 1


async def test_provider_timeout_ends_enrichment_without_an_audit(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VARIANT_MODEL", GENERATION_MODEL)
    monkeypatch.setenv("VARIANT_AUDIT_MODEL", AUDIT_MODEL)
    async with store.open() as db:
        fact = await _fact(db, GUILD_A, MEMBER)
        never = asyncio.Event()

        async def held(*args: object, **kwargs: object) -> list[str]:
            await never.wait()
            return ["unused"]

        with (
            patch.object(variants_service, "_GENERATION_TIMEOUT_SECONDS", 0),
            patch.object(variants_service, "_generate_variants", side_effect=held) as generation,
            patch.object(variants_service, "_audit_variants") as audit,
        ):
            async with asyncio.timeout(5):
                assert (
                    await variants_service.generate_variants_for_fact(db, MagicMock(), fact) == []
                )
            generation.assert_awaited_once()
            audit.assert_not_awaited()
        assert await db.execute_fetchall("SELECT count(*) FROM variant_calls") == [(1,)]
        assert not db.in_transaction
