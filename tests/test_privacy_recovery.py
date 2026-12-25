"""Restore invariants for the separate deletion log, counters and source cutoffs."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from unittest.mock import patch

import aiosqlite
import pytest

from lyvure.config import CrossGuildBudgetMode, DataPurgeMode, Settings
from lyvure.db.connection import utc_day, utc_iso
from lyvure.db.cross_guild_budget import get_cross_guild_status
from lyvure.db.deletion import MemberDeletionMode
from lyvure.db.encryption import DatabaseOpenError, open_sync
from lyvure.db.guild_departures import clear_departure, mark_departed
from lyvure.db.pending_facts import FactCategory, stage_pending_fact
from lyvure.db.supersession_state import count_supersession_calls_on
from lyvure.db.variant_state import count_variant_calls_on
from lyvure.privacy.ledger import DeletionLedger, DeletionReason
from lyvure.privacy.requests import (
    execute_fact_deletion,
    execute_guild_purge,
    execute_member_deletion,
    reapply_ledger,
)
from lyvure.privacy.sweeper import run_purge_cycle
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.privacy_data import (
    AFTER,
    BEFORE,
    CHANNEL_A,
    EMBEDDING,
    GUILD_A,
    GUILD_B,
    MEMBER,
    OTHER,
    REQUEST,
    add_candidate,
    add_fact,
    populate,
    snapshot,
    snowflake,
)
from tests.test_deletion_ledger import FakePresence


async def remove_member(db: aiosqlite.Connection, ledger: DeletionLedger) -> None:
    await execute_member_deletion(
        db,
        ledger,
        guild_id=GUILD_A,
        user_id=MEMBER,
        mode=MemberDeletionMode.DELETE_FACTS,
        reason=DeletionReason.MEMBER_REQUEST,
        now=REQUEST,
    )


async def test_restore_pair_and_restart_twice(store: LocalStore) -> None:
    """Restore only the old database. A second boot must be a fixed point."""
    async with store.open() as db, store.ledger() as ledger:
        await populate(db)
        await reapply_ledger(db, ledger)
        backup = await store.backup("before.db")
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        await remove_member(db, ledger)
        await execute_guild_purge(
            db,
            ledger,
            guild_id=GUILD_B,
            reason=DeletionReason.ADMIN_REQUEST,
            now=REQUEST,
        )
        expected = await snapshot(db)
    for restart in range(2):
        async with store.open(backup) as db, store.ledger() as ledger:
            removed = await reapply_ledger(db, ledger)
            assert bool(removed.total) is (restart == 0)
            assert await snapshot(db) == expected
            assert not await db.execute_fetchall("PRAGMA foreign_key_check")
            assert await db.execute_fetchall("PRAGMA integrity_check") == [("ok",)]


async def test_main_checkpoint_requires_matching_history(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await populate(db)
        old = await store.backup("old-history.db", ledger=True)
        await remove_member(db, ledger)
        async with store.ledger(old) as stale:
            with pytest.raises(DatabaseOpenError):
                await reapply_ledger(db, stale)
        async with store.ledger(store.directory / "fresh-history.db") as unrelated:
            with pytest.raises(DatabaseOpenError):
                await reapply_ledger(db, unrelated)


@pytest.mark.parametrize("operation", ["absent_row", "modified_row", "damaged_file"])
async def test_invalid_history_stops_startup(store: LocalStore, operation: str) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await remove_member(db, ledger)

    def damage() -> None:
        if operation == "damaged_file":
            store.journal.write_bytes(b"unfinished snapshot")
            return
        conn = open_sync(store.journal, store.key)
        try:
            conn.execute(
                "DELETE FROM deletions"
                if operation == "absent_row"
                else "UPDATE deletions SET user_id = user_id + 1"
            )
            conn.commit()
        finally:
            conn.close()

    await asyncio.to_thread(damage)
    with pytest.raises(DatabaseOpenError):
        async with store.ledger():
            pytest.fail("invalid history accepted")


async def test_deletion_preserves_spent_limits(store: LocalStore) -> None:
    """The billable event survives without a pointer to the deleted knowledge."""
    async with store.open() as db, store.ledger() as ledger:
        day = utc_day(BEFORE)
        await add_candidate(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        fact = await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        await db.execute(
            "INSERT INTO variant_calls (guild_id,fact_id,called_at,call_day) VALUES (?,?,?,?)",
            (GUILD_A, fact, utc_iso(BEFORE), day),
        )
        await db.commit()

        async def spend() -> float:
            return (
                await get_cross_guild_status(
                    db, day=day, budget_usd=1.0, mode=CrossGuildBudgetMode.HARD
                )
            ).total_estimated_usd

        from lyvure.plans.cost_brake import free_daily_spend_usd, guild_month_cost_eur
        from tests.test_plans_cost_brakes import _gate, _settings

        config = _settings()
        gate = _gate(config)
        spent = await spend()
        free = await free_daily_spend_usd(db, gate, now=BEFORE)
        month = await guild_month_cost_eur(db, guild_id=GUILD_A, settings=config, now=BEFORE)
        await asyncio.gather(remove_member(db, ledger), remove_member(db, ledger))
        assert await count_supersession_calls_on(db, guild_id=GUILD_A, day=day) == 1
        assert await count_variant_calls_on(db, guild_id=GUILD_A, day=day) == 1
        assert await spend() == spent > 0
        assert await free_daily_spend_usd(db, gate, now=BEFORE) == free == spent
        assert (
            await guild_month_cost_eur(db, guild_id=GUILD_A, settings=config, now=BEFORE)
            == month
            > 0
        )
        assert await guild_month_cost_eur(db, guild_id=GUILD_A, settings=config, now=AFTER) == 0
        assert not await db.execute_fetchall("SELECT id FROM facts")
        assert not await db.execute_fetchall("SELECT id FROM pending_facts")
        assert not await db.execute_fetchall("PRAGMA foreign_key_check")


async def test_old_source_cannot_return_from_an_inflight_batch(store: LocalStore) -> None:
    """A message can be in flight before a request but staged much later."""
    old, new = snowflake(BEFORE), snowflake(AFTER)
    async with store.open() as db, store.ledger() as ledger:
        await remove_member(db, ledger)
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)

        async def stage(message: int, author: int, guild: int) -> bool:
            return (
                await stage_pending_fact(
                    db,
                    guild_id=guild,
                    channel_id=CHANNEL_A,
                    message_id=message,
                    content="Synthetic observation",
                    source_author_id=author,
                    embedding=EMBEDDING,
                    category=FactCategory.RULE,
                )
                is not None
            )

        assert not await stage(old, MEMBER, GUILD_A)
        assert await stage(new, MEMBER, GUILD_A)
        assert await stage(snowflake(BEFORE), MEMBER, GUILD_B)
        assert await stage(snowflake(BEFORE), OTHER, GUILD_A)


async def test_fact_replay_covers_earlier_pending_stage(store: LocalStore) -> None:
    """The backup may predate confirmation of the subsequently forgotten item."""
    async with store.open() as db, store.ledger() as ledger:
        pending = await add_candidate(db, guild_id=GUILD_A, author=OTHER, when=BEFORE)
        [(source,)] = await db.execute_fetchall("SELECT message_id FROM pending_facts")
        backup = await store.backup("pending.db")
        fact = await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE)
        created = BEFORE + timedelta(minutes=5)
        await db.execute("UPDATE facts SET message_id = ? WHERE id = ?", (source, fact))
        await db.execute(
            "UPDATE pending_facts SET status='confirmed', confirmed_fact_id=? WHERE id=?",
            (fact, pending),
        )
        await db.commit()
        await execute_fact_deletion(
            db,
            ledger,
            guild_id=GUILD_A,
            fact_id=fact,
            fact_created_at=created,
            reason=DeletionReason.MODERATOR_REQUEST,
            now=REQUEST,
        )
    async with store.open(backup) as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)
        assert not await db.execute_fetchall("SELECT id FROM pending_facts")


async def test_return_between_due_snapshot_and_claim_keeps_data(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        from lyvure.db.guild_departures import due_departures

        await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE)
        await mark_departed(db, guild_id=GUILD_A, now=REQUEST - timedelta(days=30), grace_days=30)
        due = await due_departures(db, now=REQUEST)
        await clear_departure(db, guild_id=GUILD_A)
        await mark_departed(db, guild_id=GUILD_A, now=REQUEST, grace_days=30)
        with patch("lyvure.privacy.sweeper.due_departures", return_value=due):
            await run_purge_cycle(
                db,
                ledger,
                FakePresence(),
                now=REQUEST,
                settings=Settings(
                    _env_file=None, discord_token="test", data_purge_mode=DataPurgeMode.DELETE
                ),
            )
        assert await ledger.count() == 0
        assert await db.execute_fetchall("SELECT id FROM facts")
