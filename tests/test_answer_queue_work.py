"""Bound writer handoffs for the shared direct-answer path on both drivers."""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from lyvure.db.ask_state import AskCallOutcome, acquire_ask_locked, try_acquire_ask_call_slot
from lyvure.db.connection import write_transaction
from lyvure.db.repository import get_linked_fact_ids
from lyvure.plans.calendar import month_window
from tests.offline_storage import LocalStore, local_store  # noqa: F401

_BARRIER_SECONDS = 15
_TIME = datetime(2026, 12, 31, 23, 59, tzinfo=UTC)


@pytest.mark.parametrize("monthly", [None, 1])
async def test_reservation_and_its_receipt_need_one_worker_turn(
    store: LocalStore, monthly: int | None
) -> None:
    """Charge, refuse and report the longest pause within the caller's transaction."""
    window = month_window(_TIME)
    async with store.open() as db:
        for forced, expected in (
            (None, AskCallOutcome.GRANTED),
            (
                None,
                AskCallOutcome.MONTH_CAP_REACHED if monthly else AskCallOutcome.USER_CAP_REACHED,
            ),
            (
                AskCallOutcome.GUILD_CAP_REACHED,
                AskCallOutcome.MONTH_CAP_REACHED if monthly else AskCallOutcome.GUILD_CAP_REACHED,
            ),
        ):
            async with write_transaction(db, immediate=True):
                with patch.object(db, "_execute", wraps=db._execute) as work:
                    attempt = await acquire_ask_locked(
                        db,
                        guild_id=1,
                        user_id=7,
                        guild_cap=2,
                        user_cap=1,
                        now=_TIME,
                        month_cap=monthly,
                        month_days=(window.first_day, window.last_day) if monthly else None,
                        refusal=forced,
                    )
                assert attempt.outcome is expected
                assert (attempt.guild_count, attempt.user_count, attempt.month_count) == (
                    1,
                    1,
                    monthly,
                )
                assert work.await_count == 1


async def test_one_worker_turn_reads_the_two_link_directions(store: LocalStore) -> None:
    async with store.open() as db:
        await db.executemany(
            """INSERT INTO facts(id, guild_id, channel_id, message_id, content, embedding, created_at)
               VALUES(?, 1, 2, 3, 'sample', X'', '2026-01-01T00:00:00Z')""",
            ((i,) for i in (1, 2, 3)),
        )
        await db.executemany(
            "INSERT INTO fact_links VALUES(?, ?, '2026-01-01T00:00:00Z')", [(1, 2), (2, 3)]
        )
        await db.commit()
        with patch.object(db, "_execute", wraps=db._execute) as work:
            result = await get_linked_fact_ids(db, guild_id=1, fact_ids=[2, 2])
        assert result == {2: [1, 3]}
        assert work.await_count == 1


async def test_cancellation_inside_the_receipt_rolls_back_the_guarded_write(
    store: LocalStore,
) -> None:
    """The worker may finish its read while cancellation is already unwinding the caller."""
    pending = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def hold(statement: str) -> None:
        if statement.lstrip().startswith("SELECT") and "FROM ask_calls" in statement:
            loop.call_soon_threadsafe(pending.set)
            release.wait(_BARRIER_SECONDS)

    async with store.open() as db, asyncio.timeout(_BARRIER_SECONDS):
        await db.set_trace_callback(hold)
        claim = asyncio.create_task(
            try_acquire_ask_call_slot(db, guild_id=1, user_id=7, guild_cap=1, user_cap=1, now=_TIME)
        )
        try:
            await pending.wait()
            assert claim.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await claim
        await db.set_trace_callback(lambda _: None)
        assert not db.in_transaction
        receipt = await try_acquire_ask_call_slot(
            db, guild_id=1, user_id=7, guild_cap=1, user_cap=1, now=_TIME
        )
        assert receipt.granted and receipt.guild_count == receipt.user_count == 1
