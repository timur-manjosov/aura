"""Only timestamp a moderator decision once it can write its result."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from lyvure.billing import PlanGate
from lyvure.db.care import Resolution, SuggestionKind, accept_suggestion
from lyvure.db.connection import connection_lock
from lyvure.db.pending_facts import confirm_pending_fact
from lyvure.db.repository import create_fact, supersede_fact, supersede_fact_with_existing_successor
from lyvure.digest.scheduler import send_due_digests
from tests.test_care_db import _suggest
from tests.test_digest_scheduler import CHANNEL_A, GUILD_A, NOW, FakeGateway, add_fact, ready_guild
from tests.test_pending_facts import _stage
from tests.test_plan_boundaries import DBPair, database_pair  # noqa: F401


@pytest.mark.parametrize("decision", ["manual", "confirm", "replace", "link", "care"])
@pytest.mark.parametrize("advance", [timedelta(), datetime.resolution])
async def test_a_queued_decision_belongs_to_the_next_window(
    pair: DBPair, decision: str, advance: timedelta
) -> None:
    db, scheduler = pair
    gateway = FakeGateway()
    await ready_guild(db, gateway, with_content=False)
    before = NOW - timedelta(weeks=8)
    old = await add_fact(db, content="Old rule.", created_at=before)
    current = await add_fact(db, content="Linked rule.", created_at=before)
    staged = await _stage(db, guild_id=GUILD_A, content="Confirmed rule.")
    suggestion = await _suggest(db, SuggestionKind.REPLACE, old, current, guild=GUILD_A)
    started = asyncio.Event()
    clock = NOW

    async def write() -> None:
        started.set()
        match decision:
            case "manual":
                await create_fact(
                    db,
                    guild_id=GUILD_A,
                    channel_id=CHANNEL_A,
                    message_id=11,
                    content="Manual rule.",
                    embedding=b"",
                )
            case "confirm":
                await confirm_pending_fact(
                    db, guild_id=GUILD_A, pending_id=staged.id, resolved_by_id=1
                )
            case "replace":
                await supersede_fact(
                    db,
                    guild_id=GUILD_A,
                    old_fact_id=old,
                    channel_id=CHANNEL_A,
                    message_id=22,
                    content="New rule.",
                    embedding=b"",
                )
            case "care":
                await accept_suggestion(
                    db,
                    guild_id=GUILD_A,
                    suggestion_id=suggestion,
                    resolution=Resolution.RETIRE_OLDER,
                    resolved_by_id=1,
                )
            case "link":
                await supersede_fact_with_existing_successor(
                    db, guild_id=GUILD_A, old_fact_id=old, new_fact_id=current
                )

    gate = PlanGate.unenforced()
    with patch("lyvure.db.connection.utc_now", side_effect=lambda: clock):
        async with connection_lock(db):
            writer = asyncio.create_task(write())
            await started.wait()
            assert await send_due_digests(scheduler, gateway, now=clock, plan_gate=gate) == 0
            clock += advance
        await writer
    assert (
        await send_due_digests(scheduler, gateway, now=NOW + timedelta(days=7), plan_gate=gate) == 1
    )
    assert len(gateway.sent) == 1
    label = {
        "care": "Linked",
        "manual": "Manual",
        "confirm": "Confirmed",
        "replace": "New",
        "link": "Linked",
    }
    assert f"{label[decision]} rule." in str(gateway.sent[0].embed.to_dict())
