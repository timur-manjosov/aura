"""Kill an offline service during real capture, delivery and a separate open transaction."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any, Final
from unittest.mock import patch

import discord

from lyvure.billing import PlanTier
from lyvure.db.connection import utc_day, write_transaction
from lyvure.db.extraction_queue import QueuedMessage, count_queued
from lyvure.db.extraction_state import count_extraction_calls_on
from lyvure.digest import scheduler
from lyvure.extraction.pipeline import _flush_channel
from lyvure.extraction.sources import ColdReads
from lyvure.privacy.requests import reapply_ledger
from tests.offline_storage import LocalStore
from tests.rehearsal.delivery import Arrival, Deliveries, Mailbox
from tests.rehearsal.fleet import GUILDS, START, Community, Fleet, fleet
from tests.rehearsal.traffic import ACTIVE, Work, traffic

_MOMENT: Final = START + timedelta(days=2)
_USER_OFFSET: Final = 900_000
_IN_FLIGHT: Final = 2 * len(GUILDS) + scheduler._MAX_WORKERS
_HANG_GUARD: Final = 45


async def _welcome(delivery: Deliveries, g: Community) -> None:
    box = delivery.boxes[g.welcome]
    member = Arrival(g.id + _USER_OFFSET, box.guild, _MOMENT)
    await delivery.client.on_member_join(member)  # type: ignore[arg-type]


async def hold_fleet(store: LocalStore) -> None:
    """Acknowledge the parent only after all durable and uncertain cuts exist.

    Notes
    -----
    At the signal, the writer owns one uncommitted transaction, each guild
    has a paid batch in flight, and the gateways have received every welcome
    plus one digest per scheduler worker. No simulated clock drives shutdown.
    """
    hold = asyncio.Event()
    ready = asyncio.Barrier(_IN_FLIGHT + 1)
    original = Mailbox.send

    async def accept(box: Mailbox, **kwargs: Any) -> None:
        await original(box, **kwargs)
        await ready.wait()
        await hold.wait()

    async def pending(*_: object, **__: object) -> None:
        await ready.wait()
        await hold.wait()

    async with fleet(store) as run:
        await run.configure()
        run.now.instant = _MOMENT
        with (
            traffic(run) as work,
            patch.object(Mailbox, "send", accept),
            patch("lyvure.extraction.pipeline.distill_facts", new=pending),
        ):
            await asyncio.gather(*(work.seed(g) for g in GUILDS))
            delivery = Deliveries(run, work.client, 0)
            async with asyncio.TaskGroup() as work_in_flight:
                work_in_flight.create_task(delivery.tick())
                for g in GUILDS:
                    work_in_flight.create_task(_welcome(delivery, g))
                    work_in_flight.create_task(work.capture(g))
                async with asyncio.timeout(_HANG_GUARD):
                    await ready.wait()
                assert sum(box.sent for box in delivery.boxes.values()) == (
                    len(GUILDS) + scheduler._MAX_WORKERS
                )
                assert await count_queued(run.db) == len(GUILDS)
                async with write_transaction(run.db, immediate=True):
                    await run.db.execute("DELETE FROM extraction_queue")
                    await run.db.execute("DELETE FROM onboarding_sends")
                    await run.db.execute("DELETE FROM digest_runs")
                    print("ARMED", flush=True)
                    await hold.wait()


async def _recover_batch(work: Work, g: Community) -> None:
    """Revalidate the original coordinates and reconstruct only from a new source read."""
    run = work.run
    day = utc_day(run.now())
    assert await count_extraction_calls_on(run.db, guild_id=g.id, day=day) == 1
    message = work.message(g, capture=True)
    message.edited_at = None  # type: ignore[attr-defined]
    calls = 0

    async def fetch(row: QueuedMessage) -> discord.Message:
        nonlocal calls
        calls += 1
        assert not row.content and not row.channel_name
        assert (row.guild_id, row.channel_id, row.message_id) == (g.id, g.capture, message.id)
        return message  # type: ignore[return-value]

    ACTIVE.set((g, "capture"))
    assert await _flush_channel(
        run.db,
        work.vectors,
        channel_id=g.capture,
        settings=run.settings,
        now=run.now(),
        plan_gate=run.gate,
        load_source=ColdReads(run.db, fetch),
    )
    assert calls == 1
    assert await count_extraction_calls_on(run.db, guild_id=g.id, day=day) == 2


async def _resume(run: Fleet) -> None:
    assert run.now() == _MOMENT and run.gate.enforced
    for g in GUILDS:
        expected = PlanTier.PRO if g.cohort == "trial" else PlanTier(g.cohort)
        assert run.gate.plan_for(g.id).tier is expected
    [(integrity,)] = await run.db.execute_fetchall("PRAGMA integrity_check")
    assert integrity == "ok"
    assert not await run.db.execute_fetchall("PRAGMA foreign_key_check")
    assert await count_queued(run.db) == len(GUILDS)
    uncertain = {
        row[0]
        for row in await run.db.execute_fetchall(
            "SELECT guild_id FROM digest_runs WHERE delivery_pending=1"
        )
    }
    assert len(uncertain) == scheduler._MAX_WORKERS
    receipts = await run.db.execute_fetchall(
        "SELECT guild_id FROM onboarding_sends WHERE delivery_state='unconfirmed'"
    )
    assert sorted(row[0] for row in receipts) == [g.id for g in GUILDS]
    with traffic(run) as work:
        delivery = Deliveries(run, work.client, 0)
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(delivery.tick())
            for g in GUILDS:
                tasks.create_task(_welcome(delivery, g))
                tasks.create_task(_recover_batch(work, g))
        assert not await count_queued(run.db)
        assert not await delivery.tick()
        for g in GUILDS:
            assert not delivery.boxes[g.welcome].sent
            assert delivery.boxes[g.digest].sent == int(
                g.cohort != "free" and g.id not in uncertain
            )
        assert run.counts["test/capture"] == len(GUILDS)


async def verify_restart(store: LocalStore) -> None:
    """An uncertain outbound attempt stays spent. A cold batch can resume once."""
    async with fleet(store, start=_MOMENT) as run:
        await _resume(run)
    async with store.open() as db, store.ledger() as ledger:
        assert (await reapply_ledger(db, ledger)).total == 0
        assert not await count_queued(db)
        assert not await db.execute_fetchall("PRAGMA foreign_key_check")
        [(pending,)] = await db.execute_fetchall("SELECT count(*) FROM pending_facts")
        assert pending == len(GUILDS)
