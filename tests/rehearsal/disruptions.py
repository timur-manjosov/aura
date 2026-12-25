"""Dependency failures with the browser, internal API and active fleet on loopback."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import timedelta
from typing import Any, Final
from unittest.mock import patch

import httpx

from discord_fakes import FakeChannel, _sent
from lyvure.db.ask_state import count_ask_calls_on, count_month_answers
from lyvure.db.connection import connection_lock, utc_day
from lyvure.db.proactive_state import count_escalations_on
from lyvure.operations import Incident
from lyvure.readiness import Readiness
from lyvure_web.billing_sync import run_reconciler
from lyvure_web.context import ServiceContext
from tests.offline_storage import LocalStore
from tests.rehearsal.delivery import Arrival, Deliveries, Mailbox
from tests.rehearsal.fleet import ARREARS, GUILDS, START, Fleet, fleet
from tests.rehearsal.invocation import Invocation
from tests.rehearsal.traffic import ACTIVE, Work, traffic
from tests.test_ops_transport import _fault

_CALLS: Final = 100
_DAY: Final = timedelta(days=1)
_FAULTS: Final = ("http", "server", "disconnect", "sdk", "server")
_FAILED: Final = frozenset({"http", "sdk"})
_START_USER: Final = 7_000_000


async def _reconcile(ctx: ServiceContext, expected: bool, times: int) -> None:
    """Let the real loop report each observation, then cancel before the next iteration."""
    results: list[bool] = []
    observed = asyncio.Event()

    def record(ok: bool) -> None:
        ctx.health.reconciled(ok)
        results.append(ok)
        if len(results) == times:
            observed.set()

    async with asyncio.TaskGroup() as group:
        worker = group.create_task(
            run_reconciler(
                stripe=ctx.stripe,
                bot=ctx.bot_billing,
                live_mode=False,
                interval_seconds=0,
                first_delay_seconds=0,
                observed=record,
            )
        )
        await observed.wait()
        worker.cancel()
    assert results == [expected] * times


async def _stripe_outage(run: Fleet, ctx: ServiceContext) -> None:
    """Return a retryable receipt until the sync can commit. Retries converge."""
    stripe = run.web.stripe
    sub = next(iter(run.subscriptions.values()))
    event = stripe.subscription_event("customer.subscription.updated", sub.id)
    body, signature = stripe.signed(event)
    browser = run.web.browsers[0]
    with patch.object(ctx.stripe._http, "request", side_effect=httpx.ReadTimeout("local")):
        response = await browser.post(
            "/api/stripe/webhook", content=body, headers={"Stripe-Signature": signature}
        )
        assert response.status_code == 503
        await _reconcile(ctx, False, _CALLS)
        assert ctx.health._sync.open and ctx.health._sync.suppressed == _CALLS - 1
        assert (await browser.get("/api/health?ready=1")).status_code == 503
    assert await run.web.deliver(event) == "applied"
    assert await run.web.deliver(event) == "duplicate"
    await _reconcile(ctx, True, 1)
    assert not ctx.health._sync.open


async def probe_recovery(store: LocalStore) -> None:
    """Readiness goes through the real loopback endpoint. Liveness stays independent."""
    polls = 0

    async def ready() -> bool:
        nonlocal polls
        polls += 1
        return await status.check()

    async with fleet(store, ready=ready) as run:
        await run.configure()
        browser = run.web.browsers[0]
        ctx: ServiceContext = run.web.app.state.context
        clock = 0.0
        ctx.health.monotonic = lambda: clock
        workers = True

        async def check(up: bool, *, burst: int = 1, offline: bool = False) -> None:
            nonlocal clock
            # Start each wave with a full global bucket, all from one source.
            clock += ctx.health.ttl + 1
            run.now.instant += timedelta(minutes=1)
            base = polls
            responses = await asyncio.gather(
                *(browser.get("/api/health?ready=1") for _ in range(burst))
            )
            expected = 200 if up else 503
            allowed = min(burst, ctx.settings.rate_limit_global_burst)
            assert sum(r.status_code == expected for r in responses) == allowed
            for response in responses:
                if response.status_code == 429:
                    assert int(response.headers["Retry-After"]) > 0
                    continue
                assert response.status_code == expected
                assert response.json() == {"status": "ok" if up else "unavailable"}
                assert response.headers["Cache-Control"] == "no-store"
            run.now.instant += timedelta(minutes=1)
            assert (await browser.get("/api/health")).json() == {"status": "ok"}
            assert polls - base == int(not offline)

        with traffic(run) as work:
            client = work.client
            status = Readiness(
                run.db,
                run.ledger,
                gateway=lambda: client.gateway_online,
                workers=lambda: workers,
                ttl=0,
                alarms=client.alarms,
            )
            try:
                await client.on_resumed()
                await check(True)
                for _ in range(_CALLS):
                    await client.on_disconnect()
                alarm = client.alarms._seen[Incident.GATEWAY]
                assert alarm.open and alarm.suppressed == _CALLS - 1
                await check(False, burst=_CALLS)
                await client.on_resumed()
                assert not alarm.open
                await check(True)
                workers = False
                await check(False)
                workers = True
                async with connection_lock(run.db):
                    await check(False)
                await check(True)
                with patch.object(
                    ctx.bot_billing._http, "post", side_effect=httpx.ReadTimeout("local")
                ) as attempts:
                    await check(False, burst=_CALLS, offline=True)
                    assert attempts.await_count == 1
                await check(True, burst=_CALLS)
                await _stripe_outage(run, ctx)
                await check(True)
            finally:
                await status.close()


async def _one_day(work: Work, day: int, kind: str) -> None:
    """A definite refusal can retry a digest. An ambiguous handoff stays spent."""
    run = work.run
    run.now.instant = START + day * _DAY
    work.day = day
    await asyncio.gather(*(work.bulletin(g) for g in GUILDS))
    delivery = Deliveries(run, work.client, day)
    attempted: Counter[int] = Counter()
    arrivals = [
        Arrival(_START_USER + g.id + day * len(GUILDS), delivery.boxes[g.welcome].guild, run.now())
        for g in GUILDS
    ]

    async def fail(box: Mailbox, **_: Any) -> None:
        attempted[box.id] += 1
        raise _fault(kind)

    direct: Counter[int] = Counter()
    public: Counter[int] = Counter()

    async def reject(
        target: Invocation | FakeChannel, content: str | None = None, **kwargs: object
    ) -> None:
        g, stage = ACTIVE.get()
        assert target.guild is not None and target.guild.id == g.id
        assert (stage == "ask") is isinstance(target, Invocation)
        g.assert_local(_sent(kwargs, content).visible_text())
        attempts = direct if stage == "ask" else public
        attempts[g.id] += 1
        raise _fault(kind)

    async def join_all() -> None:
        await asyncio.gather(*(work.client.on_member_join(m) for m in arrivals))  # type: ignore[arg-type]

    with (
        patch.object(Mailbox, "send", fail),
        patch.object(FakeChannel, "send", reject),
        patch.object(Invocation, "send", reject),
    ):
        async with asyncio.TaskGroup() as wave:
            wave.create_task(join_all())
            tick = wave.create_task(delivery.tick())
            for g in GUILDS:
                wave.create_task(work.invoke(g, requester=_START_USER + g.id))
                wave.create_task(work.dispatch(g))
        assert not tick.result()
    await join_all()
    await delivery.tick()
    assert await delivery.tick() == 0
    for g in GUILDS:
        # The short subscription receives no renewal during this outage.
        expired = g.index == ARREARS and run.now() >= START + _DAY + run.gate.policy.renewal_grace
        paid = g.cohort != "free" and not expired
        assert direct[g.id] == 1 and public[g.id] == int(paid)
        # Keep the actual model spend. Only a confirmed proactive post
        # counts towards the shared allowance after settlement.
        today = utc_day(run.now())
        assert await count_ask_calls_on(run.db, guild_id=g.id, day=today) == 1
        assert await count_escalations_on(run.db, guild_id=g.id, day=today) == int(paid)
        assert (
            await count_month_answers(run.db, guild_id=g.id, first_day=today, last_day=today) == 1
        )
        assert attempted[g.welcome] == 1 and not delivery.boxes[g.welcome].sent
        assert attempted[g.digest] == int(paid), (
            day,
            kind,
            g.index,
            attempted[g.digest],
            delivery.boxes[g.digest].sent,
            run.gate.plan_for(g.id).tier,
        )
        assert delivery.boxes[g.digest].sent == int(paid and kind in _FAILED)
    run.counts["direct_outages"] += direct.total()
    run.counts["proactive_outages"] += public.total()
    assert not run.db.in_transaction


async def delivery_outages(run: Fleet) -> None:
    """Overlap an entire worker pool with a new arrival on each server."""
    with traffic(run) as work:
        await asyncio.gather(*(work.seed(g) for g in GUILDS))
        for day, kind in enumerate(_FAULTS, 2):
            await _one_day(work, day, kind)
        rows = await run.db.execute_fetchall(
            "SELECT delivery_state,count(*) FROM onboarding_sends GROUP BY delivery_state"
        )
        expected = Counter(
            "failed" if fault in _FAILED else "unconfirmed" for fault in _FAULTS for _ in GUILDS
        )
        assert {state: n for state, n in rows} == expected
        day = 2 + len(_FAULTS)
        run.now.instant = START + day * _DAY
        fresh = Deliveries(run, work.client, day)
        await asyncio.gather(*(work.ask(g) for g in GUILDS), *(work.proactive(g) for g in GUILDS))
        assert run.counts["ask"] == len(GUILDS)
        assert run.counts["proactive"] and run.counts["free_silent"]
        for g in GUILDS:
            box = fresh.boxes[g.welcome]
            member = Arrival(g.id, box.guild, run.now())
            await work.client.on_member_join(member)  # type: ignore[arg-type]
            assert box.sent == 1
        assert not work.client.active
