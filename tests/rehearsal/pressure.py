"""Drive the actual gateway and the shared writer through the admission boundary."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import Final

from lyvure.db.ask_state import count_ask_calls_on, count_month_answers
from lyvure.db.connection import connection_lock
from lyvure.db.extraction_queue import clear_batch, count_queued, read_batch
from lyvure.db.proactive_channel_config import set_channel_enabled
from lyvure.db.proactive_state import count_escalations_on
from lyvure.db.volatile import MAX_WINDOW_ROWS
from lyvure.main import MAX_PENDING_MESSAGES
from lyvure.onboarding import listener
from lyvure.operations import Incident, alarms_for
from lyvure.plans.limits import Capability
from tests.rehearsal.delivery import Arrival, Deliveries
from tests.rehearsal.fleet import CANCEL, GUILDS, RECOVER_DAY, Community, Fleet
from tests.rehearsal.metrics import Distribution, Watch
from tests.rehearsal.traffic import ACTIVE, Work, traffic

_STEPS: Final = (1, 8, 32, 128, 512, MAX_PENDING_MESSAGES, 2 * MAX_PENDING_MESSAGES, 1)
_TIMEOUT: Final = 180
_MEMBER_START: Final = 50_000_000
_EXTRA_CHANNEL: Final = 60_000_000
_IN_FLIGHT_PER_GUILD: Final = 16
_AFTER_LIMIT: Final = 2


async def _blocked_wave(
    run: Fleet, offer: Callable[[int], Awaitable[None]], size: int, read_level: Callable[[], int]
) -> int:
    """Hold only admission to SQL until all handlers have reached their first suspension.

    Notes
    -----
    An arriving handler sets the event and immediately enters its real
    gateway callback. The observer can run only when that callback has
    yielded or returned. No wall-clock delay determines the order.
    """
    begun = 0
    ready = asyncio.Event()

    async def dispatch(i: int) -> None:
        nonlocal begun
        begun += 1
        if begun == size:
            ready.set()
        await offer(i)

    async with asyncio.timeout(_TIMEOUT), asyncio.TaskGroup() as wave:
        async with connection_lock(run.db):
            for i in range(size):
                wave.create_task(dispatch(i))
            await ready.wait()
            admitted = read_level()
    return admitted


async def reconcile(work: Work, by_channel: dict[int, list[int]], *, cold: bool) -> None:
    """Check all admitted IDs before clearing a synthetic wave.

    Notes
    -----
    A longer stream can outlive the volatile text window. Every reference
    must remain readable and owned. The separate cold test recovers text.
    """
    client, run = work.client, work.run
    accepted = sum(map(len, by_channel.values()))
    assert not client.active and not client._dispatches
    assert await count_queued(run.db) == accepted
    async with connection_lock(run.db):
        [(kept,)] = await run.db.execute_fetchall("SELECT count(*) FROM volatile_sources")
        assert kept == min(accepted, MAX_WINDOW_ROWS)
        assert not await run.db.execute_fetchall(
            "SELECT 1 FROM extraction_queue WHERE content<>'' OR channel_name<>'' LIMIT 1"
        )
    for g in GUILDS:
        expected = by_channel.get(g.capture, [])
        batch = await read_batch(run.db, channel_id=g.capture, limit=1 + len(expected))
        assert [row.message_id for row in batch] == sorted(expected)
        for row in batch:
            assert row.guild_id == g.id
            if row.content or not cold:
                g.assert_local(row.content)
        assert await clear_batch(run.db, channel_id=g.capture, message_ids=expected) == len(
            expected
        )
    assert not await count_queued(run.db)


async def _messages(work: Work, offered: int, serial: int) -> dict[str, float | int]:
    """Drain only after validating ownership of every admitted reference and payload."""
    run = work.run
    client = work.client
    messages = [work.message(g, capture=True) for g in GUILDS]
    by_channel: dict[int, list[int]] = defaultdict(list)
    accepted = min(MAX_PENDING_MESSAGES, offered)

    async def offer(i: int) -> None:
        message = messages[i % len(messages)]
        message_id = message.id + serial + i
        if len(client._dispatches) < MAX_PENDING_MESSAGES:
            by_channel[message.channel.id].append(message_id)
        await client.on_message(replace(message, id=message_id))  # type: ignore[arg-type]

    def blocked() -> int:
        if offered > accepted:
            alarm = client.alarms._seen[Incident.DISPATCH]
            assert alarm.open and alarm.suppressed == offered - accepted - 1
        return len(client._dispatches)

    start = time.monotonic()
    size = await _blocked_wave(run, offer, offered, blocked)
    duration = time.monotonic() - start
    assert size == accepted == sum(map(len, by_channel.values()))
    await reconcile(work, by_channel, cold=False)
    return {
        "offered": offered,
        "accepted": accepted,
        "shed": offered - accepted,
        "seconds": round(duration, 4),
        "messages_per_second": round(accepted / duration, 2),
    }


async def _joins(work: Work, *, single: bool) -> dict[str, int]:
    """Measure live tickets before any can retire, then check every daily cap."""
    run = work.run
    delivery = Deliveries(run, work.client, 0)
    guilds = GUILDS[:1] if single else GUILDS
    cap = listener._MAX_GUILD_JOINS if single else listener._MAX_JOINS
    count = 2 * cap

    async def offer(i: int) -> None:
        g = guilds[i % len(guilds)]
        member = Arrival(_MEMBER_START + i, delivery.boxes[g.welcome].guild, run.now())
        await work.client.on_member_join(member)  # type: ignore[arg-type]

    level = await _blocked_wave(run, offer, count, lambda: listener._ACTIVE_JOINS.get(run.db, 0))
    assert level == cap
    assert run.db not in listener._ACTIVE_JOINS
    assert not any(key[0] is run.db for key in listener._WAVES)
    assert not work.client.active
    for g in guilds:
        assert delivery.boxes[g.welcome].sent == run.settings.onboarding_daily_cap
    incident = alarms_for(run.db)._seen[Incident.WELCOME]
    assert not incident.open
    return {
        "offered": count,
        "accepted": level,
        "shed": count - level,
        "welcomed": len(guilds) * run.settings.onboarding_daily_cap,
    }


async def ramp(run: Fleet) -> dict[str, object]:
    """Check saturation and recovery on the same connection, with no reset of admission state."""
    watch = Watch()
    steps = []
    with traffic(run) as work:
        await run.advance(0)
        await asyncio.gather(*(work.seed(g) for g in GUILDS))
        with watch.track():
            for n, size in enumerate(_STEPS, 1):
                step = await _messages(work, size, n * max(_STEPS))
                steps.append(step)
                if step["shed"]:
                    assert not work.client.alarms._seen[Incident.DISPATCH].open
            assert not work.client.alarms._seen[Incident.DISPATCH].open
            single = await _joins(work, single=True)
            await run.advance(1)
            total = await _joins(work, single=False)
    return {"messages": steps, "single": single, "fleet": total, **watch.report()}


async def _proactive_wave(
    work: Work, guilds: Sequence[Community], day: str
) -> dict[Community, int]:
    """Fill the independent proactive cap after every direct allowance is spent.

    Notes
    -----
    A channel appears only once so the cooldown cannot impersonate the
    daily limit. The month is shared. Only a real handoff increases it.
    """
    run = work.run
    cap = run.settings.proactive_daily_cap
    offers = cap + _AFTER_LIMIT
    posted: dict[Community, int] = dict.fromkeys(guilds, 0)
    assert offers * len(guilds) < MAX_PENDING_MESSAGES

    async def dispatch(g: Community, offset: int) -> None:
        message = work.message(g, capture=False)
        chat = message.guild.add_channel(_EXTRA_CHANNEL + g.index * offers + offset, "voice-chat")
        ACTIVE.set((g, "proactive"))
        await work.client.on_message(
            replace(message, id=message.id + offset, channel=chat)  # type: ignore[arg-type]
        )
        if chat.sent:
            (post,) = chat.sent
            visible = post.visible_text()
            g.assert_local(visible)
            assert f"/{g.id}/{g.capture}/" in visible
            posted[g] += 1

    for g in guilds:
        for i in range(offers):
            await set_channel_enabled(
                run.db,
                guild_id=g.id,
                channel_id=_EXTRA_CHANNEL + g.index * offers + i,
                enabled=True,
                updated_by_id=g.admin,
            )
    async with asyncio.timeout(_TIMEOUT), asyncio.TaskGroup() as wave:
        for i in range(offers):
            for g in guilds:
                wave.create_task(dispatch(g, i))
    for g in guilds:
        escalations = await count_escalations_on(run.db, guild_id=g.id, day=day)
        assert (
            escalations == posted[g] == (cap if run.gate.allows(g.id, Capability.PROACTIVE) else 0)
        )
        direct = await count_ask_calls_on(run.db, guild_id=g.id, day=day)
        combined = await count_month_answers(run.db, guild_id=g.id, first_day=day, last_day=day)
        assert combined == direct + posted[g]
    return posted


async def fill_direct(work: Work, g: Community, latency: Distribution) -> tuple[int, int]:
    """Issue a daily allowance plus two requests, with bounded parallelism.

    Notes
    -----
    Use a different member for each request. This checks the guild
    boundary independently of the member cooldown. Report private
    fallbacks separately from answers so they cannot mask shortfalls.
    """
    cap = work.run.gate.safe_limits_for(g.id).daily_answers
    offered = cap + _AFTER_LIMIT
    private = 0

    async def hit(seq: int) -> None:
        nonlocal private
        start = time.monotonic()
        member = _MEMBER_START + len(GUILDS) * seq + g.index
        if await work.request(g, requester=member):
            private += 1
        latency.add(time.monotonic() - start)

    for offset in range(0, offered, _IN_FLIGHT_PER_GUILD):
        async with asyncio.timeout(_TIMEOUT), asyncio.TaskGroup() as wave:
            for seq in range(offset, min(offered, offset + _IN_FLIGHT_PER_GUILD)):
                wave.create_task(hit(seq))
    assert private >= _AFTER_LIMIT, (g.index, work.day, private)
    return offered - private, private


async def busy_day(run: Fleet, guilds: Sequence[Community] = GUILDS) -> dict[str, object]:
    """Cross every daily plan boundary with simultaneous independent askers.

    Notes
    -----
    A member asks once so a command cooldown cannot mask a guild refusal.
    Each paid answer needs one synthesis and one check, but just one slot.
    Keep the number of tasks bounded regardless of the total allowance.
    """
    latency = Distribution()
    watch = Watch()
    async with asyncio.TaskGroup() as starts:
        for g in guilds:
            starts.create_task(run.check_dashboard(g))
    await run.advance(0)
    day = run.now().date().isoformat()
    caps = {g: run.gate.safe_limits_for(g.id).daily_answers for g in guilds}
    private: dict[Community, int] = dict.fromkeys(guilds, 0)
    with traffic(run) as work:
        await asyncio.gather(*(work.seed(g) for g in guilds))

        async def issue(g: Community) -> None:
            paid, private[g] = await fill_direct(work, g, latency)
            assert paid == caps[g]

        with watch.track():
            async with asyncio.TaskGroup() as wave:
                for g in guilds:
                    wave.create_task(issue(g))
            for g, cap in caps.items():
                direct = await count_ask_calls_on(run.db, guild_id=g.id, day=day)
                total = await count_month_answers(
                    run.db, guild_id=g.id, first_day=day, last_day=day
                )
                assert direct == total == cap, (g.index, cap, direct, total)
                assert private[g] == _AFTER_LIMIT
            allowed = sum(caps.values())
            assert run.counts["ask"] == allowed + sum(private.values())
            assert run.counts["test/synthesis"] == run.counts["other/check"] == allowed
            posted = await _proactive_wave(work, guilds, day)
            used = allowed + sum(posted.values())
            assert run.counts["test/synthesis"] == run.counts["other/check"] == used
            await run.advance(1)
            # The cancelled server spent more than its new monthly allowance
            # while Pro. UTC midnight restores daily room, never monthly room.
            declined = await asyncio.gather(
                *(work.request(g, requester=_MEMBER_START + g.index) for g in guilds)
            )
            refused = [g for g, limited in zip(guilds, declined, strict=True) if limited]
            assert refused == [g for g in guilds if g.index == CANCEL], [g.index for g in refused]
            renewed = len(guilds) - len(refused)
            assert run.counts["test/synthesis"] == run.counts["other/check"] == used + renewed
            for g in guilds:
                usage = await count_ask_calls_on(
                    run.db, guild_id=g.id, day=run.now().date().isoformat()
                )
                assert usage == int(g not in refused)
                assert (caps[g] + posted[g] >= run.gate.safe_limits_for(g.id).monthly_answers) == (
                    g in refused
                )
            if refused:
                await run.advance(RECOVER_DAY)
                for g in refused:
                    await work.ask(g)
                    assert (
                        await count_month_answers(
                            run.db,
                            guild_id=g.id,
                            first_day=day,
                            last_day=run.now().date().isoformat(),
                        )
                        == caps[g] + posted[g] + 1
                    )
            assert run.counts["test/synthesis"] == run.counts["other/check"] == used + len(guilds)
    return {
        "paid": allowed,
        "posts": sum(posted.values()),
        "private": sum(private.values()),
        "next_day": renewed,
        "monthly": len(guilds) - renewed,
        "recovered": len(refused),
        "request_ms": latency.report(),
        **watch.report(),
    }
