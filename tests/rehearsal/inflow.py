"""An open-loop stream on an unrestricted local writer, separate from the admission barrier."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Final

from fastembed import TextEmbedding

from lyvure.db.proactive_channel_config import set_channel_enabled
from lyvure.main import MAX_PENDING_MESSAGES
from lyvure.operations import Incident
from lyvure.plans.capture import held_queue_bound
from lyvure.plans.limits import Capability
from lyvure.proactive.question_detector import QuestionDetector
from tests.rehearsal.fleet import GUILDS, Fleet
from tests.rehearsal.metrics import Distribution, Watch
from tests.rehearsal.pressure import reconcile
from tests.rehearsal.traffic import room_text, traffic

_RATES: Final = (100, 200, 400, 800, 100)
_SECONDS: Final = 8
_MAX_SECONDS: Final = 240


@dataclass
class _Step:
    rate: int
    offered: int
    accepted: int = 0
    peak: int = 0
    served: int = 0
    arrived: Distribution = field(default_factory=Distribution)
    completed: Distribution = field(default_factory=Distribution)

    def report(self) -> dict[str, object]:
        return {
            "rate": self.rate,
            "offered": self.offered,
            "accepted": self.accepted,
            "peak": self.peak,
            "served_in_period": self.served,
            "admission_lag_ms": self.arrived.report(),
            "scheduled_to_done_ms": self.completed.report(),
        }


async def inflow(
    run: Fleet,
    *,
    rates: Sequence[int] = _RATES,
    seconds: int = _SECONDS,
    classifiers: tuple[TextEmbedding, QuestionDetector, QuestionDetector] | None = None,
) -> dict[str, object]:
    """Offer a fixed sequence without waiting for any earlier completion.

    Notes
    -----
    Only a single timer is pending. Every deadline is relative to the
    original start so a slow server cannot lower the offered rate. Include
    generator delay in the measurements. Counts and accounting are the
    contract. No assertion depends on when a particular rate saturates.
    """
    steps = [_Step(rate, rate * seconds) for rate in rates]
    offered = sum(step.offered for step in steps)
    await run.advance(0)
    for g in GUILDS:
        assert offered + 1 <= len(GUILDS) * held_queue_bound(
            run.gate.safe_limits_for(g.id),
            batch_messages=run.settings.extraction_batch_max_messages,
            days=run.settings.plan_held_queue_days,
        )
    receipts: dict[int, list[int]] = defaultdict(list)
    watch = Watch()
    loop = asyncio.get_running_loop()
    with traffic(run) as work:
        client = work.client
        sources = [work.message(g, capture=True) for g in GUILDS]

        if classifiers is not None:
            client.embedding_model, client.question_detector, client.fact_worthiness_detector = (
                classifiers
            )
            for g in GUILDS:
                await set_channel_enabled(
                    run.db, guild_id=g.id, channel_id=g.capture, updated_by_id=g.admin, enabled=True
                )
            sources = [
                replace(source, content=room_text(g))
                for source, g in zip(sources, GUILDS, strict=True)
            ]

        async def submit(step: _Step, seq: int, due: float) -> None:
            step.arrived.add(loop.time() - due)
            source = sources[seq % len(sources)]
            identity = sources[0].id + seq
            level = len(client._dispatches)
            admitted = level < MAX_PENDING_MESSAGES
            if admitted:
                receipts[source.channel.id].append(identity)
                step.accepted += 1
            step.peak = max(step.peak, level + int(admitted))
            await client.on_message(replace(source, id=identity))  # type: ignore[arg-type]
            if admitted:
                now = loop.time()
                step.completed.add(now - due)
                # Throughput in each real period includes work submitted
                # earlier. The recovery probe is outside the measurement.
                period = int((now - origin) / seconds)
                if seq < offered and period < len(steps):
                    steps[period].served += 1

        with watch.track():
            origin = loop.time()
            seq = 0
            async with asyncio.timeout(_MAX_SECONDS), asyncio.TaskGroup() as wave:
                for number, step in enumerate(steps):
                    for i in range(step.offered):
                        due = origin + number * seconds + i / step.rate
                        event = asyncio.Event()
                        timer = loop.call_at(due, event.set)
                        try:
                            await event.wait()
                        finally:
                            timer.cancel()
                        wave.create_task(submit(step, seq, due))
                        seq += 1
            drain = max(0.0, loop.time() - origin - seconds * len(steps))
        accepted = sum(step.accepted for step in steps)
        assert offered == seq and not client._dispatches
        assert all(step.arrived.bins.total() == step.offered for step in steps)
        assert all(step.completed.bins.total() == step.accepted for step in steps)
        recovery = _Step(1, 1)
        await submit(recovery, seq, loop.time())
        assert recovery.accepted == 1
        incident = client.alarms._seen.get(Incident.DISPATCH)
        assert (incident is not None) == (accepted < offered)
        assert incident is None or not incident.open
        await reconcile(work, receipts, cold=True)
        assert not any(source.channel.sent for source in sources)
        return {
            "eligible_for_classification": sum(
                len(receipts[g.capture])
                for g in GUILDS
                if classifiers is not None and run.gate.allows(g.id, Capability.PROACTIVE)
            ),
            "offered": offered,
            "accepted": accepted,
            "dropped": offered - accepted,
            "recovery": recovery.accepted,
            "drain_seconds": round(drain, 3),
            "drained": accepted - sum(step.served for step in steps),
            "step_seconds": seconds,
            "steps": [step.report() for step in steps],
            **watch.report(),
        }
