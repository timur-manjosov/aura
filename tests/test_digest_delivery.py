"""End-to-end boundaries for the digest handoff on both storage engines."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import aiosqlite
import discord
import pytest

from lyvure.billing import PlanGate
from lyvure.db.connection import utc_iso
from lyvure.db.digest_state import due_cutoff, get_digest_runs, last_covered_until
from lyvure.db.repository import init_schema
from lyvure.digest.builder import build_digest
from lyvure.digest.intervals import DigestInterval
from lyvure.digest.scheduler import send_due_digests
from tests.test_digest_builder import supersede
from tests.test_digest_scheduler import (
    CHANNEL_A,
    CHANNEL_B,
    GUILD_A,
    GUILD_B,
    NOW,
    FakeGateway,
    add_fact,
    configure,
    ready_guild,
)
from tests.test_digest_state import _claim
from tests.test_plan_boundaries import DBPair, database_pair  # noqa: F401

DAY = timedelta(days=1)
STEP = datetime.resolution


@pytest.mark.parametrize("interval", list(DigestInterval))
@pytest.mark.parametrize(
    "instant",
    [
        datetime(2026, 3, 29, 1, 1, tzinfo=UTC),
        datetime(2026, 10, 25, 0, 30, tzinfo=UTC),
        datetime(2026, 10, 25, 1, 30, tzinfo=UTC),
        datetime(2028, 3, 1, tzinfo=UTC),
    ],
)
def test_elapsed_duration_survives_dst_leap_day_and_month_end(
    interval: DigestInterval, instant: datetime
) -> None:
    local = instant.astimezone(ZoneInfo("Europe/Berlin"))
    assert due_cutoff(local, interval) == utc_iso(instant - timedelta(seconds=interval))


async def _tick(db: aiosqlite.Connection, gateway: FakeGateway, when: datetime = NOW) -> int:
    return await send_due_digests(db, gateway, now=when, plan_gate=PlanGate.unenforced())


async def _outcomes(db: aiosqlite.Connection) -> list[str]:
    return [run.outcome.value for run in await get_digest_runs(db, guild_id=GUILD_A, limit=10)]


async def test_adjacent_windows_share_one_instant_but_no_items(pair: DBPair) -> None:
    first, next_process = pair
    gw = FakeGateway()
    await ready_guild(
        first, gw, interval=int(DigestInterval.DAILY), enabled_since=NOW - DAY, with_content=False
    )
    for index, instant in enumerate((NOW - DAY, NOW - DAY + STEP, NOW, NOW + STEP, NOW + DAY)):
        await add_fact(first, content=f"Boundary {index}.", created_at=instant)
    assert await _tick(first, gw, NOW - STEP) == 0
    assert await _tick(first, gw) == 1
    assert await _tick(next_process, gw, NOW + DAY - STEP) == 0
    assert await _tick(next_process, gw, NOW + DAY) == 1
    assert [
        run.new_fact_count for run in await get_digest_runs(first, guild_id=GUILD_A, limit=5)
    ] == [2, 2]
    for post, expected in zip(gw.sent, ({1, 2}, {3, 4}), strict=True):
        assert {
            index for index in range(5) if f"Boundary {index}." in str(post.embed.to_dict())
        } == expected


async def test_a_slow_sweep_cannot_reclaim_an_overlapping_interval(pair: DBPair) -> None:
    db, other = pair
    first = NOW - 14 * DAY
    assert await _claim(db, since=first, now=NOW) is not None
    assert await _claim(other, since=first, now=NOW + 7 * DAY) is None
    assert await _claim(other, since=NOW, now=NOW + 7 * DAY) is not None


async def test_a_pair_of_sweeps_has_a_single_winner(pair: DBPair) -> None:
    gw = FakeGateway()
    channel = await ready_guild(pair[0], gw)
    barrier = asyncio.Barrier(2)

    async def resolve(channel_id: int) -> object:
        assert channel_id == CHANNEL_A
        await barrier.wait()
        return channel

    with patch.object(gw, "resolve_channel", resolve):
        async with asyncio.timeout(10):
            assert sum(await asyncio.gather(*(_tick(conn, gw) for conn in pair))) == 1
    assert len(gw.sent) == 1
    assert await _outcomes(pair[1]) == ["posted"]


@pytest.mark.parametrize("mutation", ["disable", "move", "edit", "extra", "plan"])
async def test_revalidate_at_the_handoff(pair: DBPair, mutation: str) -> None:
    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    allowed = True

    async def resolve(channel_id: int) -> object:
        nonlocal allowed
        match mutation:
            case "disable":
                await configure(other, enabled=False)
            case "move":
                await configure(other, channel_id=CHANNEL_B)
            case "edit":
                await other.execute(
                    "UPDATE facts SET content = 'Corrected.' WHERE guild_id = ?", (GUILD_A,)
                )
                await other.commit()
            case "extra":
                await add_fact(other, content="Just confirmed.", created_at=NOW)
            case "plan":
                allowed = False
        return channel

    with (
        patch.object(gw, "resolve_channel", resolve),
        patch("lyvure.digest.scheduler.gate_permits", side_effect=lambda *_: allowed),
    ):
        assert await _tick(db, gw) == 0
    assert gw.sent == []
    assert await last_covered_until(other, guild_id=GUILD_A) is None
    if mutation in {"edit", "extra"}:
        assert await _tick(other, gw) == 1
        assert ("Corrected." if mutation == "edit" else "Just confirmed.") in str(
            gw.sent[0].embed.to_dict()
        )


async def test_interrupt_before_handoff_is_retriable(pair: DBPair) -> None:
    gw = FakeGateway()
    await ready_guild(pair[0], gw)
    with patch.object(gw, "resolve_channel", AsyncMock(side_effect=asyncio.CancelledError)):
        with pytest.raises(asyncio.CancelledError):
            await _tick(pair[0], gw)
    assert not await _outcomes(pair[1])
    assert await _tick(pair[1], gw) == 1


@pytest.mark.parametrize("failure", ["cancelled", "timeout", "server_error", "disconnect"])
async def test_unconfirmed_handoff_survives_restart_without_a_second_post(
    pair: DBPair, failure: str, caplog: pytest.LogCaptureFixture
) -> None:
    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    original = channel.send
    accepted = asyncio.Event()
    release = asyncio.Event()

    async def accepted_then_disconnected(**kwargs: object) -> None:
        await original(**kwargs)  # type: ignore[arg-type]
        accepted.set()
        await release.wait()
        match failure:
            case "timeout":
                raise TimeoutError("private content")
            case "server_error":
                raise discord.HTTPException(
                    MagicMock(status=503, reason="unavailable"), "private content"
                )
            case "disconnect":
                raise ConnectionResetError("private content")

    async with asyncio.timeout(10):
        with patch.object(channel, "send", accepted_then_disconnected):
            task = asyncio.create_task(_tick(db, gw))
            await accepted.wait()
            assert await _tick(other, gw, NOW + STEP) == 0
            if failure == "cancelled":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                release.set()
                assert await task == 0
    await init_schema(other)
    assert await _tick(other, gw, NOW + DAY) == 0
    assert len(gw.sent) == 1
    assert await _outcomes(other) == ["unconfirmed"]
    assert "private content" not in caplog.text
    await add_fact(other, created_at=NOW + DAY, content="New week.")
    assert await _tick(other, gw, NOW + 7 * DAY) == 1
    assert "New week." in str(gw.sent[-1].embed.to_dict())
    assert "Movie night" not in str(gw.sent[-1].embed.to_dict())


async def test_definite_rejection_does_not_consume_the_window(pair: DBPair) -> None:
    gw = FakeGateway()
    channel = await ready_guild(pair[0], gw)
    channel.raises = discord.Forbidden(MagicMock(status=403, reason="closed"), "closed")
    assert await _tick(pair[0], gw) == 0
    assert await _outcomes(pair[1]) == ["post_failed"]
    channel.raises = None
    assert await _tick(pair[1], gw, NOW + STEP) == 1
    assert await _outcomes(pair[0]) == ["posted", "post_failed"]


async def test_one_schedule_read_for_all_waiting_guilds(pair: DBPair) -> None:
    db = pair[0]
    gw = FakeGateway()
    for guild in range(40):
        await ready_guild(db, gw, guild_id=guild + 1, enabled_since=NOW - DAY, with_content=False)
    statements: list[str] = []
    await db.set_trace_callback(statements.append)
    try:
        assert await _tick(db, gw) == 0
    finally:
        await db.set_trace_callback(None)
    assert len(statements) == 1
    assert gw.resolve_calls == 0


async def test_bad_baseline_is_local_to_one_schedule(pair: DBPair) -> None:
    db = pair[0]
    gw = FakeGateway()
    await ready_guild(db, gw)
    await ready_guild(db, gw, guild_id=GUILD_B, channel_id=CHANNEL_B)
    await db.execute(
        "UPDATE digest_config SET enabled_at = 'unknown' WHERE guild_id = ?", (GUILD_A,)
    )
    await db.commit()
    assert await _tick(db, gw) == 1
    assert [message.channel_id for message in gw.sent] == [CHANNEL_B]


async def test_chain_must_end_in_a_current_fact_in_the_window(pair: DBPair) -> None:
    db = pair[0]
    original = await add_fact(db, content="Original.", created_at=NOW - 30 * DAY)
    mid = await add_fact(db, content="Interim.", created_at=NOW - DAY)
    late = await add_fact(db, content="Next period.", created_at=NOW + STEP)
    await supersede(db, old_id=original, new_id=mid, at=NOW - DAY)
    await supersede(db, old_id=mid, new_id=late, at=NOW + STEP)
    content = await build_digest(
        db, guild_id=GUILD_A, since=utc_iso(NOW - 7 * DAY), until=utc_iso(NOW)
    )
    assert content.is_empty
    next_period = await build_digest(
        db, guild_id=GUILD_A, since=utc_iso(NOW), until=utc_iso(NOW + DAY)
    )
    assert [change.current.id for change in next_period.changes] == [late]


@pytest.mark.parametrize("plan", ["free", "trial", "pro", "pro_plus"])
async def test_real_plan_gate_even_with_no_answer_capacity(pair: DBPair, plan: str) -> None:
    from lyvure.digest.scheduler import preview_digest
    from lyvure.plans.trials import start_trial_if_eligible
    from tests.test_plans_cost_brakes import FREE_A, PLUS, PRO, _asks, _gate, _settings
    from tests.test_plans_cost_brakes import NOW as trial_now

    db, other = pair
    settings = _settings()
    gate = _gate(settings)
    gid = {"free": FREE_A, "trial": FREE_A, "pro": PRO, "pro_plus": PLUS}[plan]
    if plan == "trial":
        assert await start_trial_if_eligible(db, gate, guild_id=gid, now=trial_now, days=14)
    gw = FakeGateway()
    await ready_guild(db, gw, guild_id=gid)
    await _asks(db, gid, 300, now=NOW)
    guild = MagicMock(spec=discord.Guild, id=gid, preferred_locale="fr")
    guild.get_channel.return_value = None
    original = db.total_changes
    expected = plan != "free"
    preview = await preview_digest(db, guild=guild, plan_gate=gate, settings=settings, now=NOW)
    assert preview.status == ("ready" if expected else "plan")
    assert db.total_changes == original
    assert await send_due_digests(other, gw, now=NOW, plan_gate=gate) == int(expected)
    assert len(gw.sent) == int(expected)
    assert len(await get_digest_runs(db, guild_id=gid, limit=1)) == int(expected)
    assert (await db.execute_fetchall("SELECT count(*) FROM ask_calls"))[0][0] == 300


async def test_failed_acknowledgement_is_safe_after_a_new_connection(pair: DBPair) -> None:
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw)
    await db.execute("""
        CREATE TEMP TRIGGER fail_ack BEFORE UPDATE OF delivery_pending ON digest_runs
        WHEN NEW.delivery_pending = 0 BEGIN SELECT RAISE(ABORT, 'ack'); END
    """)
    assert await _tick(db, gw) == 0
    assert not db.in_transaction
    assert await _outcomes(other) == ["unconfirmed"]
    assert await _tick(other, gw, NOW + STEP) == 0
    assert len(gw.sent) == 1


async def test_stale_container_fallback_does_not_send_or_consume(pair: DBPair) -> None:
    from lyvure.config import CardStyle, MessageLook

    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    guild = MagicMock(spec=discord.Guild, id=GUILD_A, preferred_locale="de")
    guild.get_channel.return_value = None

    async def reject(**kwargs: object) -> None:
        assert "view" in kwargs
        await configure(other, enabled=False)
        raise discord.HTTPException(MagicMock(status=400, reason="unsupported"), "layout")

    with (
        patch.object(channel, "guild", guild),
        patch.object(channel, "send", AsyncMock(side_effect=reject)) as sender,
    ):
        assert (
            await send_due_digests(
                db,
                gw,
                now=NOW,
                plan_gate=PlanGate.unenforced(),
                look=MessageLook.CARD,
                card_style=CardStyle.CONTAINER,
            )
            == 0
        )
        sender.assert_awaited_once()
    assert await _outcomes(other) == ["post_failed"]
    assert await last_covered_until(other, guild_id=GUILD_A) is None


async def test_migration_preserves_historical_windows_and_is_repeatable(pair: DBPair) -> None:
    db, other = pair
    await db.execute("ALTER TABLE digest_runs DROP COLUMN delivery_pending")
    await db.execute(
        """INSERT INTO digest_runs(guild_id, channel_id, covered_from, covered_until, new_fact_count,
        milestone_count, updated_fact_count, outcome, ran_at) VALUES (?, ?, ?, ?, 1, 0, 0, 'posted', ?)""",
        (GUILD_A, CHANNEL_A, utc_iso(NOW - DAY), utc_iso(NOW), utc_iso(NOW)),
    )
    await db.commit()
    await init_schema(other)
    await init_schema(db)
    [run] = await get_digest_runs(other, guild_id=GUILD_A, limit=1)
    assert run.outcome == "posted" and run.covered_until == NOW
    from lyvure.db.digest_state import mark_digest_run_failed

    await mark_digest_run_failed(other, run_id=run.id)
    assert await last_covered_until(db, guild_id=GUILD_A) == utc_iso(NOW)


async def test_bounded_summary_of_a_large_active_set(pair: DBPair) -> None:
    db, _ = pair
    await db.executemany(
        """INSERT INTO facts (guild_id, channel_id, message_id, content, embedding, created_at)
           VALUES (?, ?, ?, ?, zeroblob(1536), ?)""",
        [
            (GUILD_A, CHANNEL_A, i + 1, f"Rule {i}.", utc_iso(NOW if i < 200 else NOW - 30 * DAY))
            for i in range(2000)
        ],
    )
    await db.commit()
    queries: list[str] = []
    await db.set_trace_callback(queries.append)
    try:
        summary = await build_digest(
            db,
            guild_id=GUILD_A,
            since=utc_iso(NOW - 7 * DAY),
            until=utc_iso(NOW),
            include_care_count=True,
        )
    finally:
        await db.set_trace_callback(None)
    assert len(queries) == 1
    assert len(summary.new_facts) == 200 and not summary.changes
    assert not any(fact.embedding for fact in summary.new_facts)
    assert [fact.content for fact in summary.new_facts] == [f"Rule {i}." for i in range(200)]


async def test_slow_guild_lets_the_rest_of_the_sweep_finish(pair: DBPair) -> None:
    """Hold the first post while every other guild completes its handoff."""
    from tests.test_digest_scheduler import FakeChannel

    db, other = pair
    gw = FakeGateway()
    size = 12
    for i in range(size):
        await ready_guild(db, gw, guild_id=GUILD_A + i, channel_id=CHANNEL_A + i)

    release, rest = asyncio.Event(), asyncio.Event()
    calls: list[int] = []
    workers: set[asyncio.Task[object] | None] = set()
    original = FakeChannel.send
    active = peak = 0

    async def delayed(
        channel: FakeChannel, *, embed: discord.Embed, allowed_mentions: discord.AllowedMentions
    ) -> None:
        nonlocal active, peak
        workers.add(asyncio.current_task())
        calls.append(channel.guild.id)
        active += 1
        peak = max(active, peak)
        try:
            if len(calls) == 1:
                await release.wait()
            await original(channel, embed=embed, allowed_mentions=allowed_mentions)
            if len(gw.sent) == size - 1:
                rest.set()
        finally:
            active -= 1

    with patch.object(FakeChannel, "send", delayed):
        task = asyncio.create_task(_tick(db, gw))
        try:
            async with asyncio.timeout(5):
                await rest.wait()
                assert await _tick(other, gw, NOW + STEP) == 0
                assert len(gw.sent) == size - 1
        finally:
            release.set()
            result = await task
    assert 1 < peak <= len(workers) <= 4
    assert result == len(gw.sent) == size
    assert sorted(calls) == [GUILD_A + i for i in range(size)]


@pytest.mark.parametrize("stage", ["lookup", "send"])
async def test_digest_deadline_preserves_the_handoff_boundary(pair: DBPair, stage: str) -> None:
    """Force an expired network deadline at the next suspension point."""
    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    target, operation = (gw, "resolve_channel") if stage == "lookup" else (channel, "send")

    async def stalled(*args: object, **kwargs: object) -> None:
        await asyncio.Event().wait()

    async with asyncio.timeout(5):
        with (
            patch("lyvure.discord_transport.STEP_TIMEOUT_SECONDS", 0.0),
            patch.object(target, operation, stalled),
        ):
            assert await _tick(db, gw) == 0
    assert not db.in_transaction
    assert await _outcomes(other) == ([] if stage == "lookup" else ["unconfirmed"])
    assert await _tick(other, gw, NOW + STEP) == int(stage == "lookup")


@pytest.mark.parametrize("reason", ["rate_limit", "request_timeout"])
async def test_only_a_definite_refusal_releases_capacity(pair: DBPair, reason: str) -> None:
    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw)
    rejected = reason == "rate_limit"
    channel.raises = (
        discord.RateLimited(90)
        if rejected
        else discord.HTTPException(MagicMock(status=408, reason="timeout"), "timeout")
    )
    assert await _tick(db, gw) == 0
    assert await _outcomes(other) == ["post_failed" if rejected else "unconfirmed"]
    channel.raises = None
    assert await _tick(other, gw, NOW + STEP) == int(rejected)


async def test_no_digest_for_a_window_without_readable_facts(pair: DBPair) -> None:
    """A stored row may still be empty after Discord text normalization."""
    db, other = pair
    gw = FakeGateway()
    await ready_guild(db, gw, with_content=False)
    for value in (" \x00\n", "\u202e\u200d\u200c", "\ufe0f", "…", "x" + "\u0301" * 10_000):
        await add_fact(db, content=value, created_at=NOW)
    assert await _tick(db, gw) == 0
    assert await _outcomes(other) == ["skipped_empty"]
    assert not gw.sent
    await add_fact(db, content="読書会は木曜です。", created_at=NOW + STEP)
    assert await _tick(other, gw, NOW + 7 * DAY) == 1
    assert "読書会は木曜です。" in str(gw.sent[0].embed.to_dict())


async def test_a_readable_change_can_cross_an_invisible_intermediate(pair: DBPair) -> None:
    db, _ = pair
    gw = FakeGateway()
    await ready_guild(db, gw, with_content=False)
    before = NOW - 32 * DAY
    first = await add_fact(db, content="First rule.", created_at=before)
    blank = await add_fact(db, content="\u200b", created_at=NOW - 2 * DAY)
    current = await add_fact(db, content="Final rule.", created_at=NOW - DAY)
    await supersede(db, old_id=first, new_id=blank, at=NOW - 2 * DAY)
    await supersede(db, old_id=blank, new_id=current, at=NOW - DAY)
    for start, end in (("Former.", "\u202e"), ("\u2066", "Existing.")):
        old = await add_fact(db, content=start, created_at=before)
        new = await add_fact(db, content=end, created_at=before)
        await supersede(db, old_id=old, new_id=new, at=NOW - DAY)
    content = await build_digest(
        db, guild_id=GUILD_A, since=utc_iso(NOW - 7 * DAY), until=utc_iso(NOW)
    )
    assert [f.content for f in content.new_facts] == ["Final rule."]
    [change] = content.changes
    assert (change.previous.id, change.current.id, change.collapsed_steps) == (first, current, 1)


@pytest.mark.parametrize("with_changes", [True, False])
async def test_care_count_and_changes_share_one_read(pair: DBPair, with_changes: bool) -> None:
    """Even a care-only window observes one consistent, guild-local snapshot."""
    from lyvure.db.care import SuggestionKind, dismiss_suggestion
    from tests.test_care_db import _suggest

    db, other = pair
    gw = FakeGateway()
    channel = await ready_guild(db, gw, with_content=with_changes)
    past = NOW - 40 * DAY
    root = await add_fact(db, content="Review this later.", created_at=past)
    other_root = await add_fact(db, content="Another server.", guild_id=GUILD_B, created_at=past)
    suggestion = await _suggest(db, SuggestionKind.PAST, root, None, guild=GUILD_A)
    await _suggest(db, SuggestionKind.PAST, other_root, None, guild=GUILD_B)
    statements: list[str] = []
    await db.set_trace_callback(statements.append)
    try:
        summary = await build_digest(
            db,
            guild_id=GUILD_A,
            since=utc_iso(NOW - 7 * DAY),
            until=utc_iso(NOW),
            include_care_count=True,
        )
    finally:
        await db.set_trace_callback(None)
    assert summary.care_open == 1
    assert summary.is_empty != with_changes
    assert len(statements) == 1

    async def resolve(channel_id: int) -> object:
        await dismiss_suggestion(
            other, guild_id=GUILD_A, suggestion_id=suggestion, resolved_by_id=1, now=NOW
        )
        return channel

    with patch.object(gw, "resolve_channel", resolve):
        # A concurrent review changes the line between assembly and the claim.
        assert (
            await send_due_digests(db, gw, now=NOW, plan_gate=PlanGate.unenforced(), care_line=True)
            == 0
        )
    if with_changes:
        assert not await _outcomes(other)
        assert (
            await send_due_digests(
                other, gw, now=NOW, plan_gate=PlanGate.unenforced(), care_line=True
            )
            == 1
        )
        assert "/lyvure-pending" not in str(gw.sent[0].embed.to_dict())
    else:
        assert await _outcomes(other) == ["skipped_empty"]
    assert gw.resolve_calls == int(with_changes)


@pytest.mark.parametrize("care", [False, True])
@pytest.mark.parametrize("with_changes", [False, True])
async def test_handoff_reads_settings_and_window_together(
    pair: DBPair, care: bool, with_changes: bool
) -> None:
    """The final read must see locale changes even on a quiet server."""
    from lyvure.db.connection import connection_lock, write_transaction
    from lyvure.db.digest_config import get_digest_config
    from lyvure.db.digest_source import digest_snapshot
    from lyvure.db.guild_locale import set_locale_locked

    db, other = pair
    await ready_guild(db, FakeGateway(), with_content=with_changes)
    config = await get_digest_config(db, guild_id=GUILD_A)
    assert config is not None
    snapshot = await digest_snapshot(
        db,
        guild_id=GUILD_A,
        since=utc_iso(NOW - 7 * DAY),
        until=utc_iso(NOW),
        include_care_count=care,
    )
    assert bool(snapshot.rows) == with_changes
    assert snapshot.care_open == (0 if care else None)
    statements: list[str] = []
    await db.set_trace_callback(statements.append)
    try:
        async with connection_lock(db):
            assert await snapshot.current_locked(db, config)
    finally:
        await db.set_trace_callback(None)
    assert len(statements) == 1

    async with write_transaction(other):
        await set_locale_locked(other, guild_id=GUILD_A, locale="ja", actor_id=1)
    async with connection_lock(db):
        assert not await snapshot.current_locked(db, config)
    updated = await get_digest_config(db, guild_id=GUILD_A)
    assert updated is not None
    async with connection_lock(db):
        assert await snapshot.current_locked(db, updated)


@pytest.mark.parametrize(
    ("count", "width", "offload"), [(5, 80, False), (60, 80, True), (1, 10000, True)]
)
async def test_exact_recheck_bounds_work_inside_the_claim(
    pair: DBPair, count: int, width: int, offload: bool
) -> None:
    """Changing just the last character invalidates both comparison paths."""
    from lyvure.db.connection import connection_lock, write_transaction
    from lyvure.db.digest_config import get_digest_config
    from lyvure.db.digest_source import digest_snapshot

    db, other = pair
    await ready_guild(db, FakeGateway(), with_content=False)
    config = await get_digest_config(db, guild_id=GUILD_A)
    assert config is not None
    content = "文" * width
    for _ in range(count):
        last = await add_fact(db, content=content, created_at=NOW)
    snapshot = await digest_snapshot(
        db, guild_id=GUILD_A, since=utc_iso(NOW - DAY), until=utc_iso(NOW)
    )
    assert len(snapshot.rows) == count
    with patch("lyvure.db.digest_source.asyncio.to_thread", wraps=asyncio.to_thread) as dispatch:
        async with connection_lock(db):
            assert await snapshot.current_locked(db, config)
        assert bool(dispatch.await_count) == offload
    async with write_transaction(other):
        await other.execute("UPDATE facts SET content=? WHERE id=?", (content[:-1] + "本", last))
    async with connection_lock(db):
        assert not await snapshot.current_locked(db, config)


async def test_one_worker_request_per_digest_boundary_or_claim(pair: DBPair) -> None:
    """No separate cursor fetch or close while the writer is occupied."""
    db, other = pair
    start = NOW - 7 * DAY
    with patch.object(db, "execute_fetchall", wraps=db.execute_fetchall) as requests:
        assert await last_covered_until(db, guild_id=GUILD_A) is None
        winner = await _claim(db, since=start, now=NOW)
        assert winner is not None
        assert await _claim(db, since=start, now=NOW) is None
        assert await last_covered_until(db, guild_id=GUILD_A) == utc_iso(NOW)
        assert requests.call_count == 4
    [run] = await get_digest_runs(other, guild_id=GUILD_A, limit=2)
    assert run.id == winner and not db.in_transaction
