"""Configuration invariants on both database engines."""

from __future__ import annotations

import asyncio

from lyvure.db.connection import utc_now
from lyvure.db.deletion import MemberDeletionMode, forget_member, purge_guild
from lyvure.db.extraction_channel_config import set_extraction_enabled
from lyvure.db.guild_locale import guild_locale
from lyvure.setup_flow import ApplyOutcome, ChangeKind, ChannelFacts, PlanRefusal, SetupChange
from lyvure.setup_store import apply_setup, configure_channel, load_current_setup
from tests.test_plan_boundaries import DBPair, database_pair  # noqa: F401
from tests.test_plans_cost_brakes import FREE_A, _gate, _settings


async def test_one_snapshot_for_a_large_server(pair: DBPair) -> None:
    db, other = pair
    await set_extraction_enabled(
        other, guild_id=FREE_A, channel_id=21, enabled=True, updated_by_id=1
    )
    statements: list[str] = []
    await db.set_trace_callback(statements.append)
    try:
        state = await load_current_setup(db, guild_id=FREE_A, channel_ids=range(1, 501))
    finally:
        await db.set_trace_callback(None)
    assert state.extraction_channel_ids == {21}
    assert len(statements) == 1


async def test_two_editors_one_revision_and_no_split_settings(pair: DBPair) -> None:
    initial = await load_current_setup(pair[0], guild_id=FREE_A)
    gate = _gate(_settings())
    barrier = asyncio.Barrier(2)

    async def save(index: int, locale: str) -> ApplyOutcome:
        await barrier.wait()
        report = await apply_setup(
            pair[index],
            guild_id=FREE_A,
            actor_id=index + 1,
            gate=gate,
            expected=initial,
            locale=locale,
            confirmed=(SetupChange(ChangeKind.EXTRACTION_ON, index + 1),),
            resolve=lambda ids: dict.fromkeys(ids, ChannelFacts(True, True, True, True)),
        )
        return report.outcome

    results = await asyncio.gather(save(0, "ja"), save(1, "fr"))
    assert set(results) == {ApplyOutcome.COMPLETE, ApplyOutcome.STALE}
    winner = results.index(ApplyOutcome.COMPLETE)
    state = await load_current_setup(pair[0], guild_id=FREE_A)
    assert state.extraction_channel_ids == {winner + 1}
    assert state.locale == ("ja", "fr")[winner]
    assert await guild_locale(pair[1], guild_id=FREE_A, preferred="de") == state.locale

    cutoff = utc_now()
    await forget_member(
        pair[1],
        guild_id=FREE_A,
        user_id=winner + 1,
        mode=MemberDeletionMode.DELETE_FACTS,
        before=cutoff,
    )
    assert not await pair[0].execute_fetchall(
        "SELECT guild_id FROM guild_locale WHERE updated_by_id = ?", (winner + 1,)
    )
    assert await guild_locale(pair[1], guild_id=FREE_A, preferred="de") == state.locale
    await purge_guild(pair[0], guild_id=FREE_A, before=cutoff)
    assert await guild_locale(pair[1], guild_id=FREE_A, preferred="de") == "de"


async def test_channel_edits_compete_for_the_last_free_channel(pair: DBPair) -> None:
    await set_extraction_enabled(
        pair[0], guild_id=FREE_A, channel_id=1, enabled=True, updated_by_id=1
    )
    gate = _gate(_settings())
    results = await asyncio.gather(
        *(
            configure_channel(
                conn,
                guild_id=FREE_A,
                channel_id=index + 2,
                actor_id=1,
                gate=gate,
                proactive=None,
                extraction=True,
            )
            for index, conn in enumerate(pair)
        )
    )
    assert set(results) == {None, PlanRefusal.CAPTURE_LIMIT}
    current = await load_current_setup(pair[0], guild_id=FREE_A)
    assert current.extraction_channel_ids == {1, results.index(None) + 2}


async def test_language_failure_cannot_partially_commit(pair: DBPair) -> None:
    initial = await load_current_setup(pair[0], guild_id=FREE_A)
    await pair[0].execute(
        "CREATE TEMP TRIGGER fail_save BEFORE INSERT ON guild_locale "
        "BEGIN SELECT RAISE(ABORT, 'write failed'); END"
    )
    report = await apply_setup(
        pair[0],
        guild_id=FREE_A,
        gate=_gate(_settings()),
        actor_id=1,
        expected=initial,
        locale="ja",
        confirmed=(SetupChange(ChangeKind.EXTRACTION_ON, 1),),
        resolve=lambda ids: dict.fromkeys(ids, ChannelFacts(True, True, True, True)),
    )
    assert report.outcome is ApplyOutcome.PARTIAL
    assert not report.locale_changed and not report.applied(ChangeKind.EXTRACTION_ON)
    assert await load_current_setup(pair[1], guild_id=FREE_A) == initial
    assert not pair[0].in_transaction
