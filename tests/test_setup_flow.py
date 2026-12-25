"""Tests for lyvure.setup_flow: the setup assistant's logic, without Discord.

Pure functions are tested directly; reading and writing go through a real
in-memory database, so the assistant is shown to read and write exactly what
the expert commands do.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import timedelta

import aiosqlite
import pytest

from lyvure.billing.entitlement import GracePolicy
from lyvure.billing.plan_gate import PlanGate
from lyvure.db.digest_config import get_digest_config, set_digest_config
from lyvure.db.extraction_channel_config import is_extraction_enabled, set_extraction_enabled
from lyvure.db.onboarding_config import get_onboarding_config, set_onboarding_config
from lyvure.db.proactive_channel_config import is_channel_enabled, set_channel_enabled
from lyvure.db.repository import init_schema
from lyvure.digest.intervals import DigestInterval
from lyvure.setup_flow import (
    DEFAULT_DIGEST_INTERVAL_SECONDS,
    MAX_SELECTABLE_CHANNELS,
    STEP_FEATURES,
    ApplyOutcome,
    ApplyReport,
    ChangeKind,
    ChangeStatus,
    ChannelFacts,
    ChannelProblem,
    Feature,
    SetupChange,
    SetupState,
    SetupStep,
    accept_channel_selection,
    channel_problems,
    check_changes,
    compute_changes,
    keep_current,
    next_step,
    previous_step,
    requires_pro,
    select_page,
)
from lyvure.setup_store import apply_setup, load_current_setup

GUILD = 700000000000000001
ADMIN = 4242
WEEKLY = int(DigestInterval.WEEKLY)
DAILY = int(DigestInterval.DAILY)

OK = ChannelFacts(is_text=True, can_view=True, can_send=True, can_embed=True)


def _state(
    *,
    extraction: set[int] | None = None,
    proactive: set[int] | None = None,
    digest: int | None = None,
    interval: int = WEEKLY,
    onboarding: int | None = None,
) -> SetupState:
    return SetupState(
        extraction_channel_ids=frozenset(extraction or set()),
        proactive_channel_ids=frozenset(proactive or set()),
        digest_channel_id=digest,
        digest_interval_seconds=interval,
        onboarding_channel_id=onboarding,
    )


def _all_ok(*channel_ids: int) -> dict[int, ChannelFacts]:
    return dict.fromkeys(channel_ids, OK)


async def _apply(
    db: aiosqlite.Connection,
    changes: tuple[SetupChange, ...],
    *,
    facts_by_channel: dict[int, ChannelFacts],
    pro_allowed: bool,
    db_closed: bool = False,
) -> ApplyReport:
    gate = PlanGate(
        enforced=True,
        policy=GracePolicy(renewal_grace=timedelta(0), payment_failure_grace=timedelta(0)),
        complimentary_guild_ids=frozenset({GUILD}) if pro_allowed else frozenset(),
        records=[],
    )
    return await apply_setup(
        db,
        guild_id=GUILD,
        actor_id=ADMIN,
        gate=gate,
        confirmed=changes,
        expected=await load_current_setup(db, guild_id=GUILD) if not db_closed else _state(),
        locale=None,
        resolve=lambda ids: facts_by_channel,
    )


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


class TestComputeChanges:
    def test_nothing_changed_gives_no_changes(self) -> None:
        state = _state(extraction={1, 2}, proactive={3}, digest=4, onboarding=5)
        assert compute_changes(state, state) == ()

    def test_an_empty_selection_on_an_empty_server_gives_no_changes(self) -> None:
        assert compute_changes(_state(), _state()) == ()

    def test_channels_switched_on_come_before_channels_switched_off(self) -> None:
        changes = compute_changes(_state(extraction={1, 2}), _state(extraction={2, 3, 0}))
        assert changes == (
            SetupChange(ChangeKind.EXTRACTION_ON, 0),
            SetupChange(ChangeKind.EXTRACTION_ON, 3),
            SetupChange(ChangeKind.EXTRACTION_OFF, 1),
        )

    def test_clearing_every_channel_switches_each_one_off(self) -> None:
        changes = compute_changes(_state(proactive={7, 8}), _state())
        assert changes == (
            SetupChange(ChangeKind.PROACTIVE_OFF, 7),
            SetupChange(ChangeKind.PROACTIVE_OFF, 8),
        )

    def test_screen_order_is_learning_digest_welcome_proactive(self) -> None:
        changes = compute_changes(
            _state(), _state(extraction={1}, digest=2, onboarding=3, proactive={4})
        )
        assert [change.feature for change in changes] == [
            Feature.EXTRACTION,
            Feature.DIGEST,
            Feature.ONBOARDING,
            Feature.PROACTIVE,
        ]

    def test_switching_the_digest_on_carries_the_interval(self) -> None:
        changes = compute_changes(_state(), _state(digest=9, interval=DAILY))
        assert changes == (SetupChange(ChangeKind.DIGEST_ON, 9, DAILY),)

    @pytest.mark.parametrize(
        ("desired_channel", "desired_interval"), [(10, WEEKLY), (9, DAILY), (10, DAILY)]
    )
    def test_a_new_channel_or_interval_updates_a_running_digest(
        self, desired_channel: int, desired_interval: int
    ) -> None:
        changes = compute_changes(
            _state(digest=9, interval=WEEKLY),
            _state(digest=desired_channel, interval=desired_interval),
        )
        assert changes == (
            SetupChange(ChangeKind.DIGEST_UPDATE, desired_channel, desired_interval),
        )

    def test_switching_the_digest_off_keeps_its_channel_and_interval(self) -> None:
        changes = compute_changes(_state(digest=9, interval=DAILY), _state(interval=DAILY))
        assert changes == (SetupChange(ChangeKind.DIGEST_OFF, 9, DAILY),)

    def test_an_interval_change_on_a_digest_that_stays_off_changes_nothing(self) -> None:
        assert compute_changes(_state(interval=WEEKLY), _state(interval=DAILY)) == ()

    def test_onboarding_on_update_and_off(self) -> None:
        assert compute_changes(_state(), _state(onboarding=5)) == (
            SetupChange(ChangeKind.ONBOARDING_ON, 5),
        )
        assert compute_changes(_state(onboarding=5), _state(onboarding=6)) == (
            SetupChange(ChangeKind.ONBOARDING_UPDATE, 6),
        )
        assert compute_changes(_state(onboarding=5), _state()) == (
            SetupChange(ChangeKind.ONBOARDING_OFF, 5),
        )

    def test_twenty_five_channels_give_twenty_five_changes(self) -> None:
        channels = set(range(1, MAX_SELECTABLE_CHANNELS + 1))
        changes = compute_changes(_state(), _state(extraction=channels))
        assert len(changes) == MAX_SELECTABLE_CHANNELS
        assert all(change.kind is ChangeKind.EXTRACTION_ON for change in changes)


class TestSelection:
    def test_duplicates_collapse(self) -> None:
        assert accept_channel_selection([5, 5, 6, 5]) == frozenset({5, 6})

    def test_an_empty_selection_is_an_empty_set(self) -> None:
        assert accept_channel_selection([]) == frozenset()

    def test_exactly_the_maximum_is_accepted(self) -> None:
        ids = range(MAX_SELECTABLE_CHANNELS)
        assert accept_channel_selection(ids) == frozenset(ids)

    def test_more_than_the_maximum_is_refused_not_trimmed(self) -> None:
        assert accept_channel_selection(range(MAX_SELECTABLE_CHANNELS + 1)) is None

    def test_duplicates_do_not_count_against_the_maximum(self) -> None:
        ids = list(range(MAX_SELECTABLE_CHANNELS)) * 2
        assert accept_channel_selection(ids) == frozenset(range(MAX_SELECTABLE_CHANNELS))


class TestSteps:
    def test_next_and_previous_stop_at_the_ends(self) -> None:
        assert next_step(SetupStep.LEARN) is SetupStep.DIGEST
        assert next_step(SetupStep.PROACTIVE) is SetupStep.SUMMARY
        assert next_step(SetupStep.SUMMARY) is SetupStep.SUMMARY
        assert previous_step(SetupStep.DIGEST) is SetupStep.LEARN
        assert previous_step(SetupStep.LEARN) is SetupStep.LEARN

    @pytest.mark.parametrize("step", list(SetupStep))
    def test_skip_restores_only_that_screens_setting(self, step: SetupStep) -> None:
        current = _state(extraction={1}, proactive={2}, digest=3, interval=WEEKLY, onboarding=4)
        desired = _state(extraction={9}, proactive={9}, digest=9, interval=DAILY, onboarding=9)
        kept = keep_current(desired, current, step)
        changed_features = {change.feature for change in compute_changes(current, kept)}
        all_features = set(Feature)
        if step is SetupStep.SUMMARY:
            assert kept == desired
        else:
            assert changed_features == all_features - {STEP_FEATURES[step]}

    def test_one_menu_never_changes_other_pages(self) -> None:
        page = frozenset(range(1, MAX_SELECTABLE_CHANNELS + 1))
        rest = frozenset({MAX_SELECTABLE_CHANNELS + 1})
        assert select_page(page | rest, page, frozenset()) == rest
        assert select_page(rest, page, rest) is None
        assert select_page(rest, page | rest, rest) is None
        assert select_page(rest, page, page) == page | rest


class TestChannelCheck:
    def test_a_deleted_channel_is_not_found(self) -> None:
        assert channel_problems(None, Feature.EXTRACTION) == (ChannelProblem.NOT_FOUND,)

    def test_a_channel_that_is_not_text_is_refused(self) -> None:
        voice = ChannelFacts(is_text=False, can_view=True, can_send=True, can_embed=True)
        assert channel_problems(voice, Feature.DIGEST) == (ChannelProblem.NOT_TEXT,)

    def test_learning_needs_only_to_read(self) -> None:
        read_only = ChannelFacts(is_text=True, can_view=True, can_send=False, can_embed=False)
        assert channel_problems(read_only, Feature.EXTRACTION) == ()

    @pytest.mark.parametrize("feature", [Feature.DIGEST, Feature.ONBOARDING, Feature.PROACTIVE])
    def test_posting_features_name_every_missing_permission(self, feature: Feature) -> None:
        nothing = ChannelFacts(is_text=True, can_view=False, can_send=False, can_embed=False)
        assert channel_problems(nothing, feature) == (
            ChannelProblem.MISSING_VIEW_CHANNEL,
            ChannelProblem.MISSING_SEND_MESSAGES,
            ChannelProblem.MISSING_EMBED_LINKS,
        )

    def test_switching_off_is_accepted_even_for_a_deleted_channel(self) -> None:
        changes = (
            SetupChange(ChangeKind.EXTRACTION_OFF, 1),
            SetupChange(ChangeKind.DIGEST_OFF, 2, WEEKLY),
        )
        checked = check_changes(changes, {})
        assert checked.accepted == changes
        assert checked.rejected == ()

    def test_a_channel_without_permission_is_rejected_with_its_reason(self) -> None:
        no_embed = ChannelFacts(is_text=True, can_view=True, can_send=True, can_embed=False)
        good = SetupChange(ChangeKind.PROACTIVE_ON, 1)
        bad = SetupChange(ChangeKind.PROACTIVE_ON, 2)
        checked = check_changes((good, bad), {1: OK, 2: no_embed})
        assert checked.accepted == (good,)
        assert [(r.change, r.problems) for r in checked.rejected] == [
            (bad, (ChannelProblem.MISSING_EMBED_LINKS,))
        ]


class TestPlan:
    def test_only_switching_on_needs_pro(self) -> None:
        assert not requires_pro([SetupChange(ChangeKind.EXTRACTION_OFF, 1)])
        assert not requires_pro([SetupChange(ChangeKind.DIGEST_OFF, 1, WEEKLY)])
        assert requires_pro([SetupChange(ChangeKind.DIGEST_UPDATE, 1, WEEKLY)])
        assert requires_pro([SetupChange(ChangeKind.ONBOARDING_UPDATE, 1)])
        assert requires_pro(
            [SetupChange(ChangeKind.EXTRACTION_OFF, 1), SetupChange(ChangeKind.PROACTIVE_ON, 2)]
        )


class TestApply:
    async def test_nothing_to_apply_writes_nothing(self, conn: aiosqlite.Connection) -> None:
        report = await _apply(conn, (), facts_by_channel={}, pro_allowed=False)
        assert report.outcome is ApplyOutcome.NOTHING_TO_DO
        assert await load_current_setup(conn, guild_id=GUILD) == _state()

    async def test_everything_applied_is_complete(self, conn: aiosqlite.Connection) -> None:
        changes = (
            SetupChange(ChangeKind.EXTRACTION_ON, 1),
            SetupChange(ChangeKind.ONBOARDING_ON, 2),
        )
        report = await _apply(conn, changes, facts_by_channel=_all_ok(1, 2), pro_allowed=True)
        assert report.outcome is ApplyOutcome.COMPLETE
        assert await load_current_setup(conn, guild_id=GUILD) == _state(
            extraction={1}, onboarding=2
        )
        assert [result.status for result in report.results] == [ChangeStatus.APPLIED] * 2

    async def test_a_free_server_with_a_pro_change_writes_nothing_at_all(
        self, conn: aiosqlite.Connection
    ) -> None:
        mixed = (SetupChange(ChangeKind.EXTRACTION_OFF, 1), SetupChange(ChangeKind.PROACTIVE_ON, 2))
        report = await _apply(conn, mixed, facts_by_channel=_all_ok(1, 2), pro_allowed=False)
        assert report.outcome is ApplyOutcome.REFUSED_PRO
        assert report.results == ()
        assert await load_current_setup(conn, guild_id=GUILD) == _state()

    async def test_a_free_server_may_still_switch_things_off(
        self, conn: aiosqlite.Connection
    ) -> None:
        offs = (
            SetupChange(ChangeKind.EXTRACTION_OFF, 1),
            SetupChange(ChangeKind.DIGEST_OFF, 2, WEEKLY),
        )
        report = await _apply(conn, offs, facts_by_channel={}, pro_allowed=False)
        assert report.outcome is ApplyOutcome.COMPLETE
        assert await load_current_setup(conn, guild_id=GUILD) == _state()

    async def test_a_failed_write_rolls_back_the_batch(
        self, conn: aiosqlite.Connection, caplog: pytest.LogCaptureFixture
    ) -> None:
        first = SetupChange(ChangeKind.EXTRACTION_ON, 1)
        broken = SetupChange(ChangeKind.DIGEST_ON, 2, WEEKLY)
        last = SetupChange(ChangeKind.PROACTIVE_ON, 3)
        await conn.execute(
            "CREATE TEMP TRIGGER fail_save BEFORE INSERT ON digest_config "
            "BEGIN SELECT RAISE(ABORT, 'disk full'); END"
        )
        report = await _apply(
            conn,
            (first, broken, last),
            facts_by_channel=_all_ok(1, 2, 3),
            pro_allowed=True,
        )
        assert report.outcome is ApplyOutcome.PARTIAL
        assert [result.status for result in report.results] == [
            ChangeStatus.FAILED,
            ChangeStatus.FAILED,
            ChangeStatus.FAILED,
        ]
        assert await load_current_setup(conn, guild_id=GUILD) == _state()
        assert "disk full" not in caplog.text

    async def test_a_channel_that_lost_permission_before_apply_is_skipped(
        self, conn: aiosqlite.Connection
    ) -> None:
        change = SetupChange(ChangeKind.PROACTIVE_ON, 1)
        mute = ChannelFacts(is_text=True, can_view=True, can_send=False, can_embed=True)
        report = await _apply(conn, (change,), facts_by_channel={1: mute}, pro_allowed=True)
        assert report.outcome is ApplyOutcome.PARTIAL
        assert report.results[0].status is ChangeStatus.SKIPPED
        assert report.results[0].problems == (ChannelProblem.MISSING_SEND_MESSAGES,)
        assert await load_current_setup(conn, guild_id=GUILD) == _state()

    async def test_a_channel_deleted_before_apply_is_skipped(
        self, conn: aiosqlite.Connection
    ) -> None:
        change = SetupChange(ChangeKind.EXTRACTION_ON, 1)
        report = await _apply(conn, (change,), facts_by_channel={}, pro_allowed=True)
        assert report.results[0].problems == (ChannelProblem.NOT_FOUND,)
        assert await load_current_setup(conn, guild_id=GUILD) == _state()

    async def test_applied_lists_only_what_was_written(self, conn: aiosqlite.Connection) -> None:
        on = SetupChange(ChangeKind.EXTRACTION_ON, 1)
        skipped = SetupChange(ChangeKind.EXTRACTION_ON, 2)
        report = await _apply(conn, (on, skipped), facts_by_channel=_all_ok(1), pro_allowed=True)
        assert report.applied(ChangeKind.EXTRACTION_ON) == (on,)


class TestDatabase:
    async def test_an_untouched_server_reads_as_everything_off(
        self, conn: aiosqlite.Connection
    ) -> None:
        state = await load_current_setup(conn, guild_id=GUILD, channel_ids=[1, 2])
        assert state == _state(interval=DEFAULT_DIGEST_INTERVAL_SECONDS)

    async def test_reads_what_the_expert_commands_wrote(self, conn: aiosqlite.Connection) -> None:
        await set_extraction_enabled(
            conn, guild_id=GUILD, channel_id=1, enabled=True, updated_by_id=ADMIN
        )
        await set_extraction_enabled(
            conn, guild_id=GUILD, channel_id=2, enabled=False, updated_by_id=ADMIN
        )
        await set_channel_enabled(
            conn, guild_id=GUILD, channel_id=2, enabled=True, updated_by_id=ADMIN
        )
        await set_digest_config(
            conn,
            guild_id=GUILD,
            channel_id=3,
            interval_seconds=DAILY,
            enabled=True,
            updated_by_id=ADMIN,
        )
        await set_onboarding_config(
            conn, guild_id=GUILD, channel_id=4, enabled=True, updated_by_id=ADMIN
        )
        state = await load_current_setup(conn, guild_id=GUILD, channel_ids=[1, 2, 3, 4, 2])
        assert state == _state(
            extraction={1}, proactive={2}, digest=3, interval=DAILY, onboarding=4
        )

    async def test_a_switched_off_digest_reads_as_off_but_keeps_its_interval(
        self, conn: aiosqlite.Connection
    ) -> None:
        await set_digest_config(
            conn,
            guild_id=GUILD,
            channel_id=3,
            interval_seconds=DAILY,
            enabled=False,
            updated_by_id=ADMIN,
        )
        await set_onboarding_config(
            conn, guild_id=GUILD, channel_id=4, enabled=False, updated_by_id=ADMIN
        )
        state = await load_current_setup(conn, guild_id=GUILD, channel_ids=[])
        assert state.digest_channel_id is None
        assert state.digest_interval_seconds == DAILY
        assert state.onboarding_channel_id is None

    async def test_a_switch_in_a_channel_that_is_gone_is_neither_shown_nor_touched(
        self, conn: aiosqlite.Connection
    ) -> None:
        await set_extraction_enabled(
            conn, guild_id=GUILD, channel_id=99, enabled=True, updated_by_id=ADMIN
        )
        current = await load_current_setup(conn, guild_id=GUILD, channel_ids=[1])
        assert current.extraction_channel_ids == frozenset()
        desired = replace(current, extraction_channel_ids=frozenset({1}))
        await _apply(
            conn,
            compute_changes(current, desired),
            facts_by_channel=_all_ok(1),
            pro_allowed=True,
        )
        assert await is_extraction_enabled(conn, channel_id=99)

    async def test_a_full_round_trip_writes_through_the_existing_writers(
        self, conn: aiosqlite.Connection
    ) -> None:
        current = await load_current_setup(conn, guild_id=GUILD, channel_ids=[1, 2, 3, 4])
        desired = _state(extraction={1}, proactive={2}, digest=3, interval=DAILY, onboarding=4)
        report = await _apply(
            conn,
            compute_changes(current, desired),
            facts_by_channel=_all_ok(1, 2, 3, 4),
            pro_allowed=True,
        )
        assert report.outcome is ApplyOutcome.COMPLETE
        assert await load_current_setup(conn, guild_id=GUILD, channel_ids=[1, 2, 3, 4]) == desired
        digest = await get_digest_config(conn, guild_id=GUILD)
        assert digest is not None and digest.updated_by_id == ADMIN

        # The second run turns everything off again; the digest and onboarding
        # keep their channel, exactly as enabled:false does on the expert commands.
        report = await _apply(
            conn,
            compute_changes(desired, _state(interval=DAILY)),
            facts_by_channel={},
            pro_allowed=False,
        )
        assert report.outcome is ApplyOutcome.COMPLETE
        assert not await is_extraction_enabled(conn, channel_id=1)
        assert not await is_channel_enabled(conn, channel_id=2)
        digest = await get_digest_config(conn, guild_id=GUILD)
        onboarding = await get_onboarding_config(conn, guild_id=GUILD)
        assert digest is not None and (digest.channel_id, digest.digest_enabled) == (3, False)
        assert onboarding is not None and (
            onboarding.channel_id,
            onboarding.onboarding_enabled,
        ) == (4, False)

    async def test_a_closed_database_fails_every_change_without_raising(
        self, conn: aiosqlite.Connection
    ) -> None:
        await conn.close()
        report = await _apply(
            conn,
            (SetupChange(ChangeKind.EXTRACTION_ON, 1),),
            facts_by_channel=_all_ok(1),
            pro_allowed=True,
            db_closed=True,
        )
        assert report.outcome is ApplyOutcome.PARTIAL
        assert report.results[0].status is ChangeStatus.FAILED
