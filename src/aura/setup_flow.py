"""The setup assistant's logic, without Discord: state, steps, diff, checks, apply.

`/aura-setup` (aura.commands.setup) walks an admin through the four settings
that decide what Aura does in a server -- which channels it learns from, the
digest, the welcome summary for new members, and which channels it may answer
in unprompted -- and then shows the exact list of changes before anything is
written. Everything that decides *what* happens lives here, as immutable data
and pure functions, so it is verified without a Discord connection; the
command module only translates clicks into these calls and results into
messages.

Invariants
----------
* **Nothing the admin did not touch is written.** The desired state starts as
  a copy of the current one (`SetupState`), and `compute_changes` emits a
  change only where the two differ.
* **Nothing the admin did not confirm is written.** `apply_setup` writes only
  the changes it is handed -- the list the summary screen showed -- and a
  change whose channel fails its check is skipped, never widened.
* **The plan gate is all or nothing**, as in `/aura-config`: if any change
  would switch a Pro feature on and the server may not use Pro, nothing is
  written at all.
* **The existing writers are the only writers.** `DatabaseSetupWriter` calls
  `set_extraction_enabled`, `set_channel_enabled`, `set_digest_config` and
  `set_onboarding_config`, exactly as the four expert commands do; there is no
  second copy of any of them and no new table.
* **Every outcome is reported per change** (applied, skipped, failed), because
  four writers are four commits, not one transaction.

Imports: the four configuration modules of `aura.db` and `aura.digest.intervals`
only -- no Discord, no model, no i18n (the command module words everything).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import IntEnum, StrEnum
from typing import Final, Protocol

import aiosqlite

from aura.db.digest_config import get_digest_config, set_digest_config
from aura.db.extraction_channel_config import is_extraction_enabled, set_extraction_enabled
from aura.db.onboarding_config import get_onboarding_config, set_onboarding_config
from aura.db.proactive_channel_config import is_channel_enabled, set_channel_enabled
from aura.digest.intervals import DigestInterval

logger = logging.getLogger(__name__)

# Discord's own ceiling for one select menu (values and default values alike).
# A step whose current setting already names more channels than this cannot be
# shown truthfully in one menu, so it is offered read-only (see
# `step_is_editable`) rather than letting a submit drop the channels the menu
# could not show.
MAX_SELECTABLE_CHANNELS: Final = 25

# The cadence a digest starts with when none was ever stored: the same default
# /aura-digest uses when a moderator names a channel but no interval.
DEFAULT_DIGEST_INTERVAL_SECONDS: Final = int(DigestInterval.WEEKLY)


class Feature(StrEnum):
    """The four settings the assistant configures, one per screen."""

    EXTRACTION = "extraction"
    DIGEST = "digest"
    ONBOARDING = "onboarding"
    PROACTIVE = "proactive"


class SetupStep(IntEnum):
    """The assistant's screens, in the order an admin sees them."""

    LEARN = 0
    DIGEST = 1
    WELCOME = 2
    PROACTIVE = 3
    SUMMARY = 4


# Which feature each settings screen edits; SUMMARY edits none.
STEP_FEATURES: Final[Mapping[SetupStep, Feature]] = {
    SetupStep.LEARN: Feature.EXTRACTION,
    SetupStep.DIGEST: Feature.DIGEST,
    SetupStep.WELCOME: Feature.ONBOARDING,
    SetupStep.PROACTIVE: Feature.PROACTIVE,
}


class ChannelProblem(StrEnum):
    """Why a channel cannot take a setting that makes Aura read or post there."""

    NOT_FOUND = "not_found"
    NOT_TEXT = "not_text"
    MISSING_VIEW_CHANNEL = "view_channel"
    MISSING_SEND_MESSAGES = "send_messages"
    MISSING_EMBED_LINKS = "embed_links"


@dataclass(frozen=True)
class ChannelFacts:
    """What Discord says about one channel and Aura's permissions in it.

    Attributes
    ----------
    is_text
        Whether it is a text (or announcement) channel -- the channel type
        every expert command accepts. Voice, stage, forum, category and thread
        channels are not.
    can_view
        Aura has View Channel there.
    can_send
        Aura has Send Messages there.
    can_embed
        Aura has Embed Links there.
    """

    is_text: bool
    can_view: bool
    can_send: bool
    can_embed: bool


@dataclass(frozen=True)
class SetupState:
    """One server's four settings, as the assistant reads and edits them.

    Attributes
    ----------
    extraction_channel_ids
        Channels Aura learns facts from (automatic extraction on).
    proactive_channel_ids
        Channels Aura may answer in unprompted (proactive relief on).
    digest_channel_id
        Where the digest posts, or None when the digest is off.
    digest_interval_seconds
        The digest's cadence. Kept when the digest is off, so switching it back
        on offers the cadence it had.
    onboarding_channel_id
        Where a new member's summary posts, or None when onboarding is off.
    """

    extraction_channel_ids: frozenset[int]
    proactive_channel_ids: frozenset[int]
    digest_channel_id: int | None
    digest_interval_seconds: int
    onboarding_channel_id: int | None


class ChangeKind(StrEnum):
    """One concrete thing applying the assistant does."""

    EXTRACTION_ON = "extraction_on"
    EXTRACTION_OFF = "extraction_off"
    DIGEST_ON = "digest_on"
    DIGEST_UPDATE = "digest_update"
    DIGEST_OFF = "digest_off"
    ONBOARDING_ON = "onboarding_on"
    ONBOARDING_UPDATE = "onboarding_update"
    ONBOARDING_OFF = "onboarding_off"
    PROACTIVE_ON = "proactive_on"
    PROACTIVE_OFF = "proactive_off"


_KIND_FEATURES: Final[Mapping[ChangeKind, Feature]] = {
    ChangeKind.EXTRACTION_ON: Feature.EXTRACTION,
    ChangeKind.EXTRACTION_OFF: Feature.EXTRACTION,
    ChangeKind.DIGEST_ON: Feature.DIGEST,
    ChangeKind.DIGEST_UPDATE: Feature.DIGEST,
    ChangeKind.DIGEST_OFF: Feature.DIGEST,
    ChangeKind.ONBOARDING_ON: Feature.ONBOARDING,
    ChangeKind.ONBOARDING_UPDATE: Feature.ONBOARDING,
    ChangeKind.ONBOARDING_OFF: Feature.ONBOARDING,
    ChangeKind.PROACTIVE_ON: Feature.PROACTIVE,
    ChangeKind.PROACTIVE_OFF: Feature.PROACTIVE,
}

# The changes that leave a feature switched ON afterwards. These are the ones
# that need Pro (the rule every expert command applies: "leaving it on needs
# Pro, switching it off never does") and the ones whose channel is checked.
_KINDS_LEAVING_ON: Final[frozenset[ChangeKind]] = frozenset(
    {
        ChangeKind.EXTRACTION_ON,
        ChangeKind.DIGEST_ON,
        ChangeKind.DIGEST_UPDATE,
        ChangeKind.ONBOARDING_ON,
        ChangeKind.ONBOARDING_UPDATE,
        ChangeKind.PROACTIVE_ON,
    }
)

# What Aura needs in a channel for each feature to work there. Extraction only
# reads; the other three post embeds (digest, onboarding and proactive answers
# all go out as embeds, and without Embed Links Discord strips them to nothing).
_POSTING_PERMISSIONS: Final = (
    ChannelProblem.MISSING_VIEW_CHANNEL,
    ChannelProblem.MISSING_SEND_MESSAGES,
    ChannelProblem.MISSING_EMBED_LINKS,
)
_REQUIRED_PERMISSIONS: Final[Mapping[Feature, tuple[ChannelProblem, ...]]] = {
    Feature.EXTRACTION: (ChannelProblem.MISSING_VIEW_CHANNEL,),
    Feature.DIGEST: _POSTING_PERMISSIONS,
    Feature.ONBOARDING: _POSTING_PERMISSIONS,
    Feature.PROACTIVE: _POSTING_PERMISSIONS,
}


@dataclass(frozen=True)
class SetupChange:
    """One change the summary screen lists and applying performs.

    Attributes
    ----------
    kind
        What happens.
    channel_id
        The channel it happens in. For DIGEST_OFF and ONBOARDING_OFF this is the
        channel the setting keeps (switching off never forgets the channel, as
        with `enabled:false` on the expert commands).
    interval_seconds
        The digest cadence written by a DIGEST_* change; None otherwise.
    """

    kind: ChangeKind
    channel_id: int
    interval_seconds: int | None = None

    @property
    def feature(self) -> Feature:
        """Return the feature this change configures."""
        return _KIND_FEATURES[self.kind]

    @property
    def leaves_feature_on(self) -> bool:
        """Report whether the feature is on after this change (so it needs Pro)."""
        return self.kind in _KINDS_LEAVING_ON


@dataclass(frozen=True)
class RejectedChange:
    """A change left out because its channel cannot take it.

    Attributes
    ----------
    change
        The change that will not be applied.
    problems
        Every reason, in a stable order (a missing permission is named).
    """

    change: SetupChange
    problems: tuple[ChannelProblem, ...]


@dataclass(frozen=True)
class CheckedChanges:
    """Changes split into those that will be applied and those that cannot be.

    Attributes
    ----------
    accepted
        Changes whose channel passed its check, in `compute_changes` order.
    rejected
        Changes left out, each with its reasons.
    """

    accepted: tuple[SetupChange, ...]
    rejected: tuple[RejectedChange, ...]


class ChangeStatus(StrEnum):
    """What happened to one change when the admin pressed Apply."""

    APPLIED = "applied"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class ChangeResult:
    """The outcome of one change.

    Attributes
    ----------
    change
        The change.
    status
        Applied, skipped (its channel failed the check) or failed (the write
        raised).
    problems
        For a skipped change, why; empty otherwise.
    """

    change: SetupChange
    status: ChangeStatus
    problems: tuple[ChannelProblem, ...] = ()


class PlanRefusal(StrEnum):
    """Why the plan refused a setup (Stufe 6a); both are reported as REFUSED_PRO."""

    FEATURE = "feature"
    CAPTURE_LIMIT = "capture_limit"


@dataclass(frozen=True)
class SetupPlanRules:
    """What the guild's plan allows the setup to switch on (PLAN_TIERS_ENABLED on).

    Attributes
    ----------
    allowed_features
        The features the plan includes.
    capture_channel_limit
        The most channels capture may be on in, or None for no limit.
    enabled_capture_channels
        The channels capture is on in right now.
    """

    allowed_features: frozenset[Feature]
    capture_channel_limit: int | None
    enabled_capture_channels: frozenset[int]


def plan_refusal(changes: Iterable[SetupChange], rules: SetupPlanRules) -> PlanRefusal | None:
    """Return why the plan refuses a set of changes, or None when it allows them.

    Parameters
    ----------
    changes
        The changes to apply.
    rules
        The plan's rules.

    Returns
    -------
    PlanRefusal or None
        FEATURE when a change leaves a feature on that the plan does not
        include; CAPTURE_LIMIT when the changes switch capture on in a channel
        and capture would afterwards be on in more channels than the plan
        allows. Switching off is never refused, and neither is a set of changes
        that adds no capture channel -- a guild over its limit after a
        downgrade keeps its settings and can still change the others.
    """
    change_list = list(changes)
    if any(
        change.leaves_feature_on and change.feature not in rules.allowed_features
        for change in change_list
    ):
        return PlanRefusal.FEATURE
    if rules.capture_channel_limit is None:
        return None
    switched_on = {c.channel_id for c in change_list if c.kind is ChangeKind.EXTRACTION_ON}
    switched_off = {c.channel_id for c in change_list if c.kind is ChangeKind.EXTRACTION_OFF}
    if not switched_on - rules.enabled_capture_channels:
        return None
    after = (rules.enabled_capture_channels - switched_off) | switched_on
    if len(after) > rules.capture_channel_limit:
        return PlanRefusal.CAPTURE_LIMIT
    return None


class ApplyOutcome(StrEnum):
    """The overall result the assistant's last screen reports."""

    NOTHING_TO_DO = "nothing_to_do"
    REFUSED_PRO = "refused_pro"
    COMPLETE = "complete"
    PARTIAL = "partial"


@dataclass(frozen=True)
class ApplyReport:
    """Everything applying did, change by change.

    Attributes
    ----------
    outcome
        COMPLETE only when every change was applied; PARTIAL when any was
        skipped or failed; REFUSED_PRO when nothing was written because of the
        plan; NOTHING_TO_DO when there was nothing to write.
    results
        One entry per change handed in, in order; empty for REFUSED_PRO and
        NOTHING_TO_DO.
    """

    outcome: ApplyOutcome
    results: tuple[ChangeResult, ...] = ()
    plan_refusal: PlanRefusal | None = None

    def applied(self, kind: ChangeKind) -> tuple[SetupChange, ...]:
        """Return the changes of one kind that were applied.

        Parameters
        ----------
        kind
            The kind to select.

        Returns
        -------
        tuple[SetupChange, ...]
            In application order.
        """
        return tuple(
            result.change
            for result in self.results
            if result.status is ChangeStatus.APPLIED and result.change.kind is kind
        )


class SetupWriter(Protocol):
    """Writes one change. Implemented by `DatabaseSetupWriter`; faked in tests."""

    async def write(self, change: SetupChange) -> None:
        """Persist one change, raising on failure."""
        ...


# --- reading -----------------------------------------------------------------


async def load_current_setup(
    conn: aiosqlite.Connection, *, guild_id: int, channel_ids: Iterable[int]
) -> SetupState:
    """Read a server's current settings through the existing read functions.

    Parameters
    ----------
    conn
        The main database.
    guild_id
        The server.
    channel_ids
        The server's text channels. Per-channel switches are read for these
        channels only.

    Returns
    -------
    SetupState
        The settings as they are now. A digest or onboarding row that exists but
        is switched off reads as off (channel None); the digest's stored cadence
        is kept either way.

    Notes
    -----
    Per-channel switches are read with `is_extraction_enabled` and
    `is_channel_enabled`, one indexed lookup per channel, rather than with a new
    guild-wide query: the assistant then reads exactly what the live pipeline
    reads, and no second definition of "this channel is on" exists. A switch
    left on in a channel that no longer exists is not shown and not touched.
    """
    unique_ids = sorted(set(channel_ids))
    extraction = frozenset(
        [cid for cid in unique_ids if await is_extraction_enabled(conn, channel_id=cid)]
    )
    proactive = frozenset(
        [cid for cid in unique_ids if await is_channel_enabled(conn, channel_id=cid)]
    )
    digest = await get_digest_config(conn, guild_id=guild_id)
    onboarding = await get_onboarding_config(conn, guild_id=guild_id)
    return SetupState(
        extraction_channel_ids=extraction,
        proactive_channel_ids=proactive,
        digest_channel_id=digest.channel_id if digest and digest.digest_enabled else None,
        digest_interval_seconds=(
            digest.interval_seconds if digest is not None else DEFAULT_DIGEST_INTERVAL_SECONDS
        ),
        onboarding_channel_id=(
            onboarding.channel_id if onboarding and onboarding.onboarding_enabled else None
        ),
    )


# --- editing -------------------------------------------------------------------


def step_is_editable(current: SetupState, step: SetupStep) -> bool:
    """Report whether a screen can show, and so edit, the current setting.

    Parameters
    ----------
    current
        The settings as read.
    step
        The screen.

    Returns
    -------
    bool
        False only for a multi-channel screen whose current setting names more
        than `MAX_SELECTABLE_CHANNELS` channels.

    Notes
    -----
    A select menu can preselect at most 25 channels. Showing 25 of 30 and then
    treating the submit as "the full list" would switch five channels off that
    the admin never saw; such a screen is read-only, and `/aura-config` stays the
    way to change those channels one by one.
    """
    if step is SetupStep.LEARN:
        return len(current.extraction_channel_ids) <= MAX_SELECTABLE_CHANNELS
    if step is SetupStep.PROACTIVE:
        return len(current.proactive_channel_ids) <= MAX_SELECTABLE_CHANNELS
    return True


def accept_channel_selection(
    selected_ids: Iterable[int], *, max_channels: int = MAX_SELECTABLE_CHANNELS
) -> frozenset[int] | None:
    """Turn a select menu's submitted channels into a set, refusing an oversized one.

    Parameters
    ----------
    selected_ids
        The channel IDs Discord submitted; duplicates collapse.
    max_channels
        The most the menu allows.

    Returns
    -------
    frozenset[int] or None
        The distinct IDs, or None when there are more than `max_channels` --
        a submit Discord's own menu cannot produce, so it is ignored rather than
        trimmed to some arbitrary subset.
    """
    distinct = frozenset(selected_ids)
    if len(distinct) > max_channels:
        return None
    return distinct


def keep_current(desired: SetupState, current: SetupState, step: SetupStep) -> SetupState:
    """Reset one screen's part of the desired state to the current one (Skip).

    Parameters
    ----------
    desired
        The state the admin has built so far.
    current
        The settings as read.
    step
        The screen being skipped. SUMMARY changes nothing.

    Returns
    -------
    SetupState
        `desired`, with that screen's fields taken from `current`.
    """
    if step is SetupStep.LEARN:
        return replace(desired, extraction_channel_ids=current.extraction_channel_ids)
    if step is SetupStep.DIGEST:
        return replace(
            desired,
            digest_channel_id=current.digest_channel_id,
            digest_interval_seconds=current.digest_interval_seconds,
        )
    if step is SetupStep.WELCOME:
        return replace(desired, onboarding_channel_id=current.onboarding_channel_id)
    if step is SetupStep.PROACTIVE:
        return replace(desired, proactive_channel_ids=current.proactive_channel_ids)
    return desired


def next_step(step: SetupStep) -> SetupStep:
    """Return the screen after `step`; SUMMARY is the last."""
    return SetupStep(min(step + 1, SetupStep.SUMMARY))


def previous_step(step: SetupStep) -> SetupStep:
    """Return the screen before `step`; LEARN is the first."""
    return SetupStep(max(step - 1, SetupStep.LEARN))


# --- the diff ------------------------------------------------------------------


def _channel_set_changes(
    current: frozenset[int], desired: frozenset[int], *, on: ChangeKind, off: ChangeKind
) -> list[SetupChange]:
    turned_on = [SetupChange(on, cid) for cid in sorted(desired - current)]
    turned_off = [SetupChange(off, cid) for cid in sorted(current - desired)]
    return turned_on + turned_off


def _digest_changes(current: SetupState, desired: SetupState) -> list[SetupChange]:
    if desired.digest_channel_id is None:
        if current.digest_channel_id is None:
            return []
        return [
            SetupChange(
                ChangeKind.DIGEST_OFF,
                current.digest_channel_id,
                current.digest_interval_seconds,
            )
        ]
    if current.digest_channel_id is None:
        kind = ChangeKind.DIGEST_ON
    elif (
        current.digest_channel_id != desired.digest_channel_id
        or current.digest_interval_seconds != desired.digest_interval_seconds
    ):
        kind = ChangeKind.DIGEST_UPDATE
    else:
        return []
    return [SetupChange(kind, desired.digest_channel_id, desired.digest_interval_seconds)]


def _onboarding_changes(current: SetupState, desired: SetupState) -> list[SetupChange]:
    if desired.onboarding_channel_id == current.onboarding_channel_id:
        return []
    if desired.onboarding_channel_id is None:
        assert current.onboarding_channel_id is not None  # they differ
        return [SetupChange(ChangeKind.ONBOARDING_OFF, current.onboarding_channel_id)]
    kind = (
        ChangeKind.ONBOARDING_ON
        if current.onboarding_channel_id is None
        else ChangeKind.ONBOARDING_UPDATE
    )
    return [SetupChange(kind, desired.onboarding_channel_id)]


def compute_changes(current: SetupState, desired: SetupState) -> tuple[SetupChange, ...]:
    """Return the concrete changes that turn `current` into `desired`.

    Parameters
    ----------
    current
        The settings as read.
    desired
        The settings the admin chose.

    Returns
    -------
    tuple[SetupChange, ...]
        In screen order (learning, digest, welcome, proactive), and within a
        screen switches on before switches off, each by channel ID. Empty when
        nothing differs.

    Notes
    -----
    Pure and deterministic: the summary screen and the apply step both see this
    exact list, so what the admin confirms is what is written.
    """
    changes: list[SetupChange] = []
    changes += _channel_set_changes(
        current.extraction_channel_ids,
        desired.extraction_channel_ids,
        on=ChangeKind.EXTRACTION_ON,
        off=ChangeKind.EXTRACTION_OFF,
    )
    changes += _digest_changes(current, desired)
    changes += _onboarding_changes(current, desired)
    changes += _channel_set_changes(
        current.proactive_channel_ids,
        desired.proactive_channel_ids,
        on=ChangeKind.PROACTIVE_ON,
        off=ChangeKind.PROACTIVE_OFF,
    )
    return tuple(changes)


def requires_pro(changes: Iterable[SetupChange]) -> bool:
    """Report whether any change would leave a Pro feature switched on.

    Parameters
    ----------
    changes
        The changes to apply.

    Returns
    -------
    bool
        True if at least one change leaves its feature on. All four features
        the assistant configures are Pro features.
    """
    return any(change.leaves_feature_on for change in changes)


# --- the channel check -----------------------------------------------------------


def channel_problems(facts: ChannelFacts | None, feature: Feature) -> tuple[ChannelProblem, ...]:
    """Return why a channel cannot take a feature, or nothing when it can.

    Parameters
    ----------
    facts
        What Discord says about the channel, or None when it does not exist (any
        more) in this server.
    feature
        The feature to switch on there.

    Returns
    -------
    tuple[ChannelProblem, ...]
        NOT_FOUND or NOT_TEXT alone, or every missing permission the feature
        needs, in a stable order; empty when the channel is fine.
    """
    if facts is None:
        return (ChannelProblem.NOT_FOUND,)
    if not facts.is_text:
        return (ChannelProblem.NOT_TEXT,)
    granted = {
        ChannelProblem.MISSING_VIEW_CHANNEL: facts.can_view,
        ChannelProblem.MISSING_SEND_MESSAGES: facts.can_send,
        ChannelProblem.MISSING_EMBED_LINKS: facts.can_embed,
    }
    return tuple(
        permission for permission in _REQUIRED_PERMISSIONS[feature] if not granted[permission]
    )


def check_changes(
    changes: Iterable[SetupChange], facts_by_channel: Mapping[int, ChannelFacts]
) -> CheckedChanges:
    """Split changes into those that can be applied and those that cannot.

    Parameters
    ----------
    changes
        From `compute_changes`.
    facts_by_channel
        What Discord says about each channel; a channel missing here does not
        exist in the server.

    Returns
    -------
    CheckedChanges
        A change that switches something off is always accepted -- it needs no
        permission and must work even for a deleted channel. A change that
        leaves a feature on is accepted only when its channel has no problem.
    """
    accepted: list[SetupChange] = []
    rejected: list[RejectedChange] = []
    for change in changes:
        if not change.leaves_feature_on:
            accepted.append(change)
            continue
        problems = channel_problems(facts_by_channel.get(change.channel_id), change.feature)
        if problems:
            rejected.append(RejectedChange(change, problems))
        else:
            accepted.append(change)
    return CheckedChanges(accepted=tuple(accepted), rejected=tuple(rejected))


# --- applying --------------------------------------------------------------------


async def apply_setup(
    confirmed: tuple[SetupChange, ...],
    *,
    facts_by_channel: Mapping[int, ChannelFacts],
    pro_allowed: bool,
    writer: SetupWriter,
    plan_rules: SetupPlanRules | None = None,
) -> ApplyReport:
    """Write the confirmed changes, re-checking every channel first.

    Parameters
    ----------
    confirmed
        Exactly the changes the summary screen showed as "will be applied".
    facts_by_channel
        A fresh reading of each channel, taken at the moment Apply was pressed.
    pro_allowed
        The plan gate's answer at that same moment.
    writer
        Performs each write.
    plan_rules
        Stufe 6a: the plan's rules, or None (the default, and always with
        PLAN_TIERS_ENABLED off) for the two-plan rule `pro_allowed` decides.
        Given, they replace `pro_allowed`.

    Returns
    -------
    ApplyReport
        REFUSED_PRO with no results when a confirmed change needs Pro and
        `pro_allowed` is False, or when `plan_rules` refuse the changes (the
        reason in `plan_refusal`) -- nothing was written. Otherwise one result per
        confirmed change: SKIPPED when its channel no longer passes the check,
        FAILED when the write raised, APPLIED otherwise.

    Notes
    -----
    The plan is decided before the first write, so a mixed list on a Free
    server changes nothing rather than its "off" half (the `/aura-config` rule).
    A failed write does not stop the others: each is its own commit, and
    reporting precisely what was and was not saved is more honest than an
    undo that could fail too. Only the exception's type reaches the log.
    """
    if not confirmed:
        return ApplyReport(ApplyOutcome.NOTHING_TO_DO)
    if plan_rules is not None:
        refused = plan_refusal(confirmed, plan_rules)
        if refused is not None:
            return ApplyReport(ApplyOutcome.REFUSED_PRO, plan_refusal=refused)
    elif requires_pro(confirmed) and not pro_allowed:
        return ApplyReport(ApplyOutcome.REFUSED_PRO)
    checked = check_changes(confirmed, facts_by_channel)
    problems_by_change = {rejected.change: rejected.problems for rejected in checked.rejected}
    results: list[ChangeResult] = []
    for change in confirmed:
        problems = problems_by_change.get(change)
        if problems is not None:
            results.append(ChangeResult(change, ChangeStatus.SKIPPED, problems))
            continue
        try:
            await writer.write(change)
        except Exception as exc:
            logger.warning(
                "Setup could not apply a %s change: %s", change.kind.value, type(exc).__name__
            )
            results.append(ChangeResult(change, ChangeStatus.FAILED))
            continue
        results.append(ChangeResult(change, ChangeStatus.APPLIED))
    all_applied = all(result.status is ChangeStatus.APPLIED for result in results)
    return ApplyReport(
        ApplyOutcome.COMPLETE if all_applied else ApplyOutcome.PARTIAL, tuple(results)
    )


class DatabaseSetupWriter:
    """Writes setup changes through the four existing configuration writers.

    Parameters
    ----------
    conn
        The main database.
    guild_id
        The server being configured.
    actor_id
        The admin applying the changes, recorded as `updated_by_id` like every
        expert command records its moderator.
    """

    def __init__(self, conn: aiosqlite.Connection, *, guild_id: int, actor_id: int) -> None:
        self._conn = conn
        self._guild_id = guild_id
        self._actor_id = actor_id

    async def write(self, change: SetupChange) -> None:
        """Persist one change with the writer its expert command uses.

        Parameters
        ----------
        change
            The change.

        Returns
        -------
        None

        Raises
        ------
        Exception
            Whatever the underlying writer raises; `apply_setup` reports it.
        """
        feature = change.feature
        enabled = change.leaves_feature_on
        if feature is Feature.EXTRACTION:
            await set_extraction_enabled(
                self._conn,
                guild_id=self._guild_id,
                channel_id=change.channel_id,
                enabled=enabled,
                updated_by_id=self._actor_id,
            )
        elif feature is Feature.PROACTIVE:
            await set_channel_enabled(
                self._conn,
                guild_id=self._guild_id,
                channel_id=change.channel_id,
                enabled=enabled,
                updated_by_id=self._actor_id,
            )
        elif feature is Feature.DIGEST:
            assert change.interval_seconds is not None  # every DIGEST_* change carries one
            await set_digest_config(
                self._conn,
                guild_id=self._guild_id,
                channel_id=change.channel_id,
                interval_seconds=change.interval_seconds,
                enabled=enabled,
                updated_by_id=self._actor_id,
            )
        else:
            await set_onboarding_config(
                self._conn,
                guild_id=self._guild_id,
                channel_id=change.channel_id,
                enabled=enabled,
                updated_by_id=self._actor_id,
            )
