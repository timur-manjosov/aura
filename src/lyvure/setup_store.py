"""One atomic setup boundary for the wizard, dashboard and channel switches."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Final

import aiosqlite

from lyvure.billing.plan_gate import PlanGate, tiers_on
from lyvure.db.connection import connection_lock, write_transaction
from lyvure.db.digest_config import set_digest_config_locked
from lyvure.db.extraction_channel_config import set_extraction_channels_locked
from lyvure.db.guild_locale import set_locale_locked
from lyvure.db.onboarding_config import set_onboarding_config_locked
from lyvure.db.proactive_channel_config import set_proactive_channels_locked
from lyvure.plans.setup_rules import plan_for_setup
from lyvure.setup_flow import (
    DEFAULT_DIGEST_INTERVAL_SECONDS,
    ApplyOutcome,
    ApplyReport,
    ChangeKind,
    ChangeResult,
    ChangeStatus,
    ChannelFacts,
    ChannelProblem,
    Feature,
    PlanRefusal,
    SetupChange,
    SetupState,
    check_changes,
    plan_refusal,
    requires_pro,
)

logger = logging.getLogger(__name__)

_SNAPSHOT: Final = """
    SELECT 'extraction', channel_id, NULL FROM extraction_channel_config
    WHERE guild_id = ?1 AND extraction_enabled = 1
    UNION ALL SELECT 'proactive', channel_id, NULL FROM proactive_channel_config
    WHERE guild_id = ?1 AND proactive_enabled = 1
    UNION ALL SELECT 'digest', CASE WHEN digest_enabled THEN channel_id END, interval_seconds
    FROM digest_config WHERE guild_id = ?1
    UNION ALL SELECT 'onboarding', channel_id, NULL FROM onboarding_config
    WHERE guild_id = ?1 AND onboarding_enabled = 1
    UNION ALL SELECT 'locale', NULL, locale FROM guild_locale WHERE guild_id = ?1
"""


async def load_current_setup_locked(
    conn: aiosqlite.Connection, guild_id: int, restrict: frozenset[int] | None = None
) -> SetupState:
    """Read all switches at the same instant under the caller's lock.

    Notes
    -----
    Keep setup and its health checks in one writer turn. Release it
    before inspecting channel permissions.
    """
    extraction: set[int] = set()
    proactive: set[int] = set()
    digest = onboarding = locale = None
    interval = DEFAULT_DIGEST_INTERVAL_SECONDS
    for kind, channel_id, value in await conn.execute_fetchall(_SNAPSHOT, (guild_id,)):
        if kind == "locale":
            locale = value
        elif kind == "digest":
            digest, interval = channel_id, value
        elif kind == "onboarding":
            onboarding = channel_id
        elif restrict is None or channel_id in restrict:
            (extraction if kind == "extraction" else proactive).add(channel_id)
    return SetupState(
        frozenset(extraction), frozenset(proactive), digest, interval, onboarding, locale
    )


async def load_current_setup(
    conn: aiosqlite.Connection, *, guild_id: int, channel_ids: Iterable[int] | None = None
) -> SetupState:
    """Load one server in one indexed statement.

    Notes
    -----
    Work is linear in this server's configuration plus the optional filter.
    Setup and health retain missing channels so an admin can clear them.
    Other views can restrict the two switch sets to their visible channels.
    """
    restrict = None if channel_ids is None else frozenset(channel_ids)
    async with connection_lock(conn):
        return await load_current_setup_locked(conn, guild_id, restrict)


async def _persist(
    conn: aiosqlite.Connection, guild_id: int, actor_id: int, changes: tuple[SetupChange, ...]
) -> None:
    """Share the single-command writers, batching channel lists on the DB worker."""
    capture: list[tuple[int, bool]] = []
    proactive: list[tuple[int, bool]] = []
    for change in changes:
        enabled = change.leaves_feature_on
        if change.feature is Feature.EXTRACTION:
            capture.append((change.channel_id, enabled))
        elif change.feature is Feature.PROACTIVE:
            proactive.append((change.channel_id, enabled))
    await set_extraction_channels_locked(
        conn, guild_id=guild_id, changes=tuple(capture), updated_by_id=actor_id
    )
    await set_proactive_channels_locked(
        conn, guild_id=guild_id, changes=tuple(proactive), updated_by_id=actor_id
    )
    for change in changes:
        if change.feature is Feature.DIGEST:
            assert change.interval_seconds is not None
            await set_digest_config_locked(
                conn,
                guild_id=guild_id,
                channel_id=change.channel_id,
                interval_seconds=change.interval_seconds,
                enabled=change.leaves_feature_on,
                updated_by_id=actor_id,
            )
        elif change.feature is Feature.ONBOARDING:
            await set_onboarding_config_locked(
                conn,
                guild_id=guild_id,
                channel_id=change.channel_id,
                enabled=change.leaves_feature_on,
                updated_by_id=actor_id,
            )


def _refusal(
    gate: PlanGate, guild_id: int, current: SetupState, changes: tuple[SetupChange, ...]
) -> PlanRefusal | None:
    if not requires_pro(changes):
        return None
    if not tiers_on(gate):
        if not gate.allows_pro(guild_id):
            return PlanRefusal.FEATURE
        return None
    decision = plan_for_setup(gate, guild_id=guild_id, enabled=current.extraction_channel_ids)
    return plan_refusal(changes, decision.rules)


async def apply_setup(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    actor_id: int,
    gate: PlanGate,
    confirmed: tuple[SetupChange, ...],
    resolve: Callable[[set[int]], Mapping[int, ChannelFacts]],
    expected: SetupState,
    locale: str | None,
) -> ApplyReport:
    """Revalidate and save one admin decision across both setup surfaces.

    Parameters
    ----------
    expected
        Full setup shown to the admin. Only an explicit single-channel edit
        operates on the latest state directly and leaves the language alone.
    resolve
        Synchronous Discord cache lookup. Never do network I/O in this callback.
    locale
        Desired language after confirmation, or None to follow the server.

    Notes
    -----
    BEGIN IMMEDIATE serializes the revision comparison and plan decision with
    all writes, even on separate connections. A skipped target is reported.
    All accepted changes commit together or none do. Cancellation propagates
    through the transaction and cannot publish a success or a capture notice.
    """
    skipped: dict[SetupChange, tuple[ChannelProblem, ...]] = {}
    try:
        async with write_transaction(conn, immediate=True):
            current = await load_current_setup_locked(conn, guild_id)
            if current != expected:
                return ApplyReport(ApplyOutcome.STALE)
            language = current.locale != locale
            if not confirmed and not language:
                return ApplyReport(ApplyOutcome.NOTHING_TO_DO, saved=current)
            targets = {c.channel_id for c in confirmed if c.leaves_feature_on}
            checked = check_changes(confirmed, resolve(targets))
            skipped = {item.change: item.problems for item in checked.rejected}
            refused = _refusal(gate, guild_id, current, checked.accepted)
            if refused is not None:
                return ApplyReport(ApplyOutcome.REFUSED_PRO, plan_refusal=refused)
            await _persist(conn, guild_id, actor_id, checked.accepted)
            if language:
                await set_locale_locked(conn, guild_id=guild_id, actor_id=actor_id, locale=locale)
            after = await load_current_setup_locked(conn, guild_id)
    except Exception as exc:
        logger.warning("Setup transaction failed (%s)", type(exc).__name__)
        status = ChangeStatus.FAILED
        after, language = None, False
    else:
        status = ChangeStatus.APPLIED
    results = tuple(
        ChangeResult(change, ChangeStatus.SKIPPED, skipped[change])
        if change in skipped
        else ChangeResult(change, status)
        for change in confirmed
    )
    complete = not skipped and status is ChangeStatus.APPLIED
    return ApplyReport(
        ApplyOutcome.COMPLETE if complete else ApplyOutcome.PARTIAL,
        results,
        locale_changed=language,
        saved=after,
    )


async def configure_channel(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    actor_id: int,
    gate: PlanGate,
    channel_id: int,
    proactive: bool | None,
    extraction: bool | None,
) -> PlanRefusal | None:
    """Apply /lyvure-config as one patch against the current channel count.

    Notes
    -----
    This command addresses a Discord-resolved text channel directly. It
    cannot replace the wizard's full snapshot. Its quota check still needs
    the same writer lock as a concurrent wizard or another direct edit.
    """
    changes = tuple(
        SetupChange(on if switch else off, channel_id)
        for switch, on, off in (
            (proactive, ChangeKind.PROACTIVE_ON, ChangeKind.PROACTIVE_OFF),
            (extraction, ChangeKind.EXTRACTION_ON, ChangeKind.EXTRACTION_OFF),
        )
        if switch is not None
    )
    async with write_transaction(conn, immediate=True):
        current = await load_current_setup_locked(conn, guild_id)
        refused = _refusal(gate, guild_id, current, changes)
        if refused is None:
            await _persist(conn, guild_id, actor_id, changes)
        return refused


async def active_feature_counts(conn: aiosqlite.Connection, guild_ids: list[str]) -> dict[str, int]:
    """Count configured features across the small, authorized overview batch.

    Notes
    -----
    One statement and four indexed existence checks per server. No channel
    list, health calculation, cost scan or per-server I/O on the overview.
    """
    if not guild_ids:
        return {}
    values = ",".join("(?)" for _ in guild_ids)
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(
            f"""WITH requested(id) AS (VALUES {values})
            SELECT id,
                EXISTS(SELECT 1 FROM extraction_channel_config WHERE guild_id=requested.id AND extraction_enabled=1)
                + EXISTS(SELECT 1 FROM proactive_channel_config WHERE guild_id=requested.id AND proactive_enabled=1)
                + EXISTS(SELECT 1 FROM digest_config WHERE guild_id=requested.id AND digest_enabled=1)
                + EXISTS(SELECT 1 FROM onboarding_config WHERE guild_id=requested.id AND onboarding_enabled=1)
            FROM requested""",
            tuple(int(gid) for gid in guild_ids),
        )
    return {str(gid): int(enabled) for gid, enabled in rows}
