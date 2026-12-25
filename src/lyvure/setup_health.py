"""Private server checks shared by Discord and the dashboard.

Notes
-----
Return only closed reason codes and configured channel IDs. The check never
makes a model or Discord call, claims a slot, changes a pause or emits an
operator alarm. Each read is observational, never permission to act later.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

import aiosqlite
import discord

from lyvure.billing.entitlement import PlanTier
from lyvure.billing.plan_gate import PlanGate
from lyvure.config import AnswerFormat, ModelComponent, Settings
from lyvure.db.ask_state import count_month_locked
from lyvure.db.connection import connection_lock, utc_day
from lyvure.db.cross_guild_budget import Ledger, blocked_ledgers_locked, ledger_count
from lyvure.db.guild_locale import effective_locale
from lyvure.db.onboarding_state import count_welcome_locked
from lyvure.db.proactive_state import count_escalations_locked
from lyvure.i18n import SUPPORTED_LOCALES
from lyvure.plans.calendar import month_window
from lyvure.plans.capture import review_pause_locked, running_channels
from lyvure.plans.cost_brake import free_brake_locked, month_above_line_locked
from lyvure.plans.notices import private_target
from lyvure.plans.setup_rules import SetupPlan, plan_for_setup
from lyvure.setup_discord import read_channel_facts
from lyvure.setup_flow import ChannelFacts, Feature, SetupState


class Issue(StrEnum):
    """Stable identifiers. Both clients translate these with health_* keys."""

    NO_CHANNELS = "no_channels"
    NO_FACTS = "no_facts"
    LOCALE = "locale"
    MISSING = "missing"
    ARCHIVED = "archived"
    VIEW = "view"
    HISTORY = "history"
    SEND = "send"
    EMBED = "embed"
    THREADS = "threads"
    CONTENT = "content"
    MEMBERS = "members"
    CAPTURE_OFF = "capture_off"
    ASK_OFF = "ask_off"
    PROACTIVE_OFF = "proactive_off"
    PLAN_CAPTURE = "plan_capture"
    PLAN_PROACTIVE = "plan_proactive"
    PLAN_DIGEST = "plan_digest"
    DIGEST_FAILED = "digest_failed"
    DIGEST_UNCONFIRMED = "digest_unconfirmed"
    PLAN_WELCOME = "plan_welcome"
    WELCOME_FAILED = "welcome_failed"
    WELCOME_UNCONFIRMED = "welcome_unconfirmed"
    CAPTURE_LIMIT = "capture_limit"
    REVIEW = "review"
    MONTH_BRAKE = "month_brake"
    MONTH_LIMIT = "month_limit"
    ASK_DAY = "ask_day"
    CAPTURE_DAY = "capture_day"
    PROACTIVE_DAY = "proactive_day"
    WELCOME_DAY = "welcome_day"
    ASK_BUDGET = "ask_budget"
    CAPTURE_BUDGET = "capture_budget"
    PROACTIVE_BUDGET = "proactive_budget"
    NOTICES = "notices"


@dataclass(frozen=True)
class ServerHealth:
    """One bounded group per cause, without channel names or member data."""

    language: str
    issues: dict[Issue, tuple[int, ...]]
    review_days: int
    show_thread_hint: bool

    @property
    def ready(self) -> bool:
        return not self.issues

    def payload(self) -> dict[str, object]:
        """Serialize identifiers losslessly for the JavaScript client."""
        return {
            "language": self.language,
            "issues": {
                issue.value: [str(cid) for cid in ids] for issue, ids in self.issues.items()
            },
            "review_days": self.review_days,
            "show_thread_hint": self.show_thread_hint,
        }


def _posting(state: SetupState) -> set[int]:
    return set(state.proactive_channel_ids) | {
        cid for cid in (state.digest_channel_id, state.onboarding_channel_id) if cid is not None
    }


def configured_channels(state: SetupState) -> set[int]:
    """Include stale references so a manager can see and remove them."""
    return _posting(state) | state.extraction_channel_ids


def _permissions(
    state: SetupState, settings: Settings, channels: Mapping[int, ChannelFacts]
) -> dict[Issue, tuple[int, ...]]:
    """Group missing permissions for each actual use, in one pass before sorting IDs."""
    groups: dict[Issue, list[int]] = defaultdict(list)
    posting = _posting(state)
    for cid in configured_channels(state):
        facts = channels.get(cid)
        if facts is not None and facts.archived:
            groups[Issue.ARCHIVED].append(cid)
        elif facts is None or not facts.is_text:
            groups[Issue.MISSING].append(cid)
        else:
            if not facts.can_view:
                groups[Issue.VIEW].append(cid)
            if cid in state.extraction_channel_ids and not facts.can_read_history:
                groups[Issue.HISTORY].append(cid)
            notice = settings.privacy_info_enabled and cid in state.extraction_channel_ids
            if (cid in posting or notice) and not facts.can_send:
                groups[Issue.SEND].append(cid)
            if cid in posting and not facts.can_embed:
                groups[Issue.EMBED].append(cid)
            if (
                settings.proactive_follow_threads
                and cid in state.proactive_channel_ids
                and not facts.can_send_in_threads
            ):
                groups[Issue.THREADS].append(cid)
    return {reason: tuple(sorted(ids)) for reason, ids in groups.items()}


def _features(state: SetupState, settings: Settings, intents: discord.Intents) -> set[Issue]:
    problems: set[Issue] = set()
    if not state.extraction_channel_ids and not state.proactive_channel_ids:
        problems.add(Issue.NO_CHANNELS)
    if not intents.message_content or not intents.guild_messages:
        problems.add(Issue.CONTENT)
    if not intents.members and state.onboarding_channel_id is not None:
        problems.add(Issue.MEMBERS)
    check = settings.is_llm_configured(ModelComponent.ANSWER_V2_CHECK)
    v2 = settings.answer_format is AnswerFormat.V2
    if not settings.is_llm_configured(
        ModelComponent.ANSWER_V2 if v2 else ModelComponent.SYNTHESIS
    ) or (v2 and not check):
        problems.add(Issue.ASK_OFF)
    if state.proactive_channel_ids and (
        not settings.is_llm_configured(ModelComponent.PROACTIVE)
        or (settings.proactive_answer_format is AnswerFormat.V2 and not check)
    ):
        problems.add(Issue.PROACTIVE_OFF)
    if state.extraction_channel_ids and not settings.is_llm_configured(ModelComponent.EXTRACTION):
        problems.add(Issue.CAPTURE_OFF)
    return problems


async def _pauses_locked(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    gate: PlanGate,
    settings: Settings,
    state: SetupState,
    now: datetime,
    decision: SetupPlan,
) -> dict[Issue, tuple[int, ...]]:
    """Read the same UTC counters, caps and projected-call rules used at admission."""
    day = utc_day(now)
    plan, rules, limits = decision.plan, decision.rules, decision.limits
    problems: dict[Issue, tuple[int, ...]] = {}
    for feature, configured, code in (
        (Feature.EXTRACTION, bool(state.extraction_channel_ids), Issue.PLAN_CAPTURE),
        (Feature.PROACTIVE, bool(state.proactive_channel_ids), Issue.PLAN_PROACTIVE),
        (Feature.DIGEST, state.digest_channel_id is not None, Issue.PLAN_DIGEST),
        (Feature.ONBOARDING, state.onboarding_channel_id is not None, Issue.PLAN_WELCOME),
    ):
        if configured and feature not in rules.allowed_features:
            problems[code] = ()
    blocked = await blocked_ledgers_locked(conn, day=day, budget=settings)
    [(asks, batches)] = await conn.execute_fetchall(
        f"SELECT {ledger_count(Ledger.ASK)}, {ledger_count(Ledger.EXTRACTION)}",
        {"guild": guild_id, "day": day},
    )
    daily = settings.ask_daily_cap_pro if plan.is_pro else settings.ask_daily_cap_free
    capture = settings.extraction_daily_cap
    if limits is not None:
        daily = limits.daily_answers
        capture = limits.capture_daily_batches
        enabled = state.extraction_channel_ids
        paused = enabled.difference(running_channels(tuple(enabled), limits.capture_channels))
        if paused:
            problems[Issue.CAPTURE_LIMIT] = tuple(sorted(paused))
        if limits.tier is PlanTier.FREE:
            if enabled and await review_pause_locked(
                conn, guild_id=guild_id, now=now, days=settings.plan_free_review_pause_days
            ):
                problems[Issue.REVIEW] = ()
            if await free_brake_locked(
                conn,
                gate,
                limits=limits,
                budget_usd=settings.free_global_daily_budget_usd,
                now=now,
            ):
                problems[Issue.ASK_BUDGET] = ()
        if await month_above_line_locked(
            conn, guild_id=guild_id, settings=settings, limits=limits, now=now
        ):
            problems[Issue.MONTH_BRAKE] = ()
        window = month_window(now)
        if (
            await count_month_locked(
                conn, guild_id=guild_id, first_day=window.first_day, last_day=window.last_day
            )
            >= limits.monthly_answers
        ):
            problems[Issue.MONTH_LIMIT] = ()
    if Ledger.ASK in blocked:
        problems[Issue.ASK_BUDGET] = ()
    if asks >= daily:
        problems[Issue.ASK_DAY] = ()
    if state.extraction_channel_ids:
        if Ledger.EXTRACTION in blocked:
            problems[Issue.CAPTURE_BUDGET] = ()
        if batches >= capture:
            problems[Issue.CAPTURE_DAY] = ()
    if state.proactive_channel_ids:
        if Ledger.PROACTIVE in blocked:
            problems[Issue.PROACTIVE_BUDGET] = ()
        if (
            await count_escalations_locked(conn, guild_id=guild_id, day=day)
            >= settings.proactive_daily_cap
        ):
            problems[Issue.PROACTIVE_DAY] = ()
    if (
        state.onboarding_channel_id is not None
        and await count_welcome_locked(conn, guild_id=guild_id, day=day)
        >= settings.onboarding_daily_cap
    ):
        problems[Issue.WELCOME_DAY] = ()
    return problems


@dataclass(frozen=True, slots=True)
class HealthReadings:
    """One server's private status before channel permission projection."""

    has_facts: bool
    notice_id: int | None
    digest_status: str | None
    welcome_status: str | None
    pauses: Mapping[Issue, tuple[int, ...]]


async def read_health_locked(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    gate: PlanGate,
    state: SetupState,
    settings: Settings,
    now: datetime,
    decision: SetupPlan,
) -> HealthReadings:
    """Collect all health readings under the caller's connection lock.

    Notes
    -----
    The dashboard can read switches and counters in one turn. No permission
    calculation or channel traversal should delay a queued writer.
    """
    [(exists, notice_id, digest_status, welcome_status)] = await conn.execute_fetchall(
        """SELECT EXISTS(SELECT 1 FROM facts WHERE guild_id = :guild AND status = 'active'),
                  (SELECT channel_id FROM plan_notices WHERE guild_id = :guild),
                  (SELECT CASE WHEN delivery_pending = 1 THEN 'unconfirmed' ELSE outcome END
                   FROM digest_runs WHERE guild_id = :guild AND channel_id = :digest
                   ORDER BY id DESC LIMIT 1),
                  (SELECT delivery_state FROM onboarding_sends
                   WHERE guild_id = :guild ORDER BY id DESC LIMIT 1)""",
        {"guild": guild_id, "digest": state.digest_channel_id},
    )
    pauses = await _pauses_locked(
        conn,
        guild_id=guild_id,
        gate=gate,
        settings=settings,
        state=state,
        now=now,
        decision=decision,
    )
    return HealthReadings(bool(exists), notice_id, digest_status, welcome_status, pauses)


async def server_health(
    conn: aiosqlite.Connection,
    *,
    gate: PlanGate,
    guild: discord.Guild,
    state: SetupState,
    settings: Settings,
    intents: discord.Intents,
    now: datetime,
    channels: Mapping[int, ChannelFacts] | None = None,
    decision: SetupPlan | None = None,
    readings: HealthReadings | None = None,
) -> ServerHealth:
    """Inspect one server with bounded database round trips and no network I/O.

    Notes
    -----
    Read the gateway's requested intents. Discord does not expose a developer
    portal switch here. Check stored facts by existence on the status index,
    never by fetching content, author IDs or embedding blobs. The web channel
    list shares its permission snapshot with this check.
    """
    if decision is None:
        decision = plan_for_setup(gate, guild_id=guild.id, enabled=state.extraction_channel_ids)
    language = effective_locale(state.locale, guild.preferred_locale)
    general = _features(state, settings, intents)
    if (
        state.locale if state.locale is not None else str(guild.preferred_locale)
    ) not in SUPPORTED_LOCALES:
        general.add(Issue.LOCALE)
    if readings is None:
        async with connection_lock(conn):
            readings = await read_health_locked(
                conn,
                guild_id=guild.id,
                gate=gate,
                state=state,
                settings=settings,
                now=now,
                decision=decision,
            )
    if readings.digest_status == "post_failed":
        general.add(Issue.DIGEST_FAILED)
    elif readings.digest_status == "unconfirmed":
        general.add(Issue.DIGEST_UNCONFIRMED)
    if state.onboarding_channel_id is not None:
        if readings.welcome_status == "failed":
            general.add(Issue.WELCOME_FAILED)
        elif readings.welcome_status == "unconfirmed":
            general.add(Issue.WELCOME_UNCONFIRMED)
    if not readings.has_facts:
        general.add(Issue.NO_FACTS)
    if (
        decision.limits is not None
        and readings.notice_id is not None
        and not private_target(guild.get_channel(readings.notice_id), guild)
    ):
        general.add(Issue.NOTICES)
    if channels is None:
        channels = await read_channel_facts(guild, configured_channels(state))
    issues = _permissions(state, settings, channels)
    issues.update((reason, ()) for reason in general)
    issues.update(readings.pauses)
    return ServerHealth(
        language,
        dict(sorted(issues.items())),
        settings.plan_free_review_pause_days,
        bool(state.proactive_channel_ids) and not settings.proactive_follow_threads and not issues,
    )
