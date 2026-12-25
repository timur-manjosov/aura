"""One welcome per join, plus at most one explicitly requested private copy."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from functools import partial
from typing import Final

import aiosqlite
import discord

from lyvure.billing import PlanGate
from lyvure.billing.plan_gate import gate_permits
from lyvure.card_delivery import PreparedMessage, summary_refused
from lyvure.cards import build_onboarding_card
from lyvure.config import MessageLook, Settings
from lyvure.db.connection import connection_lock, utc_day, utc_iso, utc_now
from lyvure.db.deletion import latest_snowflake_at
from lyvure.db.guild_locale import effective_locale
from lyvure.db.onboarding_config import (
    OnboardingConfig,
    get_onboarding_config,
    get_onboarding_config_locked,
)
from lyvure.db.onboarding_state import (
    OnboardingSendOutcome,
    count_welcome_locked,
    finish_welcome,
    reserve_welcome,
)
from lyvure.db.source_guard import Observation, observe, source_allowed
from lyvure.db.vector_sources import selection_version_locked
from lyvure.discord_context import can_post_summary, fact_channel_names
from lyvure.discord_transport import discord_step
from lyvure.onboarding.builder import OnboardingContent, build_onboarding_content
from lyvure.onboarding.formatter import build_onboarding_embed, onboarding_locale
from lyvure.onboarding.gateway import OnboardingGateway
from lyvure.operations import Incident, alarms_for
from lyvure.plans.limits import Capability

logger = logging.getLogger(__name__)
_MAX_SELECTIONS: Final = 2
_MAX_GUILD_JOINS: Final = 256
_MAX_JOINS: Final = 2048
_ACTIVE_JOINS: Final[dict[aiosqlite.Connection, int]] = {}


class WelcomeResult(StrEnum):
    """A private reply explains the outcome without revealing channel details."""

    SENT = "sent"
    UNAVAILABLE = "unavailable"
    USED = "used"
    CLOSED = "closed"
    LIMIT = "limit"
    UNCONFIRMED = "unconfirmed"


@dataclass(slots=True)
class _Wave:
    """Share one bounded selection only while this server has pending joins."""

    turn: asyncio.Lock = field(default_factory=asyncio.Lock)
    waiting: int = 0
    arrivals: int = 0
    route_hint: OnboardingConfig | None = field(default=None, repr=False)
    failed_route: OnboardingConfig | None = None
    failed_through: int = 0
    day: date | None = None
    content: OnboardingContent | None = None
    revision: tuple[object, int] | None = None
    capped_on: date | None = None

    def forget_selection(self) -> None:
        """Release retained text even while a channel lookup is in flight."""
        self.route_hint = None
        self.content = None
        self.revision = None


_WAVES: Final[dict[tuple[aiosqlite.Connection, int, int, int], _Wave]] = {}


@asynccontextmanager
async def _arrival(
    db: aiosqlite.Connection, guild_id: int, settings: Settings, *, private: bool
) -> AsyncIterator[tuple[_Wave, int] | None]:
    """Serialize sends to one destination without holding a database lock.

    Notes
    -----
    Queuing takes place *before* validation, never between a claim and its
    handoff. Discord's own rate-limit waits therefore do not age later claims.
    The single bot loop registers and releases waiters without an await.
    """
    key = (db, guild_id, settings.onboarding_fact_limit, settings.onboarding_daily_cap)
    active = _ACTIVE_JOINS.get(db, 0)
    current = _WAVES.get(key)
    if active >= _MAX_JOINS or (current is not None and current.waiting >= _MAX_GUILD_JOINS):
        alarms_for(db).failed(Incident.WELCOME)
        yield None
        return
    _ACTIVE_JOINS[db] = active + 1
    wave = _WAVES.setdefault(key, _Wave())
    wave.waiting += 1
    wave.arrivals += 1
    ticket = wave.arrivals
    try:
        if private:
            # Leave time to acknowledge the slash command even during a wave.
            await discord_step(wave.turn.acquire())
        else:
            await wave.turn.acquire()
        try:
            yield wave, ticket
        finally:
            wave.turn.release()
    finally:
        wave.waiting -= 1
        if not wave.waiting:
            del _WAVES[key]
        _ACTIVE_JOINS[db] -= 1
        if not _ACTIVE_JOINS[db]:
            del _ACTIVE_JOINS[db]
            alarms_for(db).healthy(Incident.WELCOME)


async def _prepare(
    content: OnboardingContent, guild: discord.Guild, locale: str, settings: Settings
) -> PreparedMessage:
    """Apply the same look, privacy setting and source rules to both destinations."""
    if settings.onboarding_look is MessageLook.CLASSIC:
        return PreparedMessage(
            await asyncio.to_thread(
                build_onboarding_embed,
                content,
                locale=locale,
                privacy_line=settings.privacy_info_enabled,
            )
        )
    shown = [*content.rules, *content.status_changes, *content.other]
    build = partial(
        build_onboarding_card,
        content,
        locale=locale,
        server_name=str(getattr(guild, "name", "") or ""),
        channel_names=fact_channel_names(guild, {f.channel_id for f in shown}),
        privacy_line=settings.privacy_info_enabled,
    )
    return await PreparedMessage.from_summary_card(build, settings.answer_card_style)


def _can_read(channel: discord.TextChannel, member: discord.Member, *, private: bool) -> bool:
    """Require visibility for the recipient and history access for a later copy."""
    if not hasattr(channel, "permissions_for"):
        return not private
    permissions = channel.permissions_for(member)
    return bool(permissions.view_channel and (not private or permissions.read_message_history))


async def _send(
    db: aiosqlite.Connection,
    guild_id: int,
    row_id: int | None,
    destination: discord.abc.Messageable,
    prepared: PreparedMessage,
    permitted: Callable[[], bool],
    current_locked: Callable[[], Awaitable[bool]],
) -> WelcomeResult:
    """Record definite failures and leave uncertain handoffs spent.

    Notes
    -----
    HTTP bodies and exception messages can contain member data. Only the
    exception class and the guild are diagnostic. Never retry a timeout.
    """

    async def can_fallback() -> bool:
        async with connection_lock(db):
            return await current_locked()

    result = WelcomeResult.UNAVAILABLE
    try:
        if permitted() and await discord_step(
            prepared.send(destination, can_fallback=can_fallback)
        ):
            result = WelcomeResult.SENT
    except Exception as exc:
        logger.error("Welcome delivery failed for guild %s (%s)", guild_id, type(exc).__name__)
        if not summary_refused(exc):
            return WelcomeResult.UNCONFIRMED
        if row_id is None and isinstance(exc, discord.Forbidden):
            result = WelcomeResult.CLOSED
    if row_id is not None:
        await finish_welcome(
            db, guild_id=guild_id, row_id=row_id, sent=result is WelcomeResult.SENT
        )
    return result


async def _dispatch(
    member: discord.Member,
    *,
    db: aiosqlite.Connection,
    gateway: OnboardingGateway,
    settings: Settings,
    plan_gate: PlanGate,
    wave: _Wave,
    ticket: int,
    selection: Observation,
    copy_locale: str | None,
) -> WelcomeResult | None:
    """Check current channel and evidence as part of reserving a delivery.

    Notes
    -----
    One refresh accommodates a concurrent edit. Persistent churn leaves
    the slot unspent. The public welcome never falls back to a DM.
    """
    guild = member.guild
    private = copy_locale is not None
    if private and member.joined_at is None:
        return WelcomeResult.UNAVAILABLE

    def allowed() -> bool:
        return gate_permits(plan_gate, guild.id, Capability.ONBOARDING)

    if not allowed():
        return WelcomeResult.UNAVAILABLE
    now = utc_now()
    if wave.capped_on == now.date():
        return WelcomeResult.LIMIT
    # Only an adjacent public join can skip the initial queue for the writer.
    # The reservation still validates the route and ranking in its transaction.
    hint = wave.route_hint if not private and wave.day == now.date() else None
    wave.route_hint = None
    if hint is not None:
        config = hint
        revision = wave.revision
    else:
        async with connection_lock(db):
            current = await get_onboarding_config_locked(db, guild_id=guild.id)
            if current is None or not current.onboarding_enabled:
                return WelcomeResult.UNAVAILABLE
            config = current
            revision = await selection_version_locked(db, guild.id)
            if wave.day != now.date() or revision is None or revision != wave.revision:
                wave.forget_selection()
            if wave.content is None:
                used = await count_welcome_locked(db, guild.id, utc_day(now))
                if used >= settings.onboarding_daily_cap:
                    wave.capped_on = now.date()
                    logger.warning("Welcome daily cap reached for guild %s", guild.id)
                    return WelcomeResult.LIMIT
    joined = member.joined_at or now
    if not private and not await source_allowed(
        db, guild.id, latest_snowflake_at(joined), member.id
    ):
        return WelcomeResult.UNAVAILABLE
    joined_at = utc_iso(joined)
    if ticket <= wave.failed_through and config == wave.failed_route:
        return WelcomeResult.UNAVAILABLE
    if selection.expired:
        return None
    if wave.content is None:
        content = await build_onboarding_content(
            db, guild_id=guild.id, limit=settings.onboarding_fact_limit, today=now.date()
        )
        # Publish only a complete selection. A cancellation or read error
        # must never give old rows a new day or revision.
        if selection.expired:
            return None
        wave.day, wave.revision, wave.content = now.date(), revision, content
    else:
        content = wave.content
    if content.is_empty:
        logger.info("Welcome omitted for guild %s (no current facts)", guild.id)
        return WelcomeResult.UNAVAILABLE
    reason = "unresolved"
    try:
        channel = await discord_step(gateway.resolve_channel(config.channel_id))
    except Exception as exc:
        channel = None
        reason = type(exc).__name__
    if channel is not None and (channel.id != config.channel_id or channel.guild.id != guild.id):
        logger.error("Refusing a mismatched welcome target for guild %s", guild.id)
        return WelcomeResult.UNAVAILABLE
    if channel is None:
        # A cache miss can mean a network fetch. Share one failed fetch only
        # with arrivals already queued for these settings. A later arrival
        # can retry immediately, even while the old queue is still draining.
        wave.failed_through, wave.failed_route = wave.arrivals, config
        logger.warning("Welcome target unavailable for guild %s (%s)", guild.id, reason)
        if await get_onboarding_config(db, guild_id=guild.id) != config:
            return None
        return WelcomeResult.UNAVAILABLE

    def permitted() -> bool:
        return (
            not selection.expired
            and allowed()
            and (private or can_post_summary(channel))
            and _can_read(channel, member, private=private)
        )

    if not permitted():
        if hint is not None and await get_onboarding_config(db, guild_id=guild.id) != config:
            return None
        logger.warning("Welcome target permissions unavailable for guild %s", guild.id)
        return WelcomeResult.UNAVAILABLE
    locale = (
        effective_locale(None, copy_locale)
        if private
        else effective_locale(config.locale, onboarding_locale(guild))
    )
    prepared = await _prepare(content, guild, locale, settings)

    async def current_locked() -> bool:
        return (
            await get_onboarding_config_locked(db, guild_id=guild.id) == config
            and (revision is None or revision == await selection_version_locked(db, guild.id))
            and await content.current_locked(db)
            and utc_now().date() == wave.day
            and permitted()
        )

    reservation = await reserve_welcome(
        db,
        guild_id=guild.id,
        user_id=member.id,
        joined_at=joined_at,
        fact_count=content.shown_count,
        daily_cap=settings.onboarding_daily_cap,
        now=now,
        private=private,
        validate_locked=current_locked,
    )
    match reservation.outcome:
        case OnboardingSendOutcome.CHANGED:
            wave.forget_selection()
            return None
        case OnboardingSendOutcome.DAILY_CAP_REACHED:
            logger.warning("Welcome daily cap reached for guild %s", guild.id)
            wave.capped_on = now.date()
            return WelcomeResult.LIMIT
        case OnboardingSendOutcome.ALREADY_SENT:
            return WelcomeResult.USED
        case OnboardingSendOutcome.UNAVAILABLE:
            return WelcomeResult.UNAVAILABLE
        case OnboardingSendOutcome.CLAIMED:
            result = await _send(
                db,
                guild.id,
                reservation.row_id,
                member if private else channel,
                prepared,
                permitted,
                current_locked,
            )
            if (
                result is WelcomeResult.SENT
                and not private
                and wave.waiting > 1
                and revision is not None
                and wave.content is content
            ):
                wave.route_hint = config
            return result


async def _welcome(
    member: discord.Member,
    *,
    db: aiosqlite.Connection,
    gateway: OnboardingGateway,
    settings: Settings,
    plan_gate: PlanGate,
    copy_locale: str | None,
) -> WelcomeResult:
    if member.bot or getattr(member, "system", False) is True:
        return WelcomeResult.UNAVAILABLE
    guild_id = member.guild.id
    try:
        async with _arrival(db, guild_id, settings, private=copy_locale is not None) as admitted:
            if admitted is None:
                return WelcomeResult.UNAVAILABLE
            wave, ticket = admitted
            for _ in range(_MAX_SELECTIONS):
                with observe(db, guild_id, on_change=wave.forget_selection) as selection:
                    result = await _dispatch(
                        member,
                        db=db,
                        gateway=gateway,
                        settings=settings,
                        plan_gate=plan_gate,
                        copy_locale=copy_locale,
                        wave=wave,
                        ticket=ticket,
                        selection=selection,
                    )
                if result is not None:
                    return result
            logger.warning("Welcome inputs changed twice for guild %s", guild_id)
            return WelcomeResult.UNAVAILABLE
    except Exception as exc:
        logger.error("Welcome unavailable for guild %s (%s)", guild_id, type(exc).__name__)
        return WelcomeResult.UNAVAILABLE


async def handle_member_join(
    member: discord.Member,
    *,
    db: aiosqlite.Connection,
    gateway: OnboardingGateway,
    settings: Settings,
    plan_gate: PlanGate,
) -> None:
    """Post one automatic channel welcome for an eligible member."""
    await _welcome(
        member, db=db, gateway=gateway, settings=settings, plan_gate=plan_gate, copy_locale=None
    )


async def request_welcome_copy(
    member: discord.Member,
    *,
    db: aiosqlite.Connection,
    gateway: OnboardingGateway,
    settings: Settings,
    plan_gate: PlanGate,
    locale: str,
) -> WelcomeResult:
    """Send an updated private copy to the requesting member only."""
    return await _welcome(
        member, db=db, gateway=gateway, settings=settings, plan_gate=plan_gate, copy_locale=locale
    )
