"""Schedule elapsed UTC windows and hand them to Discord at most once."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Final, Literal

import aiosqlite
import discord

from aura.billing import PlanGate
from aura.billing.plan_gate import gate_permits
from aura.card_delivery import PreparedMessage, summary_refused
from aura.cards import build_digest_card, digest_source_channels
from aura.config import CardStyle, MessageLook, Settings
from aura.db.connection import connection_lock, utc_iso, utc_now
from aura.db.digest_config import DigestConfig, digest_schedule_locked, digest_schedules
from aura.db.digest_source import digest_snapshot_locked
from aura.db.digest_state import (
    DigestRunOutcome,
    confirm_digest_run,
    due_cutoff,
    last_covered_until_locked,
    mark_digest_run_failed,
    try_claim_digest_run,
)
from aura.db.guild_locale import effective_locale
from aura.db.source_guard import observe
from aura.digest.builder import DigestContent, prepare_digest, summarize
from aura.digest.formatter import build_digest_embed, digest_locale
from aura.digest.gateway import ClientDigestGateway, DigestGateway
from aura.digest.intervals import describe_interval
from aura.discord_context import can_post_summary, fact_channel_names
from aura.discord_transport import discord_step
from aura.plans.limits import Capability

logger = logging.getLogger(__name__)

# A few independent routes can make progress together. Bound the number
# of snapshots and prepared messages even when every guild is overdue.
_MAX_WORKERS: Final = 4


def window_start(config: DigestConfig, last_finished: str | None) -> str:
    """A fresh opt-in excludes changes made while the digest was off."""
    enabled_at = utc_iso(config.enabled_at)
    return max(enabled_at, last_finished) if last_finished is not None else enabled_at


async def _render(
    content: DigestContent,
    config: DigestConfig,
    guild: discord.Guild,
    *,
    look: MessageLook,
    card_style: CardStyle,
) -> PreparedMessage:
    """Build the same bounded Discord presentation for preview and delivery."""
    locale = effective_locale(config.locale, digest_locale(guild))
    if look is MessageLook.CLASSIC:
        return PreparedMessage(
            await asyncio.to_thread(
                build_digest_embed, content, locale=locale, interval_seconds=config.interval_seconds
            )
        )
    names = fact_channel_names(guild, digest_source_channels(content))
    build = partial(
        build_digest_card,
        content,
        locale=locale,
        interval_label=describe_interval(config.interval_seconds, locale),
        channel_names=names,
    )
    return await PreparedMessage.from_summary_card(build, card_style)


async def send_due_digests(
    db: aiosqlite.Connection,
    gateway: DigestGateway,
    *,
    now: datetime,
    plan_gate: PlanGate,
    look: MessageLook = MessageLook.CLASSIC,
    card_style: CardStyle = CardStyle.EMBED,
    care_line: bool = False,
) -> int:
    """Send at most one catch-up per eligible guild and count acknowledgements.

    Notes
    -----
    One shared iterator assigns each due guild once on the bot loop. A slow
    route occupies one worker. TaskGroup also cancels and joins in-flight
    work on shutdown. Idle guilds share the same schedule query.
    A failed guild never stops the sweep or logs a message or Discord body.
    """
    if now.tzinfo is None:
        raise ValueError("now must be a timezone-aware datetime")
    until = utc_iso(now)
    schedules = await digest_schedules(db, due_at=now)
    jobs = iter(schedules)

    async def work() -> int:
        posted = 0
        for config, last in jobs:
            try:
                if not gate_permits(plan_gate, config.guild_id, Capability.DIGEST):
                    continue
                since = window_start(config, last)
                cutoff = due_cutoff(now, config.interval_seconds)
                if await _post_guild_digest(
                    db,
                    gateway,
                    config=config,
                    now=now,
                    since=since,
                    until=until,
                    cutoff=cutoff,
                    plan_gate=plan_gate,
                    look=look,
                    card_style=card_style,
                    care_line=care_line,
                ):
                    posted += 1
            except Exception as exc:
                logger.error("Digest failed for guild %s (%s)", config.guild_id, type(exc).__name__)
        return posted

    if len(schedules) <= 1:
        return await work()
    async with asyncio.TaskGroup() as group:
        workers = [group.create_task(work()) for _ in range(min(len(schedules), _MAX_WORKERS))]
    return sum(task.result() for task in workers)


async def _post_guild_digest(
    db: aiosqlite.Connection,
    gateway: DigestGateway,
    *,
    config: DigestConfig,
    now: datetime,
    since: str,
    until: str,
    cutoff: str,
    plan_gate: PlanGate,
    look: MessageLook,
    card_style: CardStyle,
    care_line: bool,
) -> bool:
    """Prepare before claiming, validate inside the claim, then release the lock.

    Notes
    -----
    A crash before the durable handoff is retryable. After it, only an
    explicit rejection can reopen the window. A timeout may already have
    posted the message, so it remains visible as unconfirmed.
    """
    snapshot, content = await prepare_digest(
        db, guild_id=config.guild_id, since=since, until=until, include_care_count=care_line
    )
    channel = None
    prepared = None
    if not content.is_empty:
        channel = await discord_step(gateway.resolve_channel(config.channel_id))
        if channel is None or channel.id != config.channel_id:
            logger.warning("Digest channel unavailable for guild %s", config.guild_id)
            return False
        if channel.guild.id != config.guild_id:
            logger.error("Digest target belongs to guild other than %s", config.guild_id)
            return False
        if not can_post_summary(channel):
            logger.warning("Digest target lacks posting permissions for guild %s", config.guild_id)
            return False
        prepared = await _render(content, config, channel.guild, look=look, card_style=card_style)

    def permitted() -> bool:
        return gate_permits(plan_gate, config.guild_id, Capability.DIGEST) and (
            channel is None or can_post_summary(channel)
        )

    async def current_locked() -> bool:
        return await snapshot.current_locked(db, config) and permitted()

    run_id = await try_claim_digest_run(
        db,
        guild_id=config.guild_id,
        channel_id=config.channel_id,
        covered_from=since,
        covered_until=until,
        new_fact_count=len(content.new_facts),
        milestone_count=len(content.milestones),
        updated_fact_count=len(content.changes),
        outcome=DigestRunOutcome.SKIPPED_EMPTY
        if content.is_empty
        else DigestRunOutcome.UNCONFIRMED,
        cutoff=cutoff,
        now=now,
        validate_locked=current_locked,
    )
    if run_id is None or channel is None or prepared is None:
        return False

    async def can_fallback() -> bool:
        async with connection_lock(db):
            return await current_locked()

    try:
        posted = permitted() and await discord_step(
            prepared.send(channel, can_fallback=can_fallback)
        )
    except Exception as exc:
        # A server error, connection loss or request timeout is ambiguous.
        if not summary_refused(exc):
            logger.error(
                "Digest delivery unconfirmed for guild %s (%s)", config.guild_id, type(exc).__name__
            )
            return False
        posted = False
    if not posted:
        await mark_digest_run_failed(db, run_id=run_id)
        logger.error("Digest not delivered for guild %s. Window remains open", config.guild_id)
        return False

    await confirm_digest_run(db, run_id=run_id)
    logger.info("Delivered digest for guild %s with %d items", config.guild_id, content.total_items)
    return True


async def run_digest_scheduler(
    db: aiosqlite.Connection, gateway: DigestGateway, *, settings: Settings, plan_gate: PlanGate
) -> None:
    """Wake periodically and post whatever digests are due. Runs for the process's life.

    Parameters
    ----------
    db
        Open database connection.
    gateway
        Resolves each guild's configured channel.
    settings
        Loaded configuration.
    plan_gate
        Decides whether each guild may use this Pro trigger.

    Returns
    -------
    None
        Runs until cancelled.

    Notes
    -----
    Never dies of a failure it can survive, for the same reason the extraction
    sweeper does not: a scheduler task that exits silently leaves a bot that
    looks healthy while its digests simply never arrive again, which is the
    exact failure shape CLAUDE.md's non-negotiable principle rules out.
    CancelledError is a BaseException and still propagates, so shutdown works.

    The first sweep runs immediately rather than after one full interval,
    because that is what makes a restart pick up a window missed during
    downtime promptly instead of up to an hour later.
    """
    interval = settings.digest_check_interval_seconds
    logger.info(
        "Digest scheduler started: checking every %.0fs "
        "(posts only in guilds configured via /aura-digest)",
        interval,
    )
    if isinstance(gateway, ClientDigestGateway):
        await gateway.wait_until_ready()
    while True:
        try:
            await send_due_digests(
                db,
                gateway,
                now=utc_now(),
                plan_gate=plan_gate,
                look=settings.digest_look,
                card_style=settings.answer_card_style,
                care_line=settings.digest_care_line,
            )
        except Exception as exc:
            logger.error("Digest sweep failed (%s), continuing", type(exc).__name__)
        await asyncio.sleep(interval)


@dataclass(frozen=True, slots=True)
class DigestPreview:
    """Shared private preview of the saved settings, without a send claim."""

    status: Literal["off", "empty", "plan", "changed", "ready"]
    message: PreparedMessage | None = None

    def blocks(self) -> list[str]:
        """Keep exactly the lines, source links and omissions sent to Discord."""
        if self.message is None:
            return []
        if self.message.container is not None:
            return [
                item.content
                for item in self.message.container.walk_children()
                if isinstance(item, discord.ui.TextDisplay)
            ]
        embed = self.message.embed
        blocks = [value for value in (embed.author.name, embed.title, embed.description) if value]
        for field in embed.fields:
            blocks.extend([field.name or "", field.value or ""])
        if embed.footer.text:
            blocks.append(embed.footer.text)
        return blocks


async def preview_digest(
    db: aiosqlite.Connection,
    *,
    guild: discord.Guild,
    settings: Settings,
    plan_gate: PlanGate,
    now: datetime,
) -> DigestPreview:
    """Preview changes through now without advancing an empty or due period.

    Notes
    -----
    Both callers authorize a manager before this read. Recheck the plan and
    settings after assembly. An intervening delivery invalidates the preview.
    """
    if not gate_permits(plan_gate, guild.id, Capability.DIGEST):
        return DigestPreview("plan")
    # A busy guild should take one turn before rendering, one after.
    # No Discord lookup or formatting while we own the writer.
    async with connection_lock(db):
        schedule = await digest_schedule_locked(db, guild.id)
        if schedule is None:
            return DigestPreview("off")
        config, last = schedule
        since, until = window_start(config, last), utc_iso(now)
        if since >= until:
            return DigestPreview("empty")
        snapshot = await digest_snapshot_locked(
            db, guild.id, since, until, settings.digest_care_line
        )
    content = await asyncio.to_thread(summarize, snapshot)
    if content.is_empty:
        return DigestPreview("empty")
    message = await _render(
        content, config, guild, look=settings.digest_look, card_style=settings.answer_card_style
    )
    # Another writer can finish while the final boundary read yields.
    with observe(db, guild.id) as selection:
        async with connection_lock(db):
            if not await snapshot.current_locked(db, config):
                return DigestPreview("changed")
            if last != await last_covered_until_locked(db, guild_id=guild.id) or selection.expired:
                return DigestPreview("changed")
    if not gate_permits(plan_gate, guild.id, Capability.DIGEST):
        return DigestPreview("plan")
    return DigestPreview("ready", message)
