"""Opt-in plan progress for a private administrative text channel."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TypeGuard

import aiosqlite
import discord

from lyvure.billing import PlanGate
from lyvure.db.guild_locale import guild_locale
from lyvure.db.plan_notices import claim_notice, notice_channel
from lyvure.i18n import t
from lyvure.plans.calendar import month_window

logger = logging.getLogger(__name__)


def private_target(channel: object, guild: discord.Guild) -> TypeGuard[discord.TextChannel]:
    """Require a private channel, bot delivery rights and manager-only allows.

    Notes
    -----
    Check overwrites on opt-in and delivery. A missing member/role cannot
    substantiate manager status. Never enumerate the entire member list.
    """
    if not isinstance(channel, discord.TextChannel) or channel.guild.id != guild.id:
        return False
    if guild.me is None or channel.overwrites_for(guild.default_role).view_channel is not False:
        return False
    permissions = channel.permissions_for(guild.me)
    if not (permissions.view_channel and permissions.send_messages):
        return False
    for target, overwrite in channel.overwrites.items():
        if not overwrite.view_channel:
            continue
        if isinstance(target, discord.Role):
            if target.permissions.manage_guild or target.permissions.administrator:
                continue
        elif isinstance(target, discord.Member) and (
            target.id == guild.me.id or target.guild_permissions.manage_guild
        ):
            continue
        return False
    return True


async def report_usage(
    conn: aiosqlite.Connection, gate: PlanGate, guild: discord.Guild | None, *, now: datetime
) -> None:
    """Send at most once after a counted answer and outside its critical path.

    Notes
    -----
    A disabled notice costs one indexed lookup. Delivery failures have no
    effect on the answer and never trigger a second send.
    """
    if guild is None:
        return
    try:
        channel_id = await notice_channel(conn, guild.id)
        if channel_id is None:
            return
        channel = guild.get_channel(channel_id)
        if not private_target(channel, guild):
            return
        window = month_window(now)
        cap = gate.limits_for(guild.id).monthly_answers
        language = await guild_locale(conn, guild_id=guild.id, preferred=guild.preferred_locale)
        notice = await claim_notice(
            conn,
            guild_id=guild.id,
            channel_id=channel_id,
            first_day=window.first_day,
            last_day=window.last_day,
            cap=cap,
        )
        if notice is None or not private_target(channel, guild):
            return
        percent, used = notice
        await channel.send(
            t(
                "plan_usage_notice",
                language,
                percent=percent,
                used=used,
                cap=cap,
                reset=f"<t:{int(window.resets_at.timestamp())}:D>",
            ),
            allowed_mentions=discord.AllowedMentions.none(),
        )
    except Exception as exc:
        logger.warning("Plan notice unavailable (%s)", type(exc).__name__)
