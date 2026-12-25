"""Opt-in administrative notices on concurrent reservations, a restart and reset."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import discord
import pytest

from lyvure.commands.plan import plan_command
from lyvure.db.plan_notices import configure_notices
from lyvure.i18n import SUPPORTED_LOCALES, t
from lyvure.plans.notices import private_target, report_usage
from tests.test_plan_boundaries import END, NEW, DBPair, _seed, database_pair  # noqa: F401
from tests.test_plans_cost_brakes import FREE_A, _gate, _settings


def _guild() -> tuple[MagicMock, MagicMock]:
    guild = MagicMock(spec=discord.Guild, id=FREE_A, preferred_locale="de")
    guild.me = MagicMock(spec=discord.Member, id=4)
    channel = MagicMock(spec=discord.TextChannel, id=1, guild=guild, send=AsyncMock())
    guild.get_channel.return_value = channel
    channel.permissions_for.return_value = discord.Permissions.all()
    channel.overwrites_for.return_value = discord.PermissionOverwrite(view_channel=False)
    channel.overwrites = {guild.default_role: channel.overwrites_for.return_value}
    return guild, channel


def test_only_private_manager_channels_are_eligible() -> None:
    guild, channel = _guild()
    assert private_target(channel, guild) is True
    channel.overwrites_for.return_value = discord.PermissionOverwrite()
    assert not private_target(channel, guild)
    channel.overwrites_for.return_value = discord.PermissionOverwrite(view_channel=False)
    role = MagicMock(spec=discord.Role, permissions=discord.Permissions.none())
    channel.overwrites[role] = discord.PermissionOverwrite(view_channel=True)
    assert not private_target(channel, guild)
    role.permissions.manage_guild = True
    assert private_target(channel, guild)
    channel.overwrites[discord.Object(id=7)] = discord.PermissionOverwrite(view_channel=True)
    assert not private_target(channel, guild)


async def test_two_writers_and_a_utc_reset(pair: DBPair) -> None:
    guild, channel = _guild()
    gate = _gate(_settings())

    async def report(db: aiosqlite.Connection) -> None:
        await report_usage(db, gate, guild, now=END)

    await _seed(pair[0], FREE_A, 79, END - timedelta(days=1))
    await configure_notices(pair[0], FREE_A, channel.id, now=END)
    await report(pair[0])
    channel.send.assert_not_awaited()
    await _seed(pair[0], FREE_A, 1, END)
    await asyncio.gather(*(report(db) for db in pair))
    await report(pair[1])
    channel.send.assert_awaited_once()
    assert "80" in channel.send.await_args.args[0]
    await _seed(pair[0], FREE_A, 20, END)
    channel.overwrites_for.return_value = discord.PermissionOverwrite()
    await report(pair[0])
    assert channel.send.await_count == 1
    channel.overwrites_for.return_value = discord.PermissionOverwrite(view_channel=False)
    await asyncio.gather(*(report(db) for db in pair))
    assert channel.send.await_count == 2
    assert "100" in channel.send.await_args.args[0]
    await configure_notices(pair[0], FREE_A, None, now=END)
    await configure_notices(pair[0], FREE_A, channel.id, now=END)
    await report(pair[1])
    assert channel.send.await_count == 2
    await _seed(pair[0], FREE_A, 80, NEW)
    await report_usage(pair[1], gate, guild, now=NEW)
    assert channel.send.await_count == 3
    assert "80" in channel.send.await_args.args[0]
    await report(pair[0])
    assert channel.send.await_count == 3


async def test_admin_opts_in_and_out_in_discord(pair: DBPair) -> None:
    guild, channel = _guild()
    settings = _settings()
    gate = _gate(settings)
    interaction = MagicMock(guild=guild, guild_id=guild.id, channel=channel, locale="ja")
    interaction.client.settings = settings
    interaction.client.db = pair[0]
    interaction.client.plan_gate = gate
    interaction.response.send_message = AsyncMock()
    await _seed(pair[0], FREE_A, 80, END)
    await report_usage(pair[0], gate, guild, now=END)
    channel.send.assert_not_awaited()
    for enabled in (True, False):
        await plan_command.callback(interaction, notices=enabled)
        kwargs = interaction.response.send_message.await_args.kwargs
        assert kwargs["ephemeral"]
        await report_usage(pair[0], gate, guild, now=END)
        channel.send.assert_awaited_once()
        if enabled:
            await _seed(pair[0], FREE_A, 20, END)


@pytest.mark.parametrize("locale", SUPPORTED_LOCALES)
def test_notices_mention_neither_members_nor_an_upgrade(locale: str) -> None:
    text = t("plan_usage_notice", locale, percent=80, used=80, cap=100, reset="<t:1:D>")
    assert all(v in text for v in ("80", "100", "<t:1:D>"))
    assert not any(v in text.lower() for v in ("@", "upgrade", "pro plus"))


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
async def test_usage_notices_follow_plan_limits_independently_of_billing(locale: str) -> None:
    settings = _settings(plan_tiers_enabled=False)
    interaction = MagicMock(guild_id=FREE_A, locale=locale)
    interaction.client.settings = settings
    interaction.client.plan_gate = _gate(settings)
    interaction.response.send_message = AsyncMock()
    await plan_command.callback(interaction, notices=True)
    interaction.response.send_message.assert_awaited_once_with(
        t("plan_notice_unavailable", locale), ephemeral=True
    )
    interaction.client.db.execute.assert_not_called()
