"""/aura-help: what Aura is, and the commands the asker can use, in their language.

The list is data (`HELP_ENTRIES`), not prose: one entry per registered command,
each with the audience it is shown to and the setting that registers it, so a
test can compare it with the command tree and the overview can never name a
command that does not exist or miss one that does
(`tests/test_help_command.py`). Operator commands (`/aura-operator-*`) are
deliberately absent: they answer only the operator, who has DEPLOYMENT.md.

Every member may run it. Members without Manage Server see what Aura is, the
commands for everyone and where an admin starts; members with it also see the
moderator and admin commands. Ephemeral, as an embed, no mentions.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final

import discord
from discord import app_commands

from aura.config import Settings
from aura.i18n import t

if TYPE_CHECKING:
    from aura.main import AuraClient

logger = logging.getLogger(__name__)

# Discord's ceiling for an embed description.
_EMBED_DESCRIPTION_LIMIT: Final = 4096


class Audience(StrEnum):
    """Who a command is for."""

    EVERYONE = "everyone"
    MODERATORS = "moderators"
    ADMINS = "admins"


class Registration(StrEnum):
    """The setting that decides whether a command is registered (see aura.main)."""

    ALWAYS = "always"
    PRIVACY_INFO = "privacy_info"
    DATA_DELETION = "data_deletion"
    DATA_EXPORT = "data_export"


@dataclass(frozen=True)
class HelpEntry:
    """One command as the overview lists it.

    Attributes
    ----------
    name
        The registered command name, exactly as Discord knows it.
    shown_as
        How a member finds it: "/name" for a slash command, the menu entry's
        name for the message context menu.
    audience
        The section it is listed in.
    description_key
        The translation key of its one-sentence description.
    registration
        The setting that registers it.
    """

    name: str
    shown_as: str
    audience: Audience
    description_key: str
    registration: Registration = Registration.ALWAYS


def _slash(
    name: str, audience: Audience, registration: Registration = Registration.ALWAYS
) -> HelpEntry:
    return HelpEntry(
        name=name,
        shown_as=f"/{name}",
        audience=audience,
        description_key=f"help_cmd_{name.replace('-', '_')}",
        registration=registration,
    )


HELP_ENTRIES: Final[tuple[HelpEntry, ...]] = (
    _slash("aura-ask", Audience.EVERYONE),
    _slash("aura-help", Audience.EVERYONE),
    _slash("aura-privacy", Audience.EVERYONE, Registration.PRIVACY_INFO),
    _slash("ping", Audience.EVERYONE),
    HelpEntry(
        name="Add as Aura Fact",
        shown_as="Add as Aura Fact",
        audience=Audience.MODERATORS,
        description_key="help_cmd_add_as_aura_fact",
    ),
    _slash("aura-facts", Audience.MODERATORS),
    _slash("aura-pending", Audience.MODERATORS),
    _slash("aura-supersede", Audience.MODERATORS),
    _slash("aura-link", Audience.MODERATORS),
    _slash("aura-unlink", Audience.MODERATORS),
    _slash("aura-debug-signals", Audience.MODERATORS),
    _slash("aura-forget", Audience.MODERATORS, Registration.DATA_DELETION),
    _slash("aura-setup", Audience.ADMINS),
    _slash("aura-config", Audience.ADMINS),
    _slash("aura-digest", Audience.ADMINS),
    _slash("aura-onboarding", Audience.ADMINS),
    _slash("aura-backfill", Audience.ADMINS),
    _slash("aura-plan", Audience.ADMINS),
    _slash("aura-export", Audience.ADMINS, Registration.DATA_EXPORT),
    _slash("aura-delete-server-data", Audience.ADMINS, Registration.DATA_DELETION),
)

_SECTION_KEYS: Final[dict[Audience, str]] = {
    Audience.EVERYONE: "help_section_everyone",
    Audience.MODERATORS: "help_section_moderators",
    Audience.ADMINS: "help_section_admins",
}


def is_registered(entry: HelpEntry, settings: Settings) -> bool:
    """Report whether a command is registered under these settings.

    Parameters
    ----------
    entry
        The command.
    settings
        The loaded configuration.

    Returns
    -------
    bool
        Mirrors the conditions in `aura.main.AuraClient.setup_hook`.
    """
    if entry.registration is Registration.PRIVACY_INFO:
        return settings.privacy_info_enabled
    if entry.registration is Registration.DATA_DELETION:
        return settings.data_deletion_enabled
    if entry.registration is Registration.DATA_EXPORT:
        return settings.data_export_enabled
    return True


def visible_entries(settings: Settings, *, can_manage: bool) -> tuple[HelpEntry, ...]:
    """Return the commands this asker can use, in overview order.

    Parameters
    ----------
    settings
        The loaded configuration.
    can_manage
        Whether the asker has Manage Server here.

    Returns
    -------
    tuple[HelpEntry, ...]
        Registered commands only; moderator and admin commands only for an
        asker with Manage Server.
    """
    return tuple(
        entry
        for entry in HELP_ENTRIES
        if is_registered(entry, settings) and (can_manage or entry.audience is Audience.EVERYONE)
    )


def build_help_text(
    settings: Settings, *, locale: str, can_manage: bool, dashboard_url: str | None
) -> str:
    """Build the overview.

    Parameters
    ----------
    settings
        The loaded configuration (which commands are registered).
    locale
        The asker's language.
    can_manage
        Whether the asker has Manage Server.
    dashboard_url
        The web dashboard, or None when none is configured.

    Returns
    -------
    str
        What Aura is, the asker's commands grouped by audience, where to set it
        up, and the dashboard when configured. Pure; within the embed limit.
    """
    lines = [t("help_intro", locale)]
    entries = visible_entries(settings, can_manage=can_manage)
    for audience in Audience:
        section = [entry for entry in entries if entry.audience is audience]
        if not section:
            continue
        lines.append("")
        lines.append(f"**{t(_SECTION_KEYS[audience], locale)}**")
        lines += [f"`{entry.shown_as}` · {t(entry.description_key, locale)}" for entry in section]
    lines.append("")
    lines.append(t("help_setup_admin" if can_manage else "help_setup_member", locale))
    if dashboard_url:
        lines.append(t("plan_manage_link", locale, url=dashboard_url))
    return "\n".join(lines)[:_EMBED_DESCRIPTION_LIMIT]


@app_commands.command(name="aura-help", description="What Aura is and which commands you can use.")
@app_commands.guild_only()
async def help_command(interaction: discord.Interaction[AuraClient]) -> None:
    """Reply privately with the overview for this member.

    Parameters
    ----------
    interaction
        The command invocation.

    Returns
    -------
    None
    """
    locale = str(interaction.locale)
    settings = interaction.client.settings
    permissions = getattr(interaction, "permissions", None)
    can_manage = bool(permissions is not None and permissions.manage_guild)
    text = build_help_text(
        settings,
        locale=locale,
        can_manage=can_manage,
        dashboard_url=settings.billing_dashboard_url,
    )
    await interaction.response.send_message(
        embed=discord.Embed(title=t("help_title", locale), description=text),
        ephemeral=True,
        allowed_mentions=discord.AllowedMentions.none(),
    )


async def _handle_help_command_error(
    interaction: discord.Interaction[AuraClient], error: app_commands.AppCommandError
) -> None:
    """Answer any failure privately, logging only its type."""
    cause = getattr(error, "original", error)
    logger.error("Unhandled error in /aura-help: %s", type(cause).__name__)
    message = t("help_error", str(interaction.locale))
    with contextlib.suppress(discord.HTTPException):
        if interaction.response.is_done():
            await interaction.followup.send(message, ephemeral=True)
        else:
            await interaction.response.send_message(message, ephemeral=True)


help_command.error(_handle_help_command_error)


def register_help_command(tree: app_commands.CommandTree) -> None:
    """Register /aura-help onto tree.

    Parameters
    ----------
    tree
        The command tree to register into.

    Returns
    -------
    None
    """
    tree.add_command(help_command)
