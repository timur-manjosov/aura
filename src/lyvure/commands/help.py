"""/lyvure-help: what Lyvure is, and the commands the asker can use, in their language.

The list is data (`HELP_ENTRIES`), not prose: one entry per registered command,
each with the audience it is shown to and the setting that registers it, so a
test can compare it with the command tree and the overview can never name a
command that does not exist or miss one that does
(`tests/test_help_command.py`). Operator commands (`/lyvure-operator-*`) are
deliberately absent: they answer only the operator, who has DEPLOYMENT.md.

Every member may run it. Members without Manage Server see what Lyvure is, how
to start (ask with /lyvure-ask) and the commands for everyone; members with it
see the three steps that make Lyvure useful, the moderator and admin commands,
and a "Set up Lyvure" button that opens /lyvure-setup after the same checks the
welcome button makes (Stufe 6d). Ephemeral, as an embed, no mentions.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

import discord
from discord import app_commands

from lyvure.commands.metadata import command_text
from lyvure.commands.setup import open_setup_wizard
from lyvure.config import Settings
from lyvure.glyphs import BRAND_ACCENT
from lyvure.i18n import DEFAULT_LOCALE, t
from lyvure.onboarding.listener import WelcomeResult, request_welcome_copy

if TYPE_CHECKING:
    from lyvure.main import LyvureClient

logger = logging.getLogger(__name__)

# Discord's ceiling for an embed description.
_EMBED_DESCRIPTION_LIMIT: Final = 4096


class Audience(StrEnum):
    """Who a command is for."""

    EVERYONE = "everyone"
    MODERATORS = "moderators"
    ADMINS = "admins"


class Registration(StrEnum):
    """The setting that decides whether a command is registered (see lyvure.main)."""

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


_FACT_MENU_NAME: Final = t("fact_add_modal_title", DEFAULT_LOCALE)
HELP_ENTRIES: Final[tuple[HelpEntry, ...]] = (
    _slash("lyvure-ask", Audience.EVERYONE),
    _slash("lyvure-help", Audience.EVERYONE),
    _slash("lyvure-privacy", Audience.EVERYONE, Registration.PRIVACY_INFO),
    _slash("ping", Audience.EVERYONE),
    HelpEntry(
        name=_FACT_MENU_NAME,
        shown_as=_FACT_MENU_NAME,
        audience=Audience.MODERATORS,
        description_key="help_cmd_add_as_lyvure_fact",
    ),
    _slash("lyvure-facts", Audience.MODERATORS),
    _slash("lyvure-pending", Audience.MODERATORS),
    _slash("lyvure-supersede", Audience.MODERATORS),
    _slash("lyvure-link", Audience.MODERATORS),
    _slash("lyvure-unlink", Audience.MODERATORS),
    _slash("lyvure-debug-signals", Audience.MODERATORS),
    _slash("lyvure-forget", Audience.MODERATORS, Registration.DATA_DELETION),
    _slash("lyvure-setup", Audience.ADMINS),
    _slash("lyvure-health", Audience.ADMINS),
    _slash("lyvure-config", Audience.ADMINS),
    _slash("lyvure-digest", Audience.ADMINS),
    _slash("lyvure-onboarding", Audience.ADMINS),
    _slash("lyvure-backfill", Audience.ADMINS),
    _slash("lyvure-plan", Audience.ADMINS),
    _slash("lyvure-export", Audience.ADMINS, Registration.DATA_EXPORT),
    _slash("lyvure-delete-server-data", Audience.ADMINS, Registration.DATA_DELETION),
)

# The three steps that make Lyvure useful, in the order an admin takes them.
_ADMIN_START_KEYS: Final[tuple[str, ...]] = (
    "help_start_admin_1",
    "help_start_admin_2",
    "help_start_admin_3",
)

# How long the overview's "Set up Lyvure" button answers. The overview is a
# private message the admin reads now; after five minutes /lyvure-setup is the
# way in, and the button says so when pressed.
HELP_VIEW_TIMEOUT_SECONDS: Final = 300.0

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
        Mirrors the conditions in `lyvure.main.LyvureClient.setup_hook`.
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
        What Lyvure is, the asker's commands grouped by audience, where to set it
        up, and the dashboard when configured. Pure; within the embed limit.
    """
    lines = [t("help_intro", locale), ""]
    # Stufe 6d: the next step comes before the reference list. An admin gets
    # the three steps that make Lyvure useful, in order; a member gets the one
    # thing they can do and who can set Lyvure up.
    lines.append(f"**{t('help_start_heading', locale)}**")
    if can_manage:
        lines += [
            f"{number}. {t(key, locale)}" for number, key in enumerate(_ADMIN_START_KEYS, start=1)
        ]
    else:
        lines += [t("help_start_member", locale), t("help_setup_member", locale)]
    entries = visible_entries(settings, can_manage=can_manage)
    for audience in Audience:
        section = [entry for entry in entries if entry.audience is audience]
        if not section:
            continue
        lines.append("")
        lines.append(f"**{t(_SECTION_KEYS[audience], locale)}**")
        for entry in section:
            label = (
                entry.shown_as
                if entry.shown_as.startswith("/")
                else t("fact_add_modal_title", locale)
            )
            lines.append(f"`{label}` · {t(entry.description_key, locale)}")
    if dashboard_url:
        lines.append("")
        lines.append(t("plan_manage_link", locale, url=dashboard_url))
    return "\n".join(lines)[:_EMBED_DESCRIPTION_LIMIT]


async def _welcome_copy(interaction: discord.Interaction[LyvureClient], locale: str) -> None:
    """Acknowledge the request privately even when Discord declines the DM.

    Notes
    -----
    Discord supplies the member and language. There is no recipient field
    or channel fallback. The join ledger checks eligibility and capacity.
    """
    await interaction.response.defer(ephemeral=True)
    client = interaction.client
    member = interaction.user
    result = WelcomeResult.UNAVAILABLE
    if (
        isinstance(member, discord.Member)
        and member.guild.id == interaction.guild_id
        and client.db is not None
        and client.onboarding_gateway is not None
        and client.plan_gate is not None
    ):
        result = await request_welcome_copy(
            member,
            db=client.db,
            gateway=client.onboarding_gateway,
            settings=client.settings,
            plan_gate=client.plan_gate,
            locale=locale,
        )
    await interaction.followup.send(
        t(f"welcome_dm_{result.value}", locale),
        ephemeral=True,
        allowed_mentions=discord.AllowedMentions.none(),
    )


@app_commands.command(name="lyvure-help", description=command_text("help_cmd_lyvure_help"))
@app_commands.describe(welcome_dm=command_text("welcome_dm_option"))
@app_commands.guild_only()
async def help_command(
    interaction: discord.Interaction[LyvureClient], welcome_dm: bool = False
) -> None:
    """Reply privately with the overview for this member.

    Parameters
    ----------
    interaction
        The command invocation.
    welcome_dm
        Explicitly request a private copy of a channel welcome.

    Returns
    -------
    None
    """
    locale = str(interaction.locale)
    if welcome_dm:
        await _welcome_copy(interaction, locale)
        return
    settings = interaction.client.settings
    permissions = getattr(interaction, "permissions", None)
    can_manage = bool(permissions is not None and permissions.manage_guild)
    text = build_help_text(
        settings,
        locale=locale,
        can_manage=can_manage,
        dashboard_url=settings.billing_dashboard_url,
    )
    embed = discord.Embed(title=t("help_title", locale), description=text, color=BRAND_ACCENT)
    if can_manage and interaction.guild_id is not None:
        await interaction.response.send_message(
            embed=embed,
            view=HelpSetupView(
                locale=locale, invoker_id=interaction.user.id, guild_id=interaction.guild_id
            ),
            ephemeral=True,
            allowed_mentions=discord.AllowedMentions.none(),
        )
        return
    await interaction.response.send_message(
        embed=embed,
        ephemeral=True,
        allowed_mentions=discord.AllowedMentions.none(),
    )


class HelpSetupView(discord.ui.View):
    """The overview's "Set up Lyvure" button, shown only to someone with Manage Server.

    Parameters
    ----------
    locale
        The label's language.
    invoker_id
        Who ran /lyvure-help; only they may press it.
    guild_id
        The server it was run in; the button works only there.

    Notes
    -----
    A second way to an existing function: the press opens exactly what
    /lyvure-setup opens, after the same checks the welcome button makes --
    inside this server, by the person who asked, and holding Manage Server at
    the moment of the press (Discord resolves `interaction.permissions` per
    interaction, so a permission removed in between is seen).
    """

    def __init__(self, *, locale: str, invoker_id: int, guild_id: int) -> None:
        super().__init__(timeout=HELP_VIEW_TIMEOUT_SECONDS)
        self._invoker_id = invoker_id
        self._guild_id = guild_id
        button: discord.ui.Button[HelpSetupView] = discord.ui.Button(
            label=t("welcome_setup_button", locale), style=discord.ButtonStyle.primary
        )
        button.callback = self._open  # type: ignore[method-assign,assignment]
        self.add_item(button)

    async def _open(self, interaction: discord.Interaction[LyvureClient]) -> None:
        locale = str(interaction.locale)
        if interaction.guild_id != self._guild_id or interaction.user.id != self._invoker_id:
            await _reply_privately(interaction, t("setup_wrong_user", locale))
            return
        permissions = getattr(interaction, "permissions", None)
        if permissions is None or not permissions.manage_guild:
            await _reply_privately(interaction, t("config_permission_error", locale))
            return
        await open_setup_wizard(interaction)

    async def on_error(
        self,
        interaction: discord.Interaction[Any],
        error: Exception,
        item: discord.ui.Item[Any],
    ) -> None:
        """Answer a failure privately; log only its type.

        Parameters
        ----------
        interaction
            The press.
        error
            What was raised.
        item
            The button.

        Returns
        -------
        None
        """
        logger.error("The help overview's setup button failed: %s", type(error).__name__)
        await _reply_privately(interaction, t("setup_error", str(interaction.locale)))


async def _reply_privately(interaction: discord.Interaction[Any], text: str) -> None:
    """Answer a press privately, whether or not it was answered already."""
    with contextlib.suppress(discord.HTTPException):
        if interaction.response.is_done():
            await interaction.followup.send(text, ephemeral=True)
        else:
            await interaction.response.send_message(text, ephemeral=True)


async def _handle_help_command_error(
    interaction: discord.Interaction[LyvureClient], error: app_commands.AppCommandError
) -> None:
    """Answer any failure privately, logging only its type."""
    cause = getattr(error, "original", error)
    logger.error("Unhandled error in /lyvure-help: %s", type(cause).__name__)
    message = t("help_error", str(interaction.locale))
    with contextlib.suppress(discord.HTTPException):
        if interaction.response.is_done():
            await interaction.followup.send(message, ephemeral=True)
        else:
            await interaction.response.send_message(message, ephemeral=True)


help_command.error(_handle_help_command_error)


def register_help_command(tree: app_commands.CommandTree) -> None:
    """Register /lyvure-help onto tree.

    Parameters
    ----------
    tree
        The command tree to register into.

    Returns
    -------
    None
    """
    tree.add_command(help_command)
