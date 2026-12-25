"""/lyvure-onboarding: a moderator's switch for onboarding messages -- where they
post, and whether they run at all.

The mod control for CLAUDE.md's third trigger, a deliberate sibling of
/lyvure-digest for exactly the same reason /lyvure-digest is a sibling of
/lyvure-config rather than a fourth option on it: onboarding is one guild-wide
setting with exactly one channel (see the onboarding_config table comment in
schema.sql), not a per-channel switch a guild sensibly has many of at once.

Simpler than /lyvure-digest in one respect: there is no interval to configure,
because onboarding is not scheduled -- it fires once per member join (see
lyvure.onboarding.listener), so the only choices are "where" and "on or off".

Mod-gated on manage_guild, the same permission every other Lyvure configuration
and fact command uses.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import discord
from discord import app_commands

from lyvure.commands.metadata import command_text
from lyvure.commands.notices import send_confirmation
from lyvure.commands.plan import send_pro_refusal, setup_change_refusal
from lyvure.db.onboarding_config import get_onboarding_config, set_onboarding_config
from lyvure.discord_context import summary_permission_hints
from lyvure.i18n import t
from lyvure.setup_flow import ChangeKind, SetupChange

if TYPE_CHECKING:
    from lyvure.main import LyvureClient

logger = logging.getLogger(__name__)


async def _handle_onboarding_command_error(
    interaction: discord.Interaction[LyvureClient], error: app_commands.AppCommandError
) -> None:
    """Turn the permission check's failure into a clean localized reply, log everything else.

    Mirrors lyvure.commands.digest._handle_digest_command_error exactly, for the
    same reason: attaching this via .error() stops CommandTree's default
    logging for this command, so anything other than the permission failure
    must be logged here or it disappears silently.
    """
    if isinstance(error, app_commands.MissingPermissions):
        locale = str(interaction.locale)
        message = t("onboarding_permission_error", locale)
        if interaction.response.is_done():
            await interaction.followup.send(message, ephemeral=True)
        else:
            await interaction.response.send_message(message, ephemeral=True)
        return

    logger.error("Unhandled error in /lyvure-onboarding (%s)", type(error).__name__)


@app_commands.command(
    name="lyvure-onboarding",
    description=command_text("help_cmd_lyvure_onboarding"),
)
@app_commands.describe(
    channel=command_text("onboarding_option_channel"),
    enabled=command_text("onboarding_option_enabled"),
)
@app_commands.guild_only()
@app_commands.checks.has_permissions(manage_guild=True)
async def onboarding_command(
    interaction: discord.Interaction[LyvureClient],
    channel: discord.TextChannel | None = None,
    enabled: bool | None = None,
) -> None:
    """Set onboarding's channel, or switch it off, mirroring /lyvure-digest's option handling.

    Parameters
    ----------
    interaction
        The command invocation. Carries the invoker's locale, the guild it was
        run in, and the client the database, models and plan gate hang off.
    channel
        Where onboarding summaries should be posted, or None to keep the
        configured one.
    enabled
        Turn onboarding on or off, or None to leave it unchanged.

    Returns
    -------
    None

    Notes
    -----
    The same two rules /lyvure-digest documents apply here, for the same
    reasons: naming a channel turns onboarding ON unless `enabled` says
    otherwise, and anything not named keeps its current value. A call with no
    options at all is rejected before touching the database.
    """
    assert interaction.guild_id is not None  # guaranteed by guild_only()
    locale = str(interaction.locale)

    if channel is None and enabled is None:
        await interaction.response.send_message(
            t("onboarding_no_options_error", locale), ephemeral=True
        )
        return

    db = interaction.client.db
    assert db is not None  # setup_hook always finishes before commands go live

    existing = await get_onboarding_config(db, guild_id=interaction.guild_id)
    if channel is not None:
        target_channel_id: int | None = channel.id
    elif existing is not None:
        target_channel_id = existing.channel_id
    else:
        target_channel_id = None

    if target_channel_id is None:
        message = "onboarding_already_off" if enabled is False else "onboarding_channel_required"
        await interaction.response.send_message(t(message, locale), ephemeral=True)
        return

    target_enabled = enabled if enabled is not None else True
    was_enabled = existing is not None and existing.onboarding_enabled

    # Phase 4c: the same rule /lyvure-digest applies -- leaving onboarding ON
    # needs Pro, switching it off never does.
    if target_enabled:
        refusal = await setup_change_refusal(
            interaction, [SetupChange(ChangeKind.ONBOARDING_ON, target_channel_id)]
        )
        if refusal is not None:
            await send_pro_refusal(interaction, refusal)
            return

    await set_onboarding_config(
        db,
        guild_id=interaction.guild_id,
        channel_id=target_channel_id,
        enabled=target_enabled,
        updated_by_id=interaction.user.id,
    )

    if not target_enabled:
        await send_confirmation(interaction, t("onboarding_disabled", locale))
        return

    channel_mention = channel.mention if channel is not None else f"<#{target_channel_id}>"
    lines = [
        t(
            "onboarding_updated" if was_enabled else "onboarding_enabled",
            locale,
            channel=channel_mention,
        )
    ]
    if channel is not None and (hints := summary_permission_hints(channel)):
        lines.append(t("onboarding_permission_warning", locale, channel=channel_mention))
        lines.extend(t(hint, locale) for hint in hints)

    # Ephemeral: a configuration confirmation is for the moderator who ran it,
    # not an announcement to the channel.
    await send_confirmation(interaction, "\n".join(lines))


onboarding_command.error(_handle_onboarding_command_error)


def register_onboarding_command(tree: app_commands.CommandTree) -> None:
    """Register /lyvure-onboarding onto tree.

    Parameters
    ----------
    tree
        The command tree to register into.

    Returns
    -------
    None
    """
    tree.add_command(onboarding_command)
