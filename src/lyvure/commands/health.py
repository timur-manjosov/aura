"""On-demand, ephemeral server diagnosis for managers."""

from __future__ import annotations

import contextlib
import logging
from itertools import batched
from typing import TYPE_CHECKING, Any, Final

import discord
from discord import app_commands

from lyvure.commands.metadata import command_text
from lyvure.db.connection import utc_now
from lyvure.glyphs import BRAND_ACCENT
from lyvure.i18n import t
from lyvure.setup_health import Issue, ServerHealth, server_health
from lyvure.setup_store import load_current_setup

if TYPE_CHECKING:
    from lyvure.main import LyvureClient

logger = logging.getLogger(__name__)
_PAGE_LIMIT: Final = 4096
# Each ID is at most 19 digits, leaving room for a full translated remedy.
_IDS_PER_LINE: Final = 30
_TIMEOUT_SECONDS: Final = 300
_NO_MENTIONS: Final = discord.AllowedMentions.none()


def health_pages(health: ServerHealth, locale: str) -> tuple[str, ...]:
    """Pack every problem and remedy, including large groups, into complete pages.

    Notes
    -----
    A channel mention is unreadable for a deleted channel. Show its numeric
    reference instead. Never render channel names, member text or model output.
    """
    lines = [
        t("health_ready" if health.ready else "health_fix", locale),
        t("setup_language_choice", locale, language=t("setup_language_name", health.language)),
    ]
    for code, ids in health.issues.items():
        remedy = t(f"health_{code.value}", locale, days=health.review_days)
        if not ids:
            lines.append(f"• {remedy}")
        for group in batched(ids, _IDS_PER_LINE):
            refs = " ".join(
                f"`{cid}`" if code in {Issue.MISSING, Issue.ARCHIVED} else f"<#{cid}>"
                for cid in group
            )
            lines.append(f"• {remedy}\n{refs}")
    if health.show_thread_hint:
        lines.append(t("health_threads_off", locale))
    if health.ready:
        lines.append(t("health_try", locale))
    pages: list[str] = []
    current: list[str] = []
    used = 0
    for line in lines:
        if current and used + len(line) > _PAGE_LIMIT:
            pages.append("\n".join(current))
            current, used = [], 0
        current.append(line)
        used += len(line) + 1
    return (*pages, "\n".join(current))


class HealthPages(discord.ui.View):
    """Page through one immutable status snapshot. Recheck every interaction."""

    def __init__(self, *, pages: tuple[str, ...], locale: str, actor: int, guild_id: int) -> None:
        super().__init__(timeout=_TIMEOUT_SECONDS)
        self.pages = pages
        self.locale = locale
        self.actor = actor
        self.guild_id = guild_id
        self.page = 0
        self.back.label = t("setup_prev_page", locale)
        self.forward.label = t("setup_next_page", locale)

    async def interaction_check(self, interaction: discord.Interaction[Any]) -> bool:
        if interaction.user.id != self.actor or interaction.guild_id != self.guild_id:
            refusal = "setup_wrong_user"
        elif not interaction.permissions.manage_guild:
            refusal = "config_permission_error"
        else:
            return True
        await interaction.response.send_message(
            t(refusal, self.locale), ephemeral=True, allowed_mentions=_NO_MENTIONS
        )
        return False

    def render(self) -> discord.Embed:
        """Show the whole status even when it needs multiple pages."""
        self.page = max(0, min(self.page, len(self.pages) - 1))
        self.back.disabled = self.page == 0
        self.forward.disabled = self.page == len(self.pages) - 1
        embed = discord.Embed(
            title=t("health_title", self.locale),
            description=self.pages[self.page],
            color=BRAND_ACCENT,
        )
        if len(self.pages) > 1:
            embed.set_footer(
                text=t("setup_page", self.locale, page=self.page + 1, pages=len(self.pages))
            )
        return embed

    @discord.ui.button(style=discord.ButtonStyle.secondary)
    async def back(
        self, interaction: discord.Interaction[Any], _button: discord.ui.Button[Any]
    ) -> None:
        self.page -= 1
        await interaction.response.edit_message(
            embed=self.render(), view=self, allowed_mentions=_NO_MENTIONS
        )

    @discord.ui.button(style=discord.ButtonStyle.secondary)
    async def forward(
        self, interaction: discord.Interaction[Any], _button: discord.ui.Button[Any]
    ) -> None:
        self.page += 1
        await interaction.response.edit_message(
            embed=self.render(), view=self, allowed_mentions=_NO_MENTIONS
        )


@app_commands.command(
    name="lyvure-health",
    description=command_text("help_cmd_lyvure_health"),
)
@app_commands.guild_only()
@app_commands.checks.has_permissions(manage_guild=True)
async def health_command(interaction: discord.Interaction[LyvureClient]) -> None:
    """Check readiness without sending test posts or making paid calls."""
    locale = str(interaction.locale)
    await interaction.response.defer(ephemeral=True, thinking=True)
    client, guild = interaction.client, interaction.guild
    gate, db = client.plan_gate, client.db
    if guild is None or gate is None or db is None:
        await interaction.followup.send(t("health_unknown", locale), ephemeral=True)
        return
    state = await load_current_setup(db, guild_id=guild.id)
    health = await server_health(
        db,
        gate=gate,
        guild=guild,
        state=state,
        settings=client.settings,
        intents=client.intents,
        now=utc_now(),
    )
    pages = health_pages(health, locale)
    view = HealthPages(pages=pages, locale=locale, actor=interaction.user.id, guild_id=guild.id)
    await interaction.followup.send(
        embed=view.render(),
        view=view if len(pages) > 1 else discord.utils.MISSING,
        ephemeral=True,
        allowed_mentions=_NO_MENTIONS,
    )


@health_command.error
async def _failed(
    interaction: discord.Interaction[LyvureClient], error: app_commands.AppCommandError
) -> None:
    key = "health_unknown"
    if isinstance(error, app_commands.MissingPermissions):
        key = "config_permission_error"
    else:
        logger.warning(
            "Server check unavailable (%s)", type(getattr(error, "original", error)).__name__
        )
    with contextlib.suppress(discord.HTTPException):
        if interaction.response.is_done():
            await interaction.followup.send(t(key, str(interaction.locale)), ephemeral=True)
        else:
            await interaction.response.send_message(t(key, str(interaction.locale)), ephemeral=True)


def register_health_command(tree: app_commands.CommandTree) -> None:
    """Register the read-only server check."""
    tree.add_command(health_command)
