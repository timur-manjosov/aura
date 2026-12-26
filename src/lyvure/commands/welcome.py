"""The message Lyvure posts once when it joins a server, and its "Set up Lyvure" button.

A freshly invited Lyvure reads nothing and posts nothing until someone configures
it (every switch defaults to off), so without a word it looks broken. On its
first join it therefore says, once, what it does, that it learns from no
channel until a moderator switches that on, and offers a button that opens
`/lyvure-setup`.

Rules this module keeps:

* **Once per server.** Nothing is posted when Lyvure returns within the P7a
  retention period (`clear_departure` found a mark; decided by the caller), and
  a bounded in-process record (`WelcomedGuilds`) stops a repeated join event
  in the same run from posting twice. Nothing about the welcome is stored in
  the database, and nothing about any member at all.
* **One channel, never a ping.** The server's system channel when Lyvure may post
  there, else the first text channel it may post in, else nowhere (a
  content-free log line). Sent with `AllowedMentions.none()`, in the server's
  language.
* **The button survives a restart**: a fixed `custom_id`, `timeout=None`,
  registered in `setup_hook` with `add_view`. Every click is checked again:
  only inside a server, only on Lyvure's own message in that server, only for
  someone with Manage Server -- everyone else gets a friendly private refusal.
* **A failed post never fails the join.** Every Discord error is caught and
  logged without content.
"""

from __future__ import annotations

import contextlib
import logging
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Final

import discord

from lyvure.commands.setup import open_setup_wizard
from lyvure.i18n import DEFAULT_LOCALE, t

if TYPE_CHECKING:
    from lyvure.main import LyvureClient

logger = logging.getLogger(__name__)

# Fixed forever: a message posted before a restart carries this ID, and the
# view registered at the next start must still answer it.
WELCOME_SETUP_CUSTOM_ID: Final = "lyvure:welcome:setup"
LEGACY_SETUP_CUSTOM_ID: Final = "aura:welcome:setup"

# How many servers the in-process record remembers. A join event repeated in
# one run arrives seconds apart, so a few hundred recent joins is far more than
# the duplicate window needs, and the record can never grow without bound.
WELCOMED_GUILDS_CAPACITY: Final = 1024


class WelcomedGuilds:
    """A bounded, in-process record of the servers welcomed in this run.

    Parameters
    ----------
    capacity
        The most servers remembered; the oldest is forgotten first.
    """

    def __init__(self, capacity: int = WELCOMED_GUILDS_CAPACITY) -> None:
        self._capacity = capacity
        self._seen: OrderedDict[int, None] = OrderedDict()

    def forget_guild(self, guild_id: int) -> None:
        """A fully purged server starts with a new welcome."""
        self._seen.pop(guild_id, None)

    def claim(self, guild_id: int) -> bool:
        """Record a server as welcomed, reporting whether it was new.

        Parameters
        ----------
        guild_id
            The server.

        Returns
        -------
        bool
            True only the first time for a server (within the capacity).

        Notes
        -----
        No `await`: two join events handled at once cannot both claim it.
        """
        if guild_id in self._seen:
            self._seen.move_to_end(guild_id)
            return False
        self._seen[guild_id] = None
        while len(self._seen) > self._capacity:
            self._seen.popitem(last=False)
        return True

    def __len__(self) -> int:
        """Return how many servers are remembered."""
        return len(self._seen)


def _can_post(channel: discord.abc.GuildChannel, me: discord.Member | None) -> bool:
    if me is None or not isinstance(channel, discord.TextChannel):
        return False
    try:
        permissions = channel.permissions_for(me)
    except Exception as exc:
        logger.warning("Could not read Lyvure's permissions in a channel: %s", type(exc).__name__)
        return False
    return permissions.view_channel and permissions.send_messages


def choose_welcome_channel(guild: discord.Guild) -> discord.TextChannel | None:
    """Pick where the welcome goes.

    Parameters
    ----------
    guild
        The server Lyvure just joined.

    Returns
    -------
    discord.TextChannel or None
        The system channel when Lyvure may post there; otherwise the first text
        channel (in the order members see them) it may post in; None when there
        is none.
    """
    me = guild.me
    system_channel = guild.system_channel
    if system_channel is not None and _can_post(system_channel, me):
        return system_channel
    for channel in sorted(guild.text_channels, key=lambda c: (c.position, c.id)):
        if _can_post(channel, me):
            return channel
    return None


def welcome_locale(guild: discord.Guild) -> str:
    """Return the server's language code, or the default when it has none."""
    preferred = getattr(guild, "preferred_locale", None)
    return str(preferred) if preferred else DEFAULT_LOCALE


async def post_welcome(guild: discord.Guild, welcomed: WelcomedGuilds) -> bool:
    """Post the welcome in a server Lyvure joined for the first time.

    Parameters
    ----------
    guild
        The server.
    welcomed
        The in-process record of servers already welcomed in this run.

    Returns
    -------
    bool
        True if the message was posted.

    Notes
    -----
    Never raises. The record is claimed before the post, so a second join
    event for the same server during the post does nothing; a failed post is
    not retried (another attempt would be another unprompted message).
    """
    if not welcomed.claim(guild.id):
        return False
    try:
        channel = choose_welcome_channel(guild)
        if channel is None:
            logger.info("No channel to post the welcome message in a new server")
            return False
        locale = welcome_locale(guild)
        await channel.send(
            t("welcome_join_text", locale),
            view=WelcomeSetupView(locale=locale),
            allowed_mentions=discord.AllowedMentions.none(),
        )
    except Exception as exc:
        logger.warning("Could not post the welcome message in a new server: %s", type(exc).__name__)
        return False
    logger.info("Posted the welcome message in a new server")
    return True


async def _refuse(interaction: discord.Interaction[Any], key: str) -> None:
    locale = str(interaction.locale)
    with contextlib.suppress(discord.HTTPException):
        if interaction.response.is_done():
            await interaction.followup.send(t(key, locale), ephemeral=True)
        else:
            await interaction.response.send_message(t(key, locale), ephemeral=True)


def _is_own_message_in_this_server(interaction: discord.Interaction[Any]) -> bool:
    message = interaction.message
    client_user = getattr(interaction.client, "user", None)
    if message is None or client_user is None:
        return False
    if message.author.id != client_user.id:
        return False
    message_guild = getattr(message, "guild", None)
    return message_guild is None or message_guild.id == interaction.guild_id


class WelcomeSetupView(discord.ui.View):
    """The welcome message's one button, answered after any restart.

    Parameters
    ----------
    locale
        The label's language. Registration at startup passes the default: only
        the `custom_id` routes a click, so the label there is never shown.
    legacy
        Register a listener for pre-rename messages from this application.
        Newly posted messages always use the current ID.
    """

    def __init__(self, *, locale: str = DEFAULT_LOCALE, legacy: bool = False) -> None:
        super().__init__(timeout=None)
        button: discord.ui.Button[WelcomeSetupView] = discord.ui.Button(
            label=t("welcome_setup_button", locale),
            style=discord.ButtonStyle.primary,
            custom_id=LEGACY_SETUP_CUSTOM_ID if legacy else WELCOME_SETUP_CUSTOM_ID,
        )
        button.callback = self._open  # type: ignore[method-assign,assignment]
        self.add_item(button)

    async def _open(self, interaction: discord.Interaction[LyvureClient]) -> None:
        if interaction.guild_id is None:
            await _refuse(interaction, "welcome_server_only")
            return
        if not _is_own_message_in_this_server(interaction):
            await _refuse(interaction, "welcome_wrong_server")
            return
        permissions = getattr(interaction, "permissions", None)
        if permissions is None or not permissions.manage_guild:
            await _refuse(interaction, "config_permission_error")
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
            The click.
        error
            What was raised.
        item
            The button.

        Returns
        -------
        None
        """
        logger.error("Welcome button failed: %s", type(error).__name__)
        await _refuse(interaction, "setup_error")
