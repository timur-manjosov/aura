"""What Discord says about a server's channels, read for the setup logic.

The one translation from discord.py objects into `aura.setup_flow.ChannelFacts`,
shared by both ways a server is set up: the `/aura-setup` assistant
(aura.commands.setup) and the web dashboard's internal setup API
(aura.setup_api). Keeping it in one place is what makes "a channel Aura cannot
post in is refused" mean the same thing on both surfaces.

Imports discord.py and aura.setup_flow only -- no database, no i18n, no model.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import discord

from aura.setup_flow import ChannelFacts

logger = logging.getLogger(__name__)


def channel_facts(guild: discord.Guild, channel_ids: Iterable[int]) -> dict[int, ChannelFacts]:
    """Read what Discord says about each channel and Aura's permissions there.

    Parameters
    ----------
    guild
        The server.
    channel_ids
        The channels to describe.

    Returns
    -------
    dict[int, ChannelFacts]
        One entry per channel that exists in this server; a channel of another
        server, or one that is gone, is left out (and so reads as not found).
        Never raises: a channel whose permissions cannot be read reads as one
        Aura has no permission in.
    """
    me = guild.me
    facts: dict[int, ChannelFacts] = {}
    for channel_id in set(channel_ids):
        channel = guild.get_channel(channel_id)
        if channel is None:
            continue
        if not isinstance(channel, discord.TextChannel) or me is None:
            facts[channel_id] = ChannelFacts(False, False, False, False)
            continue
        try:
            permissions = channel.permissions_for(me)
        except Exception as exc:
            logger.warning("Could not read Aura's permissions in a channel: %s", type(exc).__name__)
            permissions = discord.Permissions.none()
        facts[channel_id] = ChannelFacts(
            is_text=True,
            can_view=permissions.view_channel,
            can_send=permissions.send_messages,
            can_embed=permissions.embed_links,
        )
    return facts
