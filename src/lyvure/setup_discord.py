"""What Discord says about a server's channels, read for the setup logic.

The one translation from discord.py objects into `lyvure.setup_flow.ChannelFacts`,
shared by both ways a server is set up: the `/lyvure-setup` assistant
(lyvure.commands.setup) and the web dashboard's internal setup API
(lyvure.setup_api). Keeping it in one place is what makes "a channel Lyvure cannot
post in is refused" mean the same thing on both surfaces.

Imports discord.py and lyvure.setup_flow only -- no database, no i18n, no model.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from itertools import batched
from typing import Final

import discord

from lyvure.setup_flow import ChannelFacts

logger = logging.getLogger(__name__)

# Bound CPU work between yields when a server uses every text channel.
CHANNEL_BATCH: Final = 25


def channel_facts(guild: discord.Guild, channel_ids: Iterable[int]) -> dict[int, ChannelFacts]:
    """Read what Discord says about each channel and Lyvure's permissions there.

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
        Lyvure has no permission in.
    """
    me = guild.me
    facts: dict[int, ChannelFacts] = {}
    for channel_id in set(channel_ids):
        channel = guild.get_channel(channel_id)
        if channel is None:
            find_thread = getattr(guild, "get_thread", None)
            thread = find_thread(channel_id) if find_thread is not None else None
            if isinstance(thread, discord.Thread):
                facts[channel_id] = ChannelFacts(
                    False, False, False, False, archived=thread.archived
                )
            continue
        if not isinstance(channel, discord.TextChannel):
            facts[channel_id] = ChannelFacts(False, False, False, False)
            continue
        try:
            permissions = (
                channel.permissions_for(me) if me is not None else discord.Permissions.none()
            )
        except Exception as exc:
            logger.warning(
                "Could not read Lyvure's permissions in a channel: %s", type(exc).__name__
            )
            permissions = discord.Permissions.none()
        facts[channel_id] = ChannelFacts(
            is_text=True,
            can_view=permissions.view_channel,
            can_send=permissions.send_messages,
            can_embed=permissions.embed_links,
            can_read_history=permissions.read_message_history,
            can_send_in_threads=permissions.send_messages_in_threads,
            archived=getattr(channel, "archived", False) is True,
        )
    return facts


async def read_channel_facts(
    guild: discord.Guild, channel_ids: Iterable[int]
) -> dict[int, ChannelFacts]:
    """Inspect cached permissions once per channel without monopolizing the event loop."""
    result: dict[int, ChannelFacts] = {}
    for index, batch in enumerate(batched(dict.fromkeys(channel_ids), CHANNEL_BATCH)):
        if index:
            await asyncio.sleep(0)
        result.update(channel_facts(guild, batch))
    return result
