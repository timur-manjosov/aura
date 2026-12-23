"""Rehydrate a cold reference only while the original message is still eligible."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Final

import aiosqlite
import discord

from aura.db.extraction_queue import QueuedMessage, clear_batch, queued_message_ids
from aura.db.source_guard import withheld_sources
from aura.discord_context import channel_display_name

logger = logging.getLogger(__name__)

type SourceLoader = Callable[[QueuedMessage], Awaitable[discord.Message | None]]
_FETCH_TIMEOUT_SECONDS: Final = 15.0
_MAX_READS_PER_CHANNEL: Final = 20


def discord_loader(client: discord.Client) -> SourceLoader:
    """Resolve only cold references, sequentially within discord.py's rate limiter."""

    async def load(row: QueuedMessage) -> discord.Message | None:
        if not client.is_ready() or client.is_closed():
            raise ConnectionError
        guild = client.get_guild(row.guild_id)
        if guild is None or guild.unavailable:
            raise ConnectionError
        channel = guild.get_channel_or_thread(row.channel_id)
        if not isinstance(channel, (discord.TextChannel, discord.Thread)):
            raise ConnectionError
        try:
            return await channel.fetch_message(row.message_id)
        except discord.NotFound:
            return None

    return load


async def withheld(db: aiosqlite.Connection, batch: Sequence[QueuedMessage]) -> set[int]:
    """Batch-check privacy changes across an external await."""
    if not batch:
        return set()
    guild_id = batch[0].guild_id
    if any(row.guild_id != guild_id for row in batch):
        raise ValueError("Inconsistent source scope")
    return await withheld_sources(db, guild_id, [(row.message_id, row.author_id) for row in batch])


async def still_queued(db: aiosqlite.Connection, batch: list[QueuedMessage]) -> bool:
    """Invalidate the whole model context if any source was withdrawn."""
    ids = [row.message_id for row in batch]
    live = await queued_message_ids(db, channel_id=batch[0].channel_id, message_ids=ids)
    return len(live) == len(ids) and not await withheld(db, batch)


async def resolve(
    db: aiosqlite.Connection,
    batch: list[QueuedMessage],
    load: SourceLoader | None,
    eligible: Callable[[discord.Message], bool],
) -> list[QueuedMessage]:
    """Read an eligible prefix. No transient failure consumes a paid slot.

    Notes
    -----
    Warm batches need no Discord reads. A restart loses text, not references.
    An edited, deleted or unverifiable source cannot silently change a batch.
    Keep unresolved work queued, with at most one bounded cold read sequence
    per channel and sweep, outside any database lock.
    """
    removed = await withheld(db, batch)
    ready = []
    reads = 0
    try:
        async with asyncio.timeout(_FETCH_TIMEOUT_SECONDS):
            for row in batch:
                if row.message_id in removed:
                    continue
                if row.content:
                    ready.append(row)
                    continue
                if load is None or reads >= _MAX_READS_PER_CHANNEL:
                    break
                reads += 1
                message = await load(row)
                if (
                    message is None
                    or message.guild is None
                    or message.guild.id != row.guild_id
                    or message.channel.id != row.channel_id
                    or message.id != row.message_id
                    or (row.author_id is not None and message.author.id != row.author_id)
                    or message.created_at != row.message_created_at
                    or message.edited_at is not None
                    or not eligible(message)
                ):
                    removed.add(row.message_id)
                    continue
                ready.append(
                    row.model_copy(
                        update={
                            "content": message.content,
                            "channel_name": channel_display_name(message.channel, row.channel_id),
                            "author_id": message.author.id,
                        }
                    )
                )
    except (OSError, discord.HTTPException, discord.RateLimited):
        logger.warning(
            "Capture source read temporarily unavailable. Check gateway and history access."
        )
    if reads and ready:
        # Legacy references may reveal their author only during this read.
        # Remove withdrawn rows now so they cannot stall the channel forever.
        removed.update(await withheld(db, ready))
        if removed:
            ready = [row for row in ready if row.message_id not in removed]
    if removed:
        await clear_batch(db, channel_id=batch[0].channel_id, message_ids=list(removed))
    if reads and ready and not await still_queued(db, ready):
        return []
    return ready
