"""Rehydrate a cold reference only while the original message is still eligible."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import Final
from weakref import WeakKeyDictionary

import aiosqlite
import discord

from lyvure.db.extraction_queue import QueuedMessage, clear_batch, queued_message_ids
from lyvure.db.source_guard import Observation, observe, withheld_sources
from lyvure.discord_context import channel_display_name
from lyvure.operations import Incident, alarms_for

logger = logging.getLogger(__name__)

type SourceLoader = Callable[[QueuedMessage], Awaitable[discord.Message | None]]
_FETCH_TIMEOUT_SECONDS: Final = 15.0
_MAX_READS_PER_CHANNEL: Final = 20

_MAX_READS_PER_SWEEP: Final = 100
_MAX_TRANSIENT_FAILURES: Final = 3
_RECOVERY_SECONDS: Final = 30.0


@dataclass(slots=True)
class _Recovery:
    offset: int = 0
    resume_at: float = 0.0


_RECOVERY: Final[WeakKeyDictionary[aiosqlite.Connection, _Recovery]] = WeakKeyDictionary()


class ColdReads:
    """Budget cold reads while continuing to process already-resident sources.

    Notes
    -----
    A single worker visits channels sequentially. Rotate the first retry
    after a service-wide failure or a full sweep budget. Only a position
    and a monotonic time survive the sweep, never channel or message data.
    """

    def __init__(self, db: aiosqlite.Connection, load: SourceLoader) -> None:
        self.state = _RECOVERY.setdefault(db, _Recovery())
        self.alarms = alarms_for(db)
        self._load = load
        self._remaining = _MAX_READS_PER_SWEEP
        self._failures = 0
        self._next = 0

    def channels(self, due: list[int]) -> Iterator[int]:
        """Resume from the next position without pinning a guild identity."""
        start = self.state.offset
        if self.state.resume_at <= monotonic():
            self.state.offset = 0
        for position in range(len(due)):
            index = (start + position) % len(due)
            self._next = index + 1
            yield due[index]

    @property
    def available(self) -> bool:
        return self._remaining > 0 and monotonic() >= self.state.resume_at

    async def fetch(self, row: QueuedMessage) -> discord.Message | None:
        """Reserve one read before dispatch, including timeouts and failures."""
        self._remaining -= 1
        if not self._remaining:
            self.state.offset = self._next
        result = await self._load(row)
        self._failures = 0
        self.alarms.healthy(Incident.HISTORY)
        return result

    def failed(self, exc: OSError | discord.HTTPException | discord.RateLimited) -> None:
        """Honor gateway throttling immediately. Bound other transient errors."""
        self._failures += 1
        delay = _RECOVERY_SECONDS
        if isinstance(exc, discord.RateLimited):
            if math.isfinite(exc.retry_after):
                delay = max(delay, exc.retry_after)
        elif (
            not (isinstance(exc, discord.HTTPException) and exc.status == 429)
            and self._failures < _MAX_TRANSIENT_FAILURES
        ):
            return
        self.state.offset = self._next
        self._remaining = 0
        self.state.resume_at = monotonic() + delay
        self.alarms.failed(Incident.HISTORY)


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
    load: ColdReads | None,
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
    if not batch:
        return []
    with observe(db, batch[0].guild_id) as selection:
        ready = await _resolve(db, batch, load, eligible, selection)
        return [] if selection.expired else ready


async def _resolve(
    db: aiosqlite.Connection,
    batch: list[QueuedMessage],
    load: ColdReads | None,
    eligible: Callable[[discord.Message], bool],
    selection: Observation,
) -> list[QueuedMessage]:
    removed = await withheld(db, batch)
    ready = []
    reads = 0
    try:
        async with asyncio.timeout(_FETCH_TIMEOUT_SECONDS):
            for row in batch:
                if selection.expired:
                    return []
                if row.message_id in removed:
                    continue
                if row.content:
                    ready.append(row)
                    continue
                if load is None or not load.available or reads >= _MAX_READS_PER_CHANNEL:
                    break
                reads += 1
                message = await load.fetch(row)
                if selection.expired:
                    return []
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
    except (OSError, discord.HTTPException, discord.RateLimited) as exc:
        if load is not None:
            load.failed(exc)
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
