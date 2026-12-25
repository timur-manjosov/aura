"""A bounded, thread-safe memo of each guild's lexical index.

Building a guild's `LexicalIndex` tokenizes every active fact. Reuse its
inverted lists while the exact text set stays the same.

**Keyed by the facts themselves, not by a guess at whether they changed.** An
entry is stored under a digest of every (fact ID, content) pair it was built
from, and is used only for a request whose current active facts produce the
same digest. Any change at all -- a fact added, superseded, deleted, its text
edited by hand in the database, a fact turned active again -- changes the
digest, so a stale index cannot be returned; there is no hook to forget and no
counter to drift. Immutable snapshots reuse their digest. Independent
lists still get a fresh digest each time.

**Bounded.** At most `max_guilds` guilds and `max_bytes` of estimated index
memory are held, least recently used evicted first. A single guild whose index
alone exceeds the byte budget is still indexed and scored -- its facts are never
dropped -- but not kept, and that is logged once per guild per process.

Keep the lexical index, its digest and a content-free invalidation signal.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final
from weakref import ReferenceType, ref

from lyvure.fact_texts import FactTexts, TextLifetime
from lyvure.fact_texts import fact_set_digest as fact_set_digest
from lyvure.retrieval.lexical import LexicalIndex

logger = logging.getLogger(__name__)

# How many guilds' indexes are kept. Far above the handful of guilds Lyvure
# serves today; the byte budget below is the bound that matters for memory,
# this one keeps the bookkeeping small however many tiny guilds exist.
DEFAULT_MAX_GUILDS: Final = 256

# How much estimated index memory is kept in total. Measured with tracemalloc:
# an index grows more slowly than its facts, because the n-grams a language
# uses are limited -- 4 MB for 2,000 facts of entirely distinct random words,
# 7 MB for 10,000 of them, 0.4 MB for 2,000 facts of ordinary, overlapping
# text. 64 MB therefore holds every guild of realistic size many times over,
# and bounds the worst case at a fraction of what the embedding model itself
# occupies.
DEFAULT_MAX_BYTES: Final = 64 * 1024 * 1024

# How many guild IDs the "too large to cache" note remembers, so a process
# running for months cannot grow this set without bound.
_MAX_REMEMBERED_UNCACHED_GUILDS: Final = 1024


@dataclass(frozen=True, slots=True)
class _Entry:
    digest: bytes
    index: LexicalIndex
    source: ReferenceType[FactTexts] | None
    lifetime: TextLifetime | None


@dataclass(frozen=True, slots=True)
class CacheStatistics:
    """What the cache has done since it was created.

    Attributes
    ----------
    hits
        Requests served from a stored index.
    builds
        Indexes built because none matched the request's facts.
    evictions
        Indexes dropped to stay within the bounds.
    guilds
        Guilds currently held.
    cached_bytes
        Estimated memory of the held indexes.
    """

    hits: int
    builds: int
    evictions: int
    guilds: int
    cached_bytes: int


class LexicalIndexCache:
    """One lexical index per guild, rebuilt whenever the guild's active facts differ.

    Parameters
    ----------
    max_guilds
        How many guilds to keep. At least 1.
    max_bytes
        How much estimated index memory to keep in total. At least 1.

    Raises
    ------
    ValueError
        If either bound is below 1.

    Notes
    -----
    Safe to call from several threads at once: the bookkeeping is done under a
    lock, the build outside it. Concurrent bot requests share the work on
    an identical snapshot. Independent lists or loops may still build in
    parallel. Only matching digests are served from the persistent LRU.
    """

    def __init__(
        self, *, max_guilds: int = DEFAULT_MAX_GUILDS, max_bytes: int = DEFAULT_MAX_BYTES
    ) -> None:
        if max_guilds < 1 or max_bytes < 1:
            raise ValueError("both cache bounds must be at least 1")
        self._max_guilds = max_guilds
        self._max_bytes = max_bytes
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._cached_bytes = 0
        self._hits = 0
        self._builds = 0
        self._evictions = 0
        self._noted_uncached_guilds: set[int] = set()
        self._lock = threading.Lock()
        self._job_lock = threading.Lock()
        self._jobs: dict[
            tuple[asyncio.AbstractEventLoop, int, FactTexts], asyncio.Task[LexicalIndex]
        ] = {}

    def _warm(self, guild_id: int, facts: FactTexts) -> LexicalIndex | None:
        """Check immutable identity without waiting for a worker or hashing on the loop."""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            entry = self._entries.get(guild_id)
            if entry is None or entry.source is None or entry.source() is not facts:
                return None
            self._entries.move_to_end(guild_id)
            self._hits += 1
            return entry.index
        finally:
            self._lock.release()

    async def for_snapshot(self, guild_id: int, facts: FactTexts) -> LexicalIndex:
        """Share one in-flight index, never a question, ranking or selected fact.

        Notes
        -----
        Snapshot identity is narrower than text equality. A changed snapshot
        starts independently, even during erasure. Waiting readers do not
        occupy executor threads. Cancellation releases only that waiter.
        Completed jobs leave no second cache, including on failure or when
        the usual memory limit forbids retaining the result.
        """
        if (cached := self._warm(guild_id, facts)) is not None:
            return cached
        key = (asyncio.get_running_loop(), guild_id, facts)

        def release(done: asyncio.Task[LexicalIndex]) -> None:
            with self._job_lock:
                if self._jobs.get(key) is done:
                    del self._jobs[key]
            if not done.cancelled():
                # Even the last reader may have gone away during the build.
                done.exception()

        with self._job_lock:
            job = self._jobs.get(key)
            if job is None or job.done():
                job = asyncio.create_task(asyncio.to_thread(self.index_for, guild_id, facts))
                self._jobs[key] = job
                job.add_done_callback(release)
        return await asyncio.shield(job)

    def index_for(
        self, guild_id: int, facts: Sequence[tuple[int, str]] | FactTexts
    ) -> LexicalIndex:
        """Return the index of exactly these facts, built now or kept from before.

        Parameters
        ----------
        guild_id
            The guild the facts belong to.
        facts
            The current active texts as an immutable snapshot or individual pairs.

        Returns
        -------
        LexicalIndex
            An index built from exactly `facts`.
        """
        digest = facts.digest if isinstance(facts, FactTexts) else fact_set_digest(facts)
        with self._lock:
            entry = self._entries.get(guild_id)
            if entry is not None and entry.digest == digest:
                if isinstance(facts, FactTexts) and facts.subscribe(self):
                    # An equivalent replacement still owns its own invalidation.
                    self._entries[guild_id] = _Entry(
                        digest, entry.index, ref(facts), facts.lifetime
                    )
                self._entries.move_to_end(guild_id)
                self._hits += 1
                return entry.index

        index = LexicalIndex.build(facts.pairs if isinstance(facts, FactTexts) else facts)

        with self._lock:
            self._builds += 1
            lifetime = facts.lifetime if isinstance(facts, FactTexts) else None
            if lifetime is not None and not lifetime.subscribe(self):
                return index
            self._forget(guild_id)
            if index.estimated_bytes > self._max_bytes:
                self._note_uncached(guild_id, index.estimated_bytes)
                return index
            source = ref(facts) if isinstance(facts, FactTexts) else None
            self._entries[guild_id] = _Entry(digest, index, source, lifetime)
            self._cached_bytes += index.estimated_bytes
            while len(self._entries) > self._max_guilds or self._cached_bytes > self._max_bytes:
                self._forget(next(iter(self._entries)))
                self._evictions += 1
        return index

    def invalidate(self, guild_id: int) -> None:
        """Remove the derived tokens synchronously with their source generation."""
        with self._lock:
            self._forget(guild_id)
            self._noted_uncached_guilds.discard(guild_id)

    def statistics(self) -> CacheStatistics:
        """Return a consistent snapshot of the cache's counters.

        Returns
        -------
        CacheStatistics
            Counters and current size, read under the lock.
        """
        with self._lock:
            return CacheStatistics(
                hits=self._hits,
                builds=self._builds,
                evictions=self._evictions,
                guilds=len(self._entries),
                cached_bytes=self._cached_bytes,
            )

    def clear(self) -> None:
        """Drop every kept index. The counters are kept."""
        with self._lock:
            self._entries.clear()
            self._cached_bytes = 0

    def _forget(self, guild_id: int) -> None:
        """Drop one guild's entry, if any. Caller holds the lock."""
        entry = self._entries.pop(guild_id, None)
        if entry is not None:
            self._cached_bytes -= entry.index.estimated_bytes

    def _note_uncached(self, guild_id: int, estimated_bytes: int) -> None:
        """Log, once per guild, that its index is too large to keep. Caller holds the lock."""
        if guild_id in self._noted_uncached_guilds:
            return
        if len(self._noted_uncached_guilds) >= _MAX_REMEMBERED_UNCACHED_GUILDS:
            self._noted_uncached_guilds.clear()
        self._noted_uncached_guilds.add(guild_id)
        logger.warning(
            "A guild's lexical index (about %d bytes) exceeds the index cache (%d bytes): "
            "it is rebuilt for every /lyvure-ask question. Every fact is still searched.",
            estimated_bytes,
            self._max_bytes,
        )
