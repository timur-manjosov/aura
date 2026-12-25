"""Bounded semantic snapshots, shared by question matching and extraction."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from itertools import chain
from typing import Final
from weakref import WeakKeyDictionary, WeakValueDictionary

import aiosqlite
import numpy as np

from lyvure.db.connection import connection_lock
from lyvure.db.models import Fact
from lyvure.db.repository import IndexSource, active_index_page
from lyvure.db.vector_sources import active_variant_vectors, idle_version_locked, watch_vectors
from lyvure.fact_texts import FactTexts, TextLifetime

logger = logging.getLogger(__name__)
EMBEDDING_DTYPE: Final = np.float32
_MAX_GUILDS: Final = 64
_MAX_BYTES: Final = 128 * 1024 * 1024
_BUILD_ATTEMPTS: Final = 3
_CONCURRENT_BUILDS: Final = 2
# One turn reads up to 3 MiB of standard canonical vectors.
_PAGE: Final = 2048


def _copy(source: Fact | IndexSource) -> Fact:
    """Materialize one independent result from a stored row or an in-memory model."""
    return source.to_fact() if isinstance(source, IndexSource) else source.model_copy()


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class SimilarityScores:
    """All active scores before any top-k cut, without exporting mutable facts.

    Notes
    -----
    Texts and IDs belong to one immutable index generation. A search holds
    one float64 array. Only the final selections need Pydantic copies.
    """

    texts: FactTexts
    ids: np.ndarray
    values: np.ndarray
    _facts: tuple[Fact | IndexSource, ...]

    def __len__(self) -> int:
        return len(self.texts.pairs)

    def copy_at(self, position: int) -> Fact:
        """Return a caller-owned fact without copying the rest of the guild."""
        return _copy(self._facts[position])


@dataclass(frozen=True, slots=True)
class VectorIndex:
    """One immutable search snapshot. Only copies of ranked facts leave the cache.

    Notes
    -----
    For F facts, R representations and dimension D, build and space are
    O(RD + F). A query costs O(RD + F log F) and O(R + D) temporary space.
    Keep the float64 operations in their original order for threshold ties.
    """

    _facts: tuple[Fact | IndexSource, ...]
    ids: np.ndarray
    starts: np.ndarray
    usable: np.ndarray
    matrix: np.ndarray
    norms: np.ndarray
    estimated_bytes: int
    texts: FactTexts

    @property
    def facts(self) -> tuple[Fact, ...]:
        """Materialize a full copy for inspection. Searches copy only the winners.

        Notes
        -----
        Materializing every fact costs O(n). Keep that work out of ordinary
        ranking and give inspection callers independent objects.
        """
        return tuple(_copy(source) for source in self._facts)

    @classmethod
    def build(
        cls,
        facts: Sequence[Fact | IndexSource],
        variants: Iterable[tuple[int, bytes]],
        dimension: int,
    ) -> VectorIndex:
        """Group each canonical vector with its alternatives and precompute norms."""
        grouped: dict[int, list[bytes]] = {}
        for fact_id, vector in variants:
            grouped.setdefault(fact_id, []).append(vector)
        starts = np.empty(len(facts), dtype=np.intp)
        ids = np.empty(len(facts), dtype=np.int64)
        blobs: list[bytes] = []
        size = 0
        for i, fact in enumerate(facts):
            ids[i] = fact.id
            starts[i] = len(blobs)
            blobs.append(fact.embedding)
            blobs.extend(grouped.get(fact.id, ()))
            # Conservative allowance for the Fact, strings and Python metadata.
            size += 2048 + 4 * len(fact.content) + len(fact.embedding)

        width = dimension * np.dtype(EMBEDDING_DTYPE).itemsize
        usable = np.fromiter((width > 0 and len(b) == width for b in blobs), bool, len(blobs))
        valid = b"".join(b for b, ok in zip(blobs, usable, strict=True) if ok)
        matrix = (
            np.frombuffer(valid, dtype=EMBEDDING_DTYPE)
            .reshape(int(usable.sum()), dimension)
            .astype(np.float64)
        )
        with np.errstate(invalid="ignore", over="ignore"):
            norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
        for array in (ids, starts, usable, matrix, norms):
            array.flags.writeable = False
            size += array.nbytes
        missing = len(usable) - len(matrix)
        if missing:
            logger.warning(
                "Skipping %d stored vector(s) of another dimension than EMBEDDING_MODEL", missing
            )
        # Reuse text references across searches. No second string or embedding.
        terms = tuple((fact.id, fact.content) for fact in facts)
        texts = FactTexts(terms)
        size += sys.getsizeof(terms) + sum(sys.getsizeof(pair) for pair in terms)
        size += sys.getsizeof(texts) + sys.getsizeof(vars(texts))
        return cls(tuple(facts), ids, starts, usable, matrix, norms, size, texts)

    def scores(self, embedding: np.ndarray) -> np.ndarray:
        """Maximize finite cosine scores per fact. NaN means no usable representation."""
        if not self._facts:
            return np.empty(0, dtype=np.float64)
        query = np.asarray(embedding, dtype=np.float64).ravel()
        scores = np.full(len(self.usable), np.nan, dtype=np.float64)
        if len(self.matrix):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                norm = float(np.linalg.norm(query))
                products = (self.matrix @ (query / norm)) / self.norms
            scores[self.usable] = np.where((self.norms == 0) | (norm == 0), 0.0, products)
        scores[~np.isfinite(scores)] = np.nan
        return np.fmax.reduceat(scores, self.starts)

    def compare_all(self, embedding: np.ndarray) -> SimilarityScores:
        """Reuse the index order until the consumer ranks the combined signals."""
        values = self.scores(embedding)
        values.flags.writeable = False
        return SimilarityScores(self.texts, self.ids, values, self._facts)

    def best(self, embedding: np.ndarray) -> tuple[Fact | None, float]:
        """Select one finite extraction hint in linear time, ties by fact ID."""
        scores = self.scores(embedding)
        finite = np.isfinite(scores)
        if not finite.all():
            logger.warning("Excluding non-finite similarities from the dedup check")
        if not finite.any():
            return None, 0.0
        high = float(np.max(scores[finite]))
        tied = np.flatnonzero(scores == high)
        winner = tied[np.argmin(self.ids[tied])]
        return _copy(self._facts[winner]), high

    def rank(self, embedding: np.ndarray, top_k: int) -> list[tuple[Fact, float]]:
        """Sort finite scores first and break all ties by fact ID."""
        scores = self.scores(embedding)
        order = np.lexsort((self.ids, -scores))[: max(top_k, 0)]
        return [(_copy(self._facts[i]), float(scores[i])) for i in order]


@dataclass(slots=True)
class _Version:
    """Identity is the version token. Invalidation removes it even during a build."""

    dimension: int
    index: VectorIndex | None = None


@dataclass(slots=True)
class _Readers:
    """One FIFO of overlapping readers. Never a long-lived cache entry."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    participants: int = 0
    publications: int = 0
    pending: _Version | None = None


class _Cache:
    """One LRU per open database. A guild's concurrent cold readers share a build."""

    def __init__(self) -> None:
        self.builders: dict[int, _Readers] = {}
        self.cold_slots = asyncio.Semaphore(_CONCURRENT_BUILDS)
        self.installed: bool | None = None
        self._mutex = threading.Lock()
        self._external: int | None = None
        self._entries: OrderedDict[int, _Version] = OrderedDict()
        # Only a reader or a bounded word index can keep a signal alive.
        self._signals: WeakValueDictionary[int, TextLifetime] = WeakValueDictionary()
        self._size = 0

    @asynccontextmanager
    async def builder(self, guild_id: int) -> AsyncIterator[int]:
        """Only requests already queued at publication may borrow an oversize result.

        Notes
        -----
        Record arrival before the first wait. Even cancellation while queued
        releases a participant. The last departure removes the whole group.
        """
        with self._mutex:
            group = self.builders.setdefault(guild_id, _Readers())
            group.participants += 1
            arrived = group.publications
        try:
            async with group.lock:
                yield arrived
        finally:
            with self._mutex:
                group.participants -= 1
                if not group.participants:
                    del self.builders[guild_id]

    def _drop(self, guild_id: int) -> None:
        group = self.builders.get(guild_id)
        if group is not None:
            group.pending = None
        signal = self._signals.pop(guild_id, None)
        if signal is not None:
            signal.expire(guild_id)
        entry = self._entries.pop(guild_id, None)
        if entry is not None and entry.index is not None:
            self._size -= entry.index.estimated_bytes
            entry.index.texts.expire(guild_id)

    def invalidate(self, guild_id: int) -> None:
        """Forget local changes immediately on SQLite's worker thread."""
        with self._mutex:
            self._drop(guild_id)

    def version(self, guild_id: int, dimension: int, external: int, arrived: int) -> _Version:
        """Other connections lack local notifications, so their commits clear all hits.

        Notes
        -----
        The version is connection-local. Discarding all generations covers
        edits made without this connection's temporary triggers.
        """
        with self._mutex:
            if external != self._external:
                self._external = external
                for owner in (*self._entries, *self._signals):
                    self._drop(owner)
                for group in self.builders.values():
                    group.pending = None
                self._size = 0
            group = self.builders[guild_id]
            handoff = group.pending
            if (
                arrived < group.publications
                and handoff is not None
                and handoff.dimension == dimension
                and handoff.index is not None
            ):
                return handoff
            entry = self._entries.get(guild_id)
            if entry is not None and entry.dimension != dimension:
                self._drop(guild_id)
                entry = None
            if entry is None:
                # LRU eviction must never masquerade as a write to an in-flight build.
                group.pending = entry = _Version(dimension)
            else:
                self._entries.move_to_end(guild_id)
            return entry

    def building(self, guild_id: int, version: _Version) -> bool:
        """Avoid loading more pages after the local writer invalidates the first.

        Notes
        -----
        Early abandonment saves the remaining page reads. Publication still
        checks the final revision for changes during the last page.
        """
        with self._mutex:
            return self.builders[guild_id].pending is version

    def publish(self, guild_id: int, version: _Version, index: VectorIndex) -> VectorIndex | None:
        """Return a current snapshot, sharing only invalidation across oversized loads.

        Notes
        -----
        A vector matrix and a word index have independent sizes and budgets.
        Let the latter survive only while we can still revoke it. The next
        vector read reloads all rows and must pass the same digest check.
        """
        with self._mutex:
            group = self.builders[guild_id]
            if group.pending is not version:
                return None
            if index.estimated_bytes > _MAX_BYTES:
                signal = self._signals.setdefault(guild_id, index.texts.lifetime)
                if signal is not index.texts.lifetime:
                    index = replace(index, texts=FactTexts(index.texts.pairs, signal))
                group.publications += 1
            else:
                previous = self._signals.pop(guild_id, None)
                if previous is not None:
                    previous.expire(guild_id)
                group.pending = None
                self._size += index.estimated_bytes
                self._entries[guild_id] = version
                while len(self._entries) > _MAX_GUILDS or self._size > _MAX_BYTES:
                    self._drop(next(iter(self._entries)))
            version.index = index
            return index


_CACHES: Final[WeakKeyDictionary[aiosqlite.Connection, _Cache]] = WeakKeyDictionary()


class _Abandoned(Exception):
    """Stop a partial read. Retry under the same limit as a late write."""


async def _build(
    conn: aiosqlite.Connection, guild_id: int, dimension: int, version: _Version | None = None
) -> VectorIndex:
    """Yield the writer between indexed pages, then assemble in original ID order.

    Notes
    -----
    Descending pages cannot chase new inserts. Every active variant has
    exactly one canonical parent and thus one page. Only the versioned
    path can discard a partial snapshot on mutation. Keep the two original
    reads for unversioned callers, including open transactions.
    """
    if version is None:
        facts = await active_index_page(conn, guild_id)
        variants = await active_variant_vectors(conn, guild_id)
        return await asyncio.to_thread(VectorIndex.build, facts, variants, dimension)

    before_id: int | None = None
    pages: list[list[IndexSource]] = []
    alternatives: list[Iterable[tuple[int, bytes]]] = []
    while True:
        page = await active_index_page(conn, guild_id, newest=_PAGE, before_id=before_id)
        if not page:
            break
        pages.append(page)
        alternatives.append(
            await active_variant_vectors(conn, guild_id, span=(page[0].id, page[-1].id))
        )
        if not _CACHES[conn].building(guild_id, version):
            raise _Abandoned
        if len(page) < _PAGE:
            break
        before_id = page[0].id

    def assemble() -> VectorIndex:
        facts = list(chain.from_iterable(reversed(pages)))
        return VectorIndex.build(facts, chain.from_iterable(alternatives), dimension)

    return await asyncio.to_thread(assemble)


async def active_index(conn: aiosqlite.Connection, guild_id: int, dimension: int) -> VectorIndex:
    """Get one consistent active-set version, including at the post-grace lookup.

    Notes
    -----
    Local triggers invalidate by guild. SQLite data_version covers external
    commits. Check both again before publishing a cold build. Uncommitted
    reads must never seed a cache that could outlive a rollback.
    """
    cache = _CACHES.get(conn)
    if cache is None:
        _CACHES[conn] = cache = _Cache()
    async with cache.builder(guild_id) as arrived:
        for _ in range(_BUILD_ATTEMPTS):
            async with connection_lock(conn):
                stamp = await idle_version_locked(conn)
                if stamp is None:
                    break
                if cache.installed is None:
                    cache.installed = watch_vectors(conn, cache.invalidate)
                if not cache.installed:
                    break
                version = cache.version(guild_id, dimension, stamp, arrived)
                if version.index is not None:
                    return version.index

            async with cache.cold_slots:
                try:
                    index = await _build(conn, guild_id, dimension, version)
                except _Abandoned:
                    continue
            async with connection_lock(conn):
                if stamp != await idle_version_locked(conn):
                    continue
                published = cache.publish(guild_id, version, index)
                if published is not None:
                    return published
        else:
            logger.warning(
                "Knowledge changed throughout vector indexing, withholding stale results"
            )
            return VectorIndex.build([], (), dimension)
        async with cache.cold_slots:
            uncached = await _build(conn, guild_id, dimension)
            uncached.texts.expire(guild_id)
            return uncached
