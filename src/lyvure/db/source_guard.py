"""Source admission shared by live capture, imports and in-flight work.

The separate journal owns the cutoffs. The main store does not keep a second
copy of a member's identity to remember that it has been erased.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import batched
from typing import Final, Protocol
from weakref import WeakKeyDictionary, WeakSet

import aiosqlite

_ID_CHUNK: Final = 500
_MAX_POLICY_READS: Final = 2
type _SourceKey = tuple[aiosqlite.Connection, int, int, int | None]

type Source = tuple[int, int | None]  # message, author


class SourcePolicy(Protocol):
    """Read-only. Implementations never acquire the main connection lock."""

    @property
    def revision(self) -> object | None: ...

    async def withheld(self, guild_id: int, sources: Sequence[Source]) -> set[int]: ...

    async def paused(self, guild_id: int, user_id: int) -> bool: ...

    def actor_tag(self, guild_id: int, user_id: int) -> bytes: ...


_POLICIES: Final[WeakKeyDictionary[aiosqlite.Connection, SourcePolicy]] = WeakKeyDictionary()


def bind_policy(conn: aiosqlite.Connection, policy: SourcePolicy) -> None:
    """Bind the verified history before application code can see this database."""
    _POLICIES[conn] = policy


async def withheld_sources(
    conn: aiosqlite.Connection, guild_id: int, sources: Sequence[Source]
) -> set[int]:
    """Return ineligible message IDs in bounded batches, including historical imports."""
    policy = _POLICIES.get(conn)
    if not sources or policy is None:
        return set()
    return await policy.withheld(guild_id, sources)


async def queued_locked(
    conn: aiosqlite.Connection,
    guild_id: int,
    channel_id: int,
    message_ids: Collection[int],
) -> bool:
    """Check that the entire live batch still exists under a write reservation.

    Notes
    -----
    Apply at both budget reservation and staging. A withdrawal between
    those steps keeps the spent slot, while invalidating the result.
    Bound parameter counts even for large batches.
    """
    for ids in batched(message_ids, _ID_CHUNK):
        placeholders = ",".join("?" for _ in ids)
        [(count,)] = await conn.execute_fetchall(
            "SELECT COUNT(*) FROM extraction_queue WHERE guild_id=? AND channel_id=? "
            f"AND message_id IN ({placeholders})",
            (guild_id, channel_id, *ids),
        )
        if count != len(ids):
            return False
    return bool(message_ids)


async def source_allowed(
    conn: aiosqlite.Connection, guild_id: int, message_id: int, author_id: int | None
) -> bool:
    """Recheck a live source when its policy changes, even during the first lookup.

    Notes
    -----
    A dispatch shares one decision across the two message handlers. The
    writer still checks inside the operation lock. Only the exact input and
    the same immutable ledger head can reuse a previous result. A revoked
    selection or changed head requires a fresh read. Decline this input
    if another change races the single retry.
    """
    shared = _DISPATCH.get()
    key = (conn, guild_id, message_id, author_id)
    if shared is None or shared.key != key:
        return await _check(key, None)
    async with shared.lock:
        return await _check(key, shared)


async def _check(key: _SourceKey, shared: _Decision | None) -> bool:
    conn, guild_id, message_id, author_id = key
    for _ in range(_MAX_POLICY_READS):
        policy = _POLICIES.get(conn)
        if policy is None:
            return True
        revision = policy.revision
        if (
            shared is not None
            and shared.key == key
            and revision is not None
            and shared.revision is revision
        ):
            return shared.allowed
        allowed = not await policy.withheld(guild_id, [(message_id, author_id)])
        if _POLICIES.get(conn) is not policy or policy.revision is not revision:
            continue
        if shared is not None and shared.key == key:
            shared.revision = revision
            shared.allowed = allowed
        return allowed
    return False


async def automatic_paused(conn: aiosqlite.Connection, guild_id: int, user_id: int) -> bool:
    """Check a member's explicit stop while leaving direct commands available."""
    policy = _POLICIES.get(conn)
    return policy is not None and await policy.paused(guild_id, user_id)


class SourceWithdrawn(ValueError):
    """The source is no longer available for a new knowledge write."""


def actor_tag(conn: aiosqlite.Connection, guild_id: int, user_id: int | None) -> bytes | None:
    """Return a journal- and guild-specific diagnostic lookup tag, never a raw ID."""
    policy = _POLICIES.get(conn)
    if user_id is None or policy is None:
        return None
    return policy.actor_tag(guild_id, user_id)


def source_policy(conn: aiosqlite.Connection) -> SourcePolicy | None:
    """Expose the bound policy to the service serializing late author lookups."""
    return _POLICIES.get(conn)


@dataclass(eq=False, slots=True, weakref_slot=True)
class Observation:
    """A live action revocable across an await. No strong registry ownership."""

    user_id: int | None = field(repr=False)
    on_change: Callable[[], None] | None = field(repr=False)
    erasure_only: bool = False
    expired: bool = False


_LIVE: Final[WeakKeyDictionary[aiosqlite.Connection, dict[int, WeakSet[Observation]]]] = (
    WeakKeyDictionary()
)


@contextmanager
def observe(
    conn: aiosqlite.Connection,
    guild_id: int,
    *,
    user_id: int | None = None,
    on_change: Callable[[], None] | None = None,
    erasure_only: bool = False,
) -> Iterator[Observation]:
    """Track only in-flight actions. A server-wide selection follows all erasures."""
    item = Observation(user_id, on_change, erasure_only)
    groups = _LIVE.setdefault(conn, {})
    group = groups.setdefault(guild_id, WeakSet())
    group.add(item)
    try:
        yield item
    finally:
        group.discard(item)
        if not group:
            groups.pop(guild_id, None)


@dataclass(slots=True, repr=False)
class _Decision:
    key: _SourceKey | None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    revision: object | None = None
    allowed: bool = False

    def clear(self) -> None:
        self.key = self.revision = None
        self.allowed = False


_DISPATCH: Final[ContextVar[_Decision | None]] = ContextVar("source_decision", default=None)


@contextmanager
def dispatch_source(
    conn: aiosqlite.Connection, guild_id: int | None, message_id: int, author_id: int
) -> Iterator[None]:
    """Limit reuse to one live event. Drop references on withdrawal and exit.

    Notes
    -----
    An empty history needs no query. History imports, review and other
    messages do not participate. Child tasks can inherit this scope but
    cannot retain a usable decision beyond the dispatch.
    """
    policy = _POLICIES.get(conn)
    if guild_id is None or policy is None or policy.revision is None:
        yield
        return
    selection = _Decision((conn, guild_id, message_id, author_id))
    token = _DISPATCH.set(selection)
    try:
        with observe(conn, guild_id, user_id=author_id, on_change=selection.clear):
            yield
    finally:
        selection.clear()
        _DISPATCH.reset(token)


class GuildMemory(Protocol):
    """Server-scoped buffers need synchronous invalidation on a durable purge."""

    def forget_guild(self, guild_id: int) -> None: ...


_BUFFERS: Final[WeakKeyDictionary[aiosqlite.Connection, WeakSet[GuildMemory]]] = WeakKeyDictionary()


def watch_purges(conn: aiosqlite.Connection, buffer: GuildMemory) -> None:
    """Register a process-local buffer without extending its lifetime."""
    _BUFFERS.setdefault(conn, WeakSet()).add(buffer)


class Snapshot(Protocol):
    """A temporary view of server content held past the initial request."""

    def discard_snapshot(self, guild_id: int | None, user_id: int | None) -> None: ...


_SNAPSHOTS: Final[WeakKeyDictionary[aiosqlite.Connection, WeakSet[Snapshot]]] = WeakKeyDictionary()


def watch_snapshot(conn: aiosqlite.Connection, view: Snapshot) -> None:
    """Track only open views. Never extend the lifetime of an interaction."""
    _SNAPSHOTS.setdefault(conn, WeakSet()).add(view)


def revoke(
    conn: aiosqlite.Connection, guild_id: int | None, user_id: int | None, *, erasure: bool = True
) -> None:
    """Notify matching active tasks synchronously on the event loop."""
    if erasure or user_id is None:
        for view in list(_SNAPSHOTS.get(conn, ())):
            view.discard_snapshot(guild_id, user_id)
    if erasure and guild_id is not None and user_id is None:
        for buffer in list(_BUFFERS.get(conn, ())):
            buffer.forget_guild(guild_id)
    groups = _LIVE.get(conn, {})
    affected = list(groups) if guild_id is None else [guild_id]
    for guild in affected:
        for reader in list(groups.get(guild, ())):
            if reader.expired or (reader.erasure_only and not erasure):
                continue
            if user_id is None or reader.user_id is None or reader.user_id == user_id:
                reader.expired = True
                reader.user_id = None
                if reader.on_change is not None:
                    reader.on_change()
