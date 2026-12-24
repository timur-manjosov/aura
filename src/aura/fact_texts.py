"""Immutable text input shared by semantic and lexical search."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Final, Protocol
from weakref import WeakSet

# Keep the existing 128-bit lexical cache key.
_DIGEST_BYTES: Final = 16


def fact_set_digest(facts: Sequence[tuple[int, str]]) -> bytes:
    """Return a digest identifying one exact set of (fact ID, content) pairs.

    Parameters
    ----------
    facts
        The pairs, in any order.

    Returns
    -------
    bytes
        A BLAKE2b digest of the pairs sorted by ID, each framed by its ID and
        its content's length, so no two different sets share a byte stream.
    """
    hasher = hashlib.blake2b(digest_size=_DIGEST_BYTES)
    for fact_id, content in sorted(facts):
        encoded = content.encode("utf-8", "surrogatepass")
        hasher.update(fact_id.to_bytes(8, "big", signed=True))
        hasher.update(len(encoded).to_bytes(8, "big"))
        hasher.update(encoded)
    return hasher.digest()


class TextConsumer(Protocol):
    """A derived cache, never a dependency on a particular search algorithm."""

    def invalidate(self, guild_id: int) -> None: ...


@dataclass(frozen=True, eq=False, repr=False)
class TextLifetime:
    """Revoke derived indexes without keeping their source rows alive.

    Notes
    -----
    Several transient vector loads of the same generation can share
    this signal. It owns neither a connection nor any fact or index.
    Matching content is checked separately, by the consumer.
    """

    _mutex: threading.Lock = field(default_factory=threading.Lock, init=False)
    _consumers: WeakSet[TextConsumer] = field(default_factory=WeakSet, init=False)
    _expired: threading.Event = field(default_factory=threading.Event, init=False)

    def subscribe(self, consumer: TextConsumer) -> bool:
        """Check validity and subscribe under one lock before publication."""
        with self._mutex:
            if self._expired.is_set():
                return False
            self._consumers.add(consumer)
            return True

    def expire(self, guild_id: int) -> None:
        """Drop all derived caches, including work that finishes after erasure.

        Notes
        -----
        Notify after releasing the subscription lock. A concurrent publisher
        holds its own cache mutex while subscribing in the opposite direction.
        """
        with self._mutex:
            self._expired.set()
            consumers = list(self._consumers)
            self._consumers.clear()
        for consumer in consumers:
            consumer.invalidate(guild_id)


@dataclass(frozen=True, eq=False, repr=False)
class FactTexts:
    """One immutable snapshot of (fact ID, text) pairs.

    Notes
    -----
    Compute the order-independent fingerprint only for word searches.
    Two simultaneous first reads may compute the same bytes. Warm access
    takes constant time. Full fact objects are never copied here.
    """

    pairs: tuple[tuple[int, str], ...]
    lifetime: TextLifetime = field(default_factory=TextLifetime)

    def subscribe(self, consumer: TextConsumer) -> bool:
        """Register a derived cache only while this generation is valid."""
        return self.lifetime.subscribe(consumer)

    def expire(self, guild_id: int) -> None:
        """Invalidate consumers of this and any equivalent transient snapshot."""
        self.lifetime.expire(guild_id)

    @cached_property
    def digest(self) -> bytes:
        """Fingerprint the exact text including its boundaries."""
        return fact_set_digest(self.pairs)
