"""Immutable text input shared by semantic and lexical search."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Final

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


@dataclass(frozen=True, eq=False, repr=False)
class FactTexts:
    """One generation of immutable (fact ID, text) pairs.

    Notes
    -----
    A new vector snapshot owns new pairs. Compute the order-independent
    fingerprint only for word searches and retain it on that snapshot.
    Two simultaneous first reads may compute the same bytes. Warm access
    takes constant time. The cache keeps no extra copy of full facts.
    """

    pairs: tuple[tuple[int, str], ...]

    @cached_property
    def digest(self) -> bytes:
        """Fingerprint the exact text including its boundaries."""
        return fact_set_digest(self.pairs)
