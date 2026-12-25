"""Keep a per-key cooldown table from growing without bound.

The commands that remember "when did this key last act" in a module-level dict
(`/lyvure-privacy`'s delete button per member, `/lyvure-export` per server)
call `forget_expired` before they record a new stamp. Only entries whose
cooldown has already run out are dropped, so no decision the table makes can
change: an expired stamp lets the next request through exactly as a missing one
does.

Imports nothing from the rest of Lyvure.
"""

from __future__ import annotations

import hashlib
import secrets
from typing import Final

_PROCESS_SALT: Final = secrets.token_bytes(32)
_TAG_BYTES: Final = 16


def member_bucket(user_id: int) -> int:
    """Derive a process-local rate-limit bucket.

    Notes
    -----
    A short cooldown must survive deletion without retaining the Discord ID.
    Buckets are never persisted or shared between processes.
    """
    digest = hashlib.blake2b(
        str(user_id).encode("ascii"), key=_PROCESS_SALT, digest_size=_TAG_BYTES
    )
    return int.from_bytes(digest.digest())


COOLDOWN_TABLE_SOFT_LIMIT: Final[int] = 4_096


def forget_expired(
    stamps: dict[int, float],
    *,
    now: float,
    window: float,
    soft_limit: int = COOLDOWN_TABLE_SOFT_LIMIT,
) -> int:
    """Drop the stamps whose cooldown has run out, once the table is large.

    Parameters
    ----------
    stamps
        Key -> monotonic time of the key's last accepted request. Changed in place.
    now
        The current monotonic time.
    window
        The cooldown in seconds: a stamp at least this old no longer blocks.
    soft_limit
        Nothing is dropped while the table holds at most this many entries.

    Returns
    -------
    int
        How many stamps were dropped.

    Notes
    -----
    The table can still exceed `soft_limit` while more than that many keys are
    inside their window; it is then bounded by the request rate times the
    window, never by the number of keys ever seen. A stamp from the future (a
    monotonic clock never goes back, but a test may pass one) is kept, which is
    the conservative side: it keeps blocking.
    """
    if len(stamps) <= soft_limit:
        return 0
    expired = [key for key, stamp in stamps.items() if now - stamp >= window]
    for key in expired:
        del stamps[key]
    return len(expired)


MAX_COOLDOWN_STAMPS: Final = 65_536


def claim(
    stamps: dict[int, float],
    key: int,
    *,
    now: float,
    window: float,
    capacity: int = MAX_COOLDOWN_STAMPS,
) -> bool:
    """Reserve one slot in monotonic insertion order or refuse at capacity.

    Notes
    -----
    Remove only an expired prefix. Each accepted timestamp enters and
    leaves once. Never refund a live cooldown to accommodate another key.
    """
    expired = []
    for previous, stamp in stamps.items():
        if now - stamp < window:
            break
        expired.append(previous)
    for previous in expired:
        del stamps[previous]
    if key in stamps or len(stamps) >= capacity:
        return False
    stamps[key] = now
    return True
