"""A hint, not a lock: who last started a checkout for a server, kept in memory for a while.

Two admins of one server paying within minutes of each other can both be
charged: the "already subscribed" check sees a subscription only once its
webhook has arrived (web/README.md, Phase 4c known limits). Stufe 6b narrows
that window with a WARNING, deliberately not a refusal: a refusal could block
exactly the admin who really wants to pay, if the first one abandoned the
Stripe page -- the same reasoning that kept a per-server reservation out in
Phase 4c.

So the checkout route asks `concurrent_minutes` before it creates a session.
When ANOTHER user started one for the same server within the checkout
session's lifetime, the caller is told how many minutes ago and must confirm
to go on; the same user is never warned about their own second tab (Stripe's
idempotency key already reuses their session).

Memory only, bounded by `max_entries` (least recently started first out),
each entry expiring with the checkout session's own lifetime. A restart
forgets everything: the warning is then simply not shown, which is the state
before Stufe 6b and never a broken purchase. Nothing here names a user in a
log line.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class _Intent:
    user_id: str
    started_at: float


class CheckoutIntents:
    """The most recent checkout start per server, expiring and bounded.

    Parameters
    ----------
    ttl_seconds
        How long an entry counts: the checkout session's lifetime.
    max_entries
        How many servers are remembered at most.
    clock
        Monotonic seconds; injected for tests.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float,
        max_entries: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds <= 0 or max_entries < 1:
            raise ValueError("ttl_seconds must be positive and max_entries at least 1")
        self._ttl = ttl_seconds
        self._max = max_entries
        self._clock = clock
        self._by_guild: OrderedDict[str, _Intent] = OrderedDict()

    def __len__(self) -> int:
        return len(self._by_guild)

    def _live(self, guild_id: str, now: float) -> _Intent | None:
        intent = self._by_guild.get(guild_id)
        if intent is None:
            return None
        if now - intent.started_at >= self._ttl or now < intent.started_at:
            del self._by_guild[guild_id]
            return None
        return intent

    def concurrent_minutes(self, guild_id: str, user_id: str) -> int | None:
        """Return how many minutes ago another user started a checkout for this server.

        Parameters
        ----------
        guild_id
            The server, canonical.
        user_id
            The caller.

        Returns
        -------
        int or None
            Whole minutes, at least 1, when another user's checkout for this
            server is still within its lifetime; None otherwise -- including
            for the caller's own earlier checkout.
        """
        now = self._clock()
        intent = self._live(guild_id, now)
        if intent is None or intent.user_id == user_id:
            return None
        return max(1, math.ceil((now - intent.started_at) / 60))

    def record(self, guild_id: str, user_id: str) -> None:
        """Note that `user_id` just started a checkout for `guild_id`.

        Parameters
        ----------
        guild_id
            The server, canonical.
        user_id
            Who started it.

        Returns
        -------
        None
            The newest start replaces any older one for the server; the
            oldest server is forgotten when more than `max_entries` are held.
        """
        self._by_guild[guild_id] = _Intent(user_id=user_id, started_at=self._clock())
        self._by_guild.move_to_end(guild_id)
        while len(self._by_guild) > self._max:
            self._by_guild.popitem(last=False)
