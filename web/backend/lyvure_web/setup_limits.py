"""Limits on reading and changing a server's setup, per signed-in user and per server.

The per-address limits in lyvure_web.rate_limit run before a route reads a byte,
so they cannot know who is signed in or which server a request is for. A setup
change is worth limiting by both: one person with many sessions or addresses is
still one person, and many admins of one server are still one server whose
settings -- and whose bot-side member lookups and writes -- are being spent.
So the apply route asks this limiter after it has authenticated the caller and
validated the server ID, and before it asks Discord or the bot anything.

The caller charges a user attempt before checking the server allowance.
Each individual decision runs without yielding to another request.

Memory is bounded per bucket by `max_tracked_keys`, least recently seen first,
the same safe direction as lyvure_web.rate_limit: a forgotten key starts again
from a full bucket.

Shares the web service's bounded token bucket implementation.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from lyvure_web.rate_limit import BucketPolicy, TokenBuckets


class SetupLimiter:
    """Token buckets for setup: changes per user and per server, reads per user.

    Parameters
    ----------
    user_policy
        Burst and refill rate of changes per signed-in user.
    guild_policy
        Burst and refill rate of changes per server.
    read_policy
        Burst and refill rate of setup reads per signed-in user.
    max_tracked_keys
        How many users, and how many servers, are remembered at most.
    clock
        A monotonic clock in seconds; injectable for tests.

    Raises
    ------
    ValueError
        If `max_tracked_keys` is below one or a policy is not positive.

    Notes
    -----
    Synchronous, awaiting nothing, so under asyncio a check-and-take can never
    interleave with another request's.
    """

    def __init__(
        self,
        *,
        user_policy: BucketPolicy,
        guild_policy: BucketPolicy,
        read_policy: BucketPolicy,
        max_tracked_keys: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_tracked_keys < 1:
            raise ValueError("max_tracked_keys must be at least 1")
        for policy in (user_policy, guild_policy, read_policy):
            if policy.burst < 1 or not policy.per_minute > 0:
                raise ValueError("a setup limit policy must be positive")
        self._users = TokenBuckets(user_policy, max_tracked_keys=max_tracked_keys)
        self._guilds = TokenBuckets(guild_policy, max_tracked_keys=max_tracked_keys)
        self._reads = TokenBuckets(read_policy, max_tracked_keys=max_tracked_keys)
        self._clock = clock

    async def expire(self) -> None:
        """Sweep full, inactive buckets independently of new traffic."""
        now = self._clock()
        for group in (self._users, self._guilds, self._reads):
            await group.expire(now)

    def clear(self) -> None:
        """Drop all allowance state at shutdown."""
        for group in (self._users, self._guilds, self._reads):
            group.clear()

    def tracked(self) -> tuple[int, int, int]:
        """Return how many keys each bucket remembers.

        Returns
        -------
        tuple[int, int, int]
            Users (changes), servers, users (reads); never more than
            `max_tracked_keys` each.
        """
        return len(self._users), len(self._guilds), len(self._reads)

    def acquire_read(self, user_id: str) -> int | None:
        """Take one token from the user's read bucket.

        Parameters
        ----------
        user_id
            The signed-in user.

        Returns
        -------
        int or None
            As `acquire_user`, for reads.

        Notes
        -----
        Every read is a member lookup by the bot against Discord, spent on the
        bot's own rate limits; one person may not spend them without bound.
        """
        return self._take(self._reads, user_id)

    def acquire_user(self, user_id: str) -> int | None:
        """Take one token from the user's bucket.

        Parameters
        ----------
        user_id
            The signed-in user.

        Returns
        -------
        int or None
            None when the user may go ahead (token taken); otherwise the whole
            seconds until the bucket has a token again (at least 1), and
            nothing taken.
        """
        return self._take(self._users, user_id)

    def acquire_guild(self, guild_id: str) -> int | None:
        """Take one token from the server's bucket.

        Parameters
        ----------
        guild_id
            The server the change is for. Call only once the caller is known
            to manage it, so nobody else can spend its allowance.

        Returns
        -------
        int or None
            As `acquire_user`, for the server's bucket.
        """
        return self._take(self._guilds, guild_id)

    def _take(self, buckets: TokenBuckets, key: str) -> int | None:
        allowance = buckets.refilled(key, self._clock())
        if allowance.tokens < 1.0:
            return buckets.retry_after(allowance)
        allowance.tokens -= 1.0
        return None
