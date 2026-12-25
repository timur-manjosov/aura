"""A short-lived, per-user cache of the guilds a signed-in user belongs to.

One page load asks for the same user's guild list more than once: the guild
list and the billing view each need it, and the frontend requests both at the
same moment. Discord's per-user bucket on ``/users/@me/guilds`` allows far
less than that -- in production the second call of one page load, 400 ms after
the first, was answered 429, and the billing view failed with it. No test
could see this, because the Discord double never rate-limited.

So the answer is reused for a short time, and concurrent requests for the same
user share one call (a single flight per user): N simultaneous requests cost
one Discord round trip, not N.

Invariants:

* Keyed by a SHA-256 digest of the access token, never the token itself, so
  this structure holds no credential. A refreshed or newly issued token is a
  new key. Session rotation, expiry and logout retire the old key and
  its pending request.
* Bounded: at most ``max_entries`` users are remembered, least recently used
  forgotten first, because every signed-in user adds one.
* A credential failure (DiscordAuthError) drops the user's entry and is never
  masked by a cached answer: a revoked authorization ends the session.
* Other failures may be bridged by an entry within the stale tolerance, the
  same rule lyvure_web.bot_guilds applies to Lyvure's own membership; past it, the
  failure propagates and the caller fails closed.

Imports only the Discord client; knows nothing about sessions or routes.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from lyvure_web.discord_api import (
    DiscordAPIError,
    DiscordAuthError,
    DiscordClient,
    DiscordUnavailableError,
    PartialGuild,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Entry:
    guilds: tuple[PartialGuild, ...]
    fetched_at: float


def _cache_key(access_token: str) -> str:
    return hashlib.sha256(access_token.encode("utf-8")).hexdigest()


class UserGuildCache:
    """TTL cache over each user's ``/users/@me/guilds``, with one fetch in flight per user.

    Construct it inside the running event loop (the application lifespan does,
    and tests build one per test): in-flight fetches are tasks on that loop.

    Parameters
    ----------
    client
        The Discord client the guild lists are fetched with.
    ttl_seconds
        How long a fetched list is served without asking Discord again.
    stale_tolerance_seconds
        How far past the TTL a list may still be served when a refresh fails
        for any reason other than a rejected credential.
    max_entries
        How many users' lists are remembered at most.
    monotonic
        The clock; injectable so tests need no sleeps.

    Raises
    ------
    ValueError
        If ``ttl_seconds`` or ``max_entries`` is not positive, or
        ``stale_tolerance_seconds`` is negative.
    """

    def __init__(
        self,
        client: DiscordClient,
        *,
        ttl_seconds: float,
        stale_tolerance_seconds: float,
        max_entries: int,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if stale_tolerance_seconds < 0:
            raise ValueError("stale_tolerance_seconds must not be negative")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._client = client
        self._ttl = ttl_seconds
        self._stale_tolerance = stale_tolerance_seconds
        self._max_entries = max_entries
        self._monotonic = monotonic
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._in_flight: dict[str, asyncio.Task[tuple[PartialGuild, ...]]] = {}
        self._retiring: set[asyncio.Task[tuple[PartialGuild, ...]]] = set()

    def __len__(self) -> int:
        return len(self._entries)

    async def get(
        self, access_token: str, *, max_age_seconds: float | None = None
    ) -> list[PartialGuild]:
        """Return the user's guilds, from cache while fresh, otherwise from Discord.

        Parameters
        ----------
        access_token
            The user's access token, carrying the ``guilds`` scope.
        max_age_seconds
            When given, a cached list older than this is not used, and a failed
            refresh is never bridged by a stale one: the answer is at most this
            old, or the call raises. For decisions that change something, where
            a permission taken away must count within seconds. A fetch already
            in flight is shared. Zero requires a newly fetched list even
            when the previous entry is younger than the cache TTL.

        Returns
        -------
        list[PartialGuild]
            A new list on every call; callers may not affect one another.

        Raises
        ------
        DiscordAuthError
            When Discord rejects the token. The user's entry is dropped first.
        DiscordAPIError
            When a refresh is due, fails, and no entry within the stale
            tolerance remains.

        Notes
        -----
        The fetch runs as its own task and each caller awaits it shielded: a
        caller whose client disconnects is cancelled alone, and the fetch
        still completes for every other caller waiting on it.
        """
        key = _cache_key(access_token)
        entry = self._entries.get(key)
        freshness = self._ttl if max_age_seconds is None else min(self._ttl, max_age_seconds)
        if entry is not None and self._age(entry) < freshness:
            self._entries.move_to_end(key)
            return list(entry.guilds)

        task = self._in_flight.get(key)
        # A completed task may still await its done callback. Joining it
        # would give a new request the very entry it must refresh.
        if task is None or task.done():
            if task is None and len(self._in_flight) + len(self._retiring) >= self._max_entries:
                raise DiscordUnavailableError("Guild refresh capacity reached")
            task = asyncio.ensure_future(self._refresh(key, access_token))
            self._in_flight[key] = task
            task.add_done_callback(lambda done: self._finish(key, done))
        try:
            guilds = await asyncio.shield(task)
        except asyncio.CancelledError:
            waiter = asyncio.current_task()
            if waiter is None or waiter.cancelling() or not task.cancelled():
                raise
            raise DiscordUnavailableError("Guild refresh retired") from None
        if key not in self._entries:
            raise DiscordUnavailableError("Guild list no longer current")
        if max_age_seconds is not None:
            # A refresh that failed may have answered from the stale entry;
            # for this caller only a list fetched within max_age counts.
            fresh = self._entries.get(key)
            if (
                fresh is None
                or (max_age_seconds == 0 and fresh is entry)
                or (max_age_seconds > 0 and self._age(fresh) >= max_age_seconds)
            ):
                raise DiscordUnavailableError("no fresh guild list could be fetched")
            # A subsequent successful fetch can finish before this waiter
            # resumes. In that case use the newest permissions.
            return list(fresh.guilds)
        return list(guilds)

    def forget(self, access_token: str) -> None:
        """Drop the user's cached list, so the next get() asks Discord.

        Parameters
        ----------
        access_token
            The access token the list was cached under.
        """
        key = _cache_key(access_token)
        self._entries.pop(key, None)
        task = self._in_flight.pop(key, None)
        if task is not None and not task.done():
            # A transport still unwinding counts against the same hard cap.
            self._retiring.add(task)
            task.cancel()

    def expire(self) -> None:
        """Bound inactive snapshots by the maximum usable age."""
        for key in [
            k for k, e in self._entries.items() if self._age(e) > self._ttl + self._stale_tolerance
        ]:
            self._entries.pop(key)

    async def close(self) -> None:
        """Join outstanding reads before closing the shared HTTP client."""
        tasks = [*self._in_flight.values(), *self._retiring]
        self._in_flight.clear()
        self._retiring.clear()
        self._entries.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _check_current(self, key: str) -> None:
        if self._in_flight.get(key) is not asyncio.current_task():
            raise DiscordUnavailableError("Guild refresh retired")

    async def _refresh(self, key: str, access_token: str) -> tuple[PartialGuild, ...]:
        try:
            guilds = tuple(await self._client.fetch_user_guilds(access_token))
        except DiscordAuthError:
            self._check_current(key)
            self._entries.pop(key, None)
            raise
        except DiscordAPIError as exc:
            self._check_current(key)
            return self._fall_back_to_stale(key, exc)
        self._check_current(key)
        self._entries[key] = _Entry(guilds, self._monotonic())
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return guilds

    def _finish(self, key: str, task: asyncio.Task[tuple[PartialGuild, ...]]) -> None:
        self._retiring.discard(task)
        if self._in_flight.get(key) is task:
            del self._in_flight[key]
        # Marks a failure as retrieved even when every waiter was cancelled
        # first, so asyncio does not report it as never retrieved.
        if not task.cancelled():
            task.exception()

    def _age(self, entry: _Entry) -> float:
        return self._monotonic() - entry.fetched_at

    def _fall_back_to_stale(self, key: str, exc: DiscordAPIError) -> tuple[PartialGuild, ...]:
        entry = self._entries.get(key)
        if entry is None:
            raise exc
        age = self._age(entry)
        if age > self._ttl + self._stale_tolerance:
            del self._entries[key]
            raise exc
        logger.warning(
            "Could not refresh a user's guild list from Discord (%s); serving a cached list %.0fs old",
            type(exc).__name__,
            age,
        )
        return entry.guilds
