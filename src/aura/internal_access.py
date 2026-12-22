"""Who may act for a server through the internal API, and one lock per server.

Shared by every web-dashboard route of the bot's internal API: the setup routes
(aura.setup_api) and the knowledge and review routes (aura.knowledge_api). Both
answer for ONE admin of ONE server, and both must decide that the same way, so
the decision lives here once:

* `authorize_manager` checks, freshly and on every request, that Aura is in
  the server and that the acting Discord user is a member there with
  Administrator or Manage Server. A lookup that fails for any reason refuses.
* `GuildLocks` serialises the writes of one server, with a bounded wait and a
  bounded table.

Moved here unchanged from aura.setup_api (Stufe 5), which re-exports the lock
and wraps the check in its own error codes, so its behaviour and its tests are
exactly what they were.

Log lines carry the exception type only, never a server, channel or member ID
(P7a).

Imports discord.py and the standard library only.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import StrEnum
from typing import Final, Protocol

import discord

logger = logging.getLogger(__name__)

# How long one member lookup at Discord may take before the request is
# refused. A permission check that cannot finish is a refusal, never a pass.
MEMBER_LOOKUP_TIMEOUT_SECONDS: Final = 5.0

# How long a write waits for another write in the same server to finish. One
# write is a few hundred local statements at most; waiting longer than this
# means something is wrong, and the caller is told `busy` rather than queued
# forever.
GUILD_LOCK_WAIT_SECONDS: Final = 10.0

# How many servers' locks are remembered. A lock nobody holds or waits for is
# forgotten first; if every remembered lock is in use, a new server is told
# `busy` rather than growing the table.
GUILD_LOCK_CAPACITY: Final = 1024


class AccessRefusal(StrEnum):
    """Why an actor may not act for a server, each with one meaning."""

    BOT_NOT_READY = "bot_not_ready"
    AURA_NOT_IN_GUILD = "aura_not_in_guild"
    GUILD_UNAVAILABLE = "guild_unavailable"
    ACTOR_NOT_MEMBER = "actor_not_member"
    ACTOR_NOT_PERMITTED = "actor_not_permitted"
    PERMISSION_CHECK_FAILED = "permission_check_failed"


class InternalDiscord(Protocol):
    """The part of the bot's Discord client the dashboard's routes use."""

    def is_ready(self) -> bool:
        """Report whether the gateway has delivered the server list."""
        ...

    def get_guild(self, guild_id: int, /) -> discord.Guild | None:
        """Return a server Aura is in, from the gateway cache."""
        ...


async def authorize_manager(
    client: InternalDiscord, *, guild_id: int, actor_user_id: int, timeout_seconds: float
) -> discord.Guild | AccessRefusal:
    """Check, now, that Aura is in the server and the actor may manage it.

    Parameters
    ----------
    client
        The bot's Discord client.
    guild_id
        The server.
    actor_user_id
        The Discord user the web dashboard says is acting.
    timeout_seconds
        The longest the member lookup may take.

    Returns
    -------
    discord.Guild or AccessRefusal
        The server when every check passes; otherwise why not. Never raises.

    Notes
    -----
    The member is fetched from Discord on every request rather than read from
    the cache, so a role taken away a second ago counts. Administrator counts
    as well as Manage Server, as in the web dashboard's own check
    (aura_web.permissions.has_manage_guild) and as `/aura-pending` and
    `/aura-facts` require. A lookup that times out, is forbidden or fails in
    any other way refuses: a permission check that cannot finish is never a
    pass. A bot account never acts for a person.
    """
    if not client.is_ready():
        return AccessRefusal.BOT_NOT_READY
    guild = client.get_guild(guild_id)
    if guild is None:
        return AccessRefusal.AURA_NOT_IN_GUILD
    if guild.unavailable:
        return AccessRefusal.GUILD_UNAVAILABLE
    try:
        async with asyncio.timeout(timeout_seconds):
            member = await guild.fetch_member(actor_user_id)
    except discord.NotFound:
        return AccessRefusal.ACTOR_NOT_MEMBER
    except Exception as exc:
        logger.warning(
            "Dashboard request refused: the member lookup failed (%s)", type(exc).__name__
        )
        return AccessRefusal.PERMISSION_CHECK_FAILED
    if member.bot:
        return AccessRefusal.ACTOR_NOT_PERMITTED
    permissions = member.guild_permissions
    if not (permissions.administrator or permissions.manage_guild):
        return AccessRefusal.ACTOR_NOT_PERMITTED
    return guild


_MAX_MANAGER_LOOKUPS: Final = 6
TRANSIENT_REFUSALS = frozenset(
    {
        AccessRefusal.BOT_NOT_READY,
        AccessRefusal.GUILD_UNAVAILABLE,
        AccessRefusal.PERMISSION_CHECK_FAILED,
    }
)


async def managed_servers(
    client: InternalDiscord, guilds: list[str], actor: str
) -> list[str] | None:
    """Check a dashboard batch without serial per-server web round trips.

    Notes
    -----
    A live gateway member is sufficient for the multi-server overview.
    Bound missing-member lookups. Individual pages and actions always
    re-fetch the actor. A transient failure never becomes an empty plan.
    """
    semaphore = asyncio.Semaphore(_MAX_MANAGER_LOOKUPS)

    async def allowed(guild_id: str) -> bool | None:
        if len(guilds) > 1 and client.is_ready():
            guild = client.get_guild(int(guild_id))
            member = guild.get_member(int(actor)) if guild and not guild.unavailable else None
            if member is not None:
                perms = member.guild_permissions
                return not member.bot and (perms.manage_guild or perms.administrator)
        async with semaphore:
            outcome = await authorize_manager(
                client,
                guild_id=int(guild_id),
                actor_user_id=int(actor),
                timeout_seconds=MEMBER_LOOKUP_TIMEOUT_SECONDS,
            )
        if isinstance(outcome, AccessRefusal):
            if outcome in TRANSIENT_REFUSALS:
                return None
            return False
        return True

    decisions = await asyncio.gather(*(allowed(guild_id) for guild_id in guilds))
    if None in decisions:
        return None
    return [guild for guild, permitted in zip(guilds, decisions, strict=True) if permitted]


class GuildBusyError(Exception):
    """Another write holds the server's lock for too long, or the lock table is full."""


class GuildLocks:
    """One asyncio lock per server, with a bounded wait and a bounded table.

    Parameters
    ----------
    capacity
        How many servers' locks are remembered at most.
    wait_seconds
        The longest `hold` waits for a lock.

    Raises
    ------
    ValueError
        If `capacity` is below one or `wait_seconds` is not positive.

    Notes
    -----
    A lock is forgotten only while nobody holds it or waits for it (counted in
    `_users`), so two requests for one server can never end up holding two
    different locks. Construct inside the running event loop.
    """

    def __init__(
        self, *, capacity: int = GUILD_LOCK_CAPACITY, wait_seconds: float = GUILD_LOCK_WAIT_SECONDS
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if wait_seconds <= 0:
            raise ValueError("wait_seconds must be positive")
        self._capacity = capacity
        self._wait = wait_seconds
        self._locks: OrderedDict[int, asyncio.Lock] = OrderedDict()
        self._users: Counter[int] = Counter()

    def __len__(self) -> int:
        """Return how many servers' locks are remembered."""
        return len(self._locks)

    def _lock_for(self, guild_id: int) -> asyncio.Lock:
        lock = self._locks.get(guild_id)
        if lock is not None:
            self._locks.move_to_end(guild_id)
            return lock
        if len(self._locks) >= self._capacity:
            idle = next((gid for gid in self._locks if self._users[gid] == 0), None)
            if idle is None:
                raise GuildBusyError
            del self._locks[idle]
            del self._users[idle]
        lock = asyncio.Lock()
        self._locks[guild_id] = lock
        return lock

    @asynccontextmanager
    async def hold(self, guild_id: int) -> AsyncIterator[None]:
        """Hold the server's lock for the body of a `with` block.

        Parameters
        ----------
        guild_id
            The server.

        Yields
        ------
        None
            While the lock is held.

        Raises
        ------
        GuildBusyError
            If the lock is not free within the wait, or the table is full of
            locks in use. Nothing is held then.
        """
        lock = self._lock_for(guild_id)
        self._users[guild_id] += 1
        try:
            try:
                async with asyncio.timeout(self._wait):
                    await lock.acquire()
            except TimeoutError as exc:
                raise GuildBusyError from exc
            try:
                yield
            finally:
                lock.release()
        finally:
            self._users[guild_id] -= 1
            if self._users[guild_id] <= 0:
                del self._users[guild_id]
