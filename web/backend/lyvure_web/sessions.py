"""Server-side session and OAuth-state storage.

Two stores, both in memory, both holding secrets only as digests.

The reason they are server-side at all is the sub-phase's central rule:
Discord's access and refresh tokens never leave this process. The browser
receives one opaque identifier and nothing else; every token stays in the
record that identifier points at. A signed-cookie or JWT session would have
put the token itself (or an encrypted copy of it) into the browser, which is
a different security posture no matter how good the cipher is.

IN-MEMORY, NOT PERSISTED, and that is a deliberate 4b trade-off rather than
an omission: a restart of this container logs everyone out, costing one click
on a login button, and in exchange the sub-phase ships with no new table, no
second writer against Lyvure's SQLite file (see web/README.md), and no
at-rest copy of anyone's Discord token. When 4c/4d give this service durable
storage of its own, moving these two stores behind the same interface is a
contained change; putting tokens in the browser would not have been.

Neither store awaits anywhere inside a method, so each method is atomic with
respect to the event loop: no request can observe a half-evicted store or
lose a write to an interleaving one, and no lock is needed to say so.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import secrets
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

logger = logging.getLogger(__name__)

# 32 bytes of os.urandom, URL-safe base64 encoded. Both identifiers are bearer
# secrets travelling in cookies and query strings, so they are sized like
# session tokens rather than like database keys.
_TOKEN_BYTES = 32


def utc_now() -> datetime:
    """Current time as a timezone-aware UTC datetime.

    Returns
    -------
    datetime
        Now, in UTC, always timezone-aware.

    Notes
    -----
    Deliberately the same shape as lyvure.db.connection.utc_now (which this
    service does not import -- see lyvure_web.config for why the two processes
    share no modules), so a reader moving between them finds one convention
    rather than two.
    """
    return datetime.now(UTC)


def _digest(token: str) -> str:
    """Hash a bearer token for use as a store key.

    Storing the digest rather than the token means the store's keys are not
    themselves credentials: a log line, a heap dump or a debugger view of the
    store cannot be replayed as a login. Lookup hashes the presented token
    first, so the dict comparison never sees the secret either.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DiscordTokens:
    """An OAuth2 token pair and its expiry. Never serialised toward the browser.

    Both tokens are excluded from the repr, so a Session printed in a log line
    or a traceback shows the expiry but never a credential of the user's.
    """

    access_token: str = field(repr=False)
    refresh_token: str | None = field(repr=False)
    expires_at: datetime

    def is_expired(self, *, now: datetime, leeway_seconds: float = 60.0) -> bool:
        """Whether this access token is expired, or close enough to treat as expired.

        Parameters
        ----------
        now
            The moment to judge against.
        leeway_seconds
            How long before true expiry to start treating the token as expired, so
            a request never goes out with a token about to lapse mid-flight.

        Returns
        -------
        bool
            Whether this access token should be refreshed before use.

        Notes
        -----
        The leeway exists because the alternative is a race we would lose
        silently: a token with four seconds left passes a naive check, then
        expires in flight, and the user sees an unexplained 401 instead of a
        refresh.
        """
        return now >= self.expires_at - timedelta(seconds=leeway_seconds)


@dataclass(frozen=True)
class DiscordUser:
    """The identity fields this service keeps. A subset of Discord's user object.

    Only what the shell displays is retained. Everything else Discord sends
    for the ``identify`` scope -- email presence flags, MFA state, premium
    type, locale -- is dropped at the boundary rather than stored and
    forgotten about, so there is no second place to audit when asking what
    this service knows about a person.
    """

    id: str = field(repr=False)
    username: str = field(repr=False)
    global_name: str | None = field(repr=False)
    avatar: str | None = field(repr=False)


@dataclass
class Session:
    """One logged-in browser's server-side record."""

    user: DiscordUser
    tokens: DiscordTokens
    created_at: datetime
    expires_at: datetime
    refresh_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)


def _deadline(item: Session | datetime) -> datetime:
    return item.expires_at if isinstance(item, Session) else item


@dataclass(slots=True)
class _ExpiryOrder:
    """Track deadline order without a second copy of any session key.

    Notes
    -----
    A fixed TTL makes insertion order deadline order on a forward clock.
    Inspect only the expired prefix and one live entry, O(1 + expired).
    A backwards clock step can put an earlier deadline behind a live one.
    Scan all records when that deadline arrives and rediscover any remaining
    inversions. Removing an entry early can only cause an extra scan.
    """

    scan_at: datetime | None = None

    def _remember(self, deadline: datetime) -> None:
        if self.scan_at is None or deadline < self.scan_at:
            self.scan_at = deadline

    def expired[T: (Session, datetime)](
        self, entries: OrderedDict[str, T], now: datetime, incoming: datetime | None
    ) -> list[str]:
        full = self.scan_at is not None and now >= self.scan_at
        if full or not entries:
            self.scan_at = None
        expired = []
        previous = None
        for key, item in entries.items():
            deadline = _deadline(item)
            if now >= deadline:
                expired.append(key)
            elif not full:
                break
            else:
                if previous is not None and deadline < previous:
                    self._remember(deadline)
                previous = deadline
        if (
            incoming is not None
            and entries
            and incoming < _deadline(next(reversed(entries.values())))
        ):
            self._remember(incoming)
        return expired


class SessionStore:
    """Opaque-identifier session storage with a TTL and a hard size ceiling."""

    def __init__(
        self,
        *,
        ttl_seconds: int,
        max_sessions: int,
        on_discard: Callable[[str], None] | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self._ttl = timedelta(seconds=ttl_seconds)
        self._expiry = _ExpiryOrder()
        self._max_sessions = max_sessions
        self._on_discard = on_discard
        self._clock = clock
        # Insertion-ordered so eviction can drop the oldest record without
        # scanning for a minimum timestamp.
        self._sessions: OrderedDict[str, Session] = OrderedDict()

    def create(self, user: DiscordUser, tokens: DiscordTokens) -> str:
        """Store a new session and return its opaque identifier.

        Parameters
        ----------
        user
            The identity behind the session.
        tokens
            The Discord token pair to hold for it.

        Returns
        -------
        str
            An opaque session identifier. The only thing that reaches the browser;
            the tokens themselves never leave this process.

        Notes
        -----
        A fresh identifier every time, never one supplied or influenced by the
        caller: session fixation needs an attacker-chosen identifier to
        survive the login, and there is no code path here that lets one in.
        """
        now = self._clock()
        self._purge_expired(now, incoming=now + self._ttl)
        self._evict_to_fit(self._max_sessions - 1)

        token = secrets.token_urlsafe(_TOKEN_BYTES)
        self._sessions[_digest(token)] = Session(
            user=user,
            tokens=tokens,
            created_at=now,
            expires_at=now + self._ttl,
        )
        return token

    def get(self, token: str | None) -> Session | None:
        """Resolve an identifier to its live session, or None.

        Parameters
        ----------
        token
            A session identifier, or None.

        Returns
        -------
        Session or None
            The live session, or None when the identifier is absent, unknown, or
            its session has expired.

        Notes
        -----
        An expired session is deleted on the way out rather than merely
        hidden, so a store left running without traffic on a particular key
        does not accumulate records that can never be returned.
        """
        if not token:
            return None
        key = _digest(token)
        session = self._sessions.get(key)
        if session is None:
            return None
        if self._clock() >= session.expires_at:
            self._drop(key)
            return None
        return session

    def replace_tokens(self, token: str, tokens: DiscordTokens) -> bool:
        """Swap in a refreshed token pair, keeping the same session identifier.

        Parameters
        ----------
        token
            The session to update.
        tokens
            The refreshed Discord token pair.

        Returns
        -------
        bool
            Whether the session still existed to update. The identifier is
            deliberately kept, so a refresh does not require a new cookie.

        Notes
        -----
        Rotating the identifier on refresh would log out every other tab of
        the same browser for no security gain -- the identifier is not the
        thing that expired.
        """
        session = self.get(token)
        if session is None:
            return False
        if session.tokens.access_token != tokens.access_token:
            self._discard(session)
        session.tokens = tokens
        return True

    def delete(self, token: str | None) -> Session | None:
        """Remove a session, returning it so the caller can revoke its tokens.

        Parameters
        ----------
        token
            A session identifier, or None.

        Returns
        -------
        Session or None
            The removed session, returned so the caller can revoke its tokens at
            Discord; None when there was nothing to remove.
        """
        if not token:
            return None
        return self._drop(_digest(token))

    def expire(self) -> None:
        """Release idle sessions and their guild snapshots on a quiet service."""
        self._purge_expired(self._clock())

    def clear(self) -> None:
        """Release local credentials without sending requests during shutdown."""
        while self._sessions:
            _, session = self._sessions.popitem(last=False)
            self._discard(session)

    def _drop(self, key: str) -> Session | None:
        session = self._sessions.pop(key, None)
        if session is not None:
            self._discard(session)
        return session

    def _discard(self, session: Session) -> None:
        if self._on_discard is not None:
            self._on_discard(session.tokens.access_token)

    def __len__(self) -> int:
        return len(self._sessions)

    def _purge_expired(self, now: datetime, *, incoming: datetime | None = None) -> None:
        for key in self._expiry.expired(self._sessions, now, incoming):
            self._drop(key)

    def _evict_to_fit(self, target_size: int) -> None:
        """Drop oldest-first until the store is no larger than target_size.

        Anyone can create sessions without authenticating past Discord, so an
        unbounded store is a memory-exhaustion lever. Evicting the oldest
        live session is the least-bad response: it logs somebody out, which is
        recoverable, rather than refusing all new logins, which is not
        recoverable by the person it happens to.
        """
        evicted = 0
        while len(self._sessions) > max(target_size, 0):
            self._drop(next(iter(self._sessions)))
            evicted += 1
        if evicted:
            logger.warning(
                "Session store at capacity (%d); evicted %d oldest session(s)",
                self._max_sessions,
                evicted,
            )


class OAuthStateStore:
    """Single-use, TTL-bounded storage for the OAuth2 ``state`` parameter.

    The store alone does not complete the CSRF defence and is not meant to:
    it proves a state was issued by this service and has not been used, but
    not that it was issued to *this browser*. An attacker can start their own
    login and obtain a state this store considers perfectly valid. The second
    half -- a copy of the same value in an httpOnly cookie, compared on
    return -- is what binds the flow to one browser, and lives in
    lyvure_web.routes.auth where both halves are visible together.
    """

    def __init__(
        self,
        *,
        ttl_seconds: int,
        max_states: int,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_states <= 0:
            raise ValueError("max_states must be positive")
        self._ttl = timedelta(seconds=ttl_seconds)
        self._expiry = _ExpiryOrder()
        self._max_states = max_states
        self._clock = clock
        self._states: OrderedDict[str, datetime] = OrderedDict()

    def issue(self) -> str:
        """Mint a new state value, evicting expired and then oldest entries to fit.

        Returns
        -------
        str
            A fresh OAuth state value. Expired entries, and then the oldest live
            ones, are evicted to keep the store within its size ceiling.
        """
        now = self._clock()
        self._purge_expired(now, incoming=now + self._ttl)
        self._evict_to_fit(self._max_states - 1)

        state = secrets.token_urlsafe(_TOKEN_BYTES)
        self._states[_digest(state)] = now + self._ttl
        return state

    def consume(self, state: str | None) -> bool:
        """Validate and burn a state value; False if unknown, expired or already used.

        Parameters
        ----------
        state
            The state value returned by the OAuth callback, or None.

        Returns
        -------
        bool
            True exactly once for a state this store issued and has not yet burned;
            False when it is unknown, expired, or already used.

        Notes
        -----
        Single-use by construction: the entry is removed before the expiry is
        checked, so a replay of an expired state cannot be distinguished from
        a replay of a live one by timing or by outcome, and neither succeeds.
        """
        if not state:
            return False
        expires_at = self._states.pop(_digest(state), None)
        if expires_at is None:
            return False
        return self._clock() < expires_at

    def expire(self) -> None:
        """Remove unused OAuth handshakes even when nobody signs in."""
        self._purge_expired(self._clock())

    def clear(self) -> None:
        """Discard incomplete handshakes at shutdown."""
        self._states.clear()

    def __len__(self) -> int:
        return len(self._states)

    def _purge_expired(self, now: datetime, *, incoming: datetime | None = None) -> None:
        for key in self._expiry.expired(self._states, now, incoming):
            del self._states[key]

    def _evict_to_fit(self, target_size: int) -> None:
        evicted = 0
        while len(self._states) > max(target_size, 0):
            self._states.popitem(last=False)
            evicted += 1
        if evicted:
            logger.warning(
                "OAuth state store at capacity (%d); evicted %d oldest pending login(s)",
                self._max_states,
                evicted,
            )


def constant_time_equals(left: str | None, right: str | None) -> bool:
    """Compare two secrets without leaking their common prefix length via timing.

    Parameters
    ----------
    left, right
        The two secrets. Either may be None, which compares as unequal without
        short-circuiting on the other's length.

    Returns
    -------
    bool
        Whether they are equal, compared in time independent of their common
        prefix length.

    Notes
    -----
    Used for the state-cookie binding check. The values are short-lived and
    the endpoint is not a practical timing oracle, but ``==`` on a secret is
    the kind of detail that is free to get right here and expensive to notice
    is missing later.
    """
    if left is None or right is None:
        return False
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))
