"""A short, durable Checkout lease for one server and one offer."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Final

import aiosqlite

from lyvure.db.connection import utc_iso, write_transaction

logger = logging.getLogger(__name__)

_SECONDS_PER_MINUTE: Final = 60
_MAX_SESSION_SECONDS: Final = 24 * 60 * _SECONDS_PER_MINUTE


@dataclass(frozen=True)
class CheckoutLease:
    """Return no payer details. No attempt and zero wait means the plan changed."""

    attempt: int | None = None
    expires_at: int | None = None
    minutes_left: int = 0

    @property
    def granted(self) -> bool:
        """Only a live attempt authorizes contact with Stripe."""
        return self.attempt is not None


async def reserve_checkout(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    actor: int,
    offer: str,
    now: datetime,
    expires_at: int,
    available: Callable[[], bool],
) -> CheckoutLease:
    """Select or create the single valid attempt under the bot writer lock.

    Notes
    -----
    Validate the current plan in the transaction. Bind retries to the same
    payer, offer and Stripe expiry. Never extend the deadline on a retry.
    A timeout may already have created a payable session, so only activation
    or expiry frees the slot. Neither a session URL nor a credential is stored.
    """
    stamp = utc_iso(now)
    current = int(now.timestamp())
    if not current < expires_at <= current + _MAX_SESSION_SECONDS:
        raise ValueError("Invalid checkout lease duration")
    async with write_transaction(conn, immediate=True):
        if not available():
            return CheckoutLease()
        await conn.execute("DELETE FROM checkout_leases WHERE expires_at <= ?", (current,))
        rows = await conn.execute_fetchall(
            "SELECT attempt, actor_user_id, offer, expires_at, warned FROM checkout_leases "
            "WHERE guild_id = ?",
            (guild_id,),
        )
        row = next(iter(rows), None)
        if row is not None:
            attempt, user, selected, end, warned = row
            if actor == user and offer == selected:
                return CheckoutLease(attempt=attempt, expires_at=end)
            if not warned and actor != user:
                await conn.execute(
                    "UPDATE checkout_leases SET warned = 1 WHERE attempt = ?", (attempt,)
                )
                logger.warning("Concurrent checkout held for guild %s", guild_id)
            return CheckoutLease(
                minutes_left=(end - current + _SECONDS_PER_MINUTE - 1) // _SECONDS_PER_MINUTE
            )
        async with conn.execute(
            "INSERT INTO checkout_leases (guild_id, actor_user_id, offer, created_at, expires_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (guild_id, actor, offer, stamp, expires_at),
        ) as cursor:
            assert cursor.lastrowid is not None
            return CheckoutLease(attempt=cursor.lastrowid, expires_at=expires_at)
