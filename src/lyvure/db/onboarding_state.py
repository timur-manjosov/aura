"""Reserve welcome attempts across simultaneous arrivals, retries and restarts."""

from __future__ import annotations

import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Final

import aiosqlite

from lyvure.db.connection import (
    connection_lock,
    settle_delivery,
    staged_transaction_locked,
    utc_day,
    utc_iso,
    utc_now,
    write_transaction,
)

MAX_DAILY_CAP: Final = 1_000_000
_REJOIN_WINDOW: Final = timedelta(days=1)
_USED: Final = """
SELECT COALESCE(
    (SELECT attempts FROM onboarding_daily WHERE guild_id=:guild AND day=:day),
    (SELECT count(*) FROM onboarding_sends WHERE guild_id=:guild AND send_day=:day)
    + (SELECT count(*) FROM onboarding_sends WHERE guild_id=:guild AND dm_day=:day)
)
"""
_STATE_COLUMN: Final = """delivery_state TEXT NOT NULL DEFAULT 'legacy' CHECK (
    delivery_state IN ('legacy', 'unconfirmed', 'sent', 'failed')
)"""


async def install_welcome_handoffs(conn: aiosqlite.Connection) -> None:
    """Upgrade existing claims and index both parts of the shared daily cap.

    Notes
    -----
    An old claim alone does not establish that Discord received a message.
    Keep it for deduplication but never offer an automatic replay.
    Backfill the unfinished UTC day once, before a member erasure could
    remove its only receipt. Completed days still read historical receipts.
    """
    async with write_transaction(conn, immediate=True):
        columns = {r[1] for r in await conn.execute_fetchall("PRAGMA table_info(onboarding_sends)")}
        if "delivery_state" not in columns:
            await conn.execute(f"ALTER TABLE onboarding_sends ADD COLUMN {_STATE_COLUMN}")
            await conn.execute(
                """INSERT INTO onboarding_daily (guild_id, day, attempts, updated_at)
                   SELECT guild_id, send_day, count(*), max(sent_at)
                   FROM onboarding_sends WHERE send_day >= ?
                   GROUP BY guild_id, send_day
                   ON CONFLICT (guild_id, day) DO NOTHING""",
                (utc_day(utc_now()),),
            )
        if "dm_day" not in columns:
            await conn.execute("ALTER TABLE onboarding_sends ADD COLUMN dm_day TEXT")
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_onboarding_dm_day "
            "ON onboarding_sends(guild_id, dm_day) WHERE dm_day IS NOT NULL"
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_welcome_latest ON onboarding_sends(guild_id,id DESC)"
        )


class OnboardingSendOutcome(StrEnum):
    """What the listener may do with a join or a requested private copy."""

    CLAIMED = "claimed"
    ALREADY_SENT = "already_sent"
    DAILY_CAP_REACHED = "daily_cap_reached"
    CHANGED = "changed"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class WelcomeReservation:
    """Only channel handoffs need an acknowledgement in the guild health check."""

    outcome: OnboardingSendOutcome
    row_id: int | None = None


class _WelcomeChanged(Exception):
    """Abort both provisional writes when the last local check fails."""


async def reserve_welcome(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    user_id: int,
    joined_at: str,
    fact_count: int,
    daily_cap: int,
    now: datetime,
    private: bool = False,
    validate_locked: Callable[[], Awaitable[bool]] | None = None,
) -> WelcomeReservation:
    """Commit a slot only after checking both the evidence and the join.

    Notes
    -----
    BEGIN IMMEDIATE serializes the indexed reads with the write across
    connections. The rolling interval uses the gateway join time in both
    directions so reversed arrivals agree. The cap uses the dispatch UTC
    day. A copy requires the original, acknowledged join and explicit opt-in.
    A timeout spends the slot because Discord might have accepted the send.
    Stage the provisional grant and receipt together on the worker, then
    check local evidence under the same lock before publishing either.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    if not 0 <= daily_cap <= MAX_DAILY_CAP:
        raise ValueError(f"daily_cap must be between 0 and {MAX_DAILY_CAP}")
    join = datetime.fromisoformat(joined_at)
    canonical = utc_iso(join)
    join = join.astimezone(UTC)
    day = utc_day(now)

    def stage(db: sqlite3.Connection) -> WelcomeReservation:
        receipt_id: int | None = None
        if private:
            previous = db.execute(
                """SELECT id,dm_day FROM onboarding_sends
                   WHERE guild_id=? AND user_id=? AND joined_at=? AND delivery_state='sent'""",
                (guild_id, user_id, canonical),
            ).fetchone()
            if previous is None:
                return WelcomeReservation(OnboardingSendOutcome.UNAVAILABLE)
            if previous[1] is not None:
                return WelcomeReservation(OnboardingSendOutcome.ALREADY_SENT)
            receipt_id = int(previous[0])
        else:
            duplicate = db.execute(
                """SELECT 1 FROM onboarding_sends WHERE guild_id=? AND user_id=?
                   AND joined_at > ? AND joined_at < ? LIMIT 1""",
                (guild_id, user_id, utc_iso(join - _REJOIN_WINDOW), utc_iso(join + _REJOIN_WINDOW)),
            ).fetchone()
            if duplicate is not None:
                return WelcomeReservation(OnboardingSendOutcome.ALREADY_SENT)
        (used,) = db.execute(_USED, {"guild": guild_id, "day": day}).fetchone()
        if used >= daily_cap:
            return WelcomeReservation(OnboardingSendOutcome.DAILY_CAP_REACHED)
        # The receipt and the daily grant either commit together or both
        # roll back. Later deletion of the receipt cannot revoke the grant.
        db.execute(
            """INSERT INTO onboarding_daily (guild_id, day, attempts, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT (guild_id, day) DO UPDATE SET attempts=excluded.attempts,
                   updated_at=max(onboarding_daily.updated_at, excluded.updated_at)""",
            (guild_id, day, used + 1, utc_iso(now)),
        )
        if receipt_id is not None:
            db.execute(
                "UPDATE onboarding_sends SET dm_day=? WHERE guild_id=? AND id=?",
                (day, guild_id, receipt_id),
            )
            return WelcomeReservation(OnboardingSendOutcome.CLAIMED)
        cursor = db.execute(
            """INSERT INTO onboarding_sends
               (guild_id,user_id,joined_at,send_day,fact_count,sent_at,delivery_state)
               VALUES (?,?,?,?,?,?,'unconfirmed')""",
            (guild_id, user_id, canonical, day, fact_count, utc_iso(now)),
        )
        return WelcomeReservation(OnboardingSendOutcome.CLAIMED, cursor.lastrowid)

    try:
        async with (
            connection_lock(conn),
            staged_transaction_locked(conn, stage, immediate=True) as reservation,
        ):
            if (
                reservation.outcome is OnboardingSendOutcome.CLAIMED
                and validate_locked is not None
                and not await validate_locked()
            ):
                raise _WelcomeChanged
            return reservation
    except _WelcomeChanged:
        return WelcomeReservation(OnboardingSendOutcome.CHANGED)


async def finish_welcome(
    conn: aiosqlite.Connection, *, guild_id: int, row_id: int, sent: bool
) -> None:
    """Settle one reserved channel delivery without ever releasing its slot."""
    await settle_delivery(
        conn,
        """UPDATE onboarding_sends SET delivery_state=?
           WHERE guild_id=? AND id=? AND delivery_state='unconfirmed'""",
        ("sent" if sent else "failed", guild_id, row_id),
    )


async def try_claim_onboarding_send(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    user_id: int,
    joined_at: str,
    fact_count: int,
    daily_cap: int,
    now: datetime,
) -> OnboardingSendOutcome:
    """Reserve a join without acknowledgement tracking for standalone callers."""
    reservation = await reserve_welcome(
        conn,
        guild_id=guild_id,
        user_id=user_id,
        joined_at=joined_at,
        fact_count=fact_count,
        daily_cap=daily_cap,
        now=now,
    )
    return reservation.outcome


async def count_welcome_locked(conn: aiosqlite.Connection, guild_id: int, day: str) -> int:
    """Count all dispatch attempts, even if the outcome is uncertain.

    Notes
    -----
    A missing acknowledgement cannot free a slot. Health must count
    the same UTC receipts as admission.
    """
    [row] = await conn.execute_fetchall(_USED, {"guild": guild_id, "day": day})
    return int(row[0])


async def count_onboarding_sends_on(conn: aiosqlite.Connection, *, guild_id: int, day: str) -> int:
    """Read the combined guild usage for one UTC day."""
    async with connection_lock(conn):
        return await count_welcome_locked(conn, guild_id, day)
