"""Durable, non-overlapping digest windows and an at-most-once Discord handoff."""

from __future__ import annotations

import sqlite3
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Final

import aiosqlite
from pydantic import BaseModel

from aura.db.connection import connection_lock, settle_delivery, utc_iso, write_transaction


class DigestRunOutcome(StrEnum):
    """Only a definite rejection reopens a window."""

    POSTED = "posted"
    SKIPPED_EMPTY = "skipped_empty"
    POST_FAILED = "post_failed"
    UNCONFIRMED = "unconfirmed"


# The stored outcome preserves the schedule even when an older bot reads it.
# The additional bit distinguishes uncertain delivery from acknowledgement.
ADVANCING: Final = "outcome IN ('posted', 'skipped_empty')"
_RUN_COLUMNS: Final = (
    "id, guild_id, channel_id, covered_from, covered_until, new_fact_count, "
    "milestone_count, updated_fact_count, "
    "CASE WHEN delivery_pending = 1 THEN 'unconfirmed' ELSE outcome END, ran_at"
)
_CLAIM_RUN_SQL: Final = f"""
INSERT INTO digest_runs
    (guild_id, channel_id, covered_from, covered_until, new_fact_count,
     milestone_count, updated_fact_count, outcome, ran_at, delivery_pending)
SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
WHERE NOT EXISTS (
    SELECT 1 FROM digest_runs WHERE guild_id = ? AND {ADVANCING}
    AND covered_until > ?
)
RETURNING id
"""


async def install_digest_handoffs(conn: aiosqlite.Connection) -> None:
    """Preserve all historical outcomes when adding the handoff bit.

    Notes
    -----
    Serialize schema discovery with ALTER so concurrent starts agree.
    """
    async with write_transaction(conn, immediate=True):
        columns = await conn.execute_fetchall("PRAGMA table_info(digest_runs)")
        if "delivery_pending" not in {row[1] for row in columns}:
            await conn.execute(
                "ALTER TABLE digest_runs ADD COLUMN delivery_pending INTEGER "
                "NOT NULL DEFAULT 0 CHECK (delivery_pending IN (0, 1))"
            )


class DigestRun(BaseModel):
    """One evaluated digest window, as read back from the database.

    Attributes
    ----------
    id
        Database primary key.
    guild_id, channel_id
        Where the digest was (or would have been) posted.
    covered_from, covered_until
        The window's bounds.
    new_fact_count, milestone_count, updated_fact_count
        What the window contained AT THE MOMENT IT WAS EVALUATED, recorded
        rather than recomputed: the facts behind them keep changing afterwards,
        so this is the only moment at which they are knowable.
    outcome
        How the window was resolved.
    ran_at
        When it was evaluated.
    """

    id: int
    guild_id: int
    channel_id: int
    covered_from: datetime
    covered_until: datetime
    new_fact_count: int
    milestone_count: int
    updated_fact_count: int
    outcome: DigestRunOutcome
    ran_at: datetime


def _row_to_run(row: sqlite3.Row) -> DigestRun:
    return DigestRun(
        id=row[0],
        guild_id=row[1],
        channel_id=row[2],
        covered_from=row[3],
        covered_until=row[4],
        new_fact_count=row[5],
        milestone_count=row[6],
        updated_fact_count=row[7],
        outcome=DigestRunOutcome(row[8]),
        ran_at=row[9],
    )


def due_cutoff(now: datetime, interval_seconds: int) -> str:
    """Return the newest window end that still leaves a guild due for a digest.

    Parameters
    ----------
    now
        Timezone-aware moment to measure from.
    interval_seconds
        The guild's configured cadence. Must be positive.

    Returns
    -------
    str
        `now - interval_seconds` as fixed-width UTC ISO-8601 text, directly
        comparable against a stored `covered_until`.

    Raises
    ------
    ValueError
        If `now` is naive or `interval_seconds` is not positive.

    Notes
    -----
    A guild is due when the last window it finished ended at or before this
    moment. Expressed as one function, and as a fixed-width UTC ISO string,
    because the same value is used in two places that must agree exactly: the
    scheduler's own "is this guild due" decision, and the WHERE clause of the
    claim below that re-checks it at write time under concurrency. Two separate
    subtractions would be two chances to disagree by a microsecond.
    """
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")
    if interval_seconds <= 0:
        raise ValueError(f"interval_seconds must be positive, got {interval_seconds}")
    return utc_iso(now.astimezone(UTC) - timedelta(seconds=interval_seconds))


async def last_covered_until(conn: aiosqlite.Connection, *, guild_id: int) -> str | None:
    """Read the latest consumed boundary, including uncertain handoffs."""
    async with connection_lock(conn):
        return await last_covered_until_locked(conn, guild_id=guild_id)


async def last_covered_until_locked(conn: aiosqlite.Connection, *, guild_id: int) -> str | None:
    """Keep the caller's lock through both source and boundary validation."""
    rows = await conn.execute_fetchall(
        f"SELECT MAX(covered_until) FROM digest_runs WHERE guild_id = ? AND {ADVANCING}",
        (guild_id,),
    )
    return next((row[0] for row in rows), None)


async def try_claim_digest_run(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    covered_from: str,
    covered_until: str,
    new_fact_count: int,
    milestone_count: int,
    updated_fact_count: int,
    outcome: DigestRunOutcome,
    cutoff: str,
    now: datetime,
    validate_locked: Callable[[], Awaitable[bool]] | None = None,
) -> int | None:
    """Commit a window once, returning its ID to the winning worker.

    Notes
    -----
    A stale sweep may finish an entire interval late. Both the actual start
    and the due cutoff bound the preceding end. Validate the rendered inputs
    under the same writer lock. RETURNING yields one ID or no rows in
    one worker request, including cursor consumption. Keep network I/O
    outside this transaction.
    """
    if now.tzinfo is None:
        raise ValueError("now must be a timezone-aware datetime")
    if covered_until <= covered_from:
        raise ValueError("covered_until must be after covered_from")
    if covered_from > cutoff:
        return None
    pending = outcome is DigestRunOutcome.UNCONFIRMED
    async with write_transaction(conn, immediate=True):
        if validate_locked is not None and not await validate_locked():
            return None
        rows = await conn.execute_fetchall(
            _CLAIM_RUN_SQL,
            (
                guild_id,
                channel_id,
                covered_from,
                covered_until,
                new_fact_count,
                milestone_count,
                updated_fact_count,
                DigestRunOutcome.POSTED if pending else outcome,
                utc_iso(now),
                int(pending),
                guild_id,
                covered_from,
            ),
        )
        return next((int(row[0]) for row in rows), None)


async def confirm_digest_run(conn: aiosqlite.Connection, *, run_id: int) -> None:
    """Record a positive acknowledgement exactly once."""
    await settle_delivery(
        conn,
        "UPDATE digest_runs SET delivery_pending = 0 WHERE id = ? AND delivery_pending = 1",
        (run_id,),
    )


async def mark_digest_run_failed(conn: aiosqlite.Connection, *, run_id: int) -> None:
    """Release a rejected handoff without reopening a settled window.

    Notes
    -----
    A disconnected client cannot tell whether Discord accepted the message.
    Only a definite refusal or a local stop before sending permits this write.
    """
    await settle_delivery(
        conn,
        "UPDATE digest_runs SET outcome = ?, delivery_pending = 0 "
        "WHERE id = ? AND delivery_pending = 1",
        (DigestRunOutcome.POST_FAILED, run_id),
    )


async def get_digest_runs(
    conn: aiosqlite.Connection, *, guild_id: int, limit: int
) -> list[DigestRun]:
    """Return a guild's most recent digest runs, newest first.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild whose runs to read.
    limit
        Maximum rows. Must not be negative -- SQLite reads LIMIT -1 as "no
        limit", the same trap `get_pending_facts` and `get_recent_signals` both
        document.

    Returns
    -------
    list[DigestRun]
        Up to `limit` runs, newest first.

    Raises
    ------
    ValueError
        If `limit` is negative.

    Notes
    -----
    Newest first, unlike the pending-review work queue and like every other
    diagnostic read in this project: the question this answers is "what has the
    digest been doing lately", and the useful end of that is the recent one.
    """
    if limit < 0:
        raise ValueError(f"limit must not be negative, got {limit}")

    async with connection_lock(conn):
        async with conn.execute(
            f"""
            SELECT {_RUN_COLUMNS} FROM digest_runs
            WHERE guild_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (guild_id, limit),
        ) as cursor:
            rows = await cursor.fetchall()
    return [_row_to_run(row) for row in rows]
