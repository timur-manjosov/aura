"""Daily per-guild counts of what happened to messages before the proactive gate (6c).

The proactive trail (lyvure.db.proactive_signals) records only messages that
reached the gate. Everything stopped earlier -- a channel nobody switched on, a
thread, a plan that excludes proactive relief, a cost brake, the monthly quota
-- used to leave no trace at all, so a guild where Lyvure "never answers" could
not be told apart from one where nobody asks. This table counts those, plus
the classified messages as the denominator.

Invariants
----------
* One row per (guild, UTC day, reason); `count >= 1`; `reason` is one of
  `IntakeReason` (a CHECK constraint enforces both).
* No channel, message or member reference and no text: a row is three keys and
  a number.
* Only `add_intake_counts` writes it, `lyvure.db.deletion` deletes from it.

Imports only lyvure.db.connection.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum

import aiosqlite

from lyvure.db.connection import connection_lock, utc_iso


class IntakeReason(StrEnum):
    """What happened to one human guild message before the proactive gate."""

    CLASSIFIED = "classified"
    """It reached the gate (and has a proactive_signals row)."""
    CHANNEL_OFF = "channel_off"
    """Proactive relief is not switched on in its channel."""
    THREAD_NOT_FOLLOWED = "thread_not_followed"
    """It was written in a thread (PROACTIVE_FOLLOW_THREADS off, or a private thread)."""
    PLAN_EXCLUDES = "plan_excludes"
    """The guild's plan does not include proactive relief."""
    COST_BRAKE = "cost_brake"
    """A cost brake stopped paid answers."""
    MONTHLY_QUOTA = "monthly_quota"
    """The month's answers were used up."""
    CHECK_FAILED = "check_failed"
    """The plan decision failed; proactive relief stayed silent."""


async def add_intake_counts(
    conn: aiosqlite.Connection,
    counts: Mapping[tuple[int, str, IntakeReason], int],
    *,
    now: datetime,
) -> None:
    """Add buffered counts to the table in one transaction.

    Parameters
    ----------
    conn
        Open database connection.
    counts
        Count per (guild ID, UTC day "YYYY-MM-DD", reason). Non-positive
        counts are skipped.
    now
        Timezone-aware moment, stored as `first_seen_at` of a new row.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If `now` is naive.

    Notes
    -----
    All rows or none: an exception rolls the transaction back, so a count is
    never half-added.
    """
    async with connection_lock(conn):
        # A purge can retire entries until this writer actually owns the lock.
        stamp = utc_iso(now)
        rows = [
            (guild_id, day, reason.value, count, stamp)
            for (guild_id, day, reason), count in counts.items()
            if count > 0
        ]
        if not rows:
            return
        try:
            await conn.executemany(
                """
                INSERT INTO proactive_intake (guild_id, day, reason, count, first_seen_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (guild_id, day, reason) DO UPDATE SET count = count + excluded.count
                """,
                rows,
            )
            await conn.commit()
        except BaseException:
            await conn.rollback()
            raise
