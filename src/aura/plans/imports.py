"""How much importing of older messages (backfill) a guild has left under its plan.

Free imports once per guild ID: `import_batches` batches over the guild's whole
life, counted in aura.db.import_allowance (which outlives purge_guild, so a
re-invited bot never starts a second free import). Pro and Pro Plus import
`import_batches` per UTC calendar month, counted from the backfill ledger in the
same month window as the answer quota (aura.plans.calendar).

The result is handed to the backfill ledger as its daily cap -- the ledger
itself is unchanged: allowing "today's rows + what is left" for today makes the
ledger's own atomic INSERT the thing that stops the import exactly at the
allowance.

Imports aura.db and aura.plans; no Discord, no model.
"""

from __future__ import annotations

from datetime import datetime
from typing import Final

import aiosqlite

from aura.db.backfill_state import count_backfill_calls_on
from aura.db.connection import connection_lock, utc_day
from aura.db.import_allowance import import_batches_used
from aura.plans.calendar import month_window
from aura.plans.limits import ImportWindow, PlanLimits

_COUNT_MONTH_SQL: Final = (
    "SELECT COUNT(*) FROM backfill_calls WHERE guild_id = ? AND call_day BETWEEN ? AND ?"
)


async def import_batches_spent(
    conn: aiosqlite.Connection, *, guild_id: int, limits: PlanLimits, now: datetime
) -> int:
    """Return the import batches a guild has spent in its plan's window.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.
    limits
        Its plan limits; their `import_window` picks the count.
    now
        Timezone-aware moment.

    Returns
    -------
    int
        ONCE: every batch since plans were switched on. MONTH: this UTC
        month's backfill calls.
    """
    if limits.import_window is ImportWindow.ONCE:
        return await import_batches_used(conn, guild_id=guild_id)
    window = month_window(now)
    async with connection_lock(conn):
        async with conn.execute(
            _COUNT_MONTH_SQL, (guild_id, window.first_day, window.last_day)
        ) as cursor:
            row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def import_batches_left(
    conn: aiosqlite.Connection, *, guild_id: int, limits: PlanLimits, now: datetime
) -> int:
    """Return how many import batches a guild may still spend in its window.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.
    limits
        Its plan limits.
    now
        Timezone-aware moment.

    Returns
    -------
    int
        Never negative; 0 for a guild over its allowance (after a downgrade).
    """
    spent = await import_batches_spent(conn, guild_id=guild_id, limits=limits, now=now)
    return max(0, limits.import_batches - spent)


async def import_daily_cap(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    limits: PlanLimits,
    backfill_daily_cap: int,
    now: datetime,
) -> int:
    """Return the backfill ledger cap that stops today's import at the plan's allowance.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.
    limits
        Its plan limits.
    backfill_daily_cap
        BACKFILL_DAILY_CAP, the per-day bound that still applies.
    now
        Timezone-aware moment.

    Returns
    -------
    int
        min(BACKFILL_DAILY_CAP, today's calls + batches left): the ledger's
        guarded INSERT then grants exactly the batches still allowed today.

    Notes
    -----
    Both terms are read from the same `now`, so today's calls are part of the
    window's spent count and are added back once, not twice.
    """
    today = await count_backfill_calls_on(conn, guild_id=guild_id, day=utc_day(now))
    left = await import_batches_left(conn, guild_id=guild_id, limits=limits, now=now)
    return min(backfill_daily_cap, today + left)
