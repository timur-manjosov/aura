"""Per-guild configuration for onboarding (CLAUDE.md's THIRD trigger): which
channel a new member's summary of the current knowledge model goes to, and
whether it runs at all.

A deliberate sibling of lyvure.db.digest_config -- same opt-in-by-default
invariant, same upsert shape, same "who changed it and when" audit columns,
and the same structural choice of being keyed by guild rather than by channel
(see schema.sql above the table for the reasoning, which is identical to
digest_config's: "where does this go" is one question per server with exactly
one answer). Simpler than digest_config in one respect: onboarding carries no
interval and no baseline timestamp, because it does not summarize a *window*
of change -- every onboarding message reflects the full active knowledge model
at the moment a member joins, so there is no "since when" to anchor.

**A guild with no row is OFF.** get_onboarding_config returning None is the
only signal the join handler needs -- there is no code path where an
unconfigured guild has to be recognised as a special case.

This module owns exactly one table and imports nothing from
lyvure.db.repository, for the same isolation reason its siblings give: a
configuration switch is none of the four things CLAUDE.md admits into the
knowledge model.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime

import aiosqlite
from pydantic import BaseModel

from lyvure.db.connection import connection_lock, utc_now_iso, write_transaction

_READ_CONFIG = (
    "SELECT guild_id, channel_id, onboarding_enabled, "
    "config.updated_by_id, config.updated_at, guild_locale.locale "
    "FROM onboarding_config AS config LEFT JOIN guild_locale USING (guild_id)"
)


class OnboardingConfig(BaseModel):
    """One guild's onboarding settings, as read back from the database.

    Attributes
    ----------
    guild_id
        The guild these settings belong to. The table's primary key.
    channel_id
        Where a new member's summary is posted.
    onboarding_enabled
        Whether the trigger runs at all. A disabled row is still a row; see
        `get_onboarding_config`.
    updated_by_id, updated_at
        Who last changed these settings, and when.
    """

    guild_id: int
    channel_id: int
    onboarding_enabled: bool
    updated_by_id: int
    updated_at: datetime
    locale: str | None = None


def _row_to_config(row: sqlite3.Row) -> OnboardingConfig:
    return OnboardingConfig(
        guild_id=row[0],
        channel_id=row[1],
        onboarding_enabled=bool(row[2]),
        updated_by_id=row[3],
        updated_at=row[4],
        locale=row[5],
    )


async def set_onboarding_config(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    enabled: bool,
    updated_by_id: int,
) -> None:
    """Write one guild's onboarding settings, recording who changed them.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to configure.
    channel_id
        Where onboarding summaries should be posted.
    enabled
        Whether the trigger runs.
    updated_by_id
        The moderator making the change.

    Returns
    -------
    None

    Notes
    -----
    Idempotent per guild. An upsert keyed on guild_id, the same shape
    digest_config uses: reconfiguring the same guild repeatedly leaves exactly
    one row, always reflecting the most recent decision.
    """
    async with write_transaction(conn):
        await set_onboarding_config_locked(
            conn,
            guild_id=guild_id,
            channel_id=channel_id,
            enabled=enabled,
            updated_by_id=updated_by_id,
        )


async def set_onboarding_config_locked(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    enabled: bool,
    updated_by_id: int,
) -> None:
    """Persist onboarding settings within the caller's transaction.

    Notes
    -----
    A setup confirmation and a single command share this write. Only the
    caller knows when all dependent settings are safe to commit.
    """
    now = utc_now_iso()
    await conn.execute(
        """
        INSERT INTO onboarding_config
            (guild_id, channel_id, onboarding_enabled, updated_by_id, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (guild_id) DO UPDATE SET
            channel_id = excluded.channel_id,
            onboarding_enabled = excluded.onboarding_enabled,
            updated_by_id = excluded.updated_by_id,
            updated_at = excluded.updated_at
        """,
        (guild_id, channel_id, int(enabled), updated_by_id, now),
    )


async def get_onboarding_config(
    conn: aiosqlite.Connection, *, guild_id: int
) -> OnboardingConfig | None:
    """Return one guild's onboarding settings, or None if never configured.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.

    Returns
    -------
    OnboardingConfig or None
        The stored settings, enabled or not; None only when the guild has no
        row at all.

    Notes
    -----
    Returns a disabled row as a row, not as None: the slash command needs to
    tell "never set up" (where it must ask for a channel) apart from "set up
    and switched off" (where the previous channel is still the sensible thing
    to switch back on) -- exactly as get_digest_config does.
    """
    async with connection_lock(conn):
        return await get_onboarding_config_locked(conn, guild_id=guild_id)


async def get_onboarding_config_locked(
    conn: aiosqlite.Connection, *, guild_id: int
) -> OnboardingConfig | None:
    """Read destination and language inside an existing handoff transaction."""
    rows = await conn.execute_fetchall(f"{_READ_CONFIG} WHERE guild_id = ?", (guild_id,))
    row = next(iter(rows), None)
    return None if row is None else _row_to_config(row)
