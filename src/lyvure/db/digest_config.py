"""Per-guild configuration for the periodic digest (CLAUDE.md's fourth trigger):
which channel it goes to, how often, and whether it runs at all.

A deliberate sibling of lyvure.db.proactive_channel_config and
lyvure.db.extraction_channel_config -- same opt-in-by-default invariant, same
upsert shape, same "who changed it and when" audit columns -- with one
structural difference stated up front because it is the thing a reader will
notice first: **this table is keyed by guild, not by channel.** The reasoning is
in schema.sql above the table; the short version is that "may Lyvure speak here"
is a property each channel answers for itself, while "where does this server's
digest go" is one question about one server with exactly one answer.

**A guild with no row is OFF.** The scheduler reads enabled configurations
and their boundaries together. The final handoff reads the same projection
alongside the current facts. A removed configuration cancels the delivery.

This module owns exactly one table and imports nothing from lyvure.db.repository,
for the same isolation reason its two siblings give: a configuration switch is
none of the four things CLAUDE.md admits into the knowledge model, and it should
stay separable from the facts it schedules.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Final

import aiosqlite
from pydantic import BaseModel

from lyvure.db.connection import connection_lock, utc_iso, utc_now_iso, write_transaction
from lyvure.db.digest_state import ADVANCING

logger = logging.getLogger(__name__)

_FIELDS: Final = (
    "SELECT guild_id, channel_id, interval_seconds, digest_enabled, enabled_at, "
    "config.updated_by_id, config.updated_at, guild_locale.locale "
)
_TABLES: Final = "FROM digest_config AS config LEFT JOIN guild_locale USING (guild_id)"
DIGEST_SETTINGS_SQL: Final = _FIELDS + _TABLES
_SCHEDULE_SQL: Final = f"""
    {_FIELDS}, (
        SELECT MAX(covered_until) FROM digest_runs
        WHERE guild_id = config.guild_id AND {ADVANCING}
    ) {_TABLES} WHERE digest_enabled = 1
"""
_SCHEDULES: Final = _SCHEDULE_SQL + " ORDER BY guild_id"

# A stored interval outside this range cannot have come from the slash command,
# whose choices are a fixed set (see lyvure.digest.intervals). It can only come
# from a hand-edited database, and both ends of the range are guarded because
# both break something real: at or below zero every sweep would find the guild
# due and post a digest every hour forever, and a value past ten years makes the
# "next digest" arithmetic meaningless rather than merely long. Such a row is
# skipped with a warning rather than clamped -- Lyvure should not invent a
# schedule an operator did not choose.
MIN_INTERVAL_SECONDS: Final = 60
MAX_INTERVAL_SECONDS: Final = 10 * 365 * 24 * 60 * 60


class DigestConfig(BaseModel):
    """One guild's digest settings, as read back from the database.

    Attributes
    ----------
    guild_id
        The guild these settings belong to. The table's primary key.
    channel_id
        Where the digest is posted.
    interval_seconds
        How often, in seconds. Always within
        [`MIN_INTERVAL_SECONDS`, `MAX_INTERVAL_SECONDS`] when it reaches the
        scheduler; see `get_enabled_digest_configs`.
    digest_enabled
        Whether the trigger runs at all.
    enabled_at
        The baseline the first digest's window starts from. See the note.
    updated_by_id, updated_at
        Who last changed these settings, and when.

    Notes
    -----
    `enabled_at` is the baseline the FIRST digest is measured from, not a
    diagnostic timestamp: with no previous run to start from, a digest has to
    begin somewhere, and "when a moderator turned this on" is the only honest
    answer -- covering all of history instead is the onboarding trigger's job.
    It is preserved across a change of channel or interval and reset when
    digests are re-enabled after being off, so a pause is never retro-reported
    (see set_digest_config).
    """

    guild_id: int
    channel_id: int
    interval_seconds: int
    digest_enabled: bool
    enabled_at: datetime
    updated_by_id: int
    updated_at: datetime
    locale: str | None = None


def digest_config_from_row(row: sqlite3.Row) -> DigestConfig:
    """Parse the shared settings projection from a schedule, lookup or handoff."""
    return DigestConfig(
        guild_id=row[0],
        channel_id=row[1],
        interval_seconds=row[2],
        digest_enabled=bool(row[3]),
        enabled_at=row[4],
        updated_by_id=row[5],
        updated_at=row[6],
        locale=row[7],
    )


async def set_digest_config(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    interval_seconds: int,
    enabled: bool,
    updated_by_id: int,
) -> None:
    """Write one guild's digest settings, recording who changed them.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to configure.
    channel_id
        Where digests should be posted.
    interval_seconds
        Cadence. Must lie in
        [`MIN_INTERVAL_SECONDS`, `MAX_INTERVAL_SECONDS`].
    enabled
        Whether the trigger runs.
    updated_by_id
        The moderator making the change.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If `interval_seconds` is outside the accepted range. Refusing it at the
        one write path is what keeps the reader's identical check a guard
        rather than a policy.

    Notes
    -----
    Idempotent per guild. An upsert keyed on guild_id, the same shape its two
    channel-scoped siblings use: reconfiguring the same guild repeatedly leaves
    exactly one row, always reflecting the most recent decision.

    The CASE expression on enabled_at is the only non-obvious part, and it
    encodes a product decision rather than a storage detail. The baseline is
    preserved only while digests stay continuously on, so that changing the
    channel or the interval mid-week does not silently discard the changes
    accumulated since the last digest. Every other transition sets it to now:

      * off (or absent) -> on: the first digest covers the period starting now,
        not the entire history of the server. A moderator switching digests on
        is asking "tell me what changes from here", and dumping everything Lyvure
        has ever learned into a "what's new" post would be both wrong and, on a
        server with any history, unreadable.
      * on -> on again after a pause: the same reasoning. The silent period is
        deliberately not retro-reported -- a digest re-enabled in March should
        not open with three months of accumulated changes.
      * on -> off: irrelevant while off, and reset for whenever it comes back.
    """
    async with write_transaction(conn):
        await set_digest_config_locked(
            conn,
            guild_id=guild_id,
            channel_id=channel_id,
            enabled=enabled,
            interval_seconds=interval_seconds,
            updated_by_id=updated_by_id,
        )


async def set_digest_config_locked(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    interval_seconds: int,
    enabled: bool,
    updated_by_id: int,
) -> None:
    """Persist digest settings within the caller's transaction.

    Notes
    -----
    A setup confirmation and a single command share this write. Only the
    caller knows when all dependent settings are safe to commit.
    """
    if not MIN_INTERVAL_SECONDS <= interval_seconds <= MAX_INTERVAL_SECONDS:
        raise ValueError(
            f"interval_seconds must be between {MIN_INTERVAL_SECONDS} and "
            f"{MAX_INTERVAL_SECONDS}, got {interval_seconds}"
        )

    now = utc_now_iso()
    await conn.execute(
        """
        INSERT INTO digest_config
            (guild_id, channel_id, interval_seconds, digest_enabled, enabled_at,
             updated_by_id, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (guild_id) DO UPDATE SET
            channel_id = excluded.channel_id,
            interval_seconds = excluded.interval_seconds,
            digest_enabled = excluded.digest_enabled,
            enabled_at = CASE
                WHEN digest_config.digest_enabled = 1 AND excluded.digest_enabled = 1
                THEN digest_config.enabled_at
                ELSE excluded.enabled_at
            END,
            updated_by_id = excluded.updated_by_id,
            updated_at = excluded.updated_at
        """,
        (guild_id, channel_id, interval_seconds, int(enabled), now, updated_by_id, now),
    )


async def get_digest_config(conn: aiosqlite.Connection, *, guild_id: int) -> DigestConfig | None:
    """Return one guild's digest settings, or None if never configured.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.

    Returns
    -------
    DigestConfig or None
        The stored settings, enabled or not, and without the range check
        `get_enabled_digest_configs` applies; None only when the guild has no
        row at all.

    Notes
    -----
    Returns a disabled row as a row, not as None: the slash command needs to
    tell "never set up" (where it must ask for a channel) apart from "set up and
    switched off" (where the previous channel and interval are still the
    sensible thing to switch back on).
    """
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(f"{DIGEST_SETTINGS_SQL} WHERE guild_id = ?", (guild_id,))
    row = next(iter(rows), None)
    return None if row is None else digest_config_from_row(row)


def _schedules(
    rows: Iterable[sqlite3.Row], due_at: datetime | None
) -> list[tuple[DigestConfig, str | None]]:
    """Isolate a malformed setting or timestamp to its own guild."""
    schedules: list[tuple[DigestConfig, str | None]] = []
    for row in rows:
        try:
            last = row[8]
            if due_at is not None and MIN_INTERVAL_SECONDS <= row[2] <= MAX_INTERVAL_SECONDS:
                enabled = datetime.fromisoformat(row[4])
                baseline = (
                    max(enabled, datetime.fromisoformat(last)) if last is not None else enabled
                )
                if baseline > due_at:
                    logger.warning("Digest clock behind last boundary for guild %s", row[0])
                    continue
                if due_at - baseline < timedelta(seconds=row[2]):
                    continue
            config = digest_config_from_row(row)
            if config.enabled_at.tzinfo is None or (
                last is not None and utc_iso(datetime.fromisoformat(last)) != last
            ):
                raise ValueError("Invalid digest timestamp")
        except (ValueError, TypeError, OverflowError):
            logger.warning("Skipping malformed digest schedule for guild %s", row[0])
            continue
        if not MIN_INTERVAL_SECONDS <= config.interval_seconds <= MAX_INTERVAL_SECONDS:
            logger.warning(
                "Skipping the digest for guild %s: its stored interval of %s second(s) is "
                "outside the accepted range (%s-%s). Fix it with /lyvure-digest.",
                config.guild_id,
                config.interval_seconds,
                MIN_INTERVAL_SECONDS,
                MAX_INTERVAL_SECONDS,
            )
            continue
        schedules.append((config, last))
    return schedules


async def digest_schedule_locked(
    conn: aiosqlite.Connection, guild_id: int
) -> tuple[DigestConfig, str | None] | None:
    """Read one enabled schedule and its watermark in the same statement.

    Notes
    -----
    A preview must apply the watermark that belongs to the schedule
    it observed. The caller keeps the lock through source selection.
    """
    rows = await conn.execute_fetchall(_SCHEDULE_SQL + " AND config.guild_id=?", (guild_id,))
    return next(iter(_schedules(rows, None)), None)


async def digest_schedules(
    conn: aiosqlite.Connection, *, due_at: datetime | None = None
) -> list[tuple[DigestConfig, str | None]]:
    """Read enabled schedules and their watermarks in one indexed statement.

    Notes
    -----
    Idle guilds need no additional database calls on a sweep. Validate rows
    off the event loop so a large installation does not delay the gateway.
    """
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(_SCHEDULES)
    return await asyncio.to_thread(
        _schedules, rows, due_at.astimezone(UTC) if due_at is not None else None
    )


async def get_enabled_digest_configs(conn: aiosqlite.Connection) -> list[DigestConfig]:
    """Return all valid enabled configurations in guild order."""
    return [config for config, _ in await digest_schedules(conn)]
