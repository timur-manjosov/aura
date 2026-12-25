"""Read the inputs for a digest without transferring any vectors."""

from __future__ import annotations

import asyncio
import operator
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from types import EllipsisType
from typing import Final

import aiosqlite

from lyvure.db.care import OPEN_SUGGESTION_COUNT
from lyvure.db.connection import connection_lock
from lyvure.db.digest_config import DIGEST_SETTINGS_SQL, DigestConfig, digest_config_from_row
from lyvure.db.digest_state import ADVANCING

# Cap both work axes of the equality check while holding the writer lock.
# At most 16 fixed-width records and 32 KiB of Unicode storage per side.
_INLINE_ROWS: Final = 16
_INLINE_UNITS: Final = 8 * 1024


def _small(rows: Sequence[sqlite3.Row]) -> bool:
    """Bound comparison work, including long or malformed source fields."""
    return (
        len(rows) <= _INLINE_ROWS
        and sum(len(value) for row in rows for value in row if isinstance(value, (str, bytes)))
        <= _INLINE_UNITS
    )


# Cover both sides of each change. An active successor may predate the
# window. A successor created after it or already retired is never current.
# When requested, a single header holds the eight settings fields and
# the care count. Its NULL event time sorts before every fact, even when
# the server has no settings. Neither metadata nor fact text is repeated.
_WINDOW: Final = f"""
WITH retired AS (
    SELECT id, superseded_by_id
    FROM facts
    WHERE guild_id = :guild AND status = 'superseded'
      AND superseded_at > :since AND superseded_at <= :until
), relevant AS (
    SELECT id FROM facts
    WHERE guild_id = :guild AND status = 'active'
      AND created_at > :since AND created_at <= :until
    UNION SELECT id FROM retired
    UNION SELECT superseded_by_id FROM retired WHERE superseded_by_id IS NOT NULL
)
SELECT f.id AS fact_id, f.guild_id, f.channel_id, f.message_id, f.content, f.status,
       f.superseded_by_id, f.created_at, f.superseded_at,
       EXISTS (
            SELECT 1 FROM pending_facts p WHERE p.guild_id = f.guild_id
            AND p.confirmed_fact_id = f.id AND p.status = 'confirmed'
            AND p.category = 'milestone'
       ) AS milestone,
       coalesce(f.superseded_at, f.created_at) AS event_time
FROM relevant r JOIN facts f ON f.id = r.id
WHERE f.guild_id = :guild AND f.created_at <= :until AND
    (f.status = 'active' OR (f.superseded_at > :since AND f.superseded_at <= :until))
UNION ALL
SELECT saved.*, CASE WHEN :care THEN ({OPEN_SUGGESTION_COUNT}) END, NULL, NULL
FROM (SELECT 1) LEFT JOIN (
    {DIGEST_SETTINGS_SQL} WHERE :validate AND guild_id = :guild
      AND (:dispatch OR :boundary IS (
            SELECT MAX(covered_until) FROM digest_runs WHERE guild_id=:guild AND {ADVANCING}
      ))
) saved ON TRUE
WHERE :care OR :validate
ORDER BY event_time, fact_id
"""


@dataclass(frozen=True, slots=True)
class DigestSnapshot:
    """One bounded set of source rows, in event order, for a single guild."""

    guild_id: int
    since: str
    until: str
    rows: Sequence[sqlite3.Row]
    care_open: int | None

    async def current_locked(
        self,
        conn: aiosqlite.Connection,
        config: DigestConfig,
        *,
        preview_boundary: str | EllipsisType | None = ...,
    ) -> bool:
        """Check exact equality under the claim's writer lock.

        Notes
        -----
        A preview must read its watermark and evidence in the same statement.
        None means no delivery yet. Dispatch validates time in its claim and
        must still allow a fallback against its own outstanding reservation.

        A count or a list of IDs misses edited text, redacted sources and
        category changes. The second indexed read is proportional to changes
        in the window, independent of the number of chain hops. Compare
        small snapshots directly to avoid scheduling a worker under lock.
        Large windows and long individual fields stay off the event loop.
        """
        if self.guild_id != config.guild_id:
            return False
        current, settings = await _snapshot_locked(
            conn,
            self.guild_id,
            self.since,
            self.until,
            self.care_open is not None,
            validate=True,
            preview_boundary=preview_boundary,
        )
        if settings != config or len(current.rows) != len(self.rows):
            return False
        if _small(self.rows) and _small(current.rows):
            return self == current
        return await asyncio.to_thread(operator.eq, self, current)


async def _snapshot_locked(
    conn: aiosqlite.Connection,
    guild_id: int,
    since: str,
    until: str,
    care: bool,
    *,
    validate: bool,
    preview_boundary: str | EllipsisType | None = ...,
) -> tuple[DigestSnapshot, DigestConfig | None]:
    """Unpack the optional metadata once for the whole window."""
    rows = iter(
        await conn.execute_fetchall(
            _WINDOW,
            {
                "guild": guild_id,
                "since": since,
                "until": until,
                "care": care,
                "validate": validate,
                "dispatch": preview_boundary is ...,
                "boundary": None if preview_boundary is ... else preview_boundary,
            },
        )
    )
    settings = None
    count = None
    if care or validate:
        header = next(rows)
        if validate and header[0] is not None:
            settings = digest_config_from_row(header)
        if care:
            count = int(header[8])
    return DigestSnapshot(guild_id, since, until, tuple(rows), count), settings


async def digest_snapshot(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    since: str,
    until: str,
    include_care_count: bool = False,
) -> DigestSnapshot:
    """Read (since, until] and the optional care count in one statement."""
    async with connection_lock(conn):
        return await digest_snapshot_locked(conn, guild_id, since, until, include_care_count)


async def digest_snapshot_locked(
    conn: aiosqlite.Connection, guild_id: int, since: str, until: str, care: bool
) -> DigestSnapshot:
    """Read the window under an existing schedule or source lock.

    Notes
    -----
    Use the caller's writer turn and release it before formatting or
    network I/O. Revalidate the snapshot before handing it off.
    """
    snapshot, _ = await _snapshot_locked(conn, guild_id, since, until, care, validate=False)
    return snapshot
