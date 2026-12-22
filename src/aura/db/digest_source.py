"""Read the inputs for a digest without transferring any vectors."""

from __future__ import annotations

import asyncio
import operator
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import aiosqlite

from aura.db.care import OPEN_SUGGESTION_COUNT
from aura.db.connection import connection_lock
from aura.db.digest_config import DigestConfig, get_digest_config_locked

# Cover both sides of each change. An active successor may predate the
# window. A successor created after it or already retired is never current.
# With the care line enabled, one NULL ID requests a header. It sorts
# before every real event (timestamps are NOT NULL) even on an empty
# window. This keeps only IDs in the set and runs the count once without
# materializing a second copy of all texts. No header means no count.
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
    UNION ALL SELECT NULL WHERE :care
)
SELECT f.id, f.guild_id, f.channel_id, f.message_id, f.content, f.status,
       f.superseded_by_id, f.created_at, f.superseded_at,
       EXISTS (
            SELECT 1 FROM pending_facts p WHERE p.guild_id = f.guild_id
            AND p.confirmed_fact_id = f.id AND p.status = 'confirmed'
            AND p.category = 'milestone'
       ) AS milestone,
       CASE WHEN r.id IS NULL THEN ({OPEN_SUGGESTION_COUNT}) END AS care_open
FROM relevant r LEFT JOIN facts f ON f.id = r.id
WHERE r.id IS NULL OR (
    f.guild_id = :guild AND f.created_at <= :until AND
    (f.status = 'active' OR (f.superseded_at > :since AND f.superseded_at <= :until))
)
ORDER BY coalesce(f.superseded_at, f.created_at), r.id
"""


@dataclass(frozen=True, slots=True)
class DigestSnapshot:
    """One bounded set of source rows, in event order, for a single guild."""

    guild_id: int
    since: str
    until: str
    rows: Sequence[sqlite3.Row]
    care_open: int | None

    async def current_locked(self, conn: aiosqlite.Connection, config: DigestConfig) -> bool:
        """Check exact equality under the claim's writer lock.

        Notes
        -----
        A count or a list of IDs misses edited text, redacted sources and
        category changes. The second indexed read is proportional to changes
        in the window, independent of the number of chain hops.
        """
        if (
            self.guild_id != config.guild_id
            or await get_digest_config_locked(conn, guild_id=self.guild_id) != config
        ):
            return False
        current = await _snapshot_locked(
            conn, self.guild_id, self.since, self.until, self.care_open is not None
        )
        return await asyncio.to_thread(operator.eq, self, current)


async def _snapshot_locked(
    conn: aiosqlite.Connection, guild_id: int, since: str, until: str, care: bool
) -> DigestSnapshot:
    rows = iter(
        await conn.execute_fetchall(
            _WINDOW, {"guild": guild_id, "since": since, "until": until, "care": care}
        )
    )
    count = int(next(rows)[-1]) if care else None
    return DigestSnapshot(guild_id, since, until, tuple(rows), count)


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
        return await _snapshot_locked(conn, guild_id, since, until, include_care_count)
