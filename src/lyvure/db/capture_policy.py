"""One indexed channel and review predicate for preflight and commit."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Final

import aiosqlite

from lyvure.db.connection import connection_lock, utc_iso

# Rows already enabled at startup have no local change sequence. A fresh
# opt-in gets one inside the configuration transaction. Commits from a
# separate connection advance SQLite's own version and invalidate the read.
# Reapplying an active channel can change updated_at without ending the window.
type _Revision = tuple[int | None, int]

# A decision exactly on the cutoff leaves a full pause interval since review.
_PAUSED: Final = """
    EXISTS (SELECT 1 FROM pending_facts
            WHERE guild_id=:guild AND status='pending' AND created_at<=:cutoff)
    AND NOT EXISTS (SELECT 1 FROM pending_facts
                    WHERE guild_id=:guild AND resolved_at>:cutoff)
"""
_CHANNEL: Final = f"""
    SELECT (SELECT revision FROM capture_windows WHERE channel_id=:channel),
           (SELECT data_version FROM pragma_data_version)
    FROM extraction_channel_config
    WHERE channel_id=:channel AND guild_id=:guild AND extraction_enabled=1
    AND (:cap IS NULL OR channel_id IN (
        SELECT channel_id FROM extraction_channel_config
        WHERE guild_id=:guild AND extraction_enabled=1 ORDER BY channel_id LIMIT :cap
    ))
    AND (:cutoff IS NULL OR NOT ({_PAUSED}))
"""


async def paused_locked(conn: aiosqlite.Connection, guild_id: int, cutoff: datetime) -> bool:
    """Share the exact review boundary with health, flush and intake.

    Notes
    -----
    Use the caller's lock. A second admission to the same queue could
    observe a different review state.
    """
    [(paused,)] = await conn.execute_fetchall(
        f"SELECT {_PAUSED}", {"guild": guild_id, "cutoff": utc_iso(cutoff)}
    )
    return bool(paused)


@dataclass(frozen=True, slots=True)
class CapturePolicy:
    """Immutable worker input. The plan gate stays on the event loop."""

    channel_limit: int | None = None
    review_cutoff: datetime | None = None
    retention: tuple[int, datetime] | None = None

    def bindings(self, guild_id: int, channel_id: int) -> dict[str, int | str | None]:
        """Bind explicit IDs on both sides of inference.

        Notes
        -----
        Preflight and final admission must apply the same UTC cutoff and
        channel ordering to the same guild.
        """
        return {
            "guild": guild_id,
            "channel": channel_id,
            "cap": self.channel_limit,
            "cutoff": utc_iso(self.review_cutoff) if self.review_cutoff else None,
        }

    def current(
        self, db: sqlite3.Connection, guild_id: int, channel_id: int, revision: _Revision
    ) -> bool:
        """Check consent and rank in the same transaction that stores the reference.

        Notes
        -----
        The original window can end even if the channel is enabled again
        at the same clock reading. Compare its revision as well as policy.
        """
        row = db.execute(_CHANNEL, self.bindings(guild_id, channel_id)).fetchone()
        return row is not None and tuple(row) == revision


@dataclass(frozen=True, slots=True)
class CaptureAdmission:
    """The original channel revision and a fresh plan lookup at write time."""

    revision: _Revision
    policy: Callable[[], CapturePolicy | None]


async def preflight(
    conn: aiosqlite.Connection,
    guild_id: int,
    channel_id: int,
    policy: Callable[[], CapturePolicy | None],
) -> CaptureAdmission | None:
    """Stop before inference unless both the plan and the channel allow capture.

    Notes
    -----
    A channel can be disabled and enabled again while the detector runs.
    Matching the original revision also excludes work from that earlier window.
    """
    async with connection_lock(conn):
        rules = policy()
        if rules is None:
            return None
        rows = await conn.execute_fetchall(_CHANNEL, rules.bindings(guild_id, channel_id))
    row = next(iter(rows), None)
    return CaptureAdmission((row[0], row[1]), policy) if row is not None else None
