"""Vector-free projections for summaries and the dashboard."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Final

import aiosqlite

from aura.db.connection import connection_lock
from aura.db.models import Fact

# Owner, status and source are read with the category in one snapshot. The
# partial index on confirmed candidates also covers manually entered facts
# (no category). Time and ID form a total order even on a coarse clock.
DISPLAY_FIELDS: Final = """
f.id, f.guild_id, f.channel_id, f.message_id, f.content, f.status,
f.superseded_by_id, f.created_at, f.superseded_at
"""
DISPLAY_FACT_SQL: Final = f"""
SELECT {DISPLAY_FIELDS},
       (SELECT p.category FROM pending_facts AS p
        WHERE p.guild_id=f.guild_id AND p.confirmed_fact_id=f.id
          AND p.status='confirmed' ORDER BY p.id DESC LIMIT 1)
"""
_ACTIVE: Final = DISPLAY_FACT_SQL + " FROM facts AS f WHERE f.guild_id=? AND f.status='active'"
_NEWEST: Final = " ORDER BY f.created_at DESC, f.id DESC"


async def welcome_facts(conn: aiosqlite.Connection, guild_id: int) -> Sequence[sqlite3.Row]:
    """Read one guild once, in priority order within each category."""
    async with connection_lock(conn):
        return tuple(await conn.execute_fetchall(_ACTIVE + _NEWEST, (guild_id,)))


async def unchanged_locked(
    conn: aiosqlite.Connection, guild_id: int, expected: Sequence[sqlite3.Row]
) -> bool:
    """Compare every selected source in a single bounded guild read.

    Notes
    -----
    A queued join can outlive a deletion, edit, source erasure or retirement.
    The caller holds the writer lock through the reservation. At most the
    configured fact limit (100) is bound, independent of the corpus size.
    """
    if not expected:
        return False
    ids = tuple(row[0] for row in expected)
    marks = ",".join("?" for _ in ids)
    rows = await conn.execute_fetchall(f"{_ACTIVE} AND f.id IN ({marks})", (guild_id, *ids))
    return {row[0]: row for row in rows} == {row[0]: row for row in expected}


def summary_fact(row: sqlite3.Row) -> Fact:
    """Decode a display projection. Never use its empty vector for retrieval."""
    return Fact(
        id=row[0],
        guild_id=row[1],
        channel_id=row[2],
        message_id=row[3],
        content=row[4],
        embedding=b"",
        status=row[5],
        superseded_by_id=row[6],
        created_at=row[7],
        superseded_at=row[8],
    )
