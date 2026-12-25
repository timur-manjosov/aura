"""Vector-free projections for summaries and the dashboard."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import aiosqlite

from lyvure.db.connection import connection_lock
from lyvure.db.models import Fact
from lyvure.db.vector_sources import selection_version_locked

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


# Avoid repeated scans of facts with the same confirmation time. A single
# row-value inequality can seek the date but scan every tied ID again on
# SQLite. Merge two disjoint, indexed ranges in the same display order.
_TIMELINE: Final = (
    DISPLAY_FACT_SQL
    + """
FROM facts AS f INDEXED BY idx_facts_active_created
WHERE f.guild_id=? AND f.status='active'
"""
)
_EARLIER: Final = (
    _TIMELINE
    + " AND f.created_at=? AND f.id<? UNION ALL "
    + _TIMELINE
    + " AND f.created_at<? ORDER BY created_at DESC, id DESC"
)
_TEXT: Final = "SELECT id, content FROM facts WHERE guild_id=? AND status='active'"
# Share the connection with other guilds even while scanning an archive.
_PAGE: Final = 2048
_ATTEMPTS: Final = 2


async def _projection(
    conn: aiosqlite.Connection, guild_id: int, *, welcome: bool
) -> Sequence[sqlite3.Row]:
    """Collect a single revision in short, independent writer turns.

    Notes
    -----
    A generation captures local writes and the external commit counter.
    Discard a partial projection as soon as either changes. An untracked
    connection or sustained churn falls back to one atomic SELECT. Never
    keep a cursor open while another coroutine uses the connection.
    """
    base = _ACTIVE + _NEWEST if welcome else _TEXT + " ORDER BY id"
    lock = connection_lock(conn)
    for _ in range(_ATTEMPTS):
        rows: list[sqlite3.Row] = []
        statement = base
        bindings: tuple[object, ...] = (guild_id,)
        version = None
        while True:
            async with lock:
                current = await selection_version_locked(conn, guild_id)
                if current is None:
                    return tuple(await conn.execute_fetchall(base, (guild_id,)))
                if version is not None and current != version:
                    break
                version = current
                page = list(await conn.execute_fetchall(statement + " LIMIT ?", (*bindings, _PAGE)))
                last = len(page) < _PAGE
                if last and rows and await selection_version_locked(conn, guild_id) != version:
                    break
            rows.extend(page)
            if last:
                return rows
            cursor = rows[-1]
            if welcome:
                statement = _EARLIER
                bindings = (guild_id, cursor[7], cursor[0], guild_id, cursor[7])
            else:
                statement = _TEXT + " AND id>? ORDER BY id"
                bindings = (guild_id, cursor[0])
    async with lock:
        return tuple(await conn.execute_fetchall(base, (guild_id,)))


async def welcome_facts(conn: aiosqlite.Connection, guild_id: int) -> Sequence[sqlite3.Row]:
    """Return one guild in priority order within each category.

    Notes
    -----
    Use confirmation time first, then the ID, even across tied pages.
    """
    return await _projection(conn, guild_id, welcome=True)


async def fingerprint_rows(conn: aiosqlite.Connection, guild_id: int) -> Sequence[sqlite3.Row]:
    """Read the entire active text set in ascending ID order.

    Notes
    -----
    A care sweep must notice edits even outside its recent ranking window.
    """
    return await _projection(conn, guild_id, welcome=False)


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


PAGE_SQL: Final = (
    DISPLAY_FACT_SQL
    + """,
    (SELECT group_concat(id) FROM (
        SELECT prior.id FROM facts AS prior
        WHERE prior.guild_id=f.guild_id AND prior.superseded_by_id=f.id
        ORDER BY prior.id LIMIT :predecessors
    ))
"""
)


@dataclass(frozen=True, slots=True)
class FactPageItem:
    """A display-only fact, category and bounded incoming links from one snapshot."""

    fact: Fact
    category: str | None
    predecessor_ids: list[int]

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> FactPageItem:
        """Decode only the selected fields. Never expose a vector in a view.

        Notes
        -----
        The SQL projection omits embeddings before transfer so a narrow
        page stays independent of vector width.
        """
        return cls(
            summary_fact(row), row[9], [int(i) for i in row[10].split(",")] if row[10] else []
        )


# A successor is unique. UNION stops a cycle. The reverse traversal excludes
# this path, so every remaining node can come from exactly one parent.
# Bound each parent's fan-out *before* expanding the breadth-first queue.
_DETAIL: Final = f"""
WITH RECURSIVE
focus(id) AS (
    SELECT id FROM facts WHERE id=:root AND guild_id=:guild
), newer(id) AS (
    SELECT id FROM focus
    UNION
    SELECT next.id
    FROM newer
    CROSS JOIN facts current ON current.id=newer.id
    CROSS JOIN facts next ON next.id=current.superseded_by_id
    WHERE next.guild_id=:guild
    LIMIT :width
), older(id, depth) AS (
    SELECT id, 0 FROM focus
    UNION ALL
    SELECT child.id, older.depth + 1
    FROM older
    CROSS JOIN facts child ON child.id IN (
        SELECT id FROM facts WHERE guild_id=:guild AND superseded_by_id=older.id
        ORDER BY id LIMIT :breadth
    )
    WHERE child.id NOT IN newer
    ORDER BY 2, 1 LIMIT :width
), linked(id) AS (
    SELECT edge.fact_a_id FROM fact_links edge
    CROSS JOIN facts peer ON peer.id=edge.fact_a_id
    WHERE edge.fact_b_id=(SELECT id FROM focus) AND peer.guild_id=:guild
    UNION ALL
    SELECT edge.fact_b_id FROM fact_links edge
    CROSS JOIN facts peer ON peer.id=edge.fact_b_id
    WHERE edge.fact_a_id=(SELECT id FROM focus) AND peer.guild_id=:guild
    ORDER BY 1 LIMIT :links
), visible(id, neighbour) AS (
    SELECT id, 0 FROM newer
    UNION SELECT id, 0 FROM older
    UNION ALL SELECT id, 1 FROM linked
)
{PAGE_SQL}, visible.neighbour
FROM visible CROSS JOIN facts AS f ON f.id=visible.id
WHERE f.guild_id=:guild
ORDER BY f.id
"""


async def fact_history(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    fact_id: int,
    breadth: int,
    links: int,
    predecessors: int,
) -> tuple[list[FactPageItem], list[FactPageItem]]:
    """Read the focus, its history and its direct links in one statement.

    Notes
    -----
    A moderator can retire or erase a fact between awaited reads. Use
    a single SQLite snapshot. For a history bound H, link bound L and
    predecessor bound P, visit at most O(H² + L + (H + L)P) indexed
    neighbours. Only O(H + L) display rows reach the event loop.
    """
    if min(breadth, links, predecessors) < 1:
        raise ValueError("Display bounds must be positive")
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(
            _DETAIL,
            {
                "guild": guild_id,
                "root": fact_id,
                "breadth": breadth,
                "width": breadth + 1,
                "links": links,
                "predecessors": predecessors,
            },
        )
    history: list[FactPageItem] = []
    linked: list[FactPageItem] = []
    for row in rows:
        (linked if row[-1] else history).append(FactPageItem.from_row(row))
    return history, linked
