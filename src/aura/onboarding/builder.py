"""Select current rules, status changes and general facts for a new member."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Sequence
from datetime import date
from typing import Final

import aiosqlite
from pydantic import BaseModel, PrivateAttr

from aura.care.dates import current_for_welcome
from aura.db.connection import utc_now
from aura.db.models import Fact
from aura.db.pending_facts import FactCategory
from aura.db.summary_facts import summary_fact, unchanged_locked, welcome_facts
from aura.display_safety import strip_invisible
from aura.fact_time import fact_written_at

_NO_JOINERS: Final = str.maketrans("", "", "\u200c\u200d")


class OnboardingContent(BaseModel):
    """Visible facts and the total before the configured cap.

    Notes
    -----
    A live wave keeps only its selected rows for a final equality check.
    That evidence is neither serialized nor retained after the last join.
    """

    guild_id: int
    rules: list[Fact]
    status_changes: list[Fact]
    other: list[Fact]
    total_eligible: int
    _selected: tuple[sqlite3.Row, ...] = PrivateAttr(default=())

    @property
    def shown_count(self) -> int:
        """Count selected facts across sections."""
        return len(self.rules) + len(self.status_changes) + len(self.other)

    @property
    def omitted_count(self) -> int:
        """Count eligible facts outside the selection."""
        return max(0, self.total_eligible - self.shown_count)

    @property
    def is_empty(self) -> bool:
        """Only actual facts justify a welcome."""
        return not self.shown_count

    async def current_locked(self, conn: aiosqlite.Connection) -> bool:
        """Revalidate all sources under the delivery claim's transaction."""
        return await unchanged_locked(conn, self.guild_id, self._selected)


def _select(
    rows: Sequence[sqlite3.Row], guild_id: int, limit: int, today: date
) -> OnboardingContent:
    """Keep the newest facts per bucket before spending the global limit.

    Notes
    -----
    Linear scan outside the event loop, with at most three bounded buckets.
    A one-off event expires after its day. The review queue's extra grace
    day gives moderators time to decide and does not extend an event.
    """
    rules: list[sqlite3.Row] = []
    changes: list[sqlite3.Row] = []
    other: list[sqlite3.Row] = []
    priority = {FactCategory.RULE: rules, FactCategory.STATUS_CHANGE: changes}
    count = 0
    for row in rows:
        category = row[9]
        if category == FactCategory.MILESTONE:
            continue
        text = row[4]
        visible = text if text.isprintable() else strip_invisible(text).translate(_NO_JOINERS)
        if not visible.strip():
            continue
        if not current_for_welcome(
            text, written_at=fact_written_at(summary_fact(row)), today=today
        ):
            continue
        count += 1
        bucket = priority.get(category, other)
        if len(bucket) < limit:
            bucket.append(row)
    changes = changes[: limit - len(rules)]
    other = other[: limit - len(rules) - len(changes)]
    content = OnboardingContent(
        guild_id=guild_id,
        rules=[summary_fact(row) for row in rules],
        status_changes=[summary_fact(row) for row in changes],
        other=[summary_fact(row) for row in other],
        total_eligible=count,
    )
    content._selected = tuple(rules + changes + other)
    return content


async def build_onboarding_content(
    conn: aiosqlite.Connection, *, guild_id: int, limit: int, today: date | None = None
) -> OnboardingContent:
    """Load one vector-free snapshot for a guild's concurrent arrivals.

    Notes
    -----
    SQL orders by confirmation time and ID. Visibility is rechecked at
    handoff because a moderator may act while a previous send is in flight.
    """
    if limit < 0:
        raise ValueError(f"limit must not be negative, got {limit}")
    rows = await welcome_facts(conn, guild_id)
    return await asyncio.to_thread(_select, rows, guild_id, limit, today or utc_now().date())
