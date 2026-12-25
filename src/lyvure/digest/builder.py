"""Summarize net changes since the last consumed window without a model call."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

import aiosqlite
from pydantic import BaseModel

from lyvure.db.connection import utc_iso
from lyvure.db.digest_source import DigestSnapshot, digest_snapshot
from lyvure.db.models import Fact, FactStatus
from lyvure.db.summary_facts import summary_fact
from lyvure.display_safety import PREVIOUS_ITEM_MAX_CHARS, has_summary_text

logger = logging.getLogger(__name__)


class DigestChange(BaseModel):
    """One "this used to be true, now this is" pair, collapsed from a chain.

    `previous` is the state the reader could have known before the window;
    `current` is where that chain now ends. `collapsed_steps` counts the
    intermediate supersessions that happened in between and are deliberately not
    listed -- shown as a small note rather than hidden entirely, so a digest
    never implies a single tidy edit where there was a run of corrections.
    """

    previous: Fact
    current: Fact
    changed_at: datetime
    collapsed_steps: int


class DigestContent(BaseModel):
    """Everything one digest has to say about one window, before any formatting.

    Pure data with no Discord types in it, so the whole question of "is this
    digest right" is answerable without a gateway, an embed or a locale -- which
    is what lets the interesting cases (chains, milestones, an empty window) be
    tested as units, per CLAUDE.md's testing rule.

    Milestones are held apart from `new_facts` rather than flagged inside it:
    they are rendered as their own highlighted section, and a fact belongs to
    exactly one of the two.
    """

    guild_id: int
    covered_from: datetime
    covered_until: datetime
    new_facts: list[Fact]
    milestones: list[Fact]
    changes: list[DigestChange]
    # Stufe 6h: knowledge checks waiting in /lyvure-pending, counted when the
    # digest is built (a stored number, never a fact and never a model call).
    # Not content: a digest with only this is still empty.
    care_open: int = 0

    @property
    def is_empty(self) -> bool:
        """Report whether this window produced nothing worth posting.

        Returns
        -------
        bool
            True only when all three sections are empty.

        Notes
        -----
        The digest's one silence rule, and the reason it is a property here
        rather than a check at the call site: an empty digest must be skipped
        rather than posted (CLAUDE.md's "deliberately conservative" stance --
        no unprompted interruption without content), and that decision should
        read off the content itself instead of being re-derived from three
        separate length checks wherever it is needed.
        """
        return not (self.new_facts or self.milestones or self.changes)

    @property
    def total_items(self) -> int:
        """Return how many individual entries this digest would render.

        Returns
        -------
        int
            New facts plus milestones plus changes.
        """
        return len(self.new_facts) + len(self.milestones) + len(self.changes)


async def build_digest(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    since: str,
    until: str,
    include_care_count: bool = False,
) -> DigestContent:
    """Build the same half-open window for delivery, inspection or preview."""
    _, content = await prepare_digest(
        conn, guild_id=guild_id, since=since, until=until, include_care_count=include_care_count
    )
    return content


async def prepare_digest(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    since: str,
    until: str,
    include_care_count: bool = False,
) -> tuple[DigestSnapshot, DigestContent]:
    """Keep the original inputs until delivery can validate them."""
    snapshot = await digest_snapshot(
        conn, guild_id=guild_id, since=since, until=until, include_care_count=include_care_count
    )
    return snapshot, await asyncio.to_thread(summarize, snapshot)


def summarize(snapshot: DigestSnapshot) -> DigestContent:
    """Collapse all paths to active heads with linear work after the SQL read.

    Notes
    -----
    A member could only have seen a predecessor that existed at the start.
    Retirements without an active terminal fact have no safe replacement to
    announce. Memoizing suffixes bounds work even for converging chains.
    """
    new: list[Fact] = []
    milestones: list[Fact] = []
    known: dict[int, Fact] = {}
    retired: list[Fact] = []
    targets: set[int] = set()
    for row in snapshot.rows:
        fact = summary_fact(row)
        if fact.status is FactStatus.ACTIVE and not has_summary_text(fact.content):
            continue
        known[fact.id] = fact
        if fact.status is FactStatus.SUPERSEDED:
            retired.append(fact)
            if fact.superseded_by_id is not None:
                targets.add(fact.superseded_by_id)
        elif row[7] > snapshot.since:
            (milestones if row[9] else new).append(fact)

    changes: list[DigestChange] = []
    resolved: dict[int, tuple[Fact, int] | None] = {}
    for root in retired:
        if root.id in targets or utc_iso(root.created_at) > snapshot.since:
            continue
        # A hidden intermediate can still lead to a readable replacement.
        if not has_summary_text(root.content, PREVIOUS_ITEM_MAX_CHARS):
            continue
        result = _active_head(root, known, resolved)
        if result is None:
            continue
        head, steps = result
        assert root.superseded_at is not None
        changes.append(
            DigestChange(
                previous=root,
                current=head,
                changed_at=root.superseded_at,
                collapsed_steps=steps - 1,
            )
        )

    return DigestContent(
        guild_id=snapshot.guild_id,
        covered_from=datetime.fromisoformat(snapshot.since),
        covered_until=datetime.fromisoformat(snapshot.until),
        new_facts=new,
        milestones=milestones,
        changes=changes,
        care_open=snapshot.care_open or 0,
    )


def _active_head(
    root: Fact, known: dict[int, Fact], resolved: dict[int, tuple[Fact, int] | None]
) -> tuple[Fact, int] | None:
    """Resolve one root iteratively, memoizing broken paths as well as good ones."""
    path: list[int] = []
    current = root
    result: tuple[Fact, int] | None = None
    while current.id not in resolved:
        if current.status is FactStatus.ACTIVE:
            result = (current, 0)
            break
        path.append(current.id)
        # A temporary negative entry also makes a cycle terminate immediately.
        resolved[current.id] = None
        if current.superseded_by_id is None:
            logger.info("Digest change without a successor omitted")
            break
        successor = known.get(current.superseded_by_id)
        if successor is None:
            logger.warning("Digest successor not readable in this guild and window")
            break
        current = successor
    else:
        result = resolved[current.id]
        if result is None and current.id in path:
            logger.error("Digest chain loops back to a retired fact")
    if result is not None:
        head, steps = result
        for fact_id in reversed(path):
            steps += 1
            resolved[fact_id] = (head, steps)
    return resolved[root.id]
