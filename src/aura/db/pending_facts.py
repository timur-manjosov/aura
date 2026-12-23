"""Phase 3a-2's staging area: fact candidates the distillation model wrote, before
any human has confirmed them.

NOT part of the knowledge model, and structured so that stays obviously true --
the same standing this module's Phase 2 siblings have. A sentence a model
proposed is not one of CLAUDE.md's four components; it becomes one only when a
moderator says so, at which point it is written into `facts` through the
ordinary insert path and this table keeps only a pointer to what it became.

**Why a separate table rather than a third `facts.status` value** is argued at
length in schema.sql, above the `pending_facts` definition, because the choice
is a schema decision before it is a code one. The short version: every read
path over `facts` filters on status = 'active' and nothing else, so a
'pending' status would turn each of them into a place where one forgotten
predicate leaks an unconfirmed, machine-written sentence into a cited public
answer. A separate table cannot be read by accident.

**The confirmation race is the interesting part of this module.** Two
moderators pressing Confirm on the same candidate at the same moment -- or one
confirming while another discards -- must produce exactly one outcome and at
most one fact. That is enforced the same way supersession is
(aura.db.repository): a guarded `UPDATE ... WHERE status = 'pending'` whose
rowcount decides whether the caller won, inside the same transaction as the
fact insert, so a loser's insert is rolled back rather than left behind as a
duplicate active fact.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from itertools import batched
from typing import Any, Final

import aiosqlite
from pydantic import BaseModel

from aura.db.connection import connection_lock, utc_now_iso, write_transaction
from aura.db.models import Fact
from aura.db.repository import (
    RepositoryError,
    decision_time_locked,
    insert_fact_within_transaction,
    retire_fact_within_transaction,
)
from aura.db.source_guard import queued_locked, withheld_sources
from aura.db.summary_facts import PAGE_SQL, FactPageItem

_PENDING_COLUMNS = (
    "id, guild_id, channel_id, message_id, content, embedding, category, status, "
    "similar_fact_id, similar_fact_score, relationship, relationship_reasoning, "
    "confirmed_fact_id, created_at, resolved_at, resolved_by_id"
)

# Phase 3a-3's two additive columns, named here so the migration below and the
# CREATE TABLE in schema.sql cannot drift apart silently.
_RELATIONSHIP_COLUMN = "relationship"
_RELATIONSHIP_REASONING_COLUMN = "relationship_reasoning"


class FactCategory(StrEnum):
    """What kind of thing a distilled candidate asserts, as judged by the model.

    The closed vocabulary the distillation prompt is given (see
    aura.extraction.distiller) and the CHECK constraint on `pending_facts`
    enforces, defined here rather than in the extraction package for the same
    reason GateVerdict lives in aura.db.proactive_signals rather than in
    aura.proactive: the layer that persists a value owns its closed set, and
    the layer that produces it imports that.

    MILESTONE is the newest and the one that needs a definition rather than
    just a name: an achievement or threshold the server actually reached, and
    only when the message carries a concrete, checkable component -- a number,
    a named participant, a specific event. "We just passed 500 members" is a
    milestone; "congrats!!" beside it is not a fact at all and must not be
    extracted. reports/phase-3a-1b.txt Section 3 found that distinction to be
    the largest single source of label disagreement in the calibration corpus,
    and identified it as one embedding geometry cannot make -- which is why it
    is made here, in a prompt read by a model, instead of by a threshold.
    """

    ANNOUNCEMENT = "announcement"
    RULE = "rule"
    DECISION = "decision"
    EVENT = "event"
    STATUS_CHANGE = "status_change"
    MILESTONE = "milestone"


class SupersessionRelationship(StrEnum):
    """What a dedup hit between a candidate and an existing active fact MEANS.

    The closed vocabulary of Phase 3a-3's judgment call (see
    aura.extraction.supersession), living here beside FactCategory for the same
    reason that one does: the layer that persists a value owns its closed set,
    and the layer that produces it imports that.

    Every value is a PROPOSAL shown to a moderator, and none of them causes
    anything to happen on its own -- SUPERSESSION in particular does not
    supersede. A fact is retired only by a moderator's press -- /aura-supersede,
    "Confirm and replace" in /aura-pending, or a knowledge-care decision
    (Stufe 6h) -- and that stays true no matter what this field says.

      SUPERSESSION   the candidate is a genuine, later successor on the same
                     specific detail, and the moderator may want to retire the
                     predecessor after confirming it.
      COMPLEMENTARY  both facts are true at once about the same subject; no
                     replacement is called for, whether the candidate refines
                     the predecessor or simply states something else about it.
      CONTRADICTION  the two cannot both hold, and nothing in either wording
                     says which is current. The one value that must never be
                     resolved automatically -- it exists to escalate, and the
                     bake-off that chose the model for this call chose it
                     precisely on its willingness to answer this instead of
                     guessing (reports/supersession-model-bakeoff.txt).
      INDEPENDENT    the embedding hit was a false positive: similar wording,
                     different subject. Nothing should happen to either fact.
    """

    SUPERSESSION = "supersession"
    COMPLEMENTARY = "complementary"
    CONTRADICTION = "contradiction"
    INDEPENDENT = "independent"


class PendingFactStatus(StrEnum):
    """Where a candidate stands in review.

    Resolved candidates are kept rather than deleted, the same way a superseded
    fact is kept: "the model proposed this and a moderator rejected it" is the
    only evidence a later phase has about whether extraction earns its cost,
    and it is unrecoverable once thrown away.
    """

    PENDING = "pending"
    CONFIRMED = "confirmed"
    DISCARDED = "discarded"


class PendingFact(BaseModel):
    """One staged candidate, as read back from the database.

    Carries the distilled sentence rather than the source message: the source
    is referenced by guild/channel/message ID, which resolves to a Discord
    permalink exactly as a real Fact's origin does, so raw text is never
    duplicated into a durable row.

    similar_fact_id/similar_fact_score are the advisory dedup hint (see
    aura.extraction.pipeline) and decide nothing on their own.
    relationship/relationship_reasoning are Phase 3a-3's judgment of what that
    hit means, and decide nothing either -- both are shown to the reviewing
    moderator, and both are None whenever the judgment never ran (no dedup hit,
    the daily cap refused the call, or the call failed).
    confirmed_fact_id is the real fact a confirmation produced, so the trail
    from an automatically created fact back to the candidate and the message
    behind it stays walkable.
    """

    id: int
    guild_id: int
    channel_id: int
    message_id: int
    content: str
    embedding: bytes
    category: FactCategory
    status: PendingFactStatus
    similar_fact_id: int | None = None
    similar_fact_score: float | None = None
    relationship: SupersessionRelationship | None = None
    relationship_reasoning: str | None = None
    confirmed_fact_id: int | None = None
    created_at: datetime
    resolved_at: datetime | None = None
    resolved_by_id: int | None = None

    @property
    def replacement_target(self) -> int | None:
        """Return the suggested predecessor eligible for moderator replacement."""
        if self.relationship in (
            None,
            SupersessionRelationship.SUPERSESSION,
            SupersessionRelationship.CONTRADICTION,
        ):
            return self.similar_fact_id
        return None


class ReplacementChangedError(RepositoryError):
    """The reviewed predecessor or its eligibility changed. The claim rolled back."""


class PendingFactNotFoundError(RepositoryError):
    """Raised when a candidate ID does not exist in the given guild.

    Guild-scoped like every other read in this project, so a moderator in one
    server can neither resolve nor learn anything about another server's
    candidate by guessing a numeric ID.
    """


class PendingFactAlreadyResolvedError(RepositoryError):
    """Raised when a candidate was confirmed or discarded by someone else first.

    Covers "already confirmed" and "already discarded" identically and on
    purpose: from the loser's point of view both mean the same thing -- this
    candidate's outcome was decided by another call, nothing this call did was
    written, and re-deciding it is exactly what must not happen.
    """


def _row_to_pending_fact(row: sqlite3.Row | tuple[Any, ...]) -> PendingFact:
    return PendingFact(
        id=row[0],
        guild_id=row[1],
        channel_id=row[2],
        message_id=row[3],
        content=row[4],
        embedding=row[5],
        category=FactCategory(row[6]),
        status=PendingFactStatus(row[7]),
        similar_fact_id=row[8],
        similar_fact_score=row[9],
        relationship=None if row[10] is None else SupersessionRelationship(row[10]),
        relationship_reasoning=row[11],
        confirmed_fact_id=row[12],
        created_at=row[13],
        resolved_at=row[14],
        resolved_by_id=row[15],
    )


async def verify_pending_facts_schema(conn: aiosqlite.Connection) -> None:
    """Add Phase 3a-3's judgment columns to a pending_facts table that predates them.

    Parameters
    ----------
    conn
        Open database connection.

    Returns
    -------
    None

    Notes
    -----
    Idempotent: the columns are added only when absent, so this is safe on every
    startup and on a fresh database alike.
    Called once at startup, after init_schema, for the same reason
    verify_signal_schema is: `CREATE TABLE IF NOT EXISTS` cannot reshape a table
    that already exists, so a database created by Phase 3a-2 would keep its
    older shape and every staged candidate would fail at write time -- one
    logged exception per batch, forever, with the bot otherwise looking healthy.

    Purely additive and therefore migrated in place rather than refused: no
    existing column's meaning changes, both new columns are NULL for every
    pre-existing row, and NULL is already the ordinary "never judged" state, so
    old candidates simply keep rendering with Phase 3a-2's plain similarity
    hint. Nothing an operator has to decide, so nothing to stop the boot for.

    Idempotent: a table already at the current shape adds nothing, and a
    partially migrated one (a crash between the two ALTERs) is completed in one
    pass. A database with no such table at all passes untouched.
    """
    async with conn.execute("PRAGMA table_info(pending_facts)") as cursor:
        columns = {row[1] for row in await cursor.fetchall()}

    if not columns:
        return

    async with connection_lock(conn):
        migrated = False
        if _RELATIONSHIP_COLUMN not in columns:
            values = ", ".join(
                f"'{relationship.value}'" for relationship in SupersessionRelationship
            )
            await conn.execute(
                f"ALTER TABLE pending_facts ADD COLUMN {_RELATIONSHIP_COLUMN} TEXT "
                f"CHECK ({_RELATIONSHIP_COLUMN} IN ({values}))"
            )
            migrated = True
        if _RELATIONSHIP_REASONING_COLUMN not in columns:
            await conn.execute(
                f"ALTER TABLE pending_facts ADD COLUMN {_RELATIONSHIP_REASONING_COLUMN} TEXT"
            )
            migrated = True
        if migrated:
            await conn.commit()


async def stage_pending_fact(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    message_id: int,
    content: str,
    embedding: bytes,
    category: FactCategory,
    similar_fact_id: int | None = None,
    similar_fact_score: float | None = None,
    source_author_id: int | None = None,
) -> PendingFact | None:
    """Stage one distilled candidate for review.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id, channel_id, message_id
        The source message. Its reference and distilled content form the idempotency key.
    content
        The distilled sentence.
    embedding
        `content`'s vector.
    category
        What kind of thing the candidate asserts, as judged by the model.
    similar_fact_id
        The existing active fact this most resembles, or None if none cleared
        the dedup threshold.
    similar_fact_score
        That fact's similarity, or None when `similar_fact_id` is None.
    source_author_id
        The source message's author (P7a); carried onto the fact if the
        candidate is confirmed.

    Returns
    -------
    PendingFact or None
        The staged row, or None for a duplicate or withdrawn source.

    Raises
    ------
    IntegrityError
        The database rejects a missing explicit predecessor on a new row.

    Notes
    -----
    Only a repeated (channel_id, message_id, content) is a harmless conflict.
    An interrupted batch can revisit the same messages. Keep the driver's
    foreign key, CHECK and NOT NULL errors visible to callers.
    """
    staged = await stage_batch(
        conn,
        guild_id=guild_id,
        channel_id=channel_id,
        authors={message_id: source_author_id},
        drafts=[
            Draft(message_id, content, embedding, category, similar_fact_id, similar_fact_score)
        ],
        require_queued=False,
        require_existing_hints=True,
    )
    return staged[0] if staged else None


# Eight fields per candidate, plus fixed parameters, below SQLite's
# historical 999-variable ceiling even for large backfill pages.
_DRAFT_CHUNK: Final = 100


@dataclass(frozen=True, slots=True)
class Draft:
    """One proposal. The batch supplies the full set of contributing authors."""

    message_id: int
    content: str = field(repr=False)
    embedding: bytes = field(repr=False)
    category: FactCategory
    similar_fact_id: int | None
    similar_fact_score: float | None


async def stage_batch(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    authors: Mapping[int, int | None],
    drafts: Sequence[Draft],
    require_queued: bool,
    require_existing_hints: bool = False,
) -> list[PendingFact] | None:
    """Commit a complete batch against its original context, or return None.

    Notes
    -----
    A live batch can lose a contributing message during embedding, even
    one that was not selected as the primary source. Check all references
    and the journal under the destination write lock. History imports have
    no queue rows. A computed match can disappear while the batch is
    in flight. Drop its hint and score together. An explicit reference
    must pass the foreign key check. Only active local facts can be linked.
    Use bounded inserts, one transaction and no provider I/O under lock.
    Only newly inserted rows qualify for subsequent judgement.
    """
    if any(item.message_id not in authors for item in drafts):
        raise ValueError("Missing candidate source")
    if not drafts:
        return []
    created_at = utc_now_iso()
    staged: list[PendingFact] = []
    async with write_transaction(conn, immediate=True):
        if await withheld_sources(conn, guild_id, list(authors.items())):
            return None
        if require_queued and not await queued_locked(conn, guild_id, channel_id, authors):
            return None
        for chunk in batched(drafts, _DRAFT_CHUNK):
            values = ",".join("(?,?,?,?,?,?,?,?)" for _ in chunk)
            params: list[object] = []
            for i, item in enumerate(chunk):
                params.extend(
                    (
                        i,
                        item.message_id,
                        item.content,
                        item.embedding,
                        item.category,
                        item.similar_fact_id,
                        item.similar_fact_score,
                        authors[item.message_id],
                    )
                )
            rows = await conn.execute_fetchall(
                f"""
                WITH proposals(seq,msg,body,vector,kind,hint,score,author) AS (VALUES {values}),
                resolved AS (
                    SELECT p.*, CASE
                        WHEN f.guild_id=? AND f.status='active' THEN f.id
                        WHEN ? AND f.id IS NULL THEN p.hint
                    END AS predecessor
                    FROM proposals p LEFT JOIN facts f ON f.id=p.hint
                )
                INSERT INTO pending_facts
                    (guild_id,channel_id,message_id,content,embedding,category,status,
                     similar_fact_id,similar_fact_score,created_at,source_author_id)
                SELECT ?,?,p.msg,p.body,p.vector,p.kind,'pending',
                       p.predecessor,CASE WHEN p.predecessor IS NOT NULL THEN p.score END,?,p.author
                FROM resolved p WHERE TRUE ORDER BY p.seq
                ON CONFLICT(channel_id,message_id,content) DO NOTHING
                RETURNING {_PENDING_COLUMNS}
                """,
                (*params, guild_id, require_existing_hints, guild_id, channel_id, created_at),
            )
            # RETURNING does not guarantee order. Row IDs follow the source order.
            staged.extend(_row_to_pending_fact(row) for row in sorted(rows, key=lambda r: r[0]))
    return staged


async def hint_current(
    conn: aiosqlite.Connection, candidate: PendingFact, predecessor: Fact
) -> bool:
    """Check both ends of a pending hint immediately before external handoff."""
    async with connection_lock(conn):
        return bool(
            await conn.execute_fetchall(
                """
            SELECT 1 FROM pending_facts p JOIN facts f
              ON f.id=p.similar_fact_id AND f.guild_id=p.guild_id
            WHERE p.guild_id=? AND p.id=? AND p.status='pending' AND p.content=?
              AND f.id=? AND f.content=? AND f.status='active'
            """,
                (
                    candidate.guild_id,
                    candidate.id,
                    candidate.content,
                    predecessor.id,
                    predecessor.content,
                ),
            )
        )


async def record_relationship_judgement(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    pending_id: int,
    relationship: SupersessionRelationship,
    reasoning: str,
) -> bool:
    """Attach a supersession judgment to a staged candidate.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild the candidate must belong to.
    pending_id
        The candidate to annotate.
    relationship
        What the dedup hit means.
    reasoning
        The model's one-sentence explanation, shown to the reviewing moderator.

    Returns
    -------
    bool
        Whether the judgment was written. False when the candidate is missing
        from this guild or has already been resolved.

    Notes
    -----
    Deliberately a separate write from stage_pending_fact rather than two more
    arguments to it, because the judgment is paid for and staging is not: the
    candidate must land in the review queue whether or not the judgment call
    happens, succeeds, or is refused by the daily cap. Splitting them is what
    makes "the judgment failed" degrade into "the candidate carries Phase
    3a-2's plain hint" instead of into a lost candidate.

    Guarded on TWO conditions, both structural rather than defensive:

    * `status = 'pending'`. A candidate a moderator already confirmed or
      discarded must not be annotated afterwards with a judgment they never
      saw -- the stored row would then claim they decided with information in
      front of them that arrived later.
    * `similar_fact_id IS NOT NULL`. This judgment only exists to explain a
      dedup hit, and a candidate with no hit has nothing for it to explain. The
      call site is what keeps the paid call rare (see aura.extraction.pipeline);
      this makes the same invariant true of the DATA regardless of what any
      future call site does.

    Returns False for either refusal rather than raising: both are ordinary
    races, not errors, and the caller has nothing to undo -- the money was
    already spent before this write.
    """
    async with write_transaction(conn):
        cursor = await conn.execute(
            """
            UPDATE pending_facts
            SET relationship = ?, relationship_reasoning = ?
            WHERE id = ? AND guild_id = ? AND status = ? AND similar_fact_id IS NOT NULL
            """,
            (relationship, reasoning, pending_id, guild_id, PendingFactStatus.PENDING),
        )
    return cursor.rowcount == 1


# Reuse the canonical decoder without loading candidate or neighbour vectors.
_REVIEW_FIELDS: Final = _PENDING_COLUMNS.replace("embedding", "X''")
_REVIEW_WIDTH: Final = len(_REVIEW_FIELDS.split(","))
_REVIEW_PAGE: Final = f"""
{PAGE_SQL}, totals.waiting, candidate.*
FROM (
    SELECT COUNT(*) AS waiting FROM pending_facts
    WHERE guild_id=:guild AND status='pending'
) totals
LEFT JOIN (
    SELECT {_REVIEW_FIELDS} FROM pending_facts
    WHERE guild_id=:guild AND status='pending' AND id>:cursor
    ORDER BY id LIMIT :limit
) candidate ON TRUE
LEFT JOIN facts f ON f.id=candidate.similar_fact_id AND f.guild_id=:guild
ORDER BY candidate.id
"""


async def review_page(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    after_id: int | None,
    limit: int,
    predecessor_limit: int,
) -> tuple[int, list[tuple[PendingFact, FactPageItem | None]]]:
    """Read the review queue, neighbour summaries and total in a single snapshot.

    Notes
    -----
    Count the whole queue once, even when the cursor is beyond its last
    item. Only the requested page reaches Python. These display rows have
    empty vectors. Confirmation always re-reads the live candidate by ID.
    """
    if limit < 1 or predecessor_limit < 1:
        raise ValueError("Both display bounds must be positive")
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(
            _REVIEW_PAGE,
            {
                "guild": guild_id,
                "limit": limit,
                "cursor": after_id or 0,
                "predecessors": predecessor_limit,
            },
        )
    items: list[tuple[PendingFact, FactPageItem | None]] = []
    waiting = 0
    for row in rows:
        waiting = int(row[-_REVIEW_WIDTH - 1])
        if row[-_REVIEW_WIDTH] is not None:
            candidate = _row_to_pending_fact(row[-_REVIEW_WIDTH:])
            neighbour = FactPageItem.from_row(row) if row[0] is not None else None
            items.append((candidate, neighbour))
    return waiting, items


async def get_pending_facts(
    conn: aiosqlite.Connection, *, guild_id: int, limit: int, after_id: int | None = None
) -> list[PendingFact]:
    """Return a guild's unresolved candidates, oldest first.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.
    limit
        Maximum rows. Must not be negative -- SQLite reads LIMIT -1 as "no
        limit".
    after_id
        Only candidates with a larger ID -- the last ID of the previous page,
        for the web dashboard's keyset pagination -- or None (the default) for
        the oldest.

    Returns
    -------
    list[PendingFact]
        Up to `limit` unresolved candidates, oldest first: this is a work queue,
        so the oldest is the one that has waited longest.

    Raises
    ------
    ValueError
        If `limit` is negative.

    Notes
    -----
    Oldest first, unlike the newest-first diagnostic views elsewhere: this is a
    work queue, and the correct order to review a queue in is the order it
    arrived, so nothing sits at the bottom forever while newer candidates keep
    landing on top of it.

    Rejects a negative limit rather than passing it to SQL, where LIMIT -1
    means no limit at all -- the same trap get_recent_signals documents.
    """
    if limit < 0:
        raise ValueError(f"limit must not be negative, got {limit}")

    async with connection_lock(conn):
        async with conn.execute(
            f"""
            SELECT {_PENDING_COLUMNS} FROM pending_facts
            WHERE guild_id = ? AND status = ? AND id > ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (guild_id, PendingFactStatus.PENDING, 0 if after_id is None else after_id, limit),
        ) as cursor:
            rows = await cursor.fetchall()
    return [_row_to_pending_fact(row) for row in rows]


async def count_pending_facts(conn: aiosqlite.Connection, *, guild_id: int) -> int:
    """Return how many candidates are still awaiting review in a guild.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to count.

    Returns
    -------
    int
        Unresolved candidates; 0 if there are none.
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT COUNT(*) FROM pending_facts WHERE guild_id = ? AND status = ?",
            (guild_id, PendingFactStatus.PENDING),
        ) as cursor:
            row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def count_pending_facts_by_status(
    conn: aiosqlite.Connection, *, guild_id: int
) -> dict[PendingFactStatus, int]:
    """Count a guild's candidates by review status.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to count.

    Returns
    -------
    dict[PendingFactStatus, int]
        One entry per status, zero included.
    """
    counts = dict.fromkeys(PendingFactStatus, 0)
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT status, COUNT(*) FROM pending_facts WHERE guild_id = ? GROUP BY status",
            (guild_id,),
        ) as cursor:
            rows = await cursor.fetchall()
    for status, count in rows:
        counts[PendingFactStatus(status)] = int(count)
    return counts


async def get_pending_fact(
    conn: aiosqlite.Connection, *, guild_id: int, pending_id: int
) -> PendingFact | None:
    """Return one candidate by ID within a guild.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild the candidate must belong to.
    pending_id
        The candidate to fetch.

    Returns
    -------
    PendingFact or None
        The candidate whatever its status; None if this guild has no candidate
        with that ID.

    Notes
    -----
    Guild-scoped, not just ID-scoped, for the same isolation reason
    get_fact_by_id is.
    """
    async with connection_lock(conn):
        async with conn.execute(
            f"SELECT {_PENDING_COLUMNS} FROM pending_facts WHERE id = ? AND guild_id = ?",
            (pending_id, guild_id),
        ) as cursor:
            row = await cursor.fetchone()
    return None if row is None else _row_to_pending_fact(row)


async def get_milestone_fact_ids(conn: aiosqlite.Connection, *, guild_id: int) -> set[int]:
    """Return the IDs of a guild's facts that came from a MILESTONE candidate.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.

    Returns
    -------
    set[int]
        Fact IDs, for the digest's milestone section. Empty if the guild has
        none.

    Notes
    -----
    The periodic digest's only use of this table, and the first place the
    milestone category is read by anything other than the review embed it was
    written for -- reports/phase-3a-2.txt designed that category explicitly with
    a later digest in mind, and this is that later.

    **Why the category has to be looked up here at all, rather than read off the
    fact.** `facts` has no category column, by the same argument schema.sql makes
    for keeping candidates in their own table: a category is the extraction
    model's judgement about a sentence, not one of CLAUDE.md's four
    knowledge-model components, so it stays on the candidate and the confirmed
    fact keeps only a pointer back to it. The consequence, stated plainly
    because it is a real limitation rather than an oversight: a fact a moderator
    typed in by hand through "Add as Aura Fact" was never categorised by
    anything, so it can never appear in a digest's milestone section, however
    milestone-like its wording. Only automatically extracted, moderator-
    confirmed facts can.

    Returns every milestone-derived fact ID for the guild rather than taking a
    window or a set of IDs to filter by. The set is small -- milestones are the
    rarest category, and a guild's whole history of them is a handful of
    integers -- and one unfiltered read that the caller intersects in Python is
    both cheaper and simpler than passing a window down into a table whose rows
    are timestamped by when the candidate was staged rather than by when the
    fact was created.
    """
    async with connection_lock(conn):
        async with conn.execute(
            """
            SELECT confirmed_fact_id FROM pending_facts
            WHERE guild_id = ? AND category = ? AND status = ? AND confirmed_fact_id IS NOT NULL
            """,
            (guild_id, FactCategory.MILESTONE, PendingFactStatus.CONFIRMED),
        ) as cursor:
            rows = await cursor.fetchall()
    return {int(row[0]) for row in rows}


async def get_confirmed_fact_categories(
    conn: aiosqlite.Connection, *, guild_id: int
) -> dict[int, FactCategory]:
    """Map each of a guild's confirmed facts to the category it was extracted as.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.

    Returns
    -------
    dict[int, FactCategory]
        Keyed by fact ID. A fact created by hand rather than by extraction has
        no category and is simply absent.

    Notes
    -----
    A generalisation of get_milestone_fact_ids to the full FactCategory
    vocabulary, added for onboarding's category-priority ordering (rules and
    status changes first, milestones excluded entirely -- see
    aura.onboarding.builder) rather than folded into that function, to avoid
    touching the digest's already-shipped read path for an unrelated feature.

    The same limitation applies here as there, restated because it matters
    just as much for a caller reading a full category map as for one reading
    only the milestone slice: a fact a moderator typed in by hand through "Add
    as Aura Fact" was never categorised by anything, so it is simply absent
    from the returned mapping. Callers must treat a missing key as
    "uncategorised", not as an error or as evidence the fact does not exist.

    Returns every confirmed fact's category for the guild rather than taking a
    window or a set of IDs to filter by, for the same reasoning
    get_milestone_fact_ids gives: the data volume this project targets makes
    one unfiltered read cheaper and simpler than passing a window into a table
    timestamped by when the candidate was staged rather than by when the fact
    was created.
    """
    async with connection_lock(conn):
        async with conn.execute(
            """
            SELECT confirmed_fact_id, category FROM pending_facts
            WHERE guild_id = ? AND status = ? AND confirmed_fact_id IS NOT NULL
            """,
            (guild_id, PendingFactStatus.CONFIRMED),
        ) as cursor:
            rows = await cursor.fetchall()
    return {int(row[0]): FactCategory(row[1]) for row in rows}


async def confirm_pending_fact(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    pending_id: int,
    resolved_by_id: int,
    replace_fact_id: int | None = None,
) -> Fact:
    """Turn one staged candidate into a real active fact, atomically.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild the candidate must belong to.
    pending_id
        The candidate to confirm.
    resolved_by_id
        The moderator confirming it.
    replace_fact_id
        Optional predecessor shown to the moderator. It must still be eligible
        and active in this guild at the moment of retirement.

    Returns
    -------
    Fact
        The newly created active fact.

    Raises
    ------
    PendingFactNotFoundError
        If this guild has no candidate with that ID.
    ReplacementChangedError
        If replacement is stale. No fact is created and the candidate stays pending.
    PendingFactAlreadyResolvedError
        If someone else confirmed or discarded it first. Nothing is written.

    Notes
    -----
    The whole operation -- claiming the candidate, inserting the fact, and
    linking the two -- happens in one transaction under one held lock, and the
    claim comes FIRST. That ordering is what makes the two-moderator race
    deterministic: the guarded `UPDATE ... WHERE status = 'pending'` can only
    succeed once, and a caller whose rowcount is 0 raises before any fact
    exists. A loser therefore cannot leave a duplicate active fact behind, and
    a crash between the insert and the link rolls both back rather than
    stranding a fact whose candidate still reads as unreviewed.

    The fact is written through insert_fact_within_transaction, the same single
    statement /aura-facts' manual entry and supersession use, so an
    automatically extracted fact is in every respect an ordinary fact once
    confirmed -- there is no second kind of row and nothing downstream has to
    know where it came from.

    Raises PendingFactNotFoundError if pending_id doesn't exist in guild_id,
    and PendingFactAlreadyResolvedError if someone else confirmed or discarded
    it first (including a concurrent caller that won this race).
    """
    async with write_transaction(conn, immediate=True):
        now = await decision_time_locked(conn, guild_id)
        claim_cursor = await conn.execute(
            """
            UPDATE pending_facts
            SET status = ?, resolved_at = ?, resolved_by_id = ?
            WHERE id = ? AND guild_id = ? AND status = ?
            """,
            (
                PendingFactStatus.CONFIRMED,
                now,
                resolved_by_id,
                pending_id,
                guild_id,
                PendingFactStatus.PENDING,
            ),
        )
        # The guarded write above also serializes us with other connections.
        async with conn.execute(
            f"SELECT {_PENDING_COLUMNS}, author_looked_up, source_author_id FROM pending_facts "
            "WHERE id = ? AND guild_id = ?",
            (pending_id, guild_id),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            raise PendingFactNotFoundError(
                f"Candidate {pending_id} does not exist in guild {guild_id}."
            )
        if claim_cursor.rowcount != 1:
            raise PendingFactAlreadyResolvedError(
                f"Candidate {pending_id} in guild {guild_id} was already confirmed or "
                "discarded (possibly by a concurrent call); nothing was changed."
            )

        candidate = _row_to_pending_fact(row)
        if replace_fact_id is not None and candidate.replacement_target != replace_fact_id:
            raise ReplacementChangedError("The replacement target changed")

        fact = await insert_fact_within_transaction(
            conn,
            guild_id=candidate.guild_id,
            channel_id=candidate.channel_id,
            message_id=candidate.message_id,
            content=candidate.content,
            embedding=candidate.embedding,
            created_at=now,
            source_author_id=row[-1],
            author_looked_up=bool(row[-2]),
        )
        if replace_fact_id is not None and not await retire_fact_within_transaction(
            conn,
            guild_id=guild_id,
            fact_id=replace_fact_id,
            successor_id=fact.id,
            retired_at=now,
        ):
            raise ReplacementChangedError("The predecessor is no longer active")

        await conn.execute(
            "UPDATE pending_facts SET confirmed_fact_id = ? WHERE id = ?",
            (fact.id, pending_id),
        )

    return fact


async def discard_pending_fact(
    conn: aiosqlite.Connection, *, guild_id: int, pending_id: int, resolved_by_id: int
) -> None:
    """Reject one staged candidate, atomically and without writing any fact.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild the candidate must belong to.
    pending_id
        The candidate to discard.
    resolved_by_id
        The moderator discarding it.

    Returns
    -------
    None

    Raises
    ------
    PendingFactNotFoundError
        If this guild has no candidate with that ID.
    PendingFactAlreadyResolvedError
        If someone else confirmed or discarded it first. Nothing is written.

    Notes
    -----
    The same guarded claim confirm_pending_fact makes, which is what settles
    the mixed race -- one moderator confirming while another discards. Whoever
    reaches the UPDATE first decides the candidate's outcome for good; the
    other raises PendingFactAlreadyResolvedError and writes nothing. The
    outcome depends on which call arrived first and on nothing else, and no
    interleaving produces both a fact and a discard.

    Raises PendingFactNotFoundError if pending_id doesn't exist in guild_id.
    """
    now = utc_now_iso()
    async with write_transaction(conn):
        async with conn.execute(
            "SELECT status FROM pending_facts WHERE id = ? AND guild_id = ?",
            (pending_id, guild_id),
        ) as cursor:
            row = await cursor.fetchone()

        if row is None:
            raise PendingFactNotFoundError(
                f"Candidate {pending_id} does not exist in guild {guild_id}."
            )

        claim_cursor = await conn.execute(
            """
            UPDATE pending_facts
            SET status = ?, resolved_at = ?, resolved_by_id = ?
            WHERE id = ? AND guild_id = ? AND status = ?
            """,
            (
                PendingFactStatus.DISCARDED,
                now,
                resolved_by_id,
                pending_id,
                guild_id,
                PendingFactStatus.PENDING,
            ),
        )
        if claim_cursor.rowcount != 1:
            raise PendingFactAlreadyResolvedError(
                f"Candidate {pending_id} in guild {guild_id} was already confirmed or "
                "discarded (possibly by a concurrent call); nothing was changed."
            )


async def staged_message_ids(
    conn: aiosqlite.Connection, *, channel_id: int, message_ids: list[int]
) -> set[int]:
    """Return which of `message_ids` already have a candidate staged from them.

    Parameters
    ----------
    conn
        Open database connection.
    channel_id
        Channel the messages belong to.
    message_ids
        Candidates to test. An empty list is a no-op.

    Returns
    -------
    set[int]
        The subset already staged, in ANY state -- unresolved, confirmed or
        discarded -- because a discarded candidate is a decision a moderator
        made, and re-staging it would ask them the same question again.

    Notes
    -----
    Read-only, and one query for a whole page rather than one per message.
    Deliberately ignores `status`: a candidate a moderator already CONFIRMED or
    DISCARDED is exactly the case this must catch, since re-staging it would put
    a decision they already made back in front of them as new work.

    Its only caller is backfill (see aura.backfill.worker), where it is the
    second of two checks that keep one message from being processed by both the
    live path and a backfill run. The first check asks whether the live path is
    holding the message right now (aura.db.extraction_queue.queued_message_ids);
    this one asks whether it already finished with it. Together they cover the
    whole of the overlap the run's upper bound cannot: a message written minutes
    before /aura-backfill start, which the live path saw and this run's snowflake
    bound still includes.

    A message that produced NO candidate -- the overwhelmingly common case, since
    most chat is not fact-worthy -- is correctly absent here and will simply be
    re-scanned by backfill for free, which is the right outcome: nothing was
    spent on it the first time either.
    """
    if not message_ids:
        return set()

    placeholders = ",".join("?" for _ in message_ids)
    async with connection_lock(conn):
        async with conn.execute(
            f"""
            SELECT DISTINCT message_id FROM pending_facts
            WHERE channel_id = ? AND message_id IN ({placeholders})
            """,
            (channel_id, *message_ids),
        ) as cursor:
            rows = await cursor.fetchall()
    return {int(row[0]) for row in rows}
