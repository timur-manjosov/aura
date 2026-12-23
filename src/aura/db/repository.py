"""Async data access for the knowledge model: facts, supersession, and links.

Every operation here runs under the shared per-connection lock from
aura.db.connection, which is also where the reasoning for that lock lives --
it is a rule for all writers on the connection, not just this module's.

**Links stopped being dormant scaffolding here.** fact_links has existed since
Phase 1b with zero call sites; the link phase wired it to a mod command and to
both answering triggers' retrieval. Three things about the link functions
changed in that wiring, and each was a real defect rather than a style
preference -- see each function's own docstring for the reasoning:

  * every link operation is now scoped by guild_id like every other read here,
    instead of deriving the guild from the facts it was handed;
  * linking requires both facts to be currently ACTIVE, so a link can never be
    created into a fact that is already retired;
  * the read side gained a batched, many-facts-at-once neighbour lookup and a
    supersession-chain resolver, because retrieval asks about several facts at
    once and must follow a link to whatever is current rather than to whatever
    the moderator happened to point at months ago.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

import aiosqlite

from aura.db import capacity, daily_volume
from aura.db.connection import (
    connection_lock,
    idle_rows_locked,
    staged_transaction_locked,
    utc_iso,
    utc_now_iso,
    write_transaction,
)
from aura.db.digest_state import ADVANCING, install_digest_handoffs
from aura.db.models import Fact, FactStatus
from aura.db.onboarding_state import install_welcome_handoffs
from aura.db.proactive_posts import install_post_reservations
from aura.db.source_guard import SourceWithdrawn, source_allowed
from aura.db.summary_facts import DISPLAY_FIELDS, PAGE_SQL, FactPageItem, summary_fact
from aura.db.vector_sources import install_vector_triggers
from aura.db.volatile import install_window

logger = logging.getLogger(__name__)

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"

# How many IDs one `WHERE id IN (...)` may carry. Well under SQLite's own
# SQLITE_MAX_VARIABLE_NUMBER (999 on builds predating 3.32, far higher since),
# chosen against the lower bound rather than the installed one so the limit
# cannot depend on which SQLite a deployment happens to link against.
_ID_QUERY_CHUNK_SIZE = 500

# The same bound for a statement that binds each ID TWICE -- get_linked_fact_ids
# has to ask about both ends of an undirected link in one query, so a chunk of
# _ID_QUERY_CHUNK_SIZE would bind 1000 parameters plus the guild and blow the
# very limit that constant was chosen against. Derived from it rather than
# written as a second literal, so the two cannot drift apart.
_LINK_QUERY_CHUNK_SIZE = _ID_QUERY_CHUNK_SIZE // 2

# Count edges from each origin independently. An active origin needs
# zero hops. The bound also terminates cycles in a damaged chain.
_MAX_SUPERSESSION_HOPS = 100


class IndexSource(NamedTuple):
    """One immutable database record, with its original timestamp representation.

    Notes
    -----
    An index needs three columns to rank all candidates. Keep the remaining
    scalar values from that same read for the few selected results, without
    building mutable models or issuing a second query after ranking.
    """

    id: int
    guild_id: int
    channel_id: int
    message_id: int
    content: str
    embedding: bytes
    status: str
    superseded_by_id: int | None
    created_at: str
    superseded_at: str | None

    def to_fact(self) -> Fact:
        """Validate one search result just as an ordinary repository read would."""
        return _row_to_fact(self)


_FACT_COLUMNS = ", ".join(IndexSource._fields)

# CROSS JOIN pins SQLite's loop order. Start with one guild, follow the
# leading link index, then check the other endpoint by ID. With two free
# guild scans the ORDER BY can otherwise induce N² probes for a sparse graph.
_GUILD_EDGES = """
FROM facts AS first
CROSS JOIN fact_links AS link ON link.fact_a_id = first.id
CROSS JOIN facts AS second ON second.id = link.fact_b_id
WHERE first.guild_id = ? AND second.guild_id = ?
"""
_GUILD_LINKS_SQL = (
    "SELECT link.fact_a_id, link.fact_b_id "
    + _GUILD_EDGES
    + " ORDER BY link.fact_a_id, link.fact_b_id"
)

_INSERT_FACT_SQL = """
INSERT INTO facts
    (guild_id, channel_id, message_id, content, embedding, status, created_at, source_author_id, author_looked_up)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


class RepositoryError(Exception):
    """Base class for knowledge-model data-access errors."""


class FactAlreadySupersededError(RepositoryError):
    """Raised by supersede_fact when old_fact_id can't be superseded.

    Covers both cases identically and on purpose: the fact never existed, or
    it did but is no longer active (including having just lost a concurrent
    race to another supersede_fact call). The caller cannot tell these apart,
    and shouldn't need to -- either way nothing is superseded and nothing new
    is left dangling.
    """


class SelfLinkError(RepositoryError):
    """Raised when link_facts or unlink_facts is called with the same fact ID twice.

    A fact is trivially related to itself, so a self-link carries no
    information a reader could ever use -- and the schema agrees: fact_links'
    `CHECK (fact_a_id < fact_b_id)` makes the row unrepresentable. Rejected
    here, before the database is touched, so the caller gets a sentence
    instead of an IntegrityError. unlink_facts raises it too rather than
    quietly reporting "nothing was unlinked": a self-unlink is the same
    caller mistake and deserves the same answer.
    """


class FactNotFoundError(RepositoryError):
    """Raised when a link operation names a fact that doesn't exist IN THAT GUILD.

    One error for "no such fact" and for "that fact belongs to another guild",
    deliberately -- the same isolation rule get_fact_by_id already states: a
    moderator in one guild must not be able to learn anything about another
    guild's facts by guessing numeric IDs, and two distinguishable errors
    would turn /aura-link into an ID oracle across guild boundaries.

    This replaces the CrossGuildLinkError that link_facts raised through Phase
    1b. That error was only reachable because link_facts derived the guild
    from the two facts it was handed instead of being told which guild the
    caller was acting in; scoping the operation by guild_id, like every other
    read in this module, makes a cross-guild pair indistinguishable from a
    nonexistent one -- which is the property that was wanted all along.
    """


class FactNotActiveError(RepositoryError):
    """Raised when link_facts names a fact that exists in the guild but is superseded.

    Linking is a statement about what is currently true together, so both
    ends must currently be true. A link INTO an already-retired fact would be
    dead the moment it was written -- retrieval would resolve it forward to
    whatever replaced it (see resolve_active_successors), which is exactly the
    fact the moderator should have named in the first place.

    Distinct from FactNotFoundError on purpose, and this leaks nothing: by the
    time this can be raised the fact is already known to be in the caller's own
    guild, so the extra detail is about a fact they can already read. It buys a
    genuinely useful error message -- /aura-link names the successor and tells
    the moderator to link that instead.

    Deliberately NOT enforced by unlink_facts: removing a link must keep
    working after either end has been retired, or a link created before a
    supersession could never be cleaned up.
    """


class SelfSupersessionError(RepositoryError):
    """Raised when supersede_fact_with_existing_successor is asked to make a fact its own successor."""


class SuccessorNotActiveError(RepositoryError):
    """Raised by supersede_fact_with_existing_successor when new_fact_id can't be a successor.

    Covers three cases identically, for the same reason FactAlreadySupersededError
    does for old_fact_id: the successor doesn't exist, belongs to a different
    guild, or is itself already superseded. A fact that isn't currently true
    can't be the fact that retires something else -- allowing it would let a
    supersession chain point at a dead end instead of at whatever's actually
    current.
    """


def _row_to_fact(row: sqlite3.Row | tuple[Any, ...]) -> Fact:
    (
        id_,
        guild_id,
        channel_id,
        message_id,
        content,
        embedding,
        status,
        superseded_by_id,
        created_at,
        superseded_at,
    ) = row
    return Fact(
        id=id_,
        guild_id=guild_id,
        channel_id=channel_id,
        message_id=message_id,
        content=content,
        embedding=embedding,
        status=FactStatus(status),
        superseded_by_id=superseded_by_id,
        created_at=created_at,
        superseded_at=superseded_at,
    )


async def init_schema(conn: aiosqlite.Connection) -> None:
    """Enable required PRAGMAs and create the knowledge-model tables if they don't exist.

    Parameters
    ----------
    conn
        Open database connection.

    Returns
    -------
    None

    Notes
    -----
    Idempotent: every statement in schema.sql is CREATE ... IF NOT EXISTS, so
    this runs on every startup and on a fresh database alike.
    Must run exactly once per connection, before any other function in this
    module is called: PRAGMA foreign_keys is a per-connection setting SQLite
    never infers or persists on its own, so a connection it hasn't run
    against would silently accept orphaned fact_links rows.
    """
    await conn.execute("PRAGMA foreign_keys = ON")
    # P7a: a deleted row's bytes are overwritten with zeros instead of lingering
    # in free pages, so a deletion request also removes the text from the file.
    # Debian's SQLite build already defaults to this; set explicitly so the
    # promise does not depend on how a given SQLite was compiled.
    await conn.execute("PRAGMA temp_store = MEMORY")
    await conn.execute("PRAGMA secure_delete = ON")
    # Consume the result before DDL. SQLCipher can otherwise hold an old schema snapshot.
    await conn.execute_fetchall("PRAGMA journal_mode = WAL")
    schema_sql = await asyncio.to_thread(_SCHEMA_PATH.read_text, encoding="utf-8")
    await conn.executescript(schema_sql)
    await conn.commit()
    await install_window(conn)
    await capacity.install(conn)
    await daily_volume.install(conn)
    await install_vector_triggers(conn)
    await install_post_reservations(conn)
    await install_digest_handoffs(conn)
    await install_welcome_handoffs(conn)


async def decision_time_locked(conn: aiosqlite.Connection, guild_id: int) -> str:
    """Timestamp an insertion or retirement after acquiring the write transaction.

    Notes
    -----
    A queued writer can outlive a digest sweep. Even if the clock has not
    advanced since the sweep, this event belongs strictly after its closed
    upper bound. Only an enabled schedule needs a floor. Both lookups use
    guild indexes. Callers hold BEGIN IMMEDIATE until the decision commits.
    """
    now = utc_now_iso()
    rows = await conn.execute_fetchall(
        f"""
        SELECT max(enabled_at, coalesce((
            SELECT max(covered_until) FROM digest_runs
            WHERE guild_id = config.guild_id AND {ADVANCING}
        ), enabled_at))
        FROM digest_config AS config WHERE guild_id = ? AND digest_enabled = 1
        """,
        (guild_id,),
    )
    row = next(iter(rows), None)
    if row is not None and row[0] >= now:
        return utc_iso(datetime.fromisoformat(row[0]) + datetime.resolution)
    return now


async def insert_fact_within_transaction(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    message_id: int,
    content: str,
    embedding: bytes,
    created_at: str,
    source_author_id: int | None = None,
    author_looked_up: bool = False,
) -> Fact:
    """Insert one active fact into an already-open transaction.

    Parameters
    ----------
    conn
        Open database connection. THE CALLER MUST ALREADY HOLD THE CONNECTION
        LOCK and is responsible for the commit.
    guild_id, channel_id, message_id
        The origin reference (a Discord permalink).
    content
        The distilled sentence.
    embedding
        `content`'s vector, `EMBEDDING_DTYPE` bytes.
    created_at
        The fact's timestamp, as fixed-width UTC ISO-8601 text.
    source_author_id
        The Discord user who wrote the source message, when known (P7a).
        Stored so a deletion request can find the fact; never part of the
        returned `Fact`.
    author_looked_up
        Carry legacy provenance across candidate confirmation for replay.

    Returns
    -------
    Fact
        The inserted row, with its assigned id.

    Notes
    -----
    The single statement that brings a fact into existence, factored out so
    there is exactly one of it in the codebase rather than one per operation
    that has to compose a fact insert into a larger transaction. Three callers
    need that today -- create_fact, supersede_fact, and confirming a staged
    extraction candidate (aura.db.pending_facts) -- and a fourth would otherwise
    mean a fourth chance for one copy to drift out of step with the schema.

    Neither locks nor commits, on purpose: every caller is mid-transaction and
    owns both. Calling it without the lock held is a transaction-integrity bug
    of exactly the kind aura.db.connection's docstring describes, and calling it
    from a coroutine that already holds the lock through connection_lock is
    fine -- it simply does not take it again.

    Takes created_at rather than reading the clock, so a caller writing several
    rows in one transaction can timestamp them from one instant.
    """
    cursor = await conn.execute(
        _INSERT_FACT_SQL,
        (
            guild_id,
            channel_id,
            message_id,
            content,
            embedding,
            FactStatus.ACTIVE,
            created_at,
            source_author_id,
            int(author_looked_up),
        ),
    )
    fact_id = cursor.lastrowid
    assert fact_id is not None  # guaranteed by sqlite after a successful INSERT

    return Fact(
        id=fact_id,
        guild_id=guild_id,
        channel_id=channel_id,
        message_id=message_id,
        content=content,
        embedding=embedding,
        status=FactStatus.ACTIVE,
        superseded_by_id=None,
        created_at=datetime.fromisoformat(created_at),
        superseded_at=None,
    )


async def create_fact(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    message_id: int,
    content: str,
    embedding: bytes,
    source_author_id: int | None = None,
) -> Fact:
    """Insert a new active fact in its own transaction and return it.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id, channel_id, message_id
        The origin reference.
    content
        The distilled sentence.
    embedding
        `content`'s vector.
    source_author_id
        The source message's author, when known (P7a).

    Returns
    -------
    Fact
        The inserted row, with its assigned id and timestamp.

    Notes
    -----
    embedding is required, not optional: every fact this schema can produce
    must carry one from the moment it's written, or find_similar_facts (see
    aura.embeddings) has a silent invariant violation waiting to happen the
    first time it scans a fact with none. Callers must compute it before
    calling this function -- see aura.facts_service.add_fact for why the
    computation itself belongs there, one call site, not here.
    """
    async with write_transaction(conn, immediate=True):
        if message_id and not await source_allowed(conn, guild_id, message_id, source_author_id):
            raise SourceWithdrawn("The source is unavailable")
        fact = await insert_fact_within_transaction(
            conn,
            guild_id=guild_id,
            channel_id=channel_id,
            message_id=message_id,
            content=content,
            embedding=embedding,
            created_at=await decision_time_locked(conn, guild_id),
            source_author_id=source_author_id,
        )
    return fact


async def supersede_fact(
    conn: aiosqlite.Connection,
    *,
    old_fact_id: int,
    guild_id: int,
    channel_id: int,
    message_id: int,
    content: str,
    embedding: bytes,
) -> Fact:
    """Insert a new active fact and mark an older one superseded by it, atomically.

    Parameters
    ----------
    conn
        Open database connection.
    old_fact_id
        The fact being replaced. Must be ACTIVE.
    guild_id, channel_id, message_id
        The successor's origin reference.
    content
        The successor's distilled sentence.
    embedding
        The successor's vector.

    Returns
    -------
    Fact
        The newly created successor.

    Raises
    ------
    FactAlreadySupersededError
        If `old_fact_id` does not exist in this guild, or is already superseded.
        Nothing is written when this is raised.

    Notes
    -----
    embedding is required for the same reason it's required on create_fact:
    the new fact's content is different text than the one it replaces, so it
    needs its own vector, computed by the caller before this is called. Not
    wired to any command yet (see Phase 1d's scope), but every row this
    function can produce must already satisfy find_similar_facts's
    every-active-fact-has-an-embedding invariant.

    Raises FactAlreadySupersededError, with the whole transaction rolled
    back (including the new insert), if old_fact_id doesn't exist, is
    already superseded, or belongs to a different guild than guild_id.
    """
    async with write_transaction(conn, immediate=True):
        now = await decision_time_locked(conn, guild_id)
        new_fact = await insert_fact_within_transaction(
            conn,
            guild_id=guild_id,
            channel_id=channel_id,
            message_id=message_id,
            content=content,
            embedding=embedding,
            created_at=now,
        )
        new_fact_id = new_fact.id

        update_cursor = await conn.execute(
            """
            UPDATE facts
            SET status = ?, superseded_by_id = ?, superseded_at = ?
            WHERE id = ? AND status = ? AND guild_id = ?
            """,
            (FactStatus.SUPERSEDED, new_fact_id, now, old_fact_id, FactStatus.ACTIVE, guild_id),
        )

        if update_cursor.rowcount != 1:
            raise FactAlreadySupersededError(
                f"Fact {old_fact_id} in guild {guild_id} was not superseded: it does "
                "not exist, does not belong to that guild, or is already superseded "
                "(possibly by a concurrent call)."
            )

    return new_fact


async def supersede_fact_with_existing_successor(
    conn: aiosqlite.Connection,
    *,
    old_fact_id: int,
    new_fact_id: int,
    guild_id: int,
) -> None:
    """Mark one fact superseded by another that already exists, atomically.

    Parameters
    ----------
    conn
        Open database connection.
    old_fact_id
        The fact being retired. Must be ACTIVE in this guild.
    new_fact_id
        The fact that replaces it. Must be ACTIVE in this guild and different
        from `old_fact_id`.
    guild_id
        Guild both facts must belong to. Passed explicitly so a moderator in one
        guild can never retire another guild's fact.

    Returns
    -------
    None

    Raises
    ------
    SelfSupersessionError
        If the two IDs are equal.
    SuccessorNotActiveError
        If `new_fact_id` is missing from this guild or is not active.
    FactAlreadySupersededError
        If `old_fact_id` is missing from this guild or is already superseded.

    Notes
    -----
    This is the manual /aura-supersede command's operation, not a variant of
    supersede_fact above: supersede_fact creates a brand-new fact row and
    supersedes the old one with it in the same transaction, for Phase 3a's
    future automatic detection (where the "new" content only exists at the
    moment of detection). Here both facts already exist -- the mod picked an
    old fact and an already-created replacement (e.g. via the "Add as Aura
    Fact" context menu) -- so the only thing left to do is link the chain.
    Reusing supersede_fact by copying the successor's content across would
    insert a second, duplicate active fact and leave the mod's actual chosen
    successor an unlinked orphan: a real correctness bug, not just an unused
    code path. Hence a separate, minimal sibling function instead of reusing
    supersede_fact -- which stays completely untouched.

    Raises SelfSupersessionError if old_fact_id == new_fact_id, checked
    before touching the database. Raises FactAlreadySupersededError if
    old_fact_id doesn't exist, belongs to a different guild than guild_id, or
    is already superseded. Raises SuccessorNotActiveError if new_fact_id
    doesn't exist, belongs to a different guild, or is not itself active --
    checked under the same lock and transaction as the update, so a
    concurrent change to either fact can't slip in between the check and the
    commit.
    """
    if old_fact_id == new_fact_id:
        raise SelfSupersessionError(f"Fact {old_fact_id} cannot supersede itself.")

    async with write_transaction(conn, immediate=True):
        now = await decision_time_locked(conn, guild_id)
        async with conn.execute(
            "SELECT status FROM facts WHERE id = ? AND guild_id = ?",
            (new_fact_id, guild_id),
        ) as cursor:
            successor_row = await cursor.fetchone()

        if successor_row is None or FactStatus(successor_row[0]) != FactStatus.ACTIVE:
            raise SuccessorNotActiveError(
                f"Fact {new_fact_id} in guild {guild_id} cannot be a successor: it does "
                "not exist, does not belong to that guild, or is not currently active."
            )

        update_cursor = await conn.execute(
            """
            UPDATE facts
            SET status = ?, superseded_by_id = ?, superseded_at = ?
            WHERE id = ? AND status = ? AND guild_id = ?
            """,
            (FactStatus.SUPERSEDED, new_fact_id, now, old_fact_id, FactStatus.ACTIVE, guild_id),
        )

        if update_cursor.rowcount != 1:
            raise FactAlreadySupersededError(
                f"Fact {old_fact_id} in guild {guild_id} was not superseded: it does "
                "not exist, does not belong to that guild, or is already superseded "
                "(possibly by a concurrent call)."
            )


class FactNotSupersededError(RepositoryError):
    """Raised by reinstate_fact when the fact is missing from the guild or already active."""


async def retire_fact_within_transaction(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    fact_id: int,
    successor_id: int | None,
    retired_at: str,
) -> bool:
    """Mark one active fact superseded, by an active successor or by nothing, inside a transaction.

    Parameters
    ----------
    conn
        Open database connection. THE CALLER MUST ALREADY HOLD THE CONNECTION
        LOCK, own the transaction and commit or roll back.
    guild_id
        Guild both facts must belong to.
    fact_id
        The fact to retire.
    successor_id
        The active fact that replaces it, or None for a fact retired with no
        successor (an event whose date has passed).
    retired_at
        The timestamp to record, fixed-width UTC ISO-8601.

    Returns
    -------
    bool
        True when exactly this fact was retired; False when it is missing,
        in another guild, already superseded, equal to the successor, or the
        successor is missing, in another guild or not active. Nothing is
        written when False is returned.

    Notes
    -----
    The successor is checked in the same transaction as the update, so the
    chain can never point at a fact that stopped being current in between --
    the invariant that makes a cycle impossible: an active fact never has a
    successor, and only an active fact can become one.
    """
    if successor_id is not None:
        if successor_id == fact_id:
            return False
        async with conn.execute(
            "SELECT status FROM facts WHERE id = ? AND guild_id = ?", (successor_id, guild_id)
        ) as cursor:
            row = await cursor.fetchone()
        if row is None or FactStatus(row[0]) is not FactStatus.ACTIVE:
            return False
    cursor = await conn.execute(
        """
        UPDATE facts
        SET status = ?, superseded_by_id = ?, superseded_at = ?
        WHERE id = ? AND guild_id = ? AND status = ?
        """,
        (FactStatus.SUPERSEDED, successor_id, retired_at, fact_id, guild_id, FactStatus.ACTIVE),
    )
    return cursor.rowcount == 1


async def reinstate_fact(conn: aiosqlite.Connection, *, guild_id: int, fact_id: int) -> Fact:
    """Make a superseded fact active again (taking a supersession back), atomically.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild the fact must belong to.
    fact_id
        The fact to bring back.

    Returns
    -------
    Fact
        The fact, now active.

    Raises
    ------
    FactNotSupersededError
        If the guild has no such fact or it is already active. Nothing is
        written.

    Notes
    -----
    The chain stays sound: the fact loses its pointer to a successor (an
    active fact never has one), and every older fact that pointed at it now
    resolves to it again, because it is current. Its successor, if any, stays
    active -- both facts hold until a moderator decides otherwise -- and
    nothing else is touched.
    """
    async with write_transaction(conn):
        cursor = await conn.execute(
            """
            UPDATE facts
            SET status = ?, superseded_by_id = NULL, superseded_at = NULL
            WHERE id = ? AND guild_id = ? AND status = ?
            """,
            (FactStatus.ACTIVE, fact_id, guild_id, FactStatus.SUPERSEDED),
        )
        if cursor.rowcount != 1:
            raise FactNotSupersededError(
                f"Fact {fact_id} in guild {guild_id} is not a superseded fact of that guild."
            )
        async with conn.execute(
            f"SELECT {_FACT_COLUMNS} FROM facts WHERE id = ?", (fact_id,)
        ) as read:
            row = await read.fetchone()
    assert row is not None  # the UPDATE above just matched it
    return _row_to_fact(row)


async def get_fact_by_id(conn: aiosqlite.Connection, *, guild_id: int, fact_id: int) -> Fact | None:
    """Return one fact of a guild, or None if it has no such fact.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to look in. Part of the lookup, not a filter applied afterwards.
    fact_id
        The fact to fetch.

    Returns
    -------
    Fact or None
        The fact, whatever its status; None if this guild has no fact with that
        id.

    Notes
    -----
    Scoped by guild_id, not just fact_id, so a moderator in one guild can
    never reference (or learn anything about) another guild's fact by
    guessing its numeric ID -- the same isolation get_active_facts and
    get_linked_facts already give every other read path.
    """
    async with connection_lock(conn):
        async with conn.execute(
            f"SELECT {_FACT_COLUMNS} FROM facts WHERE id = ? AND guild_id = ?",
            (fact_id, guild_id),
        ) as cursor:
            row = await cursor.fetchone()
    if row is None:
        return None
    return _row_to_fact(row)


async def link_facts(
    conn: aiosqlite.Connection, *, guild_id: int, fact_id_1: int, fact_id_2: int
) -> bool:
    """Link two active facts of one guild thematically.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild both facts must belong to.
    fact_id_1, fact_id_2
        The facts to link, in either order. Stored normalised so one
        relationship is one row.

    Returns
    -------
    bool
        True if a row was created; False if the link already existed.

    Raises
    ------
    SelfLinkError
        If the two IDs are equal.
    FactNotFoundError
        If either fact is missing from this guild.
    FactNotActiveError
        If either fact exists here but is superseded.

    Notes
    -----
    CLAUDE.md's fourth knowledge-model component, written: a moderator has
    decided these two DIFFERENT facts belong in one answer together, which is
    the one relationship no similarity search can derive on its own -- it is
    not "the same fact worded differently" (that is a variant) and not "this
    replaced that" (that is supersession).

    Undirected, and normalized to make that true in the data rather than only
    in the reader's head: the pair is sorted so the smaller ID is always
    fact_a_id, which is what fact_links' own `CHECK (fact_a_id < fact_b_id)`
    plus its two-column primary key turn into a hard one-row-per-pair
    guarantee. Calling this with the arguments swapped therefore hits the same
    row, and cannot produce a second one.

    Returns True if this call created the link and False if it already
    existed. The database operation is idempotent either way (INSERT OR
    IGNORE); the distinction is returned rather than swallowed because the
    caller is a moderator who typed two IDs and deserves to be told whether
    anything actually changed.

    Both facts must exist in `guild_id` and both must be ACTIVE. Raises
    SelfLinkError if the IDs are equal (before touching the database),
    FactNotFoundError if either is not a fact of this guild, and
    FactNotActiveError if either is superseded -- each checked under the same
    lock and in the same transaction as the insert, so a fact superseded
    concurrently cannot slip in between the check and the commit.
    """
    if fact_id_1 == fact_id_2:
        raise SelfLinkError(f"Cannot link fact {fact_id_1} to itself.")

    fact_a_id, fact_b_id = sorted((fact_id_1, fact_id_2))
    now = utc_now_iso()

    async with connection_lock(conn):
        try:
            async with conn.execute(
                "SELECT id, status FROM facts WHERE guild_id = ? AND id IN (?, ?)",
                (guild_id, fact_a_id, fact_b_id),
            ) as cursor:
                rows = await cursor.fetchall()

            status_by_id = {row[0]: FactStatus(row[1]) for row in rows}
            # Existence is settled for BOTH facts before activity is looked at
            # for either. Interleaving the two checks would make the error a
            # caller gets depend on which of their two IDs happens to be
            # numerically smaller -- so naming a superseded fact of their own
            # alongside a nonexistent one would report the supersession and
            # hide the typo. It also keeps this in step with /aura-link's
            # pre-flight checks, which run in the same two passes.
            for fact_id in (fact_a_id, fact_b_id):
                if fact_id not in status_by_id:
                    raise FactNotFoundError(f"Fact {fact_id} does not exist in guild {guild_id}.")
            for fact_id in (fact_a_id, fact_b_id):
                if status_by_id[fact_id] is not FactStatus.ACTIVE:
                    raise FactNotActiveError(
                        f"Fact {fact_id} in guild {guild_id} is superseded and cannot be linked."
                    )

            cursor = await conn.execute(
                "INSERT OR IGNORE INTO fact_links (fact_a_id, fact_b_id, created_at) "
                "VALUES (?, ?, ?)",
                (fact_a_id, fact_b_id, now),
            )
            created = cursor.rowcount == 1
        except BaseException:
            await conn.rollback()
            raise

        await conn.commit()

    return created


async def unlink_facts(
    conn: aiosqlite.Connection, *, guild_id: int, fact_id_1: int, fact_id_2: int
) -> bool:
    """Remove the link between two facts of one guild.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild both facts must belong to.
    fact_id_1, fact_id_2
        The linked pair, in either order.

    Returns
    -------
    bool
        True if a row was deleted; False if no such link existed.

    Raises
    ------
    SelfLinkError
        If the two IDs are equal.
    FactNotFoundError
        If either fact is missing from this guild.

    Notes
    -----
    The exact inverse of link_facts, including the same argument-order
    indifference (the pair is sorted the same way), and the same guild
    scoping: the EXISTS guards mean a moderator cannot delete another guild's
    link by naming its IDs, even though fact_links itself carries no guild
    column.

    Deliberately does NOT require either fact to still be active. A link is
    typically created between two active facts and then outlives one of them;
    refusing to remove it at that point would leave exactly the links a
    moderator most wants to clean up permanently unremovable. Removing a link
    can never make Aura state something false, only make it cite less, so the
    conservative direction here is the permissive one.

    Returns False -- not an error -- when there was no such link. "Unlink two
    facts that were not linked" is already the state the caller asked for, and
    the command surface says so plainly rather than treating it as a failure.
    Raises SelfLinkError if the two IDs are equal; see that class for why this
    is an error rather than a False.
    """
    if fact_id_1 == fact_id_2:
        raise SelfLinkError(f"Cannot unlink fact {fact_id_1} from itself.")

    fact_a_id, fact_b_id = sorted((fact_id_1, fact_id_2))

    async with connection_lock(conn):
        try:
            cursor = await conn.execute(
                """
                DELETE FROM fact_links
                WHERE fact_a_id = ? AND fact_b_id = ?
                  AND EXISTS (SELECT 1 FROM facts WHERE id = ? AND guild_id = ?)
                  AND EXISTS (SELECT 1 FROM facts WHERE id = ? AND guild_id = ?)
                """,
                (fact_a_id, fact_b_id, fact_a_id, guild_id, fact_b_id, guild_id),
            )
            removed = cursor.rowcount == 1
        except BaseException:
            await conn.rollback()
            raise

        await conn.commit()

    return removed


async def get_export_snapshot(
    conn: aiosqlite.Connection, guild_id: int, *, max_bytes: int
) -> tuple[list[Fact], list[tuple[int, int]]] | None:
    """Read a guild's display history and pairs at one database revision.

    Returns
    -------
    tuple or None
        Ordered facts without vectors and their ordered links. None when
        even a lower bound on the CSV exceeds the attachment budget.

    Notes
    -----
    A queued writer could otherwise insert a link to a missing row between
    reads. Pin a read transaction even if another connection commits. The
    worker counts mandatory fields only. Formatting checks the exact bytes
    later, outside the writer turn. Never stage an oversized file on disk.
    """

    def read(db: sqlite3.Connection) -> tuple[list[sqlite3.Row], list[tuple[int, int]]] | None:
        remaining = max_bytes
        history: list[sqlite3.Row] = []
        pairs: list[tuple[int, int]] = []
        for row in db.execute(
            f"SELECT {DISPLAY_FIELDS} FROM facts f WHERE f.guild_id = ? ORDER BY f.id",
            (guild_id,),
        ):
            remaining -= len(str(row[0])) + len(row[4].encode("utf-8")) + len(row[5])
            if remaining < 0:
                return None
            history.append(row)
        if history:
            for a, b in db.execute(_GUILD_LINKS_SQL, (guild_id, guild_id)):
                # Both IDs appear in the linked-facts cells, once in each direction.
                remaining -= len(str(a)) + len(str(b))
                if remaining < 0:
                    return None
                pairs.append((a, b))
        return history, pairs

    async with connection_lock(conn):
        async with staged_transaction_locked(conn, read, immediate=False, dry_run=True) as rows:
            if rows is None:
                return None
    history, pairs = rows
    return await asyncio.to_thread(lambda: [summary_fact(row) for row in history]), pairs


async def get_guild_facts(conn: aiosqlite.Connection, guild_id: int) -> list[Fact]:
    """Return every fact of a guild, active and superseded, by ID.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.

    Returns
    -------
    list[Fact]
        The full models, oldest ID first. For a display-only history use
        get_export_snapshot to omit vectors and pin the corresponding links.
    """
    async with (
        connection_lock(conn),
        conn.execute(
            f"SELECT {_FACT_COLUMNS} FROM facts WHERE guild_id = ? ORDER BY id", (guild_id,)
        ) as cursor,
    ):
        rows = await cursor.fetchall()
    return await asyncio.to_thread(lambda: [_row_to_fact(row) for row in rows])


async def get_guild_links(conn: aiosqlite.Connection, guild_id: int) -> list[tuple[int, int]]:
    """Return every linked pair of a guild's facts.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.

    Returns
    -------
    list[tuple[int, int]]
        (smaller ID, larger ID) pairs, both facts of this guild.
    """
    async with (
        connection_lock(conn),
        conn.execute(
            _GUILD_LINKS_SQL,
            (guild_id, guild_id),
        ) as cursor,
    ):
        rows = await cursor.fetchall()
    return [(row[0], row[1]) for row in rows]


async def get_fact_texts(
    conn: aiosqlite.Connection, *, guild_id: int, include_superseded: bool = False
) -> list[tuple[int, str, FactStatus]]:
    """Return (ID, text, status) of a guild's facts, newest first, without embeddings.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.
    include_superseded
        Also return retired facts (after every active one).

    Returns
    -------
    list[tuple[int, str, FactStatus]]
        Active facts newest first, then (if asked) superseded ones newest
        first.

    Notes
    -----
    Stufe 6h: what fact lookups (autocomplete, text search) need, and nothing
    they don't -- reading every embedding to match a few typed characters
    would cost a megabyte per keystroke at 2,000 facts.
    """
    statuses = (
        (FactStatus.ACTIVE, FactStatus.SUPERSEDED) if include_superseded else (FactStatus.ACTIVE,)
    )
    placeholders = ", ".join("?" for _ in statuses)
    async with connection_lock(conn):
        async with conn.execute(
            f"SELECT id, content, status FROM facts WHERE guild_id = ? AND status IN "
            f"({placeholders}) ORDER BY status = 'active' DESC, id DESC",
            (guild_id, *statuses),
        ) as cursor:
            rows = await cursor.fetchall()
    return [(int(row[0]), str(row[1]), FactStatus(row[2])) for row in rows]


async def get_active_facts(
    conn: aiosqlite.Connection,
    guild_id: int,
    *,
    newest: int | None = None,
    before_id: int | None = None,
) -> list[Fact]:
    """Return all active facts or the guild's most recent IDs.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.
    newest
        Optional positive bound. Return this window in ascending ID order.
    before_id
        Exclusive upper bound for a backward page. A paginated reader
        must independently validate the complete generation.

    Notes
    -----
    Care ranks a bounded window. Stop the guild/status index walk before
    transferring vectors. Semantic retrieval still sees the entire set.
    """
    return await _active_rows(conn, guild_id, newest, before_id, _row_to_fact)


async def active_index_page(
    conn: aiosqlite.Connection,
    guild_id: int,
    *,
    newest: int | None = None,
    before_id: int | None = None,
) -> list[IndexSource]:
    """Read the semantic index in the same order as get_active_facts."""
    return await _active_rows(conn, guild_id, newest, before_id, IndexSource._make)


async def _active_rows[T](
    conn: aiosqlite.Connection,
    guild_id: int,
    newest: int | None,
    before_id: int | None,
    convert: Callable[[sqlite3.Row], T],
) -> list[T]:
    """Fetch one ID window and decode it off the event loop and writer."""
    sql = f"SELECT {_FACT_COLUMNS} FROM facts WHERE guild_id = ? AND status = ?"
    params: tuple[object, ...] = (guild_id, FactStatus.ACTIVE)
    if before_id is not None:
        sql += " AND id < ?"
        params += (before_id,)
    if newest is not None:
        if newest < 1:
            raise ValueError("The active fact window must be positive")
        sql += " ORDER BY id DESC LIMIT ?"
        params += (newest,)
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(sql, params)

    def decode() -> list[T]:
        facts = [convert(row) for row in rows]
        if newest is not None:
            facts.reverse()
        return facts

    return await asyncio.to_thread(decode)


async def get_facts_created_between(
    conn: aiosqlite.Connection, *, guild_id: int, since: str, until: str
) -> list[Fact]:
    """Return the facts a guild gained in the half-open window (since, until].

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.
    since, until
        Window bounds as fixed-width UTC ISO-8601 text. Half-open: `since`
        exclusive, `until` inclusive, so consecutive windows neither overlap nor
        leave a gap.

    Returns
    -------
    list[Fact]
        Facts created in the window, oldest first, whatever their current
        status.

    Notes
    -----
    ACTIVE facts only, and that filter carries a decision rather than being a
    copy of get_active_facts' habit: a fact created inside the window and
    already superseded before the window closed is not something the server
    "gained", it is a correction that happened too fast to be worth reporting as
    news. Leaving it out is what keeps the periodic digest a statement about
    what is true now (see aura.digest.builder, which makes the same choice on
    the supersession side for the same reason).

    HALF-OPEN, deliberately: `since` is the previous window's `until`, so a fact
    created at exactly that instant belongs to the window that already reported
    it. Closed at the far end so the caller's single `now` bounds the window and
    a fact written between the query and the run being recorded lands in the
    next digest instead of falling between the two.

    Both bounds are fixed-width UTC ISO-8601 strings (see
    aura.db.connection.utc_iso) and are compared as text in SQL, exactly as the
    proactive cooldown compares its own: that formatting exists precisely so
    lexicographic order is chronological order, and it keeps a hand-edited
    timestamp from turning a digest into a parse error.
    """
    async with connection_lock(conn):
        async with conn.execute(
            f"""
            SELECT {_FACT_COLUMNS} FROM facts
            WHERE guild_id = ? AND status = ? AND created_at > ? AND created_at <= ?
            ORDER BY created_at ASC, id ASC
            """,
            (guild_id, FactStatus.ACTIVE, since, until),
        ) as cursor:
            rows = await cursor.fetchall()
    return [_row_to_fact(row) for row in rows]


async def get_facts_superseded_between(
    conn: aiosqlite.Connection, *, guild_id: int, since: str, until: str
) -> list[Fact]:
    """Return the facts a guild retired in the half-open window (since, until].

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.
    since, until
        Window bounds as fixed-width UTC ISO-8601 text, half-open exactly as in
        `get_facts_created_between`.

    Returns
    -------
    list[Fact]
        Facts whose `superseded_at` falls in the window, oldest first.

    Notes
    -----
    The other half of "what changed", read off the supersession chain the
    knowledge model has carried since Phase 1b: a fact whose `superseded_at`
    falls in the window stopped being true during it, and `superseded_by_id`
    says what replaced it. Nothing is ever deleted, which is exactly why this
    question is answerable at all.

    Same half-open window and same string comparison as
    get_facts_created_between, for the same reasons.
    """
    async with connection_lock(conn):
        async with conn.execute(
            f"""
            SELECT {_FACT_COLUMNS} FROM facts
            WHERE guild_id = ? AND status = ? AND superseded_at > ? AND superseded_at <= ?
            ORDER BY superseded_at ASC, id ASC
            """,
            (guild_id, FactStatus.SUPERSEDED, since, until),
        ) as cursor:
            rows = await cursor.fetchall()
    return [_row_to_fact(row) for row in rows]


async def facts_still_current(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    facts: Iterable[Fact],
    proactive_channel_id: int | None = None,
) -> bool:
    """Check all cited texts, times and source links in one guild-scoped snapshot.

    Notes
    -----
    One indexed query for the bounded answer context, independent of any
    retrieval cache. Dispatch immediately on return, with no external I/O
    under the connection lock. Discord cannot retract an in-flight request.
    """
    sources = tuple(facts)
    if not sources or len(sources) > _ID_QUERY_CHUNK_SIZE:
        return False
    if any(f.guild_id != guild_id or f.status is not FactStatus.ACTIVE for f in sources):
        return False
    expected = {(f.id, f.content, f.channel_id, f.message_id, f.created_at) for f in sources}
    placeholders = ",".join("?" for _ in sources)
    # The moderator switch and the sources must agree in the same read.
    async with connection_lock(conn):
        rows = await idle_rows_locked(
            conn,
            "SELECT id, content, channel_id, message_id, created_at FROM facts "
            f"WHERE guild_id = ? AND status = 'active' AND id IN ({placeholders}) "
            "AND (? IS NULL OR EXISTS (SELECT 1 FROM proactive_channel_config "
            "WHERE channel_id = ? AND guild_id = ? AND proactive_enabled = 1))",
            (
                guild_id,
                *(f.id for f in sources),
                proactive_channel_id,
                proactive_channel_id,
                guild_id,
            ),
        )
    try:
        return {(*row[:4], datetime.fromisoformat(row[4])) for row in rows} == expected
    except (TypeError, ValueError):
        return False


async def get_facts_by_ids(
    conn: aiosqlite.Connection, *, guild_id: int, fact_ids: Iterable[int]
) -> dict[int, Fact]:
    """Return the requested facts of one guild, keyed by ID.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read. Facts of other guilds are never returned, whatever IDs
        are asked for.
    fact_ids
        The IDs to fetch. An empty list is a no-op.

    Returns
    -------
    dict[int, Fact]
        One entry per fact that exists in this guild. An ID that does not is
        simply absent -- callers get a partial result, never a KeyError and
        never a silent substitution.

    Notes
    -----
    Returns a mapping rather than a list because every caller so far is
    following references (a supersession chain's next link) and asks about one
    ID at a time after fetching -- handing back a list would make each of them
    rebuild this dict.

    Batched in chunks rather than issued one query per ID, per CLAUDE.md's
    Performance section, and chunked rather than sent as one enormous IN clause
    because SQLite caps how many bound parameters a statement may carry
    (SQLITE_MAX_VARIABLE_NUMBER, 999 on older builds). A caller walking a long
    chain must not turn into a query the database refuses to prepare.

    Guild-scoped, like every other read here: a chain that somehow pointed at
    another guild's fact yields nothing rather than crossing the boundary.
    """
    unique_ids = list(dict.fromkeys(fact_ids))
    facts: dict[int, Fact] = {}
    for start in range(0, len(unique_ids), _ID_QUERY_CHUNK_SIZE):
        chunk = unique_ids[start : start + _ID_QUERY_CHUNK_SIZE]
        placeholders = ", ".join("?" for _ in chunk)
        async with connection_lock(conn):
            async with conn.execute(
                f"SELECT {_FACT_COLUMNS} FROM facts WHERE guild_id = ? AND id IN ({placeholders})",
                (guild_id, *chunk),
            ) as cursor:
                rows = await cursor.fetchall()
        for row in rows:
            fact = _row_to_fact(row)
            facts[fact.id] = fact
    return facts


async def get_linked_facts(
    conn: aiosqlite.Connection, *, guild_id: int, fact_id: int
) -> list[Fact]:
    """Return every fact of a guild linked to one given fact.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.
    fact_id
        The fact whose neighbours to fetch.

    Returns
    -------
    list[Fact]
        The linked facts, whatever their status, ordered by ascending ID.

    Notes
    -----
    Checks both sides of the undirected link, which is what makes "linked" a
    symmetric question rather than one that depends on which ID a moderator
    happened to type first.

    Deliberately unfiltered by status, exactly like get_variants_for_fact: this
    is the raw view of what a moderator actually linked, used by the command
    surface and by tests. Retrieval wants the very different question "what
    should be cited alongside this fact, resolved through any supersession
    that has happened since" -- that is expand_with_linked_facts, built on
    get_linked_fact_ids and resolve_active_successors below.

    Guild-scoped, and that is defense in depth rather than the only guard:
    link_facts already refuses to create a link whose ends sit in different
    guilds, so this filter can only ever matter if a link is written by
    something other than link_facts (a hand-edited database, a future writer).
    It costs one WHERE clause and removes the possibility entirely, matching
    the isolation every other read in this module already provides.
    """
    async with connection_lock(conn):
        async with conn.execute(
            f"""
            SELECT {_FACT_COLUMNS} FROM facts
            WHERE guild_id = ? AND id IN (
                SELECT fact_b_id FROM fact_links WHERE fact_a_id = ?
                UNION
                SELECT fact_a_id FROM fact_links WHERE fact_b_id = ?
            )
            ORDER BY id ASC
            """,
            (guild_id, fact_id, fact_id),
        ) as cursor:
            rows = await cursor.fetchall()
    return [_row_to_fact(row) for row in rows]


async def get_linked_fact_ids(
    conn: aiosqlite.Connection, *, guild_id: int, fact_ids: Iterable[int]
) -> dict[int, list[int]]:
    """Return each requested fact's linked neighbour IDs.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.
    fact_ids
        The facts to look up. An empty list is a no-op.

    Returns
    -------
    dict[int, list[int]]
        Keyed by the fact asked about, each value its neighbours' IDs. A fact
        with no links is absent rather than present with an empty list.

    Notes
    -----
    The batched counterpart to get_linked_facts, and the reason it exists is
    CLAUDE.md's Performance rule rather than taste: retrieval asks this about
    every citation candidate at once (up to SYNTHESIS_FACT_LIMIT of them), and
    a loop of single-fact queries would be N round trips on a path a user is
    waiting on. One query per chunk instead.

    Returns IDs, not Facts, because every caller immediately hands them to
    resolve_active_successors -- a link may point at a fact that has since been
    superseded, so the row this query finds is frequently NOT the row that
    should be cited, and materializing it would be work thrown away.

    Neighbours are returned whatever their status, for the same reason: it is
    resolution's job to decide what a link means now, not this query's. A fact
    with no links is absent from the mapping rather than present with an empty
    list, matching get_facts_by_ids' "missing IDs are absent" contract; each
    list is sorted ascending so a caller's ordering is decided by the data
    rather than by SQLite's row order.

    Guild-scoped on BOTH ends of every link, so a link that somehow spanned
    two guilds yields nothing rather than leaking one guild's fact into the
    other's answer.
    """
    unique_ids = list(dict.fromkeys(fact_ids))
    neighbours: dict[int, list[int]] = {}

    for start in range(0, len(unique_ids), _LINK_QUERY_CHUNK_SIZE):
        chunk = unique_ids[start : start + _LINK_QUERY_CHUNK_SIZE]
        placeholders = ", ".join("?" for _ in chunk)
        async with connection_lock(conn):
            async with conn.execute(
                f"""
                SELECT edge.origin, edge.neighbour
                FROM (
                    SELECT fact_a_id AS origin, fact_b_id AS neighbour
                    FROM fact_links WHERE fact_a_id IN ({placeholders})
                    UNION ALL
                    SELECT fact_b_id, fact_a_id
                    FROM fact_links WHERE fact_b_id IN ({placeholders})
                ) AS edge
                CROSS JOIN facts a ON a.id = edge.origin
                CROSS JOIN facts b ON b.id = edge.neighbour
                WHERE a.guild_id = ? AND b.guild_id = ?
                ORDER BY edge.origin, edge.neighbour
                """,
                (*chunk, *chunk, guild_id, guild_id),
            ) as cursor:
                rows = await cursor.fetchall()

        # Each origin belongs to exactly one chunk. The two index probes
        # are disjoint for that origin because fact_a_id < fact_b_id.
        for origin, neighbour in rows:
            neighbours.setdefault(origin, []).append(neighbour)

    return neighbours


async def resolve_active_successors(
    conn: aiosqlite.Connection, *, guild_id: int, fact_ids: Iterable[int]
) -> dict[int, Fact]:
    """Map each requested fact ID to the ACTIVE fact it resolves to.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read.
    fact_ids
        The facts to resolve. An empty list is a no-op.

    Returns
    -------
    dict[int, Fact]
        Keyed by the ID asked about, each value the active fact at the end of
        that supersession chain. An ID whose chain does not end at an active
        fact -- because it is missing, because the chain is broken, or because
        it exceeds the hop limit -- is absent rather than resolved to something
        stale.

    Notes
    -----
    A fact that is still active resolves to itself. A superseded one resolves
    to whatever `superseded_by_id` chains to, transitively, however many times
    it has been replaced -- so a link a moderator drew at a fact months ago
    still lands on what is true today rather than on a fact retrieval is
    forbidden to cite. This is the read-side counterpart of the `status` +
    successor chaining the knowledge model has carried since Phase 1b, and the
    reason a link never has to be rewritten when either end is superseded.

    An ID is ABSENT from the result -- never guessed at -- if it does not
    exist in guild_id, if its chain runs off the end (a superseded fact with
    no successor, or one whose successor belongs to another guild), if the
    chain cycles, or if it is longer than _MAX_SUPERSESSION_HOPS. Every one of
    those is broken data rather than a normal state, and the two that can only
    come from outside this module's own writes are logged. Fail closed: a link
    that resolves to nothing simply contributes no citation candidate, which
    costs an answer some context; resolving it to a fact that is not current
    would cost the answer its correctness.

    Walk up to H edges per origin, in one SQLite snapshot per batch.
    Depth belongs to the origin, even when two requested IDs share a
    suffix. Group before fetching text and vectors. At most O(NH) index
    probes and O(N) returned rows for N requested IDs. A malformed
    cycle cannot expand beyond the same per-origin bound.
    """
    unique_ids = list(dict.fromkeys(fact_ids))
    resolved: dict[int, Fact] = {}
    exhausted = False
    for start in range(0, len(unique_ids), _ID_QUERY_CHUNK_SIZE):
        chunk = unique_ids[start : start + _ID_QUERY_CHUNK_SIZE]
        marks = ",".join("?" for _ in chunk)
        async with connection_lock(conn):
            rows = await conn.execute_fetchall(
                f"""
                SELECT {_FACT_COLUMNS}, reached.origins
                FROM (
                    WITH RECURSIVE paths(origin, node, state, successor, hops) AS (
                        SELECT id, id, status, superseded_by_id, 0
                        FROM facts WHERE guild_id=? AND id IN ({marks})
                        UNION ALL
                        SELECT p.origin, f.id, f.status, f.superseded_by_id, p.hops+1
                        FROM paths p CROSS JOIN facts f ON f.id=p.successor
                        WHERE p.state='superseded' AND p.hops < ? AND f.guild_id=?
                    )
                    SELECT node, group_concat(origin) AS origins
                    FROM paths
                    WHERE state='active' OR (hops=? AND successor IS NOT NULL)
                    GROUP BY node
                ) reached
                CROSS JOIN facts ON facts.id=reached.node
                WHERE facts.guild_id=?
                """,
                (
                    guild_id,
                    *chunk,
                    _MAX_SUPERSESSION_HOPS,
                    guild_id,
                    _MAX_SUPERSESSION_HOPS,
                    guild_id,
                ),
            )
        for row in rows:
            if row[6] != FactStatus.ACTIVE:
                exhausted = True
                continue
            head = _row_to_fact(row[:-1])
            for origin in row[-1].split(","):
                resolved[int(origin)] = head
    if exhausted:
        logger.warning(
            "Omitting supersession paths that exceed %d hops or contain cycles",
            _MAX_SUPERSESSION_HOPS,
        )
    return {i: resolved[i] for i in unique_ids if i in resolved}


# The character that escapes LIKE's two wildcards (and itself) in a search
# text, so a "%" or "_" an admin types is matched literally.
_LIKE_ESCAPE = "\\"


def escape_like(text: str) -> str:
    """Return `text` as a LIKE pattern that matches it literally as a substring.

    Parameters
    ----------
    text
        What to look for.

    Returns
    -------
    str
        ``%text%`` with ``\\``, ``%`` and ``_`` escaped by `_LIKE_ESCAPE`; use it
        with ``ESCAPE '\\'``.
    """
    escaped = (
        text.replace(_LIKE_ESCAPE, _LIKE_ESCAPE * 2)
        .replace("%", f"{_LIKE_ESCAPE}%")
        .replace("_", f"{_LIKE_ESCAPE}_")
    )
    return f"%{escaped}%"


async def get_fact_page(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    status: FactStatus | None,
    contains: str | None,
    before_id: int | None,
    limit: int,
    predecessor_limit: int,
) -> list[FactPageItem]:
    """Return one page of a guild's facts, newest ID first, by keyset.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read; part of every statement.
    status
        Only facts with this status, or None for both.
    contains
        Only facts whose text contains this, literally (LIKE wildcards in it are
        escaped; ASCII letters match without regard to case, as SQLite's LIKE
        does), or None for every fact.
    before_id
        Only facts with a smaller ID -- the last ID of the previous page -- or
        None for the first page.
    limit
        At most this many facts.
    predecessor_limit
        Maximum number of incoming links displayed per row.

    Returns
    -------
    list[FactPageItem]
        Up to `limit` display rows, highest ID first. Vectors are omitted.

    Raises
    ------
    ValueError
        If either limit is below one (SQLite treats negative limits as unbounded).

    Notes
    -----
    Reading all fields at once avoids a second writer-queue wait and a
    mixed revision. The two indexed lookups touch only the requested
    facts. Stop the predecessor scan before aggregating integer IDs.
    """
    if limit < 1 or predecessor_limit < 1:
        raise ValueError("Both page limits must be positive")
    clauses = ["f.guild_id = :guild"]
    parameters: dict[str, object] = {
        "guild": guild_id,
        "limit": limit,
        "predecessors": predecessor_limit,
    }
    if status is not None:
        clauses.append("f.status = :status")
        parameters["status"] = status
    if before_id is not None:
        clauses.append("f.id < :cursor")
        parameters["cursor"] = before_id
    if contains:
        clauses.append(f"f.content LIKE :term ESCAPE '{_LIKE_ESCAPE}'")
        parameters["term"] = escape_like(contains)
    async with connection_lock(conn):
        rows = await conn.execute_fetchall(
            f"{PAGE_SQL} FROM facts AS f WHERE {' AND '.join(clauses)} "
            "ORDER BY f.id DESC LIMIT :limit",
            parameters,
        )
    return [FactPageItem.from_row(row) for row in rows]


async def get_predecessor_ids(
    conn: aiosqlite.Connection, *, guild_id: int, fact_ids: Iterable[int]
) -> dict[int, list[int]]:
    """Return, for each given fact, the facts of the guild it replaced.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        Guild to read; facts of other guilds are never returned.
    fact_ids
        The facts to look up. An empty list is a no-op.

    Returns
    -------
    dict[int, list[int]]
        Keyed by the fact asked about, each value the IDs of the superseded
        facts whose successor it is, ascending. A fact that replaced nothing is
        absent.

    Notes
    -----
    The reverse of `superseded_by_id`. A list, not one ID, because
    `supersede_fact_with_existing_successor` lets several facts be retired
    in favour of one.
    """
    unique_ids = list(dict.fromkeys(fact_ids))
    predecessors: dict[int, list[int]] = {}
    for start in range(0, len(unique_ids), _ID_QUERY_CHUNK_SIZE):
        chunk = unique_ids[start : start + _ID_QUERY_CHUNK_SIZE]
        placeholders = ", ".join("?" for _ in chunk)
        async with (
            connection_lock(conn),
            conn.execute(
                "SELECT id, superseded_by_id FROM facts "
                f"WHERE guild_id = ? AND superseded_by_id IN ({placeholders}) ORDER BY id",
                (guild_id, *chunk),
            ) as cursor,
        ):
            rows = await cursor.fetchall()
        for predecessor_id, successor_id in rows:
            predecessors.setdefault(int(successor_id), []).append(int(predecessor_id))
    return predecessors


async def count_guild_facts(conn: aiosqlite.Connection, guild_id: int) -> dict[FactStatus, int]:
    """Count a guild's facts by status.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.

    Returns
    -------
    dict[FactStatus, int]
        One entry per status, zero included.
    """
    counts = dict.fromkeys(FactStatus, 0)
    async with (
        connection_lock(conn),
        conn.execute(
            "SELECT status, COUNT(*) FROM facts WHERE guild_id = ? GROUP BY status", (guild_id,)
        ) as cursor,
    ):
        rows = await cursor.fetchall()
    for status, count in rows:
        counts[FactStatus(status)] = int(count)
    return counts


async def count_guild_links(conn: aiosqlite.Connection, guild_id: int) -> int:
    """Count the linked pairs of a guild's facts.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.

    Returns
    -------
    int
        Pairs whose both ends are facts of this guild, as `get_guild_links`
        returns them.
    """
    async with (
        connection_lock(conn),
        conn.execute(
            "SELECT COUNT(*) " + _GUILD_EDGES,
            (guild_id, guild_id),
        ) as cursor,
    ):
        row = await cursor.fetchone()
    return int(row[0]) if row else 0
