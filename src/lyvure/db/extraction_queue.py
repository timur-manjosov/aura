"""Durable batch references with a short, memory-only text window.

Edits and erasures withdraw the durable row and its corresponding RAM entry.
A cold read returns empty text. The sweeper must resolve such references
against Discord before spending or sending a batch to any model.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from functools import partial

import aiosqlite
from pydantic import BaseModel

from lyvure.db.capacity import append_source, volume_locked
from lyvure.db.capture_policy import CaptureAdmission, CapturePolicy
from lyvure.db.connection import connection_lock, utc_iso, write_on_worker_locked, write_transaction
from lyvure.db.volatile import keep_source_locked

# Upper bound on the batch window, mirroring MAX_COOLDOWN_SECONDS in
# lyvure.db.proactive_state and existing for the same reason: the cutoff is
# computed as `now - timedelta(seconds=...)`, which raises rather than
# saturating, so a value past this would turn a misconfiguration into an
# exception on every sweep instead of a refusal an operator can see. A batch
# window longer than a day is not batching.
MAX_BATCH_WINDOW_SECONDS = 24 * 60 * 60.0

_QUEUED_COLUMNS = (
    "q.channel_id,q.message_id,q.guild_id,COALESCE(v.channel_name,''),COALESCE(v.content,''),"
    "q.message_created_at,q.enqueued_at,q.author_id"
)


class QueuedMessage(BaseModel):
    """One candidate message waiting to be distilled.

    Attributes
    ----------
    channel_id, message_id, guild_id
        Where the message came from.
    channel_name
        Name at capture or at revalidation. Empty after eviction.
    content
        Transient text. Empty when a fresh source check is required.
    message_created_at
        When Discord says the message was written.
    enqueued_at
        When Lyvure queued it.
    author_id
        The message's author (P7a), carried onto any candidate distilled from
        it so a deletion request can find that candidate. None for a message
        queued before P7a.

    Notes
    -----
    Only the original coordinates and timestamps survive restart. A cold read
    requires a matching, unedited message. The current channel name is used
    as context in that case.
    """

    channel_id: int
    message_id: int
    guild_id: int
    channel_name: str
    content: str
    message_created_at: datetime
    enqueued_at: datetime
    author_id: int | None = None


def _row_to_queued_message(row: sqlite3.Row) -> QueuedMessage:
    return QueuedMessage(
        channel_id=row[0],
        message_id=row[1],
        guild_id=row[2],
        channel_name=row[3],
        content=row[4],
        message_created_at=row[5],
        enqueued_at=row[6],
        author_id=row[7],
    )


async def enqueue_message(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    message_id: int,
    channel_name: str,
    content: str,
    message_created_at: datetime,
    now: datetime,
    author_id: int | None = None,
    withdrawn: asyncio.Event | None = None,
    window_seconds: float = MAX_BATCH_WINDOW_SECONDS,
    admission: CaptureAdmission | None = None,
) -> bool:
    """Add one message to its channel's pending batch.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id, channel_id, message_id
        Where the message came from. `(channel_id, message_id)` is the
        idempotency key.
    channel_name
        Held only in memory until the batch closes.
    content
        The message text.
    message_created_at
        Discord's own timestamp for the message.
    now
        When it was queued.
    author_id
        The message's author (P7a).
    withdrawn
        Set synchronously on edit or deletion while intake is in flight.
    window_seconds
        Volatile lifetime before the sweep margin.
    admission
        Live capture preflight. Low-level queue maintenance may omit it.

    Returns
    -------
    bool
        True if added. False for replay or withdrawal.

    Notes
    -----
    Idempotent against Discord redelivering the same message event after a
    resumed session -- the same hazard proactive_escalations documents at
    length, and the same answer: absorbed by naming the conflicting constraint
    rather than by a blanket INSERT OR IGNORE, so a genuine NOT NULL or CHECK
    violation still surfaces instead of silently becoming a missing row.

    Requires timezone-aware datetimes, rejected rather than assumed to be UTC,
    for the reason utc_iso gives: on a host in a non-UTC zone the assumption is
    wrong by whole hours, which here would mean flushing a batch early or late.
    """
    if message_created_at.tzinfo is None:
        raise ValueError(f"message_created_at must be timezone-aware, got {message_created_at!r}")
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")

    if not 0 <= window_seconds <= MAX_BATCH_WINDOW_SECONDS:
        raise ValueError("Invalid live batch window")

    def prepare() -> Callable[[sqlite3.Connection], bool] | None:
        if admission is None:
            return partial(insert, policy=None)
        policy = admission.policy()
        return partial(insert, policy=policy) if policy is not None else None

    def insert(db: sqlite3.Connection, *, policy: CapturePolicy | None) -> bool:
        if admission is not None:
            assert policy is not None
            if not policy.current(db, guild_id, channel_id, admission.revision):
                return False
        cursor = db.execute(
            """
            INSERT INTO extraction_queue
                (channel_id, message_id, guild_id, channel_name, content,
                 message_created_at, enqueued_at, author_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (channel_id, message_id) DO NOTHING
            """,
            (
                channel_id,
                message_id,
                guild_id,
                "",
                "",
                utc_iso(message_created_at),
                utc_iso(now),
                author_id,
            ),
        )
        if cursor.rowcount == 1:
            keep_source_locked(
                db,
                channel_id=channel_id,
                message_id=message_id,
                name=channel_name,
                content=content,
                window=window_seconds,
            )
        if policy is not None and policy.retention is not None:
            _trim(db, guild_id, *policy.retention)
        return cursor.rowcount == 1

    return await append_source(
        conn,
        guild_id=guild_id,
        message_id=message_id,
        author_id=author_id,
        capture=True,
        prepare=prepare,
        withdrawn=withdrawn,
    )


async def remove_queued_message(
    conn: aiosqlite.Connection, *, channel_id: int, message_id: int
) -> bool:
    """Withdraw one message from its pending batch.

    Parameters
    ----------
    conn
        Open database connection.
    channel_id, message_id
        The message to withdraw.

    Returns
    -------
    bool
        Whether a row was actually removed. False both for a message that was
        never queued and for one whose batch has already been flushed.

    Notes
    -----
    This is the edit/delete abort the phase brief asks for, and its whole scope:
    a message withdrawn before its batch closes is never distilled and never
    costs anything. A message already distilled is past this function's reach --
    retracting an already-staged candidate when its source is edited days later
    is explicitly out of scope for this sub-phase, and the batch window is the
    part of that problem worth solving now because it covers the common case
    (a typo fixed, a message thought better of) at essentially no cost.

    Returning whether anything was removed rather than silently succeeding
    lets the caller log the difference between "an edit withdrew a real
    candidate" and the overwhelmingly common "an edit to a message that was
    never queued at all", which are worth being able to tell apart when
    reading why an expected fact never appeared.
    """
    async with write_transaction(conn):
        cursor = await conn.execute(
            "DELETE FROM extraction_queue WHERE channel_id = ? AND message_id = ?",
            (channel_id, message_id),
        )
    return cursor.rowcount > 0


async def due_channels(
    conn: aiosqlite.Connection, *, window_seconds: float, now: datetime
) -> list[int]:
    """Return the channels whose oldest queued message is past the batch window.

    Parameters
    ----------
    conn
        Open database connection.
    window_seconds
        The batch window. Must lie in [0, MAX_BATCH_WINDOW_SECONDS].
    now
        The moment to measure the window from.

    Returns
    -------
    list[int]
        Channel IDs whose OLDEST queued message is older than the window.

    Raises
    ------
    ValueError
        If `window_seconds` is outside its accepted range.

    Notes
    -----
    "Oldest message decides" rather than "newest message decides", which is the
    difference between a window and a debounce: a channel that receives one
    candidate every four minutes would, under a debounce, never flush at all
    while the conversation continued. The window guarantees a bounded wait for
    every message regardless of what arrives after it.

    Read-only. Nothing here claims anything, so two sweeps overlapping is
    harmless -- claim_batch below is what serializes them.
    """
    if not 0 <= window_seconds <= MAX_BATCH_WINDOW_SECONDS:
        raise ValueError(
            f"window_seconds must be between 0 and {MAX_BATCH_WINDOW_SECONDS}, "
            f"got {window_seconds!r}"
        )
    if now.tzinfo is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")

    cutoff = utc_iso(now - timedelta(seconds=window_seconds))
    async with connection_lock(conn):
        async with conn.execute(
            """
            SELECT channel_id FROM extraction_queue
            GROUP BY channel_id
            HAVING MIN(enqueued_at) <= ?
            ORDER BY MIN(enqueued_at) ASC, channel_id ASC
            """,
            (cutoff,),
        ) as cursor:
            rows = await cursor.fetchall()
    return [int(row[0]) for row in rows]


async def read_batch(
    conn: aiosqlite.Connection, *, channel_id: int, limit: int
) -> list[QueuedMessage]:
    """Read up to `limit` queued messages for one channel, oldest first.

    Parameters
    ----------
    conn
        Open database connection.
    channel_id
        Channel whose batch to read.
    limit
        Maximum rows to return. Must not be negative -- SQLite reads LIMIT -1
        as "no limit", which would silently unbound the batch.

    Returns
    -------
    list[QueuedMessage]
        Up to `limit` messages, oldest first. Chronological order is what makes
        supersession judgments land on the truly latest version.

    Raises
    ------
    ValueError
        If `limit` is negative.

    Notes
    -----
    Reads without deleting, deliberately. The rows are cleared only after the
    batch has been distilled and its candidates staged (see
    lyvure.extraction.pipeline), so a crash anywhere in between leaves the batch
    intact to be retried rather than losing it. Retrying costs one more slot
    from the daily cap and re-stages the same candidates idempotently, which is
    the cheap direction to fail in; deleting first would make a crashed batch
    unrecoverable, which is not.
    """
    if limit < 0:
        raise ValueError(f"limit must not be negative, got {limit}")

    async with connection_lock(conn):
        async with conn.execute(
            f"""
            SELECT {_QUEUED_COLUMNS} FROM extraction_queue q
            LEFT JOIN volatile_sources v ON (q.channel_id,q.message_id)=(v.channel_id,v.message_id)
                AND v.expires>?
            WHERE q.channel_id=?
            ORDER BY q.enqueued_at ASC, q.message_id ASC
            LIMIT ?
            """,
            (time.monotonic(), channel_id, limit),
        ) as cursor:
            rows = await cursor.fetchall()
    return [_row_to_queued_message(row) for row in rows]


async def clear_batch(
    conn: aiosqlite.Connection, *, channel_id: int, message_ids: list[int]
) -> int:
    """Delete exactly the messages a finished batch consumed, and return how many.

    Parameters
    ----------
    conn
        Open database connection.
    channel_id
        Channel the batch belonged to.
    message_ids
        Exactly the messages the finished batch consumed. An empty list is a
        no-op.

    Returns
    -------
    int
        How many rows were deleted.

    Notes
    -----
    Scoped to the specific message IDs rather than "everything in this channel"
    on purpose: messages that arrived while the batch was being distilled are
    already queued for the NEXT batch, and deleting the channel wholesale would
    silently drop them. This is the one place a plausible-looking simplification
    would lose data with no error.
    """
    if not message_ids:
        return 0

    placeholders = ",".join("?" for _ in message_ids)
    async with write_transaction(conn):
        cursor = await conn.execute(
            f"DELETE FROM extraction_queue WHERE channel_id = ? AND message_id IN ({placeholders})",
            (channel_id, *message_ids),
        )
    return cursor.rowcount


async def count_queued(conn: aiosqlite.Connection, *, channel_id: int | None = None) -> int:
    """Return how many messages are waiting, in one channel or across all of them.

    Parameters
    ----------
    conn
        Open database connection.
    channel_id
        Restrict the count to one channel, or None to count every channel.

    Returns
    -------
    int
        How many messages are waiting.

    Notes
    -----
    Read-only; used by the tests that prove a restart loses nothing and by
    operational logging, never by a decision.
    """
    async with connection_lock(conn):
        query: str
        params: tuple[int, ...]
        if channel_id is None:
            query, params = "SELECT COUNT(*) FROM extraction_queue", ()
        else:
            query, params = (
                "SELECT COUNT(*) FROM extraction_queue WHERE channel_id = ?",
                (channel_id,),
            )
        async with conn.execute(query, params) as cursor:
            row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def queued_message_ids(
    conn: aiosqlite.Connection, *, channel_id: int, message_ids: list[int]
) -> set[int]:
    """Return which of `message_ids` are waiting in this channel's live batch.

    Parameters
    ----------
    conn
        Open database connection.
    channel_id
        Channel whose live batch to check.
    message_ids
        Candidates to test. An empty list is a no-op.

    Returns
    -------
    set[int]
        The subset currently queued. A set rather than a list because the
        caller's only question is membership, and because SQLite's IN clause
        promises no order worth preserving.

    Notes
    -----
    Read-only, and one query for a whole page rather than one per message. Its
    only caller is backfill (see lyvure.backfill.worker), which uses it to answer a
    question this module is the authority on: is the LIVE extraction path
    already holding this message? A message queued here has been claimed by the
    batch window and will be distilled under EXTRACTION_DAILY_CAP; backfill must
    not also distill it under its own cap, or one message would be paid for
    twice and could produce two candidates a moderator has to reject separately.

    Returns a set rather than a list because the caller's only question is
    membership, and because SQLite's IN clause does not promise an order worth
    preserving.
    """
    if not message_ids:
        return set()

    placeholders = ",".join("?" for _ in message_ids)
    async with connection_lock(conn):
        async with conn.execute(
            f"""
            SELECT message_id FROM extraction_queue
            WHERE channel_id = ? AND message_id IN ({placeholders})
            """,
            (channel_id, *message_ids),
        ) as cursor:
            rows = await cursor.fetchall()
    return {int(row[0]) for row in rows}


async def count_queued_for_guild(conn: aiosqlite.Connection, *, guild_id: int) -> int:
    """Return how many candidate messages are waiting in a guild, every channel together.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.

    Returns
    -------
    int
        Rows in the queue for that guild (Stufe 6a: "N candidates waiting").
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT COUNT(*) FROM extraction_queue WHERE guild_id = ?", (guild_id,)
        ) as cursor:
            row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def trim_held_queue(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    max_messages: int,
    oldest_allowed: datetime,
) -> int:
    """Bound one guild's held queue: drop what is too old, then the oldest over the bound.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild whose queue to bound.
    max_messages
        The most rows the guild may keep (lyvure.plans.capture.held_queue_bound).
        Must not be negative.
    oldest_allowed
        Timezone-aware; a row queued before this moment is dropped whatever
        the count.

    Returns
    -------
    int
        Rows removed.

    Raises
    ------
    ValueError
        If `max_messages` is negative or `oldest_allowed` is naive.

    Notes
    -----
    Plan limits apply to references independently of the shorter lifetime of
    message text in memory. Trim oldest first by queue time then message ID,
    in a single transaction using the same
    order a batch is read in, so what is dropped is what would have waited
    longest. The rows are a buffer, not knowledge-model data; a member's
    deletion request and purge_guild remove them as before (lyvure.db.deletion).
    """
    if max_messages < 0:
        raise ValueError(f"max_messages must not be negative, got {max_messages}")
    if oldest_allowed.tzinfo is None:
        raise ValueError(f"oldest_allowed must be timezone-aware, got {oldest_allowed!r}")
    async with connection_lock(conn):
        return await write_on_worker_locked(
            conn, lambda db: _trim(db, guild_id, max_messages, oldest_allowed)
        )


def _trim(
    db: sqlite3.Connection, guild_id: int, max_messages: int, oldest_allowed: datetime
) -> int:
    """Expire and bound both tables before the same commit.

    Notes
    -----
    Deletion triggers update both the live window and the transaction's
    count. Use the excess as a LIMIT so an ordinary append below capacity
    never sorts or walks the existing queue.
    """
    expired = db.execute(
        "DELETE FROM extraction_queue WHERE guild_id=? AND enqueued_at<?",
        (guild_id, utc_iso(oldest_allowed)),
    ).rowcount
    excess = volume_locked(db, guild_id, capture=True) - max_messages
    if excess <= 0:
        return expired
    surplus = db.execute(
        """
        DELETE FROM extraction_queue
        WHERE rowid IN (
            SELECT rowid FROM extraction_queue WHERE guild_id=?
            ORDER BY enqueued_at, message_id, rowid LIMIT ?
        )
        """,
        (guild_id, excess),
    ).rowcount
    return expired + surplus
