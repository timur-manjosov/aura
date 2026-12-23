"""Every rule by which Aura deletes data (P7a): what a member, a server, one fact or age removes.

This module is the ONLY place that deletes knowledge-model rows. CLAUDE.md's
"old facts are never deleted, only superseded" still describes normal
operation; the rules here are the deliberate exceptions the law and Discord's
Developer Terms require -- a deletion request, the clean-up after Aura leaves a
server, and rows kept no longer than needed.

Invariants every public function keeps:

- **One transaction, all or nothing.** Each runs under the connection lock in
  a single transaction; a failure rolls everything back, so no server or
  member is ever left half-deleted. A crash mid-way is the same as never
  having started, and the caller simply runs it again.
- **Dry run = the same statements, rolled back.** `dry_run=True` executes the
  identical code and returns the identical counts, then rolls back. A dry
  run's numbers are therefore exactly what the real run will remove, by
  construction rather than by a second, parallel counting query.
- **Bounded in time.** Every rule takes `before`: only data that existed then
  (or, for rows taken from a message, came from a message written by then) is
  touched. That is what lets the deletion ledger re-apply a rule at every
  start without ever deleting what arrived later -- a member's new messages
  after their request, a server's new facts after it invited Aura back.
- **Never billing.** `guild_subscriptions` and `stripe_processed_events` are not
  touched by any rule (whether and how long they must stay is a question for
  the tax advisor).
- **Never the abuse guards (Stufe 6a).** `guild_trials` and
  `guild_import_allowance` are not touched by any rule either, `purge_guild`
  included. Each holds a guild ID, timestamps and (for the import) a count --
  nothing about a member or a message -- and each exists so that a server
  cannot earn a second trial or a second free import by removing Aura,
  waiting out the purge period and inviting it back. Deleting them would undo
  exactly that protection; CLAUDE.md lists the retention among the legal
  texts' open points.
- **Counts only.** Nothing here logs or returns content.
- After a real (not dry) run the WAL is checkpointed and truncated, so the old
  page images leave the WAL file too; with `secure_delete` on, freed pages in
  the main file are zeroed.

Imports only `aura.db.connection` and `aura.db.repository`'s errors.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Final

import aiosqlite

from aura.db import fact_work
from aura.db.connection import connection_lock, utc_day, utc_iso
from aura.db.digest_state import ADVANCING
from aura.db.source_guard import actor_tag, prior_action

# Discord's epoch (2015-01-01T00:00:00Z) in milliseconds: a snowflake's top 42
# bits count milliseconds since then.
DISCORD_EPOCH_MS: Final = 1_420_070_400_000
_SNOWFLAKE_LOW_BITS: Final = 22

# The value a removed member or moderator ID is replaced with. Discord never
# issues 0 as an ID, so it cannot collide with a real one.
REMOVED_ID: Final = 0

# Tables whose rows carry a guild_id and belong to that server's data, with the
# column that says when each row came to exist and whether it points at a
# Discord message (message_id), in an order that respects every foreign key.
# Facts, candidates, backfill runs and their dependants are handled first, by
# their own helpers.
_GUILD_TABLES: Final[tuple[tuple[str, str, bool], ...]] = (
    ("proactive_signals", "created_at", True),
    ("proactive_intake", "first_seen_at", False),
    ("proactive_escalations", "escalated_at", True),
    ("extraction_queue", "enqueued_at", True),
    ("extraction_calls", "called_at", False),
    ("supersession_calls", "called_at", False),
    ("variant_calls", "called_at", False),
    ("detached_calls", "called_at", False),
    ("ask_calls", "created_at", False),
    ("proactive_posts", "posted_at", False),
    ("plan_notices", "updated_at", False),
    ("checkout_leases", "created_at", False),
    ("digest_runs", "ran_at", False),
    ("digest_config", "updated_at", False),
    ("onboarding_config", "updated_at", False),
    ("guild_locale", "updated_at", False),
    ("onboarding_sends", "sent_at", False),
    ("onboarding_daily", "updated_at", False),
    ("proactive_channel_config", "updated_at", False),
    ("extraction_channel_config", "updated_at", False),
    # Stufe 6h: knowledge care. Suggestions and verdicts naming a deleted fact
    # go with that fact (_delete_facts); these rows cover the rest of a purge.
    ("care_suggestions", "created_at", False),
    ("care_pair_verdicts", "judged_at", False),
    ("care_calls", "called_at", False),
    ("care_scan_state", "scanned_at", False),
    ("guild_departures", "left_at", False),
)

# Configuration tables that record which moderator last changed them.
_MODERATOR_COLUMNS: Final[tuple[tuple[str, str, str], ...]] = (
    ("proactive_channel_config", "updated_by_id", "updated_at"),
    ("extraction_channel_config", "updated_by_id", "updated_at"),
    ("digest_config", "updated_by_id", "updated_at"),
    ("onboarding_config", "updated_by_id", "updated_at"),
    ("guild_locale", "updated_by_id", "updated_at"),
    ("backfill_runs", "requested_by_id", "started_at"),
    ("pending_facts", "resolved_by_id", "resolved_at"),
    ("care_suggestions", "resolved_by_id", "resolved_at"),
    ("checkout_leases", "actor_user_id", "created_at"),
)

# Every table that marks a server as having data with Aura (billing excluded).
DATA_TABLES_WITH_GUILD: Final[tuple[str, ...]] = (
    "facts",
    "pending_facts",
    "backfill_runs",
    "backfill_calls",
    *(table for table, _, _ in _GUILD_TABLES if table != "guild_departures"),
)


class MemberDeletionMode(StrEnum):
    """What a member's deletion request does to the facts taken from their messages.

    DELETE_FACTS: those facts are deleted (the pre-selected choice; it matches
    Discord's wording most strictly). UNLINK: the facts stay as server
    knowledge, but their link to the member's message and the stored author are
    removed.
    """

    DELETE_FACTS = "delete_facts"
    UNLINK = "unlink"


@dataclass(frozen=True)
class DeletionCounts:
    """How many rows a rule removed or changed, per table and action.

    Attributes
    ----------
    rows
        Keys like "facts" (deleted) or "ask_calls.anonymized" (changed); only
        non-zero entries are kept.
    """

    rows: Mapping[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        """Return the number of rows touched, all tables together."""
        return sum(self.rows.values())

    def merged(self, other: DeletionCounts) -> DeletionCounts:
        """Return the sum of two counts.

        Parameters
        ----------
        other
            Counts to add.

        Returns
        -------
        DeletionCounts
            A new value; neither operand changes.
        """
        combined: Counter[str] = Counter(self.rows)
        combined.update(other.rows)
        return DeletionCounts(rows={key: value for key, value in combined.items() if value})

    def summary(self) -> str:
        """Return "table=count, ..." sorted by name, or "nothing" when empty.

        Returns
        -------
        str
            Safe to log: names of tables and numbers only.
        """
        if not self.rows:
            return "nothing"
        return ", ".join(f"{key}={value}" for key, value in sorted(self.rows.items()))


@dataclass(frozen=True)
class RetentionPolicy:
    """How long rows that exist only for a short-lived purpose are kept.

    Attributes
    ----------
    proactive_signal_days
        Diagnostic gate rows and escalation ledger rows (both point at a
        member's message).
    ask_member_id_days
        After this, an /aura-ask ledger row keeps its server and day but loses
        the member's ID.
    onboarding_send_days
        Welcome records (they name the member who joined).
    held_queue_days
        Stufe 6a: candidate messages waiting in the extraction queue (the held
        queue) are deleted after this many days; None (the default, and always
        with PLAN_TIERS_ENABLED off) leaves the queue to its batch window.
    """

    proactive_signal_days: int
    ask_member_id_days: int
    onboarding_send_days: int
    held_queue_days: int | None = None

    def __post_init__(self) -> None:
        """Refuse a period below one day: today's caps and cooldowns read today's rows."""
        for name in ("proactive_signal_days", "ask_member_id_days", "onboarding_send_days"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1 day")
        if self.held_queue_days is not None and self.held_queue_days < 1:
            raise ValueError("held_queue_days must be at least 1 day")


def latest_snowflake_at(moment: datetime) -> int:
    """Return the largest Discord snowflake that can have been created at or before a moment.

    Parameters
    ----------
    moment
        A timezone-aware instant.

    Returns
    -------
    int
        Every message ID at or below this was written at or before `moment`;
        0 for a moment before Discord's epoch.

    Raises
    ------
    ValueError
        If `moment` is naive.
    """
    if moment.tzinfo is None:
        raise ValueError("latest_snowflake_at requires a timezone-aware datetime")
    milliseconds = int(moment.timestamp()) * 1000 + moment.microsecond // 1000 - DISCORD_EPOCH_MS
    if milliseconds < 0:
        return 0
    return (milliseconds << _SNOWFLAKE_LOW_BITS) | ((1 << _SNOWFLAKE_LOW_BITS) - 1)


async def _fill_temp_ids(conn: aiosqlite.Connection, table: str, ids: Iterable[int]) -> None:
    """(Re)fill a TEMP table of IDs; part of the caller's transaction."""
    await conn.execute(f"CREATE TEMP TABLE IF NOT EXISTS {table} (id INTEGER PRIMARY KEY)")
    await conn.execute(f"DELETE FROM {table}")
    await conn.executemany(
        f"INSERT OR IGNORE INTO {table} (id) VALUES (?)", [(item,) for item in ids]
    )


async def _ids(conn: aiosqlite.Connection, sql: str, parameters: tuple[object, ...]) -> list[int]:
    async with conn.execute(sql, parameters) as cursor:
        return [row[0] for row in await cursor.fetchall()]


async def _run(
    conn: aiosqlite.Connection,
    counts: Counter[str],
    key: str,
    sql: str,
    parameters: tuple[object, ...] = (),
) -> None:
    cursor = await conn.execute(sql, parameters)
    if cursor.rowcount > 0:
        counts[key] += cursor.rowcount


async def _delete_candidates(
    conn: aiosqlite.Connection, candidate_ids: list[int], counts: Counter[str]
) -> None:
    """Delete extraction candidates and the spend rows that point at them."""
    if not candidate_ids:
        return
    await _fill_temp_ids(conn, "doomed_candidates", candidate_ids)
    await conn.execute(
        "INSERT INTO detached_calls(guild_id, purpose, called_at, call_day) "
        "SELECT guild_id, 'supersession', called_at, call_day FROM supersession_calls "
        "WHERE pending_fact_id IN (SELECT id FROM doomed_candidates)"
    )
    await _run(
        conn,
        counts,
        "supersession_calls",
        "DELETE FROM supersession_calls WHERE pending_fact_id IN (SELECT id FROM doomed_candidates)",
    )
    await _run(
        conn,
        counts,
        "pending_facts",
        "DELETE FROM pending_facts WHERE id IN (SELECT id FROM doomed_candidates)",
    )


def _replacements(
    removed: Iterable[sqlite3.Row], incoming: Iterable[sqlite3.Row]
) -> list[tuple[int | None, int]]:
    """Find the first surviving successor for every affected edge.

    Notes
    -----
    Memoize shared tails. During a walk the temporary None also terminates
    cycles. Every deleted node is visited at most once, so time and space
    are linear in the removed nodes plus the incoming edges.
    """
    next_id: dict[int, int | None] = {row[0]: row[1] for row in removed}
    resolved: dict[int, int | None] = {}
    updates: list[tuple[int | None, int]] = []
    for predecessor, first in incoming:
        target: int | None = first
        path: list[int] = []
        while target is not None and target in next_id:
            if target in resolved:
                target = resolved[target]
                break
            path.append(target)
            resolved[target] = None
            target = next_id[target]
        for node in path:
            resolved[node] = target
        updates.append((target if target != predecessor else None, predecessor))
    return updates


async def _delete_facts(
    conn: aiosqlite.Connection, fact_ids: list[int], counts: Counter[str]
) -> None:
    """Delete facts and repair everything that pointed at them.

    Notes
    -----
    A predecessor that pointed at a deleted fact is re-pointed at the first
    surviving fact further along the chain; when there is none it stays
    superseded with no successor -- it was replaced, and the replacement being
    deleted on request must not bring the outdated fact back into answers.
    Links and variants of a deleted fact go with it; a candidate that proposed
    it as "possibly the same" loses that hint (and the model's reasoning,
    which may quote it); the candidate a deleted fact was confirmed from holds
    the same sentence and is deleted. Knowledge-care suggestions and pair
    verdicts naming a deleted fact are deleted with it.
    """
    if not fact_ids:
        return
    await _fill_temp_ids(conn, "doomed_facts", fact_ids)
    async with conn.execute(
        "SELECT id, superseded_by_id FROM facts WHERE id IN (SELECT id FROM doomed_facts)"
    ) as cursor:
        removed = await cursor.fetchall()
    async with conn.execute(
        """
        SELECT id, superseded_by_id FROM facts
        WHERE superseded_by_id IN (SELECT id FROM doomed_facts)
          AND id NOT IN (SELECT id FROM doomed_facts)
        """
    ) as cursor:
        predecessors = await cursor.fetchall()
    if predecessors:
        updates = await asyncio.to_thread(_replacements, removed, predecessors)
        await conn.executemany("UPDATE facts SET superseded_by_id=? WHERE id=?", updates)
        counts["facts.successor_repointed"] += len(updates)

    await _run(
        conn,
        counts,
        "fact_links",
        """
        DELETE FROM fact_links
        WHERE fact_a_id IN (SELECT id FROM doomed_facts)
           OR fact_b_id IN (SELECT id FROM doomed_facts)
        """,
    )
    await conn.execute(
        "INSERT INTO detached_calls(guild_id, purpose, called_at, call_day) "
        "SELECT guild_id, 'variant', called_at, call_day FROM variant_calls "
        "WHERE fact_id IN (SELECT id FROM doomed_facts)"
    )
    await _run(
        conn,
        counts,
        "variant_calls",
        "DELETE FROM variant_calls WHERE fact_id IN (SELECT id FROM doomed_facts)",
    )
    await _run(
        conn,
        counts,
        "fact_variants",
        "DELETE FROM fact_variants WHERE fact_id IN (SELECT id FROM doomed_facts)",
    )
    # Stufe 6h: a care suggestion or verdict about a deleted fact goes with it
    # (its reasoning may quote the fact; its question no longer exists).
    for care_table in ("care_suggestions", "care_pair_verdicts"):
        await _run(
            conn,
            counts,
            care_table,
            f"""
            DELETE FROM {care_table}
            WHERE older_fact_id IN (SELECT id FROM doomed_facts)
               OR newer_fact_id IN (SELECT id FROM doomed_facts)
            """,
        )
    origin_candidates = await _ids(
        conn,
        "SELECT id FROM pending_facts WHERE confirmed_fact_id IN (SELECT id FROM doomed_facts)",
        (),
    )
    await _delete_candidates(conn, origin_candidates, counts)
    await _run(
        conn,
        counts,
        "pending_facts.hint_cleared",
        """
        UPDATE pending_facts
        SET similar_fact_id = NULL, similar_fact_score = NULL,
            relationship = NULL, relationship_reasoning = NULL
        WHERE similar_fact_id IN (SELECT id FROM doomed_facts)
        """,
    )
    await conn.execute(
        "DELETE FROM care_scan_state WHERE guild_id IN (SELECT guild_id FROM facts WHERE id IN (SELECT id FROM doomed_facts))"
    )
    await _run(conn, counts, "facts", "DELETE FROM facts WHERE id IN (SELECT id FROM doomed_facts)")


async def _finish(conn: aiosqlite.Connection, *, dry_run: bool, changed: bool) -> None:
    """Commit and clear the WAL when something changed, or roll back a dry run."""
    if dry_run:
        await conn.rollback()
        return
    # No identifiers from the transaction should outlive the caller's lock.
    for table in ("doomed_candidates", "doomed_facts", "doomed_runs"):
        await conn.execute(f"DROP TABLE IF EXISTS temp.{table}")
    retired = await fact_work.detached_locked(conn) if changed else ()
    await conn.commit()
    for task in retired:
        if not task.cancelling():
            task.cancel()
    if changed:
        await checkpoint_erasure(conn)


async def checkpoint_erasure(conn: aiosqlite.Connection) -> None:
    """Require a successful WAL truncation before acknowledging erasure.

    Notes
    -----
    A reader can pin old page images even after COMMIT. The durable intent
    remains pending on failure. Replay retries this step even with zero rows.
    """
    [(busy, _, _)] = await conn.execute_fetchall("PRAGMA wal_checkpoint(TRUNCATE)")
    if busy:
        raise RuntimeError("Erasure checkpoint pending. Close long-lived readers and retry.")


async def forget_member(
    conn: aiosqlite.Connection,
    *,
    user_id: int,
    guild_id: int | None,
    mode: MemberDeletionMode,
    before: datetime,
    dry_run: bool = False,
) -> DeletionCounts:
    """Remove what Aura holds about one Discord user, in one server or in all of them.

    Parameters
    ----------
    conn
        Open database connection.
    user_id
        The member. Must be a real ID (> 0).
    guild_id
        The one server to act in, or None for every server.
    mode
        What happens to facts taken from their messages.
    before
        Only rows from before this moment (for message-derived rows: from a
        message written by then) are touched.
    dry_run
        Count without changing anything.

    Returns
    -------
    DeletionCounts
        What was (or, in a dry run, would be) deleted or changed.

    Raises
    ------
    ValueError
        If `user_id` is not positive.

    Notes
    -----
    Always, whatever the mode: candidates from their messages and their
    messages still waiting in the extraction queue are deleted; their ID on
    /aura-ask counters becomes 0 (the server's counts stay); their welcome
    records are deleted; where they appear as the moderator who changed a
    setting, ran a backfill or resolved a candidate, the ID becomes 0.
    Facts whose author was never looked up (NULL) or could not be (0) are not
    matched -- run the author lookup before enabling deletion.
    """
    if user_id <= 0:
        raise ValueError("user_id must be a real Discord ID")
    scope = "" if guild_id is None else " AND guild_id = ?"
    scope_params: tuple[object, ...] = () if guild_id is None else (guild_id,)
    newest_message = latest_snowflake_at(before)
    moment = utc_iso(before)
    counts: Counter[str] = Counter()

    async with connection_lock(conn):
        try:
            await conn.execute("BEGIN IMMEDIATE")
            fact_ids = await _ids(
                conn,
                "SELECT id FROM facts WHERE source_author_id = ? AND message_id > 0 "
                f"AND message_id <= ?{scope}",
                (user_id, newest_message, *scope_params),
            )
            if mode is MemberDeletionMode.DELETE_FACTS:
                await _delete_facts(conn, fact_ids, counts)
            elif fact_ids:
                await _fill_temp_ids(conn, "doomed_facts", fact_ids)
                await _run(
                    conn,
                    counts,
                    "facts.unlinked",
                    """
                    UPDATE facts SET channel_id = 0, message_id = 0, source_author_id = NULL
                    WHERE id IN (SELECT id FROM doomed_facts)
                    """,
                )
            candidate_ids = await _ids(
                conn,
                "SELECT id FROM pending_facts WHERE source_author_id = ? AND message_id > 0 "
                f"AND message_id <= ?{scope}",
                (user_id, newest_message, *scope_params),
            )
            await _delete_candidates(conn, candidate_ids, counts)
            await _run(
                conn,
                counts,
                "extraction_queue",
                f"DELETE FROM extraction_queue WHERE author_id = ? AND message_id <= ?{scope}",
                (user_id, newest_message, *scope_params),
            )
            await _run(
                conn,
                counts,
                "ask_calls.anonymized",
                f"UPDATE ask_calls SET user_id = {REMOVED_ID} "
                f"WHERE user_id = ? AND created_at <= ?{scope}",
                (user_id, moment, *scope_params),
            )
            await _run(
                conn,
                counts,
                "onboarding_sends",
                f"DELETE FROM onboarding_sends WHERE user_id = ? AND sent_at <= ?{scope}",
                (user_id, moment, *scope_params),
            )
            await _detach_diagnostics(
                conn, counts, guild_id=guild_id, user_id=user_id, newest_message=newest_message
            )
            for table, id_column, time_column in _MODERATOR_COLUMNS:
                await _run(
                    conn,
                    counts,
                    f"{table}.{id_column}_removed",
                    f"UPDATE {table} SET {id_column} = {REMOVED_ID} "
                    f"WHERE {id_column} = ? AND {time_column} <= ?{scope}",
                    (user_id, moment, *scope_params),
                )
            await _finish(conn, dry_run=dry_run, changed=bool(counts))
        except BaseException:
            await conn.rollback()
            raise
    return DeletionCounts(rows=dict(counts))


async def purge_guild(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    before: datetime,
    dry_run: bool = False,
) -> DeletionCounts:
    """Delete everything Aura holds for one server, except its billing records.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    before
        Only rows that existed by then -- or, for rows taken from a message,
        whose message was written by then -- are deleted.
    dry_run
        Count without changing anything.

    Returns
    -------
    DeletionCounts
        What was (or would be) deleted.

    Notes
    -----
    Used for the clean-up after Aura left a server, for a server admin's own
    request, and for the operator. The guild's departure mark (if any, and if
    it predates `before`) goes too, so a purged server is no longer "pending".
    """
    newest_message = latest_snowflake_at(before)
    moment = utc_iso(before)
    counts: Counter[str] = Counter()

    async with connection_lock(conn):
        try:
            await conn.execute("BEGIN IMMEDIATE")
            fact_ids = await _ids(
                conn,
                "SELECT id FROM facts WHERE guild_id = ? "
                "AND (created_at <= ? OR (message_id > 0 AND message_id <= ?))",
                (guild_id, moment, newest_message),
            )
            await _delete_facts(conn, fact_ids, counts)
            candidate_ids = await _ids(
                conn,
                "SELECT id FROM pending_facts WHERE guild_id = ? "
                "AND (created_at <= ? OR (message_id > 0 AND message_id <= ?))",
                (guild_id, moment, newest_message),
            )
            await _delete_candidates(conn, candidate_ids, counts)
            run_ids = await _ids(
                conn,
                "SELECT id FROM backfill_runs WHERE guild_id = ? AND started_at <= ?",
                (guild_id, moment),
            )
            await _fill_temp_ids(conn, "doomed_runs", run_ids)
            await _run(
                conn,
                counts,
                "backfill_calls",
                """
                DELETE FROM backfill_calls
                WHERE run_id IN (SELECT id FROM doomed_runs)
                   OR (guild_id = ? AND called_at <= ?)
                """,
                (guild_id, moment),
            )
            await _run(
                conn,
                counts,
                "backfill_runs",
                "DELETE FROM backfill_runs WHERE id IN (SELECT id FROM doomed_runs)",
            )
            for table, time_column, has_message in _GUILD_TABLES:
                if has_message:
                    condition = (
                        f"guild_id = ? AND ({time_column} <= ? "
                        "OR (message_id > 0 AND message_id <= ?))"
                    )
                    parameters: tuple[object, ...] = (guild_id, moment, newest_message)
                else:
                    condition = f"guild_id = ? AND {time_column} <= ?"
                    parameters = (guild_id, moment)
                await _run(
                    conn, counts, table, f"DELETE FROM {table} WHERE {condition}", parameters
                )
            await _finish(conn, dry_run=dry_run, changed=bool(counts))
        except BaseException:
            await conn.rollback()
            raise
    return DeletionCounts(rows=dict(counts))


async def forget_fact(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    fact_id: int,
    created_at: str | None = None,
    source_message_id: int | None = None,
    candidate_id: int | None = None,
    dry_run: bool = False,
) -> DeletionCounts:
    """Delete one fact for good, repairing its chain and links.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server the fact must belong to; another server's fact is never
        matched.
    fact_id
        The fact.
    created_at
        When given, the fact must also carry exactly this timestamp -- how the
        ledger re-applies the deletion without ever hitting a different fact
        that later reused the ID in a restored backup.
    source_message_id, candidate_id
        When replaying an older snapshot, also remove the original pending
        decision and withdraw the source from any unfinished batch.
    dry_run
        Count without changing anything.

    Returns
    -------
    DeletionCounts
        Empty when no such fact exists (already deleted, wrong server).
    """
    counts: Counter[str] = Counter()
    sql = "SELECT id FROM facts WHERE id = ? AND guild_id = ?"
    parameters: tuple[object, ...] = (fact_id, guild_id)
    if created_at is not None:
        sql += " AND created_at = ?"
        parameters = (*parameters, created_at)
    async with connection_lock(conn):
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await _delete_facts(conn, await _ids(conn, sql, parameters), counts)
            if source_message_id:
                await _run(
                    conn,
                    counts,
                    "extraction_queue",
                    "DELETE FROM extraction_queue WHERE guild_id=? AND message_id=?",
                    (guild_id, source_message_id),
                )
                if candidate_id:
                    original = await _ids(
                        conn,
                        "SELECT id FROM pending_facts WHERE guild_id=? AND id=? AND message_id=? "
                        "AND confirmed_fact_id IS NULL",
                        (guild_id, candidate_id, source_message_id),
                    )
                    await _delete_candidates(conn, original, counts)
            await _finish(conn, dry_run=dry_run, changed=bool(counts))
        except BaseException:
            await conn.rollback()
            raise
    return DeletionCounts(rows=dict(counts))


# Operational counters only. Always longer than a monthly billing window.
OPERATION_HISTORY_DAYS: Final = 90
_CALL_HISTORY: Final = (
    "ask_calls",
    "backfill_calls",
    "variant_calls",
    "supersession_calls",
    "extraction_calls",
    "detached_calls",
    "care_calls",
)


async def apply_retention(
    conn: aiosqlite.Connection,
    *,
    now: datetime,
    policy: RetentionPolicy,
    dry_run: bool = False,
) -> DeletionCounts:
    """Remove rows whose purpose has passed.

    Parameters
    ----------
    conn
        Open database connection.
    now
        The current moment (timezone-aware).
    policy
        The periods.
    dry_run
        Count without changing anything.

    Returns
    -------
    DeletionCounts
        What was (or would be) removed or anonymized.

    Notes
    -----
    The /aura-ask rows keep their server and day after losing the member ID:
    the counts per server are what later plan limits and cost reviews need,
    and the member's share only ever matters for today's per-member cap.
    """
    signals_before = utc_iso(now - timedelta(days=policy.proactive_signal_days))
    ask_before = utc_iso(now - timedelta(days=policy.ask_member_id_days))
    onboarding_before = utc_iso(now - timedelta(days=policy.onboarding_send_days))
    history_before = utc_iso(now - timedelta(days=OPERATION_HISTORY_DAYS))
    current_month = utc_day(now)[:7] + "-01"
    counts: Counter[str] = Counter()

    async def expire(
        table: str,
        condition: str,
        parameters: tuple[object, ...],
        *,
        replacement: str | None = None,
    ) -> None:
        key = table if replacement is None else table + ".anonymized"
        if dry_run:
            [(count,)] = await conn.execute_fetchall(
                f"SELECT COUNT(*) FROM {table} WHERE {condition}", parameters
            )
            if count:
                counts[key] += count
            return
        operation = (
            f"DELETE FROM {table}" if replacement is None else f"UPDATE {table} SET {replacement}"
        )
        await _run(conn, counts, key, f"{operation} WHERE {condition}", parameters)

    async with connection_lock(conn):
        try:
            await conn.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
            await expire("checkout_leases", "expires_at<=?", (int(now.timestamp()),))
            await expire("proactive_signals", "created_at<?", (signals_before,))
            # A short diagnostics window must not refund monthly costs.
            await expire(
                "proactive_escalations",
                "escalated_at<? AND escalation_day<?",
                (signals_before, current_month),
            )
            await expire(
                "proactive_escalations",
                "escalated_at<? AND escalation_day>=? AND (actor_tag IS NOT NULL OR message_id>0 OR channel_id!=0)",
                (signals_before, current_month),
                replacement="message_id=-id,actor_tag=NULL,channel_id=0",
            )
            await expire("proactive_intake", "day<?", (signals_before[:10],))
            await expire(
                "ask_calls",
                f"created_at<? AND user_id!={REMOVED_ID} AND call_day>=?",
                (ask_before, history_before[:10]),
                replacement=f"user_id={REMOVED_ID}",
            )
            await expire("onboarding_sends", "sent_at<?", (onboarding_before,))
            await expire("onboarding_daily", "day<?", (utc_day(now),))
            if policy.held_queue_days is not None:
                await expire(
                    "extraction_queue",
                    "enqueued_at<?",
                    (utc_iso(now - timedelta(days=policy.held_queue_days)),),
                )

            # Hard accounting and replay state never enter this list.
            day = history_before[:10]
            for table in _CALL_HISTORY:
                await expire(table, "call_day<?", (day,))
            await expire("proactive_posts", "post_day<?", (day,))
            await expire(
                "backfill_runs",
                "state IN ('completed','cancelled','failed') AND updated_at<? "
                "AND NOT EXISTS (SELECT 1 FROM backfill_calls WHERE run_id=backfill_runs.id AND call_day>=?)",
                (history_before, day),
            )
            # Retain both the latest outcome and the most recent window
            # boundary, including an uncertain handoff after a restart.
            await expire(
                "digest_runs",
                f"""ran_at<? AND id IS NOT (
                    SELECT id FROM digest_runs d WHERE d.guild_id=digest_runs.guild_id ORDER BY id DESC LIMIT 1
                ) AND id IS NOT (
                    SELECT id FROM digest_runs d WHERE d.guild_id=digest_runs.guild_id AND {ADVANCING}
                    ORDER BY covered_until DESC, id DESC LIMIT 1
                )""",
                (history_before,),
            )
            await _finish(conn, dry_run=dry_run, changed=bool(counts))
        except BaseException:
            await conn.rollback()
            raise
    return DeletionCounts(rows=dict(counts))


async def guilds_with_data(conn: aiosqlite.Connection) -> set[int]:
    """Return every server that has any non-billing row.

    Parameters
    ----------
    conn
        Open database connection.

    Returns
    -------
    set[int]
        Guild IDs. A server known only from a subscription row is not in it.
    """
    union = " UNION ".join(f"SELECT guild_id FROM {table}" for table in DATA_TABLES_WITH_GUILD)
    async with connection_lock(conn), conn.execute(union) as cursor:
        return {row[0] for row in await cursor.fetchall()}


async def withdraw_capture(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    user_id: int,
    before: datetime,
) -> DeletionCounts:
    """Withdraw queued sources when the member changes automatic processing.

    Notes
    -----
    Confirmed knowledge is a separate choice. This operation never silently
    destroys server facts, moderator decisions or purchased allowances.
    """
    counts: Counter[str] = Counter()
    async with connection_lock(conn):
        try:
            await conn.execute("BEGIN IMMEDIATE")
            await _run(
                conn,
                counts,
                "extraction_queue",
                "DELETE FROM extraction_queue WHERE guild_id=? AND author_id=? AND message_id<=?",
                (guild_id, user_id, latest_snowflake_at(before)),
            )
            await _finish(conn, dry_run=False, changed=bool(counts))
        except BaseException:
            await conn.rollback()
            raise
    return DeletionCounts(rows=dict(counts))


async def _detach_diagnostics(
    conn: aiosqlite.Connection,
    counts: Counter[str],
    *,
    guild_id: int | None,
    user_id: int,
    newest_message: int,
) -> None:
    """Remove identifiable decisions without giving back paid escalation slots.

    Notes
    -----
    A member lookup uses independent scoped tags and never persists a list
    of memberships. Legacy rows lack an author. Retain their aggregate data
    and remove links in the requested scope when attribution is impossible.
    """
    if actor_tag(conn, guild_id or 0, user_id) is None:
        return
    if guild_id is None:
        guilds = await _ids(
            conn,
            "SELECT guild_id FROM proactive_signals UNION SELECT guild_id FROM proactive_escalations",
            (),
        )
    else:
        guilds = [guild_id]
    if not guilds:
        return
    await conn.execute(
        "CREATE TEMP TABLE IF NOT EXISTS departing_actors (guild INTEGER PRIMARY KEY, tag BLOB NOT NULL)"
    )
    await conn.executemany(
        "INSERT INTO departing_actors VALUES (?,?)",
        ((guild, actor_tag(conn, guild, user_id)) for guild in guilds),
    )
    predicate = (
        " WHERE message_id BETWEEN 1 AND ? AND guild_id IN (SELECT guild FROM departing_actors) "
        "AND (actor_tag IS NULL OR actor_tag=(SELECT tag FROM departing_actors WHERE guild=guild_id))"
    )
    await _run(
        conn,
        counts,
        "proactive_signals",
        "DELETE FROM proactive_signals" + predicate + " AND actor_tag IS NOT NULL",
        (newest_message,),
    )
    for table in ("proactive_signals", "proactive_escalations"):
        await _run(
            conn,
            counts,
            table + ".anonymized",
            f"UPDATE {table} SET message_id=-id,actor_tag=NULL" + predicate,
            (newest_message,),
        )
    await conn.execute("DELETE FROM departing_actors")


async def resolve_source_author(
    conn: aiosqlite.Connection, *, channel_id: int, message_id: int, author_id: int
) -> None:
    """Resolve legacy ownership and apply earlier choices in the same transaction.

    Notes
    -----
    Never expose an intermediate attributed row. The first matching choice
    wins because unlinking already ended that source association permanently.
    """
    counts: Counter[str] = Counter()
    async with connection_lock(conn):
        try:
            await conn.execute("BEGIN IMMEDIATE")
            guilds = await _ids(
                conn,
                "SELECT guild_id FROM facts WHERE channel_id=? AND message_id=? AND source_author_id IS NULL "
                "UNION SELECT guild_id FROM pending_facts WHERE channel_id=? AND message_id=? AND source_author_id IS NULL",
                (channel_id, message_id, channel_id, message_id),
            )
            where = (
                " WHERE guild_id=? AND channel_id=? AND message_id=? AND source_author_id IS NULL"
            )
            for guild in guilds:
                params = (guild, channel_id, message_id)
                mode = await prior_action(conn, guild, message_id, author_id) if author_id else None
                if mode is None:
                    for table in ("facts", "pending_facts"):
                        await conn.execute(
                            f"UPDATE {table} SET source_author_id=?" + where, (author_id, *params)
                        )
                    continue
                if mode == MemberDeletionMode.DELETE_FACTS:
                    await _delete_facts(
                        conn, await _ids(conn, "SELECT id FROM facts" + where, params), counts
                    )
                else:
                    await _run(
                        conn,
                        counts,
                        "facts.unlinked",
                        "UPDATE facts SET channel_id=0,message_id=0" + where,
                        params,
                    )
                await _delete_candidates(
                    conn, await _ids(conn, "SELECT id FROM pending_facts" + where, params), counts
                )
            await _finish(conn, dry_run=False, changed=bool(counts))
        except BaseException:
            await conn.rollback()
            raise


async def member_counts(
    conn: aiosqlite.Connection, *, guild_id: int, user_id: int
) -> dict[str, int]:
    """Count the caller's attributable records without selecting message bodies.

    Notes
    -----
    A single SQL statement supplies a consistent snapshot. Use the same
    moderator columns as erasure. Display billing separately as a retained
    category. The recovery ledger counts its own entries.
    """
    categories = {
        "facts": (("facts", "source_author_id"),),
        "candidates": (("pending_facts", "source_author_id"),),
        "waiting": (("extraction_queue", "author_id"),),
        "asks": (("ask_calls", "user_id"),),
        "welcomes": (("onboarding_sends", "user_id"),),
        "diagnostics": (("proactive_signals", "actor_tag"), ("proactive_escalations", "actor_tag")),
        "actions": tuple((table, column) for table, column, _ in _MODERATOR_COLUMNS),
        "billing": (("guild_subscriptions", "purchaser_user_id"),),
    }
    groups = []
    for references in categories.values():
        parts = []
        for table, column in references:
            key = "tag" if column == "actor_tag" else "user"
            parts.append(
                f"(SELECT count(*) FROM {table} WHERE guild_id=:guild AND {column}=:{key})"
            )
        groups.append("+".join(parts))
    async with connection_lock(conn):
        [row] = await conn.execute_fetchall(
            "SELECT " + ",".join(groups),
            {"guild": guild_id, "user": user_id, "tag": actor_tag(conn, guild_id, user_id)},
        )
    return dict(zip(categories, row, strict=True))
