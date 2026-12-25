"""Every rule by which Lyvure deletes data (P7a): what a member, a server, one fact or age removes.

This module is the ONLY place that deletes knowledge-model rows. CLAUDE.md's
"old facts are never deleted, only superseded" still describes normal
operation; the rules here are the deliberate exceptions the law and Discord's
Developer Terms require -- a deletion request, the clean-up after Lyvure leaves a
server, and rows kept no longer than needed.

Invariants every public function keeps:

- **One transaction, all or nothing.** Each runs under the connection lock in
  a single transaction; a failure rolls everything back, so no server or
  member is ever left half-deleted. A crash mid-way is the same as never
  having started, and the caller simply runs it again.
- **Dry runs.** Member, fact and server reports execute the same statements
  and roll back. Retention uses read-only counts with the same predicates.
- **Bounded in time.** Every rule takes `before`: only data that existed then
  (or, for rows taken from a message, came from a message written by then) is
  touched. That is what lets the deletion ledger re-apply a rule at every
  start without ever deleting what arrived later -- a member's new messages
  after their request, a server's new facts after it invited Lyvure back.
- **Never billing.** `guild_subscriptions` and `stripe_processed_events` are not
  touched by any rule (whether and how long they must stay is a question for
  the tax advisor).
- **Never the abuse guards (Stufe 6a).** `guild_trials` and
  `guild_import_allowance` are not touched by any rule either, `purge_guild`
  included. Each holds a guild ID, timestamps and (for the import) a count --
  nothing about a member or a message -- and each exists so that a server
  cannot earn a second trial or a second free import by removing Lyvure,
  waiting out the purge period and inviting it back. Deleting them would undo
  exactly that protection; CLAUDE.md lists the retention among the legal
  texts' open points.
- **Counts only.** Nothing here logs or returns content.
- After a real (not dry) run the WAL is checkpointed and truncated, so the old
  page images leave the WAL file too; with `secure_delete` on, freed pages in
  the main file are zeroed.

A single driver job performs the SQL for each rule. Only counts return to the loop.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Final, Literal

import aiosqlite

from lyvure.db import fact_work
from lyvure.db.connection import (
    connection_lock,
    staged_transaction_locked,
    utc_day,
    utc_iso,
    write_through,
)
from lyvure.db.digest_state import ADVANCING
from lyvure.db.source_guard import SourcePolicy, actor_tag, source_policy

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

# Every table that marks a server as having data with Lyvure (billing excluded).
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
        After this, a /lyvure-ask ledger row keeps its server and day but loses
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


@dataclass(frozen=True, slots=True, repr=False)
class _Selection:
    """A trusted ID query and its bound parameters. Materialize only in memory."""

    sql: str
    parameters: tuple[object, ...] = ()

    def fill(
        self,
        db: sqlite3.Connection,
        table: Literal["doomed_facts", "doomed_candidates", "doomed_runs"],
    ) -> bool:
        """Stage a set in one statement regardless of its size.

        Notes
        -----
        These connection-local tables are empty after a rollback and
        dropped before commit. No ID list crosses the worker boundary.
        """
        db.execute(f"CREATE TEMP TABLE IF NOT EXISTS {table} (id INTEGER PRIMARY KEY)")
        db.execute(f"DELETE FROM {table}")
        selected = db.execute(f"INSERT OR IGNORE INTO {table}(id) {self.sql}", self.parameters)
        return selected.rowcount > 0


def _run(
    conn: sqlite3.Connection,
    counts: Counter[str],
    key: str,
    sql: str,
    parameters: tuple[object, ...] = (),
) -> None:
    cursor = conn.execute(sql, parameters)
    if cursor.rowcount > 0:
        counts[key] += cursor.rowcount


def _delete_candidates(
    conn: sqlite3.Connection, candidate_ids: _Selection, counts: Counter[str]
) -> None:
    """Delete extraction candidates and the spend rows that point at them."""
    if not candidate_ids.fill(conn, "doomed_candidates"):
        return
    conn.execute(
        "INSERT INTO detached_calls(guild_id, purpose, called_at, call_day) "
        "SELECT guild_id, 'supersession', called_at, call_day FROM supersession_calls "
        "WHERE pending_fact_id IN (SELECT id FROM doomed_candidates)"
    )
    _run(
        conn,
        counts,
        "supersession_calls",
        "DELETE FROM supersession_calls WHERE pending_fact_id IN (SELECT id FROM doomed_candidates)",
    )
    _run(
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


def _delete_facts(conn: sqlite3.Connection, fact_ids: _Selection, counts: Counter[str]) -> None:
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
    if not fact_ids.fill(conn, "doomed_facts"):
        return
    predecessors = conn.execute(
        """
        SELECT id, superseded_by_id FROM facts
        WHERE superseded_by_id IN (SELECT id FROM doomed_facts)
          AND id NOT IN (SELECT id FROM doomed_facts)
        """
    ).fetchall()
    if predecessors:
        removed = conn.execute(
            "SELECT id, superseded_by_id FROM facts WHERE id IN (SELECT id FROM doomed_facts)"
        )
        updates = _replacements(removed, predecessors)
        conn.executemany("UPDATE facts SET superseded_by_id=? WHERE id=?", updates)
        counts["facts.successor_repointed"] += len(updates)

    _run(
        conn,
        counts,
        "fact_links",
        """
        DELETE FROM fact_links
        WHERE fact_a_id IN (SELECT id FROM doomed_facts)
           OR fact_b_id IN (SELECT id FROM doomed_facts)
        """,
    )
    conn.execute(
        "INSERT INTO detached_calls(guild_id, purpose, called_at, call_day) "
        "SELECT guild_id, 'variant', called_at, call_day FROM variant_calls "
        "WHERE fact_id IN (SELECT id FROM doomed_facts)"
    )
    _run(
        conn,
        counts,
        "variant_calls",
        "DELETE FROM variant_calls WHERE fact_id IN (SELECT id FROM doomed_facts)",
    )
    _run(
        conn,
        counts,
        "fact_variants",
        "DELETE FROM fact_variants WHERE fact_id IN (SELECT id FROM doomed_facts)",
    )
    # Stufe 6h: a care suggestion or verdict about a deleted fact goes with it
    # (its reasoning may quote the fact; its question no longer exists).
    for care_table in ("care_suggestions", "care_pair_verdicts"):
        _run(
            conn,
            counts,
            care_table,
            f"""
            DELETE FROM {care_table}
            WHERE older_fact_id IN (SELECT id FROM doomed_facts)
               OR newer_fact_id IN (SELECT id FROM doomed_facts)
            """,
        )
    origin_candidates = _Selection(
        "SELECT id FROM pending_facts WHERE confirmed_fact_id IN (SELECT id FROM doomed_facts)",
        (),
    )
    _delete_candidates(conn, origin_candidates, counts)
    _run(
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
    conn.execute(
        "DELETE FROM care_scan_state WHERE guild_id IN (SELECT guild_id FROM facts WHERE id IN (SELECT id FROM doomed_facts))"
    )
    _run(conn, counts, "facts", "DELETE FROM facts WHERE id IN (SELECT id FROM doomed_facts)")


async def _apply(
    conn: aiosqlite.Connection,
    operation: Callable[[sqlite3.Connection, Counter[str]], None],
    *,
    dry_run: bool,
    read_only: bool = False,
) -> DeletionCounts:
    """Run a complete rule on the driver and publish only a committed result.

    Notes
    -----
    One worker request covers selection, chain repair and all affected tables.
    Only the owning loop inspects or cancels background tasks. Keep the
    operation lock through rollback or the final WAL checkpoint. A checkpoint
    error after commit leaves the durable intent pending for replay.
    """

    def stage(db: sqlite3.Connection) -> DeletionCounts:
        counts: Counter[str] = Counter()
        operation(db, counts)
        if not dry_run:
            for table in ("doomed_candidates", "doomed_facts", "doomed_runs"):
                db.execute(f"DROP TABLE IF EXISTS temp.{table}")
        return DeletionCounts(rows=dict(counts))

    async def publish() -> DeletionCounts:
        async with staged_transaction_locked(
            conn, stage, immediate=not read_only, dry_run=dry_run
        ) as counts:
            changed = not dry_run and bool(counts.total)
            retired = await fact_work.detached_locked(conn) if changed else ()
        for task in retired:
            if not task.cancelling():
                task.cancel()
        if changed:
            await checkpoint_erasure(conn)
        return counts

    async with connection_lock(conn):
        return await write_through(publish())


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
    origins: str | None = None,
    dry_run: bool = False,
) -> DeletionCounts:
    """Remove what Lyvure holds about one Discord user, in one server or in all of them.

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
    origins
        Journaled pairs of server and message IDs for sources whose author
        was absent in an older backup. Only unresolved rows in scope match.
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
    /lyvure-ask counters becomes 0 (the server's counts stay); their welcome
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
    policy = source_policy(conn)

    def affected(table: str) -> _Selection:
        sql = (
            f"SELECT id FROM {table} WHERE source_author_id=? AND message_id BETWEEN 1 AND ?{scope}"
        )
        params: tuple[object, ...] = (user_id, newest_message, *scope_params)
        if origins:
            sql += f"""
                UNION ALL SELECT id FROM {table} WHERE source_author_id IS NULL
                AND message_id BETWEEN 1 AND ?{scope}
                AND (guild_id,message_id) IN (
                    SELECT json_extract(value,'$[0]'),json_extract(value,'$[1]') FROM json_each(?)
                )
            """
            params = (*params, newest_message, *scope_params, origins)
        return _Selection(sql, params)

    def apply(db: sqlite3.Connection, counts: Counter[str]) -> None:
        fact_ids = affected("facts")
        if mode is MemberDeletionMode.DELETE_FACTS:
            _delete_facts(db, fact_ids, counts)
        elif fact_ids.fill(db, "doomed_facts"):
            _run(
                db,
                counts,
                "facts.unlinked",
                """
                UPDATE facts SET channel_id = 0, message_id = 0, source_author_id = NULL, author_looked_up = 0
                WHERE id IN (SELECT id FROM doomed_facts)
                """,
            )
        candidate_ids = affected("pending_facts")
        _delete_candidates(db, candidate_ids, counts)
        _run(
            db,
            counts,
            "extraction_queue",
            f"DELETE FROM extraction_queue WHERE author_id = ? AND message_id <= ?{scope}",
            (user_id, newest_message, *scope_params),
        )
        _run(
            db,
            counts,
            "ask_calls.anonymized",
            f"UPDATE ask_calls SET user_id = {REMOVED_ID} "
            f"WHERE user_id = ? AND created_at <= ?{scope}",
            (user_id, moment, *scope_params),
        )
        _run(
            db,
            counts,
            "onboarding_sends",
            f"DELETE FROM onboarding_sends WHERE user_id = ? AND sent_at <= ?{scope}",
            (user_id, moment, *scope_params),
        )
        _detach_diagnostics(
            db,
            counts,
            policy=policy,
            guild_id=guild_id,
            user_id=user_id,
            newest_message=newest_message,
        )
        for table, id_column, time_column in _MODERATOR_COLUMNS:
            _run(
                db,
                counts,
                f"{table}.{id_column}_removed",
                f"UPDATE {table} SET {id_column} = {REMOVED_ID} "
                f"WHERE {id_column} = ? AND {time_column} <= ?{scope}",
                (user_id, moment, *scope_params),
            )

    return await _apply(conn, apply, dry_run=dry_run)


async def purge_guild(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    before: datetime,
    dry_run: bool = False,
) -> DeletionCounts:
    """Delete everything Lyvure holds for one server, except its billing records.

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
    Used for the clean-up after Lyvure left a server, for a server admin's own
    request, and for the operator. The guild's departure mark (if any, and if
    it predates `before`) goes too, so a purged server is no longer "pending".
    """
    newest_message = latest_snowflake_at(before)
    moment = utc_iso(before)

    def apply(db: sqlite3.Connection, counts: Counter[str]) -> None:
        fact_ids = _Selection(
            "SELECT id FROM facts WHERE guild_id = ? "
            "AND (created_at <= ? OR (message_id > 0 AND message_id <= ?))",
            (guild_id, moment, newest_message),
        )
        _delete_facts(db, fact_ids, counts)
        candidate_ids = _Selection(
            "SELECT id FROM pending_facts WHERE guild_id = ? "
            "AND (created_at <= ? OR (message_id > 0 AND message_id <= ?))",
            (guild_id, moment, newest_message),
        )
        _delete_candidates(db, candidate_ids, counts)
        run_ids = _Selection(
            "SELECT id FROM backfill_runs WHERE guild_id = ? AND started_at <= ?",
            (guild_id, moment),
        )
        run_ids.fill(db, "doomed_runs")
        _run(
            db,
            counts,
            "backfill_calls",
            """
            DELETE FROM backfill_calls
            WHERE run_id IN (SELECT id FROM doomed_runs)
               OR (guild_id = ? AND called_at <= ?)
            """,
            (guild_id, moment),
        )
        _run(
            db,
            counts,
            "backfill_runs",
            "DELETE FROM backfill_runs WHERE id IN (SELECT id FROM doomed_runs)",
        )
        for table, time_column, has_message in _GUILD_TABLES:
            if has_message:
                condition = (
                    f"guild_id = ? AND ({time_column} <= ? OR (message_id > 0 AND message_id <= ?))"
                )
                parameters: tuple[object, ...] = (guild_id, moment, newest_message)
            else:
                condition = f"guild_id = ? AND {time_column} <= ?"
                parameters = (guild_id, moment)
            _run(db, counts, table, f"DELETE FROM {table} WHERE {condition}", parameters)

    return await _apply(conn, apply, dry_run=dry_run)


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
    sql = "SELECT id FROM facts WHERE id = ? AND guild_id = ?"
    parameters: tuple[object, ...] = (fact_id, guild_id)
    if created_at is not None:
        sql += " AND created_at = ?"
        parameters = (*parameters, created_at)

    def apply(db: sqlite3.Connection, counts: Counter[str]) -> None:
        _delete_facts(db, _Selection(sql, parameters), counts)
        if source_message_id:
            _run(
                db,
                counts,
                "extraction_queue",
                "DELETE FROM extraction_queue WHERE guild_id=? AND message_id=?",
                (guild_id, source_message_id),
            )
            if candidate_id:
                original = _Selection(
                    "SELECT id FROM pending_facts WHERE guild_id=? AND id=? AND message_id=? "
                    "AND confirmed_fact_id IS NULL",
                    (guild_id, candidate_id, source_message_id),
                )
                _delete_candidates(db, original, counts)

    return await _apply(conn, apply, dry_run=dry_run)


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
    The /lyvure-ask rows keep their server and day after losing the member ID:
    the counts per server are what later plan limits and cost reviews need,
    and the member's share only ever matters for today's per-member cap.
    """
    signals_before = utc_iso(now - timedelta(days=policy.proactive_signal_days))
    ask_before = utc_iso(now - timedelta(days=policy.ask_member_id_days))
    onboarding_before = utc_iso(now - timedelta(days=policy.onboarding_send_days))
    history_before = utc_iso(now - timedelta(days=OPERATION_HISTORY_DAYS))
    current_month = utc_day(now)[:7] + "-01"

    def apply(db: sqlite3.Connection, counts: Counter[str]) -> None:
        def expire(
            table: str,
            condition: str,
            parameters: tuple[object, ...],
            *,
            replacement: str | None = None,
        ) -> None:
            key = table if replacement is None else table + ".anonymized"
            if dry_run:
                (count,) = db.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE {condition}", parameters
                ).fetchone()
                if count:
                    counts[key] += count
                return
            operation = (
                f"DELETE FROM {table}"
                if replacement is None
                else f"UPDATE {table} SET {replacement}"
            )
            _run(db, counts, key, f"{operation} WHERE {condition}", parameters)

        expire("checkout_leases", "expires_at<=?", (int(now.timestamp()),))
        expire("proactive_signals", "created_at<?", (signals_before,))
        # A short diagnostics window must not refund monthly costs.
        expire(
            "proactive_escalations",
            "escalated_at<? AND escalation_day<?",
            (signals_before, current_month),
        )
        expire(
            "proactive_escalations",
            "escalated_at<? AND escalation_day>=? AND (actor_tag IS NOT NULL OR message_id>0 OR channel_id!=0)",
            (signals_before, current_month),
            replacement="message_id=-id,actor_tag=NULL,channel_id=0",
        )
        expire("proactive_intake", "day<?", (signals_before[:10],))
        expire(
            "ask_calls",
            f"created_at<? AND user_id!={REMOVED_ID} AND call_day>=?",
            (ask_before, history_before[:10]),
            replacement=f"user_id={REMOVED_ID}",
        )
        expire("onboarding_sends", "sent_at<?", (onboarding_before,))
        expire("onboarding_daily", "day<?", (utc_day(now),))
        if policy.held_queue_days is not None:
            expire(
                "extraction_queue",
                "enqueued_at<?",
                (utc_iso(now - timedelta(days=policy.held_queue_days)),),
            )

        # Hard accounting and replay state never enter this list.
        day = history_before[:10]
        for table in _CALL_HISTORY:
            expire(table, "call_day<?", (day,))
        expire("proactive_posts", "post_day<?", (day,))
        expire(
            "backfill_runs",
            "state IN ('completed','cancelled','failed') AND updated_at<? "
            "AND NOT EXISTS (SELECT 1 FROM backfill_calls WHERE run_id=backfill_runs.id AND call_day>=?)",
            (history_before, day),
        )
        # Retain both the latest outcome and the most recent window
        # boundary, including an uncertain handoff after a restart.
        expire(
            "digest_runs",
            f"""ran_at<? AND id IS NOT (
                SELECT id FROM digest_runs d WHERE d.guild_id=digest_runs.guild_id ORDER BY id DESC LIMIT 1
            ) AND id IS NOT (
                SELECT id FROM digest_runs d WHERE d.guild_id=digest_runs.guild_id AND {ADVANCING}
                ORDER BY covered_until DESC, id DESC LIMIT 1
            )""",
            (history_before,),
        )

    return await _apply(conn, apply, dry_run=dry_run, read_only=dry_run)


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

    def apply(db: sqlite3.Connection, counts: Counter[str]) -> None:
        _run(
            db,
            counts,
            "extraction_queue",
            "DELETE FROM extraction_queue WHERE guild_id=? AND author_id=? AND message_id<=?",
            (guild_id, user_id, latest_snowflake_at(before)),
        )

    return await _apply(conn, apply, dry_run=False)


def _detach_diagnostics(
    conn: sqlite3.Connection,
    counts: Counter[str],
    *,
    policy: SourcePolicy | None,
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
    if policy is None:
        return
    if guild_id is None:
        guilds = [
            row[0]
            for row in conn.execute(
                "SELECT guild_id FROM proactive_signals UNION SELECT guild_id FROM proactive_escalations",
            )
        ]
    else:
        guilds = [guild_id]
    if not guilds:
        return
    conn.execute(
        "CREATE TEMP TABLE IF NOT EXISTS departing_actors (guild INTEGER PRIMARY KEY, tag BLOB NOT NULL)"
    )
    conn.executemany(
        "INSERT INTO departing_actors VALUES (?,?)",
        ((guild, policy.actor_tag(guild, user_id)) for guild in guilds),
    )
    predicate = (
        " WHERE message_id BETWEEN 1 AND ? AND guild_id IN (SELECT guild FROM departing_actors) "
        "AND (actor_tag IS NULL OR actor_tag=(SELECT tag FROM departing_actors WHERE guild=guild_id))"
    )
    _run(
        conn,
        counts,
        "proactive_signals",
        "DELETE FROM proactive_signals" + predicate + " AND actor_tag IS NOT NULL",
        (newest_message,),
    )
    for table in ("proactive_signals", "proactive_escalations"):
        _run(
            conn,
            counts,
            table + ".anonymized",
            f"UPDATE {table} SET message_id=-id,actor_tag=NULL" + predicate,
            (newest_message,),
        )
    conn.execute("DELETE FROM departing_actors")


async def resolved_origins(
    conn: aiosqlite.Connection, *, guild_id: int | None, user_id: int, before: datetime
) -> str | None:
    """Collect just the references that could predate an author's lookup.

    Notes
    -----
    Run under the main write lock before appending the request. The SQLite
    worker aggregates distinct references in one pass over the author's
    indexed rows. Ordinary, attributed-at-creation data needs no extension.
    """
    [(origins,)] = await conn.execute_fetchall(
        """
        SELECT NULLIF(json_group_array(json_array(guild_id,message_id)), '[]')
        FROM (
            SELECT guild_id,message_id FROM facts
            WHERE source_author_id=:author AND author_looked_up=1
            UNION
            SELECT guild_id,message_id FROM pending_facts
            WHERE source_author_id=:author AND author_looked_up=1
            ORDER BY guild_id,message_id
        )
        WHERE (:guild IS NULL OR guild_id=:guild) AND message_id BETWEEN 1 AND :cutoff
        """,
        {"guild": guild_id, "author": user_id, "cutoff": latest_snowflake_at(before)},
    )
    return origins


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
