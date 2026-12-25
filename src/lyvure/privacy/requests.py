"""Serialize intents, atomic main-store changes and durable completion.

There is no distributed transaction across two WAL files. A committed intent
is irrevocable. The main checkpoint advances only after the erasure, WAL
truncation and receipt have succeeded. Each earlier interruption is retried
idempotently, including after a restore where the checkpoint is older.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime

import aiosqlite

from lyvure.db.connection import connection_lock, utc_iso, utc_now, write_through, write_transaction
from lyvure.db.deletion import (
    DeletionCounts,
    MemberDeletionMode,
    checkpoint_erasure,
    forget_fact,
    forget_member,
    purge_guild,
    resolved_origins,
    withdraw_capture,
)
from lyvure.db.guild_departures import GuildDeparture
from lyvure.db.source_guard import bind_policy, revoke, source_policy
from lyvure.privacy.history import Head
from lyvure.privacy.ledger import DeletionKind, DeletionLedger, DeletionReason, LedgerEntry

logger = logging.getLogger(__name__)


async def execute_member_deletion(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    *,
    user_id: int,
    guild_id: int | None,
    mode: MemberDeletionMode,
    reason: DeletionReason,
    now: datetime,
) -> DeletionCounts:
    """Remove or unlink a member's sources in one server or all servers."""
    return await _execute(
        db,
        ledger,
        LedgerEntry(
            kind=DeletionKind.MEMBER,
            reason=reason,
            requested_at=now,
            guild_id=guild_id,
            user_id=user_id,
            mode=mode,
        ),
    )


async def execute_guild_purge(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    *,
    guild_id: int,
    reason: DeletionReason,
    now: datetime,
) -> DeletionCounts:
    """Apply a confirmed administrative purge, retaining only policy exceptions."""
    return await _execute(
        db,
        ledger,
        LedgerEntry(
            kind=DeletionKind.GUILD,
            reason=reason,
            requested_at=now,
            guild_id=guild_id,
        ),
    )


async def execute_departure(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    *,
    departure: GuildDeparture,
    still_absent: Callable[[], bool],
    now: datetime,
) -> DeletionCounts | None:
    """Claim the exact due mark, or cancel if presence or the mark changed.

    Notes
    -----
    Serialize a final live gateway check and the durable intent against the
    join/leave writers. A later rejoin starts a new period. Never wait for
    Discord in this section.
    """

    async def claim() -> DeletionCounts | None:
        async with ledger.operations:
            await _catch_up(db, ledger)
            async with connection_lock(db):
                current = await db.execute_fetchall(
                    "SELECT 1 FROM guild_departures WHERE guild_id=? AND left_at=? "
                    "AND purge_after=? AND purge_after<=?",
                    (departure.guild_id, departure.left_at, departure.purge_after, utc_iso(now)),
                )
                if not current or not still_absent():
                    return None
                intent = LedgerEntry(
                    kind=DeletionKind.GUILD,
                    reason=DeletionReason.LEFT_SERVER,
                    guild_id=departure.guild_id,
                    requested_at=now,
                )
                await ledger.record(intent)
            return await _catch_up(db, ledger, accepted=intent)

    return await write_through(claim())


async def execute_fact_deletion(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    *,
    guild_id: int,
    fact_id: int,
    fact_created_at: datetime,
    reason: DeletionReason,
    now: datetime,
) -> DeletionCounts:
    """Erase this incarnation, including its earlier pending stage on restore."""
    return await _execute(
        db,
        ledger,
        LedgerEntry(
            kind=DeletionKind.FACT,
            reason=reason,
            requested_at=now,
            guild_id=guild_id,
            fact_id=fact_id,
            fact_created_at=utc_iso(fact_created_at),
        ),
    )


async def set_automatic_pause(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    *,
    guild_id: int,
    user_id: int,
    paused: bool,
    now: datetime,
) -> DeletionCounts:
    """Stop automatic processing or resume it only for future messages here."""
    return await _execute(
        db,
        ledger,
        LedgerEntry(
            kind=DeletionKind.PAUSE if paused else DeletionKind.RESUME,
            reason=DeletionReason.MEMBER_REQUEST,
            requested_at=now,
            guild_id=guild_id,
            user_id=user_id,
        ),
    )


async def _execute(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    entry: LedgerEntry,
) -> DeletionCounts:
    """Publish one rule in order, even when Discord cancels the caller."""
    for subject in (entry.guild_id, entry.user_id, entry.fact_id):
        if subject is not None and (type(subject) is not int or not 0 < subject < 2**63):
            raise ValueError("A positive Discord or database identifier is required")

    async def submit() -> DeletionCounts:
        intent = entry
        async with ledger.operations:
            await _catch_up(db, ledger)
            if entry.kind in (DeletionKind.PAUSE, DeletionKind.RESUME):
                assert entry.guild_id is not None and entry.user_id is not None
                if await ledger.paused(entry.guild_id, entry.user_id) == (
                    entry.kind is DeletionKind.PAUSE
                ):
                    return DeletionCounts()
            async with connection_lock(db):
                if entry.kind is DeletionKind.MEMBER:
                    assert entry.user_id is not None
                    intent = replace(
                        entry,
                        origins=await resolved_origins(
                            db,
                            guild_id=entry.guild_id,
                            user_id=entry.user_id,
                            before=entry.requested_at,
                        ),
                    )
                elif entry.kind is DeletionKind.FACT:
                    rows = await db.execute_fetchall(
                        "SELECT f.message_id,p.id FROM facts f LEFT JOIN pending_facts p "
                        "ON p.guild_id=f.guild_id AND p.confirmed_fact_id=f.id "
                        "WHERE f.guild_id=? AND f.id=? AND f.created_at=? LIMIT 1",
                        (entry.guild_id, entry.fact_id, entry.fact_created_at),
                    )
                    row = next(iter(rows), None)
                    if row is None:
                        return DeletionCounts()
                    intent = replace(entry, source_message_id=row[0] or None, candidate_id=row[1])
                await ledger.record(intent)
            return await _catch_up(db, ledger, accepted=intent)

    return await write_through(submit())


async def resolve_source_author(
    db: aiosqlite.Connection, *, channel_id: int, message_id: int, author_id: int
) -> None:
    """Resolve missing provenance, serializing the decision with erasure.

    Notes
    -----
    A pre-lookup backup has no author to match. For an existing request,
    journal a supplement before removing the source. Otherwise mark the
    lookup so a future request can carry that reference in its own intent.
    No Discord request runs under either lock.
    """
    ledger = source_policy(db)

    async def resolve(active: DeletionLedger | None) -> None:
        async with connection_lock(db):
            rows = await db.execute_fetchall(
                "SELECT guild_id FROM facts WHERE channel_id=? AND message_id=? AND source_author_id IS NULL "
                "UNION SELECT guild_id FROM pending_facts WHERE channel_id=? AND message_id=? AND source_author_id IS NULL",
                (channel_id, message_id, channel_id, message_id),
            )
        for (guild,) in rows:
            if active is not None and author_id:
                previous = await active.prior_action(guild, message_id, author_id)
                if previous is not None:
                    async with connection_lock(db):
                        await active.record(previous)
                    await _catch_up(db, active, accepted=previous)
                    continue
            async with write_transaction(db, immediate=True):
                for table in ("facts", "pending_facts"):
                    await db.execute(
                        f"UPDATE {table} SET source_author_id=?,author_looked_up=1 "
                        "WHERE guild_id=? AND channel_id=? AND message_id=? AND source_author_id IS NULL",
                        (author_id, guild, channel_id, message_id),
                    )

    async def serialized() -> None:
        if ledger is None:
            await resolve(None)
            return
        if not isinstance(ledger, DeletionLedger):
            raise RuntimeError("Author resolution requires the bound deletion ledger.")
        async with ledger.operations:
            await resolve(ledger)

    await write_through(serialized())


async def reapply_entry(db: aiosqlite.Connection, entry: LedgerEntry) -> DeletionCounts:
    """Run one time-bounded rule. Never apply a partial or unknown operation."""
    if entry.kind is DeletionKind.MEMBER:
        assert entry.user_id is not None and entry.mode is not None
        return await forget_member(
            db,
            user_id=entry.user_id,
            guild_id=entry.guild_id,
            mode=entry.mode,
            before=entry.requested_at,
            origins=entry.origins,
        )
    assert entry.guild_id is not None
    if entry.kind is DeletionKind.GUILD:
        return await purge_guild(db, guild_id=entry.guild_id, before=entry.requested_at)
    if entry.kind in (DeletionKind.PAUSE, DeletionKind.RESUME):
        assert entry.user_id is not None
        return await withdraw_capture(
            db,
            guild_id=entry.guild_id,
            user_id=entry.user_id,
            before=entry.requested_at,
        )
    assert entry.kind is DeletionKind.FACT and entry.fact_id is not None
    return await forget_fact(
        db,
        guild_id=entry.guild_id,
        fact_id=entry.fact_id,
        created_at=entry.fact_created_at,
        source_message_id=entry.source_message_id,
        candidate_id=entry.candidate_id,
    )


async def _save_checkpoint(db: aiosqlite.Connection, head: Head) -> None:
    async with write_transaction(db):
        await db.execute(
            "INSERT OR REPLACE INTO privacy_checkpoint VALUES (1,?,?,?)",
            (head.lineage, head.sequence, head.fingerprint),
        )


def _retire(db: aiosqlite.Connection, entry: LedgerEntry) -> None:
    """Expire in-flight selections synchronously, including on repeated recovery."""
    erasure = entry.kind in {DeletionKind.MEMBER, DeletionKind.GUILD}
    revoke(db, entry.guild_id, entry.user_id, erasure=erasure)


async def _catch_up(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    *,
    bind_empty: bool = False,
    accepted: LedgerEntry | None = None,
) -> DeletionCounts:
    """Only reopen the store after every outstanding effect has settled."""
    with connection_lock(db).replay():
        # No await between accepting a live intent and retiring old selections.
        if accepted is not None:
            _retire(db, accepted)
        return await _apply_suffix(db, ledger, bind_empty=bind_empty)


async def _apply_suffix(
    db: aiosqlite.Connection, ledger: DeletionLedger, *, bind_empty: bool
) -> DeletionCounts:
    """Apply only the suffix absent from this snapshot. No historical rescan per tick."""
    async with connection_lock(db):
        rows = await db.execute_fetchall(
            "SELECT lineage,sequence,fingerprint FROM privacy_checkpoint WHERE singleton=1"
        )
    current = next((Head(*row) for row in rows), None)
    head = await ledger.verify_head(current)
    bind_policy(db, ledger)
    if current is None and bind_empty and not head.sequence:
        await _save_checkpoint(db, head)
    total = DeletionCounts()
    async for entry in ledger.since(current.sequence if current else 0):
        assert entry.entry_id is not None
        _retire(db, entry)
        counts = await reapply_entry(db, entry)
        _retire(db, entry)
        if not counts.total:
            async with connection_lock(db):
                await checkpoint_erasure(db)
        if entry.completed_at is None:
            await ledger.complete(entry.entry_id, counts, at=utc_now())
        await _save_checkpoint(db, Head(head.lineage, entry.entry_id, entry.fingerprint))
        logger.info(
            "Privacy operation %d (%s, %s): %s",
            entry.entry_id,
            entry.kind.value,
            entry.reason.value,
            counts.summary(),
        )
        total = total.merged(counts)
    return total


async def reapply_ledger(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    *,
    bind_empty: bool = False,
) -> DeletionCounts:
    """Reconcile before the first read and at every sweep, including report mode."""

    async def replay() -> DeletionCounts:
        async with ledger.operations:
            return await _catch_up(db, ledger, bind_empty=bind_empty)

    return await write_through(replay())
