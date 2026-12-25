"""An independent record of erasures and automatic processing preferences.

No message bodies, facts, names or embeddings. A member ID, deletion scope
and source coordinates are retained to honor prior requests after a restore.
Keep this journal current and separate from historical database backups.
"""

from __future__ import annotations

import asyncio
import hmac
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Final

import aiosqlite

from lyvure.db.availability import write_probe
from lyvure.db.connection import connection_lock, utc_iso, write_transaction
from lyvure.db.deletion import DeletionCounts, MemberDeletionMode, latest_snowflake_at
from lyvure.db.encryption import DatabaseOpenError, connect_database
from lyvure.db.source_guard import Source
from lyvure.privacy.history import COLUMNS, Head, prepare, receipt

_PAGE: Final = 128
_CURRENT: Final = "SELECT lineage,sequence,fingerprint FROM journal_head WHERE singleton=1"
_PAUSED: Final = """
    SELECT kind='pause' FROM deletions
    WHERE user_id={author} AND guild_id=:guild AND kind IN ('pause','resume')
      AND id > COALESCE((SELECT MAX(id) FROM deletions WHERE kind='guild' AND guild_id=:guild),0)
    ORDER BY id DESC LIMIT 1
"""


class DeletionKind(StrEnum):
    """The rule recorded before changing live state."""

    MEMBER = "member"
    GUILD = "guild"
    FACT = "fact"
    PAUSE = "pause"
    RESUME = "resume"


class DeletionReason(StrEnum):
    """Why the operation was requested."""

    MEMBER_REQUEST = "member_request"
    ADMIN_REQUEST = "admin_request"
    MODERATOR_REQUEST = "moderator_request"
    OPERATOR_REQUEST = "operator_request"
    LEFT_SERVER = "left_server"


@dataclass(frozen=True)
class LedgerEntry:
    """An immutable intent. Completion is a separate idempotent receipt."""

    kind: DeletionKind
    reason: DeletionReason
    requested_at: datetime
    guild_id: int | None = field(default=None, repr=False)
    user_id: int | None = field(default=None, repr=False)
    mode: MemberDeletionMode | None = None
    fact_id: int | None = None
    fact_created_at: str | None = None
    entry_id: int | None = None
    completed_at: str | None = None
    source_message_id: int | None = field(default=None, repr=False)
    candidate_id: int | None = None
    origins: str | None = field(default=None, repr=False)
    fingerprint: str = ""


class DeletionLedger:
    """Serialize acceptance through completion without nesting main DB transactions."""

    def __init__(self, conn: aiosqlite.Connection, head: Head, version: int) -> None:
        self._conn = conn
        self._head = head
        self._version = version
        self.operations = asyncio.Lock()

    @classmethod
    async def open(
        cls, path: str, key_hex: str | None, *, database: aiosqlite.Connection | None = None
    ) -> DeletionLedger:
        """Check the file off-loop. A returning deployment requires its original journal."""
        conn = None
        try:
            required = False
            if database is not None:
                async with connection_lock(database):
                    required = bool(
                        await database.execute_fetchall(
                            "SELECT 1 FROM sqlite_master WHERE type='table' "
                            "AND name IN ('guild_departures', 'privacy_checkpoint')"
                        )
                    )
            head = await asyncio.to_thread(prepare, path, key_hex, required=required)
            conn = await connect_database(path, key_hex)
            await conn.execute("PRAGMA temp_store=MEMORY")
            await conn.execute("PRAGMA secure_delete=ON")
            await conn.execute_fetchall("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA synchronous=FULL")
            [(version,)] = await conn.execute_fetchall("PRAGMA data_version")
            current = cls(conn, head, version)
            await current.verify_head()
            return current
        except BaseException as exc:
            if conn is not None:
                await conn.close()
            if isinstance(exc, (DatabaseOpenError, asyncio.CancelledError)):
                raise
            raise DatabaseOpenError("The deletion ledger could not be verified.") from None

    async def close(self) -> None:
        """Wait for any local write-through before closing."""
        async with self.operations:
            await self._conn.close()

    async def _check_locked(self) -> None:
        [(version,)] = await self._conn.execute_fetchall("PRAGMA data_version")
        [row] = await self._conn.execute_fetchall(_CURRENT)
        if version != self._version or Head(*row) != self._head:
            raise DatabaseOpenError(
                "Deletion ledger changed externally. Verify it before continuing."
            )

    async def probe(self, checkpoint: Head) -> bool:
        """Confirm the journal is writable and every durable intent has settled."""
        async with write_probe(self._conn):
            await self._check_locked()
            return self._head == checkpoint

    async def verify_head(self, checkpoint: Head | None = None) -> Head:
        """Check that the main database names a prefix of this verified history."""
        async with connection_lock(self._conn):
            await self._check_locked()
            head = self._head
            if checkpoint is None or checkpoint == head:
                return head
            if head.lineage != checkpoint.lineage or checkpoint.sequence > head.sequence:
                raise DatabaseOpenError(
                    "Current deletion ledger required. Check the recovery pair."
                )
            if checkpoint.sequence == 0:
                matches = checkpoint == Head.empty(head.lineage)
            else:
                rows = await self._conn.execute_fetchall(
                    "SELECT fingerprint FROM deletions WHERE id=?", (checkpoint.sequence,)
                )
                matches = any(row[0] == checkpoint.fingerprint for row in rows)
            if not matches:
                raise DatabaseOpenError("Deletion ledger does not match the database checkpoint.")
            return head

    async def record(self, entry: LedgerEntry) -> int:
        """Durably append one immutable intent before touching the main database.

        Notes
        -----
        A single bot is the only writer. A second writer or unexpected head
        stops the operation instead of forking the deletion history.
        """
        async with write_transaction(self._conn, immediate=True):
            await self._check_locked()
            fields = (
                self._head.sequence + 1,
                entry.kind.value,
                entry.reason.value,
                entry.guild_id,
                entry.user_id,
                entry.mode.value if entry.mode else None,
                entry.fact_id,
                entry.fact_created_at,
                utc_iso(entry.requested_at),
                None,
                None,
                entry.source_message_id,
                entry.candidate_id,
                latest_snowflake_at(entry.requested_at),
                entry.origins,
            )
            after = (
                await asyncio.to_thread(self._head.advance, fields)
                if entry.origins is not None
                else self._head.advance(fields)
            )
            await self._conn.execute(
                f"INSERT INTO deletions ({COLUMNS},fingerprint) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (*fields, after.fingerprint),
            )
            await self._conn.execute(
                "UPDATE journal_head SET sequence=?,fingerprint=? WHERE singleton=1",
                (after.sequence, after.fingerprint),
            )
        self._head = after
        return after.sequence

    async def complete(self, entry_id: int, counts: DeletionCounts, *, at: datetime) -> None:
        """Write completion once. The historical receipt survives later restores."""
        stamp = utc_iso(at)
        data = json.dumps(dict(sorted(counts.rows.items())))
        async with write_transaction(self._conn, immediate=True):
            await self._check_locked()
            [(proof,)] = await self._conn.execute_fetchall(
                "SELECT fingerprint FROM deletions WHERE id=?", (entry_id,)
            )
            await self._conn.execute(
                "UPDATE deletions SET completed_at=?,counts=?,receipt=? WHERE id=? AND completed_at IS NULL",
                (stamp, data, receipt(proof, stamp, data), entry_id),
            )

    async def since(self, sequence: int) -> AsyncIterator[LedgerEntry]:
        """Stream a fixed prefix in pages. Never hold the journal lock while yielding."""
        until = self._head.sequence
        while sequence < until:
            async with connection_lock(self._conn):
                rows = await self._conn.execute_fetchall(
                    f"SELECT {COLUMNS},fingerprint FROM deletions WHERE id>? AND id<=? ORDER BY id LIMIT ?",
                    (sequence, until, _PAGE),
                )
            if not rows:
                raise DatabaseOpenError("Incomplete deletion ledger.")
            for row in rows:
                sequence += 1
                if sequence != row[0]:
                    raise DatabaseOpenError("Missing deletion ledger entry.")
                yield LedgerEntry(
                    entry_id=row[0],
                    kind=DeletionKind(row[1]),
                    reason=DeletionReason(row[2]),
                    guild_id=row[3],
                    user_id=row[4],
                    mode=MemberDeletionMode(row[5]) if row[5] is not None else None,
                    fact_id=row[6],
                    fact_created_at=row[7],
                    requested_at=datetime.fromisoformat(row[8]),
                    completed_at=row[9],
                    source_message_id=row[11],
                    candidate_id=row[12],
                    origins=row[14],
                    fingerprint=row[15],
                )

    async def entries(self) -> list[LedgerEntry]:
        """Return the full journal for offline inspection."""
        return [entry async for entry in self.since(0)]

    @property
    def revision(self) -> Head | None:
        """Expose a stable identity until a durable intent advances the journal."""
        return self._head if self._head.sequence else None

    async def count(self) -> int:
        """Return the number of verified operations."""
        return self._head.sequence

    async def member_entries(self, guild_id: int, user_id: int) -> int:
        """Count personal recovery entries applicable to this guild.

        Notes
        -----
        A global erasure applies everywhere. Entries limited to a different
        guild stay outside the summary. Only a count leaves the journal.
        """
        async with connection_lock(self._conn):
            [(total,)] = await self._conn.execute_fetchall(
                "SELECT COUNT(*) FROM deletions WHERE user_id=? AND (guild_id=? OR guild_id IS NULL)",
                (user_id, guild_id),
            )
        return int(total)

    def actor_tag(self, guild_id: int, user_id: int) -> bytes:
        """Scope a diagnostic pseudonym. The lineage is a salt, not a secret."""
        return hmac.digest(
            bytes.fromhex(self._head.lineage),
            f"signal/{guild_id}/{user_id}".encode("ascii"),
            "sha256",
        )

    async def prior_action(
        self, guild_id: int, message_id: int, author_id: int
    ) -> LedgerEntry | None:
        """Extend the earliest applicable choice to a newly attributed source.

        Notes
        -----
        Preserve the original time boundary. Replaying a supplement must
        never remove contributions made after that request.
        """
        async with connection_lock(self._conn):
            rows = await self._conn.execute_fetchall(
                "SELECT mode,reason,requested_at FROM deletions WHERE user_id=? AND kind='member' "
                "AND (guild_id IS NULL OR guild_id=?) AND cutoff>=? ORDER BY id LIMIT 1",
                (author_id, guild_id, message_id),
            )
        for mode, reason, stamp in rows:
            return LedgerEntry(
                kind=DeletionKind.MEMBER,
                reason=DeletionReason(reason),
                requested_at=datetime.fromisoformat(stamp),
                guild_id=guild_id,
                user_id=author_id,
                mode=MemberDeletionMode(mode),
                origins=json.dumps([[guild_id, message_id]], separators=(",", ":")),
            )
        return None

    async def paused(self, guild_id: int, user_id: int) -> bool:
        """A rejoin after an actual server purge starts with no previous setting."""
        if not self._head.sequence:
            return False
        async with connection_lock(self._conn):
            rows = await self._conn.execute_fetchall(
                _PAUSED.format(author=":user"), {"guild": guild_id, "user": user_id}
            )
        return any(row[0] for row in rows)

    async def withheld(self, guild_id: int, sources: Sequence[Source]) -> set[int]:
        """Exclude deleted history, opted-out messages and a forgotten fact's source.

        Notes
        -----
        A resume starts with new messages. No historic message written during
        the pause becomes eligible on a later backfill. The indexed lookup
        batches the entire input window rather than issuing one read per row.
        """
        if not self._head.sequence:
            return set()
        blocked: set[int] = set()
        for start in range(0, len(sources), _PAGE):
            page = sources[start : start + _PAGE]
            params: dict[str, int | None] = {"guild": guild_id}
            values = []
            for i, (message, author) in enumerate(page):
                params[f"m{i}"], params[f"a{i}"] = message, author
                values.append(f"(:m{i},:a{i})")
            async with connection_lock(self._conn):
                rows = await self._conn.execute_fetchall(
                    f"""WITH src(message,author) AS (VALUES {",".join(values)})
                    SELECT message FROM src
                    WHERE EXISTS(SELECT 1 FROM deletions WHERE kind='guild' AND guild_id=:guild
                                  AND cutoff>=src.message)
                       OR EXISTS(SELECT 1 FROM deletions WHERE kind='fact' AND guild_id=:guild
                                  AND source_message_id=src.message)
                       OR EXISTS(SELECT 1 FROM deletions WHERE user_id=src.author
                                  AND (guild_id=:guild OR guild_id IS NULL) AND cutoff>=src.message)
                       OR ({_PAUSED.format(author="src.author")})""",
                    params,
                )
            blocked.update(row[0] for row in rows)
        return blocked
