"""On-disk format and off-loop validation of the independent erasure journal.

SQLCipher authenticates encrypted pages. A SHA-256 chain additionally binds
the immutable operations, order and lineage to a checkpoint in the *other*
database. Plain SQLite can detect inconsistency, not authenticate a writer.
Restoring both files to an earlier consistent point still requires an external
record of the latest journal head. Never rotate or restore the two together.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

from lyvure.db.connection import utc_iso
from lyvure.db.deletion import latest_snowflake_at
from lyvure.db.encryption import (
    DatabaseOpenError,
    DbApiConnection,
    create_encrypted_database,
    open_sync,
    secure_runtime_files,
)

_LEGACY: Final = (
    "id",
    "kind",
    "reason",
    "guild_id",
    "user_id",
    "mode",
    "fact_id",
    "fact_created_at",
    "requested_at",
    "completed_at",
    "counts",
)
COLUMNS: Final = ", ".join(_LEGACY) + ", source_message_id, candidate_id, cutoff, origins"
_HEAD: Final = """
CREATE TABLE journal_head (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
    lineage TEXT NOT NULL, sequence INTEGER NOT NULL, fingerprint TEXT NOT NULL
)
"""
_SCHEMA: Final = """
CREATE TABLE deletions (
    id INTEGER PRIMARY KEY CHECK (id>0),
    kind TEXT NOT NULL CHECK (kind IN ('member','guild','fact','pause','resume')),
    reason TEXT NOT NULL CHECK (reason IN (
        'member_request', 'admin_request', 'moderator_request', 'operator_request','left_server'
    )),
    guild_id INTEGER CHECK (guild_id IS NULL OR guild_id>0),
    user_id INTEGER CHECK (user_id IS NULL OR user_id>0),
    mode TEXT CHECK (mode IS NULL OR mode IN ('delete_facts','unlink')),
    fact_id INTEGER CHECK (fact_id IS NULL OR fact_id>0),
    fact_created_at TEXT,
    requested_at TEXT NOT NULL,
    completed_at TEXT,
    counts TEXT,
    source_message_id INTEGER,
    candidate_id INTEGER,
    cutoff INTEGER NOT NULL,
    origins TEXT CHECK (origins IS NULL OR kind='member'),
    fingerprint TEXT NOT NULL,
    receipt TEXT,
    CHECK ((kind='member' AND user_id IS NOT NULL AND mode IS NOT NULL)
        OR (kind='guild' AND guild_id IS NOT NULL AND user_id IS NULL)
        OR (kind='fact' AND guild_id IS NOT NULL AND fact_id IS NOT NULL
            AND fact_created_at IS NOT NULL AND user_id IS NULL)
        OR (kind IN ('pause','resume') AND guild_id IS NOT NULL AND user_id IS NOT NULL)),
    CHECK ((completed_at IS NULL) = (counts IS NULL)),
    CHECK ((completed_at IS NULL) = (receipt IS NULL))
)
"""
_LINEAGE_BYTES: Final = 16
_READ_SIZE: Final = 256


@dataclass(frozen=True)
class Head:
    """Identity of a complete prefix, independent of file names and key rotation."""

    lineage: str
    sequence: int
    fingerprint: str

    @classmethod
    def empty(cls, lineage: str) -> Head:
        """Bind even an empty journal to this deployment."""
        return cls(lineage, 0, _digest(("aura-privacy-v2", lineage)))

    def advance(self, row: tuple[object, ...]) -> Head:
        """Hash the immutable part. Completion can safely follow a crash."""
        if row[0] != self.sequence + 1:
            raise DatabaseOpenError("Privacy journal order check failed.")
        if row[14] is not None:
            _check_origins(row[14], row[3], row[13])
        # An absent extension preserves the original v2 fingerprint.
        immutable = row[11:] if row[14] is not None else row[11:14]
        return Head(
            self.lineage, self.sequence + 1, _digest((self.fingerprint, *row[:9], *immutable))
        )


def _check_origins(data: object, guild: object, cutoff: object) -> None:
    """Accept only scoped pairs of positive IDs within the original time boundary."""
    if isinstance(data, str) and type(cutoff) is int:
        try:
            values = json.loads(data)
            if (
                isinstance(values, list)
                and values
                and all(
                    isinstance(pair, list)
                    and len(pair) == 2
                    and type(pair[0]) is int
                    and 0 < pair[0] < 2**63
                    and (guild is None or pair[0] == guild)
                    and type(pair[1]) is int
                    and 0 < pair[1] <= cutoff
                    for pair in values
                )
            ):
                return
        except (ValueError, RecursionError):
            pass
    raise DatabaseOpenError("Invalid origin references in deletion history.")


def _digest(fields: tuple[object, ...]) -> str:
    encoded = json.dumps(fields, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def receipt(fingerprint: str, completed_at: str | None, counts: str | None) -> str | None:
    """Check completion data separately, without rewriting subsequent entries."""
    if completed_at is None and counts is None:
        return None
    if not completed_at or not counts:
        raise DatabaseOpenError("Incomplete privacy journal receipt.")
    return _digest((fingerprint, completed_at, counts))


def verified_head(conn: DbApiConnection, *, checkpoint: Head | None = None) -> Head:
    """Check every receipt and the matching database prefix in one read snapshot.

    Notes
    -----
    Call inside a transaction. The encrypted pages authenticate the log.
    The chain detects gaps and mismatched restores, including valid files
    from different installations. It cannot date an isolated snapshot.
    """
    try:
        row = conn.execute(
            "SELECT lineage,sequence,fingerprint FROM journal_head WHERE singleton=1"
        ).fetchone()
        if not row:
            raise DatabaseOpenError("Missing deletion ledger head.")
        expected = Head(*row)
        if (
            not isinstance(expected.lineage, str)
            or len(expected.lineage) != 2 * _LINEAGE_BYTES
            or any(ch not in "0123456789abcdef" for ch in expected.lineage)
        ):
            raise DatabaseOpenError("Invalid deletion ledger lineage.")
        head = Head.empty(expected.lineage)
        cursor = conn.execute(f"SELECT {COLUMNS}, fingerprint, receipt FROM deletions ORDER BY id")
        while rows := cursor.fetchmany(_READ_SIZE):
            for row in rows:
                head = head.advance(row[:-2])
                requested = datetime.fromisoformat(row[8])
                if (
                    head.fingerprint != row[-2]
                    or receipt(head.fingerprint, row[9], row[10]) != row[-1]
                    or utc_iso(requested) != row[8]
                    or latest_snowflake_at(requested) != row[13]
                ):
                    raise DatabaseOpenError("Deletion ledger record check failed.")
        if head != expected:
            raise DatabaseOpenError("Incomplete deletion ledger.")
        if checkpoint is not None:
            if checkpoint.sequence == 0:
                matches = checkpoint == Head.empty(head.lineage)
            else:
                marker = conn.execute(
                    "SELECT fingerprint FROM deletions WHERE id=?", (checkpoint.sequence,)
                ).fetchone()
                matches = checkpoint.lineage == head.lineage and marker == (checkpoint.fingerprint,)
            if not matches:
                raise DatabaseOpenError("A matching current ledger is required.")
        return head
    except (ValueError, TypeError, IndexError, OverflowError):
        raise DatabaseOpenError("Invalid ledger record.") from None


def prepare(path: str, key: str | None, *, required: bool) -> Head:
    """Create, upgrade or verify an entire journal before admitting any traffic.

    Notes
    -----
    Run on a worker. One IMMEDIATE transaction includes the legacy conversion
    and validation. Stream in ledger order, O(n) reads and one page of records.
    Refuse to infer an empty history from an existing but empty/wrong file.
    """
    target = Path(path)
    fresh = not target.exists()
    if fresh:
        if required or any(
            os.path.lexists(path + suffix) for suffix in ("", "-wal", "-shm", "-journal")
        ):
            raise DatabaseOpenError("The current deletion ledger is required. Restore it first.")
        if key is not None:
            create_encrypted_database(path, key)
        else:
            os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
    elif not target.is_file() or target.is_symlink() or target.stat().st_size == 0:
        raise DatabaseOpenError("Invalid deletion ledger file.")
    conn = open_sync(path, key, must_exist=not fresh)
    try:
        secure_runtime_files(path)
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA secure_delete=ON")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise DatabaseOpenError("Deletion ledger integrity check failed.")
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        legacy = tables == {"deletions"}
        if legacy or fresh:
            if legacy:
                columns = tuple(
                    row[1] for row in conn.execute("PRAGMA table_info(deletions)").fetchall()
                )
                if columns != _LEGACY:
                    raise DatabaseOpenError("Unrecognized deletion ledger.")
                conn.execute("ALTER TABLE deletions RENAME TO previous_deletions")
            conn.execute(_SCHEMA)
            conn.execute(_HEAD)
            head = Head.empty(secrets.token_hex(_LINEAGE_BYTES))
            if legacy:
                cursor = conn.execute("SELECT * FROM previous_deletions ORDER BY id")
                while rows := cursor.fetchmany(_READ_SIZE):
                    for row in rows:
                        fields = (
                            *row,
                            None,
                            None,
                            latest_snowflake_at(datetime.fromisoformat(row[8])),
                            None,
                        )
                        head = head.advance(fields)
                        conn.execute(
                            "INSERT INTO deletions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (*fields, head.fingerprint, receipt(head.fingerprint, row[9], row[10])),
                        )
                conn.execute("DROP TABLE previous_deletions")
            conn.execute(
                "INSERT INTO journal_head VALUES (1,?,?,?)",
                (head.lineage, head.sequence, head.fingerprint),
            )
        elif tables != {"deletions", "journal_head"}:
            raise DatabaseOpenError("Unexpected deletion ledger format.")
        elif "origins" not in {
            r[1] for r in conn.execute("PRAGMA table_info(deletions)").fetchall()
        }:
            conn.execute(
                "ALTER TABLE deletions ADD COLUMN origins TEXT CHECK (origins IS NULL OR kind='member')"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_user ON deletions(user_id,guild_id,kind,id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_source ON deletions(guild_id,source_message_id) WHERE source_message_id IS NOT NULL"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_guild ON deletions(guild_id,id) WHERE kind='guild'"
        )
        head = verified_head(conn)
        conn.commit()
        return head
    finally:
        conn.close()
