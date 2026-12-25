"""Publish complete private recovery pairs in a new directory on one filesystem.

All entry points are synchronous operator commands. Run off the bot loop.
A backup is data first, then the erasure history that covers its checkpoint.
An offline restore uses *current* history and replays before publication.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Final

from lyvure.db.bootstrap import migrate
from lyvure.db.encryption import (
    DatabaseOpenError,
    backup_database,
    connect_database,
    create_encrypted_database,
    inspect_database,
    open_sync,
)
from lyvure.privacy.history import Head, verified_head
from lyvure.privacy.ledger import DeletionLedger
from lyvure.privacy.requests import reapply_ledger

MAIN: Final = "lyvure.db"
LEDGER: Final = "deletion-ledger.db"
_FILE_MODE: Final = 0o600
_DIRECTORY_MODE: Final = 0o700


def verify_ledger(path: Path, key: str | None, *, checkpoint: Head | None = None) -> Head:
    """Read the whole chain and, when supplied, verify its database prefix."""
    inspect_database(path, key)
    with closing(open_sync(path, key)) as conn:
        conn.execute("BEGIN")
        return verified_head(conn, checkpoint=checkpoint)


def verify_pair(main: Path, history: Path, key: str | None) -> Head:
    """Verify an initialized pair without applying migrations to either source.

    Notes
    -----
    Read the main checkpoint first. A newer journal is safe. Its suffix
    must still run before traffic. An older or unrelated journal is refused.
    """
    report = inspect_database(main, key)
    if not {"privacy_checkpoint", "facts", "guild_departures"} <= report.table_counts.keys():
        raise DatabaseOpenError("Run the supported migration before taking a paired backup.")
    with closing(open_sync(main, key)) as conn:
        row = conn.execute(
            "SELECT lineage,sequence,fingerprint FROM privacy_checkpoint WHERE singleton=1"
        ).fetchone()
    if row is None:
        raise DatabaseOpenError("Database has no recovery checkpoint.")
    return verify_ledger(history, key, checkpoint=Head(*row))


def _sync(path: Path) -> None:
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


@contextmanager
def _staging(target: Path) -> Iterator[Path]:
    """Publish both checked files with a single rename in a private parent.

    Notes
    -----
    Refuse existing files, links and directories. A power loss can leave
    a hidden work directory. Only the final name is a usable snapshot.
    """
    if os.path.lexists(target) or not target.parent.is_dir():
        raise DatabaseOpenError("Use a new directory in an existing private parent.")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".lyvure-stage-") as directory:
        stage = Path(directory)
        stage.chmod(_DIRECTORY_MODE)
        yield stage
        if {p.name for p in stage.iterdir()} != {MAIN, LEDGER}:
            raise DatabaseOpenError("Unexpected recovery sidecar.")
        for path in (stage / MAIN, stage / LEDGER):
            if path.is_symlink() or not path.is_file():
                raise DatabaseOpenError("Expected a regular database image.")
            path.chmod(_FILE_MODE)
            _sync(path)
        _sync(stage)
        if os.path.lexists(target):
            raise DatabaseOpenError("Recovery destination already in use.")
        stage.rename(target)
        _sync(target.parent)


def _standalone(path: Path, key: str | None) -> None:
    with closing(open_sync(path, key)) as conn:
        if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] or conn.execute(
            "PRAGMA journal_mode=DELETE"
        ).fetchone() != ("delete",):
            raise DatabaseOpenError("Could not finalize recovery image.")


async def _start(stage: Path, key: str | None) -> None:
    async with connect_database(str(stage / MAIN), key) as db:
        ledger = await DeletionLedger.open(str(stage / LEDGER), key, database=db)
        try:
            await migrate(db)
            await reapply_ledger(db, ledger, bind_empty=True)
        finally:
            await ledger.close()


def _boot_and_seal(stage: Path, key: str | None) -> Head:
    asyncio.run(_start(stage, key))
    for file in (MAIN, LEDGER):
        _standalone(stage / file, key)
    return verify_pair(stage / MAIN, stage / LEDGER, key)


def bootstrap(target: Path, key: str) -> Head:
    """Start an empty encrypted installation without touching any previous pair."""
    with _staging(target) as stage:
        create_encrypted_database(stage / MAIN, key)
        return _boot_and_seal(stage, key)


def _copy(main: Path, history: Path, stage: Path, key: str | None) -> Head:
    backup_database(main, stage / MAIN, key)
    backup_database(history, stage / LEDGER, key)
    return verify_pair(stage / MAIN, stage / LEDGER, key)


def backup_pair(main: Path, history: Path, target: Path, key: str | None) -> Head:
    """Copy the live WAL snapshot and a covering journal into a fresh directory."""
    with _staging(target) as stage:
        return _copy(main, history, stage, key)


def restore_pair(
    main: Path, history: Path, target: Path, key: str | None, *, expected: str
) -> Head:
    """Stage an offline restore with a separately recorded current ledger head.

    Notes
    -----
    Stop all writers first. Verify the copy against the independent receipt
    both before and after replay. No source file is opened for migration.
    """
    with _staging(target) as stage:
        head = _copy(main, history, stage, key)
        if head.fingerprint != expected:
            raise DatabaseOpenError("Latest verified ledger required.")
        after = _boot_and_seal(stage, key)
        if head != after:
            raise DatabaseOpenError("Ledger changed during recovery.")
        return after
