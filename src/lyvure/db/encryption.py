"""Opening Lyvure's SQLite files, plaintext or encrypted at rest with SQLCipher (P7a, R1).

With `DATABASE_ENCRYPTION_KEY` unset, every connection is exactly the
`aiosqlite.connect` of before. With it set, the database file (and its WAL,
and every backup made through this module) is encrypted by SQLCipher, an
SQLite build that encrypts each page before it reaches the disk. Reads see
plain rows, so retrieval -- local embeddings, word matching -- is unchanged.

What this protects, stated so nobody reads more into it: the files and every
copy of them (backups, a file moved off the server, a disk the host replaces).
It does not protect against someone logged into the running server, who can
read the key from `.env` like the bot does. The key is a raw 256-bit key given
as 64 hex characters, so no key-derivation step is involved and the PRAGMA that
sets it can be built from a strictly validated string only.

Invariants:

- A key that does not open the file, or a plaintext file opened with a key, or
  an encrypted file opened without one, raises `DatabaseOpenError` before any
  statement runs. Nothing is ever created or overwritten in that case.
- With a key set, a MISSING file is refused too: the encrypted database is
  created once by `export_encrypted`, never silently as an empty file, so a
  wrong path or a lost file can never look like a fresh, empty server.
- Nothing here logs or prints content; reports hold counts, a schema hash and
  integrity results.

`sqlcipher3` is imported only when a key is in use, so a plaintext deployment
does not depend on it. Imports nothing from `lyvure` but this package's
connection helpers.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any, Final, Protocol

import aiosqlite

# 32 bytes as lower- or upper-case hex. Anything else is refused before it can
# reach a PRAGMA, which takes no bound parameters.
DATABASE_KEY_PATTERN: Final = re.compile(r"\A[0-9a-fA-F]{64}\Z")

# The setting the maintenance commands read the key from, and the one a key
# rotation reads the new key from.
DATABASE_KEY_ENV: Final = "DATABASE_ENCRYPTION_KEY"
NEW_DATABASE_KEY_ENV: Final = "DATABASE_ENCRYPTION_NEW_KEY"

_AIOSQLITE_CHUNK_SIZE: Final = 64


class DatabaseOpenError(Exception):
    """A database file could not be opened as configured; nothing was changed."""


class DbApiConnection(Protocol):
    """The DB-API surface both sqlite3 and sqlcipher3 connections share and this module uses."""

    def execute(self, sql: str, parameters: Any = ..., /) -> Any: ...

    def commit(self) -> None: ...

    def close(self) -> None: ...

    def backup(
        self, target: Any, /, *, pages: int, progress: Callable[[int, int, int], None], sleep: float
    ) -> None: ...


def validate_database_key(raw: str) -> str:
    """Return a configured key in canonical lower-case hex, or raise.

    Parameters
    ----------
    raw
        The setting's value, surrounding whitespace allowed.

    Returns
    -------
    str
        64 lower-case hex characters.

    Raises
    ------
    ValueError
        If the value is not exactly 64 hex characters. The message never
        contains the value.
    """
    stripped = raw.strip()
    if not DATABASE_KEY_PATTERN.match(stripped):
        raise ValueError(
            f"{DATABASE_KEY_ENV} must be exactly 64 hex characters (generate one with "
            '`python -c "import secrets; print(secrets.token_hex(32))"`).'
        )
    return stripped.lower()


def _sqlcipher() -> ModuleType:
    """Import the SQLCipher binding, or explain what is missing."""
    try:
        from sqlcipher3 import dbapi2
    except ImportError as exc:  # pragma: no cover - the image always ships it
        raise DatabaseOpenError(
            "DATABASE_ENCRYPTION_KEY is set but the sqlcipher3 package is not installed."
        ) from exc
    return dbapi2


def _key_pragma(key_hex: str) -> str:
    """Return the PRAGMA value for a raw key; `key_hex` must already be validated."""
    key_hex = validate_database_key(key_hex)
    return f"\"x'{key_hex}'\""


# SQLite's own wording for "these bytes are not a database (with this key)".
_NOT_A_DATABASE: Final = "file is not a database"


def _verify_readable(conn: DbApiConnection, *, encrypted: bool) -> None:
    """Read the schema once so a wrong key or a wrong file type fails here, not later.

    Notes
    -----
    Only SQLite's "file is not a database" means a wrong key (or the wrong
    kind of file); every other failure -- a read-only directory where a WAL
    file cannot be opened, a missing permission -- is reported as itself, so
    a backup in the wrong place is never mistaken for a lost key. SQLite's
    details can include external input, so report only the failure category.
    """
    try:
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except Exception as exc:
        if _NOT_A_DATABASE not in str(exc):
            raise DatabaseOpenError(
                f"Database cannot be read ({type(exc).__name__}). Nothing was changed."
            ) from None
        if encrypted:
            raise DatabaseOpenError(
                "The configured key does not open this file (wrong key, or the "
                "file is not encrypted). Nothing was changed."
            ) from None
        raise DatabaseOpenError(
            "Not readable as a plain SQLite database (it may be encrypted -- set "
            "DATABASE_ENCRYPTION_KEY -- or damaged). Nothing was changed."
        ) from None


def open_sync(
    path: str | Path,
    key_hex: str | None,
    *,
    must_exist: bool = True,
    check_same_thread: bool = True,
) -> DbApiConnection:
    """Open one database file synchronously, verified readable.

    Parameters
    ----------
    path
        The file.
    key_hex
        A validated key (see `validate_database_key`), or None for plaintext.
    must_exist
        Refuse a missing file instead of creating an empty one.
    check_same_thread
        Passed to the driver; False for a connection aiosqlite's worker thread
        opens (it is used from that thread only).

    Returns
    -------
    sqlite3.Connection or sqlcipher3 connection
        Open and verified.

    Raises
    ------
    DatabaseOpenError
        If the file is missing while `must_exist`, or cannot be read with the
        given key (or without one).
    """
    location = str(path)
    if key_hex is not None:
        key_hex = validate_database_key(key_hex)
    if location != ":memory:":
        target = Path(path)
        if not target.exists():
            if must_exist or key_hex is not None:
                raise DatabaseOpenError("There is no such database file. Nothing was created.")
            _reserve_private(target)
        if (
            not target.is_file()
            or target.is_symlink()
            or target.stat().st_nlink != 1
            or any(not private_file_candidate(Path(location + suffix)) for suffix in _SIDECARS)
        ):
            raise DatabaseOpenError("Expected a regular database and local sidecars.")
        if (must_exist or key_hex is not None) and not target.stat().st_size:
            raise DatabaseOpenError("Empty database image. Use the initialization command.")
    driver = _sqlcipher() if key_hex is not None else sqlite3
    conn: DbApiConnection = driver.connect(location, check_same_thread=check_same_thread)
    try:
        if key_hex is not None:
            conn.execute(f"PRAGMA key = {_key_pragma(key_hex)}")
        _verify_readable(conn, encrypted=key_hex is not None)
        _private_workspace(conn)
        return conn
    except BaseException:
        conn.close()
        raise


def connect_database(path: str, key_hex: str | None) -> aiosqlite.Connection:
    """Return an awaitable aiosqlite connection to Lyvure's database, encrypted or not.

    Parameters
    ----------
    path
        The database file.
    key_hex
        A validated key, or None for the plaintext behaviour of before.

    Returns
    -------
    aiosqlite.Connection
        Not yet started: `await` it, exactly like `aiosqlite.connect(...)`.

    Raises
    ------
    DatabaseOpenError
        When awaited, under the conditions `open_sync` names. Without a key a
        missing file is created, as before P7a; with a key it is refused.

    Notes
    -----
    aiosqlite runs every statement on one worker thread; the connector below
    runs on that thread, so the connection never crosses threads.
    """

    def connector() -> sqlite3.Connection:
        conn = open_sync(path, key_hex, must_exist=key_hex is not None)
        try:
            secure_runtime_files(path)
            conn.execute("PRAGMA synchronous=FULL")
        except BaseException:
            conn.close()
            raise
        return conn  # type: ignore[return-value]

    return aiosqlite.Connection(connector, _AIOSQLITE_CHUNK_SIZE)


def private_file_candidate(path: Path) -> bool:
    """Only private, regular database files can safely change permissions."""
    return not os.path.lexists(path) or (
        not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1
    )


def secure_runtime_files(path: str) -> None:
    """Make existing runtime files owner-only on first verified open.

    Notes
    -----
    A pre-migration file can carry the caller's older umask. Tighten it
    before writing, including sidecars from an interrupted prior process.
    Inspection and backup leave source permissions alone.
    """
    if path == ":memory:":
        return
    try:
        for suffix in ("", *_SIDECARS):
            file = Path(path + suffix)
            if not private_file_candidate(file):
                raise DatabaseOpenError("Expected private database files.")
            if file.exists() and file.stat().st_mode & 0o777 != _PRIVATE_MODE:
                file.chmod(_PRIVATE_MODE, follow_symlinks=False)
    except OSError:
        raise DatabaseOpenError("Cannot secure database permissions.") from None


def create_encrypted_database(path: str | Path, key_hex: str) -> None:
    """Create a new, empty encrypted database file.

    Parameters
    ----------
    path
        The new file; it must not exist.
    key_hex
        A validated key.

    Returns
    -------
    None

    Raises
    ------
    DatabaseOpenError
        If the file exists, or cannot be read back with the key.

    Notes
    -----
    For files that may legitimately start empty, such as the deletion ledger.
    The main database is never created this way (see the module docstring).
    """
    pragma = _key_pragma(key_hex)
    with private_destination(path):
        with closing(_sqlcipher().connect(str(path))) as conn:
            conn.execute(f"PRAGMA key = {pragma}")
            _private_workspace(conn)
            # Materialize at least one encrypted page before verifying the image.
            conn.execute("CREATE TABLE _created (id INTEGER)")
            conn.execute("DROP TABLE _created")
            conn.commit()
        open_sync(path, key_hex).close()


def is_integrity_error(error: BaseException) -> bool:
    """Report whether an exception is a constraint violation, from either driver.

    Parameters
    ----------
    error
        Any exception raised by a statement.

    Returns
    -------
    bool
        True for sqlite3's IntegrityError and for SQLCipher's, which is a
        different class with the same meaning.
    """
    if isinstance(error, sqlite3.IntegrityError):
        return True
    return type(error).__name__ == "IntegrityError" and type(error).__module__.startswith(
        "sqlcipher3"
    )


@dataclass(frozen=True)
class DatabaseReport:
    """What a maintenance step checked about one database file, without any content.

    Attributes
    ----------
    integrity
        `PRAGMA integrity_check`'s first line ("ok" when sound).
    cipher_integrity
        For an encrypted file, "ok" when every page's authentication code
        verified; "plaintext" for an unencrypted file.
    schema_hash
        First 16 hex characters of the SHA-256 of every schema statement,
        ordered -- the same fingerprint the deploy reports use.
    table_counts
        Rows per table, by name.
    """

    integrity: str
    cipher_integrity: str
    schema_hash: str
    table_counts: dict[str, int]


def _report(conn: DbApiConnection, *, encrypted: bool) -> DatabaseReport:
    if conn.execute("PRAGMA integrity_check(1)").fetchone() != ("ok",):
        raise DatabaseOpenError("Database integrity check failed.")
    if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise DatabaseOpenError("Database contains incomplete references.")
    integrity = "ok"
    if encrypted:
        if conn.execute("PRAGMA cipher_integrity_check").fetchone() is not None:
            raise DatabaseOpenError("Encrypted page validation failed.")
        cipher_integrity = "ok"
    else:
        cipher_integrity = "plaintext"
    schema = "\n".join(
        row[0]
        for row in conn.execute(
            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type, name"
        ).fetchall()
    )
    tables = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
        ).fetchall()
    ]
    counts = {}
    for table in tables:
        name = table.replace('"', '""')
        counts[table] = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
    return DatabaseReport(
        integrity=integrity,
        cipher_integrity=cipher_integrity,
        schema_hash=hashlib.sha256(schema.encode("utf-8")).hexdigest()[:16],
        table_counts=counts,
    )


def inspect_database(path: str | Path, key_hex: str | None) -> DatabaseReport:
    """Open a file read-only in effect and report its integrity, schema and row counts.

    Parameters
    ----------
    path
        The file; must exist.
    key_hex
        Its key, or None for a plaintext file.

    Returns
    -------
    DatabaseReport
        Counts and checks only.

    Raises
    ------
    DatabaseOpenError
        If the file is missing or the key does not fit.
    """
    conn = open_sync(path, key_hex, must_exist=True)
    try:
        conn.execute("BEGIN")
        return _report(conn, encrypted=key_hex is not None)
    finally:
        conn.close()


_SIDECARS: Final = ("-wal", "-shm", "-journal")
_PRIVATE_MODE: Final = 0o600
_MEMORY: Final = 2


def _private_workspace(conn: DbApiConnection) -> None:
    """Keep transient SQLite sorts and deletion work sets off disk."""
    conn.execute("PRAGMA trusted_schema=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA secure_delete=ON")
    if (
        conn.execute("PRAGMA temp_store").fetchone()[0] != _MEMORY
        or not conn.execute("PRAGMA secure_delete").fetchone()[0]
    ):
        raise DatabaseOpenError("Private workspace settings unavailable.")


def _refuse_existing(target: str | Path) -> None:
    for suffix in ("", *_SIDECARS):
        if os.path.lexists(f"{target}{suffix}"):
            raise DatabaseOpenError("Destination or sidecar already exists. Refusing to overwrite.")


def _reserve_private(target: str | Path) -> None:
    """Set owner-only access before a driver writes any page or creates a WAL."""
    _refuse_existing(target)
    try:
        os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_RDWR, _PRIVATE_MODE))
    except OSError as exc:
        raise DatabaseOpenError(
            f"Cannot reserve private database ({type(exc).__name__})."
        ) from None


@contextmanager
def private_destination(target: str | Path) -> Iterator[None]:
    """Own a new file throughout validation. Remove failed copies, never the source.

    Notes
    -----
    Reserve exclusively inside the operator's private directory. Keep an
    inode check so replacement by another operation cannot delete its file.
    """
    _reserve_private(target)
    path = Path(target)
    identity = path.stat()
    try:
        yield
    except BaseException:
        if path.is_file() and not path.is_symlink() and os.path.samestat(identity, path.stat()):
            for suffix in (*_SIDECARS, ""):
                Path(str(target) + suffix).unlink(missing_ok=True)
        raise


def _export(
    source: str | Path,
    target: str | Path,
    *,
    source_key: str | None,
    target_key: str | None,
) -> DatabaseReport:
    """Copy directly to the requested format. Decryption is explicit and offline."""
    if (
        not Path(source).is_file()
        or not Path(source).stat().st_size
        or any(
            not private_file_candidate(Path(str(source) + suffix)) for suffix in ("", *_SIDECARS)
        )
    ):
        raise DatabaseOpenError("A nonempty source database is required.")
    source_pragma = _key_pragma(source_key) if source_key is not None else None
    target_pragma = _key_pragma(target_key) if target_key is not None else "''"
    with private_destination(target):
        with closing(_sqlcipher().connect(str(source))) as conn:
            if source_pragma:
                conn.execute(f"PRAGMA key = {source_pragma}")
            _verify_readable(conn, encrypted=source_key is not None)
            _private_workspace(conn)
            before = _report(conn, encrypted=source_key is not None)
            conn.execute(f"ATTACH DATABASE ? AS export_target KEY {target_pragma}", (str(target),))
            conn.execute("SELECT sqlcipher_export('export_target')")
            conn.execute("DETACH DATABASE export_target")
        after = inspect_database(target, target_key)
        if after.table_counts != before.table_counts or after.schema_hash != before.schema_hash:
            raise DatabaseOpenError("Copy differs from source schema or counts.")
        if after.integrity != "ok" or after.cipher_integrity not in {"ok", "plaintext"}:
            raise DatabaseOpenError("Copy integrity check failed.")
        return after


def export_encrypted(source: str | Path, target: str | Path, key_hex: str) -> DatabaseReport:
    """Write an encrypted copy of a plaintext database and verify it against the source.

    Parameters
    ----------
    source
        The plaintext file. Opened, never changed.
    target
        The new encrypted file. Must not exist (nor its -wal/-shm/-journal).
    key_hex
        The validated key for the copy.

    Returns
    -------
    DatabaseReport
        The copy's report; its schema hash and row counts equal the source's.

    Raises
    ------
    DatabaseOpenError
        If the target exists, the source is unreadable, or the copy does not
        match the source.
    """
    return _export(source, target, source_key=None, target_key=key_hex)


def export_plaintext(source: str | Path, target: str | Path, key_hex: str) -> DatabaseReport:
    """Write a plaintext copy of an encrypted database -- the rollback direction.

    Parameters
    ----------
    source
        The encrypted file. Opened, never changed.
    target
        The new plaintext file; must not exist.
    key_hex
        The source's key.

    Returns
    -------
    DatabaseReport
        The copy's report.

    Raises
    ------
    DatabaseOpenError
        As for `export_encrypted`.
    """
    return _export(source, target, source_key=key_hex, target_key=None)


BACKUP_SECONDS: Final = 120.0
_BACKUP_CHUNK_PAGES: Final = 128
_BUSY_RETRY_SECONDS: Final = 0.05


def check_progress(deadline: float, status: int, remaining: int, total: int) -> None:
    """Stop stalled or overlong backup steps, including SQLITE_BUSY retries.

    Notes
    -----
    Both DB-API drivers call this between chunks. The pinned read transaction
    is released on failure so a slow destination cannot retain WAL forever.
    """
    if time.monotonic() >= deadline:
        raise DatabaseOpenError("Online backup timed out.")


def backup_database(source: str | Path, target: str | Path, key_hex: str | None) -> DatabaseReport:
    """Take a consistent online backup of a live database, encrypted with the same key.

    Parameters
    ----------
    source
        The live file; may be in use by the bot (SQLite's backup API copies a
        consistent snapshot).
    target
        The new backup file; must not exist.
    key_hex
        The database's key, or None for plaintext. The backup gets the same.

    Returns
    -------
    DatabaseReport
        The backup's report, read back from the written file -- a backup that
        cannot be read back with the key raises instead of returning. The
        backup is in rollback-journal mode: one self-contained file, readable
        from a read-only location.

    Raises
    ------
    DatabaseOpenError
        If the target exists or the backup cannot be read back.
    """
    with private_destination(target):
        with closing(open_sync(source, key_hex)) as source_conn:
            driver = _sqlcipher() if key_hex else sqlite3
            with closing(driver.connect(str(target))) as target_conn:
                if key_hex is not None:
                    target_conn.execute(f"PRAGMA key = {_key_pragma(key_hex)}")
                _private_workspace(target_conn)
                # Pin the WAL end mark. Otherwise each writer can restart a
                # multi-page copy and a busy service may never finish.
                source_conn.execute("BEGIN")
                source_conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
                target_conn.execute("PRAGMA synchronous=FULL")
                source_conn.backup(
                    target_conn,
                    pages=_BACKUP_CHUNK_PAGES,
                    progress=partial(check_progress, time.monotonic() + BACKUP_SECONDS),
                    sleep=_BUSY_RETRY_SECONDS,
                )
                if target_conn.execute("PRAGMA journal_mode = DELETE").fetchone() != ("delete",):
                    raise DatabaseOpenError("Could not make a standalone backup.")
        report = inspect_database(target, key_hex)
        if report.integrity != "ok" or report.cipher_integrity not in {"ok", "plaintext"}:
            raise DatabaseOpenError("Backup integrity check failed.")
        return report


def rekey_database(path: str | Path, old_key_hex: str, new_key_hex: str) -> DatabaseReport:
    """Re-encrypt a database file under a new key, in place; the bot must be stopped.

    Parameters
    ----------
    path
        The encrypted file.
    old_key_hex, new_key_hex
        Its current key and the new one; both validated, and different.

    Returns
    -------
    DatabaseReport
        The file's report, read back with the NEW key.

    Raises
    ------
    DatabaseOpenError
        If the old key does not open the file, the keys are equal, or the file
        cannot be read back with the new key.
    """
    old_key_hex = validate_database_key(old_key_hex)
    new_key_hex = validate_database_key(new_key_hex)
    if old_key_hex == new_key_hex:
        raise DatabaseOpenError("The new key equals the old one; nothing to rotate.")
    conn = open_sync(path, old_key_hex, must_exist=True)
    try:
        # rekey cannot run with a WAL that holds pages; fold it in first.
        if (
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
            or conn.execute("PRAGMA journal_mode = DELETE").fetchone()[0] != "delete"
        ):
            raise DatabaseOpenError("Stop all other connections before rotating the key.")
        conn.execute(f"PRAGMA rekey = {_key_pragma(new_key_hex)}")
    finally:
        conn.close()
    report = inspect_database(path, new_key_hex)
    reopened = open_sync(path, new_key_hex, must_exist=True)
    try:
        reopened.execute("PRAGMA journal_mode = WAL")
    finally:
        reopened.close()
    return report
