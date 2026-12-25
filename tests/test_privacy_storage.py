"""Local at-rest boundaries exercised with both supported DB drivers."""

from __future__ import annotations

import asyncio
import os
import secrets
from pathlib import Path
from unittest.mock import patch

import pytest

from lyvure.db import encryption
from lyvure.db.encryption import (
    DatabaseOpenError,
    create_encrypted_database,
    export_encrypted,
    open_sync,
)
from tests.offline_storage import LocalStore, local_store  # noqa:F401


async def test_storage_is_private_even_before_initial_schema(store: LocalStore) -> None:
    def inspect() -> None:
        if store.key:
            create_encrypted_database(store.main, store.key)
        db = open_sync(store.main, store.key, must_exist=False)
        try:
            assert store.main.stat().st_mode & 0o777 == 0o600
            assert db.execute("PRAGMA temp_store").fetchone() == (2,)
            assert db.execute("PRAGMA secure_delete").fetchone() == (1,)
        finally:
            db.close()

    await asyncio.to_thread(inspect)
    async with store.open() as db, store.ledger() as ledger:
        await db.execute("CREATE TABLE sample(i INTEGER)")
        await db.commit()
        assert await ledger.count() == 0
        for path in store.directory.iterdir():
            assert path.stat().st_mode & 0o077 == 0


def test_new_files_are_private_throughout_copy(tmp_path: Path) -> None:
    source = tmp_path / "source.db"
    db = open_sync(source, None, must_exist=False)
    db.execute("CREATE TABLE sample (n INTEGER PRIMARY KEY)")
    db.close()
    inspect = encryption.inspect_database
    checked = False

    def check(path: str | Path, key: str | None) -> encryption.DatabaseReport:
        nonlocal checked
        assert Path(path).stat().st_mode & 0o077 == 0
        checked = True
        return inspect(path, key)

    with patch.object(encryption, "inspect_database", side_effect=check):
        report = export_encrypted(source, tmp_path / "copy.db", secrets.token_hex(32))
    assert checked and report.cipher_integrity == "ok"


def test_failed_copy_is_never_left_as_a_candidate(tmp_path: Path) -> None:
    source = tmp_path / "source.db"
    db = open_sync(source, None, must_exist=False)
    db.execute("CREATE TABLE sample(n INTEGER)")
    db.close()
    with patch.object(
        encryption, "inspect_database", side_effect=DatabaseOpenError("inspection interrupted")
    ):
        with pytest.raises(DatabaseOpenError):
            export_encrypted(source, tmp_path / "rejected.db", secrets.token_hex(32))
    assert list(tmp_path.iterdir()) == [source]


def test_refuse_ambiguous_destinations(tmp_path: Path) -> None:
    path = tmp_path / "new.db"
    target = tmp_path / "other.db"
    path.symlink_to(target)
    with pytest.raises(DatabaseOpenError):
        create_encrypted_database(path, secrets.token_hex(32))
    assert path.is_symlink() and not target.exists()
    path.unlink()
    path.with_name("new.db-wal").write_bytes(b"unfinished")
    with pytest.raises(DatabaseOpenError):
        open_sync(path, None, must_exist=False)
    assert not path.exists()


def test_no_file_created_with_invalid_key(tmp_path: Path) -> None:
    with pytest.raises((ValueError, DatabaseOpenError)):
        create_encrypted_database(tmp_path / "unused.db", "invalid")
    assert not os.listdir(tmp_path)
