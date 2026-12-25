"""Temporary local stores for privacy and operational acceptance."""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import aiosqlite
import pytest

from lyvure.db import init_schema
from lyvure.db.encryption import backup_database, connect_database, create_encrypted_database
from lyvure.db.privacy_schema import verify_data_obligations_schema
from lyvure.privacy.ledger import DeletionLedger


@dataclass(frozen=True)
class LocalStore:
    """One disposable pair. The generated key never reaches diagnostics."""

    directory: Path
    key: str | None = field(repr=False)

    @property
    def main(self) -> Path:
        return self.directory / "live.db"

    @property
    def journal(self) -> Path:
        return self.directory / "history.db"

    @asynccontextmanager
    async def open(self, path: Path | None = None) -> AsyncIterator[aiosqlite.Connection]:
        """Initialize or reopen the same schema with either supported driver."""
        target = path or self.main
        if self.key and not await asyncio.to_thread(target.exists):
            await asyncio.to_thread(create_encrypted_database, target, self.key)
        async with connect_database(str(target), self.key) as db:
            await init_schema(db)
            await verify_data_obligations_schema(db)
            yield db

    @asynccontextmanager
    async def ledger(self, path: Path | None = None) -> AsyncIterator[DeletionLedger]:
        """Always join the separate SQLite worker even on an assertion failure."""
        ledger = await DeletionLedger.open(str(path or self.journal), self.key)
        try:
            yield ledger
        finally:
            await ledger.close()

    async def backup(self, name: str, *, ledger: bool = False) -> Path:
        """Take a real online backup without moving an active file."""
        target = self.directory / name
        report = await asyncio.to_thread(
            backup_database, self.journal if ledger else self.main, target, self.key
        )
        assert report.integrity == "ok"
        assert report.cipher_integrity == ("ok" if self.key else "plaintext")
        return target


@pytest.fixture(name="store", params=["sqlite", "sqlcipher"])
def local_store(tmp_path: Path, request: pytest.FixtureRequest) -> LocalStore:
    """Both drivers are mandatory in the offline drill."""
    return LocalStore(tmp_path, secrets.token_hex(32) if request.param == "sqlcipher" else None)
