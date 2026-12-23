"""Disposable signal target with a real pair and a gateway that never connects."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from scripts._local_acceptance import _require_loopback

if __name__ == "__main__":
    sys.addaudithook(_require_loopback)

from pydantic import SecretStr

from aura.config import Settings
from aura.db.bootstrap import migrate
from aura.db.deletion import MemberDeletionMode
from aura.db.encryption import connect_database
from aura.db.proactive_intake import IntakeReason
from aura.main import AuraClient, build_intents, serve
from aura.privacy.ledger import DeletionKind, DeletionLedger, DeletionReason, LedgerEntry
from aura.privacy.requests import reapply_ledger
from tests.privacy_data import BEFORE, GUILD_A, MEMBER, REQUEST, add_fact


class OfflineClient(AuraClient):
    """Stop at a deterministic point with an unflushed counter and a worker."""

    async def start(self, token: str, *, reconnect: bool = True) -> None:
        self.db = await connect_database(
            self.settings.database_path, self.settings.database_key_hex
        )
        self.deletion_ledger = await DeletionLedger.open(
            self.settings.deletion_ledger_path, self.settings.database_key_hex, database=self.db
        )
        await migrate(self.db)
        await reapply_ledger(self.db, self.deletion_ledger, bind_empty=True)
        await add_fact(self.db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        self.proactive_intake.note(GUILD_A, IntakeReason.CLASSIFIED, now=REQUEST)
        started = asyncio.Event()

        async def running() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                assert self.db is not None
                await self.db.execute_fetchall("SELECT 1")
                print("JOINED", flush=True)

        self.extraction_sweeper = asyncio.create_task(running())
        await started.wait()
        if sys.argv[2] == "crash":
            await self.deletion_ledger.record(
                LedgerEntry(
                    kind=DeletionKind.MEMBER,
                    reason=DeletionReason.MEMBER_REQUEST,
                    mode=MemberDeletionMode.DELETE_FACTS,
                    guild_id=GUILD_A,
                    user_id=MEMBER,
                    requested_at=REQUEST,
                )
            )
        print("ARMED", flush=True)
        await asyncio.Event().wait()


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    material = sys.stdin.readline().strip()
    settings = Settings(
        _env_file=None,
        discord_token=SecretStr("local-only"),
        database_path=str(folder / "live.db"),
        deletion_ledger_path=str(folder / "history.db"),
        database_encryption_key=SecretStr(material) if material else None,
    )
    client = OfflineClient(settings=settings, intents=build_intents())
    asyncio.run(serve(client))
    assert client.db is None and client.deletion_ledger is None and client.is_closed()
    print("CLOSED", flush=True)
