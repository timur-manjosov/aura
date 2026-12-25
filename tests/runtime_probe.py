"""Disposable signal target with a real pair and a gateway that never connects."""

from __future__ import annotations

import asyncio
import gc
import sys
import weakref
from pathlib import Path
from unittest.mock import patch

from scripts._local_acceptance import _require_loopback

if __name__ == "__main__":
    sys.addaudithook(_require_loopback)

from pydantic import SecretStr

from lyvure import main
from lyvure.config import Settings
from lyvure.db.bootstrap import migrate
from lyvure.db.deletion import MemberDeletionMode
from lyvure.db.encryption import connect_database
from lyvure.db.proactive_intake import IntakeReason
from lyvure.main import LyvureClient, build_intents, serve
from lyvure.privacy.ledger import DeletionKind, DeletionLedger, DeletionReason, LedgerEntry
from lyvure.privacy.requests import reapply_ledger
from tests.privacy_data import BEFORE, GUILD_A, MEMBER, REQUEST, add_fact


class OfflineClient(LyvureClient):
    """Stop at a deterministic point with an unflushed counter and a worker."""

    async def start(self, token: str, *, reconnect: bool = True) -> None:
        if sys.argv[2] == "busy":
            from tests.offline_storage import LocalStore
            from tests.rehearsal.interruption import hold_fleet

            store = LocalStore(Path(sys.argv[1]), self.settings.database_key_hex)
            try:
                await hold_fleet(store)
            finally:
                print("JOINED", flush=True)
            return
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


def _run_offline() -> None:
    """Check that the standalone import boundary precedes service objects.

    Notes
    -----
    This disposable process owns the collector. No global collection
    policy is changed in pytest. An arbitrary new cycle must still die.
    """
    assert gc.isenabled() and gc.get_threshold() == thresholds
    assert not any(item is OfflineClient for item in gc.get_objects())

    class Transient:
        def __init__(self) -> None:
            self.link = self

    observation = weakref.ref(Transient())
    gc.collect()
    assert observation() is None
    print("COLLECTIBLE", flush=True)

    folder = Path(sys.argv[1])
    material = sys.stdin.readline().strip()
    settings = Settings(  # type: ignore[call-arg]  # BaseSettings accepts _env_file.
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


if __name__ == "__main__":
    thresholds = gc.get_threshold()
    with patch.object(main, "main", _run_offline):
        main.run_standalone()
