"""One bounded readiness check for the operator and the internal API."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Final

import aiosqlite

from lyvure.db.availability import briefly, write_probe
from lyvure.db.connection import connection_lock
from lyvure.db.volatile import expire_sources
from lyvure.operations import Alarms, Incident
from lyvure.privacy.history import Head
from lyvure.privacy.ledger import DeletionLedger
from lyvure.privacy.requests import reapply_ledger

PROBE_INTERVAL: Final = 30.0
_SNAPSHOT_SECONDS: Final = 1.0
_PROBE_DEADLINE: Final = 1.0


class Readiness:
    """Fail closed while the gateway, workers or either database are unavailable.

    Notes
    -----
    Shared probes prevent a busy public health check from becoming a
    database workload. A timed-out caller leaves at most one probe in
    flight. Its cleanup owns the lock until both connections are idle.
    """

    def __init__(
        self,
        db: aiosqlite.Connection,
        ledger: DeletionLedger,
        *,
        gateway: Callable[[], bool],
        workers: Callable[[], bool],
        ttl: float = _SNAPSHOT_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
        alarms: Alarms | None = None,
    ) -> None:
        self._db = db
        self._ledger = ledger
        self._gateway = gateway
        self._workers = workers
        self._ttl = ttl
        self._clock = monotonic
        self._expiry = float("-inf")
        self._result = False
        self._task: asyncio.Task[bool] | None = None
        self._alarms = alarms or Alarms()

    async def _probe(self) -> bool:
        try:
            async with briefly(self._ledger.operations):
                async with write_probe(self._db):
                    [checkpoint] = await self._db.execute_fetchall(
                        "SELECT lineage,sequence,fingerprint FROM privacy_checkpoint WHERE singleton=1"
                    )
                return await self._ledger.probe(Head(*checkpoint))
        except Exception:
            return False

    async def recover(self) -> bool:
        """Retry interrupted erasures on the local monitor, never on a health request."""
        if not connection_lock(self._db).pending_replay:
            return True
        self._expiry = float("-inf")
        try:
            await reapply_ledger(self._db, self._ledger)
        except Exception:
            self._alarms.failed(Incident.STORAGE)
            return False
        return True

    async def maintain(self) -> None:
        """Keep expiry independent of network progress and public probes.

        Notes
        -----
        Always recover the protected store first. A blocked worker or a
        disconnected gateway must not extend the volatile extraction window.
        The read path also rejects expired bodies if cleanup is delayed.
        """
        if not await self.recover():
            return
        try:
            async with asyncio.timeout(_PROBE_DEADLINE):
                await expire_sources(self._db)
        except Exception:
            self._alarms.failed(Incident.WINDOW)
        else:
            self._alarms.healthy(Incident.WINDOW)

    async def check(self) -> bool:
        """Sample storage at most once per short interval. Check live tasks on every request."""
        if connection_lock(self._db).pending_replay:
            self._alarms.failed(Incident.STORAGE)
            self._expiry = float("-inf")
            return False
        if not self._gateway():
            return False
        if not self._workers():
            self._alarms.failed(Incident.WORKERS)
            return False
        self._alarms.healthy(Incident.WORKERS)
        if self._clock() >= self._expiry:
            if self._task is None:
                self._task = asyncio.create_task(self._probe())
            task = self._task
            done, _ = await asyncio.wait({task}, timeout=_PROBE_DEADLINE)
            if not done or task.cancelled():
                self._alarms.failed(Incident.STORAGE)
                return False
            if self._task is task:
                self._task = None
                self._result = task.result()
                self._expiry = self._clock() + self._ttl
                if self._result:
                    self._alarms.healthy(Incident.STORAGE)
                else:
                    self._alarms.failed(Incident.STORAGE)
        return (
            self._result
            and self._gateway()
            and self._workers()
            and not connection_lock(self._db).pending_replay
        )

    async def close(self) -> None:
        """Join any remaining probe before storage is closed."""
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
