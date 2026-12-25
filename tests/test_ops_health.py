"""Private readiness, DB write capacity and bounded operator notifications."""

from __future__ import annotations

import asyncio
import logging
from contextlib import closing
from unittest.mock import patch

import pytest
from aiohttp.test_utils import TestClient, TestServer
from pydantic import SecretStr

from lyvure.billing import PlanGate
from lyvure.billing.internal_api import create_internal_api_app
from lyvure.db.connection import connection_lock
from lyvure.db.encryption import open_sync
from lyvure.privacy.requests import reapply_ledger
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.test_internal_api import AUTH, POLICY, SECRET

ROUTE = "/internal/v1/ready"


async def test_gateway_worker_and_storage_govern_readiness(store: LocalStore) -> None:
    from lyvure.readiness import Readiness

    gateway = True
    workers = True
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        status = Readiness(db, ledger, gateway=lambda: gateway, workers=lambda: workers, ttl=0)
        gate = PlanGate(
            enforced=True, policy=POLICY, complimentary_guild_ids=frozenset(), records=[]
        )
        app = create_internal_api_app(db, gate, secret=SecretStr(SECRET), ready=status.check)
        async with TestClient(TestServer(app)) as client:

            async def check(expected: bool) -> None:
                response = await client.post(ROUTE, json={}, headers=AUTH)
                assert response.status == (200 if expected else 503)
                assert await response.json() == {"status": "ok" if expected else "unavailable"}
                assert response.headers["Cache-Control"] == "no-store"
                assert not db.in_transaction

            assert (await client.post(ROUTE, json={})).status == 401
            assert (await client.post(ROUTE, headers=AUTH, json={"unexpected": True})).status == 400
            await check(True)
            gateway = False
            await check(False)
            gateway = True
            workers = False
            await check(False)
            workers = True
            async with connection_lock(db):
                await check(False)
            await check(True)
            before = await db.execute_fetchall("PRAGMA busy_timeout")
            for path in (store.main, store.journal):
                with closing(open_sync(path, store.key)) as writer:
                    writer.execute("BEGIN IMMEDIATE")
                    await check(False)
                await check(True)
            assert await db.execute_fetchall("PRAGMA busy_timeout") == before
            await db.execute("PRAGMA query_only=ON")
            await check(False)
            await db.execute("PRAGMA query_only=OFF")
            await check(True)
            await db.execute("DELETE FROM privacy_checkpoint")
            await db.commit()
            await check(False)


async def test_readiness_coalesces_probes_and_ignores_cache_on_disconnect(
    store: LocalStore,
) -> None:
    from lyvure.readiness import Readiness

    gateway = True
    clock = 1.0
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        status = Readiness(
            db, ledger, gateway=lambda: gateway, workers=lambda: True, monotonic=lambda: clock
        )
        with patch.object(status, "_probe", wraps=status._probe) as probe:
            assert all(await asyncio.gather(*(status.check() for _ in range(100))))
            assert probe.await_count == 1
            gateway = False
            assert not await status.check()
            gateway = True
            clock += 2
            assert await status.check()
            assert probe.await_count == 2


async def test_failed_probe_does_not_hold_the_writer(store: LocalStore) -> None:
    from lyvure.readiness import Readiness

    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        status = Readiness(db, ledger, gateway=lambda: True, workers=lambda: True, ttl=0)
        before = await db.execute_fetchall("PRAGMA busy_timeout")
        with patch.object(db, "execute_fetchall", wraps=db.execute_fetchall) as fetch:
            original = fetch._mock_wraps

            async def fail(sql: str, *args: object) -> list[tuple[object, ...]]:
                if "FROM privacy_checkpoint" in sql:
                    raise RuntimeError("synthetic private value")
                return await original(sql, *args)

            fetch.side_effect = fail
            assert not await status.check()
        assert not db.in_transaction
        assert await db.execute_fetchall("PRAGMA busy_timeout") == before
        assert await status.check()


def test_operator_alarm_coalesces_and_reports_recovery(caplog: pytest.LogCaptureFixture) -> None:
    from lyvure.operations import Alarms, Incident

    clock = 0.0
    alarms = Alarms(monotonic=lambda: clock)
    with caplog.at_level(logging.INFO, logger="lyvure.operations"):
        for i in range(100):
            clock = float(i * 3)
            alarms.failed(Incident.GATEWAY)
        assert len(caplog.records) == 1
        clock = 300.0
        alarms.failed(Incident.GATEWAY)
        assert len(caplog.records) == 2 and "99" in caplog.records[-1].message
        alarms.failed(Incident.STORAGE)
        alarms.healthy(Incident.GATEWAY)
        alarms.healthy(Incident.GATEWAY)
        assert len(caplog.records) == 4 and "recovered" in caplog.records[-1].message
        for _ in range(100):
            alarms.failed(Incident.GATEWAY)
            alarms.healthy(Incident.GATEWAY)
        assert len(caplog.records) == 4


async def test_internal_failure_burst_and_return(
    store: LocalStore, caplog: pytest.LogCaptureFixture
) -> None:
    unavailable = True

    async def probe() -> bool:
        if unavailable:
            raise OSError("private value")
        return True

    async with store.open() as db:
        gate = PlanGate(
            enforced=True, policy=POLICY, complimentary_guild_ids=frozenset(), records=[]
        )
        app = create_internal_api_app(db, gate, secret=SecretStr(SECRET), ready=probe)
        with caplog.at_level(logging.INFO, logger="lyvure.operations"):
            async with TestClient(TestServer(app)) as client:
                for _ in range(100):
                    response = await client.post(ROUTE, headers=AUTH, json={})
                    assert response.status == 500 and await response.json() == {
                        "error": "internal_error"
                    }
                unavailable = False
                assert (await client.post(ROUTE, headers=AUTH, json={})).status == 200

    events = [r.message for r in caplog.records if r.name == "lyvure.operations"]
    assert len(events) == 2 and "[INTERNAL]" in events[0] and "99" in events[1]
    assert "private value" not in caplog.text


async def test_storage_pressure_is_observed_off_loop_and_recovers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import threading
    from types import SimpleNamespace

    from lyvure.operations import Alarms, check_free_space

    thread = threading.get_ident()
    seen: set[str] = set()
    ok = False

    def usage(path: str) -> SimpleNamespace:
        assert threading.get_ident() != thread
        seen.add(str(path))
        free = (8 if ok or str(path) == "db" else 1) * 1024**3
        return SimpleNamespace(total=32 * 1024**3, free=free)

    alarms = Alarms(monotonic=lambda: 0)
    with (
        patch("lyvure.operations.shutil.disk_usage", usage),
        caplog.at_level(logging.INFO, logger="lyvure.operations"),
    ):
        for _ in range(100):
            await check_free_space(alarms, ("db", "ledger"))
        ok = True
        await check_free_space(alarms, ("db", "ledger"))
    assert seen == {"db", "ledger"}
    assert len(caplog.records) == 2 and "[DISK]" in caplog.records[0].message
    assert "99" in caplog.records[1].message and "recovered" in caplog.records[1].message
