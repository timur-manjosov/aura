"""An internal listener can stop while adapters still hold the application."""

from __future__ import annotations

import asyncio
import gc
import secrets
from weakref import ReferenceType, ref

import aiosqlite
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from pydantic import SecretStr

from lyvure.billing import PlanGate
from lyvure.billing.internal_api import INTERNAL_API_PREFIX, create_internal_api_app
from lyvure.knowledge_api import KnowledgeApi, data_policy_from_settings
from lyvure.setup_api import SetupApi
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.test_plans_cost_brakes import _settings
from tests.test_setup_api import FakeDiscord


def _listener(
    db: aiosqlite.Connection, credential: SecretStr
) -> tuple[web.Application, list[ReferenceType[object]]]:
    """Return no strong references to runtime objects outside the listener."""
    config = _settings()
    gateway = FakeDiscord(guilds={})
    gate = PlanGate.from_settings(config, records=[])
    setup = SetupApi(
        conn=db, gate=gate, client=gateway, enabled=True, capture_notice=False, settings=config
    )
    knowledge = KnowledgeApi(
        db, gateway, lambda: None, True, True, data_policy_from_settings(config), digest_gate=gate
    )

    async def ready() -> bool:
        return True

    app = create_internal_api_app(
        db, gate, secret=credential, discord=gateway, setup=setup, knowledge=knowledge, ready=ready
    )
    return app, [ref(obj) for obj in (gateway, gate, setup, knowledge, ready)]


async def test_stopped_routes_release_their_bot_services(store: LocalStore) -> None:
    """Hold the router itself through teardown, as a server handler cache may do."""
    credential = SecretStr(secrets.token_urlsafe(48))
    async with store.open() as db:
        app, services = _listener(db, credential)
        async with TestClient(TestServer(app)) as client:
            response = await client.post(
                f"{INTERNAL_API_PREFIX}/ready",
                json={},
                headers={"Authorization": f"Bearer {credential.get_secret_value()}"},
            )
            assert response.status == 200
            assert all(service() is not None for service in services)
        await asyncio.to_thread(gc.collect)
        assert app.frozen
        assert [type(service()).__name__ for service in services if service() is not None] == []
        assert await db.execute_fetchall("SELECT 1")
