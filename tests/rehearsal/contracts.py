"""Exercise browser and bot contracts against the same synthetic memberships."""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import Mapping
from datetime import timedelta
from typing import Final

import discord
from aiohttp.test_utils import TestClient, TestServer
from pydantic import SecretStr
from web.backend.tests.helpers import FRONTEND_BASE

from lyvure.billing.internal_api import INTERNAL_API_PREFIX, create_internal_api_app
from lyvure.db.pending_facts import count_pending_facts
from lyvure.knowledge_api import KnowledgeApi, data_policy_from_settings
from lyvure.setup_api import SetupApi
from tests.rehearsal.fleet import GUILDS, MANAGERS, Community, Fleet
from tests.test_knowledge_api import add_candidate, add_fact
from tests.test_setup_api import _guild, desired

_WRITES: Final = {"Origin": FRONTEND_BASE, "X-Lyvure-Request": "setup"}
_OVERVIEWS: Final = ("guilds", "billing/guilds", "setup/guilds")
_ACCOUNT_ROUTES: Final = {
    "health",
    "me",
    "auth/login",
    "auth/callback",
    "auth/logout",
    "stripe/webhook",
}
_GUILD: Final = "guilds/{guild_id}"
_KNOWLEDGE: Final = "knowledge/" + _GUILD
_DECISION: Final = _KNOWLEDGE + "/candidates/{pending_id}/"
_READS: Final = (
    "setup/" + _GUILD,
    "billing/" + _GUILD + "/plan",
    _KNOWLEDGE + "/facts",
    _KNOWLEDGE + "/facts/{fact_id}",
    _KNOWLEDGE + "/candidates",
    _KNOWLEDGE + "/digest-preview",
    _KNOWLEDGE + "/data",
)
_BILLING: Final = ("checkout", "portal", "plan/upgrade", "plan/downgrade", "plan/downgrade/cancel")
_COOLDOWN: Final = timedelta(minutes=5)
_APPLY: Final = {"expected_revision": "a" * 64, "desired": desired(locale="fr")}
_CONFIRM: Final = {"acknowledge_contradiction": False}


async def _web(run: Fleet, home: Community, other: Community, fact: int, pending: int) -> None:
    """Compare two logged-in tabs, a changed role and a stale row selection."""
    admin = run.browser(home)
    guest = run.browser(other)
    changes = {
        "setup/" + _GUILD + "/apply": _APPLY,
        _DECISION + "confirm": _CONFIRM,
        _DECISION + "discard": {},
        **{"billing/" + op: {} for op in _BILLING},
    }
    # Keep the inventory exhaustive when a new route is introduced.
    paths = run.web.app.openapi()["paths"]
    expected = {*_READS, *changes, *_OVERVIEWS, *_ACCOUNT_ROUTES}
    assert set(paths) == {"/api/" + p for p in expected}
    run.now.instant += _COOLDOWN
    for route in _OVERVIEWS:
        r = await admin.get("/api/" + route)
        assert r.status_code == 200
        assert {obj["id"] for obj in r.json()} == {
            str(g.id) for g in GUILDS if g.admin == home.admin
        }
    selection = f"/api/knowledge/guilds/{other.id}"
    for path, body, expected_code in (
        (f"facts/{fact}", None, 404),
        (f"candidates/{pending}/confirm", _CONFIRM, 409),
        (f"candidates/{pending}/discard", {}, 409),
    ):
        result = await guest.request(
            "GET" if body is None else "POST", f"{selection}/{path}", headers=_WRITES, json=body
        )
        assert result.status_code == expected_code
        assert home.marker not in result.text
    for path in ("facts/0", "facts/01", "facts?cursor=0", "candidates?cursor=01"):
        assert (await guest.get(f"{selection}/{path}")).status_code == 400

    async def visit(route: str, *, owner: bool, value: str, expected: int) -> None:
        client = admin if owner else guest
        url = "/api/" + route.format(guild_id=value, fact_id=fact, pending_id=pending)
        if route in changes:
            payload = {"guild_id": value} if route.startswith("billing/") else changes[route]
            response = await client.post(url, headers=_WRITES, json=payload)
        else:
            response = await client.get(url)
        assert response.status_code == expected, (route, response.status_code)
        assert set(response.json()) == {"error"}
        assert home.marker not in response.text

    for owner, value, code in (
        (False, str(home.id), 403),
        (True, "00", 400),
        (True, str(home.id), 403),
    ):
        run.now.instant += _COOLDOWN
        if owner and code == 403:
            # A previously valid browser list does not decide the bot's view.
            run.discord.guilds[home.id] = _guild(
                home.id, members={home.admin: discord.Permissions.none()}
            )
        await asyncio.gather(
            *(
                visit(route, owner=owner, value=value, expected=code)
                for route in (*_READS, *changes)
            )
        )


async def _private(run: Fleet, home: Community, other: Community, fact: int, pending: int) -> None:
    """Inventory service-only, batch and single-guild contracts separately.

    Notes
    -----
    A service operation has no browser actor. Batch responses return the
    visible subset. Single-guild decisions require one local manager.
    """
    shared = SecretStr(secrets.token_urlsafe(48))
    app = create_internal_api_app(
        run.db,
        run.gate,
        secret=shared,
        discord=run.discord,
        clock=run.now,
        knowledge=KnowledgeApi(
            run.db,
            run.discord,
            lambda: None,
            True,
            True,
            data_policy_from_settings(run.settings),
            digest_settings=run.settings,
            digest_gate=run.gate,
        ),
        setup=SetupApi(
            conn=run.db,
            gate=run.gate,
            client=run.discord,
            enabled=True,
            capture_notice=False,
            settings=run.settings,
        ),
    )
    auth = {"Authorization": f"Bearer {shared.get_secret_value()}"}
    group = {"plans": "plans", "setup/overview": "summaries"}
    single: dict[str, Mapping[str, object]] = {
        "setup/state": {},
        "setup/apply": _APPLY,
        "knowledge/facts": {"status": "all", "query": None, "cursor": None, "limit": 10},
        "knowledge/fact": {"fact_id": fact},
        "knowledge/data": {},
        "knowledge/digest-preview": {},
        "review/candidates": {"cursor": None, "limit": 10},
        "review/confirm": {"pending_id": pending, **_CONFIRM},
        "review/discard": {"pending_id": pending},
        "billing/authorize": {},
        "billing/checkout": {
            "offer": "a" * 64,
            "expires_at": int((run.now() + _COOLDOWN).timestamp()),
        },
    }
    service = {"ready", "subscriptions/sync-state", "subscriptions/apply", "guilds/plan-usage"}
    paths = {*service, *("guilds/" + key for key in (*group, *single))}
    routes: set[str] = set()
    for route in app.router.routes():
        assert route.resource is not None
        routes.add(route.resource.canonical)
    assert routes == {f"{INTERNAL_API_PREFIX}/{path}" for path in paths}
    base = INTERNAL_API_PREFIX + "/guilds/"
    async with TestClient(TestServer(app)) as client:
        for path in sorted(paths):
            url = f"{INTERNAL_API_PREFIX}/{path}"
            assert (await client.post(url, json={})).status == 401
            invalid = await client.post(
                url, headers=auth, json={"actor_user_id": "0", "guild_id": "0"}
            )
            assert invalid.status == 400
        for key, field in group.items():
            body = {"actor_user_id": str(home.admin), "guild_ids": [str(home.id), str(other.id)]}
            batch = await client.post(base + key, headers=auth, json=body)
            assert batch.status == 200
            assert set((await batch.json())[field]) == {str(home.id)}
        for path, params in single.items():
            for actor, code in (("00", 400), (str(other.admin), 403)):
                payload = {"guild_id": str(home.id), "actor_user_id": actor, **params}
                answer = await client.post(base + path, headers=auth, json=payload)
                assert answer.status == code, (path, answer.status)
                assert set(await answer.json()) == {"error"}


async def check_boundaries(run: Fleet) -> None:
    """Reject stale decisions without modifying either server's state."""
    home = GUILDS[2]
    other = next(g for g in GUILDS if g.admin != home.admin and g.cohort == home.cohort)
    assert home.admin in MANAGERS
    fact = await add_fact(run.db, home.marker, guild=home.id)
    proposal = await add_candidate(run.db, home.marker + " pending", guild=home.id)
    requests = len(run.web.stripe.request_log)
    await _private(run, home, other, fact.id, proposal.id)
    await _web(run, home, other, fact.id, proposal.id)
    assert await count_pending_facts(run.db, guild_id=home.id) == 1
    assert await count_pending_facts(run.db, guild_id=other.id) == 0
    assert not any(line.startswith("POST") for line in run.web.stripe.request_log[requests:])
