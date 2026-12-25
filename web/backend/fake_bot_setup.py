"""A stand-in for the bot's internal setup API, implementing its contract in memory.

The web backend's tests drive their routes against this, the way they use
fake_bot_billing.py for plans. It implements the parts of the contract the web
backend depends on -- the shared secret first, the switch, the actor check, the
revision, Pro, and the answer shapes -- and tests/test_setup_contract.py at the
repository root drives the web backend's real client against the REAL bot API
to prove the two agree. Deciding which change a desired state means is the
bot's job (lyvure.setup_flow); the stand-in reports a simple per-setting diff and
leaves that logic to the bot's own tests.

Failure switches let a test make the "bot" unreachable-looking (a status), say
nonsense (`garbage_body`), hang, be switched off, or be an older bot that has
no setup routes at all.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

DIGEST_INTERVALS = [86400, 604800, 1209600, 2592000]


def empty_state() -> dict[str, Any]:
    """A server with nothing switched on and the default weekly cadence."""
    return {
        "extraction_channel_ids": [],
        "proactive_channel_ids": [],
        "digest_channel_id": None,
        "digest_interval_seconds": 604800,
        "onboarding_channel_id": None,
        "locale": None,
    }


def revision_of(state: dict[str, Any]) -> str:
    """The same canonical hash the bot uses (lyvure.setup_api.state_revision)."""
    revision_fields = dict(state)
    if revision_fields.get("locale") is None:
        revision_fields.pop("locale", None)
    canonical = json.dumps(revision_fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def text_channel(channel_id: str, name: str, *, can_post: bool = True) -> dict[str, Any]:
    """One channel as the bot reports it."""
    posting = [] if can_post else ["send_messages", "embed_links"]
    return {
        "id": channel_id,
        "name": name,
        "kind": "text",
        "problems": {
            "extraction": [],
            "digest": list(posting),
            "onboarding": list(posting),
            "proactive": list(posting),
        },
    }


@dataclass
class FakeSetupGuild:
    """One server the stand-in bot is in."""

    channels: list[dict[str, Any]]
    admins: set[str]
    members: set[str] = field(default_factory=set)
    state: dict[str, Any] = field(default_factory=empty_state)
    tier: str = "pro"
    trial: bool = False
    capture_channel_limit: int | None = None

    @property
    def allowed_features(self) -> list[str]:
        """Model legacy and tiered Free for browser contract tests."""
        if self.tier == "free":
            return [] if self.capture_channel_limit is None else ["extraction", "onboarding"]
        return ["extraction", "digest", "onboarding", "proactive"]


@dataclass
class FakeBotSetupState:
    """The stand-in's memory, plus the failure switches tests use."""

    secret: str = "fake-bot-internal-api-shared-secret-000000000000"
    enabled: bool = True
    guilds: dict[str, FakeSetupGuild] = field(default_factory=dict)
    fail_status: int | None = None
    fail_code: str = "internal_error"
    garbage_body: bytes | None = None
    hang_seconds: float | None = None
    routes_missing: bool = False
    requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


def _refusal(code: str, status: int) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status)


def _diff(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for feature in ("extraction", "proactive"):
        key = f"{feature}_channel_ids"
        for cid in sorted(set(after[key]) - set(before[key]), key=int):
            results.append(_result(f"{feature}_on", cid, None))
        for cid in sorted(set(before[key]) - set(after[key]), key=int):
            results.append(_result(f"{feature}_off", cid, None))
    for feature in ("digest", "onboarding"):
        key = f"{feature}_channel_id"
        interval = after["digest_interval_seconds"] if feature == "digest" else None
        if before[key] != after[key]:
            if after[key] is None:
                results.append(_result(f"{feature}_off", before[key], interval))
            elif before[key] is None:
                results.append(_result(f"{feature}_on", after[key], interval))
            else:
                results.append(_result(f"{feature}_update", after[key], interval))
    return results


def _result(kind: str, channel_id: str, interval: int | None) -> dict[str, Any]:
    return {
        "kind": kind,
        "channel_id": channel_id,
        "interval_seconds": interval,
        "status": "applied",
        "problems": [],
    }


def add_fake_bot_setup_routes(app: FastAPI, state: FakeBotSetupState) -> None:
    """Add the two setup routes to a stand-in bot application."""

    async def read_request(request: Request, path: str) -> dict[str, Any] | Response:
        presented = request.headers.get("authorization", "")
        if not hmac.compare_digest(presented.encode(), f"Bearer {state.secret}".encode()):
            return _refusal("unauthorized", 401)
        body = await request.json()
        state.requests.append((path, body))
        if state.hang_seconds is not None:
            await asyncio.sleep(state.hang_seconds)
        if state.routes_missing:
            return _refusal("not_found", 404)
        if state.garbage_body is not None:
            return Response(state.garbage_body, media_type="application/json")
        if state.fail_status is not None:
            return _refusal(state.fail_code, state.fail_status)
        if not state.enabled:
            return _refusal("setup_disabled", 503)
        return body

    @app.post("/internal/v1/guilds/setup/overview")
    async def overview(request: Request) -> Response:
        body = await read_request(request, "overview")
        if isinstance(body, Response):
            return body
        summaries = {}
        for guild_id in body["guild_ids"]:
            guild = state.guilds.get(guild_id)
            if guild and body["actor_user_id"] in guild.admins:
                count = sum(
                    bool(value)
                    for key, value in guild.state.items()
                    if key.endswith(("_channel_id", "_channel_ids"))
                )
                summaries[guild_id] = {"features": count, "tier": guild.tier, "trial": guild.trial}
        return JSONResponse({"summaries": summaries})

    async def gate(request: Request, path: str) -> tuple[dict[str, Any], FakeSetupGuild] | Response:
        body = await read_request(request, path)
        if isinstance(body, Response):
            return body
        guild = state.guilds.get(body["guild_id"])
        if guild is None:
            return _refusal("lyvure_not_in_guild", 404)
        actor = body["actor_user_id"]
        if actor not in guild.admins:
            if actor in guild.members:
                return _refusal("actor_not_permitted", 403)
            return _refusal("actor_not_member", 403)
        return body, guild

    @app.post("/internal/v1/guilds/setup/state")
    async def setup_state(request: Request) -> Response:
        checked = await gate(request, "state")
        if isinstance(checked, Response):
            return checked
        _, guild = checked
        return JSONResponse(
            {
                "revision": revision_of(guild.state),
                "state": guild.state,
                "channels": guild.channels,
                "plan": {
                    "tier": guild.tier,
                    "trial": guild.trial,
                    "allowed_features": guild.allowed_features,
                    "capture_channel_limit": guild.capture_channel_limit,
                },
                "capture_notice": False,
                "digest_intervals": DIGEST_INTERVALS,
            }
        )

    @app.post("/internal/v1/guilds/setup/apply")
    async def setup_apply(request: Request) -> Response:
        checked = await gate(request, "apply")
        if isinstance(checked, Response):
            return checked
        body, guild = checked
        if body["expected_revision"] != revision_of(guild.state):
            return _refusal("stale_revision", 409)
        results = _diff(guild.state, body["desired"])
        if any(
            r["kind"].endswith(("_on", "_update"))
            and r["kind"].split("_")[0] not in guild.allowed_features
            for r in results
        ):
            return _refusal("pro_required", 403)
        if (
            guild.capture_channel_limit is not None
            and any(r["kind"] == "extraction_on" for r in results)
            and len(body["desired"]["extraction_channel_ids"]) > guild.capture_channel_limit
        ):
            return _refusal("capture_channel_limit", 403)
        before = guild.state.get("locale")
        guild.state = dict(body["desired"])
        guild.state.setdefault("locale", before)
        changed = bool(results) or before != guild.state["locale"]
        return JSONResponse(
            {
                "outcome": "complete" if changed else "nothing_to_do",
                "results": results,
                "revision": revision_of(guild.state),
                "state": guild.state,
            }
        )
