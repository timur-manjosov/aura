"""A stand-in for the bot's internal knowledge and review API, implementing its contract in memory.

The web backend's knowledge tests drive their routes against this, the way the
setup tests use fake_bot_setup.py. It implements what the web backend depends
on -- the shared secret first, both switches, the actor check, server-scoped
reads, the review rules (`candidate_resolved` for anything not open in this
server, `contradiction_unconfirmed` without the acknowledgement) and the
answer shapes. tests/test_knowledge_contract.py at the repository root drives
the web backend's real client against the REAL bot API and against this
stand-in to prove the two agree.

Failure switches let a test make the "bot" fail with a status, say nonsense
(`garbage_body`), answer a hand-written body (`override_body`), hang, be
switched off, or be an older bot that has no knowledge routes at all.
"""

from __future__ import annotations

import asyncio
import hmac
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

CREATED_AT = "2026-12-17T10:00:00+00:00"


def fact(
    fact_id: int,
    content: str,
    *,
    guild_id: str,
    status: str = "active",
    successor_id: int | None = None,
    predecessor_ids: list[int] | None = None,
    category: str | None = None,
    message_id: int | None = None,
) -> dict[str, Any]:
    """One fact as the bot reports it."""
    return {
        "id": fact_id,
        "content": content,
        "status": status,
        "created_at": CREATED_AT,
        "superseded_at": CREATED_AT if status == "superseded" else None,
        "category": category,
        "successor_id": successor_id,
        "predecessor_ids": predecessor_ids or [],
        "source_url": (
            None
            if message_id is None
            else f"https://discord.com/channels/{guild_id}/11/{message_id}"
        ),
    }


def candidate(
    pending_id: int,
    content: str,
    *,
    guild_id: str,
    similar: dict[str, Any] | None = None,
    relationship: str | None = None,
) -> dict[str, Any]:
    """One open candidate as the bot reports it."""
    return {
        "id": pending_id,
        "content": content,
        "category": "rule",
        "created_at": CREATED_AT,
        "source_url": f"https://discord.com/channels/{guild_id}/11/{1000 + pending_id}",
        "similar_fact": similar,
        "relationship": (
            None
            if relationship is None
            else {"kind": relationship, "reasoning": "The model's reason."}
        ),
    }


def data_overview() -> dict[str, Any]:
    """A data overview as the bot reports it."""
    return {
        "counts": {
            "facts_active": 2,
            "facts_superseded": 1,
            "links": 0,
            "candidates_open": 1,
            "candidates_confirmed": 3,
            "candidates_discarded": 4,
        },
        "capture": {
            "extraction_channels": 1,
            "proactive_channels": 0,
            "digest_on": False,
            "onboarding_on": True,
        },
        "retention": {
            "guild_purge_grace_days": 30,
            "departure_purge_active": False,
            "proactive_signal_days": 90,
            "ask_member_id_days": 2,
            "onboarding_send_days": 30,
        },
        "privacy": {
            "privacy_info": True,
            "data_deletion": False,
            "data_export": False,
            "ai_label": False,
            "encryption_at_rest": False,
        },
    }


@dataclass
class FakeKnowledgeGuild:
    """One server the stand-in bot is in, with what it knows."""

    admins: set[str]
    members: set[str] = field(default_factory=set)
    facts: list[dict[str, Any]] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class FakeBotKnowledgeState:
    """The stand-in's memory, plus the failure switches tests use."""

    secret: str = "fake-bot-internal-api-shared-secret-000000000000"
    knowledge_enabled: bool = True
    review_enabled: bool = True
    guilds: dict[str, FakeKnowledgeGuild] = field(default_factory=dict)
    fail_status: int | None = None
    fail_code: str = "internal_error"
    garbage_body: bytes | None = None
    override_body: dict[str, Any] | None = None
    hang_seconds: float | None = None
    routes_missing: bool = False
    requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    next_fact_id: int = 1000


def _refusal(code: str, status: int) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status)


def add_fake_bot_knowledge_routes(app: FastAPI, state: FakeBotKnowledgeState) -> None:
    """Add the six knowledge and review routes to a stand-in bot application."""

    async def gate(
        request: Request, path: str, *, write: bool
    ) -> tuple[dict[str, Any], FakeKnowledgeGuild] | Response:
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
        if state.override_body is not None:
            return JSONResponse(state.override_body)
        if state.fail_status is not None:
            return _refusal(state.fail_code, state.fail_status)
        if not state.knowledge_enabled:
            return _refusal("knowledge_disabled", 503)
        if write and not state.review_enabled:
            return _refusal("review_disabled", 503)
        guild = state.guilds.get(body["guild_id"])
        if guild is None:
            return _refusal("lyvure_not_in_guild", 404)
        actor = body["actor_user_id"]
        if actor not in guild.admins:
            if actor in guild.members:
                return _refusal("actor_not_permitted", 403)
            return _refusal("actor_not_member", 403)
        return body, guild

    @app.post("/internal/v1/guilds/knowledge/facts")
    async def facts(request: Request) -> Response:
        checked = await gate(request, "facts", write=False)
        if isinstance(checked, Response):
            return checked
        body, guild = checked
        rows = sorted(guild.facts, key=lambda item: -item["id"])
        if body["status"] != "all":
            rows = [row for row in rows if row["status"] == body["status"]]
        if body["query"]:
            rows = [row for row in rows if body["query"].lower() in row["content"].lower()]
        if body["cursor"] is not None:
            rows = [row for row in rows if row["id"] < body["cursor"]]
        page = rows[: body["limit"]]
        more = len(rows) > body["limit"]
        return JSONResponse({"facts": page, "next_cursor": page[-1]["id"] if more else None})

    @app.post("/internal/v1/guilds/knowledge/fact")
    async def one_fact(request: Request) -> Response:
        checked = await gate(request, "fact", write=False)
        if isinstance(checked, Response):
            return checked
        body, guild = checked
        found = next((row for row in guild.facts if row["id"] == body["fact_id"]), None)
        if found is None:
            return _refusal("fact_not_found", 404)
        return JSONResponse({"fact": found, "history": [found], "linked": []})

    @app.post("/internal/v1/guilds/knowledge/digest-preview")
    async def preview(request: Request) -> Response:
        checked = await gate(request, "digest-preview", write=False)
        if isinstance(checked, Response):
            return checked
        body, _ = checked
        return JSONResponse(
            {"guild_id": body["guild_id"], "status": "ready", "blocks": ["Summary", "Play at six."]}
        )

    @app.post("/internal/v1/guilds/knowledge/data")
    async def data(request: Request) -> Response:
        checked = await gate(request, "data", write=False)
        if isinstance(checked, Response):
            return checked
        return JSONResponse(data_overview())

    @app.post("/internal/v1/guilds/review/candidates")
    async def candidates(request: Request) -> Response:
        checked = await gate(request, "candidates", write=False)
        if isinstance(checked, Response):
            return checked
        body, guild = checked
        rows = sorted(guild.candidates, key=lambda item: item["id"])
        if body["cursor"] is not None:
            rows = [row for row in rows if row["id"] > body["cursor"]]
        page = rows[: body["limit"]]
        more = len(rows) > body["limit"]
        return JSONResponse(
            {
                "pending_count": len(guild.candidates),
                "candidates": page,
                "next_cursor": page[-1]["id"] if more else None,
            }
        )

    def _take(guild: FakeKnowledgeGuild, pending_id: int) -> dict[str, Any] | None:
        return next((row for row in guild.candidates if row["id"] == pending_id), None)

    @app.post("/internal/v1/guilds/review/confirm")
    async def confirm(request: Request) -> Response:
        checked = await gate(request, "confirm", write=True)
        if isinstance(checked, Response):
            return checked
        body, guild = checked
        found = _take(guild, body["pending_id"])
        if found is None:
            return _refusal("candidate_resolved", 409)
        relationship = found["relationship"]
        if (
            relationship is not None
            and relationship["kind"] == "contradiction"
            and body["acknowledge_contradiction"] is not True
        ):
            return _refusal("contradiction_unconfirmed", 409)
        guild.candidates.remove(found)
        state.next_fact_id += 1
        guild.facts.append(fact(state.next_fact_id, found["content"], guild_id=body["guild_id"]))
        return JSONResponse({"fact_id": state.next_fact_id, "pending_count": len(guild.candidates)})

    @app.post("/internal/v1/guilds/review/discard")
    async def discard(request: Request) -> Response:
        checked = await gate(request, "discard", write=True)
        if isinstance(checked, Response):
            return checked
        body, guild = checked
        found = _take(guild, body["pending_id"])
        if found is None:
            return _refusal("candidate_resolved", 409)
        guild.candidates.remove(found)
        return JSONResponse({"pending_count": len(guild.candidates)})
