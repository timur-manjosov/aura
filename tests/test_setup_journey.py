"""Trace a new server through real commands, both APIs and the answer pipeline.

Notes
-----
Only Discord, the embedding and classifier outputs and the final provider
transport are stand-ins. There is no bot login, scheduler or external I/O.
Each run creates a fresh server and uses a second connection as the observer.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import httpx
import pytest
from web.backend.tests.helpers import FRONTEND_BASE

from lyvure.billing import PlanGate
from lyvure.commands import setup as setup_ui
from lyvure.commands.facts import add_fact_context_menu
from lyvure.commands.health import health_command
from lyvure.commands.help import help_command
from lyvure.commands.setup import SetupWizardView
from lyvure.commands.welcome import WelcomeSetupView
from lyvure.db.repository import get_active_facts
from lyvure.i18n import t
from lyvure.main import LyvureClient, build_intents
from lyvure.proactive.gate import ProactiveGateConfig
from lyvure.setup_api import SetupApi
from lyvure.setup_store import load_current_setup
from tests.local_dashboard import Dashboard, dashboard
from tests.test_answer_check import _response, _verdict
from tests.test_answer_contract import _reply
from tests.test_answer_v2_paths import _ask, _MatchingModel
from tests.test_plan_boundaries import DBPair, database_pair  # noqa:F401
from tests.test_plans_cost_brakes import _settings
from tests.test_proactive_listener import _make_message, _stub_detector
from tests.test_setup_api import ADMIN, GUILD, MEMBER, FakeDiscord, _guild, desired
from tests.test_setup_command import _click, _interaction, _interval_select, _pick, _press

PATH: Final = f"/api/setup/guilds/{GUILD}"
FACT: Final = "The library opens every Friday at 17:00."
QUESTION: Final = "When does the library open on Friday?"
LANGUAGE: Final = "en-US"
SETUP: Final = desired(
    extraction_channel_ids=["11"],
    digest_channel_id="13",
    onboarding_channel_id="14",
    proactive_channel_ids=["12"],
    locale=LANGUAGE,
)


@dataclass
class Server:
    client: LyvureClient
    guild: MagicMock
    web: Dashboard
    api: SetupApi
    observer: aiosqlite.Connection
    welcome: WelcomeSetupView

    def interaction(self, **kw: Any) -> MagicMock:
        interaction = _interaction(self.client, self.guild, **kw)
        interaction.created_at = datetime.now(UTC)
        interaction.channel_id = 12
        return interaction

    async def read(self) -> dict[str, Any]:
        response = await self.web.browsers[0].get(PATH)
        assert response.status_code == 200
        data: dict[str, Any] = response.json()
        return data

    async def save(self, revision: str, wanted: dict[str, Any]) -> httpx.Response:
        return await self.web.browsers[0].post(
            f"{PATH}/apply",
            headers={"Origin": FRONTEND_BASE, "X-Lyvure-Request": "setup"},
            json={"expected_revision": revision, "desired": wanted},
        )

    async def configure(self) -> SetupWizardView:
        interaction = self.interaction()
        interaction.message = MagicMock(guild=self.guild, author=self.client.user)
        await self.welcome.children[0].callback(interaction)
        opened = interaction.followup.send.await_args.kwargs
        assert opened["ephemeral"]
        view = opened["view"]
        assert isinstance(view, SetupWizardView)
        for channel in (11, 13, 14, 12):
            await _pick(view, self.client, self.guild, [channel])
            await _press(view, self.client, self.guild, "setup_button_next")
        await _click(view, _interval_select(view), self.interaction(data={"values": [LANGUAGE]}))
        return view

    async def add_source(self) -> int:
        """Save the first fact through the moderator's context action."""
        interaction = self.interaction()
        interaction.response.send_modal = AsyncMock()
        source = MagicMock(spec=discord.Message)
        source.guild = self.guild
        source.channel = self.guild.get_channel(11)
        source.author = MagicMock(id=ADMIN)
        source.id = discord.utils.time_snowflake(interaction.created_at - timedelta(minutes=1))
        source.content = FACT
        await add_fact_context_menu.callback(interaction, source)
        modal = interaction.response.send_modal.await_args.args[0]
        submission = self.interaction()
        modal.content_input._value = FACT  # Discord submits the field, including unchanged text.
        await modal.on_submit(submission)
        (stored,) = await get_active_facts(self.observer, GUILD)
        assert stored.content == FACT
        assert stored.message_id == source.id
        return source.id


@pytest.fixture
async def server(pair: DBPair, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Server]:
    monkeypatch.setattr(setup_ui, "OPEN_GATE", setup_ui.SetupOpenGate())
    settings = _settings(
        llm_api_key="test",
        synthesis_model="test/synthesis",
        grounding_check_model="other/check",
        answer_format="v2",
        proactive_answer_format="v2",
        proactive_grace_period_seconds=0,
        privacy_info_enabled=False,
    )
    gate = PlanGate.from_settings(settings, records=[])
    guild = _guild()
    guild.system_channel = guild.get_channel(13)
    for channel in guild.text_channels:
        channel.permissions_for.return_value = discord.Permissions.all()
        channel.mention = f"<#{channel.id}>"
    client = LyvureClient(intents=build_intents(), settings=settings)
    client.db = pair[0]
    client.plan_gate = gate
    client.embedding_model = _MatchingModel()
    client.question_detector = _stub_detector(score=1)
    client.fact_worthiness_detector = MagicMock()
    client.gate_config = ProactiveGateConfig.from_settings(settings)
    client._connection.user = MagicMock(id=55555)
    await client.on_guild_join(guild)
    assert gate.trial_ends_at(GUILD) is not None
    guild.system_channel.send.assert_awaited_once()
    welcome = guild.system_channel.send.await_args.kwargs["view"]
    assert isinstance(welcome, WelcomeSetupView)
    guild.system_channel.send.reset_mock()
    gateway = FakeDiscord(guilds={GUILD: guild})
    api = SetupApi(
        conn=pair[0],
        gate=gate,
        client=gateway,
        enabled=True,
        capture_notice=False,
        settings=settings,
        intents=client.intents,
    )
    async with dashboard(
        pair[0], gate, guild_id=GUILD, managers=(ADMIN,), discord=gateway, setup=api
    ) as web:
        yield Server(client, guild, web, api, pair[1], welcome)


@pytest.mark.parametrize("surface", ["discord", "web"])
async def test_invite_to_first_sourced_answers(server: Server, surface: str) -> None:
    help_request = server.interaction()
    await help_command.callback(help_request)
    text = help_request.response.send_message.await_args.kwargs["embed"].description
    assert "/lyvure-setup" in text and "/lyvure-health" in text and "/lyvure-ask" in text
    empty = await server.read()
    assert empty["plan"]["trial"] and empty["plan"]["tier"] == "pro"
    assert set(empty["health"]["issues"]) == {"no_facts", "no_channels"}
    if surface == "discord":
        view = await server.configure()
        await _press(view, server.client, server.guild, "setup_button_apply")
        assert view.finished
    else:
        response = await server.save(empty["revision"], SETUP)
        assert response.status_code == 200 and response.json()["outcome"] == "complete"
    configured = await server.read()
    assert configured["state"] == SETUP
    assert configured["health"]["issues"] == {"no_facts": []}
    source_id = await server.add_source()
    assert (await server.read())["health"]["issues"] == {}
    check = server.interaction()
    await health_command.callback(check)
    result = check.followup.send.await_args.kwargs
    assert result["ephemeral"] and t("health_ready", LANGUAGE) in result["embed"].description

    answer = json.dumps(
        _reply(
            request_reading=QUESTION,
            lead=FACT,
            relations=[],
            points=[],
            fact_notes=[{"n": 1, "covers": "opening hours"}],
            used_fact_numbers=[1],
        )
    )
    verdict = _verdict(("L", [], True))
    proactive = json.dumps(dict(json.loads(answer), message_kind="sincere_request"))
    provider = AsyncMock(
        side_effect=[_response(value) for value in (answer, verdict, proactive, verdict)]
    )
    slash = server.interaction(user_id=MEMBER, manage_guild=False)
    message = _make_message(guild_id=GUILD, channel_id=12, content=QUESTION)
    message.guild = server.guild
    message.channel = server.guild.get_channel(12)
    message.author.id = MEMBER
    message.created_at = slash.created_at
    message.id = discord.utils.time_snowflake(message.created_at)
    with patch("lyvure.answer_contract.litellm.acompletion", provider):
        await _ask(slash, QUESTION)
        await server.client.on_message(message)
    assert [call.kwargs["model"] for call in provider.await_args_list] == [
        "test/synthesis",
        "other/check",
    ] * 2
    for sent in (slash.followup.send, message.channel.send):
        sent.assert_awaited_once()
        data = sent.await_args.kwargs
        assert not data["allowed_mentions"].everyone
        card = json.dumps(data["embed"].to_dict())
        assert FACT in card and f"/{GUILD}/11/{source_id}" in card
    for ledger in ("ask_calls", "proactive_posts"):
        assert await server.observer.execute_fetchall(f"SELECT COUNT(*) FROM {ledger}") == [(1,)]


@pytest.mark.parametrize("first", ["discord", "web"])
async def test_two_editors_one_reviewed_revision(server: Server, first: str) -> None:
    """Hold both operations immediately before persistence. Only the winner writes."""
    from lyvure.setup_flow import ApplyReport
    from lyvure.setup_store import apply_setup

    start = await server.read()
    wizard = await server.configure()
    desired_web = desired(extraction_channel_ids=["12"], locale="pl")
    both = asyncio.Barrier(2)
    committed = asyncio.Event()

    def coordinate(surface: str) -> Callable[..., Awaitable[ApplyReport]]:
        async def submit(*args: Any, **kwargs: Any) -> ApplyReport:
            await both.wait()
            if first != surface:
                await committed.wait()
            try:
                return await apply_setup(*args, **kwargs)
            finally:
                committed.set()

        return submit

    with (
        patch("lyvure.commands.setup.apply_setup", coordinate("discord")),
        patch("lyvure.setup_api.apply_setup", coordinate("web")),
    ):
        async with asyncio.timeout(10):
            discord_apply, web_apply = await asyncio.gather(
                _press(wizard, server.client, server.guild, "setup_button_apply"),
                server.save(start["revision"], desired_web),
            )
    outcome = discord_apply.edit_original_response.await_args.kwargs["embed"].description
    stored = (await server.read())["state"]
    if first == "web":
        assert web_apply.status_code == 200 and stored == desired_web
        assert outcome == t("setup_stale", LANGUAGE)
    else:
        assert outcome.startswith(t("setup_result_complete", LANGUAGE))
        assert web_apply.status_code == 409 and web_apply.json()["error"] == "setup_stale"
        assert stored == SETUP


async def test_discord_review_and_removed_channel(server: Server) -> None:
    wizard = await server.configure()
    for change in ({"manage_guild": False}, {"user_id": MEMBER}):
        refused = await _press(wizard, server.client, server.guild, "setup_button_apply", **change)
        assert refused.response.send_message.await_args.kwargs["ephemeral"]
        assert not wizard.finished
    assert (await server.read())["state"] == desired(locale=None)
    server.guild.channels_by_id.pop(11)
    server.guild.text_channels = [c for c in server.guild.text_channels if c.id != 11]
    submitted = await _press(wizard, server.client, server.guild, "setup_button_apply")
    result = submitted.edit_original_response.await_args.kwargs["embed"].description
    assert t("setup_problem_not_found", LANGUAGE) in result
    assert (await server.read())["state"] == dict(SETUP, extraction_channel_ids=[])


async def test_server_reports_missing_inputs_and_recovery(server: Server) -> None:
    before = await server.read()
    server.guild.preferred_locale = "unsupported"
    invalid = await server.save(before["revision"], dict(SETUP, locale="unsupported"))
    assert invalid.status_code == 400
    assert (await server.read())["revision"] == before["revision"]
    server.api.intents = discord.Intents.none()
    response = await server.save(before["revision"], dict(SETUP, locale=None))
    assert response.status_code == 200
    server.guild.get_channel(11).permissions_for.return_value = discord.Permissions.none()
    report = (await server.read())["health"]
    assert report["language"] == "en-US"
    assert {"locale", "content", "members", "view", "no_facts"} <= report["issues"].keys()
    assert report["issues"]["view"] == ["11"]
    server.api.intents = build_intents()
    server.guild.preferred_locale = "tr"
    server.guild.get_channel(11).permissions_for.return_value = discord.Permissions.all()
    cleared = (await server.read())["health"]
    assert cleared["issues"] == {"no_facts": []} and cleared["language"] == "tr"
    server.web.discord.users[str(ADMIN)].guild_permissions.clear()
    response = await server.save(response.json()["revision"], desired(locale=None))
    assert response.status_code == 403
    check = await load_current_setup(server.observer, guild_id=GUILD)
    assert check.extraction_channel_ids == frozenset({11})
