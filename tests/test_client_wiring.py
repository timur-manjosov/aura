"""Tests for LyvureClient's own event wiring, without a gateway connection.

The listener's decisions are covered in test_proactive_listener.py; what is
covered here is the part that only exists in main.py -- that on_message is
actually reachable, actually delegates, and cannot blow up on a message that
arrives before startup has finished.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest
from pydantic import SecretStr

import lyvure.main
from lyvure.backfill import ClientBackfillGateway
from lyvure.billing import PlanGate
from lyvure.config import Settings
from lyvure.db.extraction_channel_config import set_extraction_enabled
from lyvure.db.extraction_queue import count_queued
from lyvure.db.repository import init_schema
from lyvure.knowledge_api import KnowledgeApi
from lyvure.main import LyvureClient, build_intents
from lyvure.proactive.gate import ProactiveGateConfig
from lyvure.proactive.grace import GraceRegistry
from lyvure.retrieval.stopwords import StopwordLoadError
from lyvure.setup_api import SetupApi

GUILD_A = 100000000000000001


def _settings() -> Settings:
    return Settings(_env_file=None, discord_token="fake-token")  # type: ignore[call-arg]


def _client() -> LyvureClient:
    return LyvureClient(intents=build_intents(), settings=_settings())


def _make_message() -> MagicMock:
    message = MagicMock(spec=discord.Message)
    message.content = "where are the rules?"
    message.guild = MagicMock()
    message.guild.id = GUILD_A
    message.channel = MagicMock()
    message.channel.id = 5
    message.id = 9
    message.author = MagicMock()
    message.author.bot = False
    message.webhook_id = None
    message.interaction_metadata = None
    message.type = discord.MessageType.default
    return message


class TestIntents:
    def test_message_content_intent_is_requested(self) -> None:
        # Without it every message arrives with empty content and the whole
        # detector silently scores nothing, forever.
        assert build_intents().message_content is True

    def test_members_intent_is_requested(self) -> None:
        # Privileged, same as message_content above: if the Discord Developer
        # Portal setting is off, Discord refuses the whole gateway connection
        # (PrivilegedIntentsRequired), not just on_member_join / Phase 3d's
        # onboarding trigger. Both must ALSO be enabled in the portal; see
        # build_intents' docstring.
        assert build_intents().members is True


_STARTUP_ATTRIBUTES = (
    "db",
    "question_detector",
    "fact_worthiness_detector",
    "embedding_model",
    "gate_config",
    "plan_gate",
)


def _started_client() -> LyvureClient:
    """A client with every dependency setup_hook would have installed."""
    client = _client()
    client.db = MagicMock()
    client.question_detector = MagicMock()
    client.fact_worthiness_detector = MagicMock()
    client.embedding_model = MagicMock()
    client.gate_config = MagicMock()
    client.plan_gate = PlanGate.unenforced()
    return client


class TestOnMessage:
    async def test_a_message_is_handed_to_the_listener_with_the_clients_own_dependencies(
        self,
    ) -> None:
        client = _started_client()
        message = _make_message()

        with patch("lyvure.main.handle_extraction_message", AsyncMock()):
            with patch("lyvure.main.handle_message", AsyncMock()) as handler:
                await client.on_message(message)

        handler.assert_awaited_once()
        args, kwargs = handler.call_args
        assert args[0] is message
        assert kwargs["db"] is client.db
        assert kwargs["detector"] is client.question_detector
        assert kwargs["model"] is client.embedding_model
        assert kwargs["config"] is client.gate_config
        # Phase 2a-3: the responder needs settings to resolve the proactive
        # model and check whether an LLM is configured at all.
        assert kwargs["settings"] is client.settings
        # Phase 2b-1: the listener needs the client's own long-lived grace
        # registry, not a fresh one per message, so cancellation state
        # actually carries across messages.
        assert kwargs["grace_registry"] is client.grace_registry
        # Phase 4c: the one plan gate every Pro trigger asks.
        assert kwargs["plan_gate"] is client.plan_gate

    async def test_the_same_message_also_reaches_the_extraction_path_independently(
        self,
    ) -> None:
        # Phase 3a-2: both passive paths see the same raw message, as siblings
        # rather than as a chain. The dependencies each receives are what proves
        # they are genuinely separate -- extraction gets the fact-worthiness
        # detector and never the question detector, so neither path's gate can
        # be silently reused for the other's decision (the collision
        # reports/phase-3-pre-analysis.md Section 1c warned about).
        client = _started_client()
        message = _make_message()

        with patch("lyvure.main.handle_message", AsyncMock()):
            with patch("lyvure.main.handle_extraction_message", AsyncMock()) as extractor:
                await client.on_message(message)

        extractor.assert_awaited_once()
        args, kwargs = extractor.call_args
        assert args[0] is message
        assert kwargs["db"] is client.db
        assert kwargs["detector"] is client.fact_worthiness_detector
        assert kwargs["detector"] is not client.question_detector
        assert kwargs["settings"] is client.settings
        assert kwargs["plan_gate"] is client.plan_gate

    @pytest.mark.parametrize("missing", _STARTUP_ATTRIBUTES)
    async def test_a_message_arriving_before_startup_finishes_is_skipped_not_crashed(
        self, missing: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Unreachable in production (setup_hook completes before the gateway
        # delivers anything), so the cost of being wrong about that would be
        # an AttributeError on every single message. Parametrized over every
        # dependency, because a guard that checks four of five is a guard
        # that fails on the fifth -- and Phase 3a-2 added the fifth.
        client = _started_client()
        setattr(client, missing, None)

        with patch("lyvure.main.handle_extraction_message", AsyncMock()) as extractor:
            with patch("lyvure.main.handle_message", AsyncMock()) as handler:
                with caplog.at_level(logging.WARNING):
                    await client.on_message(_make_message())

        handler.assert_not_awaited()
        extractor.assert_not_awaited()
        assert any(record.levelno >= logging.WARNING for record in caplog.records)

    @pytest.mark.parametrize("attribute", _STARTUP_ATTRIBUTES)
    async def test_a_fresh_client_starts_with_nothing_installed(self, attribute: str) -> None:
        assert getattr(_client(), attribute) is None

    def test_a_fresh_client_already_has_a_grace_registry(self) -> None:
        # Unlike the setup_hook-installed dependencies above, the grace
        # registry needs no async setup and no settings -- it is built
        # eagerly in __init__, the same way a restart is meant to leave it:
        # empty, ready, and requiring no recovery step (see lyvure.proactive.grace).
        assert isinstance(_client().grace_registry, GraceRegistry)


def _make_member() -> MagicMock:
    member = MagicMock(spec=discord.Member)
    member.id = 42
    member.bot = False
    member.guild = MagicMock()
    member.guild.id = GUILD_A
    member.joined_at = None
    return member


_ONBOARDING_STARTUP_ATTRIBUTES = ("db", "onboarding_gateway", "plan_gate")


class TestOnMemberJoin:
    async def test_a_join_is_handed_to_the_listener_with_the_clients_own_dependencies(
        self,
    ) -> None:
        client = _client()
        client.db = MagicMock()
        client.onboarding_gateway = MagicMock()
        client.plan_gate = PlanGate.unenforced()
        member = _make_member()

        with patch("lyvure.main.handle_member_join", AsyncMock()) as handler:
            await client.on_member_join(member)

        handler.assert_awaited_once()
        args, kwargs = handler.call_args
        assert args[0] is member
        assert kwargs["db"] is client.db
        assert kwargs["gateway"] is client.onboarding_gateway
        assert kwargs["settings"] is client.settings
        assert kwargs["plan_gate"] is client.plan_gate

    @pytest.mark.parametrize("missing", _ONBOARDING_STARTUP_ATTRIBUTES)
    async def test_a_join_before_startup_finishes_is_skipped_not_crashed(
        self, missing: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client()
        client.db = MagicMock()
        client.onboarding_gateway = MagicMock()
        client.plan_gate = PlanGate.unenforced()
        setattr(client, missing, None)

        with patch("lyvure.main.handle_member_join", AsyncMock()) as handler:
            with caplog.at_level(logging.WARNING):
                await client.on_member_join(_make_member())

        handler.assert_not_awaited()
        assert any(record.levelno >= logging.WARNING for record in caplog.records)

    def test_a_fresh_client_has_no_onboarding_gateway_yet(self) -> None:
        assert _client().onboarding_gateway is None


class TestMessageDeleteAndEdit:
    """A deleted or edited message must stand down BOTH passive paths.

    Phase 2b-1 needed it to cancel a pending grace period; Phase 3a-2 needs it
    to withdraw the message from its pending extraction batch as well. Each
    test below asserts both, because the failure worth catching is one of the
    two being wired and the other quietly not.
    """

    async def test_a_deleted_message_notifies_both_passive_paths(self) -> None:
        client = _started_client()
        message = _make_message()

        with patch("lyvure.main.withdraw_message", AsyncMock()) as withdraw:
            with patch.object(client.grace_registry, "notice_message_gone") as notice:
                await client.on_message_delete(message)

        notice.assert_called_once_with(channel_id=message.channel.id, message_id=message.id)
        withdraw.assert_awaited_once_with(
            client.db, channel_id=message.channel.id, message_id=message.id
        )

    async def test_an_uncached_raw_deletion_also_notifies_both_passive_paths(self) -> None:
        client = _started_client()
        payload = MagicMock(spec=discord.RawMessageDeleteEvent)
        payload.channel_id = 5
        payload.message_id = 9

        with patch("lyvure.main.withdraw_message", AsyncMock()) as withdraw:
            with patch.object(client.grace_registry, "notice_message_gone") as notice:
                await client.on_raw_message_delete(payload)

        notice.assert_called_once_with(channel_id=5, message_id=9)
        withdraw.assert_awaited_once_with(client.db, channel_id=5, message_id=9)

    async def test_an_edited_message_notifies_both_passive_paths_using_the_after_state(
        self,
    ) -> None:
        client = _started_client()
        before = _make_message()
        after = _make_message()
        after.content = "a different question now"

        with patch("lyvure.main.withdraw_message", AsyncMock()) as withdraw:
            with patch.object(client.grace_registry, "notice_message_gone") as notice:
                await client.on_message_edit(before, after)

        notice.assert_called_once_with(channel_id=after.channel.id, message_id=after.id)
        withdraw.assert_awaited_once_with(
            client.db, channel_id=after.channel.id, message_id=after.id
        )

    async def test_a_deletion_before_startup_finishes_does_not_crash(self) -> None:
        # on_message_delete can fire before setup_hook has installed the
        # database (a gateway event racing startup), and an unguarded call
        # would be an AttributeError on a connection that is still None. The
        # grace registry exists from __init__ and is still notified.
        client = _client()

        with patch.object(client.grace_registry, "notice_message_gone") as notice:
            await client.on_message_delete(_make_message())

        notice.assert_called_once()


class TestGateConfiguration:
    def test_the_gate_config_is_built_from_the_clients_settings(self) -> None:
        # Built once in setup_hook, not per message. Asserted through the same
        # mapping production uses, so a setting renamed on one side and not the
        # other cannot pass.
        settings = _settings()

        config = ProactiveGateConfig.from_settings(settings)

        assert config.daily_cap == settings.proactive_daily_cap
        assert config.cooldown_seconds == settings.proactive_cooldown_seconds

    def test_the_shipped_defaults_produce_a_valid_gate_configuration(self) -> None:
        # The defaults in config.py are placeholders that will be retuned. A
        # retuning that lands outside the ranges the gate accepts must fail
        # here, at build time, rather than at a deployment's startup.
        assert ProactiveGateConfig.from_settings(_settings())


class TestBackgroundTasks:
    """Both long-lived tasks must be stopped before the connection they use is.

    Closing the database first lets an in-flight sweep or digest hit a closed
    connection and log an exception on the way out of a clean shutdown -- noise
    that reads exactly like a real fault in a container log after a restart.
    Phase 3e added a second task and Phase 3b a third, so this is also the guard
    against a future fourth one being created and never cancelled.
    """

    _BACKGROUND_TASKS = ("extraction_sweeper", "digest_scheduler", "backfill_worker")

    @pytest.mark.parametrize("attribute", _BACKGROUND_TASKS)
    def test_a_fresh_client_has_no_background_task_yet(self, attribute: str) -> None:
        assert getattr(_client(), attribute) is None

    async def test_close_cancels_every_background_task_before_closing_the_database(
        self,
    ) -> None:
        client = _started_client()
        client.db = AsyncMock()
        order: list[str] = []

        async def forever(name: str, running: asyncio.Event) -> None:
            running.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                order.append(name)
                raise

        running = {name: asyncio.Event() for name in self._BACKGROUND_TASKS}
        for name in self._BACKGROUND_TASKS:
            setattr(client, name, asyncio.create_task(forever(name, running[name])))
        # Every task must actually be RUNNING before close(): a task cancelled
        # before its first step never reaches its own except clause, which would
        # make the recorded order an artifact of the scheduler rather than of
        # close()'s own sequencing.
        await asyncio.gather(*(event.wait() for event in running.values()))
        client.db.close = AsyncMock(side_effect=lambda: order.append("db"))
        # Phase 4c: the internal billing API is the only writer of subscription
        # state, so it must stop before anything else -- no write may start
        # against a connection that is about to close.
        internal_api = MagicMock()
        internal_api.stop = AsyncMock(side_effect=lambda: order.append("internal_api"))
        client.internal_api = internal_api

        with patch.object(discord.Client, "close", AsyncMock()):
            await client.close()

        assert order == ["internal_api", *self._BACKGROUND_TASKS, "db"]
        assert all(getattr(client, name) is None for name in self._BACKGROUND_TASKS)
        assert client.internal_api is None

    async def test_close_works_before_startup_ever_created_the_tasks(self) -> None:
        # A process that fails during setup_hook still gets closed.
        client = _client()

        with patch.object(discord.Client, "close", AsyncMock()):
            await client.close()


@pytest.fixture(autouse=True)
def _p7a_startup_isolated() -> Iterator[None]:
    """Keep P7a's start-up steps (migration, ledger file, purge job) out of these wiring tests.

    They open real files and start a task that runs forever; their own tests
    are in test_deletion_ledger.py and test_p7a_wiring.py.
    """
    with (
        patch("lyvure.db.bootstrap.verify_data_obligations_schema", AsyncMock(return_value=[])),
        patch("lyvure.main.DeletionLedger.open", AsyncMock(return_value=MagicMock())),
        patch("lyvure.main.reapply_ledger", AsyncMock()),
        patch("lyvure.main.prepare_for_service", AsyncMock()),
        patch("lyvure.main.run_purge_sweeper", AsyncMock()),
    ):
        yield


class TestBackfillWiring:
    """Phase 3b's worker is started once, with the dependencies it must share.

    The one that matters is the detector. Backfill runs the SAME first filter
    live extraction runs, so it must be handed the fact-worthiness detector and
    provably not the question detector -- two instances of the same thing would
    be two places a future exemplar change has to land, and the wrong instance
    would silently score history against the wrong exemplars.
    """

    async def test_setup_hook_starts_the_worker_with_the_shared_detector(self) -> None:
        client = _client()
        client.db = MagicMock()
        client.embedding_model = MagicMock()
        fact_worthiness = MagicMock(name="fact_worthiness_detector")
        question = MagicMock(name="question_detector")

        started: dict[str, object] = {}

        async def fake_worker(db, model, gateway, detector, *, settings, plan_gate) -> None:
            started.update(
                db=db,
                model=model,
                gateway=gateway,
                detector=detector,
                settings=settings,
                plan_gate=plan_gate,
            )
            await asyncio.Event().wait()

        with (
            patch("lyvure.main.connect_database", AsyncMock(return_value=client.db)),
            patch("lyvure.main.load_subscription_records", AsyncMock(return_value=[])),
            patch("lyvure.db.bootstrap.init_schema", AsyncMock()),
            patch("lyvure.db.bootstrap.verify_signal_schema", AsyncMock()),
            patch("lyvure.db.bootstrap.verify_pending_facts_schema", AsyncMock()),
            patch("lyvure.main.asyncio.to_thread", AsyncMock(return_value=client.embedding_model)),
            patch("lyvure.main.QuestionDetector.create", AsyncMock(return_value=question)),
            patch(
                "lyvure.main.create_fact_worthiness_detector",
                AsyncMock(return_value=fact_worthiness),
            ),
            patch("lyvure.main.run_extraction_sweeper", AsyncMock()),
            patch("lyvure.main.run_digest_scheduler", AsyncMock()),
            patch("lyvure.main.run_backfill_worker", fake_worker),
            patch.object(client.tree, "sync", AsyncMock()),
        ):
            await client.setup_hook()
            # Let the freshly created task reach its first await.
            await asyncio.sleep(0)

            assert client.backfill_worker is not None
            assert started["detector"] is fact_worthiness
            assert started["detector"] is not question
            assert started["db"] is client.db
            assert started["model"] is client.embedding_model
            assert started["settings"] is client.settings
            assert started["plan_gate"] is client.plan_gate
            assert isinstance(started["gateway"], ClientBackfillGateway)

            client.backfill_worker.cancel()
            with pytest.raises(asyncio.CancelledError):
                await client.backfill_worker

    async def test_the_backfill_command_group_is_registered(self) -> None:
        client = _client()
        client.db = MagicMock()
        client.embedding_model = MagicMock()

        with (
            patch("lyvure.main.connect_database", AsyncMock(return_value=client.db)),
            patch("lyvure.main.load_subscription_records", AsyncMock(return_value=[])),
            patch("lyvure.db.bootstrap.init_schema", AsyncMock()),
            patch("lyvure.db.bootstrap.verify_signal_schema", AsyncMock()),
            patch("lyvure.db.bootstrap.verify_pending_facts_schema", AsyncMock()),
            patch("lyvure.main.asyncio.to_thread", AsyncMock(return_value=MagicMock())),
            patch("lyvure.main.QuestionDetector.create", AsyncMock()),
            patch("lyvure.main.create_fact_worthiness_detector", AsyncMock()),
            patch("lyvure.main.run_extraction_sweeper", AsyncMock()),
            patch("lyvure.main.run_digest_scheduler", AsyncMock()),
            patch("lyvure.main.run_backfill_worker", AsyncMock()),
            patch.object(client.tree, "sync", AsyncMock()),
        ):
            await client.setup_hook()

        names = {command.name for command in client.tree.get_commands()}
        assert "lyvure-backfill" in names


def _setup_hook_patches(client: LyvureClient, *, records: list[object] | None = None):
    """Everything setup_hook touches outside billing, replaced; billing left real unless patched."""
    return (
        patch("lyvure.main.connect_database", AsyncMock(return_value=client.db)),
        patch("lyvure.main.load_subscription_records", AsyncMock(return_value=records or [])),
        patch("lyvure.db.bootstrap.init_schema", AsyncMock()),
        patch("lyvure.db.bootstrap.verify_signal_schema", AsyncMock()),
        patch("lyvure.db.bootstrap.verify_pending_facts_schema", AsyncMock()),
        patch("lyvure.main.asyncio.to_thread", AsyncMock(return_value=MagicMock())),
        patch("lyvure.main.QuestionDetector.create", AsyncMock()),
        patch("lyvure.main.create_fact_worthiness_detector", AsyncMock()),
        patch("lyvure.main.run_extraction_sweeper", AsyncMock()),
        patch("lyvure.main.run_digest_scheduler", AsyncMock()),
        patch("lyvure.main.run_backfill_worker", AsyncMock()),
        patch.object(client.tree, "sync", AsyncMock()),
    )


class TestBillingWiring:
    """Phase 4c: the plan gate exists before any trigger can ask it, and the API only when configured."""

    async def test_the_subscriptions_table_is_migrated_before_the_gate_reads_it(self) -> None:
        client = _client()
        client.db = MagicMock()
        order: list[str] = []

        async def migrate(conn: object) -> None:
            assert conn is client.db
            order.append("migrate")

        async def load(conn: object) -> list[object]:
            order.append("load")
            return []

        patches = _setup_hook_patches(client)
        with contextlib.ExitStack() as stack:
            for index, active in enumerate(patches):
                if index != 1:  # 1 is load_subscription_records, replaced below
                    stack.enter_context(active)
            stack.enter_context(patch("lyvure.db.bootstrap.verify_subscriptions_schema", migrate))
            stack.enter_context(patch("lyvure.main.load_subscription_records", load))
            await client.setup_hook()

        assert order == ["migrate", "load"]

    async def test_setup_hook_builds_the_plan_gate_from_the_stored_subscriptions(self) -> None:
        client = _client()
        client.db = MagicMock()
        patches = _setup_hook_patches(client)
        with (
            patches[0],
            patches[1] as loader,
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            patches[7],
            patches[8],
            patches[9],
            patches[10],
            patches[11],
        ):
            await client.setup_hook()

        loader.assert_awaited_once_with(client.db)
        assert isinstance(client.plan_gate, PlanGate)
        # The shipped default: billing is not enforced until an operator says so.
        assert client.plan_gate.enforced is False

    async def test_the_internal_api_is_not_started_without_a_secret(self) -> None:
        client = _client()
        client.db = MagicMock()
        patches = _setup_hook_patches(client)
        with (
            patch("lyvure.main.start_internal_api", AsyncMock()) as starter,
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            patches[7],
            patches[8],
            patches[9],
            patches[10],
            patches[11],
        ):
            await client.setup_hook()

        starter.assert_not_awaited()
        assert client.internal_api is None

    async def test_the_internal_api_is_started_with_the_configured_address_and_the_gate(
        self,
    ) -> None:
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            discord_token="fake-token",
            internal_api_secret="s" * 48,
            internal_api_host="0.0.0.0",
            internal_api_port=9191,
        )
        client = LyvureClient(intents=build_intents(), settings=settings)
        client.db = MagicMock()
        server = MagicMock()
        patches = _setup_hook_patches(client)
        with (
            patch("lyvure.main.start_internal_api", AsyncMock(return_value=server)) as starter,
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            patches[7],
            patches[8],
            patches[9],
            patches[10],
            patches[11],
        ):
            await client.setup_hook()

        starter.assert_awaited_once()
        args, kwargs = starter.call_args
        assert args == (client.db, client.plan_gate)
        secret = kwargs.pop("secret")
        # Handed over still wrapped: the internal API unwraps it where it is used.
        assert isinstance(secret, SecretStr)
        assert secret.get_secret_value() == "s" * 48
        setup = kwargs.pop("setup")
        # The web dashboard's setup routes ride on the same API, dark by default.
        assert isinstance(setup, SetupApi)
        assert setup.enabled is False
        assert setup.gate is client.plan_gate and setup.conn is client.db
        knowledge = kwargs.pop("knowledge")
        # The knowledge and review routes ride on it too, both switches off.
        assert isinstance(knowledge, KnowledgeApi)
        assert knowledge.knowledge_enabled is False
        assert knowledge.review_enabled is False
        assert knowledge.conn is client.db
        # Stufe 6b: plan changes ask the bot's own permission check, which
        # reads the member through this client.
        assert kwargs.pop("discord") is client
        assert client.readiness is not None
        assert kwargs.pop("ready") == client.readiness.check
        assert kwargs == {"host": "0.0.0.0", "port": 9191}
        assert client.internal_api is server

    async def test_the_plan_command_is_registered(self) -> None:
        client = _client()
        client.db = MagicMock()
        patches = _setup_hook_patches(client)
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            patches[7],
            patches[8],
            patches[9],
            patches[10],
            patches[11],
        ):
            await client.setup_hook()

        assert "lyvure-plan" in {command.name for command in client.tree.get_commands()}

        for task_name in ("extraction_sweeper", "digest_scheduler", "backfill_worker"):
            task = getattr(client, task_name)
            if task is not None:
                task.cancel()


class TestAskRetrievalStartup:
    """Hybrid retrieval: its stopword files are read once at startup, and their absence is loud, not fatal."""

    @staticmethod
    async def _run_setup_hook(client: LyvureClient) -> None:
        async def to_thread(function: object, *args: object, **kwargs: object) -> object:
            # Only the stopword load really runs; the embedding model and the
            # detectors stay stubbed exactly as in _setup_hook_patches.
            if function is lyvure.main.shipped_stopword_lists:
                return lyvure.main.shipped_stopword_lists()
            return MagicMock()

        patches = _setup_hook_patches(client)
        with contextlib.ExitStack() as stack:
            for index, active in enumerate(patches):
                if index != 5:  # 5 is asyncio.to_thread, replaced below
                    stack.enter_context(active)
            stack.enter_context(patch("lyvure.main.asyncio.to_thread", to_thread))
            await client.setup_hook()

    async def test_the_ready_line_names_the_gate_and_every_locale(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client()
        client.db = MagicMock()
        with caplog.at_level(logging.INFO, logger="lyvure.main"):
            await self._run_setup_hook(client)
        [line] = [
            r.getMessage() for r in caplog.records if "/lyvure-ask retrieval" in r.getMessage()
        ]
        assert line == (
            "/lyvure-ask retrieval ready: similarity>=0.40, or word coverage>=0.50 with "
            "similarity>=0.05; ranked by similarity + 0.50 x coverage; stopwords for 9 locale(s)"
        )

    async def test_missing_stopword_files_warn_and_startup_continues(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = _client()
        client.db = MagicMock()

        def unreadable() -> None:
            raise StopwordLoadError("simulated")

        with (
            patch("lyvure.main.shipped_stopword_lists", unreadable),
            caplog.at_level(logging.INFO, logger="lyvure.main"),
        ):
            await self._run_setup_hook(client)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any("word matching unavailable" in r.getMessage() for r in warnings)
        assert not any("/lyvure-ask retrieval ready" in r.getMessage() for r in caplog.records)
        assert isinstance(client.plan_gate, PlanGate)  # the rest of startup ran


async def test_extraction_intake_is_not_queued_behind_the_grace_period() -> None:
    client = _started_client()
    entered, release, extracted = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def proactive(*args: object, **kwargs: object) -> None:
        entered.set()
        await release.wait()

    async def extract(*args: object, **kwargs: object) -> None:
        await entered.wait()
        extracted.set()

    with (
        patch("lyvure.main.handle_message", proactive),
        patch("lyvure.main.handle_extraction_message", extract),
    ):
        task = asyncio.create_task(client.on_message(_make_message()))
        try:
            async with asyncio.timeout(3):
                await extracted.wait()
            assert not task.done()
        finally:
            release.set()
            await task


@pytest.mark.parametrize("event", ["delete", "edit", "raw_edit", "bulk_delete", "unchanged"])
async def test_withdrawal_during_extraction_scoring_prevents_late_enqueue(event: str) -> None:
    client = _started_client()
    message = _make_message()
    message.author.id = 42
    message.channel.name = "events"
    message.created_at = datetime(2026, 1, 1, tzinfo=UTC)
    entered, resume = asyncio.Event(), asyncio.Event()

    async def score(_: str) -> float:
        entered.set()
        await resume.wait()
        return 1.0

    client.settings = Settings(
        _env_file=None,
        discord_token="fake-token",
        llm_api_key="fake-key",
        extraction_model="openrouter/fake/extraction",
    )
    client.fact_worthiness_detector.question_likeness = AsyncMock(side_effect=score)
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        client.db = db
        await set_extraction_enabled(
            db, guild_id=GUILD_A, channel_id=5, enabled=True, updated_by_id=1
        )
        with (
            patch("lyvure.main.handle_message", AsyncMock()),
            client.grace_registry.watch_answer(channel_id=5, asker_id=42, message_id=9) as watch,
        ):
            task = asyncio.create_task(client.on_message(message))
            try:
                async with asyncio.timeout(5):
                    await entered.wait()
                if event == "delete":
                    await client.on_message_delete(message)
                elif event == "edit":
                    await client.on_message_edit(message, message)
                elif event == "raw_edit":
                    payload = MagicMock(channel_id=5, message_id=9, cached_message=None)
                    payload.data = {"content": "New time"}
                    await client.on_raw_message_edit(payload)
                elif event == "bulk_delete":
                    await client.on_raw_bulk_message_delete(
                        MagicMock(channel_id=5, message_ids={8, 9})
                    )
            finally:
                resume.set()
                await task
            assert await count_queued(db) == int(event == "unchanged")
            assert bool(watch.stale_reason(deadline_seconds=60)) == (event != "unchanged")


async def test_bulk_delete_leaves_other_queued_messages_intact() -> None:
    from lyvure.db.extraction_queue import enqueue_message

    client = _started_client()
    now = datetime(2026, 1, 1, tzinfo=UTC)
    async with aiosqlite.connect(":memory:") as db:
        await init_schema(db)
        client.db = db
        for channel, mid in ((5, 8), (5, 9), (5, 10), (6, 8)):
            await enqueue_message(
                db,
                guild_id=GUILD_A,
                channel_id=channel,
                message_id=mid,
                channel_name="events",
                message_created_at=now,
                now=now,
                content="Event.",
            )
        await client.on_raw_bulk_message_delete(MagicMock(channel_id=5, message_ids={8, 9}))
        rows = await db.execute_fetchall(
            "SELECT channel_id,message_id FROM extraction_queue ORDER BY 1"
        )
        assert [tuple(row) for row in rows] == [(5, 10), (6, 8)]
