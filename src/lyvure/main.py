"""Entry point for the Lyvure Discord bot."""

from __future__ import annotations

import asyncio
import gc
import logging
import signal
import sys
from collections.abc import Awaitable, Callable
from contextlib import suppress
from functools import wraps
from typing import Any, Concatenate, Final

import aiosqlite
import discord
from discord import app_commands
from fastembed import TextEmbedding

from lyvure.backfill import ClientBackfillGateway, run_backfill_worker
from lyvure.billing import PlanGate
from lyvure.billing.internal_api import InternalApiServer, start_internal_api
from lyvure.billing.plan_gate import tiers_on
from lyvure.care.scan import run_care_sweeper
from lyvure.care.wake import CareScanWaker, register_waker
from lyvure.commands import (
    register_ask_command,
    register_backfill_command,
    register_config_command,
    register_data_admin_commands,
    register_digest_command,
    register_fact_commands,
    register_health_command,
    register_help_command,
    register_link_commands,
    register_onboarding_command,
    register_operator_commands,
    register_operator_privacy_commands,
    register_pending_command,
    register_plan_command,
    register_privacy_command,
    register_proactive_commands,
    register_setup_command,
    register_supersede_command,
)
from lyvure.commands.setup import OPEN_GATE
from lyvure.commands.welcome import WelcomedGuilds, WelcomeSetupView, post_welcome
from lyvure.config import ConfigurationError, ModelComponent, Settings, load_settings
from lyvure.db import fact_work
from lyvure.db.bootstrap import migrate
from lyvure.db.connection import utc_now
from lyvure.db.deletion import guilds_with_data
from lyvure.db.encryption import DatabaseOpenError, connect_database
from lyvure.db.guild_departures import clear_departure, mark_departed, reconcile_departures
from lyvure.db.guild_trials import load_trials
from lyvure.db.proactive_signals import OutdatedDiagnosticTableError
from lyvure.db.source_guard import dispatch_source, watch_purges
from lyvure.db.subscriptions import load_subscription_records
from lyvure.digest import ClientDigestGateway, run_digest_scheduler
from lyvure.embeddings import (
    INFERENCE_THREADS,
    MAX_MESSAGE_INFERENCES,
    SYNTHESIS_FACT_LIMIT,
    message_embeddings,
)
from lyvure.extraction import (
    create_fact_worthiness_detector,
    handle_extraction_message,
    run_extraction_sweeper,
    withdraw_message,
    withdraw_messages,
)
from lyvure.extraction.sources import discord_loader
from lyvure.i18n import DEFAULT_LOCALE, TranslationLoadError, Translator, get_translator
from lyvure.knowledge_api import KnowledgeApi, data_policy_from_settings
from lyvure.logging_config import configure_logging
from lyvure.onboarding import ClientOnboardingGateway, handle_member_join
from lyvure.operations import Alarms, Incident, check_free_space
from lyvure.plans.trials import start_trial_if_eligible
from lyvure.privacy.author_lookup import run_author_lookup
from lyvure.privacy.gateway import ClientGuildPresence, ClientMessageAuthorSource
from lyvure.privacy.ledger import DeletionLedger
from lyvure.privacy.requests import reapply_ledger
from lyvure.privacy.sweeper import prepare_for_service, run_purge_sweeper
from lyvure.proactive import GraceRegistry, ProactiveGateConfig, QuestionDetector, handle_message
from lyvure.proactive.intake import IntakeCounter
from lyvure.readiness import PROBE_INTERVAL, Readiness
from lyvure.retrieval.hybrid import HybridRetrievalConfig
from lyvure.retrieval.stopwords import StopwordLoadError, shipped_stopword_lists
from lyvure.setup_api import SetupApi

logger = logging.getLogger(__name__)


class _CommandTranslator(app_commands.Translator):
    """Translate only command metadata that carries a catalog key."""

    async def translate(
        self,
        string: app_commands.locale_str,
        locale: discord.Locale,
        context: app_commands.TranslationContextTypes,
    ) -> str | None:
        """Leave existing identifiers and unmarked descriptions untouched."""
        key = string.extras.get("lyvure_key")
        if isinstance(key, str):
            return get_translator().t(key, str(locale))
        return None


MAX_PENDING_MESSAGES: Final = 2048
_MAX_RATE_WAIT: Final = 30.0


def _tracked[**P](
    method: Callable[Concatenate[LyvureClient, P], Awaitable[None]],
) -> Callable[Concatenate[LyvureClient, P], Awaitable[None]]:
    """Register active gateway handlers for an ordered shutdown.

    Notes
    -----
    discord.py schedules each event independently. Retire a handler
    immediately on return, even when called directly from another task.
    """

    @wraps(method)
    async def dispatch(client: LyvureClient, /, *args: P.args, **kwargs: P.kwargs) -> None:
        task = asyncio.current_task()
        if client.stopping or task is None:
            return
        if task in client.active:
            await method(client, *args, **kwargs)
            return
        client.active.add(task)
        try:
            await method(client, *args, **kwargs)
        finally:
            client.active.discard(task)

    return dispatch


class _Commands(app_commands.CommandTree["LyvureClient"]):
    async def interaction_check(self, interaction: discord.Interaction[LyvureClient], /) -> bool:
        """Register Discord's command task until its final callback has run."""
        task = asyncio.current_task()
        if self.client.stopping or task is None:
            return False
        self.client.active.add(task)
        task.add_done_callback(self.client.active.discard)
        return True


class LyvureClient(discord.Client):
    """Minimal Discord client that exposes only slash (application) commands."""

    def __init__(self, *, intents: discord.Intents, settings: Settings) -> None:
        # Discord event objects include full chat text. Do not retain the default history cache.
        super().__init__(
            intents=intents,
            max_messages=None,
            max_ratelimit_timeout=_MAX_RATE_WAIT,
            member_cache_flags=discord.MemberCacheFlags.none(),
            chunk_guilds_at_startup=False,
        )
        self.gateway_online = False
        self.alarms = Alarms()
        self.readiness: Readiness | None = None
        self._presence_lock = asyncio.Lock()
        self.tree = _Commands(self)
        self.stopping = False
        self.active: set[asyncio.Task[Any]] = set()
        self._stop_task: asyncio.Task[None] | None = None
        self.settings = settings
        self.db: aiosqlite.Connection | None = None
        self.embedding_model: TextEmbedding | None = None
        self.question_detector: QuestionDetector | None = None
        # Phase 3a-2's second contrastive detector, over the fact-worthy /
        # not-fact-worthy exemplar pair instead of the question/statement one.
        # A separate instance rather than a second use of question_detector:
        # they answer different questions and are calibrated against different
        # thresholds (see lyvure.extraction.fact_worthiness).
        self.fact_worthiness_detector: QuestionDetector | None = None
        # The three background tasks in the process, all held so close() can stop
        # them before the database connection they use goes away: the extraction
        # sweeper closes batches whose window has expired (Phase 3a-2), the
        # digest scheduler posts periodic summaries whose interval has elapsed
        # (Phase 3e), and the backfill worker advances whatever history runs a
        # moderator has started (Phase 3b). Separate tasks rather than one shared
        # timer -- they run on completely different cadences (seconds, an hour,
        # and as fast as a run's page pause allows), and a failure in any one
        # must not be able to stop the others.
        self.extraction_sweeper: asyncio.Task[None] | None = None
        self.care_sweeper: asyncio.Task[None] | None = None
        self.digest_scheduler: asyncio.Task[None] | None = None
        self.backfill_worker: asyncio.Task[None] | None = None
        # Onboarding (Phase 3d) has no background task -- it fires once per
        # on_member_join event rather than on a schedule, so there is nothing
        # here for close() to cancel. The gateway is still built once in
        # setup_hook and stored, exactly like the digest's, so a join handler
        # never constructs a fresh adapter around the same client per member.
        self.onboarding_gateway: ClientOnboardingGateway | None = None
        # Built once in setup_hook rather than per message: it is derived
        # entirely from settings, and validating it on every incoming message
        # would be work with an identical answer every time.
        self.gate_config: ProactiveGateConfig | None = None
        # Phase 2b-1's in-memory grace-period tracker. Built once, here, and
        # shared across every message for the process's whole life -- the
        # same reasoning as question_detector and embedding_model above.
        # Deliberately NOT persisted anywhere: see lyvure.proactive.grace for
        # why a restart simply dropping whatever was pending is correct, not
        # a gap.
        self.grace_registry: GraceRegistry = GraceRegistry()
        self._dispatches: dict[tuple[int, int], asyncio.Event] = {}
        self._message_workers = asyncio.BoundedSemaphore(MAX_MESSAGE_INFERENCES)
        # 6c: counts what happened to each message before the proactive gate,
        # written at most once a minute (lyvure.proactive.intake).
        self.proactive_intake: IntakeCounter = IntakeCounter()
        # Phase 4c: the one Free/Pro decision every Pro trigger asks, and the
        # internal listener through which the web backend changes what it
        # knows. Both are built in setup_hook straight after the database and
        # before anything that could ask either question has started.
        self.plan_gate: PlanGate | None = None
        self.internal_api: InternalApiServer | None = None
        # P7a: the deletion ledger (its own file), the purge job, and the
        # one-time author lookup that runs once the gateway is ready when
        # deletion is switched on.
        self.deletion_ledger: DeletionLedger | None = None
        self.purge_sweeper: asyncio.Task[None] | None = None
        self.author_lookup: asyncio.Task[None] | None = None
        # The servers welcomed in this run (lyvure.commands.welcome): in memory
        # only and bounded, so a join event repeated within one run posts once.
        self.welcomed_guilds: WelcomedGuilds = WelcomedGuilds()

    async def setup_hook(self) -> None:
        """Open the database, load the embedding model, and sync commands -- once.

        Runs here rather than in on_ready because on_ready fires again on
        every gateway reconnect, and schema init, model load, and command
        sync must each happen exactly once per process, before Lyvure starts
        receiving events -- not be silently repeated (or raced) on a
        reconnect.
        """
        # P7a: plaintext exactly as before unless DATABASE_ENCRYPTION_KEY is
        # set; a key that does not fit, or a plaintext/missing file with a key,
        # raises DatabaseOpenError here and the process stops with that reason.
        self.db = await connect_database(
            self.settings.database_path, self.settings.database_key_hex
        )
        self.deletion_ledger = await DeletionLedger.open(
            self.settings.deletion_ledger_path,
            self.settings.database_key_hex,
            database=self.db,
        )
        added = await migrate(self.db)
        if added:
            logger.info("Database migrated: added %s", ", ".join(added))
        logger.info(
            "Database opened (%s)",
            "encrypted at rest" if self.settings.database_key_hex else "not encrypted",
        )

        # P7a: the deletion ledger, re-applied before any event can read the
        # database, so a restored backup never serves a deleted row.
        for memory in (self.proactive_intake, self.welcomed_guilds, OPEN_GATE):
            watch_purges(self.db, memory)
        await reapply_ledger(self.db, self.deletion_ledger, bind_empty=True)
        await prepare_for_service(self.db, settings=self.settings, now=utc_now())
        self.purge_sweeper = asyncio.create_task(
            run_purge_sweeper(
                self.db, self.deletion_ledger, ClientGuildPresence(self), settings=self.settings
            )
        )
        if self.settings.data_deletion_enabled:
            self.author_lookup = asyncio.create_task(self._lookup_authors_when_ready())

        # Phase 4c: the plan gate is built from every stored subscription
        # before any background task starts or any event arrives, so no Pro
        # trigger can ever run against a gate that has not seen the table.
        subscription_records = await load_subscription_records(self.db)
        plan_gate = PlanGate.from_settings(
            self.settings,
            records=subscription_records,
            # Stufe 6a: the stored trials, read only with plans switched on.
            trials=await load_trials(self.db) if self.settings.plan_tiers_enabled else None,
        )
        self.plan_gate = plan_gate
        logger.info(
            "Plans ready: billing %s, %d stored subscription(s), %d complimentary guild(s), "
            "renewal grace %.0fh, payment grace %.1fd",
            self.settings.billing_mode.value,
            len(subscription_records),
            len(self.settings.complimentary_guild_ids),
            self.settings.billing_renewal_grace_hours,
            self.settings.billing_payment_grace_days,
        )
        self.readiness = Readiness(
            self.db,
            self.deletion_ledger,
            gateway=ClientGuildPresence(self).is_ready,
            workers=self._workers_running,
            alarms=self.alarms,
        )
        if self.settings.internal_api_secret is not None:
            self.internal_api = await start_internal_api(
                self.db,
                plan_gate,
                secret=self.settings.internal_api_secret,
                host=self.settings.internal_api_host,
                port=self.settings.internal_api_port,
                setup=SetupApi(
                    conn=self.db,
                    gate=plan_gate,
                    client=self,
                    enabled=self.settings.internal_setup_api_enabled,
                    capture_notice=self.settings.privacy_info_enabled,
                    settings=self.settings,
                    intents=self.intents,
                ),
                knowledge=KnowledgeApi(
                    conn=self.db,
                    client=self,
                    embedding_model=lambda: self.embedding_model,
                    knowledge_enabled=self.settings.internal_knowledge_api_enabled,
                    review_enabled=self.settings.internal_review_api_enabled,
                    policy=data_policy_from_settings(self.settings),
                    digest_settings=self.settings
                    if self.settings.internal_setup_api_enabled
                    else None,
                    digest_gate=plan_gate,
                ),
                discord=self,
                ready=self.readiness.check,
            )
            logger.info(
                "Internal billing API listening on %s:%d (web dashboard setup %s, "
                "knowledge %s, review %s)",
                self.settings.internal_api_host,
                self.settings.internal_api_port,
                "on" if self.settings.internal_setup_api_enabled else "off",
                "on" if self.settings.internal_knowledge_api_enabled else "off",
                "on"
                if self.settings.internal_knowledge_api_enabled
                and self.settings.internal_review_api_enabled
                else "off",
            )
        else:
            logger.info(
                "Internal billing API not started (INTERNAL_API_SECRET is unset): stored "
                "subscription state cannot change while this process runs"
            )

        # TextEmbedding's constructor does blocking file I/O (reading cached
        # model weights) and builds an ONNX Runtime session -- the same
        # class of blocking work embed_text offloads per call (see
        # lyvure.embeddings), offloaded here for this one-time load. Stored
        # explicitly on the client, not a module-level singleton, so
        # anything that needs it receives it as an argument -- same pattern
        # as self.db, and the same lesson Phase 1c's modal redesign already
        # applied (constructor argument over reaching into interaction.client
        # from a generic base-class override).
        self.embedding_model = await asyncio.to_thread(
            TextEmbedding, self.settings.embedding_model, threads=INFERENCE_THREADS
        )
        logger.info("Embedding model ready: %s", self.settings.embedding_model)

        # Embeds the question exemplars once, here, for the same reason the
        # model itself loads here: it is one-time work that must be finished
        # before the first message arrives, not repeated per event.
        self.question_detector = await QuestionDetector.create(self.embedding_model)

        # Every threshold logged at startup, on purpose: they are placeholders
        # awaiting recalibration, so the numbers a given deployment is actually
        # running with have to be visible without reading its .env.
        gate_config = ProactiveGateConfig.from_settings(self.settings)
        self.gate_config = gate_config
        proactive_llm = "on" if self.settings.is_llm_configured(ModelComponent.PROACTIVE) else "off"
        logger.info(
            "Proactive gate ready: question>=%.3f, similarity>=%.2f, "
            "cooldown %.0fs/channel, cap %d/guild/UTC-day, grace %.0fs, LLM %s "
            "(posts only in channels enabled via /lyvure-config)",
            gate_config.question_threshold,
            gate_config.similarity_threshold,
            gate_config.cooldown_seconds,
            gate_config.daily_cap,
            self.settings.proactive_grace_period_seconds,
            proactive_llm,
        )

        # /lyvure-ask's word matching reads its stopword files here, once, so a
        # deployment whose image lacks them says so at startup instead of on
        # the first question -- where it would still answer, from embedding
        # similarity alone (see lyvure.retrieval.hybrid).
        ask_retrieval = HybridRetrievalConfig.from_settings(
            self.settings, fact_limit=SYNTHESIS_FACT_LIMIT
        )
        try:
            stopword_lists = await asyncio.to_thread(shipped_stopword_lists)
        except StopwordLoadError:
            logger.warning(
                "/lyvure-ask word matching unavailable: its stopword files could not be read; "
                "questions are answered from embedding similarity alone",
                exc_info=True,
            )
        else:
            logger.info(
                "/lyvure-ask retrieval ready: similarity>=%.2f, or word coverage>=%.2f with "
                "similarity>=%.2f; ranked by similarity + %.2f x coverage; stopwords for %d "
                "locale(s)",
                ask_retrieval.similarity_threshold,
                ask_retrieval.coverage_threshold,
                ask_retrieval.similarity_floor,
                ask_retrieval.ranking_weight,
                len(stopword_lists),
            )

        # Phase 3a-2: the second detector, built here for exactly the reasons
        # the first one is -- one-time exemplar embedding that must be finished
        # before the first message arrives, not repeated per event.
        self.fact_worthiness_detector = await create_fact_worthiness_detector(self.embedding_model)
        extraction_llm = (
            "on" if self.settings.is_llm_configured(ModelComponent.EXTRACTION) else "off"
        )
        logger.info(
            "Extraction pipeline ready: fact-worthiness>=%.3f, %.0fs batch window, "
            "max %d message(s)/batch, cap %d call(s)/guild/UTC-day, LLM %s "
            "(reads only channels enabled via /lyvure-config, and only ever proposes "
            "candidates for /lyvure-pending review)",
            self.settings.extraction_fact_worthiness_threshold,
            self.settings.extraction_batch_window_seconds,
            self.settings.extraction_batch_max_messages,
            self.settings.extraction_daily_cap,
            extraction_llm,
        )
        # Phase 3a-3's judgment call, logged separately from the pipeline above
        # because it is a separate paid call site with a separate budget, and an
        # operator reading a container log should be able to see that it is on
        # (or off) without inferring it from extraction's line.
        supersession_llm = (
            "on" if self.settings.is_llm_configured(ModelComponent.SUPERSESSION) else "off"
        )
        logger.info(
            "Supersession judgement ready: fires only for candidates scoring >=%.2f "
            "against an existing fact, cap %d call(s)/guild/UTC-day, LLM %s "
            "(proposes only -- /lyvure-supersede remains the only way a fact is retired)",
            self.settings.extraction_dedup_similarity_threshold,
            self.settings.supersession_daily_cap,
            supersession_llm,
        )
        self.extraction_sweeper = asyncio.create_task(
            run_extraction_sweeper(
                self.db,
                self.embedding_model,
                settings=self.settings,
                plan_gate=plan_gate,
                load_source=discord_loader(self),
            )
        )

        # Stufe 6h's knowledge-care sweeper: compares active facts with each
        # other and stores suggestions for /lyvure-pending. It never changes a
        # fact; the fact service wakes it when a fact becomes active.
        care_waker = CareScanWaker()
        register_waker(care_waker)
        self.care_sweeper = asyncio.create_task(
            run_care_sweeper(self.db, settings=self.settings, plan_gate=plan_gate, waker=care_waker)
        )

        # Phase 3e's periodic digest, the project's second background task and
        # the first that posts on a schedule rather than in reaction to a
        # message. Logged separately from the sweeper for the same reason the
        # judgement call is logged separately from extraction: it is an
        # independent mechanism with an independent opt-in, and an operator
        # reading a container log should see whether it is running without
        # inferring it from another line.
        self.digest_scheduler = asyncio.create_task(
            run_digest_scheduler(
                self.db, ClientDigestGateway(self), settings=self.settings, plan_gate=plan_gate
            )
        )
        logger.info(
            "Digest scheduler ready: checking every %.0fs for guilds whose interval has "
            "elapsed (posts only in guilds configured via /lyvure-digest, and never posts "
            "an empty digest)",
            self.settings.digest_check_interval_seconds,
        )

        # Phase 3d's onboarding, the project's third trigger and the first
        # that reacts to a gateway event other than a message -- no background
        # task, unlike the digest, since on_member_join already IS the
        # schedule (see lyvure.onboarding.listener). The gateway is still built
        # once, here, for the same reason ClientDigestGateway is: constructing
        # it is cheap but pointless to repeat per member.
        self.onboarding_gateway = ClientOnboardingGateway(self)
        logger.info(
            "Onboarding ready: max %d fact(s) per message, cap %d message(s)/guild/UTC-day "
            "(posts only in guilds configured via /lyvure-onboarding, and never posts an "
            "empty message)",
            self.settings.onboarding_fact_limit,
            self.settings.onboarding_daily_cap,
        )

        # Phase 3b's backfill worker, the project's third background task. It
        # shares the fact-worthiness detector built above rather than
        # constructing a second one: backfill runs the SAME first filter live
        # extraction runs, against the same threshold, and two instances of it
        # would be two places a future exemplar change has to land. It starts
        # unconditionally, like the other two, and does nothing at all until a
        # moderator opens a run with /lyvure-backfill -- so an operator reading a
        # container log can tell "no backfill configured" from "the worker never
        # started", which are the two situations a conditional start would make
        # indistinguishable.
        self.backfill_worker = asyncio.create_task(
            run_backfill_worker(
                self.db,
                self.embedding_model,
                ClientBackfillGateway(self),
                self.fact_worthiness_detector,
                settings=self.settings,
                plan_gate=plan_gate,
            )
        )
        logger.info(
            "Backfill worker ready: cap %d call(s)/guild/UTC-day (independent of "
            "extraction's %d), %.1fs between history pages, checking every %.0fs when "
            "idle (reads history only where a moderator ran /lyvure-backfill start, and "
            "only ever proposes candidates for /lyvure-pending review)",
            self.settings.backfill_daily_cap,
            self.settings.extraction_daily_cap,
            self.settings.backfill_page_pause_seconds,
            self.settings.backfill_check_interval_seconds,
        )

        register_fact_commands(self.tree)
        register_ask_command(self.tree)
        register_proactive_commands(self.tree)
        register_config_command(self.tree)
        register_supersede_command(self.tree)
        register_link_commands(self.tree)
        register_pending_command(self.tree)
        register_digest_command(self.tree)
        register_onboarding_command(self.tree)
        register_backfill_command(self.tree)
        register_operator_commands(self.tree)
        register_plan_command(self.tree)
        register_setup_command(self.tree)
        register_help_command(self.tree)
        register_health_command(self.tree)
        # The welcome message's "Set up Lyvure" button outlives the process that
        # posted it: a persistent view (fixed custom_id, no timeout) answers it
        # after every restart.
        self.add_view(WelcomeSetupView())
        self.add_view(WelcomeSetupView(legacy=True))
        # P7a: registered only when switched on, so with the defaults the
        # command list every server sees is exactly what it was.
        if self.settings.privacy_info_enabled:
            register_privacy_command(self.tree)
        register_data_admin_commands(
            self.tree,
            deletion=self.settings.data_deletion_enabled,
            export=self.settings.data_export_enabled,
        )
        if self.settings.data_deletion_enabled:
            register_operator_privacy_commands(self.tree)
        logger.info(
            "Data obligations: purge job %s after %d day(s), deletion %s, export %s, privacy "
            "info %s, AI label %s",
            self.settings.data_purge_mode.value,
            self.settings.guild_purge_grace_days,
            "on" if self.settings.data_deletion_enabled else "off",
            "on" if self.settings.data_export_enabled else "off",
            "on" if self.settings.privacy_info_enabled else "off",
            "on" if self.settings.ai_label_enabled else "off",
        )

        # Global sync; Discord can take up to an hour to propagate new or
        # changed commands globally. Sync to a specific guild instead
        # during active development if commands need to appear immediately.
        await self.tree.set_translator(_CommandTranslator())
        await self.tree.sync()

    def _workers_running(self) -> bool:
        return all(
            task is not None and not task.done()
            for task in (
                self.extraction_sweeper,
                self.care_sweeper,
                self.digest_scheduler,
                self.backfill_worker,
                self.purge_sweeper,
            )
        )

    async def close(self) -> None:
        """Stop intake, join tasks and close stores exactly once.

        Notes
        -----
        A failed task cannot short-circuit cleanup of unrelated resources.
        Concurrent callers share the same shielded shutdown, including
        discord.py's own close during a gateway failure.
        """
        if self._stop_task is None:
            self.stopping = True
            self.gateway_online = False
            if (owner := asyncio.current_task()) is not None:
                self.active.discard(owner)
            self._stop_task = asyncio.create_task(self._close_resources())
        await asyncio.shield(self._stop_task)

    async def _finish(self, operation: Awaitable[object]) -> None:
        try:
            await operation
        except (Exception, asyncio.CancelledError):
            self.alarms.failed(Incident.SHUTDOWN)

    async def _close_resources(self) -> None:
        if self.internal_api is not None:
            await self._finish(self.internal_api.stop())
            self.internal_api = None
        for event in self._dispatches.values():
            event.set()
        tasks: list[asyncio.Task[Any]] = []
        for name in (
            "extraction_sweeper",
            "care_sweeper",
            "digest_scheduler",
            "backfill_worker",
            "purge_sweeper",
            "author_lookup",
        ):
            task = getattr(self, name)
            if task is not None:
                tasks.append(task)
                setattr(self, name, None)
        tasks.extend(self.active)
        for task in tasks:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        if any(isinstance(result, Exception) for result in results):
            self.alarms.failed(Incident.SHUTDOWN)
        self.active.clear()
        register_waker(None)
        if self.readiness is not None:
            await self._finish(self.readiness.close())
            self.readiness = None
        if self.db is not None:
            await self._finish(fact_work.stop(self.db))
            await self._finish(self.proactive_intake.flush(self.db, now=utc_now()))
        if self.deletion_ledger is not None:
            await self._finish(self.deletion_ledger.close())
            self.deletion_ledger = None
        if self.db is not None:
            await self._finish(self.db.close())
            self.db = None
        await super().close()

    @_tracked
    async def on_message(self, message: discord.Message) -> None:
        """Dispatch proactive relief and extraction independently.

        Parameters
        ----------
        message
            The incoming Discord message, as dispatched by the gateway.

        Returns
        -------
        None

        Notes
        -----
        A thin adapter, on purpose: every decision about what to evaluate and
        what to do with a failure lives in lyvure.proactive.listener and
        lyvure.extraction.pipeline, where each is testable without a gateway
        connection.

        The listener registers the question before yielding. Extraction can
        run as soon as the listener awaits I/O, independently of admission,
        grace and model calls. Each pipeline handles its own errors. A task
        group joins both on shutdown and leaves no detached intake task.

        discord.py dispatches each event as its own task, so messages
        arriving together are evaluated concurrently rather than queued behind
        one another. That concurrency is exactly why the cooldown and daily cap
        are acquired atomically in SQL rather than checked in Python (see
        lyvure.db.proactive_state), and the embedding inference underneath is
        offloaded to a worker thread (see lyvure.embeddings.embed_text), so a
        busy channel never stalls the event loop.

        The pipeline posts an answer only when the message's channel has been
        enabled via /lyvure-config, an LLM is configured, the full gate passes,
        nobody else answers during Phase 2b-1's grace period, and the LLM's
        own self-assessment agrees -- otherwise it stays silent.
        """
        if (
            self.db is None
            or self.question_detector is None
            or self.fact_worthiness_detector is None
            or self.embedding_model is None
            or self.gate_config is None
            or self.plan_gate is None
        ):
            # Unreachable in practice -- setup_hook completes before the
            # gateway starts delivering events -- but a None here would
            # otherwise become an AttributeError on every single message.
            logger.warning("Skipping message evaluation: startup has not finished")
            return

        key = (message.channel.id, message.id)
        if key in self._dispatches:
            return
        if len(self._dispatches) >= MAX_PENDING_MESSAGES:
            self.alarms.failed(Incident.DISPATCH)
            if not message.author.bot:
                self.grace_registry.notice_human_message(
                    channel_id=message.channel.id,
                    author_id=message.author.id,
                    message_id=message.id,
                )
            return
        self._dispatches[key] = withdrawn = asyncio.Event()
        try:
            with (
                message_embeddings(message, workers=self._message_workers),
                dispatch_source(
                    self.db,
                    message.guild.id if message.guild is not None else None,
                    message.id,
                    message.author.id,
                ),
            ):
                async with asyncio.TaskGroup() as group:
                    group.create_task(
                        handle_extraction_message(
                            message,
                            db=self.db,
                            detector=self.fact_worthiness_detector,
                            settings=self.settings,
                            plan_gate=self.plan_gate,
                            withdrawn=withdrawn,
                        )
                    )
                    await handle_message(
                        message,
                        db=self.db,
                        detector=self.question_detector,
                        model=self.embedding_model,
                        config=self.gate_config,
                        settings=self.settings,
                        grace_registry=self.grace_registry,
                        plan_gate=self.plan_gate,
                        intake=self.proactive_intake,
                    )
        finally:
            del self._dispatches[key]
            # One admission may refill the last slot. Report recovery once
            # half the capacity is free, even if traffic stops altogether.
            if not self.stopping and len(self._dispatches) == MAX_PENDING_MESSAGES // 2:
                self.alarms.healthy(Incident.DISPATCH)

    def _mark_withdrawn(self, channel_id: int, message_id: int) -> None:
        """Stop both dispatch paths before yielding to the database."""
        self.grace_registry.notice_message_gone(channel_id=channel_id, message_id=message_id)
        if (event := self._dispatches.get((channel_id, message_id))) is not None:
            event.set()

    async def _notice_message_withdrawn(self, *, channel_id: int, message_id: int) -> None:
        """Tell both passive paths that a message was edited or deleted.

        The two reactions are independent and both matter: proactive relief
        stands down a grace period that was about to answer into a message that
        no longer says what it said (Phase 2b-1), and extraction drops the
        message from its pending batch so nothing is ever distilled from it
        (Phase 3a-2). Neither knows about the other; this method exists so the
        three Discord events that mean "this message changed" each notify both
        without any of them growing a second copy of the same two calls.
        """
        self._mark_withdrawn(channel_id, message_id)
        if self.db is not None:
            await withdraw_message(self.db, channel_id=channel_id, message_id=message_id)

    @_tracked
    async def on_raw_bulk_message_delete(self, payload: discord.RawBulkMessageDeleteEvent) -> None:
        """Invalidate the entire batch before waiting for one queue write."""
        for message_id in payload.message_ids:
            self._mark_withdrawn(payload.channel_id, message_id)
        if self.db is not None:
            await withdraw_messages(
                self.db, channel_id=payload.channel_id, message_ids=list(payload.message_ids)
            )

    @_tracked
    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent) -> None:
        """Cover uncached text edits. Ignore embed-only refreshes and cached events."""
        if payload.cached_message is None and "content" in payload.data:
            await self._notice_message_withdrawn(
                channel_id=payload.channel_id, message_id=payload.message_id
            )

    @_tracked
    async def on_message_delete(self, message: discord.Message) -> None:
        """Withdraw a deleted message from both passive paths.

        Parameters
        ----------
        message
            The deleted message, when discord.py had it cached.

        Returns
        -------
        None

        Notes
        -----
        discord.py's cache only guarantees `message` is populated for messages
        it had cached (see on_raw_message_delete below for the uncached case)
        -- but the only two fields this needs, channel and message ID, survive
        on an uncached partial message too.
        """
        await self._notice_message_withdrawn(channel_id=message.channel.id, message_id=message.id)

    @_tracked
    async def on_raw_message_delete(self, payload: discord.RawMessageDeleteEvent) -> None:
        """Withdraw a deleted message discord.py's cache missed.

        Parameters
        ----------
        payload
            The raw delete event, which arrives for uncached messages too.

        Returns
        -------
        None

        Notes
        -----
        on_message_delete only fires for a message discord.py already had
        cached; a message deleted after falling out of that cache (or one Lyvure
        never saw created, in principle) still needs its grace period cancelled
        and its queued extraction candidate removed, and the raw event carries
        channel and message ID regardless of cache state.

        Both events firing for the same deletion is harmless and expected: the
        grace cancellation is idempotent, and removing an already-removed queue
        row deletes nothing.
        """
        await self._notice_message_withdrawn(
            channel_id=payload.channel_id, message_id=payload.message_id
        )

    @_tracked
    async def on_message_edit(self, _before: discord.Message, after: discord.Message) -> None:
        """Treat an edit exactly like a deletion, for both passive paths.

        Parameters
        ----------
        _before
            The message as it was. Unused: an edit is treated as a withdrawal
            regardless of what changed.
        after
            The message as it now is.

        Returns
        -------
        None

        Notes
        -----
        An edit may have changed the message into something the original scores
        no longer describe -- a question that is no longer that question, or a
        candidate whose text no longer says what cleared the fact-worthiness
        filter. Re-validating edited content is out of scope for both phases,
        and standing down is the conservative direction for each: proactive
        relief risks answering a question nobody asked, and extraction risks
        distilling a claim nobody made.
        """
        await self._notice_message_withdrawn(channel_id=after.channel.id, message_id=after.id)

    @_tracked
    async def on_member_join(self, member: discord.Member) -> None:
        """Hand a new member's arrival to Phase 3d's onboarding trigger.

        Parameters
        ----------
        member
            The member who just joined.

        Returns
        -------
        None

        Notes
        -----
        A thin adapter, exactly like on_message above and for the same
        reason: every decision about whether to post, what to say and how to
        guard against duplicates lives in lyvure.onboarding.listener, where it
        is testable without a gateway connection. Requires the privileged
        Members intent (see build_intents) or this event never fires at all.
        """
        if self.db is None or self.onboarding_gateway is None or self.plan_gate is None:
            # Unreachable in practice -- setup_hook completes before the
            # gateway starts delivering events -- but a None here would
            # otherwise become an AttributeError on every single join.
            logger.warning("Skipping member join: startup has not finished")
            return

        await handle_member_join(
            member,
            db=self.db,
            gateway=self.onboarding_gateway,
            settings=self.settings,
            plan_gate=self.plan_gate,
        )

    @_tracked
    async def on_disconnect(self) -> None:
        """Freeze absence decisions throughout a resumable interruption."""
        self.gateway_online = False
        if not self.is_closed():
            self.alarms.failed(Incident.GATEWAY)

    @_tracked
    async def on_resumed(self) -> None:
        """A successful resume also restores the guild cache without a READY event."""
        self.gateway_online = True
        self.alarms.healthy(Incident.GATEWAY)

    @_tracked
    async def on_ready(self) -> None:
        """Log a clear, greppable line once the gateway is live, then reconcile departures.

        Notes
        -----
        P7a: a server Lyvure was removed from while offline sends no event; the
        reconciliation here marks it (its period starts now), and clears the
        mark of a server Lyvure is back in. on_ready fires again after a
        reconnect, which only repeats an idempotent comparison. The guild list
        includes temporarily unavailable servers, so an outage never reads as
        a departure.
        """
        self.gateway_online = True
        self.alarms.healthy(Incident.GATEWAY)
        logger.info(
            "Lyvure is ready, serving %d guild(s)",
            len(self.guilds),
        )
        if self.db is None:
            return
        await self._start_trials({guild.id for guild in self.guilds})
        try:
            async with self._presence_lock:
                stored = await guilds_with_data(self.db)
                if not self.gateway_online:
                    return
                marked, cleared = await reconcile_departures(
                    self.db,
                    guilds_with_data=stored,
                    present_guild_ids={guild.id for guild in self.guilds},
                    now=utc_now(),
                    grace_days=self.settings.guild_purge_grace_days,
                )
        except Exception:
            logger.exception("Could not reconcile the servers Lyvure has left")
            return
        if marked or cleared:
            logger.info(
                "Departures reconciled: %d server(s) newly marked as left, %d returned",
                marked,
                cleared,
            )

    @_tracked
    async def on_guild_remove(self, guild: discord.Guild) -> None:
        """Mark a server Lyvure was removed from; its data is purged after the period (P7a).

        Parameters
        ----------
        guild
            The server Lyvure is no longer in.

        Returns
        -------
        None
        """
        if self.db is None:
            return
        try:
            async with self._presence_lock:
                marked = await mark_departed(
                    self.db,
                    guild_id=guild.id,
                    now=utc_now(),
                    grace_days=self.settings.guild_purge_grace_days,
                )
            if marked:
                logger.info(
                    "Lyvure left server %s; its data is due for purging in %d day(s)",
                    guild.id,
                    self.settings.guild_purge_grace_days,
                )
        except Exception:
            logger.exception("Could not record that Lyvure left server %s", guild.id)

    @_tracked
    async def on_guild_join(self, guild: discord.Guild) -> None:
        """Clear a pending purge on a return (P7a); otherwise post the one-time welcome.

        Parameters
        ----------
        guild
            The server Lyvure joined.

        Returns
        -------
        None

        Notes
        -----
        A return within the retention period is not a first join, so it gets
        no welcome; neither does a join whose departure check failed, since it
        cannot be told apart from a return. The welcome itself never raises
        (lyvure.commands.welcome).
        """
        if self.db is None:
            return
        try:
            async with self._presence_lock:
                returned = await clear_departure(self.db, guild_id=guild.id)
            await self._start_trials({guild.id})
            if returned:
                logger.info("Lyvure is back in server %s; its data is kept", guild.id)
                return
        except Exception:
            logger.exception("Could not clear the departure of server %s", guild.id)
            return
        await post_welcome(guild, self.welcomed_guilds)

    async def _start_trials(self, guild_ids: set[int]) -> None:
        """Give each guild its 14-day trial if it is eligible (Stufe 6a).

        Parameters
        ----------
        guild_ids
            Guilds Lyvure has just joined, or is in at start.

        Returns
        -------
        None

        Notes
        -----
        A no-op with PLAN_TIERS_ENABLED off or billing not enforced
        (lyvure.plans.trials). Never raises: a failure is logged and the guild
        simply has no trial, the cheaper direction.
        """
        if self.db is None or self.plan_gate is None or not tiers_on(self.plan_gate):
            return
        for guild_id in sorted(guild_ids):
            try:
                await start_trial_if_eligible(
                    self.db,
                    self.plan_gate,
                    guild_id=guild_id,
                    now=utc_now(),
                    days=self.settings.plan_trial_days,
                )
            except Exception:
                logger.exception("Could not decide a server's trial")

    async def _lookup_authors_when_ready(self) -> None:
        """Fill in the authors of sources stored before P7a, once the gateway is ready.

        A background task: paced, backing off on Discord's rate limit, and
        resumable after a restart (see lyvure.privacy.author_lookup). Content-free:
        only author IDs are stored.
        """
        await self.wait_until_ready()
        if self.db is None:
            return
        try:
            await run_author_lookup(self.db, ClientMessageAuthorSource(self))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Author lookup failed; run it again from the operator command")


def build_intents() -> discord.Intents:
    """Build the gateway intents Lyvure requires.

    Returns
    -------
    discord.Intents
        The default intents plus Message Content and Server Members, both
        privileged.

    Notes
    -----
    BOTH privileged intents must ALSO be enabled for this bot in the Discord
    Developer Portal, under Bot > Privileged Gateway Intents -- checked and
    enabled *before* deploying code that requests either one, not after a failed
    deploy. Discord's gateway refuses the ENTIRE connection
    (`discord.errors.PrivilegedIntentsRequired`) if a privileged intent is
    requested in code but not approved on the portal side. That takes down the
    whole bot, not just the feature depending on the missing intent (Message
    Content for reading message text at all; Server Members for `on_member_join`,
    Phase 3d's onboarding trigger) -- under `restart: unless-stopped` it becomes
    a crash-loop. Confirmed in production on 2026-08-27 when Server Members was
    requested here but not yet enabled on the portal (see
    reports/deployment-2026-08-27.txt); the same failure mode applies to Message
    Content.
    """
    intents = discord.Intents.default()
    intents.message_content = True
    intents.members = True
    return intents


def create_client(translator: Translator, settings: Settings) -> LyvureClient:
    """Construct the Lyvure Discord client and register its slash commands.

    Parameters
    ----------
    translator
        Resolves the command names and descriptions registered with Discord.
    settings
        Loaded configuration, handed to the client for its lifetime.

    Returns
    -------
    LyvureClient
        A client with every command registered but not yet connected. Connecting
        is the caller's step, so construction stays testable without a gateway.
    """
    client = LyvureClient(intents=build_intents(), settings=settings)

    # Existing unmarked command identifiers stay stable. New translated
    # options use a catalog key in their locale_str extras.
    @client.tree.command(
        name=translator.t("ping_command_name", DEFAULT_LOCALE),
        description=app_commands.locale_str(
            translator.t("ping_command_description", DEFAULT_LOCALE),
            lyvure_key="ping_command_description",
        ),
    )
    async def ping(interaction: discord.Interaction) -> None:
        """Reply with a translated pong so users can confirm Lyvure is responsive.

        Parameters
        ----------
        interaction
            The command invocation. Only its locale is read.

        Returns
        -------
        None
        """
        locale = str(interaction.locale)
        await interaction.response.send_message(translator.t("ping_response", locale))

    return client


async def _watch(client: LyvureClient) -> None:
    """Check readiness independently of dashboard traffic."""
    while True:
        await asyncio.sleep(PROBE_INTERVAL)
        if client.stopping:
            return
        if client.readiness is not None:
            if not client.gateway_online:
                client.alarms.failed(Incident.GATEWAY)
            await client.readiness.maintain()
            await client.readiness.check()
            await check_free_space(
                client.alarms, (client.settings.database_path, client.settings.deletion_ledger_path)
            )


async def serve(client: LyvureClient) -> None:
    """Run the gateway, handling SIGTERM through discord.py's normal client exit.

    Notes
    -----
    Docker signals PID 1. Cancel only the gateway, once. Let the client
    join DB writers, including shielded privacy operations, before returning.
    """
    loop = asyncio.get_running_loop()
    async with client:
        gateway = asyncio.create_task(
            client.start(client.settings.discord_token.get_secret_value())
        )
        monitor = asyncio.create_task(_watch(client))
        signalled = False

        def stop() -> None:
            nonlocal signalled
            if not signalled:
                signalled = True
                gateway.cancel()

        with suppress(NotImplementedError):
            loop.add_signal_handler(signal.SIGTERM, stop)
        try:
            await gateway
        except asyncio.CancelledError:
            if not signalled:
                raise
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            try:
                await client.close()
            finally:
                with suppress(NotImplementedError):
                    loop.remove_signal_handler(signal.SIGTERM)


def run_standalone() -> None:
    """Keep the CLI process's permanent imports out of cyclic GC scans.

    Notes
    -----
    A full collection repeatedly traverses the large, long-lived import
    graph under the GIL, stalling the gateway even on a worker thread.
    Collect once, then freeze before loading settings or creating clients,
    caches or member data. Future cycles still collect at normal thresholds.
    The permanent generation belongs to this process until it exits.
    Embedders calling main() keep their own collection policy.
    """
    gc.collect()
    gc.freeze()
    main()


def main() -> None:
    """Load configuration and translations, then connect Lyvure to Discord.

    Fails fast with a clear, specific message for the two ways this phase
    can be misconfigured: missing/blank DISCORD_TOKEN and a bad Discord
    token, instead of letting either surface as a cryptic error deep inside
    discord.py.
    """
    configure_logging()

    try:
        settings = load_settings()
    except ConfigurationError as exc:
        logger.critical("Startup aborted: %s", exc)
        sys.exit(1)

    configure_logging(settings.log_level)
    logger.info("Configuration loaded.")

    try:
        translator = get_translator()
    except TranslationLoadError:
        logger.critical("Startup aborted. Check the locale catalogs and en-US fallback.")
        sys.exit(1)

    try:
        client = create_client(translator, settings)
        asyncio.run(serve(client))
    except discord.LoginFailure:
        logger.critical(
            "Discord rejected the bot token. Check DISCORD_TOKEN in .env — "
            "it may be invalid, revoked, or copied incorrectly."
        )
        sys.exit(1)
    except DatabaseOpenError:
        logger.critical(
            "OPERATOR ALARM [STORAGE] Startup refused. Check file permissions, encryption "
            "configuration and the latest verified ledger pair before retrying."
        )
        sys.exit(1)
    except OutdatedDiagnosticTableError:
        logger.critical("Startup refused. Review the diagnostic schema migration in DEPLOYMENT.md.")
        sys.exit(1)
    except Exception as exc:
        logger.critical(
            "OPERATOR ALARM [PROCESS] Bot stopped (%s). Verify storage and Discord connectivity before restarting.",
            type(exc).__name__,
        )
        sys.exit(1)


if __name__ == "__main__":
    run_standalone()
