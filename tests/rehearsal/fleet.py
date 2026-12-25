"""One bot writer, one local dashboard and twenty independent synthetic communities."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Final
from unittest.mock import Mock, patch

import aiosqlite
import discord
import httpx
from web.backend.tests.helpers import FRONTEND_BASE

from fake_stripe import FakeSubscription
from lyvure.billing import PlanGate
from lyvure.config import Settings
from lyvure.db.guild_trials import load_trials
from lyvure.db.subscriptions import load_subscription_records
from lyvure.knowledge_api import KnowledgeApi, data_policy_from_settings
from lyvure.main import build_intents
from lyvure.plans.trials import start_trial_if_eligible
from lyvure.privacy.ledger import DeletionLedger
from lyvure.privacy.requests import reapply_ledger
from lyvure.privacy.sweeper import prepare_for_service
from lyvure.setup_api import SetupApi
from lyvure_web.setup_limits import SetupLimiter
from multilingual_cases import groups
from tests.local_dashboard import OFFER_IDS, Dashboard, dashboard
from tests.offline_storage import LocalStore
from tests.test_plans_cost_brakes import _settings
from tests.test_setup_api import FakeDiscord, _not_found, desired

START: Final = datetime(2031, 1, 15, 12, tzinfo=UTC)
FLEET_SIZE: Final = 20
MANAGERS: Final = (3101, 3102, 3103, 3104)
COHORT: Final = ("free", "trial", "pro", "pro_plus")
UPGRADE: Final = 2
ARREARS: Final = 3
CANCEL: Final = 6
RECOVER_DAY: Final = 9
PERIOD: Final = timedelta(days=30)
DAY: Final = 86_400
# Both sides of the arrears deadline and of trial expiry within one month.
BOUNDARIES: Final = (0, 1, 7, 8, 9, 13, 14)
LOCALES: Final = tuple(server.locale for _, server, _ in groups())


@dataclass(frozen=True)
class Community:
    """Use disjoint snowflake ranges even for the channel and member fakes."""

    index: int

    @property
    def id(self) -> int:
        return 10_000 + self.index

    @property
    def admin(self) -> int:
        return MANAGERS[self.index * len(MANAGERS) // FLEET_SIZE]

    @property
    def marker(self) -> str:
        return f"zone{self.id}"

    @property
    def locale(self) -> str:
        return LOCALES[self.index % len(LOCALES)]

    @property
    def cohort(self) -> str:
        return COHORT[self.index % len(COHORT)]

    @property
    def capture(self) -> int:
        return self.id * 10

    @property
    def chat(self) -> int:
        return self.capture + 1

    @property
    def digest(self) -> int:
        return self.capture + 2

    @property
    def welcome(self) -> int:
        return self.capture + 3

    @property
    def overflow(self) -> int:
        return self.capture + 4

    def assert_local(self, text: str, *, required: bool = True) -> None:
        """Check evidence, including uncited alternatives, rather than a response code."""
        if required:
            assert self.marker in text
        assert all(g.marker not in text for g in GUILDS if g != self)
        assert all(
            int(owner) == self.id for owner in re.findall(r"discord[.]com/channels/(\d+)/", text)
        )


GUILDS: Final = tuple(Community(n) for n in range(FLEET_SIZE))


@dataclass(frozen=True, slots=True)
class Manager:
    id: int
    guild_permissions: discord.Permissions
    bot: bool = False


class SetupGuild:
    """A fixed directory with real permission bits and no per-call log.

    Notes
    -----
    A retained call graph on the synthetic gateway would grow with each
    simulated day and measure the test double rather than Lyvure.
    """

    unavailable = False
    me = object()

    def __init__(self, g: Community) -> None:
        self.id = g.id
        self.preferred_locale = g.locale
        self._manager = Manager(g.admin, discord.Permissions.all())
        self._channels: dict[int, discord.TextChannel] = {}
        for cid in (g.capture, g.chat, g.digest, g.welcome, g.overflow):
            channel = Mock(
                spec=discord.TextChannel, id=cid, guild=self, type=discord.ChannelType.text
            )
            channel.name = f"{g.marker}-{cid}"
            channel.permissions_for = self._permissions
            self._channels[cid] = channel
        self.text_channels = list(self._channels.values())

    @staticmethod
    def _permissions(_member: object) -> discord.Permissions:
        return discord.Permissions.all()

    def get_channel(self, channel_id: int) -> discord.TextChannel | None:
        return self._channels.get(channel_id)

    def get_member(self, member_id: int) -> Manager | None:
        return self._manager if member_id == self._manager.id else None

    async def fetch_member(self, member_id: int) -> Manager:
        if (actor := self.get_member(member_id)) is None:
            raise _not_found()
        return actor


@dataclass
class Clock:
    """Move service time at barriers only. Network deadlines keep using monotonic time."""

    instant: datetime = START

    def __call__(self) -> datetime:
        return self.instant


@dataclass
class Fleet:
    """The clock, plan gate, webhook path and file pair are shared across all tasks."""

    db: aiosqlite.Connection
    ledger: DeletionLedger
    settings: Settings
    gate: PlanGate
    now: Clock
    web: Dashboard
    discord: FakeDiscord
    subscriptions: dict[int, FakeSubscription] = field(default_factory=dict)
    counts: Counter[str] = field(default_factory=Counter)
    overflow: set[int] = field(default_factory=set)

    def browser(self, g: Community) -> httpx.AsyncClient:
        return self.web.browsers[MANAGERS.index(g.admin)]

    async def _grant(self, g: Community) -> None:
        # Exercise genuinely exhausted trials on the established guilds.
        # A re-invite or a restart must not silently grant them Pro.
        duration = self.settings.plan_trial_days
        start = START if g.cohort == "trial" else START - timedelta(days=duration)
        end = await start_trial_if_eligible(
            self.db, self.gate, guild_id=g.id, now=start, days=duration
        )
        assert end == start + timedelta(days=duration)
        if g.cohort not in {"free", "trial"}:
            await self._buy(g)

    async def _buy(self, g: Community) -> None:
        # One period ends on the first boundary, so an unpaid renewal
        # reaches its seven-day limit inside even the short rehearsal.
        start = self.now() if g.index != ARREARS else START - PERIOD + timedelta(days=1)
        self.subscriptions[g.index] = self.web.stripe.add_subscription(
            guild_id=str(g.id),
            purchaser_user_id=str(g.admin),
            now=int(start.timestamp()),
            price_id=OFFER_IDS[g.cohort, "month"],
        )
        await self.notify(g, "customer.subscription.created")

    async def notify(self, g: Community, kind: str) -> None:
        """Deliver a real signed fixture twice at once and require a single application."""
        sub = self.subscriptions[g.index]
        stripe = self.web.stripe
        event = (
            stripe.invoice_event(kind, sub.id)
            if kind.startswith("invoice.")
            else stripe.subscription_event(kind, sub.id)
        )
        outcomes = await asyncio.gather(self.web.deliver(event), self.web.deliver(event))
        assert sorted(outcomes) == ["applied", "duplicate"]
        self.counts["events"] += 1
        self.counts["webhooks"] += len(outcomes)

    async def _apply(self, g: Community) -> None:
        browser = self.browser(g)
        path = f"/api/setup/guilds/{g.id}"
        response = await browser.get(path)
        assert response.status_code == 200, (g.index, response.status_code)
        paid = g.cohort != "free"
        wanted = desired(
            extraction_channel_ids=[str(g.capture)],
            proactive_channel_ids=[str(g.chat)] if paid else [],
            digest_channel_id=str(g.digest) if paid else None,
            digest_interval_seconds=DAY,
            onboarding_channel_id=str(g.welcome),
            locale=g.locale,
        )
        saved = await browser.post(
            path + "/apply",
            headers={"Origin": FRONTEND_BASE, "X-Lyvure-Request": "setup"},
            json={"expected_revision": response.json()["revision"], "desired": wanted},
        )
        assert saved.status_code == 200 and saved.json()["outcome"] == "complete", (
            g.index,
            saved.status_code,
        )
        self.counts["setup"] += 1

    async def configure(self) -> None:
        """Prepare real subscriptions and setup through the public ASGI app."""
        await asyncio.gather(*(self._grant(g) for g in GUILDS))
        self.now.instant += timedelta(minutes=5)
        await asyncio.gather(*(self._apply(g) for g in GUILDS))

    async def _transition(self, g: Community, day: int) -> None:
        n = g.index
        sub = self.subscriptions[n]
        if n == CANCEL:
            if day == 1:
                sub.status = "canceled"
                await self.notify(g, "customer.subscription.deleted")
                return
            if day == RECOVER_DAY:
                await self._buy(g)
                return
        if n == UPGRADE and day == 1:
            sub.price_id = OFFER_IDS["pro_plus", "month"]
            await self.notify(g, "customer.subscription.updated")
        if n == ARREARS and day == RECOVER_DAY:
            sub.settle_renewal(paid=True)
            await self.notify(g, "invoice.paid")
        if sub.status == "active" and self.now().timestamp() >= sub.current_period_end:
            sub.renew()
            failed = n == ARREARS and day == 1
            sub.settle_renewal(paid=not failed)
            await self.notify(g, "invoice.payment_failed" if failed else "invoice.paid")

    async def advance(self, day: int) -> None:
        """Apply the day's entitlement edges before admitting the next wave."""
        self.now.instant = START + timedelta(days=day, hours=1)
        await asyncio.gather(
            *(self._transition(g, day) for g in GUILDS if g.index in self.subscriptions)
        )

    async def check_dashboard(self, g: Community, *, edit: bool = False) -> None:
        """Read back the previous change before toggling a second capture channel.

        Notes
        -----
        Change only the spare channel. Live writers target the original
        channel and must not be reset by a simultaneous configuration save.
        """
        response = await self.browser(g).get(f"/api/setup/guilds/{g.id}")
        assert response.status_code == 200, (g.index, response.status_code)
        data = response.json()
        assert data["plan"]["tier"] == self.gate.plan_for(g.id).tier
        assert data["state"]["locale"] == g.locale
        primary = [str(g.capture)]
        pair = [*primary, str(g.overflow)]
        active = g.id in self.overflow
        assert data["state"]["extraction_channel_ids"] == (pair if active else primary)
        g.assert_local(response.text)
        self.counts["dashboard"] += 1
        if not edit:
            return

        wanted = dict(data["state"], extraction_channel_ids=primary if active else pair)
        saved = await self.browser(g).post(
            f"/api/setup/guilds/{g.id}/apply",
            headers={"Origin": FRONTEND_BASE, "X-Lyvure-Request": "setup"},
            json={"expected_revision": data["revision"], "desired": wanted},
        )
        assert saved.status_code == 200, (g.index, saved.status_code)
        after = saved.json()
        assert after["state"] == wanted and after["outcome"] == "complete"
        assert after["revision"] != data["revision"]
        (change,) = after["results"]
        assert change["channel_id"] == str(g.overflow) and change["status"] == "applied"
        self.overflow.symmetric_difference_update({g.id})
        self.counts["setup_changes"] += 1

    async def read_knowledge(self, g: Community) -> None:
        """Check the rendered text and source guild independently of the setup DTO."""
        response = await self.browser(g).get(f"/api/knowledge/guilds/{g.id}/facts")
        assert response.status_code == 200, (g.index, response.status_code)
        g.assert_local(response.text)
        self.counts["knowledge"] += 1

    async def repeat_sync(self, g: Community) -> None:
        """Reconcile unchanged active plans while members consume their allowances."""
        assert self.subscriptions[g.index].status == "active"
        before = self.gate.plan_for(g.id).tier
        await self.notify(g, "customer.subscription.updated")
        assert self.gate.plan_for(g.id).tier == before
        self.counts["sync"] += 1

    async def check_isolation(self) -> None:
        """Rotate session ownership across the full fleet without changing the grants."""
        self.now.instant += timedelta(minutes=5)
        for g in GUILDS:
            outsider = self.web.browsers[(MANAGERS.index(g.admin) + 1) % len(MANAGERS)]
            response = await outsider.get(f"/api/setup/guilds/{g.id}")
            assert response.status_code == 403
            assert g.marker not in response.text


@asynccontextmanager
async def fleet(
    store: LocalStore,
    *,
    ready: Callable[[], Awaitable[bool]] | None = None,
    start: datetime = START,
) -> AsyncIterator[Fleet]:
    """Bind the same database and ledger as at boot, with synthetic network peers only."""
    now = Clock(start)
    gateway = FakeDiscord(guilds={g.id: SetupGuild(g) for g in GUILDS})
    settings = _settings(
        llm_api_key="local",
        synthesis_model="test/synthesis",
        grounding_check_model="other/check",
        extraction_model="test/capture",
        extraction_verify_model="other/verify",
        supersession_model="test/judge",
        answer_format="v2",
        proactive_answer_format="v2",
        proactive_grace_period_seconds=0,
        backfill_page_pause_seconds=0,
        privacy_info_enabled=True,
        privacy_contact="privacy@example.invalid",
        privacy_policy_url="https://example.invalid/privacy",
        data_deletion_enabled=True,
        data_export_enabled=True,
        data_purge_mode="delete",
    )
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await prepare_for_service(db, settings=settings, now=now())
        gate = PlanGate.from_settings(
            settings,
            records=await load_subscription_records(db),
            trials=await load_trials(db),
            clock=now,
        )
        setup = SetupApi(
            conn=db,
            gate=gate,
            client=gateway,
            enabled=True,
            capture_notice=False,
            settings=settings,
            intents=build_intents(),
        )
        knowledge = KnowledgeApi(
            db,
            gateway,
            lambda: None,
            True,
            True,
            data_policy_from_settings(settings),
            digest_settings=settings,
            digest_gate=gate,
        )
        roster = {m: tuple(g.id for g in GUILDS if g.admin == m) for m in MANAGERS}
        # Drive per-user and per-guild buckets with the same clock as the IP bucket.
        limits = partial(SetupLimiter, clock=lambda: now().timestamp())
        with (
            patch("lyvure_web.app.SetupLimiter", limits),
            patch("lyvure.setup_api.utc_now", now),
            patch("lyvure.db.connection.utc_now", now),
        ):
            async with dashboard(
                db,
                gate,
                guild_id=GUILDS[0].id,
                managers=MANAGERS,
                discord=gateway,
                clock=now,
                setup=setup,
                knowledge=knowledge,
                managed=roster,
                ready=ready,
            ) as web:
                yield Fleet(db, ledger, settings, gate, now, web, gateway)
