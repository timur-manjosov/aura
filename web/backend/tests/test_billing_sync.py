"""lyvure_web.billing_sync: the one path by which a plan changes, and the reconciler that heals lost events."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from unittest.mock import patch

import httpx
import pytest
import pytest_asyncio
from pydantic import SecretStr

from fake_bot_billing import FakeBotBillingState, create_fake_bot_billing
from fake_stripe import FakeStripeState, create_fake_stripe
from lyvure_web.billing_sync import (
    MAX_SYNC_ATTEMPTS,
    LivemodeMismatchError,
    ReconciliationReport,
    SyncConflictError,
    SyncOutcome,
    reconcile_subscriptions,
    run_reconciler,
    sync_subscription,
)
from lyvure_web.bot_billing import BotBillingClient, BotBillingError
from lyvure_web.price_plans import PriceCatalog
from lyvure_web.stripe_api import StripeClient, StripeUnavailableError

NOW = 1_757_764_800


@dataclass
class Clients:
    stripe: StripeClient
    bot: BotBillingClient


@pytest_asyncio.fixture
async def clients(
    stripe_state: FakeStripeState, bot_billing_state: FakeBotBillingState
) -> AsyncIterator[Clients]:
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_fake_stripe(stripe_state))
        ) as stripe_http,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_fake_bot_billing(bot_billing_state))
        ) as bot_http,
    ):
        yield Clients(
            stripe=StripeClient(
                stripe_http,
                api_base="https://stripe.test",
                secret_key=SecretStr(stripe_state.secret_key),
                catalog=PriceCatalog.from_legacy(stripe_state.price_id),
                checkout_success_url="https://f/",
                checkout_cancel_url="https://f/",
                portal_return_url="https://f/",
            ),
            bot=BotBillingClient(
                bot_http, base_url="https://bot.test", secret=SecretStr(bot_billing_state.secret)
            ),
        )


async def sync(
    clients: Clients, subscription_id: str, event_id: str | None = "evt_1", live_mode: bool = False
) -> SyncOutcome:
    return await sync_subscription(
        stripe=clients.stripe,
        bot=clients.bot,
        subscription_id=subscription_id,
        event_id=event_id,
        event_type=None if event_id is None else "customer.subscription.updated",
        live_mode=live_mode,
    )


class TestSync:
    async def test_applies_then_recognises_the_duplicate(
        self, clients, stripe_state, bot_billing_state
    ) -> None:
        subscription = stripe_state.add_subscription(
            guild_id="1000", purchaser_user_id="5000", now=NOW
        )

        assert await sync(clients, subscription.id) is SyncOutcome.APPLIED
        assert await sync(clients, subscription.id) is SyncOutcome.DUPLICATE
        assert bot_billing_state.versions[subscription.id] == 1

    async def test_a_subscription_from_the_other_mode_is_refused_before_the_bot_hears_of_it(
        self, clients, stripe_state, bot_billing_state
    ) -> None:
        subscription = stripe_state.add_subscription(
            guild_id="1000", purchaser_user_id="5000", now=NOW, livemode=True
        )

        with pytest.raises(LivemodeMismatchError):
            await sync(clients, subscription.id)

        assert "apply" not in bot_billing_state.request_log

    async def test_a_lost_race_is_retried_and_then_wins(
        self, clients, stripe_state, bot_billing_state
    ) -> None:
        subscription = stripe_state.add_subscription(
            guild_id="1000", purchaser_user_id="5000", now=NOW
        )
        lost = 0

        async def lose_once(body):
            nonlocal lost
            if lost == 0:
                lost += 1
                bot_billing_state.commit_competing_write(subscription.id)

        bot_billing_state.before_apply = lose_once

        assert await sync(clients, subscription.id) is SyncOutcome.APPLIED
        assert bot_billing_state.request_log.count("apply") == 2

    async def test_racing_forever_raises_after_a_bounded_number_of_attempts(
        self, clients, stripe_state, bot_billing_state
    ) -> None:
        subscription = stripe_state.add_subscription(
            guild_id="1000", purchaser_user_id="5000", now=NOW
        )

        async def always_lose(body):
            bot_billing_state.commit_competing_write(subscription.id)

        bot_billing_state.before_apply = always_lose

        with pytest.raises(SyncConflictError):
            await sync(clients, subscription.id)
        assert bot_billing_state.request_log.count("apply") == MAX_SYNC_ATTEMPTS

    async def test_stripe_being_down_never_reaches_the_bot(
        self, clients, stripe_state, bot_billing_state
    ) -> None:
        subscription = stripe_state.add_subscription(
            guild_id="1000", purchaser_user_id="5000", now=NOW
        )
        stripe_state.fail_retrieve_status = 503

        with pytest.raises(StripeUnavailableError):
            await sync(clients, subscription.id)
        assert "apply" not in bot_billing_state.request_log

    async def test_a_malformed_bot_answer_is_an_error_not_a_guess(
        self, stripe_state, bot_billing_state
    ) -> None:
        subscription = stripe_state.add_subscription(
            guild_id="1000", purchaser_user_id="5000", now=NOW
        )
        weird = httpx.MockTransport(
            lambda _: httpx.Response(200, json={"event_processed": "no", "version": 0})
        )
        async with (
            httpx.AsyncClient(transport=weird) as bot_http,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_fake_stripe(stripe_state))
            ) as stripe_http,
        ):
            broken = Clients(
                stripe=StripeClient(
                    stripe_http,
                    api_base="https://s",
                    secret_key=SecretStr(stripe_state.secret_key),
                    catalog=PriceCatalog.from_legacy("price_x"),
                    checkout_success_url="https://f/",
                    checkout_cancel_url="https://f/",
                    portal_return_url="https://f/",
                ),
                bot=BotBillingClient(bot_http, base_url="https://b", secret=SecretStr("x" * 40)),
            )
            with pytest.raises(BotBillingError):
                await sync(broken, subscription.id)


class TestReconciliation:
    async def test_every_lyvure_subscription_is_re_synced_and_others_are_skipped(
        self, clients, stripe_state, bot_billing_state
    ) -> None:
        paying = [
            stripe_state.add_subscription(guild_id=str(1000 + i), purchaser_user_id="5000", now=NOW)
            for i in range(3)
        ]
        stripe_state.add_subscription(guild_id=None, purchaser_user_id=None, now=NOW)

        report = await reconcile_subscriptions(
            stripe=clients.stripe, bot=clients.bot, live_mode=False
        )

        assert report.examined == 3
        assert report.applied == 3
        assert set(bot_billing_state.snapshots) == {subscription.id for subscription in paying}
        # Reconciliation records no event IDs: there is no event to deduplicate.
        assert bot_billing_state.processed_events == {}

    async def test_an_event_lost_while_the_web_backend_was_down_is_healed(
        self, clients, stripe_state, bot_billing_state
    ) -> None:
        subscription = stripe_state.add_subscription(
            guild_id="1000", purchaser_user_id="5000", now=NOW
        )
        await sync(clients, subscription.id)
        subscription.status = "canceled"  # the deletion event never arrived

        await reconcile_subscriptions(stripe=clients.stripe, bot=clients.bot, live_mode=False)

        assert bot_billing_state.snapshots[subscription.id]["status"] == "canceled"

    async def test_one_broken_subscription_does_not_stop_the_others(
        self, clients, stripe_state, bot_billing_state
    ) -> None:
        good = stripe_state.add_subscription(guild_id="1000", purchaser_user_id="5000", now=NOW)
        bad = stripe_state.add_subscription(
            guild_id="2000", purchaser_user_id="5000", now=NOW, status="from_the_future"
        )

        report = await reconcile_subscriptions(
            stripe=clients.stripe, bot=clients.bot, live_mode=False
        )

        assert report.failed == [bad.id]
        assert good.id in bot_billing_state.snapshots

    async def test_the_loop_survives_a_failing_pass(self, clients) -> None:
        passes = 0
        recovered = asyncio.Event()

        async def flaky(**_kwargs: object) -> ReconciliationReport:
            nonlocal passes
            passes += 1
            if passes == 1:
                raise RuntimeError("boom")
            if passes == 3:
                recovered.set()
            return ReconciliationReport()

        with patch("lyvure_web.billing_sync.reconcile_subscriptions", flaky):
            task = asyncio.create_task(
                run_reconciler(
                    stripe=clients.stripe,
                    bot=clients.bot,
                    live_mode=False,
                    interval_seconds=0.001,
                    first_delay_seconds=0,
                )
            )
            try:
                await asyncio.wait_for(recovered.wait(), timeout=5)
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

        assert passes >= 3


class TestWhatIsPushedAndWhatIsLogged:
    """F-07 and F-22: the two cases where a subscription is not a plain Pro subscription."""

    async def test_a_subscription_off_the_pro_price_is_pushed_as_granting_nothing(
        self, clients, stripe_state, bot_billing_state, caplog: pytest.LogCaptureFixture
    ) -> None:
        subscription = stripe_state.add_subscription(
            guild_id="1000", purchaser_user_id="5000", now=NOW, price_id="price_cheap"
        )

        with caplog.at_level(logging.WARNING, logger="lyvure_web.billing_sync"):
            outcome = await sync(clients, subscription.id)

        assert outcome is SyncOutcome.APPLIED
        assert bot_billing_state.snapshots[subscription.id]["on_pro_price"] is False
        (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert "price catalog" in warning.getMessage()
        assert subscription.id not in warning.getMessage()

    async def test_a_subscription_on_the_pro_price_is_pushed_as_one(
        self, clients, stripe_state, bot_billing_state, caplog: pytest.LogCaptureFixture
    ) -> None:
        subscription = stripe_state.add_subscription(
            guild_id="1000", purchaser_user_id="5000", now=NOW
        )

        with caplog.at_level(logging.WARNING, logger="lyvure_web.billing_sync"):
            await sync(clients, subscription.id)

        assert bot_billing_state.snapshots[subscription.id]["on_pro_price"] is True
        assert caplog.records == []

    async def test_metadata_removed_from_a_subscription_the_bot_holds_is_an_error(
        self, clients, stripe_state, bot_billing_state, caplog: pytest.LogCaptureFixture
    ) -> None:
        subscription = stripe_state.add_subscription(
            guild_id="1000", purchaser_user_id="5000", now=NOW
        )
        await sync(clients, subscription.id, event_id="evt_First")
        subscription.metadata = {}

        with caplog.at_level(logging.INFO, logger="lyvure_web.billing_sync"):
            outcome = await sync(clients, subscription.id, event_id="evt_Stripped")

        assert outcome is SyncOutcome.NOT_LYVURE
        (error,) = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert "metadata" in error.getMessage()
        assert subscription.id not in error.getMessage()
        # No behaviour change beyond the log: nothing new is pushed.
        assert bot_billing_state.versions[subscription.id] == 1

    async def test_a_subscription_that_was_never_lyvure_is_only_noted(
        self, clients, stripe_state, bot_billing_state, caplog: pytest.LogCaptureFixture
    ) -> None:
        subscription = stripe_state.add_subscription(guild_id=None, purchaser_user_id=None, now=NOW)

        with caplog.at_level(logging.INFO, logger="lyvure_web.billing_sync"):
            outcome = await sync(clients, subscription.id)

        assert outcome is SyncOutcome.NOT_LYVURE
        assert [r.levelno for r in caplog.records] == [logging.INFO]
        assert bot_billing_state.applied_snapshots == []


async def test_partial_pass_affects_health_until_a_complete_pass(
    clients: Clients,
    stripe_state: FakeStripeState,
    bot_billing_state: FakeBotBillingState,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from lyvure_web.health import WebHealth

    bad = stripe_state.add_subscription(
        guild_id="2000", purchaser_user_id="5000", now=NOW, status="from_the_future"
    )
    good = stripe_state.add_subscription(guild_id="1000", purchaser_user_id="5000", now=NOW)
    health = WebHealth()
    recovered = asyncio.Event()
    passes: list[bool] = []

    def observed(success: bool) -> None:
        health.reconciled(success)
        passes.append(success)
        if len(passes) == 1:
            bad.status = "active"
        else:
            recovered.set()

    with caplog.at_level(logging.INFO, logger="lyvure_web.health"):
        task = asyncio.create_task(
            run_reconciler(
                stripe=clients.stripe,
                bot=clients.bot,
                live_mode=False,
                interval_seconds=0,
                first_delay_seconds=0,
                observed=observed,
            )
        )
        try:
            await asyncio.wait_for(recovered.wait(), timeout=5)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert passes[:2] == [False, True]
        assert [
            r.message.split(".")[0] for r in caplog.records if r.name == "lyvure_web.health"
        ] == [
            "OPERATOR ALARM",
            "OPERATOR recovered",
        ]
        assert {good.id, bad.id} == set(bot_billing_state.snapshots)
        assert all(i not in caplog.text for i in [good.id, bad.id])


@pytest.mark.parametrize(
    "managed,country,warn",
    [(True, None, True), (True, "BR", True), (True, "DE", False), (False, None, False)],
)
@pytest.mark.parametrize("event", [None, "evt_changed"])
async def test_country_warning_is_non_destructive_and_private(
    clients, stripe_state, caplog, managed, country, warn, event
):
    sub = stripe_state.add_subscription(
        guild_id="1000",
        purchaser_user_id="5000",
        now=NOW,
        managed_payments=managed,
        billing_country=country,
    )
    assert await sync(clients, sub.id, event_id=event) == SyncOutcome.APPLIED
    assert ("Managed Payments billing country" in caplog.text) is warn
    assert sub.customer not in caplog.text
