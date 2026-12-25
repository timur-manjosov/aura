"""Synthetic Discord handoffs under refusal, lost acknowledgement and recovery."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from lyvure.backfill.history import fetch_history_page
from lyvure.commands.ask import _remove_public_deferral
from lyvure.privacy.author_lookup import LookupFailed, LookupRateLimited
from lyvure.privacy.gateway import ClientMessageAuthorSource
from tests import test_ask_command as direct
from tests import test_backfill_history as history
from tests import test_digest_delivery as digest
from tests import test_onboarding_delivery as onboarding
from tests import test_proactive_responder as proactive
from tests import test_setup_command as setup
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.test_setup_command import fresh_open_gate  # noqa:F401

_FAULTS = ("sdk", "http", "server", "disconnect")
_MARKER = "private transport detail"


def _fault(kind: str) -> Exception:
    if kind == "sdk":
        return discord.RateLimited(90)
    if kind == "disconnect":
        return ConnectionResetError(_MARKER)
    return discord.HTTPException(
        MagicMock(status=429 if kind == "http" else 503, reason="unavailable"), _MARKER
    )


@pytest.mark.parametrize("kind", _FAULTS)
async def test_summaries_do_not_repeat_uncertain_handoffs(
    store: LocalStore, kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    async with store.open() as db:
        gateway = digest.FakeGateway()
        channel = await digest.ready_guild(db, gateway)
        with patch.object(channel, "send", side_effect=_fault(kind)) as send:
            assert await digest._tick(db, gateway) == 0
            assert send.await_count == 1
        refused = kind in {"sdk", "http"}
        assert await digest._outcomes(db) == ["post_failed" if refused else "unconfirmed"]
        assert await digest._tick(db, gateway, digest.NOW + digest.STEP) == int(refused)
        welcome = onboarding.FakeGateway()
        target = await onboarding.ready_guild(db, welcome)
        member = onboarding._member()
        with patch.object(target, "send", side_effect=_fault(kind)) as post:
            await onboarding._deliver(db, welcome, member)
            assert post.await_count == 1
        await onboarding._deliver(db, welcome, member)
        assert not welcome.sent
        await onboarding._deliver(db, welcome, onboarding._member(user_id=91))
        assert len(welcome.sent) == 1
        assert _MARKER not in caplog.text
        assert not db.in_transaction


@pytest.mark.parametrize("kind", _FAULTS)
async def test_setup_receipt_failure_keeps_configuration_and_notice(
    store: LocalStore, kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    async with store.open() as db:
        view, client, guild = await setup._open(db, privacy=True)
        await setup._pick(view, client, guild, [11])
        await setup._walk_to_summary(view, client, guild)
        click = setup._interaction(client, guild)
        click.edit_original_response.side_effect = _fault(kind)
        with caplog.at_level(logging.WARNING):
            await setup._click(view, setup._button(view, "setup_button_apply"), click)
        assert await setup.is_extraction_enabled(db, channel_id=11)
        assert caplog.records and _MARKER not in caplog.text
        guild.channels_by_id[11].send.assert_awaited_once()
        click.edit_original_response.assert_awaited_once()
        click.response.send_message.assert_not_awaited()
        assert view.finished and not db.in_transaction


@pytest.mark.parametrize("kind", _FAULTS)
async def test_one_attempt_per_answer_on_transport_failure(
    store: LocalStore, kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    async with store.open() as db:
        fact = await proactive._seed_fact(db)
        await proactive._enable(db)
        msg = proactive._make_message()
        msg.channel.send.side_effect = _fault(kind)
        with patch(
            "lyvure.proactive.responder.synthesize_answer",
            AsyncMock(return_value=proactive._confident(fact)),
        ):
            outcome = await proactive._respond(db, msg, proactive._configured_settings())
        assert not outcome.posted
        msg.channel.send.assert_awaited_once()
        interaction = direct._make_interaction(
            db=db,
            embedding_model=None,
            settings=direct._fake_settings(llm_api_key=None, synthesis_model=None),
        )
        interaction.followup.send.side_effect = _fault(kind)
        await direct._invoke_ask(interaction, "rules?")
        interaction.followup.send.assert_awaited_once()
        interaction.delete_original_response = AsyncMock(side_effect=_fault(kind))
        assert not await _remove_public_deferral(interaction)
        assert not db.in_transaction and _MARKER not in caplog.text


@pytest.mark.parametrize("kind", _FAULTS)
async def test_author_lookup_defers_transient_failure(kind: str) -> None:
    client = MagicMock()
    client.get_channel.return_value = None
    client.fetch_channel = AsyncMock(side_effect=_fault(kind))
    result = await ClientMessageAuthorSource(client).author_of(1, 2)
    assert result is (
        LookupRateLimited.RATE_LIMITED if kind in {"sdk", "http"} else LookupFailed.FAILED
    )
    client.fetch_channel.assert_awaited_once()


@pytest.mark.parametrize("delay", [1.5, float("nan"), -1.0, float("inf")])
async def test_rate_waits_have_a_finite_budget(delay: float) -> None:
    channel = history._channel([discord.RateLimited(delay) for _ in range(10)])
    sleep = history._RecordingSleep()
    assert (
        await fetch_history_page(
            channel, after_message_id=None, before_message_id=99, limit=100, sleep=sleep
        )
        is None
    )
    if delay == 1.5:
        assert len(channel.history.calls) == 4 and sleep.delays == [delay] * 3
    else:
        assert len(channel.history.calls) == 1 and not sleep.delays


async def test_unresponsive_send_does_not_hold_the_handler(store: LocalStore) -> None:
    async def stalled(**kwargs: object) -> None:
        await asyncio.Event().wait()

    async with store.open() as db, asyncio.timeout(5):
        fact = await proactive._seed_fact(db)
        await proactive._enable(db)
        msg = proactive._make_message()
        msg.channel.send.side_effect = stalled
        with (
            patch(
                "lyvure.proactive.responder.synthesize_answer",
                AsyncMock(return_value=proactive._confident(fact)),
            ),
            patch("lyvure.discord_transport.STEP_TIMEOUT_SECONDS", 0.0),
        ):
            outcome = await proactive._respond(db, msg, proactive._configured_settings())
            assert not outcome.posted
            msg.channel.send.assert_awaited_once()
            assert not db.in_transaction


@pytest.mark.parametrize("kind", (*_FAULTS, "deleted"))
async def test_history_cursor_waits_for_a_transient_outage_only(
    store: LocalStore, kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    from lyvure.backfill.gateway import ClientBackfillGateway
    from tests import test_backfill_worker as worker

    client = MagicMock()
    client.get_channel.return_value = None
    client.fetch_channel = AsyncMock(
        side_effect=discord.NotFound(MagicMock(status=404), _MARKER)
        if kind == "deleted"
        else _fault(kind)
    )
    gateway = ClientBackfillGateway(client)
    async with store.open() as db:
        await worker._start(db)

        async def tick() -> worker.BackfillState:
            await worker.advance_due_backfills(
                db,
                MagicMock(),
                gateway,
                worker._detector(),
                settings=worker._settings(),
                now=worker.NOW,
                plan_gate=worker.PlanGate.unenforced(),
            )
            run = (await worker.get_recent_runs(db, guild_id=worker.GUILD_A, limit=1))[0]
            assert run.calls_spent == 0 and run.cursor_message_id is None
            return run.state

        assert await tick() is (
            worker.BackfillState.FAILED if kind == "deleted" else worker.BackfillState.RUNNING
        )
        client.fetch_channel.assert_awaited_once()
        if kind != "deleted":
            client.get_channel.return_value = worker.FakeChannel([])
            with patch.object(
                gateway, "resolve_channel", AsyncMock(return_value=client.get_channel.return_value)
            ):
                assert await tick() is worker.BackfillState.COMPLETED
        assert _MARKER not in caplog.text


@pytest.mark.parametrize("kind", ["disconnect", "deadline"])
async def test_history_partial_page_is_deferred_without_exposing_its_contents(
    kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Never move the cursor on a failed or stalled asynchronous iterator."""
    from collections.abc import AsyncIterator

    async def interrupted(**kwargs: object) -> AsyncIterator[discord.Message]:
        yield history._message(1)
        if kind == "disconnect":
            raise ConnectionResetError(_MARKER)
        await asyncio.Event().wait()

    channel = MagicMock()
    channel.history.side_effect = interrupted
    async with asyncio.timeout(2):
        with patch("lyvure.discord_transport.STEP_TIMEOUT_SECONDS", 0):
            assert (
                await fetch_history_page(
                    channel, after_message_id=None, before_message_id=99, limit=4
                )
                is None
            )
    channel.history.assert_called_once()
    assert _MARKER not in caplog.text


@pytest.mark.parametrize("sent", [False, True])
async def test_settlement_takes_one_driver_request_and_resists_late_replies(
    store: LocalStore, sent: bool
) -> None:
    """A second, contradictory reply must not revise the first outcome."""
    from lyvure.db.connection import utc_iso, write_transaction
    from lyvure.db.digest_state import (
        DigestRunOutcome,
        confirm_digest_run,
        mark_digest_run_failed,
        try_claim_digest_run,
    )
    from lyvure.db.onboarding_state import finish_welcome, reserve_welcome
    from lyvure.db.proactive_posts import hold_post_locked, settle_post
    from tests.privacy_data import BEFORE, CHANNEL_A, GUILD_A, MEMBER, REQUEST

    async with store.open() as db:
        run = await try_claim_digest_run(
            db,
            guild_id=GUILD_A,
            channel_id=CHANNEL_A,
            covered_from=utc_iso(BEFORE),
            covered_until=utc_iso(REQUEST),
            new_fact_count=1,
            milestone_count=0,
            updated_fact_count=0,
            outcome=DigestRunOutcome.UNCONFIRMED,
            cutoff=utc_iso(BEFORE),
            now=REQUEST,
        )
        welcome = await reserve_welcome(
            db,
            guild_id=GUILD_A,
            user_id=MEMBER,
            joined_at=utc_iso(BEFORE),
            fact_count=1,
            daily_cap=1,
            now=REQUEST,
        )
        async with write_transaction(db, immediate=True):
            post = await hold_post_locked(db, guild_id=GUILD_A, now=REQUEST)
        assert run is not None and welcome.row_id is not None
        for outcome in (sent, not sent):
            with patch.object(db, "_execute", wraps=db._execute) as dispatched:
                settle_digest = confirm_digest_run if outcome else mark_digest_run_failed
                await settle_digest(db, run_id=run)
                await finish_welcome(db, guild_id=GUILD_A, row_id=welcome.row_id, sent=outcome)
                await settle_post(db, guild_id=GUILD_A, reservation=post, posted=outcome)
                assert dispatched.await_count == 3
            assert not db.in_transaction
        assert await db.execute_fetchall("SELECT outcome, delivery_pending FROM digest_runs") == [
            ("posted" if sent else "post_failed", 0)
        ]
        assert await db.execute_fetchall("SELECT delivery_state FROM onboarding_sends") == [
            ("sent" if sent else "failed",)
        ]
        assert await db.execute_fetchall("SELECT pending FROM proactive_posts") == (
            [(0,)] if sent else []
        )


async def test_shutdown_joins_an_acknowledgement_already_on_the_worker(store: LocalStore) -> None:
    """A positive transport reply must survive cancellation inside its receipt write."""
    import threading

    from lyvure.db.connection import connection_lock, write_transaction
    from lyvure.db.proactive_posts import hold_post_locked, settle_post
    from tests.privacy_data import GUILD_A, REQUEST

    async with store.open() as db:
        async with write_transaction(db, immediate=True):
            post = await hold_post_locked(db, guild_id=GUILD_A, now=REQUEST)
        loop = asyncio.get_running_loop()
        writing, release = asyncio.Event(), threading.Event()

        def wait_to_commit() -> int:
            loop.call_soon_threadsafe(writing.set)
            assert release.wait(timeout=20)
            return 1

        await db.create_function("hold_receipt", 0, wait_to_commit)
        await db.executescript("""
            CREATE TEMP TRIGGER hold_post AFTER UPDATE ON proactive_posts
            BEGIN SELECT hold_receipt(); END;
        """)
        job = asyncio.create_task(settle_post(db, guild_id=GUILD_A, reservation=post, posted=True))
        try:
            await asyncio.wait_for(writing.wait(), timeout=10)
            job.cancel()
            tick = asyncio.Event()
            loop.call_soon(tick.set)
            await tick.wait()
            assert not job.done() and connection_lock(db).locked()
        finally:
            release.set()
            await asyncio.gather(job, return_exceptions=True)
        assert job.cancelled() and not db.in_transaction
        assert await db.execute_fetchall("SELECT pending FROM proactive_posts") == [(0,)]


async def test_an_acknowledged_reply_waits_for_a_busy_writer_during_shutdown(
    store: LocalStore,
) -> None:
    """A brief lock wait is part of recording the known result, too."""
    from lyvure.db.connection import connection_lock, write_transaction
    from lyvure.db.proactive_posts import hold_post_locked, settle_post
    from tests.privacy_data import GUILD_A, REQUEST

    async with store.open() as db:
        async with write_transaction(db, immediate=True):
            post = await hold_post_locked(db, guild_id=GUILD_A, now=REQUEST)
        entered = asyncio.Event()

        async def confirm() -> None:
            entered.set()
            await settle_post(db, guild_id=GUILD_A, reservation=post, posted=True)

        async with connection_lock(db):
            job = asyncio.create_task(confirm())
            await entered.wait()
            assert job.cancel()
            tick = asyncio.Event()
            asyncio.get_running_loop().call_soon(tick.set)
            await tick.wait()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert await db.execute_fetchall("SELECT pending FROM proactive_posts") == [(0,)]
