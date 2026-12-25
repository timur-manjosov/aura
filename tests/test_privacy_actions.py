"""Member-facing actions, in-memory selections and export boundaries."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from unittest.mock import MagicMock, patch

import aiosqlite
import discord
import pytest

from lyvure.billing import PlanGate
from lyvure.commands import data_admin, privacy
from lyvure.commands.operator_privacy import parse_discord_id
from lyvure.db.models import Fact
from lyvure.db.source_guard import source_allowed
from lyvure.digest import scheduler
from lyvure.i18n import SUPPORTED_LOCALES, t
from lyvure.onboarding import listener
from lyvure.privacy.export import csv_safe_cell
from lyvure.privacy.ledger import DeletionReason
from lyvure.privacy.requests import execute_fact_deletion, reapply_ledger, set_automatic_pause
from tests import test_digest_scheduler as digest
from tests import test_onboarding_listener as welcome
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import BEFORE, GUILD_A, GUILD_B, MEMBER, OTHER, REQUEST, add_fact, snowflake
from tests.test_onboarding_delivery import _deliver
from tests.test_p7a_commands import _interaction, _settings
from tests.test_privacy_recovery import remove_member


@pytest.mark.parametrize("locale", SUPPORTED_LOCALES)
async def test_member_summary_and_choices(store: LocalStore, locale: str) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger)
        for guild, actor in ((GUILD_A, MEMBER), (GUILD_A, OTHER), (GUILD_B, MEMBER)):
            await add_fact(db, guild_id=guild, author=actor, when=BEFORE, content="private-marker")
        from tests.privacy_data import add_billing_rows

        for guild in (GUILD_A, GUILD_B):
            await add_billing_rows(db, guild_id=guild)
        await set_automatic_pause(
            db, ledger, guild_id=GUILD_B, user_id=OTHER, paused=True, now=BEFORE
        )
        call = _interaction(db, ledger)
        call.locale = locale
        await privacy.privacy_command.callback(call)
        view = call.response.send_message.await_args.kwargs["view"]

        async def click(key: str) -> str:
            button = next(item for item in view.children if item.label == t(key, locale))
            tap = _interaction(db, ledger)
            await button.callback(tap)
            msg = tap.followup.send.await_args
            assert msg.kwargs["ephemeral"] is True
            return str(msg.args[0])

        summary = await click("privacy_access_button")
        assert "private-marker" not in summary and str(MEMBER) not in summary
        assert t("privacy_separate_counts", locale, billing=1, receipts=0) in summary
        assert "cus_test" not in summary and "sub_" not in summary
        assert (
            t(
                "privacy_counts",
                locale,
                facts=1,
                candidates=0,
                waiting=0,
                asks=0,
                welcomes=0,
                diagnostics=0,
                actions=0,
            )
            in summary
        )
        with patch.object(privacy, "utc_now", return_value=REQUEST):
            await asyncio.gather(click("privacy_pause_button"), click("privacy_pause_button"))
            assert await ledger.count() == 2
            assert t("privacy_paused", locale) in await click("privacy_access_button")
        assert not await source_allowed(db, GUILD_A, snowflake(REQUEST + timedelta(days=1)), MEMBER)
        assert await source_allowed(db, GUILD_B, snowflake(BEFORE), MEMBER)
        assert await source_allowed(db, GUILD_A, snowflake(BEFORE), OTHER)
        with patch.object(privacy, "utc_now", return_value=REQUEST + timedelta(hours=1)):
            await click("privacy_resume_button")
        assert await source_allowed(db, GUILD_A, snowflake(REQUEST + timedelta(days=1)), MEMBER)
        assert not await source_allowed(db, GUILD_A, snowflake(REQUEST), MEMBER)
        assert t("privacy_resumed", locale) in await click("privacy_access_button")
        assert await ledger.count() == 3
        await remove_member(db, ledger)
        remaining = await click("privacy_access_button")
        assert t("privacy_separate_counts", locale, billing=1, receipts=3) in remaining
        assert (
            t(
                "privacy_counts",
                locale,
                facts=0,
                candidates=0,
                waiting=0,
                asks=0,
                welcomes=0,
                diagnostics=0,
                actions=0,
            )
            in remaining
        )


async def test_export_is_withdrawn_before_handoff(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE, content="private-marker")
        call = _interaction(db, ledger)

        read = data_admin.get_export_snapshot

        async def erase_after_read(
            conn: aiosqlite.Connection, guild_id: int, *, max_bytes: int
        ) -> tuple[list[Fact], list[tuple[int, int]]]:
            snapshot = await read(conn, guild_id, max_bytes=max_bytes)
            assert snapshot and snapshot[0][0].content == "private-marker"
            await remove_member(db, ledger)
            return snapshot

        with (
            patch.object(data_admin, "_last_export", {}),
            patch.object(data_admin, "get_export_snapshot", side_effect=erase_after_read),
        ):
            await data_admin.export_command.callback(call)
            sent = call.followup.send.await_args
            assert sent.kwargs.get("ephemeral") and "files" not in sent.kwargs
            assert GUILD_A not in data_admin._last_export


async def test_welcome_respects_member_preference_and_releases_selection(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        gw = welcome.FakeGateway()
        await welcome.ready_guild(db, gw, with_content=False)
        fact = await welcome.add_fact(db)
        await set_automatic_pause(
            db, ledger, guild_id=welcome.GUILD_A, user_id=MEMBER, paused=True, now=BEFORE
        )
        await _deliver(db, gw, welcome._member(user_id=MEMBER))
        assert not gw.sent
        started, resume = asyncio.Event(), asyncio.Event()
        resolve = gw.resolve_channel

        async def held(channel_id: int) -> welcome.FakeChannel | None:
            started.set()
            await resume.wait()
            return await resolve(channel_id)

        with patch.object(gw, "resolve_channel", side_effect=held):
            task = asyncio.create_task(_deliver(db, gw, welcome._member(user_id=OTHER)))
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                [wave] = list(listener._WAVES.values())
                assert wave.content is not None
                await execute_fact_deletion(
                    db,
                    ledger,
                    guild_id=welcome.GUILD_A,
                    fact_id=fact,
                    fact_created_at=welcome.NOW,
                    reason=DeletionReason.MODERATOR_REQUEST,
                    now=REQUEST,
                )
                assert wave.content is None and wave.revision is None
            finally:
                resume.set()
                await task
        assert not gw.sent and not listener._WAVES


async def test_digest_preview_invalidated_at_last_read(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await digest.ready_guild(db, digest.FakeGateway(), with_content=False)
        fact = await digest.add_fact(db, created_at=digest.NOW)
        guild = MagicMock(spec=discord.Guild, id=digest.GUILD_A, preferred_locale="de")
        guild.get_channel.return_value = None
        # A concurrent erasure commits just before the last validation read.
        # The reader holds its own connection lock throughout this handoff.
        from typing import Any

        query = db.execute_fetchall
        reads = 0

        async def check(sql: str, *args: Any, **kwargs: Any) -> Any:
            nonlocal reads
            if "WITH retired AS" in sql:
                reads += 1
                if reads == 2:
                    await execute_fact_deletion(
                        writer,
                        ledger,
                        guild_id=digest.GUILD_A,
                        fact_id=fact,
                        fact_created_at=digest.NOW,
                        reason=DeletionReason.ADMIN_REQUEST,
                        now=REQUEST,
                    )
            return await query(sql, *args, **kwargs)

        async with store.open() as writer:
            with patch.object(db, "execute_fetchall", side_effect=check):
                result = await scheduler.preview_digest(
                    db,
                    guild=guild,
                    settings=_settings(),
                    plan_gate=PlanGate.unenforced(),
                    now=digest.NOW,
                )
        assert reads == 2
        assert result.status == "changed" and result.message is None


async def test_manage_view_uses_current_context(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        view = data_admin.ForgetFactView(
            locale="en-US", invoker_id=MEMBER, guild_id=GUILD_A, fact_id=1
        )
        for tap in (
            _interaction(db, ledger, manage_guild=False),
            _interaction(db, ledger, guild_id=GUILD_B),
        ):
            assert not await view.interaction_check(tap)
            tap.response.send_message.assert_awaited_once()
        assert await view.interaction_check(_interaction(db, ledger))


def test_long_input_is_not_a_valid_operator_reference() -> None:
    assert parse_discord_id("8" * 10000) is None


@pytest.mark.parametrize("prefix", ["\ufeff", "\u200b", "\n", "   ", "\u202d"])
def test_exports_are_text_even_after_spreadsheet_whitespace_cleanup(prefix: str) -> None:
    assert csv_safe_cell(prefix + "=1").startswith("'")
    assert csv_safe_cell("3 + 4") == "3 + 4"


async def test_admin_gets_a_private_receipt_on_storage_failure(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        fact = await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        view = data_admin.ForgetFactView(
            locale="de", invoker_id=MEMBER, guild_id=GUILD_A, fact_id=fact
        )
        modal = data_admin.DeleteServerDataModal(locale="de", guild_id=GUILD_A)
        modal.name_input._value = "Test Server"
        first, second = (_interaction(db, ledger) for _ in range(2))
        with patch.object(ledger, "record", side_effect=OSError("private-marker")):
            await view.confirm.callback(first)
            await modal.on_submit(second)
        first.response.defer.assert_awaited_once()
        assert first.edit_original_response.await_args.kwargs["content"] == t("privacy_retry", "de")
        assert second.followup.send.await_args.args[0] == t("privacy_retry", "de")
        assert second.followup.send.await_args.kwargs["ephemeral"]
        assert await ledger.count() == 0
        assert await db.execute_fetchall("SELECT id FROM facts")


async def test_open_reviews_drop_their_timeout_copy_on_erasure(store: LocalStore) -> None:
    from lyvure.commands.facts import AddFactModal
    from lyvure.commands.pending import PendingReviewView, _next_review
    from lyvure.commands.supersede import SupersedeConfirmView
    from lyvure.db.models import Fact
    from lyvure.db.pending_facts import PendingFact
    from lyvure.db.repository import get_fact_by_id
    from tests.privacy_data import CHANNEL_A, add_candidate

    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        for guild in (GUILD_A, GUILD_B):
            await add_candidate(db, guild_id=guild, author=MEMBER, when=BEFORE)
        pairs = [
            await _next_review(db, MagicMock(), guild_id=g, locale="de", invoker_id=OTHER)
            for g in (GUILD_A, GUILD_B)
        ]
        views: list[PendingReviewView] = []
        for pair in pairs:
            assert pair is not None
            embed, view = pair
            assert isinstance(view, PendingReviewView)
            view.message = MagicMock(embeds=[embed])
            views.append(view)
        facts = []
        for i, author in enumerate((MEMBER, OTHER)):
            num = await add_fact(
                db, guild_id=GUILD_A, author=author, when=BEFORE + timedelta(seconds=i)
            )
            facts.append(await get_fact_by_id(db, guild_id=GUILD_A, fact_id=num))
        old, new = facts
        assert old and new
        confirm = SupersedeConfirmView(
            db=db, guild_id=GUILD_A, old_fact=old, new_fact=new, locale="de", invoker_id=OTHER
        )
        confirm.message = MagicMock()
        modal = AddFactModal(
            db=db,
            model=MagicMock(),
            locale="de",
            guild_id=GUILD_A,
            channel_id=CHANNEL_A,
            message_id=old.message_id,
            source_author_id=MEMBER,
            prefill_content="sample",
        )
        assert await confirm.interaction_check(_interaction(db, ledger, user_id=OTHER))
        assert not await confirm.interaction_check(
            _interaction(db, ledger, user_id=OTHER, manage_guild=False)
        )
        await remove_member(db, ledger)
        assert views[0].message is None and confirm.message is None and views[1].message is not None
        views[0].message = MagicMock()
        assert views[0].message is None
        assert modal.content_input.default is None and modal.is_finished()
        for active in (views[0], confirm):
            assert not any(isinstance(v, (Fact, PendingFact)) for v in vars(active).values())
