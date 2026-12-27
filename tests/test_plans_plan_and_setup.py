"""Stufe 6a: what /lyvure-plan shows on three plans, and what setup may switch on.

/lyvure-plan's sentences are built from read_plan_usage in every locale, and the
card renders them. The setup rules are the one place every way of switching
capture on (/lyvure-config, /lyvure-setup, the web) is checked against the plan:
switching off is never refused, and a server over its limit after a
downgrade keeps its settings.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

import aiosqlite
import pytest

from lyvure.billing import PlanGate
from lyvure.cards import build_tiered_plan_card
from lyvure.commands.plan import tiered_plan_lines
from lyvure.config import BillingMode, Settings
from lyvure.db.ask_state import try_acquire_ask_call_slot
from lyvure.db.connection import utc_iso
from lyvure.db.extraction_queue import enqueue_message
from lyvure.db.repository import init_schema
from lyvure.i18n import SUPPORTED_LOCALES
from lyvure.plans.setup_rules import setup_plan_rules
from lyvure.plans.usage import read_plan_usage
from lyvure.setup_flow import ChangeKind, Feature, PlanRefusal, SetupChange, plan_refusal

FREE = 100000000000000001
PRO = 200000000000000002
MODERATOR = 4242
NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "discord_token": "t",
        "billing_mode": BillingMode.ENFORCED,
        "internal_api_secret": "s" * 40,
        "plan_tiers_enabled": True,
        "billing_complimentary_guild_ids": str(PRO),
    }
    values.update(overrides)
    return Settings(**values)


def _gate(settings: Settings | None = None, **kwargs: Any) -> PlanGate:
    return PlanGate.from_settings(settings or _settings(), records=[], clock=lambda: NOW, **kwargs)


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


async def _switch_on(conn: aiosqlite.Connection, *channel_ids: int, guild_id: int = FREE) -> None:
    for channel_id in channel_ids:
        await conn.execute(
            "INSERT INTO extraction_channel_config "
            "(guild_id, channel_id, extraction_enabled, updated_by_id, updated_at) "
            "VALUES (?, ?, 1, ?, ?)",
            (guild_id, channel_id, MODERATOR, utc_iso(NOW)),
        )
    await conn.commit()


class TestPlanLines:
    async def test_usage_and_resets_are_shown(self, conn: aiosqlite.Connection) -> None:
        for user_id in range(3):
            await try_acquire_ask_call_slot(
                conn, guild_id=FREE, user_id=user_id, guild_cap=99, user_cap=None, now=NOW
            )
        usage = await read_plan_usage(conn, _gate(), guild_id=FREE, settings=_settings(), now=NOW)
        lines = tiered_plan_lines(usage, locale="en-US")
        assert lines[0] == "This server is on **Free**."
        month = next(line for line in lines if line.startswith("AI answers this month"))
        assert "3 of 100" in month
        reset = int(datetime(2027, 1, 1, tzinfo=UTC).timestamp())
        assert f"<t:{reset}:" in month

    async def test_channels_over_the_limit_and_waiting_messages_are_named(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _switch_on(conn, 10, 20, 30)
        for message_id in range(4):
            await enqueue_message(
                conn,
                guild_id=FREE,
                channel_id=10,
                message_id=message_id + 1,
                channel_name="general",
                content="text",
                message_created_at=NOW,
                now=NOW,
            )
        usage = await read_plan_usage(conn, _gate(), guild_id=FREE, settings=_settings(), now=NOW)
        assert (usage.capture_enabled, usage.capture_running) == (3, 2)
        assert usage.queued_messages == 4 and usage.review_waiting == 0
        text = "\n".join(tiered_plan_lines(usage, locale="en-US"))
        assert "2 of the 3" in text
        assert "4 " in text

    async def test_the_trial_names_its_end(self, conn: aiosqlite.Connection) -> None:
        gate = _gate(trials={FREE: NOW + timedelta(days=3)})
        usage = await read_plan_usage(conn, gate, guild_id=FREE, settings=_settings(), now=NOW)
        text = "\n".join(tiered_plan_lines(usage, locale="en-US"))
        assert "**Pro**" in text
        assert f"<t:{int((NOW + timedelta(days=3)).timestamp())}:" in text

    @pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
    async def test_every_locale_renders_lines_and_card(
        self, conn: aiosqlite.Connection, locale: str
    ) -> None:
        await _switch_on(conn, 10, 20, 30)
        usage = await read_plan_usage(conn, _gate(), guild_id=FREE, settings=_settings(), now=NOW)
        lines = tiered_plan_lines(usage, locale=locale)
        for line in lines:
            assert not re.search(r"\{[a-z_]+\}", line), line
        card = build_tiered_plan_card(
            usage, locale=locale, lines=lines, dashboard_url="https://example.invalid/dashboard"
        )
        assert card.paragraphs or card.bullets


def _on(channel_id: int) -> SetupChange:
    return SetupChange(kind=ChangeKind.EXTRACTION_ON, channel_id=channel_id)


def _off(channel_id: int) -> SetupChange:
    return SetupChange(kind=ChangeKind.EXTRACTION_OFF, channel_id=channel_id)


class TestSetupRules:
    async def test_off_there_are_no_rules(self, conn: aiosqlite.Connection) -> None:
        gate = _gate(_settings(plan_tiers_enabled=False))
        assert await setup_plan_rules(conn, gate, guild_id=FREE) is None

    async def test_free_may_switch_capture_on_in_two_channels(
        self, conn: aiosqlite.Connection
    ) -> None:
        rules = await setup_plan_rules(conn, _gate(), guild_id=FREE)
        assert rules is not None
        assert Feature.PROACTIVE not in rules.allowed_features
        assert Feature.DIGEST not in rules.allowed_features
        assert plan_refusal([_on(1), _on(2)], rules) is None
        assert plan_refusal([_on(1), _on(2), _on(3)], rules) is PlanRefusal.CAPTURE_LIMIT

    async def test_a_proactive_or_digest_switch_on_is_refused_on_free(
        self, conn: aiosqlite.Connection
    ) -> None:
        rules = await setup_plan_rules(conn, _gate(), guild_id=FREE)
        assert rules is not None
        assert (
            plan_refusal([SetupChange(kind=ChangeKind.PROACTIVE_ON, channel_id=1)], rules)
            is PlanRefusal.FEATURE
        )
        assert (
            plan_refusal([SetupChange(kind=ChangeKind.PROACTIVE_OFF, channel_id=1)], rules) is None
        )

    async def test_over_the_limit_after_a_downgrade_only_adding_is_refused(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _switch_on(conn, 10, 20, 30)
        rules = await setup_plan_rules(conn, _gate(), guild_id=FREE)
        assert rules is not None
        assert plan_refusal([_off(30)], rules) is None
        assert plan_refusal([_on(10)], rules) is None  # already on: adds nothing
        assert plan_refusal([_on(40)], rules) is PlanRefusal.CAPTURE_LIMIT
        assert plan_refusal([_off(20), _off(30), _on(40)], rules) is None

    async def test_pro_has_no_channel_limit(self, conn: aiosqlite.Connection) -> None:
        rules = await setup_plan_rules(conn, _gate(), guild_id=PRO)
        assert rules is not None
        assert plan_refusal([_on(i) for i in range(1, 60)], rules) is None


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
@pytest.mark.parametrize(
    "state",
    ["active", "payment_pending", "renewal_pending", "payment_grace", "canceling", "ended"],
)
async def test_tier_and_status_never_report_two_different_plans(
    conn: aiosqlite.Connection, locale: str, state: str
) -> None:
    from lyvure.billing.entitlement import InvoiceStatus, PlanTier, SubscriptionStatus
    from lyvure.i18n import t
    from tests.test_billing_entitlement import record

    start, end = NOW - timedelta(days=1), NOW + timedelta(days=29)
    if state == "renewal_pending":
        start, end = NOW - timedelta(days=31), NOW - timedelta(days=1)
    sub = record(
        guild_id=FREE,
        plan_tier=PlanTier.PRO_PLUS,
        current_period_start=start,
        current_period_end=end,
        cancel_at_period_end=state == "canceling",
        latest_invoice_status=InvoiceStatus.OPEN
        if state in {"payment_grace", "payment_pending"}
        else InvoiceStatus.PAID,
        status={
            "payment_grace": SubscriptionStatus.PAST_DUE,
            "ended": SubscriptionStatus.CANCELED,
        }.get(state, SubscriptionStatus.ACTIVE),
    )
    gate = PlanGate.from_settings(_settings(), records=[sub], clock=lambda: NOW)
    usage = await read_plan_usage(conn, gate, guild_id=FREE, settings=_settings(), now=NOW)
    assert usage.plan.standing.standing.value == state
    lines = tiered_plan_lines(usage, locale=locale)
    expected = t("plan_name_free" if state == "ended" else "plan_name_pro_plus", locale)
    assert expected in lines[0]
    if state == "renewal_pending":
        deadline = int((end + timedelta(hours=72)).timestamp())
        assert lines[1] == t("plan_standing_renewal_pending", locale, date=f"<t:{deadline}:f>")
    card = build_tiered_plan_card(usage, locale=locale, lines=lines, dashboard_url=None)
    assert card.paragraphs[:2] == tuple(lines[:2])
    assert "Pro" not in lines[1].replace(expected, "")
    assert "/lyvure-ask" in "\n".join(lines)
    assert not re.search(r"\{[a-z_]+\}|\[plan_", "\n".join(lines))


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
async def test_queue_and_review_are_distinct_at_each_capture_boundary(
    conn: aiosqlite.Connection, locale: str
) -> None:
    from lyvure.db.extraction_state import try_acquire_extraction_call_slot
    from lyvure.i18n import t
    from tests.test_plans_capture_import_trial import _candidate

    await _switch_on(conn, 10)
    for _ in range(5):
        assert (
            await try_acquire_extraction_call_slot(
                conn, guild_id=FREE, channel_id=10, message_count=1, daily_cap=5, now=NOW
            )
        ).granted
    for message in (1, 2):
        await enqueue_message(
            conn,
            guild_id=FREE,
            channel_id=10,
            message_id=message,
            channel_name="general",
            content="Queued",
            message_created_at=NOW,
            now=NOW,
        )
    await _candidate(conn, message_id=3, created=NOW - timedelta(days=14))
    for delta, paused in [(timedelta(microseconds=-1), False), (timedelta(), True)]:
        usage = await read_plan_usage(
            conn, _gate(), guild_id=FREE, settings=_settings(), now=NOW + delta
        )
        assert usage.capture_paused is paused
        assert (usage.queued_messages, usage.review_waiting, usage.capture_today) == (2, 1, 5)
        lines = tiered_plan_lines(usage, locale=locale)
        assert t("plan_capture_waiting", locale, count=2) in lines
        assert t("plan_review_waiting", locale, count=1) in lines
        assert t("plan_capture_today", locale, used=5, cap=5) in lines
        assert (t("plan_capture_paused", locale, days=14) in lines) is paused
        assert not re.search(r"\{[a-z_]+\}|\[plan_", "\n".join(lines))


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
async def test_limits_apply_when_billing_is_off(conn: aiosqlite.Connection, locale: str) -> None:
    from lyvure.i18n import t

    settings = _settings(billing_mode=BillingMode.DISABLED)
    usage = await read_plan_usage(conn, _gate(settings), guild_id=FREE, settings=settings, now=NOW)
    lines = tiered_plan_lines(usage, locale=locale)
    assert t("plan_billing_off", locale) in lines
    assert str(usage.limits.monthly_answers) in "\n".join(lines)


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
async def test_canceling_one_subscription_does_not_predict_a_new_tier(
    conn: aiosqlite.Connection, locale: str
) -> None:
    from lyvure.i18n import t
    from tests.test_billing_entitlement import record

    sub = record(
        guild_id=PRO,
        current_period_start=NOW,
        current_period_end=NOW + timedelta(days=1),
        cancel_at_period_end=True,
    )
    gate = PlanGate.from_settings(_settings(), records=[sub], clock=lambda: NOW)
    usage = await read_plan_usage(conn, gate, guild_id=PRO, settings=_settings(), now=NOW)
    lines = tiered_plan_lines(usage, locale=locale)
    assert t("plan_basis_complimentary", locale) in lines
    assert "<t:" in lines[2]
    assert all(
        t(k, locale) not in lines[2]
        for k in ("plan_name_free", "plan_name_pro", "plan_name_pro_plus")
    )


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
async def test_free_plan_reply_with_all_notices_fits_in_one_message(
    conn: aiosqlite.Connection, locale: str
) -> None:
    from dataclasses import replace

    from lyvure.i18n import t

    usage = await read_plan_usage(conn, _gate(), guild_id=FREE, settings=_settings(), now=NOW)
    usage = replace(
        usage,
        answers_braked=True,
        capture_enabled=500,
        capture_running=2,
        queued_messages=99999,
        capture_today=35,
        review_waiting=99999,
        capture_paused=True,
        month_used=2500,
        today_used=300,
    )
    lines = tiered_plan_lines(usage, locale=locale)
    lines.append(t("plan_includes_free_tiers", locale, channels=usage.limits.capture_channels))
    lines.append(t("plan_manage_link", locale, url="https://example.invalid/" + "x" * 200))
    assert len("\n".join(lines).encode("utf-16-le")) // 2 <= 2000


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
async def test_trial_and_unsettled_purchase_are_both_visible(
    conn: aiosqlite.Connection, locale: str
) -> None:
    from lyvure.billing.entitlement import InvoiceStatus
    from lyvure.i18n import t
    from tests.test_billing_entitlement import record

    end = NOW + timedelta(days=3)
    sub = record(
        guild_id=FREE,
        current_period_start=NOW,
        current_period_end=NOW + timedelta(days=30),
        paid_period_start=None,
        paid_through=None,
        paid_invoice_id=None,
        confirmed_tier=None,
        latest_invoice_status=InvoiceStatus.OPEN,
        managed_payments=True,
    )
    gate = PlanGate.from_settings(_settings(), records=[sub], trials={FREE: end}, clock=lambda: NOW)
    usage = await read_plan_usage(conn, gate, guild_id=FREE, settings=_settings(), now=NOW)
    lines = tiered_plan_lines(usage, locale=locale)
    assert lines[1] == t("plan_trial_status", locale, date=f"<t:{int(end.timestamp())}:f>")
    assert lines[2] == t("plan_first_payment_pending", locale)
    card = build_tiered_plan_card(usage, locale=locale, lines=lines, dashboard_url=None)
    assert lines[2] in card.paragraphs
