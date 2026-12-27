"""Stufe 6b on the bot's side: a subscription's paid plan, from the wire to the decision.

The web backend now tells the bot which paid plan a subscription's prices are
(`plan`, optional and additive). These tests pin the contract in both deploy
orders, the stored column (fresh, migrated, SQLCipher), the decision "highest
granting plan wins", the switch-off equality ("Pro Plus is Pro while
PLAN_TIERS_ENABLED is off"), the additive `plan_payload` fields, the usage
route, and the rate-limited double-payment alarm.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import discord
import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer
from pydantic import SecretStr

from lyvure.billing import GracePolicy, PlanGate
from lyvure.billing.apply import DoublePaymentAlarm
from lyvure.billing.entitlement import (
    InvoiceStatus,
    PlanBasis,
    PlanTier,
    SubscriptionRecord,
    SubscriptionStatus,
    decide_plan,
    resolve_standing,
)
from lyvure.billing.internal_api import create_internal_api_app, plan_payload
from lyvure.config import BillingMode, Settings
from lyvure.db.repository import init_schema
from lyvure.db.subscriptions import (
    SubscriptionSnapshot,
    apply_subscription_snapshot,
    load_subscription_records,
    verify_subscriptions_schema,
)

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
SECRET = "internal-api-test-secret-" + "x" * 30
AUTH = {"Authorization": f"Bearer {SECRET}"}
POLICY = GracePolicy(renewal_grace=timedelta(hours=72), payment_failure_grace=timedelta(days=7))
GUILD = "100000000000000001"
GUILD_INT = int(GUILD)


def wire_snapshot(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "subscription_id": "sub_A1",
        "customer_id": "cus_A1",
        "guild_id": GUILD,
        "purchaser_user_id": "5000",
        "status": "active",
        "cancel_at_period_end": False,
        "cancel_at": None,
        "collection_paused": False,
        "latest_invoice_status": "paid",
        "current_period_start": int(NOW.timestamp()),
        "current_period_end": int((NOW + timedelta(days=30)).timestamp()),
        "livemode": False,
        "on_pro_price": True,
    }
    values.update(overrides)
    values.setdefault("managed_payments", False)
    if values["latest_invoice_status"] == "paid" and values["on_pro_price"]:
        values.setdefault("paid_invoice_id", "in_proof")
    return values


def apply_body(snapshot: dict[str, Any], *, event: str = "evt_1", version: int = 0) -> dict:
    return {
        "event_id": event,
        "event_type": "customer.subscription.updated",
        "expected_version": version,
        "snapshot": snapshot,
    }


def record(
    subscription_id: str = "sub_A1",
    *,
    plan_tier: PlanTier | None = None,
    on_pro_price: bool = True,
    status: SubscriptionStatus = SubscriptionStatus.ACTIVE,
) -> SubscriptionRecord:
    return SubscriptionRecord(
        subscription_id=subscription_id,
        guild_id=GUILD_INT,
        customer_id="cus_A1",
        purchaser_user_id=5000,
        status=status,
        cancel_at_period_end=False,
        cancel_at=None,
        collection_paused=False,
        latest_invoice_status=InvoiceStatus.PAID,
        current_period_start=NOW - timedelta(days=1),
        current_period_end=NOW + timedelta(days=29),
        livemode=False,
        on_pro_price=on_pro_price,
        version=1,
        confirmed_at=NOW,
        plan_tier=plan_tier,
        paid_period_start=NOW - timedelta(days=1),
        paid_through=NOW + timedelta(days=29),
        managed_payments=False,
        paid_invoice_id="in_proof",
        confirmed_tier=plan_tier or PlanTier.PRO,
    )


def settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "discord_token": "t",
        "llm_api_key": "fake-key",
        "synthesis_model": "openrouter/fake/model",
        "billing_mode": BillingMode.ENFORCED,
        "internal_api_secret": "s" * 40,
        "plan_tiers_enabled": True,
    }
    values.update(overrides)
    return Settings(**values)


@pytest_asyncio.fixture
async def api():
    """The internal API over a fresh database; the gate is rebuilt per test as needed."""
    conn = await aiosqlite.connect(":memory:")
    await init_schema(conn)
    holder: dict[str, Any] = {}

    async def start(gate: PlanGate, discord_client: Any = None) -> TestClient:
        app = create_internal_api_app(
            conn, gate, secret=SecretStr(SECRET), clock=lambda: NOW, discord=discord_client
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        holder["client"] = client
        return client

    try:
        yield start, conn
    finally:
        if "client" in holder:
            await holder["client"].close()
        await conn.close()


def tiered_gate(**overrides: Any) -> PlanGate:
    return PlanGate.from_settings(settings(**overrides), records=[], clock=lambda: NOW)


class TestPaidTier:
    def test_no_plan_recorded_and_on_a_price_is_pro(self) -> None:
        assert record().paid_tier is PlanTier.PRO

    def test_pro_plus_is_pro_plus(self) -> None:
        assert record(plan_tier=PlanTier.PRO_PLUS).paid_tier is PlanTier.PRO_PLUS

    def test_off_every_price_pays_for_nothing_whatever_the_plan(self) -> None:
        assert record(plan_tier=PlanTier.PRO_PLUS, on_pro_price=False).paid_tier is None

    def test_free_is_never_a_subscriptions_plan(self) -> None:
        with pytest.raises(ValueError):
            record(plan_tier=PlanTier.FREE)


class TestTheDecision:
    def decide(self, records: list[SubscriptionRecord], *, tiers: bool) -> PlanTier:
        from lyvure.billing.entitlement import TierInputs

        return decide_plan(
            guild_id=GUILD_INT,
            records=records,
            now=NOW,
            policy=POLICY,
            enforced=True,
            complimentary=False,
            tiers=TierInputs() if tiers else None,
        ).tier

    def test_a_pro_plus_subscription_buys_pro_plus_with_tiers_on(self) -> None:
        assert self.decide([record(plan_tier=PlanTier.PRO_PLUS)], tiers=True) is PlanTier.PRO_PLUS

    def test_a_pro_plus_subscription_is_pro_with_tiers_off(self) -> None:
        assert self.decide([record(plan_tier=PlanTier.PRO_PLUS)], tiers=False) is PlanTier.PRO

    def test_the_highest_granting_plan_wins_whatever_the_order(self) -> None:
        pro = record("sub_Pro")
        plus = record("sub_Plus", plan_tier=PlanTier.PRO_PLUS)
        assert self.decide([pro, plus], tiers=True) is PlanTier.PRO_PLUS
        assert self.decide([plus, pro], tiers=True) is PlanTier.PRO_PLUS

    def test_an_ended_pro_plus_beside_a_granting_pro_is_pro(self) -> None:
        ended = record("sub_Plus", plan_tier=PlanTier.PRO_PLUS, status=SubscriptionStatus.CANCELED)
        assert self.decide([record("sub_Pro"), ended], tiers=True) is PlanTier.PRO

    def test_a_pro_plus_subscription_moved_off_its_prices_grants_nothing(self) -> None:
        moved = record(plan_tier=PlanTier.PRO_PLUS, on_pro_price=False)
        assert self.decide([moved], tiers=True) is PlanTier.FREE

    def test_a_legacy_row_without_a_plan_is_pro_with_tiers_on(self) -> None:
        assert self.decide([record()], tiers=True) is PlanTier.PRO

    def test_the_standing_is_the_same_with_and_without_a_plan(self) -> None:
        plain = resolve_standing([record()], now=NOW, policy=POLICY)
        plus = resolve_standing([record(plan_tier=PlanTier.PRO_PLUS)], now=NOW, policy=POLICY)
        assert plain == plus


class TestTheWireContract:
    async def test_an_old_web_snapshot_without_a_plan_is_stored_as_pro(self, api) -> None:
        start, conn = api
        client = await start(tiered_gate())
        response = await client.post(
            "/internal/v1/subscriptions/apply", json=apply_body(wire_snapshot()), headers=AUTH
        )
        assert response.status == 200
        (stored,) = await load_subscription_records(conn)
        assert stored.plan_tier is None and stored.paid_tier is PlanTier.PRO

    async def test_a_pro_plus_snapshot_is_stored_and_decides_pro_plus(self, api) -> None:
        start, conn = api
        gate = tiered_gate()
        client = await start(gate)
        response = await client.post(
            "/internal/v1/subscriptions/apply",
            json=apply_body(wire_snapshot(plan="pro_plus")),
            headers=AUTH,
        )
        assert response.status == 200
        (stored,) = await load_subscription_records(conn)
        assert stored.plan_tier is PlanTier.PRO_PLUS
        assert gate.plan_for(GUILD_INT).tier is PlanTier.PRO_PLUS
        assert gate.plan_for(GUILD_INT).basis is PlanBasis.SUBSCRIPTION

    async def test_moving_from_pro_plus_back_to_pro_clears_the_plan(self, api) -> None:
        start, _ = api
        gate = tiered_gate()
        client = await start(gate)
        await client.post(
            "/internal/v1/subscriptions/apply",
            json=apply_body(wire_snapshot(plan="pro_plus")),
            headers=AUTH,
        )
        response = await client.post(
            "/internal/v1/subscriptions/apply",
            json=apply_body(wire_snapshot(), event="evt_2", version=1),
            headers=AUTH,
        )
        assert response.status == 200
        assert gate.plan_for(GUILD_INT).tier is PlanTier.PRO

    @pytest.mark.parametrize(
        "plan", ["free", "PRO_PLUS", "Pro", "pro plus", "pro_plus ", "", 1, True, ["pro"], {}]
    )
    async def test_any_other_plan_value_is_refused_and_writes_nothing(self, api, plan) -> None:
        start, conn = api
        client = await start(tiered_gate())
        response = await client.post(
            "/internal/v1/subscriptions/apply",
            json=apply_body(wire_snapshot(plan=plan)),
            headers=AUTH,
        )
        assert response.status == 400
        assert await load_subscription_records(conn) == []

    async def test_a_plan_on_a_subscription_on_no_plans_prices_is_refused(self, api) -> None:
        start, conn = api
        client = await start(tiered_gate())
        response = await client.post(
            "/internal/v1/subscriptions/apply",
            json=apply_body(wire_snapshot(plan="pro", on_pro_price=False)),
            headers=AUTH,
        )
        assert response.status == 400
        assert await load_subscription_records(conn) == []

    async def test_an_explicit_null_plan_is_the_old_contract(self, api) -> None:
        start, _ = api
        client = await start(tiered_gate())
        response = await client.post(
            "/internal/v1/subscriptions/apply",
            json=apply_body(wire_snapshot(plan=None)),
            headers=AUTH,
        )
        assert response.status == 200


class TestPlanPayload:
    def test_the_old_fields_are_unchanged_and_the_new_ones_are_added(self) -> None:
        gate = PlanGate(
            enforced=True,
            policy=POLICY,
            complimentary_guild_ids=frozenset(),
            records=[record(plan_tier=PlanTier.PRO_PLUS)],
            clock=lambda: NOW,
        )
        payload = plan_payload(gate.plan_for(GUILD_INT), gate.records_for(GUILD_INT))
        # Tiers off: Pro Plus is Pro, and the web is told not to offer Pro Plus.
        assert payload["tier"] == "pro"
        assert payload["plan"] == "pro"
        assert payload["tiers_enabled"] is False
        assert payload["subscriptions"][0]["plan"] == "pro_plus"

    def test_tier_stays_pro_for_pro_plus_with_tiers_on(self) -> None:
        gate = PlanGate.from_settings(
            settings(), records=[record(plan_tier=PlanTier.PRO_PLUS)], clock=lambda: NOW
        )
        payload = plan_payload(
            gate.plan_for(GUILD_INT), gate.records_for(GUILD_INT), tiers_enabled=True
        )
        assert payload["tier"] == "pro"
        assert payload["plan"] == "pro_plus"

    async def test_the_route_reports_tiers_only_when_billing_is_enforced(self, api) -> None:
        start, _ = api
        client = await start(tiered_gate(billing_mode=BillingMode.DISABLED))
        response = await client.post(
            "/internal/v1/guilds/plans", json={"guild_ids": [GUILD]}, headers=AUTH
        )
        assert (await response.json())["plans"][GUILD]["tiers_enabled"] is False

    async def test_the_route_reports_tiers_with_the_switch_on_and_enforced(self, api) -> None:
        start, _ = api
        client = await start(tiered_gate())
        response = await client.post(
            "/internal/v1/guilds/plans", json={"guild_ids": [GUILD]}, headers=AUTH
        )
        body = (await response.json())["plans"][GUILD]
        assert body["tiers_enabled"] is True
        assert body["plan"] == "free"
        assert body["tier"] == "free"


class TestPlanUsage:
    async def test_no_usage_while_tiers_are_off(self, api) -> None:
        start, _ = api
        client = await start(tiered_gate(plan_tiers_enabled=False))
        response = await client.post(
            "/internal/v1/guilds/plan-usage", json={"guild_id": GUILD}, headers=AUTH
        )
        assert response.status == 200
        assert await response.json() == {"usage": None}

    async def test_usage_names_the_month_its_limit_and_the_reset(self, api) -> None:
        start, _ = api
        gate = tiered_gate()
        client = await start(gate)
        response = await client.post(
            "/internal/v1/guilds/plan-usage", json={"guild_id": GUILD}, headers=AUTH
        )
        usage = (await response.json())["usage"]
        assert usage["month_used"] == 0
        assert usage["month_limit"] == gate.limits_for(GUILD_INT).monthly_answers
        assert usage["resets_at"] == int(datetime(2027, 1, 1, tzinfo=UTC).timestamp())

    @pytest.mark.parametrize(
        "body",
        [{}, {"guild_id": 1}, {"guild_id": "0"}, {"guild_id": "01"}, {"guild_id": GUILD, "x": 1}],
    )
    async def test_a_malformed_request_is_refused(self, api, body) -> None:
        start, _ = api
        client = await start(tiered_gate())
        response = await client.post("/internal/v1/guilds/plan-usage", json=body, headers=AUTH)
        assert response.status == 400

    async def test_the_route_needs_the_secret(self, api) -> None:
        start, _ = api
        client = await start(tiered_gate())
        response = await client.post("/internal/v1/guilds/plan-usage", json={"guild_id": GUILD})
        assert response.status == 401


MANAGER_ID = 700
MEMBER_ID = 701
BOT_ID = 702


class _FakeDiscord:
    def __init__(self, guild: Any, *, ready: bool = True) -> None:
        self._guild = guild
        self._ready = ready

    def is_ready(self) -> bool:
        return self._ready

    def get_guild(self, guild_id: int, /) -> Any:
        return self._guild if self._guild is not None and guild_id == GUILD_INT else None


def _guild_with(roster: dict[int, Any], *, unavailable: bool = False) -> MagicMock:
    guild = MagicMock(spec=discord.Guild)
    guild.id = GUILD_INT
    guild.unavailable = unavailable

    async def fetch_member(user_id: int) -> Any:
        found = roster.get(user_id)
        if found is None:
            raise discord.NotFound(MagicMock(status=404, reason="Not Found"), "Unknown Member")
        if isinstance(found, BaseException):
            raise found
        member = MagicMock(spec=discord.Member)
        member.id = user_id
        member.bot = user_id == BOT_ID
        member.guild_permissions = found
        return member

    guild.fetch_member = AsyncMock(side_effect=fetch_member)
    return guild


_ROSTER: dict[int, Any] = {
    MANAGER_ID: discord.Permissions(manage_guild=True),
    MEMBER_ID: discord.Permissions(send_messages=True),
    BOT_ID: discord.Permissions(administrator=True),
}


class TestTheBillingAuthorization:
    """The bot's own fresh check before any plan change the web sends to Stripe."""

    async def ask(self, client: TestClient, user_id: int, **extra: Any) -> Any:
        return await client.post(
            "/internal/v1/guilds/billing/authorize",
            json={"guild_id": GUILD, "actor_user_id": str(user_id), **extra},
            headers=AUTH,
        )

    async def test_a_manager_is_authorized(self, api) -> None:
        start, _ = api
        client = await start(tiered_gate(), _FakeDiscord(_guild_with(_ROSTER)))
        response = await self.ask(client, MANAGER_ID)
        assert response.status == 200
        assert await response.json() == {"authorized": True}

    async def test_an_administrator_is_authorized(self, api) -> None:
        start, _ = api
        roster = {MANAGER_ID: discord.Permissions(administrator=True)}
        client = await start(tiered_gate(), _FakeDiscord(_guild_with(roster)))
        assert (await self.ask(client, MANAGER_ID)).status == 200

    @pytest.mark.parametrize("user_id", [MEMBER_ID, 999, BOT_ID])
    async def test_a_member_without_the_right_a_stranger_and_a_bot_are_refused(
        self, api, user_id: int
    ) -> None:
        start, _ = api
        client = await start(tiered_gate(), _FakeDiscord(_guild_with(_ROSTER)))
        response = await self.ask(client, user_id)
        assert response.status == 403
        assert set(await response.json()) == {"error"}

    async def test_a_guild_lyvure_is_not_in_is_refused(self, api) -> None:
        start, _ = api
        client = await start(tiered_gate(), _FakeDiscord(None))
        response = await self.ask(client, MANAGER_ID)
        assert response.status == 403

    async def test_a_lookup_that_fails_is_never_a_pass(self, api) -> None:
        start, _ = api
        roster = {MANAGER_ID: discord.HTTPException(MagicMock(status=500, reason="x"), "boom")}
        client = await start(tiered_gate(), _FakeDiscord(_guild_with(roster)))
        response = await self.ask(client, MANAGER_ID)
        assert response.status == 503

    @pytest.mark.parametrize(
        ("discord_client", "status"),
        [(None, 503), ("not_ready", 503), ("unavailable", 503)],
    )
    async def test_a_bot_that_cannot_check_answers_503(self, api, discord_client, status) -> None:
        start, _ = api
        if discord_client == "not_ready":
            discord_client = _FakeDiscord(_guild_with(_ROSTER), ready=False)
        elif discord_client == "unavailable":
            discord_client = _FakeDiscord(_guild_with(_ROSTER, unavailable=True))
        client = await start(tiered_gate(), discord_client)
        response = await self.ask(client, MANAGER_ID)
        assert response.status == status
        assert (await response.json()).get("authorized") is None

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"guild_id": GUILD},
            {"guild_id": GUILD, "actor_user_id": 700},
            {"guild_id": GUILD, "actor_user_id": "0700"},
            {"guild_id": GUILD, "actor_user_id": "٧٠٠"},
            {"guild_id": GUILD, "actor_user_id": "700", "plan": "pro_plus"},
            {"guild_id": GUILD, "actor_user_id": str(2**64)},
        ],
    )
    async def test_a_malformed_request_is_refused(self, api, body) -> None:
        start, _ = api
        client = await start(tiered_gate(), _FakeDiscord(_guild_with(_ROSTER)))
        response = await client.post(
            "/internal/v1/guilds/billing/authorize", json=body, headers=AUTH
        )
        assert response.status == 400

    async def test_the_route_needs_the_secret(self, api) -> None:
        start, _ = api
        client = await start(tiered_gate(), _FakeDiscord(_guild_with(_ROSTER)))
        response = await client.post(
            "/internal/v1/guilds/billing/authorize",
            json={"guild_id": GUILD, "actor_user_id": str(MANAGER_ID)},
        )
        assert response.status == 401


class TestTheColumn:
    async def test_a_pre_6b_table_gains_plan_tier_and_keeps_its_rows_as_pro(
        self, tmp_path: Path
    ) -> None:
        conn = await aiosqlite.connect(tmp_path / "old.db")
        try:
            await init_schema(conn)
            await conn.execute("ALTER TABLE guild_subscriptions DROP COLUMN plan_tier")
            await conn.commit()
            await apply_old_row(conn)
            await verify_subscriptions_schema(conn)
            (stored,) = await load_subscription_records(conn)
        finally:
            await conn.close()
        assert stored.plan_tier is None
        assert stored.paid_tier is PlanTier.PRO

    async def test_the_column_refuses_a_value_outside_the_two_plans(self, tmp_path: Path) -> None:
        conn = await aiosqlite.connect(tmp_path / "db.db")
        try:
            await init_schema(conn)
            await store(conn, PlanTier.PRO_PLUS)
            with pytest.raises(aiosqlite.IntegrityError):
                await conn.execute("UPDATE guild_subscriptions SET plan_tier = 'free'")
        finally:
            await conn.close()

    async def test_the_column_round_trips_under_sqlcipher(self, tmp_path: Path) -> None:
        from lyvure.db.encryption import connect_database, create_encrypted_database

        key = "ab" * 32
        path = tmp_path / "enc.db"
        create_encrypted_database(path, key)
        conn = await connect_database(str(path), key)
        try:
            await init_schema(conn)
            await verify_subscriptions_schema(conn)
            await store(conn, PlanTier.PRO_PLUS)
            (stored,) = await load_subscription_records(conn)
        finally:
            await conn.close()
        assert stored.plan_tier is PlanTier.PRO_PLUS


async def store(conn: aiosqlite.Connection, tier: PlanTier | None) -> None:
    await apply_subscription_snapshot(
        conn,
        snapshot=SubscriptionSnapshot(
            subscription_id="sub_A1",
            guild_id=GUILD_INT,
            customer_id="cus_A1",
            purchaser_user_id=5000,
            status=SubscriptionStatus.ACTIVE,
            cancel_at_period_end=False,
            cancel_at=None,
            collection_paused=False,
            latest_invoice_status=InvoiceStatus.PAID,
            current_period_start=NOW,
            current_period_end=NOW + timedelta(days=30),
            livemode=False,
            on_pro_price=True,
            plan_tier=tier,
            managed_payments=False,
            paid_invoice_id="in_proof",
        ),
        event_id=None,
        event_type=None,
        expected_version=0,
        now=NOW,
    )


async def apply_old_row(conn: aiosqlite.Connection) -> None:
    """A row as a Stufe 6a bot wrote it: every column but plan_tier."""
    await conn.execute(
        "INSERT INTO guild_subscriptions (subscription_id, guild_id, customer_id, "
        "purchaser_user_id, status, cancel_at_period_end, cancel_at, collection_paused, "
        "latest_invoice_status, current_period_start, current_period_end, livemode, version, "
        "first_seen_at, confirmed_at, on_pro_price, past_due_since) VALUES "
        "('sub_Old', ?, 'cus_Old', 5000, 'active', 0, NULL, 0, 'paid', ?, ?, 0, 1, ?, ?, 1, NULL)",
        (
            GUILD_INT,
            int(NOW.timestamp()),
            int((NOW + timedelta(days=30)).timestamp()),
            NOW.isoformat(),
            NOW.isoformat(),
        ),
    )
    await conn.commit()


class TestTheDoublePaymentAlarm:
    def test_one_line_per_guild_per_interval(self, caplog: pytest.LogCaptureFixture) -> None:
        alarm = DoublePaymentAlarm(interval=timedelta(hours=6))
        granting = frozenset({"sub_A", "sub_B"})
        with caplog.at_level(logging.ERROR, logger="lyvure.billing.apply"):
            assert alarm.note(GUILD_INT, granting, now=NOW) is True
            assert alarm.note(GUILD_INT, granting, now=NOW + timedelta(hours=5)) is False
            assert alarm.note(GUILD_INT, granting, now=NOW + timedelta(hours=6)) is True
        lines = [r for r in caplog.records if r.name == "lyvure.billing.apply"]
        assert len(lines) == 2
        assert "OPERATOR ALARM" in lines[0].getMessage()
        assert "5000" not in lines[0].getMessage()

    def test_its_memory_is_bounded(self) -> None:
        alarm = DoublePaymentAlarm(max_guilds=3)
        for guild in range(1, 10):
            alarm.note(guild, frozenset({"sub_A", "sub_B"}), now=NOW)
        assert len(alarm) == 3

    def test_each_guild_alarms_on_its_own(self) -> None:
        alarm = DoublePaymentAlarm()
        granting = frozenset({"sub_A", "sub_B"})
        assert alarm.note(1, granting, now=NOW) is True
        assert alarm.note(2, granting, now=NOW) is True
