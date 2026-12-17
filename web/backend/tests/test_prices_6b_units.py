"""Stufe 6b units: the price settings, the price checks, the price cache, schedules, the warning store.

Pure functions and small classes, no HTTP: every rule is tested where it is
decided. Every amount is invented.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from aura_web.checkout_intents import CheckoutIntents
from aura_web.config import WebSettings
from aura_web.price_book import REFRESH_RETRY_SECONDS, PriceBook, PriceVerificationError
from aura_web.price_plans import (
    REGULAR_KEYS,
    PriceCatalog,
    PriceConfigurationError,
    build_catalog,
    parse_founder_until,
    parse_price_map,
)
from aura_web.stripe_api import StripeClient, StripeUnavailableError, parse_subscription
from aura_web.stripe_prices import InvalidPriceError, StripePrice, parse_price, price_problems
from aura_web.stripe_schedules import (
    InvalidScheduleError,
    is_resumable_own_schedule,
    parse_schedule,
    planned_change,
)
from fake_stripe import FakeStripeState, create_fake_stripe
from helpers import FAKE_STRIPE_BASE

PRICES = (
    "pro:month=price_proM,pro:year=price_proY,pro_plus:month=price_plusM,pro_plus:year=price_plusY"
)


def catalog(**overrides: Any) -> PriceCatalog:
    values = {
        "prices": PRICES,
        "founder_prices": "",
        "founder_until": "",
        "legacy_price_id": "",
    }
    values.update(overrides)
    return build_catalog(**values)


# --- the settings -------------------------------------------------------------------


class TestThePriceSettings:
    def test_the_four_prices_form_the_catalog(self) -> None:
        built = catalog()
        assert built.regular[("pro_plus", "year")] == "price_plusY"
        assert built.slot_of("price_proY").interval == "year"
        assert built.slot_of("price_unknown") is None
        assert built.legacy is False

    def test_the_legacy_setting_alone_sells_pro_monthly_exactly(self) -> None:
        built = catalog(prices="", legacy_price_id="price_only")
        assert built.legacy is True
        assert dict(built.regular) == {("pro", "month"): "price_only"}
        assert built.offers("pro_plus", "month") is False

    def test_both_forms_agreeing_is_the_new_form(self) -> None:
        built = catalog(legacy_price_id="price_proM")
        assert built.legacy is False

    def test_both_forms_disagreeing_refuse_the_start(self) -> None:
        with pytest.raises(PriceConfigurationError, match="disagree"):
            catalog(legacy_price_id="price_other")

    def test_nothing_set_refuses_the_start(self) -> None:
        with pytest.raises(PriceConfigurationError):
            catalog(prices="")

    @pytest.mark.parametrize(
        "raw",
        [
            "pro:month=price_proM",  # three missing
            PRICES + ",pro:month=price_again",  # a key twice
            PRICES.replace("pro_plus:year", "pro_plus:week"),
            PRICES.replace("pro_plus:year", "enterprise:year"),
            PRICES.replace("price_plusY", "prod_plusY"),
            PRICES.replace("price_plusY", "price_plusY;DROP"),
            PRICES.replace("price_plusY", "price_proM"),  # one ID twice
            PRICES.replace("pro:month", "PRO:month"),
            PRICES.replace("pro:month", "prо:month"),  # Cyrillic о
            PRICES.replace("=", "=="),
            "x" * 5000,
        ],
    )
    def test_a_malformed_price_setting_refuses_the_start(self, raw: str) -> None:
        with pytest.raises(PriceConfigurationError):
            catalog(prices=raw)

    def test_surrounding_spaces_and_a_trailing_comma_are_tolerated(self) -> None:
        spaced = " , ".join(PRICES.split(","))
        assert catalog(prices=f"  {spaced} , ").regular == catalog().regular
        assert parse_founder_until(" 2027-01-01T00:00:00Z ") == datetime(2027, 1, 1, tzinfo=UTC)

    def test_founder_prices_need_their_window_and_the_other_way_round(self) -> None:
        with pytest.raises(PriceConfigurationError):
            catalog(founder_prices="pro:month=price_fM")
        with pytest.raises(PriceConfigurationError):
            catalog(founder_until="2027-01-01T00:00:00+00:00")

    @pytest.mark.parametrize(
        "raw",
        [
            "pro_plus:month=price_fM",
            "pro:week=price_fM",
            "pro:month=price_proM",  # the ordinary price again
        ],
    )
    def test_a_founder_price_is_pro_only_and_its_own(self, raw: str) -> None:
        with pytest.raises(PriceConfigurationError):
            catalog(founder_prices=raw, founder_until="2027-01-01T00:00:00+00:00")

    def test_a_founder_price_beside_the_legacy_form_is_refused(self) -> None:
        with pytest.raises(PriceConfigurationError):
            catalog(
                prices="",
                legacy_price_id="price_only",
                founder_prices="pro:month=price_fM",
                founder_until="2027-01-01T00:00:00+00:00",
            )

    @pytest.mark.parametrize(
        "raw",
        [
            "2027-01-01",
            "2027-01-01T00:00:00",  # no offset: whose midnight?
            "tomorrow",
            "2027-13-01T00:00:00+00:00",
            "2027-01-01T00:00:00+00:00" + "0" * 50,
            "２０２７-01-01T00:00:00+00:00",
        ],
    )
    def test_the_window_end_must_be_an_instant_with_an_offset(self, raw: str) -> None:
        with pytest.raises(PriceConfigurationError):
            parse_founder_until(raw)

    def test_the_window_is_half_open(self) -> None:
        until = datetime(2027, 1, 1, tzinfo=UTC)
        built = catalog(founder_prices="pro:year=price_fY", founder_until=until.isoformat())
        assert built.price_for_purchase("pro", "year", until - timedelta(microseconds=1)) == (
            "price_fY"
        )
        assert built.price_for_purchase("pro", "year", until) == "price_proY"
        # No founder monthly configured: monthly is the ordinary price inside too.
        assert built.price_for_purchase("pro", "month", until - timedelta(days=1)) == "price_proM"
        assert built.price_for_purchase("pro_plus", "year", until - timedelta(days=1)) == (
            "price_plusY"
        )
        with pytest.raises(ValueError, match="aware"):
            built.founder_active(datetime(2026, 1, 1))  # noqa: DTZ001

    def test_another_offset_means_the_same_instant(self) -> None:
        berlin = catalog(
            founder_prices="pro:month=price_fM", founder_until="2027-01-01T01:00:00+01:00"
        )
        assert berlin.founder_until == datetime(2027, 1, 1, tzinfo=UTC)

    def test_a_plan_change_never_moves_to_a_founder_price(self) -> None:
        built = catalog(
            founder_prices="pro:month=price_fM", founder_until="2099-01-01T00:00:00+00:00"
        )
        assert built.plan_change_price("pro", "month") == "price_proM"
        assert built.slot_of("price_fM").plan == "pro"

    def test_the_settings_object_refuses_what_the_catalog_refuses(self) -> None:
        with pytest.raises(ValueError, match="STRIPE_PRICES"):
            WebSettings(
                _env_file=None,  # type: ignore[call-arg]
                discord_client_id="1",
                discord_client_secret="s",
                discord_bot_token="t",
                oauth_redirect_uri="https://frontend.test/api/auth/callback",
                post_login_redirect_url="https://frontend.test/",
                stripe_secret_key="sk_test_x",
                stripe_webhook_secret="whsec_x",
                stripe_prices="pro:month=price_x",
                checkout_success_url="https://frontend.test/?checkout=success",
                checkout_cancel_url="https://frontend.test/?checkout=cancelled",
                billing_portal_return_url="https://frontend.test/",
                bot_internal_api_url="https://bot.test",
                bot_internal_api_secret="b" * 40,
            )

    def test_every_key_is_required_and_nothing_more(self) -> None:
        assert len(REGULAR_KEYS) == 4
        assert parse_price_map("", setting="X", allowed=REGULAR_KEYS) == {}


# --- what Stripe holds ------------------------------------------------------------


def price_object(price_id: str = "price_proM", **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": price_id,
        "object": "price",
        "active": True,
        "currency": "eur",
        "unit_amount": 500,
        "type": "recurring",
        "billing_scheme": "per_unit",
        "recurring": {"interval": "month", "interval_count": 1, "usage_type": "licensed"},
        "currency_options": {"eur": {"unit_amount": 500}, "usd": {"unit_amount": 600}},
    }
    payload.update(overrides)
    return payload


class TestReadingAPrice:
    def test_a_price_with_a_usd_option(self) -> None:
        price = parse_price(price_object(), expected_id="price_proM")
        assert price.shown_amounts == {"eur": 500, "usd": 600}

    @pytest.mark.parametrize(
        "overrides",
        [
            {"id": "price_other"},
            {"object": "product"},
            {"active": "true"},
            {"type": "one_time"},
            {"billing_scheme": "tiered"},
            {"recurring": None},
            {"recurring": {"interval": "month", "interval_count": True}},
            {"recurring": {"interval": "month", "interval_count": 1, "usage_type": "metered"}},
            {"unit_amount": 0},
            {"unit_amount": -500},
            {"unit_amount": 5.5},
            {"unit_amount": "500"},
            {"unit_amount": True},
            {"unit_amount": None},  # a decimal-only price
            {"unit_amount": 10**12},
            {"currency": "EURO"},
            {"currency_options": {"usd": {"unit_amount": 0}}},
            {"currency_options": {"US": {"unit_amount": 600}}},
            {"currency_options": []},
        ],
    )
    def test_anything_aura_will_not_sell_with_is_refused(self, overrides) -> None:
        with pytest.raises(InvalidPriceError):
            parse_price(price_object(**overrides), expected_id="price_proM")


def stripe_price(price_id: str, interval: str, amount: int, **overrides: Any) -> StripePrice:
    values: dict[str, Any] = {
        "price_id": price_id,
        "active": True,
        "interval": interval,
        "interval_count": 1,
        "currency": "eur",
        "unit_amount": amount,
        "option_amounts": {"eur": amount, "usd": amount + 100},
    }
    values.update(overrides)
    return StripePrice(**values)


def good_prices() -> dict[str, StripePrice]:
    return {
        "price_proM": stripe_price("price_proM", "month", 500),
        "price_proY": stripe_price("price_proY", "year", 5000),
        "price_plusM": stripe_price("price_plusM", "month", 900),
        "price_plusY": stripe_price("price_plusY", "year", 9000),
    }


class TestTheConfigurationAgainstStripe:
    def test_good_prices_have_no_problem(self) -> None:
        assert price_problems(catalog(), good_prices()) == []

    @pytest.mark.parametrize(
        ("price_id", "change", "fragment"),
        [
            ("price_proM", None, "no such price"),
            ("price_proM", {"active": False}, "archived"),
            ("price_proY", {"interval": "month"}, "every year"),
            ("price_proM", {"interval_count": 3}, "every month"),
            ("price_plusM", {"currency": "usd"}, "not EUR"),
            ("price_plusM", {"option_amounts": {"eur": 900}}, "same currencies"),
            ("price_plusM", {"unit_amount": 500}, "swapped"),
        ],
    )
    def test_each_wrong_price_is_named(self, price_id, change, fragment) -> None:
        prices = good_prices()
        if change is None:
            del prices[price_id]
        else:
            base = prices[price_id]
            values = {"interval": base.interval, "amount": base.unit_amount}
            if "unit_amount" in change:
                values["amount"] = change.pop("unit_amount")
            values.update(change)
            interval = values.pop("interval")
            amount = values.pop("amount")
            prices[price_id] = stripe_price(price_id, interval, amount, **values)
        problems = price_problems(catalog(), prices)
        assert any(fragment in problem for problem in problems), problems
        # Never an amount in a problem line.
        assert not any(
            str(prices.get(price_id, good_prices()[price_id]).unit_amount) in p for p in problems
        )


# --- the cache --------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def stocked_state() -> FakeStripeState:
    state = FakeStripeState()
    state.prices.clear()
    for price_id, interval, amount in [
        ("price_proM", "month", 500),
        ("price_proY", "year", 5000),
        ("price_plusM", "month", 900),
        ("price_plusY", "year", 9000),
    ]:
        state.add_price(price_id, interval=interval, unit_amount=amount, usd_amount=amount + 100)
    return state


def client_for(http: httpx.AsyncClient, state: FakeStripeState) -> StripeClient:
    from pydantic import SecretStr

    return StripeClient(
        http,
        api_base=FAKE_STRIPE_BASE,
        secret_key=SecretStr(state.secret_key),
        catalog=catalog(),
        checkout_success_url="https://frontend.test/?s",
        checkout_cancel_url="https://frontend.test/?c",
        portal_return_url="https://frontend.test/",
    )


@pytest.fixture
async def book_parts():
    state = stocked_state()
    clock = Clock()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_fake_stripe(state)), base_url=FAKE_STRIPE_BASE
    ) as http:
        book = PriceBook(client_for(http, state), ttl_seconds=60, max_age_seconds=300, clock=clock)
        yield book, state, clock


class TestThePriceBook:
    async def test_the_startup_check_logs_each_price_with_its_amount(self, book_parts, caplog):
        book, state, _ = book_parts
        with caplog.at_level(logging.INFO):
            await book.verify_at_startup()
        (line,) = [r.getMessage() for r in caplog.records if "billing ready" in r.getMessage()]
        assert "pro_plus/year price_plusY (9000 eur, 9100 usd minor units)" in line
        assert state.secret_key not in line
        assert len(state.price_reads) == 4

    @pytest.mark.parametrize(
        "spoil",
        [
            lambda s: s.prices.pop("price_plusY"),
            lambda s: s.prices["price_proM"].update(active=False),
            lambda s: s.prices["price_proY"]["recurring"].update(interval="month"),
            lambda s: s.prices["price_plusM"].update(currency="usd"),
            lambda s: s.prices["price_plusM"].update(unit_amount=0),
            lambda s: s.prices["price_plusM"].update(type="one_time"),
            lambda s: setattr(s, "fail_price_status", 403),
        ],
    )
    async def test_a_wrong_configuration_refuses_the_start(self, book_parts, spoil) -> None:
        book, state, _ = book_parts
        spoil(state)
        with pytest.raises(PriceVerificationError):
            await book.verify_at_startup()

    async def test_an_outage_at_startup_is_a_warning_and_nothing_is_sold(
        self, book_parts, caplog
    ) -> None:
        book, state, _ = book_parts
        state.fail_price_status = 503
        with caplog.at_level(logging.WARNING):
            await book.verify_at_startup()
        assert any("startup goes on" in r.getMessage() for r in caplog.records)
        assert await book.current() is None

    async def test_a_stripe_that_hangs_at_startup_is_bounded(self) -> None:
        release = asyncio.Event()

        class Hanging(httpx.AsyncBaseTransport):
            async def handle_async_request(self, _: httpx.Request) -> httpx.Response:
                await release.wait()
                raise httpx.ConnectError("never")

        state = stocked_state()
        async with httpx.AsyncClient(transport=Hanging(), base_url=FAKE_STRIPE_BASE) as http:
            book = PriceBook(
                client_for(http, state),
                ttl_seconds=60,
                max_age_seconds=300,
                startup_deadline_seconds=0.05,
            )
            await asyncio.wait_for(book.verify_at_startup(), timeout=5)
            release.set()

    async def test_reads_are_cached_and_stale_reads_end_at_the_maximum_age(
        self, book_parts
    ) -> None:
        book, state, clock = book_parts
        await book.verify_at_startup()
        reads = len(state.price_reads)
        assert await book.current() is not None
        assert len(state.price_reads) == reads  # cached
        state.fail_price_status = 503
        clock.now += 61
        assert await book.current() is not None  # stale but within the maximum age
        clock.now += REFRESH_RETRY_SECONDS - 1
        reads = len(state.price_reads)
        await book.current()
        assert len(state.price_reads) == reads  # no retry before the pause is over
        clock.now += 300
        assert await book.current() is None

    async def test_a_price_archived_at_runtime_stops_sales_at_once(self, book_parts) -> None:
        book, state, clock = book_parts
        await book.verify_at_startup()
        state.prices["price_proM"]["active"] = False
        clock.now += 61
        assert await book.current() is None

    async def test_pro_plus_is_offered_only_with_three_plans(self, book_parts) -> None:
        book, _, _ = book_parts
        await book.verify_at_startup()
        two = await book.offers(tiers_enabled=False, now_utc=1_800_000_000)
        three = await book.offers(tiers_enabled=True, now_utc=1_800_000_000)
        assert two is not None and three is not None
        assert {offer.plan for offer in two} == {"pro"}
        assert {offer.plan for offer in three} == {"pro", "pro_plus"}

    async def test_many_concurrent_pages_cause_one_refresh(self, book_parts) -> None:
        book, state, clock = book_parts
        await book.verify_at_startup()
        clock.now += 61
        reads = len(state.price_reads)
        await asyncio.gather(*(book.current() for _ in range(20)))
        assert len(state.price_reads) - reads == 4


# --- schedules --------------------------------------------------------------------


def schedule(phases: list[dict[str, Any]], status: str = "active") -> dict[str, Any]:
    return {
        "id": "sub_sched_1",
        "object": "subscription_schedule",
        "status": status,
        "subscription": "sub_1",
        "phases": phases,
    }


def phase(start: int, end: int | None, price: str) -> dict[str, Any]:
    return {"start_date": start, "end_date": end, "items": [{"price": price, "quantity": 1}]}


class TestSchedules:
    def test_a_planned_downgrade_is_recognised(self) -> None:
        view = parse_schedule(
            schedule([phase(0, 100, "price_plusM"), phase(100, 200, "price_proM")])
        )
        change = planned_change(view, catalog=catalog(), current_plan="pro_plus", now=50)
        assert change is not None and (change.plan, change.at) == ("pro", 100)

    def test_a_released_schedule_plans_nothing(self) -> None:
        view = parse_schedule(
            schedule([phase(0, 100, "price_plusM"), phase(100, 200, "price_proM")], "released")
        )
        assert planned_change(view, catalog=catalog(), current_plan="pro_plus", now=50) is None
        assert not is_resumable_own_schedule(view, current_price_id="price_plusM", now=50)

    def test_a_mirror_of_the_subscription_is_resumable_anything_else_is_not(self) -> None:
        mirror = parse_schedule(schedule([phase(0, 100, "price_plusM")]))
        assert is_resumable_own_schedule(mirror, current_price_id="price_plusM", now=50)
        foreign = parse_schedule(
            schedule([phase(0, 100, "price_plusM"), phase(100, 200, "price_other")])
        )
        assert not is_resumable_own_schedule(foreign, current_price_id="price_plusM", now=50)
        assert planned_change(foreign, catalog=catalog(), current_plan="pro_plus", now=50) is None

    @pytest.mark.parametrize(
        "payload",
        [
            {"object": "subscription"},
            schedule([], status="weird"),
            schedule([{"start_date": "0", "end_date": None, "items": []}]),
            schedule([{"start_date": 0, "end_date": None, "items": [{"price": "prod_x"}]}]),
            schedule([{"start_date": -1, "end_date": None, "items": []}]),
            schedule([phase(0, None, "price_a")] * 21),
            {**schedule([]), "id": "sched_1"},
        ],
    )
    def test_a_malformed_schedule_is_refused(self, payload) -> None:
        with pytest.raises(InvalidScheduleError):
            parse_schedule(payload)


# --- the warning store ------------------------------------------------------------


class TestTheCheckoutWarningStore:
    def test_another_user_is_warned_within_the_lifetime_only(self) -> None:
        clock = Clock()
        intents = CheckoutIntents(ttl_seconds=1800, max_entries=10, clock=clock)
        intents.record("1000", "5000")
        clock.now += 61
        assert intents.concurrent_minutes("1000", "7000") == 2
        assert intents.concurrent_minutes("1000", "5000") is None
        assert intents.concurrent_minutes("2000", "7000") is None
        clock.now += 1800
        assert intents.concurrent_minutes("1000", "7000") is None
        assert len(intents) == 0

    def test_a_clock_turned_back_forgets_rather_than_warns_forever(self) -> None:
        clock = Clock()
        intents = CheckoutIntents(ttl_seconds=1800, max_entries=10, clock=clock)
        intents.record("1000", "5000")
        clock.now -= 10
        assert intents.concurrent_minutes("1000", "7000") is None

    def test_memory_is_bounded(self) -> None:
        intents = CheckoutIntents(ttl_seconds=1800, max_entries=3, clock=Clock())
        for guild in range(10):
            intents.record(str(guild), "5000")
        assert len(intents) == 3
        assert intents.concurrent_minutes("9", "7000") == 1
        assert intents.concurrent_minutes("0", "7000") is None

    @pytest.mark.parametrize(("ttl", "entries"), [(0, 1), (-1, 1), (10, 0)])
    def test_nonsense_bounds_are_refused(self, ttl: float, entries: int) -> None:
        with pytest.raises(ValueError, match="positive"):
            CheckoutIntents(ttl_seconds=ttl, max_entries=entries)


def subscription_payload(**overrides: Any) -> dict[str, Any]:
    """A one-item Pro subscription as Stripe serialises it, with invented IDs."""
    payload: dict[str, Any] = {
        "id": "sub_unit",
        "object": "subscription",
        "customer": "cus_unit",
        "status": "active",
        "metadata": {"aura_guild_id": "1000", "aura_discord_user_id": "5000"},
        "cancel_at_period_end": False,
        "cancel_at": None,
        "pause_collection": None,
        "latest_invoice": {
            "id": "in_unit",
            "status": "paid",
            "billing_reason": "subscription_update",
        },
        "livemode": False,
        "schedule": None,
        "items": {
            "object": "list",
            "data": [
                {
                    "id": "si_unit",
                    "price": {"id": "price_proM"},
                    "quantity": 1,
                    "current_period_start": 1_700_000_000,
                    "current_period_end": 1_702_592_000,
                }
            ],
        },
    }
    payload.update(overrides)
    return payload


class TestAPendingPlanChange:
    def test_no_pending_update_is_none(self) -> None:
        snapshot = parse_subscription(subscription_payload(), catalog=catalog())
        assert snapshot.pending_update_expires_at is None
        assert snapshot.latest_invoice_id == "in_unit"

    def test_a_pending_update_is_read_and_never_sent_to_the_bot(self) -> None:
        pending = {"expires_at": 1_700_080_000, "subscription_items": []}
        snapshot = parse_subscription(
            subscription_payload(pending_update=pending), catalog=catalog()
        )
        assert snapshot.pending_update_expires_at == 1_700_080_000
        payload = snapshot.internal_api_payload()
        assert "pending_update" not in json.dumps(payload)
        assert "in_unit" not in json.dumps(payload)

    @pytest.mark.parametrize(
        "pending",
        ["soon", [], {"expires_at": "1700080000"}, {"expires_at": -1}, {"expires_at": True}, {}],
    )
    def test_a_malformed_pending_update_is_refused(self, pending: object) -> None:
        with pytest.raises(StripeUnavailableError):
            parse_subscription(subscription_payload(pending_update=pending), catalog=catalog())

    def test_an_unexpanded_or_foreign_invoice_id_is_no_id(self) -> None:
        for invoice in ("in_unit", None, "sub_not_an_invoice", {"id": 5}):
            snapshot = parse_subscription(
                subscription_payload(latest_invoice=invoice), catalog=catalog()
            )
            assert snapshot.latest_invoice_id == ("in_unit" if invoice == "in_unit" else None)
