"""Stripe Price objects: validating one, and checking the whole catalog against what Stripe holds.

The amounts Lyvure charges live in Stripe and nowhere in this repository. This
service reads every configured Price (read-only), turns each into a
`StripePrice` field by field -- the same refusal-over-guess rule as
lyvure_web.stripe_api -- and checks the set against the configuration
(`price_problems`): a typo in the web's .env, a price archived in the
dashboard or a monthly price entered as the yearly one is caught before anyone
pays, not after.

Pure: no network. The reads happen in lyvure_web.stripe_api.StripeClient and
lyvure_web.price_book.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from lyvure_web.price_plans import INTERVALS, PriceCatalog

# The one base currency Lyvure's prices are created in (Stufe 6b). A price in
# another base currency is a different product line or a typo.
BASE_CURRENCY: Final = "eur"

# The extra currency shown beside the base one, when a price carries it as a
# currency option. Checkout picks the customer's currency itself.
SHOWN_OPTION_CURRENCY: Final = "usd"

# The largest amount, in minor units, any Lyvure price may have: 10,000.00 in
# the currency. Far above anything this product would charge, and low enough
# that an extra zero or two in the dashboard is caught at startup instead of
# on a customer's card.
MAX_UNIT_AMOUNT: Final = 1_000_000

_CURRENCY: Final = re.compile(r"[a-z]{3}")


class InvalidPriceError(Exception):
    """A Price object Stripe returned that this code will not sell with. Never quotes Stripe text."""


@dataclass(frozen=True)
class StripePrice:
    """One recurring Price, reduced to what Lyvure sells and shows.

    Attributes
    ----------
    price_id
        The Price's ID.
    active
        Whether the Price can still be used for new purchases.
    interval
        The recurring interval Stripe reports (``month``, ``year``, ...).
    interval_count
        How many intervals one period is.
    currency
        The base currency, lower case.
    unit_amount
        The base amount in minor units.
    option_amounts
        Every currency option's amount in minor units, by currency, the base
        currency included when Stripe lists it there.
    """

    price_id: str
    active: bool
    interval: str
    interval_count: int
    currency: str
    unit_amount: int
    option_amounts: Mapping[str, int]

    @property
    def shown_amounts(self) -> dict[str, int]:
        """Return the amounts a page may show: the base currency and, if present, USD.

        Returns
        -------
        dict[str, int]
            Currency to minor units; never any other currency.
        """
        amounts = {self.currency: self.unit_amount}
        usd = self.option_amounts.get(SHOWN_OPTION_CURRENCY)
        if usd is not None and self.currency != SHOWN_OPTION_CURRENCY:
            amounts[SHOWN_OPTION_CURRENCY] = usd
        return amounts


def _strict_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def parse_price(payload: object, *, expected_id: str) -> StripePrice:
    """Validate a Price object (with ``currency_options`` expanded) into a `StripePrice`.

    Parameters
    ----------
    payload
        What Stripe returned for ``GET /v1/prices/{id}?expand[]=currency_options``.
    expected_id
        The ID that was asked for.

    Returns
    -------
    StripePrice
        The validated price.

    Raises
    ------
    InvalidPriceError
        For anything that is not a recurring, per-unit, licensed price with a
        whole positive amount at most `MAX_UNIT_AMOUNT` in a three-letter
        currency, whose ID is the one asked for, and whose currency options
        are each well formed. Inactive prices and prices in another interval
        are NOT refused here -- `price_problems` names them against the
        configuration.
    """
    if not isinstance(payload, dict) or payload.get("object") != "price":
        raise InvalidPriceError("Stripe did not return a price object")
    if payload.get("id") != expected_id:
        raise InvalidPriceError("Stripe returned a different price than was asked for")
    active = payload.get("active")
    if not isinstance(active, bool):
        raise InvalidPriceError("the price has no usable active flag")
    if payload.get("type") != "recurring" or payload.get("billing_scheme") != "per_unit":
        raise InvalidPriceError("the price is not a recurring per-unit price")
    recurring = payload.get("recurring")
    if not isinstance(recurring, dict):
        raise InvalidPriceError("the price has no recurring terms")
    interval = recurring.get("interval")
    interval_count = _strict_int(recurring.get("interval_count"))
    if not isinstance(interval, str) or interval_count is None or interval_count < 1:
        raise InvalidPriceError("the price has no usable interval")
    if recurring.get("usage_type", "licensed") != "licensed":
        raise InvalidPriceError("the price is metered")
    currency = payload.get("currency")
    if not isinstance(currency, str) or _CURRENCY.fullmatch(currency) is None:
        raise InvalidPriceError("the price has no usable currency")
    unit_amount = _amount(payload.get("unit_amount"))
    options: dict[str, int] = {}
    raw_options = payload.get("currency_options")
    if raw_options is not None:
        if not isinstance(raw_options, dict):
            raise InvalidPriceError("the price has malformed currency options")
        for option_currency, option in raw_options.items():
            if not isinstance(option_currency, str) or _CURRENCY.fullmatch(option_currency) is None:
                raise InvalidPriceError("the price has a currency option of no usable currency")
            if not isinstance(option, dict):
                raise InvalidPriceError("the price has a malformed currency option")
            options[option_currency] = _amount(option.get("unit_amount"))
    return StripePrice(
        price_id=expected_id,
        active=active,
        interval=interval,
        interval_count=interval_count,
        currency=currency,
        unit_amount=unit_amount,
        option_amounts=options,
    )


def _amount(value: object) -> int:
    amount = _strict_int(value)
    if amount is None or amount <= 0 or amount > MAX_UNIT_AMOUNT:
        raise InvalidPriceError("the price has no usable amount")
    return amount


def price_problems(catalog: PriceCatalog, prices: Mapping[str, StripePrice]) -> list[str]:
    """Check every configured price against what Stripe holds for it.

    Parameters
    ----------
    catalog
        The configured prices.
    prices
        What Stripe returned, by Price ID; a configured ID missing here is a
        price Stripe does not have.

    Returns
    -------
    list[str]
        One line per problem, naming the plan, the interval and the reason --
        never an amount and never Stripe's text. Empty when the catalog is
        sellable.

    Notes
    -----
    What is refused, and why each one: a missing or inactive price cannot be
    bought; another interval than the configured one would bill a yearly
    price monthly or the other way round; an interval count other than 1
    would bill every two months under "monthly"; a base currency other than
    EUR is not what the prices were set up in; currency options that differ
    between prices would let a subscription in USD fail to move to a plan
    without a USD amount; and a Pro Plus price not above the Pro price of the
    same interval is the signature of two IDs swapped in the .env.
    """
    problems: list[str] = []
    slots = {price_id: catalog.slot_of(price_id) for price_id in catalog.all_price_ids()}
    currency_sets: set[frozenset[str]] = set()
    for price_id, slot in slots.items():
        assert slot is not None
        label = f"{slot.plan}:{slot.interval}{' (founder)' if slot.founder else ''}"
        price = prices.get(price_id)
        if price is None:
            problems.append(f"{label}: Stripe has no such price")
            continue
        if not price.active:
            problems.append(f"{label}: the price is archived (not active)")
        if price.interval != slot.interval or price.interval_count != 1:
            problems.append(f"{label}: the price does not bill every {slot.interval}")
        if price.currency != BASE_CURRENCY:
            problems.append(f"{label}: the price's base currency is not EUR")
        currency_sets.add(frozenset({price.currency, *price.option_amounts}))
    if len(currency_sets) > 1:
        problems.append("the prices do not all offer the same currencies")
    for interval in INTERVALS:
        pro = prices.get(catalog.regular.get(("pro", interval), ""))
        plus = prices.get(catalog.regular.get(("pro_plus", interval), ""))
        if pro is not None and plus is not None and plus.unit_amount <= pro.unit_amount:
            problems.append(f"pro_plus:{interval}: not above pro:{interval} (two IDs swapped?)")
    return problems
