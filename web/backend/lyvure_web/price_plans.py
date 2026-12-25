"""Which Stripe Price is which plan, decided by configuration and nowhere else.

Stufe 6b sells two paid plans, Pro and Pro Plus, each monthly or yearly, plus
a prepared founder price for Pro. A browser never names a price: it names a
plan and an interval from the fixed lists below, and `PriceCatalog` turns that
pair into the one configured Price ID -- or refuses. In the other direction,
every Price ID on a subscription is mapped back to its plan here, so a
subscription is on a plan only if every one of its prices is a configured
price of that same plan (lyvure_web.stripe_api.parse_subscription).

Two configuration forms, read by lyvure_web.config:

* the Stufe 6b form, ``LYVURE_WEB_STRIPE_PRICES`` -- exactly the four keys
  ``pro:month``, ``pro:year``, ``pro_plus:month`` and ``pro_plus:year`` -- with
  the optional founder prices ``LYVURE_WEB_STRIPE_FOUNDER_PRICES`` (``pro:month``
  and/or ``pro:year`` only) and their end ``LYVURE_WEB_FOUNDER_UNTIL``;
* the Phase 4c form, ``LYVURE_WEB_STRIPE_PRICE_ID`` alone: one Pro price, monthly,
  nothing else on sale -- what every deployment before Stufe 6b runs.

Nothing here reaches the network; this module imports only the standard
library and pydantic-free types, so it can be tested as pure functions.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Final, Literal, get_args

PaidPlan = Literal["pro", "pro_plus"]
Interval = Literal["month", "year"]

PAID_PLANS: Final[tuple[PaidPlan, ...]] = get_args(PaidPlan)
INTERVALS: Final[tuple[Interval, ...]] = get_args(Interval)

# The only plan a founder price may be for (a product decision: no founder price
# for Pro Plus, and none for life).
FOUNDER_PLAN: Final[PaidPlan] = "pro"

# A Price ID as Stripe writes it, bounded so a pasted value can never become a
# kilobyte of text in a log line or a form field.
_PRICE_ID: Final = re.compile(r"price_[A-Za-z0-9]{1,200}")

# The four keys of the Stufe 6b form, and the two of the founder form.
REGULAR_KEYS: Final[frozenset[tuple[PaidPlan, Interval]]] = frozenset(
    (plan, interval) for plan in PAID_PLANS for interval in INTERVALS
)
FOUNDER_KEYS: Final[frozenset[tuple[PaidPlan, Interval]]] = frozenset(
    (FOUNDER_PLAN, interval) for interval in INTERVALS
)

# Generous: the real value has four entries of about 40 characters.
MAX_PRICE_SETTING_LENGTH: Final = 2_000


class PriceConfigurationError(ValueError):
    """The price settings are malformed or contradict each other. The text never quotes a value."""


def is_price_id(value: object) -> bool:
    """Report whether `value` is a Price ID in Stripe's shape.

    Parameters
    ----------
    value
        The candidate.

    Returns
    -------
    bool
        True only for ``price_`` followed by 1 to 200 ASCII letters and digits.
    """
    return isinstance(value, str) and _PRICE_ID.fullmatch(value) is not None


def parse_price_map(
    raw: str, *, setting: str, allowed: frozenset[tuple[PaidPlan, Interval]]
) -> dict[tuple[PaidPlan, Interval], str]:
    """Parse ``plan:interval=price_…`` pairs separated by commas.

    Parameters
    ----------
    raw
        The setting's value. Blank entries (a trailing comma) are ignored.
    setting
        The variable's name, for the error message.
    allowed
        The keys this setting may carry.

    Returns
    -------
    dict[tuple[PaidPlan, Interval], str]
        Each key with its Price ID; empty for a blank value.

    Raises
    ------
    PriceConfigurationError
        For an entry without ``=``, an unknown or repeated key, a value that is
        not a Price ID, a Price ID named twice, or a value over
        `MAX_PRICE_SETTING_LENGTH`. Matching is exact: keys are lower-case
        ASCII, and a different spelling is refused rather than folded.
    """
    if len(raw) > MAX_PRICE_SETTING_LENGTH:
        raise PriceConfigurationError(f"{setting} is longer than any valid value.")
    result: dict[tuple[PaidPlan, Interval], str] = {}
    allowed_names = sorted(f"{plan}:{interval}" for plan, interval in allowed)
    for entry in (part.strip() for part in raw.split(",")):
        if not entry:
            continue
        name, separator, price_id = (piece.strip() for piece in entry.partition("="))
        plan, colon, interval = name.partition(":")
        key = (plan, interval)
        if not separator or not colon or key not in allowed:
            raise PriceConfigurationError(
                f"{setting} accepts only the keys {', '.join(allowed_names)}, each written "
                "as key=price_..., separated by commas."
            )
        if key in result:
            raise PriceConfigurationError(f"{setting} names {name} more than once.")
        if not is_price_id(price_id):
            raise PriceConfigurationError(
                f"{setting} gives {name} a value that is not a Stripe Price ID (price_...)."
            )
        if price_id in result.values():
            raise PriceConfigurationError(f"{setting} names one Price ID for two keys.")
        result[key] = price_id  # type: ignore[index]
    return result


def parse_founder_until(raw: str) -> datetime | None:
    """Parse ``LYVURE_WEB_FOUNDER_UNTIL``: an ISO 8601 instant with an explicit UTC offset.

    Parameters
    ----------
    raw
        The setting's value; blank means unset.

    Returns
    -------
    datetime or None
        The instant in UTC, or None when blank.

    Raises
    ------
    PriceConfigurationError
        For anything that is not a date and time with an offset (``Z`` or
        ``+00:00``, or any other explicit offset), or a value longer than any
        such instant. A time without an offset is refused: whether it meant
        UTC or the server's zone is exactly the ambiguity that moves the end
        of an offer by hours.
    """
    value = raw.strip()
    if not value:
        return None
    if len(value) > 40 or not value.isascii():
        raise PriceConfigurationError("FOUNDER_UNTIL is not an ISO 8601 date and time.")
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        raise PriceConfigurationError(
            "FOUNDER_UNTIL is not an ISO 8601 date and time (for example 2027-03-31T23:59:59Z)."
        ) from None
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise PriceConfigurationError(
            "FOUNDER_UNTIL needs an explicit UTC offset (for example 2027-03-31T23:59:59Z)."
        )
    return moment.astimezone(UTC)


@dataclass(frozen=True)
class PriceSlot:
    """What one configured Price ID is: a plan, an interval, and whether it is a founder price."""

    plan: PaidPlan
    interval: Interval
    founder: bool


@dataclass(frozen=True)
class PriceCatalog:
    """Every configured price, and the rules for which one a purchase uses.

    Attributes
    ----------
    regular
        The ordinary price of each offered (plan, interval).
    founder
        The founder price of each (pro, interval) that has one; empty when the
        founder price is not configured.
    founder_until
        The end of the founder window (exclusive), or None when there is none.
        Set exactly when `founder` is non-empty.
    legacy
        True for the Phase 4c form: one Pro price, monthly, nothing else.
    """

    regular: Mapping[tuple[PaidPlan, Interval], str]
    founder: Mapping[tuple[PaidPlan, Interval], str] = field(default_factory=dict)
    founder_until: datetime | None = None
    legacy: bool = False

    def __post_init__(self) -> None:
        """Refuse a catalog whose parts contradict each other."""
        if bool(self.founder) != (self.founder_until is not None):
            raise PriceConfigurationError(
                "STRIPE_FOUNDER_PRICES and FOUNDER_UNTIL must be set together or not at all."
            )
        if self.founder_until is not None and self.founder_until.tzinfo is None:
            raise PriceConfigurationError("FOUNDER_UNTIL must be timezone-aware.")
        for key in self.founder:
            if key not in FOUNDER_KEYS:
                raise PriceConfigurationError("A founder price is only for Pro.")
            if key not in self.regular:
                raise PriceConfigurationError(
                    "A founder price needs the ordinary Pro price of the same interval."
                )
        every_id = [*self.regular.values(), *self.founder.values()]
        if len(set(every_id)) != len(every_id):
            raise PriceConfigurationError("One Price ID is configured for two purposes.")
        if not all(is_price_id(price_id) for price_id in every_id):
            raise PriceConfigurationError("A configured value is not a Stripe Price ID.")

    @classmethod
    def from_legacy(cls, price_id: str) -> PriceCatalog:
        """Build the Phase 4c catalog: one Pro price, monthly.

        Parameters
        ----------
        price_id
            ``LYVURE_WEB_STRIPE_PRICE_ID``.

        Returns
        -------
        PriceCatalog
            A catalog offering exactly Pro, monthly, at that price.
        """
        return cls(regular={("pro", "month"): price_id}, legacy=True)

    def slot_of(self, price_id: str) -> PriceSlot | None:
        """Return what a Price ID is, or None for a price this deployment does not sell.

        Parameters
        ----------
        price_id
            A Price ID from a subscription item.

        Returns
        -------
        PriceSlot or None
            Its plan, interval and founder flag. A founder price is a Pro
            price: existing founder subscriptions keep their price in Stripe
            and are Pro here, inside the window or after it.
        """
        for (plan, interval), configured in self.regular.items():
            if configured == price_id:
                return PriceSlot(plan, interval, founder=False)
        for (plan, interval), configured in self.founder.items():
            if configured == price_id:
                return PriceSlot(plan, interval, founder=True)
        return None

    def all_price_ids(self) -> tuple[str, ...]:
        """Return every configured Price ID, regular first, in a fixed order.

        Returns
        -------
        tuple[str, ...]
            Each ID once.
        """
        return (
            *(self.regular[key] for key in sorted(self.regular)),
            *(self.founder[key] for key in sorted(self.founder)),
        )

    def describe(self) -> str:
        """Return the catalog for a log line: each price's plan, interval and ID.

        Returns
        -------
        str
            ``pro/month price_...; ...``, founder prices marked, the founder
            window's end when one is set. Price IDs are configuration, not
            secrets; nothing else is named.
        """
        parts = [
            f"{plan}/{interval} {self.regular[(plan, interval)]}"
            for plan, interval in sorted(self.regular)
        ]
        parts.extend(
            f"{plan}/{interval} founder {self.founder[(plan, interval)]}"
            for plan, interval in sorted(self.founder)
        )
        if self.founder_until is not None:
            parts.append(f"founder window until {self.founder_until.isoformat()}")
        return "; ".join(parts)

    def offers(self, plan: PaidPlan, interval: Interval) -> bool:
        """Report whether this deployment sells `plan` billed every `interval`.

        Parameters
        ----------
        plan, interval
            The pair asked about.

        Returns
        -------
        bool
            Whether an ordinary price is configured for it.
        """
        return (plan, interval) in self.regular

    def founder_active(self, now: datetime) -> bool:
        """Report whether a new purchase now gets the founder price.

        Parameters
        ----------
        now
            Timezone-aware current time.

        Returns
        -------
        bool
            True only while `now` is strictly before `founder_until`
            (half-open, like every window in Lyvure: the instant it names is
            already outside).

        Raises
        ------
        ValueError
            If `now` is naive.
        """
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        return self.founder_until is not None and now < self.founder_until

    def price_for_purchase(self, plan: PaidPlan, interval: Interval, now: datetime) -> str | None:
        """Return the Price ID a new subscription for `plan` and `interval` is created on.

        Parameters
        ----------
        plan, interval
            What the buyer chose, from the fixed lists.
        now
            Timezone-aware current time, deciding the founder window.

        Returns
        -------
        str or None
            The founder price while its window is open and one is configured
            for this interval of Pro; otherwise the ordinary price; None when
            this pair is not sold.
        """
        if not self.offers(plan, interval):
            return None
        if self.founder_active(now) and (plan, interval) in self.founder:
            return self.founder[(plan, interval)]
        return self.regular[(plan, interval)]

    def plan_change_price(self, plan: PaidPlan, interval: Interval) -> str | None:
        """Return the price an existing subscription is moved to on an upgrade or downgrade.

        Parameters
        ----------
        plan
            The plan moved to.
        interval
            The subscription's own interval -- a plan change never changes it.

        Returns
        -------
        str or None
            The ordinary price, never a founder price: the founder price is
            for subscriptions concluded in the window, and moving to Pro Plus
            and back does not conclude one. None when the pair is not sold.
        """
        return self.regular.get((plan, interval))


def build_catalog(
    *, prices: str, founder_prices: str, founder_until: str, legacy_price_id: str
) -> PriceCatalog:
    """Build the catalog from the four settings, refusing every contradiction.

    Parameters
    ----------
    prices
        ``LYVURE_WEB_STRIPE_PRICES`` (Stufe 6b form), possibly blank.
    founder_prices
        ``LYVURE_WEB_STRIPE_FOUNDER_PRICES``, possibly blank.
    founder_until
        ``LYVURE_WEB_FOUNDER_UNTIL``, possibly blank.
    legacy_price_id
        ``LYVURE_WEB_STRIPE_PRICE_ID`` (Phase 4c form), possibly blank.

    Returns
    -------
    PriceCatalog
        The Stufe 6b catalog when `prices` is set, else the legacy one.

    Raises
    ------
    PriceConfigurationError
        When neither form is set; when the Stufe 6b form lacks one of its four
        keys; when both forms are set and the legacy price is not the
        Stufe 6b ``pro:month`` price (the newer form wins only where the two
        agree -- a disagreement is a configuration nobody can be sure about);
        when only one of the two founder settings is set; or for any malformed
        value.

    Notes
    -----
    Founder prices beside the legacy form are refused too: the legacy form
    sells Pro monthly only, so a founder ``pro:year`` would have no ordinary
    price to belong to, and the Stufe 6b form is the place to configure a
    founder offer at all.
    """
    regular = parse_price_map(prices, setting="STRIPE_PRICES", allowed=REGULAR_KEYS)
    founder = parse_price_map(founder_prices, setting="STRIPE_FOUNDER_PRICES", allowed=FOUNDER_KEYS)
    until = parse_founder_until(founder_until)
    legacy = legacy_price_id.strip()
    if legacy and not is_price_id(legacy):
        raise PriceConfigurationError("STRIPE_PRICE_ID is not a Stripe Price ID (price_...).")
    if bool(founder) != (until is not None):
        raise PriceConfigurationError(
            "STRIPE_FOUNDER_PRICES and FOUNDER_UNTIL must be set together or not at all; "
            "leave both empty for no founder price."
        )
    if regular:
        missing = sorted(f"{plan}:{interval}" for plan, interval in REGULAR_KEYS - set(regular))
        if missing:
            raise PriceConfigurationError(
                f"STRIPE_PRICES must name all four prices; missing: {', '.join(missing)}."
            )
        if legacy and legacy != regular[("pro", "month")]:
            raise PriceConfigurationError(
                "STRIPE_PRICE_ID and STRIPE_PRICES disagree about the Pro monthly price. "
                "Remove STRIPE_PRICE_ID (STRIPE_PRICES replaces it) or make them equal."
            )
        return PriceCatalog(regular=regular, founder=founder, founder_until=until)
    if not legacy:
        raise PriceConfigurationError(
            "Set LYVURE_WEB_STRIPE_PRICES (or, for the single Pro price of Phase 4c, "
            "LYVURE_WEB_STRIPE_PRICE_ID)."
        )
    if founder:
        raise PriceConfigurationError(
            "A founder price needs LYVURE_WEB_STRIPE_PRICES; STRIPE_PRICE_ID alone sells "
            "Pro monthly only."
        )
    return PriceCatalog.from_legacy(legacy)
