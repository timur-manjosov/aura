"""The configured prices as Stripe holds them right now: checked at startup, cached, failing closed.

Amounts are never written in this repository (not in code, tests' fixtures
aside, locale files or docs). They live in Stripe, and this module reads them:

* **at startup** (`verify_at_startup`) every configured Price is read once and
  checked against the configuration (lyvure_web.stripe_prices.price_problems). A
  price that does not exist, is archived, bills another interval, is not in
  EUR or has no positive amount refuses the start -- the operator's .env is
  wrong, and the moment to say so is before anyone pays. Stripe being
  unreachable does not refuse the start (it is not a configuration error);
  the first page that needs the prices reads them then.
* **at runtime** (`current`) the prices are cached for `ttl_seconds`. A failed
  refresh keeps serving the last good read up to `max_age_seconds` old, then
  answers None -- and None means the page shows plan names without amounts and
  nothing can be bought (the checkout route asks the same question). A refresh
  that finds the configuration broken drops the cache at once.

One log line per startup names each price's plan, interval and amount --
never a key, never a customer.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, get_args

from lyvure_web.price_plans import Interval, PaidPlan, PriceCatalog
from lyvure_web.stripe_api import StripeAPIError, StripeClient, StripeRejectedError
from lyvure_web.stripe_prices import InvalidPriceError, StripePrice, price_problems

logger = logging.getLogger(__name__)

# After a failed refresh, how long before the next request may try again, so
# a Stripe outage costs one read per this interval rather than one per page.
REFRESH_RETRY_SECONDS: Final = 30.0


class PriceVerificationError(Exception):
    """The configured prices do not match what Stripe holds; the service must not start."""


@dataclass(frozen=True)
class PriceOffer:
    """One thing a guild can buy right now: a plan, an interval, its amounts."""

    plan: PaidPlan
    interval: Interval
    price_id: str
    founder: bool
    amounts: Mapping[str, int]


class _Definitive(Exception):
    """A refresh found the configuration itself wrong (not an outage)."""


class PriceBook:
    """The validated prices, cached; None whenever they cannot be vouched for.

    Parameters
    ----------
    stripe
        Reads the prices; its catalog is what is checked.
    ttl_seconds
        How long a good read is reused before the next request refreshes it.
    max_age_seconds
        How old a good read may get while refreshes fail before nothing is
        sold.
    startup_deadline_seconds
        The longest the startup check may wait for Stripe; past it the start
        goes on as for an outage.
    clock
        Monotonic seconds; injected so expiry is testable without sleeping.
    """

    def __init__(
        self,
        stripe: StripeClient,
        *,
        ttl_seconds: float,
        max_age_seconds: float,
        startup_deadline_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._stripe = stripe
        self._ttl = ttl_seconds
        self._max_age = max(max_age_seconds, ttl_seconds)
        self._startup_deadline = startup_deadline_seconds
        self._clock = clock
        self._prices: dict[str, StripePrice] | None = None
        self._fetched_at = 0.0
        self._failed_at: float | None = None
        self._lock = asyncio.Lock()

    @property
    def catalog(self) -> PriceCatalog:
        """Return the configured prices.

        Returns
        -------
        PriceCatalog
            The client's catalog.
        """
        return self._stripe.catalog

    async def _fetch_one(self, price_id: str) -> StripePrice | None:
        try:
            return await self._stripe.retrieve_price(price_id)
        except StripeRejectedError as exc:
            if exc.status_code == 404:
                return None  # named by price_problems as "Stripe has no such price"
            raise _Definitive(f"Stripe refused to read a configured price ({exc})") from exc
        except InvalidPriceError as exc:
            slot = self.catalog.slot_of(price_id)
            assert slot is not None
            raise _Definitive(f"{slot.plan}:{slot.interval}: {exc}") from exc

    async def _fetch(self) -> dict[str, StripePrice]:
        # Concurrently: at most six reads, and one slow answer should not
        # multiply the wait by the number of prices.
        ids = self.catalog.all_price_ids()
        results = await asyncio.gather(*(self._fetch_one(price_id) for price_id in ids))
        prices = {price_id: price for price_id, price in zip(ids, results, strict=True) if price}
        problems = price_problems(self.catalog, prices)
        if problems:
            raise _Definitive("; ".join(problems))
        return prices

    async def verify_at_startup(self) -> None:
        """Read and check every configured price once, before the service serves.

        Returns
        -------
        None
            Logs "Stripe billing ready" with each price's plan, interval and
            amounts on success, or a WARNING when Stripe cannot be reached
            (the start goes on; purchases wait for a successful read).

        Raises
        ------
        PriceVerificationError
            When Stripe answers and the configuration is wrong: a missing,
            archived or mis-set price, a refused key (Prices: read), an amount
            that is not positive.
        """
        try:
            async with asyncio.timeout(self._startup_deadline):
                prices = await self._fetch()
        except TimeoutError:
            logger.warning(
                "Stripe did not answer the startup price check within %.0fs; startup goes on, "
                "and nothing can be bought until a later read succeeds.",
                self._startup_deadline,
            )
            return
        except _Definitive as exc:
            raise PriceVerificationError(
                f"The configured Stripe prices are not sellable: {exc}. Check "
                "LYVURE_WEB_STRIPE_PRICES / LYVURE_WEB_STRIPE_FOUNDER_PRICES against the Stripe "
                "dashboard (DEPLOYMENT.md, Stripe test setup)."
            ) from exc
        except StripeAPIError as exc:
            logger.warning(
                "Could not read the configured Stripe prices at startup (%s); startup goes on, "
                "and nothing can be bought until a later read succeeds.",
                type(exc).__name__,
            )
            return
        self._store(prices)
        logger.info("Stripe billing ready: %s", self._describe(prices))

    def _describe(self, prices: Mapping[str, StripePrice]) -> str:
        parts = []
        for price_id in self.catalog.all_price_ids():
            slot = self.catalog.slot_of(price_id)
            price = prices[price_id]
            assert slot is not None
            amounts = ", ".join(
                f"{amount} {currency}" for currency, amount in sorted(price.shown_amounts.items())
            )
            parts.append(
                f"{slot.plan}/{slot.interval}{' founder' if slot.founder else ''} "
                f"{price_id} ({amounts} minor units)"
            )
        return "; ".join(parts)

    def _store(self, prices: dict[str, StripePrice]) -> None:
        self._prices = prices
        self._fetched_at = self._clock()
        self._failed_at = None

    async def current(self) -> Mapping[str, StripePrice] | None:
        """Return the validated prices, refreshing them when due; None when they cannot be vouched for.

        Returns
        -------
        Mapping[str, StripePrice] or None
            Every configured price by ID, or None: never read successfully,
            the last good read older than `max_age_seconds`, or a refresh
            found the configuration broken. None means nothing is sold.
        """
        now = self._clock()
        if self._prices is not None and now - self._fetched_at < self._ttl:
            return self._prices
        async with self._lock:
            now = self._clock()
            if self._prices is not None and now - self._fetched_at < self._ttl:
                return self._prices
            if self._failed_at is None or now - self._failed_at >= REFRESH_RETRY_SECONDS:
                try:
                    self._store(await self._fetch())
                    return self._prices
                except _Definitive as exc:
                    logger.error(
                        "The configured Stripe prices are no longer sellable (%s); nothing can "
                        "be bought until this is fixed in Stripe or in the configuration.",
                        type(exc).__name__,
                    )
                    self._prices = None
                    self._failed_at = now
                    return None
                except StripeAPIError as exc:
                    logger.warning("Could not refresh the Stripe prices (%s)", type(exc).__name__)
                    self._failed_at = now
            if self._prices is not None and now - self._fetched_at < self._max_age:
                return self._prices
            return None

    async def offers(
        self, *, tiers_enabled: bool, now_utc: float, owned_price_id: str | None = None
    ) -> list[PriceOffer] | None:
        """Show the prices of an available purchase or an existing payer's plan change.

        Parameters
        ----------
        tiers_enabled
            Whether the bot says three plans are in effect; without it Pro
            Plus is never offered.
        now_utc
            Unix time, deciding the founder window.
        owned_price_id
            Current item of the subscription the payer is managing.

        Returns
        -------
        list[PriceOffer] or None
            Purchase prices or the current price and available switches.
            None means the offers cannot be verified.

        Notes
        -----
        A switch preserves the billing interval and always uses the regular
        target price. A founder rate belongs only to its existing item or
        a new sale within the window.
        """
        prices = await self.current()
        if prices is None:
            return None
        moment = datetime.fromtimestamp(now_utc, tz=UTC)
        owned = self.catalog.slot_of(owned_price_id) if owned_price_id is not None else None
        if owned_price_id is not None and owned is None:
            return None
        offers: list[PriceOffer] = []
        for plan in get_args(PaidPlan):
            if plan == "pro_plus" and not tiers_enabled:
                continue
            for interval in get_args(Interval):
                if owned is None:
                    price_id = self.catalog.price_for_purchase(plan, interval, moment)
                elif interval != owned.interval:
                    continue
                elif plan == owned.plan:
                    price_id = owned_price_id
                else:
                    price_id = self.catalog.plan_change_price(plan, interval)
                if price_id is None:
                    continue
                slot = self.catalog.slot_of(price_id)
                assert slot is not None
                offers.append(
                    PriceOffer(
                        plan=plan,
                        interval=interval,
                        price_id=price_id,
                        founder=slot.founder,
                        amounts=prices[price_id].shown_amounts,
                    )
                )
        return offers
