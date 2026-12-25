"""Bounded internal readiness and Stripe reconciliation transitions."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Final

from lyvure_web.bot_billing import BotBillingClient, BotBillingError

logger = logging.getLogger(__name__)
_ALERT_INTERVAL: Final = 300.0
_READY_TTL: Final = 1.0
_READY_DEADLINE: Final = 2.0


class _Signal:
    """One outage record per dependency. No requests, IDs or exceptions retained."""

    def __init__(self, action: str) -> None:
        self.action = action
        self.last = float("-inf")
        self.suppressed = 0
        self.open = False

    def observe(self, ok: bool, now: float) -> None:
        if ok:
            if self.open:
                logger.info(
                    "OPERATOR recovered. %s Suppressed repeats: %d", self.action, self.suppressed
                )
                self.suppressed = 0
                self.open = False
            return
        if now - self.last < _ALERT_INTERVAL:
            self.suppressed += 1
            return
        logger.error("OPERATOR ALARM. %s Suppressed repeats: %d", self.action, self.suppressed)
        self.last = now
        self.open = True
        self.suppressed = 0


class WebHealth:
    """Sample the private bot only on request. Never call Discord or Stripe here.

    Notes
    -----
    A live process may be unable to serve requests. Readiness includes
    the most recent reconciliation outcome, updated without polling Stripe.
    A burst of monitor requests costs one time-bounded internal call.
    """

    def __init__(self) -> None:
        self.monotonic: Callable[[], float] = time.monotonic
        self.ttl = _READY_TTL
        self.deadline = _READY_DEADLINE
        self._lock = asyncio.Lock()
        self._expires = float("-inf")
        self._bot_ok = False
        self._sync_ok = True
        self._maintenance_ok = True
        self._running = True
        self._workers: tuple[asyncio.Task[None], ...] = ()
        self._jobs = _Signal(
            "A service task stopped. Check cleanup and reconciliation, then restart safely."
        )
        self._maintenance = _Signal(
            "Web memory cleanup failed. Check service health and memory usage."
        )
        self._bot = _Signal("Check bot readiness and the private API connection.")
        self._sync = _Signal(
            "Check Stripe reconciliation, restricted permissions and bot connectivity."
        )

    def supervise(self, *workers: asyncio.Task[None]) -> None:
        """Track long-running jobs only. Startup key validation is a one-off."""
        self._workers = workers
        for worker in workers:
            worker.add_done_callback(self._stopped)

    def _stopped(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            task.exception()
        self._active()

    def stopping(self) -> None:
        """Expected shutdown is unavailable but never a worker incident."""
        # A task may have finished before its done callback gets scheduled.
        self._active()
        self._running = False
        self._workers = ()

    def maintained(self, ok: bool) -> None:
        """Report cleanup recovery separately from a permanently stopped job."""
        self._maintenance_ok = ok
        self._maintenance.observe(ok, self.monotonic())

    def _active(self) -> bool:
        if not self._running:
            return False
        if any(job.done() for job in self._workers):
            self._jobs.observe(False, self.monotonic())
            return False
        return self._maintenance_ok

    def reconciled(self, ok: bool) -> None:
        """Register a whole sync pass. Even one failed subscription needs attention."""
        self._sync_ok = ok
        self._sync.observe(ok, self.monotonic())

    async def ready(self, bot: BotBillingClient) -> bool:
        """Use a short shared cache, including on failure."""
        async with self._lock:
            if not self._active():
                return False
            if self.monotonic() >= self._expires:
                try:
                    async with asyncio.timeout(self.deadline):
                        self._bot_ok = await bot.ready()
                except (BotBillingError, TimeoutError):
                    self._bot_ok = False
                self._expires = self.monotonic() + self.ttl
                self._bot.observe(self._bot_ok, self.monotonic())
            return self._bot_ok and self._sync_ok and self._active()
