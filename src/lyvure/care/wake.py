"""Let "a fact became active" wake the care sweeper early (Stufe 6h).

A module of its own, importing nothing from Lyvure, so that the fact service
can wake the sweeper without importing the scan (and through it the model
call) -- the same reason `lyvure.facts_service` hands variant generation to a
background task instead of running it inline.
"""

from __future__ import annotations

import asyncio
from typing import Final

# After a wake, the sweeper waits this long so that a moderator confirming
# several candidates in a row causes one scan, not one per click.
WAKE_DEBOUNCE_SECONDS: Final = 30.0


class CareScanWaker:
    """A process-wide wake-up for the care sweeper.

    Notes
    -----
    One event: setting it twice before the sweeper wakes is one wake, which
    is the debounce. No waker registered (tests, scripts) is fine -- the
    sweeper's interval still finds the change.
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()

    def wake(self) -> None:
        """Ask for a sweep soon."""
        self._event.set()

    async def wait(self, timeout: float) -> None:  # noqa: ASYNC109 -- a bound, not a deadline
        """Wait until woken or `timeout` seconds pass, then clear the wake.

        Parameters
        ----------
        timeout
            The longest wait, in seconds.

        Returns
        -------
        None
        """
        try:
            await asyncio.wait_for(self._event.wait(), timeout=timeout)
        except TimeoutError:
            self._event.clear()
            return
        await asyncio.sleep(min(WAKE_DEBOUNCE_SECONDS, timeout))
        self._event.clear()


_registered: CareScanWaker | None = None


def register_waker(waker: CareScanWaker | None) -> None:
    """Install (or, with None, remove) the waker `wake_care_scan` uses.

    Parameters
    ----------
    waker
        The running sweeper's waker.

    Returns
    -------
    None
    """
    global _registered
    _registered = waker


def wake_care_scan() -> None:
    """Wake the care sweeper, if one is running; never raises.

    Returns
    -------
    None
    """
    waker = _registered
    if waker is not None:
        waker.wake()
