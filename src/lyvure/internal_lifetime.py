"""Own live route dependencies only as long as their HTTP listener."""

from __future__ import annotations

from aiohttp import web


class ListenerState[T]:
    """Release one borrowed service after aiohttp drains the last handler.

    Notes
    -----
    A cached route can retain its application past shutdown. The application
    mapping is frozen, so release the reference inside the slot instead of
    mutating that mapping or clearing any process-wide cache. Only the bot
    closes shared resources. Each slot takes constant space and time.
    """

    __slots__ = ("value",)

    def __init__(self, app: web.Application, value: T | None) -> None:
        self.value = value
        app.on_cleanup.append(self._release)

    def require(self) -> T:
        """Return a mandatory service inside the listener's lifetime.

        Notes
        -----
        A retained route can outlive its listener. Cleanup releases the
        borrowed service even when the route object remains reachable.
        """
        if self.value is None:
            raise RuntimeError("The internal listener has stopped")
        return self.value

    async def _release(self, app: web.Application) -> None:
        self.value = None
