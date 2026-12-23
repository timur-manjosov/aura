"""Content-free operator transitions, scoped to a single bot process."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final
from weakref import WeakKeyDictionary

import aiosqlite

logger = logging.getLogger(__name__)
ALARM_INTERVAL: Final = 300.0


class Incident(StrEnum):
    """Fixed keys and actions keep account details out of messages and memory."""

    WELCOME = "Welcome queue full. Check join volume, Discord limits and channel access."
    WINDOW = "Memory cleanup delayed. Check storage locks and the local monitor."
    HISTORY = "Capture history unavailable. Check gateway limits and channel access."
    CAPTURE = "Capture reference capacity reached. Check the extraction queue and workers."
    DIAGNOSTICS = "Diagnostic capacity reached. Review retention and disk usage."
    GATEWAY = "Gateway unavailable. Check Discord connectivity and gateway intents."
    WORKERS = "A background worker stopped. Inspect service events, then restart safely."
    DISK = "Check disk space and backup retention on both storage volumes."
    STORAGE = "Storage unavailable. Check disk, writer locks and the latest verified pair."
    INTERNAL = "Internal API failed. Check bot readiness and database health."
    SHUTDOWN = "Shutdown incomplete. Verify the pair before restarting."
    FREE = "Free daily cost ceiling reached. Check the operator budget before the UTC reset."
    VARIANTS = "Optional fact enrichment at capacity. Check model response time and task counts."
    DISPATCH = "Gateway processing at capacity. Check event loop lag and upstream latency."


@dataclass
class _Window:
    last: float
    suppressed: int = 0
    open: bool = True


class Alarms:
    """One bounded reminder per incident type plus one recovery per emitted alarm.

    Notes
    -----
    A rapid flap cannot re-arm a cooldown. The history is bounded by the
    enum's cardinality and contains neither identifiers nor error objects.
    """

    def __init__(self, *, monotonic: Callable[[], float] = time.monotonic) -> None:
        self._now = monotonic
        self._seen: dict[Incident, _Window] = {}

    def failed(self, incident: Incident) -> None:
        """Notify immediately, then aggregate repeats until the next interval."""
        now = self._now()
        window = self._seen.get(incident)
        if window is not None and now - window.last < ALARM_INTERVAL:
            window.suppressed += 1
            return
        logger.error(
            "OPERATOR ALARM [%s] %s Suppressed repeats: %d",
            incident.name,
            incident.value,
            window.suppressed if window else 0,
        )
        self._seen[incident] = _Window(now)

    def healthy(self, incident: Incident) -> None:
        """Report recovery once, only after an emitted alarm."""
        window = self._seen.get(incident)
        if window is not None and window.open:
            logger.info(
                "OPERATOR [%s] recovered. Suppressed repeats: %d", incident.name, window.suppressed
            )
            window.suppressed = 0
            window.open = False


_PER_CONNECTION: Final[WeakKeyDictionary[aiosqlite.Connection, Alarms]] = WeakKeyDictionary()


def alarms_for(conn: aiosqlite.Connection) -> Alarms:
    """Keep incident windows local to the service's writer lifetime."""
    if conn not in _PER_CONNECTION:
        _PER_CONNECTION[conn] = Alarms()
    return _PER_CONNECTION[conn]


_FREE_BYTES: Final = 512 * 1024**2
_FREE_FRACTION: Final = 0.05


async def check_free_space(alarms: Alarms, paths: tuple[str, ...]) -> None:
    """Warn early on either volume. Do not remove history to reclaim space.

    Notes
    -----
    Disk exhaustion must be visible even when retention only reports.
    Probe once per monitor tick outside the event loop, independent of
    HTTP traffic. A low watermark alone does not make the writer unavailable.
    """

    def enough_space() -> bool:
        for path in dict.fromkeys(paths):
            if path == ":memory:":
                continue
            usage = shutil.disk_usage(path)
            if usage.free < max(_FREE_BYTES, usage.total * _FREE_FRACTION):
                return False
        return True

    try:
        healthy = await asyncio.to_thread(enough_space)
    except OSError:
        healthy = False
    if healthy:
        alarms.healthy(Incident.DISK)
    else:
        alarms.failed(Incident.DISK)
