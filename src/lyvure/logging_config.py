"""Centralized logging configuration for Lyvure.

One format and one level for every logger in the process, including
discord.py's own hierarchy. Called twice during startup -- once with a
bootstrap default before configuration is readable, once with the configured
LOG_LEVEL -- which is why `configure_logging` is idempotent by construction.

Imports nothing from `lyvure`; it runs before configuration exists.
"""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Final

_LOG_FORMAT: Final = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# Third-party loggers whose DEBUG output carries content: discord.py's gateway
# dumps every event (message text included), LiteLLM dumps whole prompts, and
# aiosqlite logs each statement with its parameters. P7a: they never log below
# INFO, whatever LOG_LEVEL says -- logs hold no message or fact text.
CONTENT_BEARING_LOGGERS: Final[tuple[str, ...]] = (
    "discord",
    "LiteLLM",
    "LiteLLM Router",
    "LiteLLM Proxy",
    "aiosqlite",
    "httpx",
    "httpcore",
)
_DATE_FORMAT: Final = "%Y-%m-%d %H:%M:%S"

logger = logging.getLogger(__name__)


_EVENT_WINDOW: Final = 300.0
_MAX_SITES: Final = 512
# Long numeric identifiers get a local correlation tag. No lookup map.
_NUMERIC_REFERENCE: Final = re.compile(r"\d{15,}")
_TAG_BYTES: Final = 8
_MANAGED_LOGS: Final = (
    "lyvure.operations",
    "lyvure.db.cross_guild_budget",
    "lyvure.plans.cost_brake",
    "lyvure.llm_failures",
)


class EventFilter(logging.Filter):
    """Emit first-party events without exception values, stacks or SDK payloads.

    Notes
    -----
    Apply at the handler. Child loggers bypass ancestor logger filters.
    Discord, asyncio and HTTP clients can render arbitrary inputs even at WARNING.
    """

    def __init__(self, *, monotonic: Callable[[], float] = time.monotonic) -> None:
        super().__init__()
        self._time = monotonic
        self._salt = secrets.token_bytes()
        self._lock = threading.Lock()
        self._sites: OrderedDict[tuple[str, int, int], tuple[float, int]] = OrderedDict()

    def _reference(self, match: re.Match[str]) -> str:
        value = match.group().encode("utf-8")
        return "ref-" + hashlib.blake2b(value, key=self._salt, digest_size=_TAG_BYTES).hexdigest()

    def _admit(self, record: logging.LogRecord) -> bool:
        """Bound noisy call sites without caching message text or arguments.

        Notes
        -----
        A handler filter runs outside the handler lock, including in workers.
        Incidents with a dedicated lifecycle already have their own cooldown.
        """
        if (
            record.levelno < logging.WARNING
            or record.name in _MANAGED_LOGS
            or str(record.msg).startswith("OPERATOR ALARM")
        ):
            return True
        key = (record.name, record.lineno, record.levelno)
        with self._lock:
            now = self._time()
            since, count = self._sites.pop(key, (float("-inf"), 0))
            if now - since < _EVENT_WINDOW:
                self._sites[key] = (since, count + 1)
                return False
            self._sites[key] = (now, 0)
            if len(self._sites) > _MAX_SITES:
                self._sites.popitem(last=False)
        if count:
            record.msg = f"{record.msg} (suppressed repeats: {count})"
        return True

    def filter(self, record: logging.LogRecord) -> bool:
        if not (record.name.startswith("lyvure.") or record.name == "__main__"):
            if record.levelno < logging.WARNING:
                return False
            record.name = (
                record.name.split(".", 1)[0]
                if record.name.startswith(("discord.", "asyncio.", "aiohttp."))
                else "dependency"
            )
            record.msg = "Library event"
            record.args = ()
        if record.exc_info and record.exc_info[0]:
            record.msg = f"{record.msg} ({record.exc_info[0].__name__})"
        record.exc_info = record.exc_text = record.stack_info = None
        if not self._admit(record):
            return False
        # Format once before the stream handler. Even a malformed format
        # must not reach logging's fallback dump of the original arguments.
        try:
            line = record.getMessage().replace("\r", " ").replace("\n", " ")
            record.msg = _NUMERIC_REFERENCE.sub(self._reference, line)
        except Exception:
            record.msg = "Invalid event format"
        record.args = ()
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger with a consistent format and the given level.

    Parameters
    ----------
    level
        A `logging` level name, case-insensitive (DEBUG, INFO, WARNING, ERROR,
        CRITICAL). Anything else, including an empty string, falls back to
        INFO.

    Returns
    -------
    None

    Notes
    -----
    Idempotent: safe to call more than once -- once with a bootstrap default
    before configuration is loaded, then again with the user-configured
    LOG_LEVEL -- because existing handlers are cleared rather than
    accumulated.

    Never raises on a bad level name. The fallback is logged at WARNING
    instead, so a typo in LOG_LEVEL is visible rather than silently discarded;
    refusing to start over a log level would be a worse trade than running one
    level noisier than asked.
    """
    named_level = getattr(logging, level.upper(), None) if level else None
    if isinstance(named_level, int):
        resolved_level, used_fallback = named_level, False
    else:
        resolved_level, used_fallback = logging.INFO, True

    root_logger = logging.getLogger()
    root_logger.setLevel(resolved_level)
    root_logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(EventFilter())
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root_logger.addHandler(handler)

    # discord.py logs through its own "discord" logger hierarchy; keep it at
    # the same level so gateway events are as visible/quiet as everything else
    # -- but never below INFO (see CONTENT_BEARING_LOGGERS).
    for name in CONTENT_BEARING_LOGGERS:
        # LiteLLM installs independent stream handlers ahead of the root.
        floor = logging.CRITICAL + 1 if name.startswith("LiteLLM") else logging.INFO
        logging.getLogger(name).setLevel(max(resolved_level, floor))

    if used_fallback:
        logger.warning(
            "Unknown LOG_LEVEL. Falling back to INFO. "
            "Valid values: DEBUG, INFO, WARNING, ERROR, CRITICAL.",
        )
