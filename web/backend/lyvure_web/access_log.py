"""One content-free output boundary for the web service and its HTTP server."""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Final

UVICORN_ACCESS_LOGGER: Final = "uvicorn.access"
_PUBLIC_ROUTES: Final = frozenset(
    {"/api/health", "/api/auth/callback", "/api/auth/login", "/api/auth/logout"}
)
_METHODS: Final = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"})
_VERSIONS: Final = frozenset({"1.0", "1.1", "2", "3"})


class QueryStringRedactingFilter(logging.Filter):
    """Retain only a verb, known route family, protocol and HTTP status.

    Notes
    -----
    Unknown paths, addresses and query strings are all client input. Unknown
    server log formats are omitted instead of interpolating their arguments.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not isinstance(record.args, tuple) or len(record.args) != 5:
            return False
        _, verb, path, version, status = record.args
        route = path.partition("?")[0] if isinstance(path, str) else ""
        record.msg = '"%s %s HTTP/%s" %d'
        record.args = (
            verb if isinstance(verb, str) and verb in _METHODS else "OTHER",
            route if route in _PUBLIC_ROUTES else "/other",
            version if isinstance(version, str) and version in _VERSIONS else "?",
            status if type(status) is int and 100 <= status < 600 else 0,
        )
        return True


def install_access_log_redaction() -> None:
    """Apply once even when a test process constructs multiple servers."""
    access_logger = logging.getLogger(UVICORN_ACCESS_LOGGER)
    if not any(
        isinstance(existing, QueryStringRedactingFilter) for existing in access_logger.filters
    ):
        access_logger.addFilter(QueryStringRedactingFilter())


_EVENT_WINDOW: Final = 300.0
_MAX_SITES: Final = 512
# Long numeric identifiers get a local correlation tag. No lookup map.
_NUMERIC_REFERENCE: Final = re.compile(r"\d{15,}")
_TAG_BYTES: Final = 8
_MANAGED_LOGS: Final = ("lyvure_web.health",)


class ServiceEvents(logging.Filter):
    """Strip exception details and third-party payloads before stream formatting."""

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
        if not (record.name.startswith("lyvure_web.") or record.name == UVICORN_ACCESS_LOGGER):
            if record.levelno < logging.WARNING:
                return False
            record.msg = "Library event"
            record.args = ()
            record.name = "dependency"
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


def configure_web_logging() -> None:
    """Serve only structured application and filtered access events."""
    install_access_log_redaction()
    handler = logging.StreamHandler()
    handler.addFilter(ServiceEvents())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s | %(message)s",
        handlers=[handler],
        force=True,
    )
