"""Saving and restoring the process-wide logging configuration around a test.

`lyvure.logging_config.configure_logging` -- what the bot runs at startup --
sets the root logger's level, replaces its handlers and pins the levels of
the content-bearing third-party loggers. Those are process-global: a test that
calls it and does not undo every part leaves the whole rest of the run on its
configuration. That happened (Stufe 6b, Teil 0): a P7a test restored the root
logger with `configure_logging("INFO")`, which left the root at INFO for every
later test, so httpx's INFO request lines reached `caplog` in eight web tests
that count log records -- red in a full run, green alone.

The suite-wide autouse fixture in tests/conftest.py takes a snapshot before
every bot test and restores it after, so no bot test can leak its logging
configuration into a later one, whatever it calls.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass


@dataclass(frozen=True)
class LoggingState:
    """The parts of the logging configuration a test can change globally."""

    root_level: int
    root_handlers: tuple[logging.Handler, ...]
    logger_levels: dict[str, int]
    logger_propagation: dict[str, bool]
    disabled_below: int


def snapshot_logging_state() -> LoggingState:
    """Return the current root level and handlers, and every named logger's level."""
    root = logging.getLogger()
    named = {
        name: logger
        for name, logger in logging.Logger.manager.loggerDict.items()
        if isinstance(logger, logging.Logger)
    }
    return LoggingState(
        root_level=root.level,
        root_handlers=tuple(root.handlers),
        logger_levels={name: logger.level for name, logger in named.items()},
        logger_propagation={name: logger.propagate for name, logger in named.items()},
        disabled_below=logging.root.manager.disable,
    )


def _belongs_to_pytest(handler: logging.Handler) -> bool:
    return type(handler).__module__.startswith("_pytest.")


def restore_logging_state(state: LoggingState) -> None:
    """Put the logging configuration back to `state`.

    Loggers created since the snapshot are reset to NOTSET (inherit from the
    root), which is what a logger is when nothing configured it.
    """
    root = logging.getLogger()
    # pytest attaches and detaches its own capture handlers around every test
    # phase, so those are left to it: putting back a phase's handler after the
    # phase would leak it, and removing the current phase's would blind caplog.
    # Every other handler is put back exactly as it was.
    kept = [
        handler
        for handler in root.handlers
        if handler in state.root_handlers or _belongs_to_pytest(handler)
    ]
    restored = [
        handler
        for handler in state.root_handlers
        if handler not in kept and not _belongs_to_pytest(handler)
    ]
    root.handlers[:] = [*restored, *kept]
    for name, logger in logging.Logger.manager.loggerDict.items():
        if not isinstance(logger, logging.Logger):
            continue
        # Only where it differs: every setLevel clears the level cache of
        # every logger, and the suite runs this after thousands of tests.
        level = state.logger_levels.get(name, logging.NOTSET)
        if logger.level != level:
            logger.setLevel(level)
        logger.propagate = state.logger_propagation.get(name, True)
    if root.level != state.root_level:
        root.setLevel(state.root_level)
    if logging.root.manager.disable != state.disabled_below:
        logging.disable(state.disabled_below)
