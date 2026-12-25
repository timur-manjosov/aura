"""The suite's logging isolation: a test that configures logging cannot leak it (Stufe 6b, Teil 0).

Eight web backend tests that count captured log records were red in a full run
and green alone, because a bot test left the root logger at INFO with its own
stdout handler. tests/logging_state.py and the autouse fixture in
tests/conftest.py restore the configuration after every bot test; these tests
pin the restore itself.
"""

from __future__ import annotations

import logging

from lyvure.logging_config import CONTENT_BEARING_LOGGERS, configure_logging
from tests.logging_state import restore_logging_state, snapshot_logging_state


def test_restoring_undoes_everything_configure_logging_changes() -> None:
    before = snapshot_logging_state()
    root = logging.getLogger()
    foreign_handlers = _foreign(root.handlers)

    configure_logging("DEBUG")
    logging.getLogger("lyvure_web.some_new_logger").setLevel(logging.ERROR)
    restore_logging_state(before)

    assert root.level == before.root_level
    assert _foreign(root.handlers) == foreign_handlers
    for name in CONTENT_BEARING_LOGGERS:
        assert logging.getLogger(name).level == before.logger_levels.get(name, logging.NOTSET)
    assert logging.getLogger("lyvure_web.some_new_logger").level == logging.NOTSET


def _foreign(handlers: list[logging.Handler]) -> list[logging.Handler]:
    return [h for h in handlers if not type(h).__module__.startswith("_pytest.")]


def test_restoring_twice_puts_back_no_handler_twice() -> None:
    root = logging.getLogger()
    foreign_before = _foreign(root.handlers)
    state = snapshot_logging_state()
    configure_logging("INFO")
    restore_logging_state(state)
    restore_logging_state(state)
    assert _foreign(root.handlers) == foreign_before


def test_the_root_level_a_web_test_sees_is_the_one_before_a_bot_test_configured_logging() -> None:
    state = snapshot_logging_state()
    configure_logging("INFO")
    assert logging.getLogger().level == logging.INFO
    restore_logging_state(state)
    assert logging.getLogger().level == state.root_level
