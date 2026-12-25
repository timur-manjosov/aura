"""Only diagnostic categories cross the web process boundary."""

from __future__ import annotations

import logging
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from lyvure_web import __main__ as process
from lyvure_web.config import WebSettings


def test_unknown_severity_does_not_reach_logging(web_settings: WebSettings) -> None:
    marker = "synthetic untrusted input"
    with pytest.raises(ValidationError) as raised:
        WebSettings(_env_file=None, **(web_settings.model_dump() | {"log_level": marker}))
    assert marker not in str(raised.value)
    assert (
        WebSettings(
            _env_file=None, **(web_settings.model_dump() | {"log_level": "debug"})
        ).log_level.upper()
        == "DEBUG"
    )


@pytest.mark.parametrize("port", ["synthetic untrusted input", "1234567", "0", "-1", "３"])
def test_invalid_listener_configuration_aborts_quietly(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, port: str
) -> None:
    monkeypatch.setenv("LYVURE_WEB_PORT", port)
    with (
        patch.object(process, "build_app"),
        patch.object(process.uvicorn, "Server") as server,
        caplog.at_level(logging.ERROR),
        pytest.raises(SystemExit) as stopped,
    ):
        process.main()
    server.assert_not_called()
    assert stopped.value.code == process.STARTUP_FAILURE_EXIT_CODE
    assert "LYVURE_WEB_PORT" in caplog.text and "synthetic untrusted input" not in caplog.text
