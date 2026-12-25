"""Production output, independent of how libraries format errors."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from lyvure.config import ConfigurationError, load_settings
from lyvure.db.encryption import DatabaseOpenError, open_sync
from lyvure.logging_config import configure_logging

_MARK = "synthetic-private-log-marker"


def test_bot_output_uses_event_and_exception_type_only(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("DEBUG")
    try:
        raise ValueError(_MARK)
    except ValueError:
        logging.getLogger("lyvure.commands.ask").exception("Local event")
        for subsystem in (
            "LiteLLM",
            "LiteLLM Router",
            "discord.gateway",
            "aiosqlite",
            "httpx",
            "asyncio",
        ):
            logging.getLogger(subsystem).error("External details %s", _MARK, exc_info=True)
    captured = capsys.readouterr()
    assert _MARK not in captured.out + captured.err
    assert "Local event" in captured.out and "ValueError" in captured.out


def test_key_spelling_is_unambiguous(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DISCORD_TOKEN", "synthetic")
    monkeypatch.delenv("DATABASE_ENCRYPTION_KEY", raising=False)
    monkeypatch.setenv("DB_ENCRYPTION_KEY", _MARK)
    with pytest.raises(ConfigurationError, match="DATABASE_ENCRYPTION_KEY") as raised:
        load_settings()
    assert _MARK not in str(raised.value)


def test_driver_error_does_not_quote_its_input(tmp_path: Path) -> None:
    with patch("lyvure.db.encryption.sqlite3.connect") as connect:
        connect.return_value.execute.side_effect = ValueError(_MARK)
        with pytest.raises(DatabaseOpenError) as raised:
            open_sync(tmp_path / "local.db", None, must_exist=False)
        assert _MARK not in str(raised.value)


@pytest.mark.parametrize("name", ["PRIVACY_POLICY_URL", "BILLING_DASHBOARD_URL"])
def test_settings_diagnose_the_field_alone(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DISCORD_TOKEN", "synthetic")
    monkeypatch.setenv(name, _MARK)
    with pytest.raises(ConfigurationError, match=name) as error:
        load_settings()
    assert _MARK not in str(error.value)


def test_usage_fields_have_closed_diagnostic_domains(caplog: pytest.LogCaptureFixture) -> None:
    from types import SimpleNamespace

    from lyvure.llm_usage import log_llm_usage
    from tests.privacy_data import MEMBER

    response = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=_MARK)],
        usage=SimpleNamespace(prompt_tokens=MEMBER, completion_tokens=-1),
    )
    with caplog.at_level(logging.INFO, logger="lyvure.llm_usage"):
        log_llm_usage(response, purpose="synthesis", model="test/small")
    assert caplog.records[-1].getMessage().endswith("usage=missing finish_reason=other")


def test_failure_diagnostics_need_no_source_file_lookup() -> None:
    from lyvure.llm_failures import CallFailureKind, describe_call_failure
    from tests.privacy_data import MEMBER

    try:
        raise OSError(_MARK)
    except OSError as exc:
        exc.status_code = MEMBER
        with patch("traceback.extract_tb", side_effect=AssertionError):
            event = describe_call_failure(exc, CallFailureKind.TRANSPORT)
    assert "test_privacy_logs.py:" in event
    assert _MARK not in event and str(MEMBER) not in event


def test_operational_references_are_local_to_each_output_sink() -> None:
    from lyvure.logging_config import EventFilter

    first, second = EventFilter(), EventFilter()
    reference = 111_222_333_444_555_666

    def render(events: EventFilter, pattern: str, arg: object) -> str:
        record = logging.LogRecord("lyvure.main", logging.INFO, __file__, 1, pattern, (arg,), None)
        assert events.filter(record)
        return record.getMessage()

    text = render(first, "Group %s", reference)
    assert str(reference) not in text and "Group" in text
    assert text == render(first, "Group %s", str(reference))
    assert text != render(second, "Group %s", str(reference))
    assert render(first, "Count %d", 500) == "Count 500"
    assert "private" not in render(first, "Count %d", "private")
