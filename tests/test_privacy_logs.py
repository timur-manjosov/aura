"""Production output, independent of how libraries format errors."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from aura.config import ConfigurationError, load_settings
from aura.db.encryption import DatabaseOpenError, open_sync
from aura.logging_config import configure_logging

_MARK = "synthetic-private-log-marker"


def test_bot_output_uses_event_and_exception_type_only(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("DEBUG")
    try:
        raise ValueError(_MARK)
    except ValueError:
        logging.getLogger("aura.commands.ask").exception("Local event")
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
    with patch("aura.db.encryption.sqlite3.connect") as connect:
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
