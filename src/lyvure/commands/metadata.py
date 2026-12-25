"""Tie Discord registration text to Lyvure's translation catalog."""

from __future__ import annotations

from discord import app_commands

from lyvure.i18n import DEFAULT_LOCALE, t


def command_text(key: str) -> app_commands.locale_str:
    """Supply English to Discord and the same key to the command translator.

    Notes
    -----
    Command identifiers stay stable across locales. Reuse help entries
    for descriptions so setup guidance and the command picker agree.
    """
    return app_commands.locale_str(t(key, DEFAULT_LOCALE), lyvure_key=key)
