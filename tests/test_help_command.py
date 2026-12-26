"""Tests for lyvure.commands.help: /lyvure-help and its command list.

The structural half compares `HELP_ENTRIES` with the commands the bot really
registers -- once with every optional command registered by hand, once through
`setup_hook` itself -- so the overview cannot go stale.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import ExitStack
from itertools import product
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from lyvure import commands as command_modules
from lyvure.commands.help import (
    HELP_ENTRIES,
    Audience,
    build_help_text,
    help_command,
    is_registered,
    visible_entries,
)
from lyvure.config import Settings
from lyvure.i18n import SUPPORTED_LOCALES, get_translator, t
from lyvure.main import create_client

_OPERATOR_PREFIX = "lyvure-operator"
_EMBED_LIMIT = 4096
DASHBOARD = "https://dashboard.example/lyvure"


def _settings(**flags: bool) -> Settings:
    base = Settings(_env_file=None, discord_token="fake-token")  # type: ignore[call-arg]
    # The P7a switches need companion settings to validate; the help only
    # reads the switches, so they are set directly.
    return base.model_copy(update=flags)


ALL_ON = {"privacy_info_enabled": True, "data_deletion_enabled": True, "data_export_enabled": True}


def _every_command_name() -> set[str]:
    client = create_client(get_translator(), _settings())
    tree = client.tree
    for name in dir(command_modules):
        if name.startswith("register_") and name != "register_data_admin_commands":
            getattr(command_modules, name)(tree)
    command_modules.register_data_admin_commands(tree, deletion=True, export=True)
    names = {command.name for command in tree.get_commands()}
    names |= {command.name for command in tree.get_commands(type=discord.AppCommandType.message)}
    return names


@pytest.fixture(autouse=True)
def _startup_isolated() -> Iterator[None]:
    with (
        patch("lyvure.db.bootstrap.verify_data_obligations_schema", AsyncMock(return_value=[])),
        patch("lyvure.main.DeletionLedger.open", AsyncMock(return_value=MagicMock())),
        patch("lyvure.main.reapply_ledger", AsyncMock()),
        patch("lyvure.main.prepare_for_service", AsyncMock()),
        patch("lyvure.main.run_purge_sweeper", AsyncMock()),
        patch("lyvure.main.run_author_lookup", AsyncMock()),
    ):
        yield


async def _registered_by_setup_hook(settings: Settings) -> set[str]:
    # create_client, not LyvureClient: /ping is registered there, the rest in setup_hook.
    client = create_client(get_translator(), settings)
    client.db = MagicMock()
    with ExitStack() as stack:
        for target, value in (
            ("lyvure.main.connect_database", AsyncMock(return_value=client.db)),
            ("lyvure.main.load_subscription_records", AsyncMock(return_value=[])),
            ("lyvure.db.bootstrap.init_schema", AsyncMock()),
            ("lyvure.db.bootstrap.verify_signal_schema", AsyncMock()),
            ("lyvure.db.bootstrap.verify_pending_facts_schema", AsyncMock()),
            ("lyvure.db.bootstrap.verify_subscriptions_schema", AsyncMock()),
            ("lyvure.main.asyncio.to_thread", AsyncMock(return_value=MagicMock())),
            ("lyvure.main.QuestionDetector.create", AsyncMock()),
            ("lyvure.main.create_fact_worthiness_detector", AsyncMock()),
            ("lyvure.main.run_extraction_sweeper", AsyncMock()),
            ("lyvure.main.run_digest_scheduler", AsyncMock()),
            ("lyvure.main.run_backfill_worker", AsyncMock()),
        ):
            stack.enter_context(patch(target, value))
        stack.enter_context(patch.object(client.tree, "sync", AsyncMock()))
        await client.setup_hook()
    for task in (
        client.extraction_sweeper,
        client.digest_scheduler,
        client.backfill_worker,
        client.purge_sweeper,
        client.author_lookup,
    ):
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    names = {command.name for command in client.tree.get_commands()}
    names |= {
        command.name for command in client.tree.get_commands(type=discord.AppCommandType.message)
    }
    operators = {"lyvure-operator-budget", "lyvure-operator-preview"}
    if settings.data_deletion_enabled:
        operators.add("lyvure-operator-privacy")
    assert {name for name in names if name.startswith(_OPERATOR_PREFIX)} == operators
    return names - operators


class TestTheListCannotGoStale:
    def test_every_registered_command_is_in_the_help_and_nothing_else(self) -> None:
        names = _every_command_name()
        slash = names - {"ping", "Add as Lyvure Fact"}
        assert len(slash) == 22
        assert all(name.startswith("lyvure-") and len(name) <= 32 for name in slash)
        registered = {n for n in names if not n.startswith(_OPERATOR_PREFIX)}
        listed = {entry.name for entry in HELP_ENTRIES}
        assert registered == listed, (
            f"missing from /lyvure-help: {sorted(registered - listed)}; "
            f"named but not registered: {sorted(listed - registered)}"
        )

    def test_operator_commands_are_never_listed(self) -> None:
        assert not [e for e in HELP_ENTRIES if e.name.startswith(_OPERATOR_PREFIX)]

    @pytest.mark.parametrize(
        "flags",
        [dict(zip(ALL_ON, switches, strict=True)) for switches in product((False, True), repeat=3)],
    )
    async def test_the_registration_rules_match_setup_hook(self, flags: dict[str, bool]) -> None:
        settings = _settings(**flags)
        registered = await _registered_by_setup_hook(settings)
        expected = {e.name for e in HELP_ENTRIES if is_registered(e, settings)}
        assert registered == expected

    def test_entry_names_are_unique(self) -> None:
        names = [entry.name for entry in HELP_ENTRIES]
        assert len(names) == len(set(names))


class TestVisibility:
    def test_a_member_sees_only_the_commands_for_everyone(self) -> None:
        entries = visible_entries(_settings(**ALL_ON), can_manage=False)
        assert {e.audience for e in entries} == {Audience.EVERYONE}

    def test_a_moderator_sees_every_registered_command(self) -> None:
        settings = _settings()
        entries = visible_entries(settings, can_manage=True)
        assert {e.name for e in entries} == {
            e.name for e in HELP_ENTRIES if is_registered(e, settings)
        }

    def test_switched_off_commands_are_not_shown(self) -> None:
        names = {e.name for e in visible_entries(_settings(), can_manage=True)}
        assert not names & {
            "lyvure-privacy",
            "lyvure-forget",
            "lyvure-export",
            "lyvure-delete-server-data",
        }
        names = {e.name for e in visible_entries(_settings(**ALL_ON), can_manage=True)}
        assert {
            "lyvure-privacy",
            "lyvure-forget",
            "lyvure-export",
            "lyvure-delete-server-data",
        } <= names


class TestText:
    @pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
    @pytest.mark.parametrize("can_manage", [True, False])
    def test_fits_an_embed_and_names_setup(self, locale: str, can_manage: bool) -> None:
        text = build_help_text(
            _settings(**ALL_ON), locale=locale, can_manage=can_manage, dashboard_url=DASHBOARD
        )
        assert len(text) <= _EMBED_LIMIT
        assert "/lyvure-setup" in text
        assert DASHBOARD in text
        assert "[" not in text  # no missing translation key

    def test_a_member_is_not_shown_moderator_commands(self) -> None:
        text = build_help_text(_settings(), locale="en-US", can_manage=False, dashboard_url=None)
        assert "/lyvure-config" not in text
        assert "/lyvure-pending" not in text
        assert t("help_setup_member", "en-US") in text

    def test_no_dashboard_line_without_a_url(self) -> None:
        text = build_help_text(_settings(), locale="en-US", can_manage=True, dashboard_url=None)
        assert t("plan_manage_link", "en-US", url="").strip(": ") not in text

    def test_an_unsupported_or_hostile_locale_falls_back_to_english(self) -> None:
        for locale in ("xx-YY", "", "../../etc/passwd", "de‮"):
            text = build_help_text(_settings(), locale=locale, can_manage=True, dashboard_url=None)
            assert text.startswith(t("help_intro", "en-US"))


class TestCommand:
    def test_is_open_to_everyone_in_a_server(self) -> None:
        assert help_command.name == "lyvure-help"
        assert help_command.guild_only is True
        assert help_command.checks == []

    @pytest.mark.parametrize("manage", [True, False])
    async def test_replies_privately_without_mentions(self, manage: bool) -> None:
        interaction = MagicMock(spec=discord.Interaction)
        interaction.locale = "de"
        interaction.permissions = discord.Permissions(manage_guild=manage)
        interaction.client = MagicMock()
        interaction.client.settings = _settings()
        interaction.response = MagicMock()
        interaction.response.send_message = AsyncMock()
        await help_command.callback(interaction)  # type: ignore[call-arg, arg-type]  # pyright: ignore
        kwargs = interaction.response.send_message.call_args.kwargs
        assert kwargs["ephemeral"] is True
        assert kwargs["allowed_mentions"].to_dict() == discord.AllowedMentions.none().to_dict()
        assert kwargs["embed"].title == t("help_title", "de")
        assert ("/lyvure-config" in kwargs["embed"].description) is manage


async def test_setup_and_plan_descriptions_match_the_help_in_every_locale() -> None:
    """Check Discord's actual outgoing registration data without syncing it."""
    from lyvure.main import _CommandTranslator

    client = create_client(get_translator(), _settings())
    translator = _CommandTranslator()
    for register in (
        command_modules.register_health_command,
        command_modules.register_help_command,
        command_modules.register_setup_command,
        command_modules.register_proactive_commands,
        command_modules.register_plan_command,
    ):
        register(client.tree)
    for name in (
        "lyvure-health",
        "lyvure-help",
        "lyvure-setup",
        "lyvure-debug-signals",
        "lyvure-plan",
    ):
        command = client.tree.get_command(name)
        assert isinstance(command, discord.app_commands.Command)
        payload = await command.get_translated_payload(client.tree, translator)
        key = "help_cmd_" + name.replace("-", "_")
        assert payload["description"] == t(key, "en-US")
        for locale in SUPPORTED_LOCALES:
            description = payload["description_localizations"][locale]
            assert description == t(key, locale) and 0 < len(description) <= 100
            for option in payload["options"]:
                assert 0 < len(option["description_localizations"][locale]) <= 100
        assert payload["description_localizations"]["en-GB"] == t(key, "en-US")


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
async def test_every_registered_description_and_choice_is_localized(locale: str) -> None:
    """Check Discord's final wire payloads, including nested groups and option labels.

    Notes
    -----
    Discord caps descriptions and choices at 100 characters and message
    command names at 32. Slash identifiers stay constant for documentation.
    """
    from lyvure.main import _CommandTranslator

    client = create_client(get_translator(), _settings())
    tree = client.tree
    for name in dir(command_modules):
        if name.startswith("register_") and name != "register_data_admin_commands":
            getattr(command_modules, name)(tree)
    command_modules.register_data_admin_commands(tree, deletion=True, export=True)
    translator = _CommandTranslator()
    missing: list[str] = []
    for command in tree.get_commands(type=discord.AppCommandType.chat_input):
        stack = [await command.get_translated_payload(tree, translator)]
        while stack:
            item = stack.pop()
            description = item.get("description_localizations", {}).get(locale, "")
            if not 0 < len(description) <= 100:
                missing.append(f"{command.name}/{item['name']}")
            for choice in item.get("choices", []):
                label = choice.get("name_localizations", {}).get(locale, "")
                if not 0 < len(label) <= 100:
                    missing.append(f"{command.name}/{item['name']}/{choice['value']}")
            stack.extend(item.get("options", []))
    assert not missing

    (menu,) = tree.get_commands(type=discord.AppCommandType.message)
    actual = await menu.get_translated_payload(tree, translator)
    title = actual["name_localizations"][locale]
    assert actual["name"] == "Add as Lyvure Fact"
    assert title == t("fact_add_modal_title", locale)
    assert 0 < len(title) <= 32
    assert title in build_help_text(_settings(), locale=locale, can_manage=True, dashboard_url=None)
    assert title in t("health_no_facts", locale)
    assert title in t("setup_try_manual", locale)
