"""Tests for lyvure.commands.welcome and its wiring into on_guild_join and setup_hook.

Stand-ins for the server, its channels and Discord's errors; the departure
table is a real in-memory database. No live gateway connection.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest

from lyvure.commands import welcome as welcome_module
from lyvure.commands.welcome import (
    WELCOME_SETUP_CUSTOM_ID,
    WELCOMED_GUILDS_CAPACITY,
    WelcomedGuilds,
    WelcomeSetupView,
    choose_welcome_channel,
    post_welcome,
    welcome_locale,
)
from lyvure.config import Settings
from lyvure.db.guild_departures import mark_departed
from lyvure.db.repository import init_schema
from lyvure.i18n import SUPPORTED_LOCALES, t
from lyvure.main import LyvureClient, build_intents

GUILD = 900000000000000001
BOT_USER = 777
POST = discord.Permissions(view_channel=True, send_messages=True)


def _channel(channel_id: int, position: int, permissions: discord.Permissions) -> MagicMock:
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.position = position
    channel.permissions_for = MagicMock(return_value=permissions)
    channel.send = AsyncMock()
    return channel


def _guild(
    *,
    system: MagicMock | None = None,
    channels: list[MagicMock] | None = None,
    locale: Any = "de",
    guild_id: int = GUILD,
) -> MagicMock:
    guild = MagicMock(spec=discord.Guild)
    guild.id = guild_id
    guild.me = MagicMock()
    guild.system_channel = system
    guild.text_channels = channels or []
    guild.preferred_locale = locale
    guild.name = "@everyone **x** <@&1> " + "‮" * 50
    return guild


class TestWelcomedGuilds:
    def test_claims_each_server_once(self) -> None:
        welcomed = WelcomedGuilds()
        assert welcomed.claim(1)
        assert not welcomed.claim(1)
        assert welcomed.claim(2)

    def test_is_bounded_and_forgets_the_oldest(self) -> None:
        welcomed = WelcomedGuilds(capacity=3)
        for guild_id in range(10):
            welcomed.claim(guild_id)
        assert len(welcomed) == 3
        assert welcomed.claim(0)  # forgotten, so new again
        assert not welcomed.claim(9)

    def test_the_default_capacity_holds_memory_bounded(self) -> None:
        welcomed = WelcomedGuilds()
        for guild_id in range(WELCOMED_GUILDS_CAPACITY * 3):
            welcomed.claim(guild_id)
        assert len(welcomed) == WELCOMED_GUILDS_CAPACITY


class TestChannelChoice:
    def test_the_system_channel_comes_first(self) -> None:
        system = _channel(1, 5, POST)
        guild = _guild(system=system, channels=[_channel(2, 0, POST), system])
        assert choose_welcome_channel(guild) is system

    def test_falls_back_to_the_first_channel_lyvure_may_post_in(self) -> None:
        mute = discord.Permissions(view_channel=True, send_messages=False)
        system = _channel(1, 0, mute)
        hidden = _channel(2, 1, discord.Permissions(send_messages=True))
        third = _channel(4, 3, POST)
        second = _channel(3, 2, POST)
        guild = _guild(system=system, channels=[third, hidden, second, system])
        assert choose_welcome_channel(guild) is second

    def test_none_when_lyvure_may_post_nowhere(self) -> None:
        guild = _guild(channels=[_channel(2, 0, discord.Permissions.none())])
        assert choose_welcome_channel(guild) is None

    def test_a_permission_read_that_raises_skips_the_channel(self) -> None:
        broken = _channel(2, 0, POST)
        broken.permissions_for = MagicMock(side_effect=RuntimeError)
        good = _channel(3, 1, POST)
        assert choose_welcome_channel(_guild(channels=[broken, good])) is good

    def test_no_member_object_means_no_channel(self) -> None:
        guild = _guild(system=_channel(1, 0, POST), channels=[_channel(2, 0, POST)])
        guild.me = None
        assert choose_welcome_channel(guild) is None


class TestLocale:
    @pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
    def test_the_servers_language_is_used(self, locale: str) -> None:
        assert welcome_locale(_guild(locale=locale)) == locale

    def test_discords_locale_enum_is_understood(self) -> None:
        assert welcome_locale(_guild(locale=discord.Locale.german)) == "de"

    @pytest.mark.parametrize("value", [None, ""])
    def test_no_language_means_english(self, value: Any) -> None:
        assert welcome_locale(_guild(locale=value)) == "en-US"

    @pytest.mark.parametrize("value", ["xx-YY", "../../etc", "de‮", "x" * 5000])
    def test_an_unknown_language_still_gives_the_english_text(self, value: str) -> None:
        assert t("welcome_join_text", welcome_locale(_guild(locale=value))) == t(
            "welcome_join_text", "en-US"
        )


class TestPost:
    async def test_posts_once_without_mentions_with_the_button(self) -> None:
        channel = _channel(1, 0, POST)
        guild = _guild(system=channel)
        assert await post_welcome(guild, WelcomedGuilds())
        channel.send.assert_awaited_once()
        args, kwargs = channel.send.call_args
        assert args[0] == t("welcome_join_text", "de")
        assert kwargs["allowed_mentions"].to_dict() == discord.AllowedMentions.none().to_dict()
        view = kwargs["view"]
        assert isinstance(view, WelcomeSetupView)
        assert view.children[0].custom_id == WELCOME_SETUP_CUSTOM_ID  # type: ignore[attr-defined]
        assert view.children[0].label == t("welcome_setup_button", "de")  # type: ignore[attr-defined]

    async def test_a_repeated_join_event_posts_once(self) -> None:
        channel = _channel(1, 0, POST)
        guild = _guild(system=channel)
        welcomed = WelcomedGuilds()
        results = await asyncio.gather(*(post_welcome(guild, welcomed) for _ in range(5)))
        assert results.count(True) == 1
        channel.send.assert_awaited_once()

    @pytest.mark.parametrize(
        "error",
        [
            discord.Forbidden(MagicMock(status=403), "Missing Access"),
            discord.NotFound(MagicMock(status=404), "Unknown Channel"),
            discord.HTTPException(MagicMock(status=500), "boom"),
            RuntimeError("unexpected"),
        ],
    )
    async def test_a_failed_post_is_logged_without_content_and_never_raises(
        self, error: Exception, caplog: pytest.LogCaptureFixture
    ) -> None:
        channel = _channel(1, 0, POST)
        channel.send = AsyncMock(side_effect=error)
        guild = _guild(system=channel)
        with caplog.at_level(logging.INFO):
            assert not await post_welcome(guild, WelcomedGuilds())
        assert type(error).__name__ in caplog.text
        assert "@everyone" not in caplog.text and str(GUILD) not in caplog.text

    async def test_no_channel_is_a_log_line_not_an_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            assert not await post_welcome(_guild(), WelcomedGuilds())
        assert caplog.records

    @pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
    def test_the_texts_fit_discords_limits(self, locale: str) -> None:
        assert len(t("welcome_join_text", locale)) <= 2000
        assert 0 < len(t("welcome_setup_button", locale)) <= 80
        for key in ("welcome_server_only", "welcome_wrong_server"):
            assert len(t(key, locale)) <= 2000


# --- the button ----------------------------------------------------------------------------


def _click(
    *,
    guild_id: int | None = GUILD,
    manage_guild: bool = True,
    author_id: int = BOT_USER,
    message_guild_id: int | None = GUILD,
    has_message: bool = True,
) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.locale = "en-US"
    interaction.guild_id = guild_id
    interaction.permissions = discord.Permissions(manage_guild=manage_guild)
    interaction.client = MagicMock()
    interaction.client.user = MagicMock(id=BOT_USER)
    if has_message:
        message = MagicMock(spec=discord.Message)
        message.author = MagicMock(id=author_id)
        message.guild = None if message_guild_id is None else MagicMock(id=message_guild_id)
        interaction.message = message
    else:
        interaction.message = None
    interaction.response = MagicMock()
    interaction.response.is_done = MagicMock(return_value=False)
    interaction.response.send_message = AsyncMock()
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock()
    return interaction


async def _press(view: WelcomeSetupView, interaction: MagicMock) -> None:
    item = view.children[0]
    try:
        if await view.interaction_check(interaction):
            await item.callback(interaction)
    except Exception as error:
        await view.on_error(interaction, error, item)


class TestButton:
    def test_is_persistent(self) -> None:
        view = WelcomeSetupView()
        assert view.timeout is None
        assert view.is_persistent()

    async def test_an_admin_opens_the_assistant(self) -> None:
        opener = AsyncMock()
        interaction = _click()
        with patch.object(welcome_module, "open_setup_wizard", opener):
            await _press(WelcomeSetupView(), interaction)
        opener.assert_awaited_once_with(interaction)

    @pytest.mark.parametrize(
        ("kwargs", "key"),
        [
            ({"manage_guild": False}, "config_permission_error"),
            ({"guild_id": None}, "welcome_server_only"),
            ({"author_id": 1}, "welcome_wrong_server"),
            ({"message_guild_id": GUILD + 1}, "welcome_wrong_server"),
            ({"has_message": False}, "welcome_wrong_server"),
        ],
    )
    async def test_everyone_else_gets_a_private_refusal(
        self, kwargs: dict[str, Any], key: str
    ) -> None:
        opener = AsyncMock()
        interaction = _click(**kwargs)
        with patch.object(welcome_module, "open_setup_wizard", opener):
            await _press(WelcomeSetupView(), interaction)
        opener.assert_not_awaited()
        args, sent = interaction.response.send_message.call_args
        assert args[0] == t(key, "en-US")
        assert sent["ephemeral"] is True

    async def test_a_failure_while_opening_is_answered_privately(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        interaction = _click()
        with (
            patch.object(
                welcome_module, "open_setup_wizard", AsyncMock(side_effect=RuntimeError("db text"))
            ),
            caplog.at_level(logging.ERROR),
        ):
            await _press(WelcomeSetupView(), interaction)
        assert interaction.response.send_message.call_args.args[0] == t("setup_error", "en-US")
        assert "db text" not in caplog.text

    async def test_a_refusal_that_discord_rejects_does_not_raise(self) -> None:
        interaction = _click(manage_guild=False)
        interaction.response.send_message = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "Unknown interaction")
        )
        await _press(WelcomeSetupView(), interaction)


# --- wiring ------------------------------------------------------------------------------------


def _settings() -> Settings:
    return Settings(_env_file=None, discord_token="fake-token")  # type: ignore[call-arg]


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


class TestOnGuildJoin:
    async def test_a_first_join_posts_the_welcome(self, conn: aiosqlite.Connection) -> None:
        client = LyvureClient(intents=build_intents(), settings=_settings())
        client.db = conn
        channel = _channel(1, 0, POST)
        await client.on_guild_join(_guild(system=channel))
        channel.send.assert_awaited_once()

    async def test_a_return_within_the_period_posts_nothing(
        self, conn: aiosqlite.Connection
    ) -> None:
        await mark_departed(conn, guild_id=GUILD, now=datetime.now(UTC), grace_days=30)
        client = LyvureClient(intents=build_intents(), settings=_settings())
        client.db = conn
        channel = _channel(1, 0, POST)
        await client.on_guild_join(_guild(system=channel))
        channel.send.assert_not_awaited()

    async def test_a_failed_departure_check_posts_nothing(self) -> None:
        client = LyvureClient(intents=build_intents(), settings=_settings())
        client.db = MagicMock()
        channel = _channel(1, 0, POST)
        with patch("lyvure.main.clear_departure", AsyncMock(side_effect=RuntimeError)):
            await client.on_guild_join(_guild(system=channel))
        channel.send.assert_not_awaited()

    async def test_before_startup_nothing_happens(self) -> None:
        client = LyvureClient(intents=build_intents(), settings=_settings())
        channel = _channel(1, 0, POST)
        await client.on_guild_join(_guild(system=channel))
        channel.send.assert_not_awaited()

    async def test_the_same_join_event_twice_posts_once(self, conn: aiosqlite.Connection) -> None:
        client = LyvureClient(intents=build_intents(), settings=_settings())
        client.db = conn
        channel = _channel(1, 0, POST)
        guild = _guild(system=channel)
        await asyncio.gather(client.on_guild_join(guild), client.on_guild_join(guild))
        channel.send.assert_awaited_once()

    async def test_a_failing_post_never_breaks_the_join(self, conn: aiosqlite.Connection) -> None:
        client = LyvureClient(intents=build_intents(), settings=_settings())
        client.db = conn
        channel = _channel(1, 0, POST)
        channel.send = AsyncMock(side_effect=discord.Forbidden(MagicMock(status=403), "no"))
        await client.on_guild_join(_guild(system=channel))


@pytest.fixture
def _startup_isolated() -> Iterator[None]:
    with (
        patch("lyvure.db.bootstrap.verify_data_obligations_schema", AsyncMock(return_value=[])),
        patch("lyvure.main.DeletionLedger.open", AsyncMock(return_value=MagicMock())),
        patch("lyvure.main.reapply_ledger", AsyncMock()),
        patch("lyvure.main.prepare_for_service", AsyncMock()),
        patch("lyvure.main.run_purge_sweeper", AsyncMock()),
    ):
        yield


@pytest.mark.usefixtures("_startup_isolated")
class TestSetupHook:
    async def test_registers_the_persistent_button_and_the_new_commands(self) -> None:
        client = LyvureClient(intents=build_intents(), settings=_settings())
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
            add_view = stack.enter_context(patch.object(client, "add_view"))
            await client.setup_hook()
        views = [call.args[0] for call in add_view.call_args_list]
        assert len(views) == 2
        assert all(isinstance(view, WelcomeSetupView) and view.is_persistent() for view in views)
        assert WELCOME_SETUP_CUSTOM_ID == "lyvure:welcome:setup"
        assert {view.children[0].custom_id for view in views} == {
            "lyvure:welcome:setup",
            "aura:welcome:setup",
        }
        names = {command.name for command in client.tree.get_commands()}
        assert {"lyvure-setup", "lyvure-help"} <= names
        for task in (
            client.extraction_sweeper,
            client.digest_scheduler,
            client.backfill_worker,
            client.purge_sweeper,
        ):
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


def test_proactive_quotes_recognize_both_bot_names() -> None:
    from lyvure.language import unsolicited_aside

    for author in ("Aura", "Lyvure"):
        assert unsolicited_aside(f"> **{author}**: Who is hosting?")
    assert not unsolicited_aside("> Laura: Who is hosting?")
