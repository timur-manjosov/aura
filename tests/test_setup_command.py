"""Tests for lyvure.commands.setup: /lyvure-setup's screens, clicks and apply.

Driven exactly the way discord.py drives a view -- `interaction_check`, then
the component's callback, `on_error` on an exception -- against stand-ins for
the interaction, the server, its channels and the plan gate, and a real
in-memory database. No live gateway connection.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest
from discord import app_commands

from lyvure.commands import setup as setup_ui
from lyvure.commands.setup import (
    SETUP_LOAD_CONCURRENCY,
    SETUP_OPEN_COOLDOWN_SECONDS,
    WIZARD_TIMEOUT_SECONDS,
    SetupOpenGate,
    SetupWizardView,
    _handle_setup_command_error,
    channel_facts,
    describe_change,
    fit_lines,
    open_setup_wizard,
    render_result,
    render_summary,
    setup_command,
)
from lyvure.db.digest_config import get_digest_config
from lyvure.db.extraction_channel_config import is_extraction_enabled, set_extraction_enabled
from lyvure.db.onboarding_config import get_onboarding_config
from lyvure.db.proactive_channel_config import is_channel_enabled
from lyvure.db.repository import init_schema
from lyvure.digest.intervals import DigestInterval
from lyvure.i18n import SUPPORTED_LOCALES, t
from lyvure.setup_flow import (
    DEFAULT_DIGEST_INTERVAL_SECONDS,
    MAX_SELECTABLE_CHANNELS,
    ApplyOutcome,
    ApplyReport,
    ChangeKind,
    ChangeResult,
    ChangeStatus,
    ChannelProblem,
    CheckedChanges,
    RejectedChange,
    SetupChange,
    SetupState,
    SetupStep,
)

GUILD = 800000000000000001
OTHER_GUILD = 800000000000000002
ADMIN = 4242
INTRUDER = 5353
TEXT_IDS = (11, 12, 13, 14)
VOICE_ID = 21
DASHBOARD = "https://dashboard.example/lyvure"

_MESSAGE_LIMIT = 2000
_EMBED_LIMIT = 4096
_LABEL_LIMIT = 80
_OPTION_LIMIT = 100
_PLACEHOLDER_LIMIT = 150
_MAX_ROWS = 5


# --- stand-ins -------------------------------------------------------------------


def _text_channel(channel_id: int, permissions: discord.Permissions) -> MagicMock:
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.mention = f"<#{channel_id}>"
    channel.permissions_for = MagicMock(return_value=permissions)
    channel.send = AsyncMock()
    return channel


def _guild(
    *,
    permissions: discord.Permissions | None = None,
    per_channel: dict[int, discord.Permissions] | None = None,
    locale: str = "de",
) -> MagicMock:
    granted = permissions or discord.Permissions(
        view_channel=True, send_messages=True, embed_links=True
    )
    channels: dict[int, Any] = {
        cid: _text_channel(cid, (per_channel or {}).get(cid, granted)) for cid in TEXT_IDS
    }
    channels[VOICE_ID] = MagicMock(spec=discord.VoiceChannel, id=VOICE_ID)
    guild = MagicMock(spec=discord.Guild)
    guild.id = GUILD
    guild.me = MagicMock()
    guild.preferred_locale = locale
    guild.get_channel = MagicMock(side_effect=channels.get)
    guild.text_channels = [channels[cid] for cid in TEXT_IDS]
    guild.channels_by_id = channels
    return guild


def _client(
    db: aiosqlite.Connection | None, *, pro: bool = True, privacy: bool = False
) -> MagicMock:
    client = MagicMock()
    client.db = db
    client.plan_gate = MagicMock()
    client.plan_gate.allows_pro = MagicMock(return_value=pro)
    client.settings = MagicMock()
    client.settings.billing_dashboard_url = DASHBOARD
    client.settings.privacy_info_enabled = privacy
    return client


def _interaction(
    client: MagicMock,
    guild: MagicMock | None,
    *,
    user_id: int = ADMIN,
    guild_id: int | None = GUILD,
    manage_guild: bool = True,
    locale: str = "en-US",
    data: dict[str, Any] | None = None,
) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.client = client
    interaction.guild = guild
    interaction.guild_id = guild_id
    interaction.locale = locale
    interaction.user = MagicMock()
    interaction.user.id = user_id
    interaction.permissions = discord.Permissions(manage_guild=manage_guild)
    interaction.data = data or {}
    interaction.response = MagicMock()
    interaction.response.is_done = MagicMock(return_value=False)
    interaction.response.send_message = AsyncMock()
    interaction.response.edit_message = AsyncMock()
    interaction.response.defer = AsyncMock()
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock(return_value=MagicMock(spec=discord.WebhookMessage))
    interaction.edit_original_response = AsyncMock()
    return interaction


@pytest.fixture(autouse=True)
def fresh_open_gate(monkeypatch: pytest.MonkeyPatch) -> SetupOpenGate:
    """Give every test its own opening cooldown, so tests never wait on each other."""
    gate = SetupOpenGate()
    monkeypatch.setattr(setup_ui, "OPEN_GATE", gate)
    return gate


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


async def _open(
    conn: aiosqlite.Connection | None,
    *,
    guild: MagicMock | None = None,
    pro: bool = True,
    privacy: bool = False,
    locale: str = "en-US",
) -> tuple[SetupWizardView, MagicMock, MagicMock]:
    client = _client(conn, pro=pro, privacy=privacy)
    guild = guild or _guild()
    opener = _interaction(client, guild, locale=locale)
    await open_setup_wizard(opener)
    view = opener.followup.send.call_args.kwargs["view"]
    return view, client, guild


async def _click(view: SetupWizardView, item: discord.ui.Item[Any], interaction: MagicMock) -> None:
    """Dispatch one click the way discord.py's View._scheduled_task does."""
    try:
        if await view.interaction_check(interaction):
            await item.callback(interaction)
    except Exception as error:
        await view.on_error(interaction, error, item)


def _button(view: SetupWizardView, label_key: str, locale: str = "en-US") -> discord.ui.Button[Any]:
    label = t(label_key, locale)
    for item in view.children:
        if isinstance(item, discord.ui.Button) and item.label == label:
            return item
    raise AssertionError(f"no {label_key} button on {view.step}")


def _channel_select(view: SetupWizardView) -> discord.ui.ChannelSelect[Any]:
    return next(item for item in view.children if isinstance(item, discord.ui.ChannelSelect))


def _interval_select(view: SetupWizardView) -> discord.ui.Select[Any]:
    return next(
        item
        for item in view.children
        if isinstance(item, discord.ui.Select) and not isinstance(item, discord.ui.ChannelSelect)
    )


async def _press(
    view: SetupWizardView, client: MagicMock, guild: MagicMock, key: str, **kw: Any
) -> MagicMock:
    interaction = _interaction(client, guild, **kw)
    await _click(view, _button(view, key, kw.get("locale", "en-US")), interaction)
    return interaction


async def _pick(
    view: SetupWizardView, client: MagicMock, guild: MagicMock, values: list[Any], **kw: Any
) -> MagicMock:
    interaction = _interaction(client, guild, data={"values": [str(v) for v in values]}, **kw)
    await _click(view, _channel_select(view), interaction)
    return interaction


def _shown_text(interaction: MagicMock) -> str:
    call = (
        interaction.response.edit_message.call_args or interaction.edit_original_response.call_args
    )
    return call.kwargs["embed"].description


# --- the command -------------------------------------------------------------------


class TestCommand:
    def test_is_guild_only_and_needs_manage_server(self) -> None:
        assert setup_command.name == "lyvure-setup"
        assert setup_command.guild_only is True
        with pytest.raises(app_commands.MissingPermissions):
            for check in setup_command.checks:
                check(MagicMock(permissions=discord.Permissions(manage_guild=False)))
        for check in setup_command.checks:
            assert check(MagicMock(permissions=discord.Permissions(manage_guild=True)))

    async def test_opens_privately_with_no_mentions(self, conn: aiosqlite.Connection) -> None:
        client = _client(conn)
        opener = _interaction(client, _guild())
        await open_setup_wizard(opener)
        opener.response.defer.assert_awaited_once_with(ephemeral=True, thinking=True)
        kwargs = opener.followup.send.call_args.kwargs
        assert kwargs["ephemeral"] is True
        assert kwargs["allowed_mentions"].to_dict() == discord.AllowedMentions.none().to_dict()
        assert isinstance(kwargs["view"], SetupWizardView)
        assert kwargs["view"].timeout == WIZARD_TIMEOUT_SECONDS

    async def test_prefills_the_current_settings(self, conn: aiosqlite.Connection) -> None:
        await set_extraction_enabled(
            conn, guild_id=GUILD, channel_id=12, enabled=True, updated_by_id=1
        )
        view, _, _ = await _open(conn)
        assert view.desired.extraction_channel_ids == frozenset({12})
        assert [value.id for value in _channel_select(view).default_values] == [12]

    async def test_a_missing_permission_is_answered_privately(self) -> None:
        interaction = _interaction(_client(None), None)
        await _handle_setup_command_error(
            interaction, app_commands.MissingPermissions(["manage_guild"])
        )
        args, kwargs = interaction.response.send_message.call_args
        assert args[0] == t("config_permission_error", "en-US")
        assert kwargs["ephemeral"] is True

    async def test_an_unexpected_error_is_answered_and_logged_without_its_text(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        interaction = _interaction(_client(None), None)
        interaction.response.is_done = MagicMock(return_value=True)
        error = app_commands.CommandInvokeError(MagicMock(), RuntimeError("secret-ish detail"))
        with caplog.at_level(logging.ERROR):
            await _handle_setup_command_error(interaction, error)
        args, kwargs = interaction.followup.send.call_args
        assert args[0] == t("setup_error", "en-US")
        assert kwargs["ephemeral"] is True
        assert "secret-ish detail" not in caplog.text
        assert "RuntimeError" in caplog.text

    async def test_a_failing_database_read_reaches_the_error_handler(self) -> None:
        broken = MagicMock()
        broken.execute_fetchall = AsyncMock(side_effect=RuntimeError("db gone"))
        client = _client(broken)
        opener = _interaction(client, _guild())
        with pytest.raises(RuntimeError):
            await open_setup_wizard(opener)

    async def test_no_database_or_guild_gives_the_error_text(self) -> None:
        opener = _interaction(_client(None), None)
        await open_setup_wizard(opener)
        assert opener.followup.send.call_args.args[0] == t("setup_error", "en-US")


# --- walking the screens ----------------------------------------------------------------


class TestScreens:
    async def test_next_walks_every_screen_to_the_summary(self, conn: aiosqlite.Connection) -> None:
        view, client, guild = await _open(conn)
        seen = [view.step]
        for _ in range(4):
            await _press(view, client, guild, "setup_button_next")
            seen.append(view.step)
        assert seen == list(SetupStep)
        assert _button(view, "setup_button_apply").disabled  # nothing chosen, nothing to apply

    async def test_back_returns_and_is_disabled_on_the_first_screen(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        assert _button(view, "setup_button_back").disabled
        await _press(view, client, guild, "setup_button_next")
        await _press(view, client, guild, "setup_button_back")
        assert view.step is SetupStep.LEARN

    async def test_skip_keeps_the_current_setting_of_that_screen(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        await _pick(view, client, guild, [11, 12])
        assert view.desired.extraction_channel_ids == frozenset({11, 12})
        await _press(view, client, guild, "setup_button_skip")
        assert view.desired.extraction_channel_ids == frozenset()
        assert view.step is SetupStep.DIGEST

    async def test_the_digest_screen_offers_the_digest_commands_cadences(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        await _press(view, client, guild, "setup_button_next")
        options = _interval_select(view).options
        assert [int(option.value) for option in options] == [int(i) for i in DigestInterval]
        assert [o.value for o in options if o.default] == [str(int(DigestInterval.WEEKLY))]

    async def test_a_forged_cadence_is_ignored(self, conn: aiosqlite.Connection) -> None:
        view, client, guild = await _open(conn)
        await _press(view, client, guild, "setup_button_next")
        for forged in (["1"], ["abc"], [], ["86400", "604800"]):
            interaction = _interaction(client, guild, data={"values": forged})
            await _click(view, _interval_select(view), interaction)
            assert view.desired.digest_interval_seconds == int(DigestInterval.WEEKLY)
        interaction = _interaction(client, guild, data={"values": [str(int(DigestInterval.DAILY))]})
        await _click(view, _interval_select(view), interaction)
        assert view.desired.digest_interval_seconds == int(DigestInterval.DAILY)

    async def test_more_channels_than_a_menu_holds_is_refused(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        interaction = await _pick(view, client, guild, list(range(1, MAX_SELECTABLE_CHANNELS + 2)))
        assert view.desired.extraction_channel_ids == frozenset()
        assert interaction.response.send_message.call_args.kwargs["ephemeral"] is True

    async def test_garbage_channel_values_are_refused(self, conn: aiosqlite.Connection) -> None:
        view, client, guild = await _open(conn)
        interaction = _interaction(client, guild, data={"values": ["<#11>", None]})
        await _click(view, _channel_select(view), interaction)
        assert view.desired.extraction_channel_ids == frozenset()

    async def test_a_second_digest_channel_is_refused(self, conn: aiosqlite.Connection) -> None:
        view, client, guild = await _open(conn)
        await _press(view, client, guild, "setup_button_next")
        await _pick(view, client, guild, [11, 12])
        assert view.desired.digest_channel_id is None

    async def test_a_server_on_free_sees_the_pro_note(self, conn: aiosqlite.Connection) -> None:
        view, client, guild = await _open(conn, pro=False)
        interaction = await _press(view, client, guild, "setup_button_next")
        text = _shown_text(interaction)
        assert t("setup_pro_note", "en-US") in text
        assert DASHBOARD in text


# --- who may click -------------------------------------------------------------------


class TestAuthorisation:
    @pytest.mark.parametrize(
        ("kwargs", "key"),
        [
            ({"user_id": INTRUDER}, "setup_wrong_user"),
            ({"guild_id": OTHER_GUILD}, "setup_wrong_user"),
            ({"guild_id": None}, "setup_wrong_user"),
            ({"manage_guild": False}, "config_permission_error"),
        ],
    )
    async def test_every_component_refuses_the_wrong_clicker(
        self, conn: aiosqlite.Connection, kwargs: dict[str, Any], key: str
    ) -> None:
        view, client, guild = await _open(conn)
        for item in list(view.children):
            interaction = _interaction(client, guild, data={"values": ["11"]}, **kwargs)
            await _click(view, item, interaction)
            interaction.response.edit_message.assert_not_awaited()
            args, sent = interaction.response.send_message.call_args
            assert args[0] == t(key, "en-US")
            assert sent["ephemeral"] is True
        assert view.step is SetupStep.LEARN
        assert view.desired.extraction_channel_ids == frozenset()

    async def test_losing_manage_server_mid_way_blocks_apply(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        await _pick(view, client, guild, [11])
        for _ in range(4):
            await _press(view, client, guild, "setup_button_next")
        await _press(view, client, guild, "setup_button_apply", manage_guild=False)
        assert not await is_extraction_enabled(conn, channel_id=11)
        assert not view.finished

    async def test_a_component_missing_permissions_attribute_is_refused(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        interaction = _interaction(client, guild)
        interaction.permissions = None
        assert not await view.interaction_check(interaction)


# --- applying ------------------------------------------------------------------------------


async def _walk_to_summary(view: SetupWizardView, client: MagicMock, guild: MagicMock) -> None:
    while view.step is not SetupStep.SUMMARY:
        await _press(view, client, guild, "setup_button_next")


class TestApply:
    async def test_applies_every_screen_through_the_existing_writers(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        await _pick(view, client, guild, [11, 12])
        await _press(view, client, guild, "setup_button_next")
        await _pick(view, client, guild, [13])
        await _press(view, client, guild, "setup_button_next")
        await _pick(view, client, guild, [14])
        await _press(view, client, guild, "setup_button_next")
        await _pick(view, client, guild, [11])
        await _press(view, client, guild, "setup_button_next")
        apply = await _press(view, client, guild, "setup_button_apply")
        assert await is_extraction_enabled(conn, channel_id=11)
        assert await is_extraction_enabled(conn, channel_id=12)
        assert await is_channel_enabled(conn, channel_id=11)
        digest = await get_digest_config(conn, guild_id=GUILD)
        onboarding = await get_onboarding_config(conn, guild_id=GUILD)
        assert digest is not None and digest.digest_enabled and digest.channel_id == 13
        assert (
            onboarding is not None and onboarding.onboarding_enabled and onboarding.channel_id == 14
        )
        assert digest.updated_by_id == ADMIN
        result = apply.edit_original_response.call_args.kwargs["embed"].description
        assert result.startswith(t("setup_result_complete", "en-US"))
        assert DASHBOARD in result
        assert view.finished
        # The buttons went away in the same response that started the apply.
        assert apply.response.edit_message.call_args.kwargs["view"] is None

    async def test_a_second_click_on_apply_writes_nothing_more(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        apply_button = _button(view, "setup_button_apply")
        first = _interaction(client, guild)
        second = _interaction(client, guild)
        with patch.object(setup_ui, "apply_setup", wraps=setup_ui.apply_setup) as spy:
            await asyncio.gather(
                _click(view, apply_button, first), _click(view, apply_button, second)
            )
        assert spy.await_count == 1
        refused = [i for i in (first, second) if i.response.send_message.await_count]
        assert len(refused) == 1
        assert refused[0].response.send_message.call_args.args[0] == t(
            "setup_finished_error", "en-US"
        )

    async def test_free_server_with_a_pro_change_writes_nothing(
        self, conn: aiosqlite.Connection
    ) -> None:
        await set_extraction_enabled(
            conn, guild_id=GUILD, channel_id=13, enabled=True, updated_by_id=1
        )
        view, client, guild = await _open(conn, pro=False)
        await _pick(view, client, guild, [11])  # 11 on, 13 off: a mixed list
        await _walk_to_summary(view, client, guild)
        apply = await _press(view, client, guild, "setup_button_apply")
        assert not await is_extraction_enabled(conn, channel_id=11)
        assert await is_extraction_enabled(conn, channel_id=13)
        result = apply.edit_original_response.call_args.kwargs["embed"].description
        assert t("plan_pro_required", "en-US") in result

    async def test_a_free_server_may_switch_things_off(self, conn: aiosqlite.Connection) -> None:
        await set_extraction_enabled(
            conn, guild_id=GUILD, channel_id=13, enabled=True, updated_by_id=1
        )
        view, client, guild = await _open(conn, pro=False)
        await _pick(view, client, guild, [])
        await _walk_to_summary(view, client, guild)
        await _press(view, client, guild, "setup_button_apply")
        assert not await is_extraction_enabled(conn, channel_id=13)

    async def test_a_plan_lost_while_open_is_honoured_at_apply(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn, pro=True)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        client.plan_gate.allows_pro.return_value = False
        apply = await _press(view, client, guild, "setup_button_apply")
        assert not await is_extraction_enabled(conn, channel_id=11)
        assert (
            t("plan_pro_required", "en-US")
            in apply.edit_original_response.call_args.kwargs["embed"].description
        )

    async def test_a_channel_without_permission_is_shown_as_skipped_and_not_written(
        self, conn: aiosqlite.Connection
    ) -> None:
        mute = discord.Permissions(view_channel=True, send_messages=False, embed_links=True)
        guild = _guild(per_channel={12: mute})
        view, client, guild = await _open(conn, guild=guild)
        await _walk_to_summary(view, client, guild)
        # Back to the proactive screen, pick the muted channel, return.
        await _press(view, client, guild, "setup_button_back")
        await _pick(view, client, guild, [12])
        summary = await _press(view, client, guild, "setup_button_next")
        text = _shown_text(summary)
        assert t("setup_summary_skipped_header", "en-US") in text
        assert t("setup_permission_send_messages", "en-US") in text
        assert _button(view, "setup_button_apply").disabled
        assert not await is_channel_enabled(conn, channel_id=12)

    async def test_a_voice_or_foreign_channel_is_never_switched_on(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        await _pick(view, client, guild, [VOICE_ID, 999, 11])
        await _walk_to_summary(view, client, guild)
        apply = await _press(view, client, guild, "setup_button_apply")
        assert await is_extraction_enabled(conn, channel_id=11)
        assert not await is_extraction_enabled(conn, channel_id=VOICE_ID)
        assert not await is_extraction_enabled(conn, channel_id=999)
        text = apply.edit_original_response.call_args.kwargs["embed"].description
        assert text.startswith(t("setup_result_partial", "en-US"))
        assert t("setup_problem_not_found", "en-US") in text
        assert t("setup_problem_not_text", "en-US") in text

    async def test_a_channel_deleted_before_apply_is_reported_not_written(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        guild.get_channel = MagicMock(return_value=None)
        apply = await _press(view, client, guild, "setup_button_apply")
        assert not await is_extraction_enabled(conn, channel_id=11)
        text = apply.edit_original_response.call_args.kwargs["embed"].description
        assert text.startswith(t("setup_result_partial", "en-US"))
        assert t("setup_problem_not_found", "en-US") in text

    async def test_a_newer_setup_wins_over_an_open_wizard(self, conn: aiosqlite.Connection) -> None:
        view, client, guild = await _open(conn)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        await set_extraction_enabled(
            conn, guild_id=GUILD, channel_id=12, enabled=True, updated_by_id=INTRUDER
        )

        applied = await _press(view, client, guild, "setup_button_apply")
        assert not await is_extraction_enabled(conn, channel_id=11)
        assert await is_extraction_enabled(conn, channel_id=12)
        assert (
            t("setup_stale", "en-US")
            in applied.edit_original_response.call_args.kwargs["embed"].description
        )

    async def test_a_database_failure_mid_apply_is_reported_honestly(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        with patch(
            "lyvure.setup_store.set_extraction_channels_locked",
            AsyncMock(side_effect=aiosqlite.OperationalError("locked")),
        ):
            apply = await _press(view, client, guild, "setup_button_apply")
        text = apply.edit_original_response.call_args.kwargs["embed"].description
        assert text.startswith(t("setup_result_partial", "en-US"))
        assert t("setup_failed_reason", "en-US") in text
        assert t("setup_result_complete", "en-US") not in text

    async def test_discord_refusing_the_result_edit_does_not_raise(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        interaction = _interaction(client, guild)
        interaction.edit_original_response = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "Unknown interaction")
        )
        await _click(view, _button(view, "setup_button_apply"), interaction)
        assert await is_extraction_enabled(conn, channel_id=11)


class TestCaptureNotice:
    async def test_posted_like_lyvure_config_for_each_newly_learned_channel(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn, privacy=True)
        await _pick(view, client, guild, [11, 12])
        await _walk_to_summary(view, client, guild)
        with patch.object(
            setup_ui, "post_capture_notice_once", AsyncMock(return_value=True)
        ) as notice:
            await _press(view, client, guild, "setup_button_apply")
        posted = [call.args[1].id for call in notice.await_args_list]
        assert posted == [11, 12]
        assert all(call.args[0] is conn for call in notice.await_args_list)
        assert all(call.kwargs["locale"] == "de" for call in notice.await_args_list)

    async def test_the_real_notice_is_posted_once_without_mentions(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn, privacy=True)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        await _press(view, client, guild, "setup_button_apply")
        channel = guild.channels_by_id[11]
        channel.send.assert_awaited_once()
        assert channel.send.call_args.args[0] == t("privacy_capture_notice", "de")
        assert (
            channel.send.call_args.kwargs["allowed_mentions"].to_dict()
            == discord.AllowedMentions.none().to_dict()
        )

    async def test_not_posted_with_privacy_info_off(self, conn: aiosqlite.Connection) -> None:
        view, client, guild = await _open(conn, privacy=False)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        with patch.object(setup_ui, "post_capture_notice_once", AsyncMock()) as notice:
            await _press(view, client, guild, "setup_button_apply")
        notice.assert_not_awaited()

    async def test_not_posted_for_a_channel_whose_switch_was_not_written(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn, privacy=True, pro=False)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        with patch.object(setup_ui, "post_capture_notice_once", AsyncMock()) as notice:
            await _press(view, client, guild, "setup_button_apply")
        notice.assert_not_awaited()

    async def test_a_failing_notice_never_breaks_the_apply(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn, privacy=True)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        with patch.object(
            setup_ui, "post_capture_notice_once", AsyncMock(side_effect=RuntimeError)
        ):
            apply = await _press(view, client, guild, "setup_button_apply")
        assert await is_extraction_enabled(conn, channel_id=11)
        apply.response.send_message.assert_not_awaited()


class TestEndings:
    async def test_cancel_writes_nothing_and_ends_the_assistant(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        await _pick(view, client, guild, [11])
        cancel = await _press(view, client, guild, "setup_button_cancel")
        assert cancel.response.edit_message.call_args.kwargs["view"] is None
        assert view.finished
        assert not await is_extraction_enabled(conn, channel_id=11)

    async def test_timeout_says_so_and_refuses_later_clicks(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, client, guild = await _open(conn)
        nav = await _press(view, client, guild, "setup_button_next")
        await view.on_timeout()
        assert nav.edit_original_response.call_args.kwargs["embed"].description == t(
            "setup_expired", "en-US"
        )
        late = _interaction(client, guild)
        await _click(view, _button(view, "setup_button_next"), late)
        assert late.response.send_message.call_args.args[0] == t("setup_finished_error", "en-US")

    async def test_timeout_before_any_click_edits_the_first_message(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, _, _ = await _open(conn)
        assert view.message is not None
        await view.on_timeout()
        view.message.edit.assert_awaited_once()

    async def test_timeout_after_apply_does_nothing(self, conn: aiosqlite.Connection) -> None:
        view, client, guild = await _open(conn)
        await _walk_to_summary(view, client, guild)
        await _press(view, client, guild, "setup_button_cancel")
        assert view.message is not None
        await view.on_timeout()
        view.message.edit.assert_not_awaited()

    async def test_timeout_survives_discord_refusing_the_edit(
        self, conn: aiosqlite.Connection
    ) -> None:
        view, _, _ = await _open(conn)
        assert view.message is not None
        view.message.edit = AsyncMock(side_effect=discord.HTTPException(MagicMock(status=500), "x"))
        await view.on_timeout()

    async def test_an_exception_in_a_callback_is_answered_privately(
        self, conn: aiosqlite.Connection, caplog: pytest.LogCaptureFixture
    ) -> None:
        view, client, guild = await _open(conn)
        interaction = _interaction(client, guild)
        interaction.response.edit_message = AsyncMock(side_effect=RuntimeError("boom text"))
        with caplog.at_level(logging.ERROR):
            await _click(view, _button(view, "setup_button_next"), interaction)
        assert interaction.response.send_message.call_args.args[0] == t("setup_error", "en-US")
        assert "boom text" not in caplog.text


# --- Discord's limits, in every language ---------------------------------------------------------


def _all_changes() -> tuple[SetupChange, ...]:
    weekly = int(DigestInterval.WEEKLY)
    many_on = [SetupChange(ChangeKind.EXTRACTION_ON, 10**18 + i) for i in range(25)]
    many_off = [SetupChange(ChangeKind.EXTRACTION_OFF, 10**18 + 100 + i) for i in range(25)]
    proactive = [SetupChange(ChangeKind.PROACTIVE_ON, 10**18 + 200 + i) for i in range(25)]
    proactive_off = [SetupChange(ChangeKind.PROACTIVE_OFF, 10**18 + 300 + i) for i in range(25)]
    single = [
        SetupChange(ChangeKind.DIGEST_UPDATE, 10**18, weekly),
        SetupChange(ChangeKind.ONBOARDING_UPDATE, 10**18),
    ]
    return tuple(many_on + many_off + single + proactive + proactive_off)


class TestLimits:
    @pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
    async def test_every_screen_fits_discords_limits(
        self, conn: aiosqlite.Connection, locale: str
    ) -> None:
        view, client, guild = await _open(conn, pro=False, locale=locale, privacy=True)
        for _ in range(5):
            embed = view.render(guild)
            assert embed.title is not None and len(embed.title) <= 256
            assert embed.description is not None and len(embed.description) <= _EMBED_LIMIT
            rows = {item.row for item in view.children}
            assert len(rows) <= _MAX_ROWS and all(r is not None and r < _MAX_ROWS for r in rows)
            for item in view.children:
                if isinstance(item, discord.ui.Button):
                    assert item.label is not None and 0 < len(item.label) <= _LABEL_LIMIT
                if isinstance(item, (discord.ui.Select, discord.ui.ChannelSelect)):
                    assert (
                        item.placeholder is not None and len(item.placeholder) <= _PLACEHOLDER_LIMIT
                    )
                    assert item.max_values <= MAX_SELECTABLE_CHANNELS
                if isinstance(item, discord.ui.Select):
                    assert len(item.options) <= MAX_SELECTABLE_CHANNELS
                    for option in item.options:
                        assert len(option.label) <= _OPTION_LIMIT
            if view.step is not SetupStep.SUMMARY:
                await _press(view, client, guild, "setup_button_next", locale=locale)

    @pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
    def test_the_longest_summary_and_result_fit_an_embed(self, locale: str) -> None:
        changes = _all_changes()
        problems = (
            ChannelProblem.MISSING_VIEW_CHANNEL,
            ChannelProblem.MISSING_SEND_MESSAGES,
            ChannelProblem.MISSING_EMBED_LINKS,
        )
        checked = CheckedChanges(
            accepted=changes, rejected=tuple(RejectedChange(c, problems) for c in changes)
        )
        summary = render_summary(checked, locale=locale, pro_note="x" * 400)
        assert len(summary) <= _EMBED_LIMIT
        summary_lines = summary.split("\n")
        assert summary_lines[-1] == "x" * 400
        assert summary_lines[-2] in {t("setup_more_lines", locale, count=n) for n in range(1, 300)}
        report = ApplyReport(
            ApplyOutcome.PARTIAL,
            tuple(
                ChangeResult(c, ChangeStatus.SKIPPED if i % 2 else ChangeStatus.FAILED, problems)
                for i, c in enumerate(changes)
            ),
        )
        result = render_result(
            report, locale=locale, refusal=None, dashboard_url="https://" + "d" * 500
        )
        assert len(result) <= _EMBED_LIMIT
        assert result.endswith(t("plan_manage_link", locale, url="https://" + "d" * 500))

    @pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
    def test_every_change_line_names_its_channel(self, locale: str) -> None:
        for kind in ChangeKind:
            line = describe_change(SetupChange(kind, 123, int(DigestInterval.DAILY)), locale)
            assert "<#123>" in line
            assert "{" not in line

    @pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
    def test_every_short_message_fits_a_plain_message(self, locale: str) -> None:
        for key in (
            "setup_wrong_user",
            "setup_finished_error",
            "setup_error",
            "setup_cancelled",
            "setup_expired",
        ):
            assert len(t(key, locale)) <= _MESSAGE_LIMIT
        assert len(t("setup_too_many_channels", locale, limit=25)) <= _MESSAGE_LIMIT

    def test_fit_lines_never_cuts_a_line_and_never_exceeds(self) -> None:
        lines = [f"• <#{10**18 + i}> line" for i in range(500)]
        text = fit_lines(lines, "en-US", limit=1000)
        assert len(text) <= 1000
        kept = text.split("\n")
        assert all(line in lines for line in kept[:-1])
        assert kept[-1] == t("setup_more_lines", "en-US", count=500 - (len(kept) - 1))

    def test_fit_lines_keeps_short_text_whole(self) -> None:
        assert fit_lines(["a", "b"], "en-US") == "a\nb"


class TestChannelFacts:
    def test_reads_permissions_and_types(self) -> None:
        guild = _guild(per_channel={12: discord.Permissions.none()})
        facts = channel_facts(guild, [11, 12, VOICE_ID, 999])
        assert facts[11].can_send and facts[11].can_embed and facts[11].is_text
        assert not facts[12].can_view
        assert not facts[VOICE_ID].is_text
        assert 999 not in facts

    def test_a_permission_read_that_raises_reads_as_no_permission(self) -> None:
        guild = _guild()
        guild.channels_by_id[11].permissions_for = MagicMock(side_effect=RuntimeError)
        assert not channel_facts(guild, [11])[11].can_view

    def test_no_member_object_reads_as_not_usable(self) -> None:
        guild = _guild()
        guild.me = None
        facts = channel_facts(guild, [11])[11]
        assert facts.is_text
        assert not any(
            (
                facts.can_view,
                facts.can_send,
                facts.can_embed,
                facts.can_read_history,
                facts.can_send_in_threads,
            )
        )


class TestHostileNames:
    async def test_names_never_reach_the_text_only_mentions_do(
        self, conn: aiosqlite.Connection
    ) -> None:
        guild = _guild()
        for channel in guild.text_channels:
            channel.name = "@everyone **bold** ‮<@&1>"
        guild.name = "@here " + "x" * 5000
        view, client, guild = await _open(conn, guild=guild)
        await _pick(view, client, guild, [11])
        await _walk_to_summary(view, client, guild)
        summary = view.render(guild).description or ""
        assert "@everyone" not in summary and "@here" not in summary
        assert "<#11>" in summary


class TestManyOpenAssistants:
    async def test_two_hundred_assistants_are_independent(
        self, conn: aiosqlite.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Many admins of one server, as if each opened it after the cooldown.
        monkeypatch.setattr(setup_ui, "OPEN_GATE", SetupOpenGate(cooldown_seconds=0.0))
        client = _client(conn)
        guild = _guild()
        openers = [_interaction(client, guild, user_id=1000 + i) for i in range(200)]
        await asyncio.gather(*(open_setup_wizard(o) for o in openers))
        views = [o.followup.send.call_args.kwargs["view"] for o in openers]
        assert len({id(v) for v in views}) == 200
        # One admin's click never moves another's assistant.
        first = views[0]
        await _click(
            first, _button(first, "setup_button_next"), _interaction(client, guild, user_id=1000)
        )
        assert first.step is SetupStep.DIGEST
        assert all(v.step is SetupStep.LEARN for v in views[1:])
        for view in views:
            await view.on_timeout()
        assert all(v.finished for v in views)


def test_every_state_field_has_a_screen() -> None:
    assert set(SetupState.__dataclass_fields__) == {
        "extraction_channel_ids",
        "proactive_channel_ids",
        "digest_channel_id",
        "digest_interval_seconds",
        "onboarding_channel_id",
        "locale",
    }


class TestOpeningIsBounded:
    async def test_a_second_opening_in_the_same_server_waits_and_reads_nothing(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _open(conn)
        client = _client(conn)
        second = _interaction(client, _guild())
        with patch.object(setup_ui, "load_current_setup", AsyncMock()) as load:
            await open_setup_wizard(second)

        load.assert_not_awaited()
        second.response.defer.assert_not_awaited()
        text = second.response.send_message.call_args.args[0]
        assert text == t("setup_busy", "en-US", seconds=round(SETUP_OPEN_COOLDOWN_SECONDS))
        assert second.response.send_message.call_args.kwargs["ephemeral"] is True

    async def test_another_server_is_not_held_up(self, conn: aiosqlite.Connection) -> None:
        await _open(conn)
        other_guild = _guild()
        other_guild.id = GUILD + 1
        other = _interaction(_client(conn), other_guild)
        other.guild_id = GUILD + 1
        await open_setup_wizard(other)

        assert isinstance(other.followup.send.call_args.kwargs["view"], SetupWizardView)

    def test_the_cooldown_passes_and_its_memory_is_bounded(self) -> None:
        now = [0.0]
        gate = SetupOpenGate(cooldown_seconds=5.0, capacity=3, clock=lambda: now[0])

        assert gate.claim(1) is None
        assert gate.claim(1) == pytest.approx(5.0)
        now[0] = 4.0
        assert gate.claim(1) == pytest.approx(1.0)
        now[0] = 5.0
        assert gate.claim(1) is None
        for guild_id in range(2, 10):
            assert gate.claim(guild_id) is None
        assert len(gate) == 3

    async def test_simultaneous_openings_in_one_server_open_once(
        self, conn: aiosqlite.Connection
    ) -> None:
        client = _client(conn)
        openers = [_interaction(client, _guild()) for _ in range(10)]
        await asyncio.gather(*(open_setup_wizard(opener) for opener in openers))

        assert sum(opener.followup.send.await_count for opener in openers) == 1
        assert sum(opener.response.send_message.await_count for opener in openers) == 9

    async def test_reads_run_at_most_a_few_at_a_time_across_servers(
        self, conn: aiosqlite.Connection
    ) -> None:
        running = 0
        peak = 0
        at_capacity = asyncio.Event()
        release = asyncio.Event()

        async def slow_load(*_args: object, **_kwargs: object) -> SetupState:
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            if running == SETUP_LOAD_CONCURRENCY:
                at_capacity.set()
            await release.wait()
            running -= 1
            return SetupState(frozenset(), frozenset(), None, DEFAULT_DIGEST_INTERVAL_SECONDS, None)

        openers = []
        for index in range(12):
            guild = _guild()
            guild.id = GUILD + index
            opener = _interaction(_client(conn), guild)
            opener.guild_id = GUILD + index
            openers.append(opener)
        with patch.object(setup_ui, "load_current_setup", slow_load):
            async with asyncio.timeout(10), asyncio.TaskGroup() as group:
                for opener in openers:
                    group.create_task(open_setup_wizard(opener))
                await at_capacity.wait()
                assert running == SETUP_LOAD_CONCURRENCY
                release.set()

        assert peak == SETUP_LOAD_CONCURRENCY
        assert all(opener.followup.send.await_count == 1 for opener in openers)


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
async def test_language_only_setup_round_trip(conn: aiosqlite.Connection, locale: str) -> None:
    from lyvure.db.guild_locale import guild_locale

    view, client, guild = await _open(conn, locale=locale)
    for _ in range(4):
        await _press(view, client, guild, "setup_button_next", locale=locale)
    menu = _interval_select(view)
    assert {option.value for option in menu.options} == {"auto", *SUPPORTED_LOCALES}
    invalid = _interaction(client, guild, data={"values": ["invalid"]})
    await _click(view, menu, invalid)
    assert view.desired.locale is None
    language = _interaction(client, guild, data={"values": [locale]})
    await _click(view, _interval_select(view), language)
    assert view.desired.locale == locale
    assert not _button(view, "setup_button_apply", locale).disabled
    assert t("setup_summary_nothing", locale) not in _shown_text(language)
    await _press(view, client, guild, "setup_button_apply", locale=locale)
    assert await guild_locale(conn, guild_id=GUILD, preferred="tr") == locale


async def test_large_server_edits_only_the_displayed_page(conn: aiosqlite.Connection) -> None:
    from lyvure.setup_store import load_current_setup

    guild = _guild()
    permissions = discord.Permissions.all()
    ids = list(range(100, 600))
    guild.text_channels = []
    for channel_id in ids:
        channel = _text_channel(channel_id, permissions)
        channel.name = "#a" * 100
        guild.channels_by_id[channel_id] = channel
        guild.text_channels.append(channel)
    for channel_id in ids[:26] + ids[-1:]:
        await set_extraction_enabled(
            conn, guild_id=GUILD, channel_id=channel_id, enabled=True, updated_by_id=ADMIN
        )
    view, client, guild = await _open(conn, guild=guild)
    page = _interval_select(view)
    assert len(page.options) == page.max_values == MAX_SELECTABLE_CHANNELS
    assert all(o.default and len(o.label) <= _OPTION_LIMIT for o in page.options)
    await _click(view, page, _interaction(client, guild, data={"values": []}))
    assert view.desired.extraction_channel_ids == {125, 599}
    await _press(view, client, guild, "setup_next_page")
    page = _interval_select(view)
    assert [o.value for o in page.options if o.default] == ["125"]
    await _click(view, page, _interaction(client, guild, data={"values": ["599"]}))
    assert view.desired.extraction_channel_ids == {125, 599}
    await _click(
        view, _interval_select(view), _interaction(client, guild, data={"values": ["126"]})
    )
    assert view.desired.extraction_channel_ids == {126, 599}
    await _walk_to_summary(view, client, guild)
    await _press(view, client, guild, "setup_button_apply")
    assert (await load_current_setup(conn, guild_id=GUILD)).extraction_channel_ids == {126, 599}


async def test_review_stays_stable_across_language_and_page_clicks(
    conn: aiosqlite.Connection,
) -> None:
    """Only leaving review and previewing again can add a recovered channel."""
    guild = _guild()
    ids = list(range(100, 120))
    for channel_id in ids:
        guild.channels_by_id[channel_id] = _text_channel(channel_id, discord.Permissions.all())
    guild.channels_by_id[100] = _text_channel(100, discord.Permissions.none())
    guild.text_channels = [guild.channels_by_id[i] for i in ids]
    view, client, guild = await _open(conn, guild=guild)
    await _pick(view, client, guild, ids)
    await _walk_to_summary(view, client, guild)
    guild.channels_by_id[100] = _text_channel(100, discord.Permissions.all())
    guild.channels_by_id.pop(101)
    reads = guild.get_channel.call_count
    await _press(view, client, guild, "setup_next_page")
    await _click(view, _interval_select(view), _interaction(client, guild, data={"values": ["ko"]}))
    assert guild.get_channel.call_count == reads
    click = await _press(view, client, guild, "setup_button_apply")
    assert not await is_extraction_enabled(conn, channel_id=100)
    assert not await is_extraction_enabled(conn, channel_id=101)
    assert await is_extraction_enabled(conn, channel_id=102)
    result = click.edit_original_response.call_args.kwargs["embed"].description
    assert t("setup_result_partial", "en-US") in result


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
def test_first_answer_can_be_tried_before_capture_runs(locale: str) -> None:
    text = "\n".join(setup_ui.try_it_lines([SetupChange(ChangeKind.EXTRACTION_ON, 11)], locale))
    assert t("fact_add_modal_title", locale) in text
    assert "/lyvure-pending" in text and "/lyvure-ask" in text


async def test_failed_language_only_setup_does_not_offer_a_false_start(
    conn: aiosqlite.Connection,
) -> None:
    view, client, guild = await _open(conn)
    await _walk_to_summary(view, client, guild)
    await _click(view, _interval_select(view), _interaction(client, guild, data={"values": ["ko"]}))
    await conn.execute(
        "CREATE TEMP TRIGGER reject_language BEFORE INSERT ON guild_locale "
        "BEGIN SELECT RAISE(ABORT, 'synthetic write failure'); END"
    )
    click = await _press(view, client, guild, "setup_button_apply")
    text = click.edit_original_response.call_args.kwargs["embed"].description
    assert text == t("setup_error", "en-US")
    assert not await conn.execute_fetchall("SELECT 1 FROM guild_locale")
