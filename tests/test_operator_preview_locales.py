"""/lyvure-operator-preview renders every sample in every locale within Discord's limits.

docs/ROLLOUT.md tells the operator to judge the card looks and the v2 answer
format with this preview before switching either on. That advice is only
worth something if the preview itself shows every sample in every supported
locale, in both card styles, without a message Discord would refuse. These
tests run the real command against fakes (no model, no database, no Discord)
and measure every message it would send against Discord's published limits.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from discord import app_commands

from lyvure.commands.operator import operator_preview_command
from lyvure.commands.preview_samples import card_look_samples, preview_samples
from lyvure.config import Settings
from lyvure.i18n import SUPPORTED_LOCALES

GUILD: Final = 100000000000000001
OPERATOR: Final = 4242

# Discord's limits on one message (API reference, "Embed Limits" and
# "Component Reference"), restated so a change to lyvure.theme cannot quietly
# move the bar these tests hold the preview to.
MESSAGE_CONTENT_LIMIT: Final = 2000
EMBED_TITLE_LIMIT: Final = 256
EMBED_DESCRIPTION_LIMIT: Final = 4096
EMBED_FIELD_COUNT_LIMIT: Final = 25
EMBED_FIELD_NAME_LIMIT: Final = 256
EMBED_FIELD_VALUE_LIMIT: Final = 1024
EMBED_FOOTER_LIMIT: Final = 2048
EMBED_AUTHOR_NAME_LIMIT: Final = 256
EMBED_TOTAL_LIMIT: Final = 6000
COMPONENTS_V2_TEXT_LIMIT: Final = 4000
COMPONENTS_V2_COMPONENT_LIMIT: Final = 40

SAMPLE_COUNT: Final = 13


def _settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        discord_token="fake-token",
        llm_api_key="fake-key",
        synthesis_model="openrouter/fake/synth",
        grounding_check_model="openrouter/fake/check",
        operator_discord_user_id=OPERATOR,
        billing_dashboard_url="https://example.com/dashboard",
    )


def _interaction(locale: str) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.locale = locale
    interaction.guild_id = GUILD
    interaction.user = MagicMock()
    interaction.user.id = OPERATOR
    interaction.client = MagicMock()
    interaction.client.settings = _settings()
    interaction.response = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock()
    return interaction


async def _sent_messages(locale: str, style: str) -> list[dict[str, Any]]:
    interaction = _interaction(locale)
    choice = app_commands.Choice(name=style, value=style)
    await operator_preview_command.callback(interaction, choice)  # type: ignore[call-arg, arg-type]  # pyright: ignore
    messages: list[dict[str, Any]] = []
    for call in interaction.followup.send.await_args_list:
        message = dict(call.kwargs)
        if call.args:
            message["content"] = call.args[0]
        messages.append(message)
    return messages


def _assert_embed_within_limits(embed: discord.Embed, where: str) -> None:
    assert len(embed.title or "") <= EMBED_TITLE_LIMIT, where
    assert len(embed.description or "") <= EMBED_DESCRIPTION_LIMIT, where
    assert len(embed.fields) <= EMBED_FIELD_COUNT_LIMIT, where
    for field in embed.fields:
        assert 0 < len(field.name or "") <= EMBED_FIELD_NAME_LIMIT, where
        assert 0 < len(field.value or "") <= EMBED_FIELD_VALUE_LIMIT, where
    assert len(embed.footer.text or "") <= EMBED_FOOTER_LIMIT, where
    assert len(embed.author.name or "") <= EMBED_AUTHOR_NAME_LIMIT, where
    assert len(embed) <= EMBED_TOTAL_LIMIT, where
    assert embed.description or embed.fields, f"{where}: an empty embed"


def _assert_layout_within_limits(view: discord.ui.LayoutView, where: str) -> None:
    text = sum(
        len(item.content)
        for item in view.walk_children()
        if isinstance(item, discord.ui.TextDisplay)
    )
    assert 0 < text <= COMPONENTS_V2_TEXT_LIMIT, where
    assert view.total_children_count <= COMPONENTS_V2_COMPONENT_LIMIT, where
    view.to_components()


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
class TestEveryLocale:
    async def test_the_embed_style_shows_every_sample_within_the_limits(self, locale: str) -> None:
        messages = await _sent_messages(locale, "embed")

        assert len(messages) == 1 + SAMPLE_COUNT
        for index, message in enumerate(messages):
            where = f"{locale} embed message {index}"
            assert len(message.get("content") or "") <= MESSAGE_CONTENT_LIMIT, where
            assert message["ephemeral"] is True, where
        for index, message in enumerate(messages[1:], start=1):
            embed = message["embed"]
            assert isinstance(embed, discord.Embed)
            _assert_embed_within_limits(embed, f"{locale} embed sample {index}")
            embed.to_dict()

    async def test_the_container_style_shows_every_sample_within_the_limits(
        self, locale: str
    ) -> None:
        messages = await _sent_messages(locale, "container")

        assert len(messages) == 1 + SAMPLE_COUNT
        for index, message in enumerate(messages[1:], start=1):
            view = message["view"]
            assert isinstance(view, discord.ui.LayoutView)
            assert message["allowed_mentions"].everyone is False
            _assert_layout_within_limits(view, f"{locale} container sample {index}")

    def test_the_samples_are_written_in_the_locale_not_left_in_english(self, locale: str) -> None:
        now = datetime(2026, 10, 4, tzinfo=UTC)
        own = [
            *preview_samples(locale, guild_id=GUILD, now=now),
            *card_look_samples(
                locale,
                guild_id=GUILD,
                now=now,
                ask_caps=(10, 5, 25),
                dashboard_url="https://example.com/dashboard",
            ),
        ]
        english = [
            *preview_samples("en-US", guild_id=GUILD, now=now),
            *card_look_samples(
                "en-US",
                guild_id=GUILD,
                now=now,
                ask_caps=(10, 5, 25),
                dashboard_url="https://example.com/dashboard",
            ),
        ]

        assert len(own) == SAMPLE_COUNT
        if locale != "en-US":
            differing = sum(
                mine.card != theirs.card for mine, theirs in zip(own, english, strict=True)
            )
            assert differing == SAMPLE_COUNT, f"{locale}: a sample is still in English"
