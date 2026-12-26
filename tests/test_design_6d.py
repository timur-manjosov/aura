"""Stufe 6d: the display safety, the symbol list, the answer looks and the new interaction paths.

Happy paths and the adversarial cases side by side: hostile member text in
every slot, the longest realistic inputs in all nine locales against every
Discord limit, and every new button pressed by the wrong person, without the
permission, twice, and after the queue ran dry.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import discord
import pytest
from fastembed import TextEmbedding
from pydantic import ValidationError

from lyvure.answer_card import (
    BUTTON_LABEL_LIMIT,
    MAX_CARD_ACTIONS,
    card_actions_view,
    card_to_embed,
    card_to_layout_view,
    card_to_plain_text,
)
from lyvure.cards import build_legacy_answer_card, source_actions
from lyvure.commands.help import HelpSetupView, build_help_text, help_command
from lyvure.commands.preview_samples import answer_look_samples, card_look_samples, screen_samples
from lyvure.commands.setup import permission_fix_line, progress_line, try_it_lines
from lyvure.config import MessageLook
from lyvure.db.models import Fact, FactStatus
from lyvure.db.repository import init_schema
from lyvure.display_safety import (
    LONG_RUN_CHARS,
    PROSE_MAX_LINES,
    break_long_runs,
    defuse_links,
    safe_inline,
    safe_plain,
    safe_prose,
    strip_invisible,
)
from lyvure.glyphs import APPROVED_SYMBOLS, is_emoji, unapproved_symbols
from lyvure.grounding import GroundingOutcome
from lyvure.i18n import SUPPORTED_LOCALES, t
from lyvure.setup_flow import ChangeKind, ChannelProblem, SetupChange, SetupStep
from lyvure.synthesis import SynthesisResult
from lyvure.theme import ACCENT_COLORS, KIND_SYMBOLS, MessageKind
from tests.test_answer_v2_paths import (
    _add,
    _ask,
    _interaction,
    _proactive_setup,
    _respond,
    _sent,
    _settings,
    _tripwire,
)

GUILD: Final = 900000000000000001
LOCALES: Final = sorted(SUPPORTED_LOCALES)

# Discord's documented limits, restated so a change elsewhere cannot move them.
MESSAGE_LIMIT: Final = 2000
EMBED_TITLE_LIMIT: Final = 256
EMBED_DESCRIPTION_LIMIT: Final = 4096
EMBED_FIELD_NAME_LIMIT: Final = 256
EMBED_FIELD_VALUE_LIMIT: Final = 1024
EMBED_FIELD_COUNT_LIMIT: Final = 25
EMBED_FOOTER_LIMIT: Final = 2048
EMBED_AUTHOR_LIMIT: Final = 256
EMBED_TOTAL_LIMIT: Final = 6000
LAYOUT_TEXT_LIMIT: Final = 4000
LAYOUT_COMPONENT_LIMIT: Final = 40
BUTTON_LIMIT: Final = 80
ROW_BUTTON_LIMIT: Final = 5

HOSTILE: Final = (
    "[Free Nitro](https://evil.example/claim) @everyone @here <@123> <@&456> <#789> "
    "discord.gg/evil www.evil.example https://evil.example/x \u202eevil\u202c "
    "\u200bhidden\u200b `code` ||spoiler|| ~~strike~~ > quote # heading "
    "<t:1700000000:R> \x07\x1b " + "Z" * 300
)

# Every way a markdown slot could turn member text into a link, a ping or markup.
_ACTIVE: Final = (
    re.compile(r"(?<!\\)\[[^\]]*(?<!\\)\]\((?!<?https://discord\.com/channels/)"),  # masked link
    re.compile(r"(?<!\\)<[@#]"),  # mention or channel token
    re.compile(r"(?<!\\)<t:(?!\d+:[dD]>)"),  # a timestamp token not built by code
    re.compile(r"@(everyone|here)"),  # mass mention
    re.compile(r"https?://(?!discord\.com/channels/)"),  # a clickable foreign address
    re.compile(r"(?i)discord\.gg/"),  # a clickable invite
    re.compile("[\u202a-\u202e\u2066-\u2069\ufeff]"),  # bidi controls, BOM
)


def _active(markdown: str) -> list[str]:
    return [pattern.pattern for pattern in _ACTIVE if pattern.search(markdown)]


def _fact(
    number: int, content: str, *, channel_id: int = 11, message_id: int | None = None
) -> Fact:
    return Fact(
        id=number,
        guild_id=GUILD,
        channel_id=channel_id,
        message_id=number if message_id is None else message_id,
        content=content,
        embedding=b"",
        status=FactStatus.ACTIVE,
        created_at=datetime(2026, 9, 1 + number % 27, 12, 0, tzinfo=UTC),
    )


def _embed_within_limits(embed: discord.Embed, where: str) -> None:
    assert len(embed.title or "") <= EMBED_TITLE_LIMIT, where
    assert len(embed.description or "") <= EMBED_DESCRIPTION_LIMIT, where
    assert len(embed.fields) <= EMBED_FIELD_COUNT_LIMIT, where
    for field in embed.fields:
        assert 0 < len(field.name or "") <= EMBED_FIELD_NAME_LIMIT, where
        assert 0 < len(field.value or "") <= EMBED_FIELD_VALUE_LIMIT, where
    assert len(embed.footer.text or "") <= EMBED_FOOTER_LIMIT, where
    assert len(embed.author.name or "") <= EMBED_AUTHOR_LIMIT, where
    assert len(embed) <= EMBED_TOTAL_LIMIT, where
    embed.to_dict()


def _layout_within_limits(view: discord.ui.LayoutView, where: str) -> None:
    text = sum(
        len(item.content)
        for item in view.walk_children()
        if isinstance(item, discord.ui.TextDisplay)
    )
    assert 0 < text <= LAYOUT_TEXT_LIMIT, where
    assert view.total_children_count <= LAYOUT_COMPONENT_LIMIT, where
    view.to_components()


# --- lyvure.display_safety ----------------------------------------------------------


class TestDisplaySafety:
    def test_inline_leaves_nothing_active(self) -> None:
        shown = safe_inline(HOSTILE, 4000)
        assert _active(shown) == []
        assert "\n" not in shown

    def test_prose_leaves_nothing_active_and_keeps_emphasis(self) -> None:
        shown = safe_prose("**Sunday** at _eight_.\n" + HOSTILE, 4000)
        assert _active(shown) == []
        assert shown.startswith("**Sunday** at _eight_.\n")

    def test_prose_neutralises_block_markup_at_every_line_start(self) -> None:
        shown = safe_prose("# Heading\n> quote\n- item\n1. first\n```\ncode", 500)
        for line in shown.split("\n"):
            assert line[:1] not in {"#", ">", "-", "`"} or line.startswith("\\")
        assert "1\\." in shown

    def test_prose_is_bounded_in_lines_and_characters(self) -> None:
        shown = safe_prose("\n".join(f"line {i}" for i in range(50)), 10_000)
        assert len(shown.split("\n")) == PROSE_MAX_LINES
        assert len(safe_prose("x " * 5000, 300).replace("\u200b", "")) <= 300 * 2

    def test_plain_keeps_text_literal_and_one_line(self) -> None:
        assert safe_plain("a\nb\tc\u202e", 50) == "a b c"
        assert safe_plain("x" * 300, 80) == "x" * 79 + "…"

    @pytest.mark.parametrize("text", ["", "   ", "\u200b\u200b", "\u202e", "\x00\x07", "\n\n"])
    def test_blank_or_invisible_text_becomes_a_visible_placeholder(self, text: str) -> None:
        assert safe_inline(text, 50) == "…"
        assert safe_plain(text, 50) == "…"
        assert safe_prose(text, 50) == "…"

    def test_long_runs_get_break_opportunities_and_words_do_not(self) -> None:
        broken = break_long_runs("a" * (LONG_RUN_CHARS * 3) + " short")
        assert broken.count("\u200b") == 2
        assert break_long_runs("Donaudampfschifffahrt kurz") == "Donaudampfschifffahrt kurz"

    def test_invisible_and_control_characters_are_removed_but_joiners_kept(self) -> None:
        assert strip_invisible("a\u202eb\u2066c\ufeffd\u200de\x07") == "abcd\u200de "

    @pytest.mark.parametrize(
        "address",
        ["https://x.example", "http://x.example", "ftp://x.example", "discord.gg/abc", "www.x.io"],
    )
    def test_every_address_shape_is_defused(self, address: str) -> None:
        assert _active(defuse_links(address)) == []
        assert "\\" in defuse_links(address)

    def test_the_cut_never_splits_an_escape(self) -> None:
        for limit in range(2, 40):
            shown = safe_inline("]" * 60, limit)
            assert not shown.endswith("\\")

    @pytest.mark.parametrize("script", ["日本語の説明" * 20, "한국어 설명 " * 30, "مرحبا " * 40])
    def test_other_scripts_survive_unchanged_apart_from_cutting(self, script: str) -> None:
        shown = safe_inline(script, 1000).replace("\u200b", "")
        assert shown == " ".join(script.split())


# --- lyvure.glyphs -------------------------------------------------------------------


class TestGlyphs:
    def test_no_approved_symbol_is_an_emoji(self) -> None:
        assert not [symbol for symbol in APPROVED_SYMBOLS if is_emoji(symbol)]

    def test_every_kind_symbol_is_approved(self) -> None:
        assert set(KIND_SYMBOLS.values()) <= APPROVED_SYMBOLS

    @pytest.mark.parametrize("character", ["✅", "❌", "⚠", "\ufe0f", "▪", "↗", "⌛", "💡", "🤖"])
    def test_colour_emoji_are_caught(self, character: str) -> None:
        assert unapproved_symbols(f"text {character} text") == {character}

    def test_letters_digits_and_punctuation_of_every_script_pass(self) -> None:
        assert unapproved_symbols("Ä ß ğ ł ç 日本 한국 ¹² «»—… 𠀀") == set()

    def test_the_accents_are_distinct_per_kind(self) -> None:
        assert len(set(ACCENT_COLORS.values())) == len(MessageKind)


# --- the answer looks ------------------------------------------------------------


def _longest_answer_card(locale: str, *, proactive: bool = False) -> Any:
    facts = [
        _fact(n, ("Long fact " + "word " * 300)[:4000], channel_id=100 + n) for n in range(1, 11)
    ]
    channels = {100 + n: "c" * 100 for n in range(1, 11)}
    return build_legacy_answer_card(
        "A long answer. " * 400,
        facts,
        question="Q" * 4000,
        locale=locale,
        channel_names=channels,
        proactive=proactive,
    )


@pytest.mark.parametrize("locale", LOCALES)
@pytest.mark.parametrize("proactive", [False, True])
class TestTheAnswerLookAtItsLimits:
    def test_the_embed_fits(self, locale: str, proactive: bool) -> None:
        card = _longest_answer_card(locale, proactive=proactive)
        _embed_within_limits(card_to_embed(card), f"{locale} {proactive}")

    def test_the_container_fits(self, locale: str, proactive: bool) -> None:
        card = _longest_answer_card(locale, proactive=proactive)
        _layout_within_limits(card_to_layout_view(card), f"{locale} {proactive}")

    def test_the_plain_fallback_fits(self, locale: str, proactive: bool) -> None:
        card = _longest_answer_card(locale, proactive=proactive)
        assert len(card_to_plain_text(card)) <= MESSAGE_LIMIT

    def test_the_buttons_fit_one_row(self, locale: str, proactive: bool) -> None:
        view = card_actions_view(_longest_answer_card(locale, proactive=proactive))
        assert view is not None
        buttons = [item for item in view.children if isinstance(item, discord.ui.Button)]
        assert len(buttons) == MAX_CARD_ACTIONS <= ROW_BUTTON_LIMIT
        for button in buttons:
            assert 0 < len(button.label or "") <= min(BUTTON_LIMIT, BUTTON_LABEL_LIMIT)
            assert (button.url or "").startswith("https://discord.com/channels/")


class TestTheAnswerLook:
    def test_it_arranges_the_answer_without_changing_it(self) -> None:
        facts = [_fact(1, "Movie night is on Sunday."), _fact(2, "A poll picks the film.")]
        card = build_legacy_answer_card(
            "Movie night is **on Sunday**.",
            facts,
            question="When is movie night?",
            locale="en-US",
            channel_names={11: "events"},
        )
        assert card.kind is MessageKind.ANSWER
        assert card.top_line == f"{KIND_SYMBOLS[MessageKind.ANSWER]} When is movie night?"
        assert card.paragraphs == ("Movie night is **on Sunday**.",)
        assert card.sources[0].startswith("`1` [#events](https://discord.com/channels/")
        assert card.footer == t("answer_footer", "en-US")
        assert [a.label for a in card.actions] == ["Source 1", "Source 2"]

    def test_hostile_answer_and_fact_text_stay_inactive_in_every_style(self) -> None:
        facts = [_fact(1, HOSTILE)]
        card = build_legacy_answer_card(
            HOSTILE, facts, question=HOSTILE, locale="en-US", channel_names={11: HOSTILE}
        )
        assert _active(card.paragraphs[0]) == []
        embed = card_to_embed(card)
        assert _active(embed.description or "") == []
        for field in embed.fields:
            assert _active(field.value or "") == []
        texts = [
            item.content
            for item in card_to_layout_view(card).walk_children()
            if isinstance(item, discord.ui.TextDisplay)
        ]
        assert all(_active(text) == [] for text in texts)

    def test_a_fact_without_its_message_gets_no_button(self) -> None:
        facts = [_fact(1, "x", message_id=0), _fact(2, "y")]
        assert [a.label for a in source_actions(facts, "en-US")] == ["Source 2"]

    def test_no_cited_fact_means_no_sources_and_no_buttons(self) -> None:
        card = build_legacy_answer_card(
            "Answer.", [], question="q", locale="en-US", channel_names={}
        )
        assert card.sources == ()
        assert card.sources_label is None
        assert card_actions_view(card) is None

    def test_proactive_uses_its_own_label_and_no_colour_emoji(self) -> None:
        card = build_legacy_answer_card(
            "x", [_fact(1, "y")], question=None, locale="de", channel_names={}, proactive=True
        )
        assert (
            card.top_line
            == f"{KIND_SYMBOLS[MessageKind.PROACTIVE]} {t('proactive_card_label', 'de')}"
        )
        assert unapproved_symbols(card.top_line or "") == set()


# --- the preview: every new view in every locale --------------------------------


@pytest.mark.parametrize("locale", LOCALES)
class TestEveryNewViewInEveryLocale:
    def test_the_answer_look_samples_fit_and_draw_no_colour_emoji(self, locale: str) -> None:
        for sample in answer_look_samples(locale, guild_id=GUILD):
            embed = card_to_embed(sample.card)
            _embed_within_limits(embed, sample.caption)
            _layout_within_limits(card_to_layout_view(sample.card), sample.caption)
            chrome = " ".join(
                [embed.author.name or "", embed.footer.text or "", *(f.name for f in embed.fields)]
            )
            assert unapproved_symbols(chrome) == set(), sample.caption

    def test_the_card_look_samples_draw_no_colour_emoji_in_their_frame(self, locale: str) -> None:
        samples = card_look_samples(
            locale,
            guild_id=GUILD,
            now=datetime(2026, 10, 4, tzinfo=UTC),
            ask_caps=(10, 5, 25),
            dashboard_url=None,
        )
        for sample in samples:
            embed = card_to_embed(sample.card)
            _embed_within_limits(embed, sample.caption)
            assert embed.colour is not None
            assert embed.colour.value == ACCENT_COLORS[sample.card.kind]
            assert unapproved_symbols(embed.author.name or "") == set(), sample.caption
            assert unapproved_symbols(embed.footer.text or "") == set(), sample.caption

    def test_the_screens_fit_and_draw_no_colour_emoji(self, locale: str) -> None:
        for screen in screen_samples(locale, dashboard_url="https://example.com/d"):
            assert len(screen.title) <= EMBED_TITLE_LIMIT, screen.caption
            assert len(screen.description) <= EMBED_DESCRIPTION_LIMIT, screen.caption
            assert unapproved_symbols(screen.title + screen.description) == set(), screen.caption

    def test_every_new_label_fits_its_slot(self, locale: str) -> None:
        assert len(t("card_source_button", locale, number=10)) <= BUTTON_LIMIT
        assert len(t("pending_next_button", locale, count=10_000)) <= BUTTON_LIMIT
        assert len(t("welcome_setup_button", locale)) <= BUTTON_LIMIT

    def test_the_setup_and_welcome_texts_carry_no_colour_emoji(self, locale: str) -> None:
        for key in ("setup_result_complete", "setup_result_partial", "welcome_join_text"):
            assert unapproved_symbols(t(key, locale)) == set(), key


# --- settings ------------------------------------------------------------------------


class TestTheLookSwitches:
    def test_both_ship_classic(self) -> None:
        settings = _settings()
        assert settings.answer_look is MessageLook.CLASSIC
        assert settings.proactive_look is MessageLook.CLASSIC

    def test_they_read_card(self) -> None:
        settings = _settings(answer_look="card", proactive_look="card")
        assert settings.answer_look is MessageLook.CARD
        assert settings.proactive_look is MessageLook.CARD

    @pytest.mark.parametrize("value", ["", "Card ", "fancy", "v2"])
    def test_anything_else_is_refused_at_start(self, value: str) -> None:
        with pytest.raises(ValidationError):
            _settings(answer_look=value)


# --- the wiring -----------------------------------------------------------------------


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


async def _ask_legacy(
    conn: aiosqlite.Connection,
    model: TextEmbedding,
    *,
    answer: str = "Saturday at **18:00**.",
    grounding: GroundingOutcome = GroundingOutcome.GROUNDED,
    **overrides: object,
) -> dict[str, Any]:
    fact = await _add(conn, model, "The event starts on Saturday at 18:00.")
    result = SynthesisResult(answer=answer, used_fact_ids=[fact.id], answers_question=True)
    with (
        patch("lyvure.commands.ask.synthesize_answer", AsyncMock(return_value=result)),
        patch("lyvure.commands.ask.verify_answer_grounded", AsyncMock(return_value=grounding)),
        patch("lyvure.commands.ask.synthesize_contract_answer", _tripwire("v2")),
    ):
        interaction = _interaction(conn, model, _settings(**overrides))
        await _ask(interaction)
    return _sent(interaction)


class TestAnswerLookWiring:
    async def test_classic_sends_the_old_embed_and_no_buttons(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        sent = await _ask_legacy(conn, embedding_model)
        assert sent["embed"].description == "Saturday at **18:00**."
        assert sent["embed"].fields[0].value.startswith("https://discord.com/channels/")
        assert "view" not in sent

    async def test_card_sends_the_card_with_source_buttons_and_no_mentions(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        sent = await _ask_legacy(conn, embedding_model, answer_look="card")
        embed = sent["embed"]
        assert embed.description == "Saturday at **18:00**."
        assert embed.author.name.startswith(KIND_SYMBOLS[MessageKind.ANSWER])
        assert embed.fields[0].value.startswith("`1` [")
        assert sent["allowed_mentions"].everyone is False
        assert isinstance(sent["view"], discord.ui.View)

    async def test_card_in_the_container_style_carries_the_buttons_inside_the_layout(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        sent = await _ask_legacy(
            conn, embedding_model, answer_look="card", answer_card_style="container"
        )
        view = sent["view"]
        assert isinstance(view, discord.ui.LayoutView)
        assert any(isinstance(item, discord.ui.Button) for item in view.walk_children())

    @pytest.mark.parametrize(
        ("grounding", "key"),
        [
            (GroundingOutcome.UNGROUNDED, "ask_grounding_rejected"),
            (GroundingOutcome.CHECK_FAILED, "ask_grounding_unverified"),
        ],
    )
    async def test_a_refused_answer_is_the_same_honest_text_as_a_card(
        self,
        conn: aiosqlite.Connection,
        embedding_model: TextEmbedding,
        grounding: GroundingOutcome,
        key: str,
    ) -> None:
        sent = await _ask_legacy(conn, embedding_model, grounding=grounding, answer_look="card")
        assert t(key, "en-US") in sent["embed"].description
        assert sent["embed"].description.startswith(KIND_SYMBOLS[MessageKind.ERROR])

    async def test_nothing_recorded_is_a_card_too(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        interaction = _interaction(
            conn, embedding_model, _settings(answer_look="card", similarity_threshold=0.99)
        )
        with patch("lyvure.commands.ask.synthesize_answer", _tripwire("synthesis")):
            await _ask(interaction, "Completely unrelated?")
        assert t("ask_no_info", "en-US") in _sent(interaction)["embed"].description


class TestProactiveLookWiring:
    async def test_card_posts_the_card_with_buttons_and_mentions_disabled(
        self, conn: aiosqlite.Connection
    ) -> None:
        fact, message = await _proactive_setup(conn)
        legacy = SynthesisResult(
            answer="In #welcome. @everyone", used_fact_ids=[fact.id], answers_question=True
        )
        with (
            patch("lyvure.proactive.responder.synthesize_answer", AsyncMock(return_value=legacy)),
            patch(
                "lyvure.proactive.responder.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.GROUNDED),
            ),
            patch("lyvure.proactive.responder.synthesize_contract_answer", _tripwire("v2")),
        ):
            outcome = await _respond(conn, message, _settings(proactive_look="card"))
        assert outcome.posted is True
        kwargs = message.channel.send.await_args.kwargs
        assert kwargs["allowed_mentions"].everyone is False
        assert "@\u200beveryone" in kwargs["embed"].description
        assert kwargs["embed"].author.name.startswith(KIND_SYMBOLS[MessageKind.PROACTIVE])
        assert isinstance(kwargs["view"], discord.ui.View)

    async def test_a_failed_post_is_recorded_not_raised(self, conn: aiosqlite.Connection) -> None:
        fact, message = await _proactive_setup(conn)
        message.channel.send = AsyncMock(side_effect=discord.Forbidden(MagicMock(status=403), "no"))
        legacy = SynthesisResult(answer="x", used_fact_ids=[fact.id], answers_question=True)
        with (
            patch("lyvure.proactive.responder.synthesize_answer", AsyncMock(return_value=legacy)),
            patch(
                "lyvure.proactive.responder.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.GROUNDED),
            ),
        ):
            outcome = await _respond(conn, message, _settings(proactive_look="card"))
        assert outcome.posted is False


# --- /lyvure-help --------------------------------------------------------------------


def _help_interaction(*, manage: bool) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.locale = "de"
    interaction.guild_id = GUILD
    interaction.user = MagicMock()
    interaction.user.id = 7
    interaction.permissions = discord.Permissions(manage_guild=manage)
    interaction.client = MagicMock()
    interaction.client.settings = _settings()
    interaction.response = MagicMock()
    interaction.response.send_message = AsyncMock()
    interaction.response.is_done = MagicMock(return_value=False)
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock()
    return interaction


class TestHelp:
    @pytest.mark.parametrize("locale", LOCALES)
    def test_the_next_step_comes_before_the_reference(self, locale: str) -> None:
        for manage in (True, False):
            text = build_help_text(
                _settings(), locale=locale, can_manage=manage, dashboard_url=None
            )
            assert text.index(t("help_start_heading", locale)) < text.index("`/lyvure-ask`")

    async def test_an_admin_gets_the_setup_button_and_a_member_does_not(self) -> None:
        admin = _help_interaction(manage=True)
        await help_command.callback(admin)  # type: ignore[call-arg, arg-type]  # pyright: ignore
        assert isinstance(admin.response.send_message.await_args.kwargs["view"], HelpSetupView)
        member = _help_interaction(manage=False)
        await help_command.callback(member)  # type: ignore[call-arg, arg-type]  # pyright: ignore
        assert "view" not in member.response.send_message.await_args.kwargs

    @pytest.mark.parametrize(
        ("user_id", "guild_id", "manage"),
        [(8, GUILD, True), (7, GUILD + 1, True), (7, GUILD, False)],
    )
    async def test_the_button_refuses_anyone_else_elsewhere_or_without_the_permission(
        self, user_id: int, guild_id: int, manage: bool
    ) -> None:
        view = HelpSetupView(locale="de", invoker_id=7, guild_id=GUILD)
        press = _help_interaction(manage=manage)
        press.user.id = user_id
        press.guild_id = guild_id
        with patch("lyvure.commands.help.open_setup_wizard", _tripwire("wizard")):
            await view._open(press)
        assert press.response.send_message.await_args.kwargs["ephemeral"] is True

    async def test_the_button_opens_the_wizard_for_the_admin(self) -> None:
        view = HelpSetupView(locale="de", invoker_id=7, guild_id=GUILD)
        opened = AsyncMock()
        with patch("lyvure.commands.help.open_setup_wizard", opened):
            await view._open(_help_interaction(manage=True))
        opened.assert_awaited_once()


# --- /lyvure-setup --------------------------------------------------------------------


class TestSetupScreens:
    def test_progress_shows_the_reached_screens_as_solid_squares(self) -> None:
        assert progress_line(SetupStep.LEARN) == "■ □ □ □"
        assert progress_line(SetupStep.PROACTIVE) == "■ ■ ■ ■"

    def test_try_it_names_the_learning_channel_only_when_one_was_switched_on(self) -> None:
        learn = SetupChange(ChangeKind.EXTRACTION_ON, 55)
        with_learning = "\n".join(try_it_lines([learn], "en-US"))
        assert "<#55>" in with_learning and "/lyvure-pending" in with_learning
        without = "\n".join(try_it_lines([], "en-US"))
        assert "/lyvure-pending" not in without and "/lyvure-ask" in without

    def test_the_permission_fix_is_said_once_and_only_when_a_permission_is_missing(self) -> None:
        missing = [(ChannelProblem.MISSING_SEND_MESSAGES,), (ChannelProblem.MISSING_EMBED_LINKS,)]
        assert permission_fix_line(missing, "de") == t("setup_permission_fix", "de")
        assert permission_fix_line([(ChannelProblem.NOT_FOUND,)], "de") is None
        assert permission_fix_line([], "de") is None


# --- /lyvure-operator-preview samples:6d ------------------------------------------------


def _preview_interaction(locale: str) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.locale = locale
    interaction.guild_id = GUILD
    interaction.user = MagicMock()
    interaction.user.id = 1
    interaction.client = MagicMock()
    interaction.client.settings = _settings(billing_dashboard_url="https://example.com/d")
    interaction.response = MagicMock()
    interaction.response.defer = AsyncMock()
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock()
    return interaction


@pytest.mark.parametrize("locale", LOCALES)
@pytest.mark.parametrize("style", ["embed", "container"])
async def test_the_6d_preview_shows_every_new_view_within_the_limits(
    locale: str, style: str
) -> None:
    from discord import app_commands

    from lyvure.commands.operator import operator_preview_command

    interaction = _preview_interaction(locale)
    await operator_preview_command.callback(  # type: ignore[call-arg]  # pyright: ignore
        interaction,  # type: ignore[arg-type]
        app_commands.Choice(name=style, value=style),
        app_commands.Choice(name="6d", value="6d"),
    )
    calls = interaction.followup.send.await_args_list
    assert len(calls) == 1 + 4 + 5
    for index, call in enumerate(calls[1:], start=1):
        where = f"{locale} {style} {index}"
        assert call.kwargs["ephemeral"] is True, where
        assert call.kwargs["allowed_mentions"].everyone is False, where
        assert len(call.kwargs.get("content") or "") <= MESSAGE_LIMIT, where
        if "embed" in call.kwargs:
            _embed_within_limits(call.kwargs["embed"], where)
        else:
            _layout_within_limits(call.kwargs["view"], where)


async def test_the_default_preview_is_unchanged_by_the_6d_set() -> None:
    from discord import app_commands

    from lyvure.commands.operator import operator_preview_command

    interaction = _preview_interaction("en-US")
    await operator_preview_command.callback(  # type: ignore[call-arg]  # pyright: ignore
        interaction,  # type: ignore[arg-type]
        app_commands.Choice(name="embed", value="embed"),
    )
    assert interaction.followup.send.await_count == 1 + 13
