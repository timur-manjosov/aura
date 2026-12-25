"""No link from a fact, a candidate or a model answer is ever clickable in the classic looks.

The Stufe 6d card looks already passed member-written text through
`lyvure.display_safety`; the classic looks -- the live default -- and the
moderator views did not. A member could word a message so that a masked link,
a raw address or an invite landed in a fact or a candidate, and Lyvure's own
message then showed it as a link. These tests feed the same hostile text the
Stufe 6d tests use through every one of those paths and assert that nothing
active survives, that Discord's limits hold even for text that is all
escapable characters, and that ordinary text still reads as before.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest
from fastembed import TextEmbedding

from lyvure.answer_card import build_answer_card, card_to_embed
from lyvure.answer_contract import LEAD_MAX_CHARS, POINT_MAX_CHARS
from lyvure.cards import build_legacy_answer_card, legacy_answer_markdown
from lyvure.commands.data_admin import forget_command
from lyvure.commands.links import _build_link_embed
from lyvure.commands.pending import _build_candidate_embed
from lyvure.db.models import Fact, FactStatus
from lyvure.db.pending_facts import (
    FactCategory,
    PendingFact,
    PendingFactStatus,
    SupersessionRelationship,
)
from lyvure.db.repository import init_schema
from lyvure.digest.builder import DigestChange
from lyvure.digest.formatter import _change_line
from lyvure.digest.formatter import _fact_line as digest_fact_line
from lyvure.display_safety import defuse_links
from lyvure.grounding import GroundingOutcome
from lyvure.onboarding.formatter import _fact_line as onboarding_fact_line
from lyvure.proactive.responder import _build_proactive_embed
from lyvure.rendering import ITEM_TEXT_LIMIT, inline_fact_text
from lyvure.synthesis import SynthesisResult
from lyvure.theme import EMBED_DESCRIPTION_LIMIT
from tests.test_answer_v2_paths import (
    _add,
    _ask,
    _contract_for,
    _interaction,
    _proactive_setup,
    _respond,
    _sent,
    _settings,
    _tripwire,
)
from tests.test_design_6d import HOSTILE, _active

GUILD: Final = 900000000000000001
FIELD_VALUE_LIMIT: Final = 1024

# The shapes a member would actually use, one per line, so the prose path sees
# each at the start of a line too.
HOSTILE_LINES: Final = (
    "[Rules](https://evil.example/rules)\n"
    "https://evil.example/claim\n"
    "<https://evil.example/hidden>\n"
    "discord.gg/evil and discordapp.com/invite/evil and dsc.gg/evil\n"
    "www.evil.example\n"
    "HTTPS://EVIL.EXAMPLE/upper\n"
    "steam://open/evil\n"
    "[x](<https://evil.example>)\n"
    "@everyone <@123> <t:1700000000:R>\n" + HOSTILE
)


def _fact(number: int, content: str) -> Fact:
    return Fact(
        id=number,
        guild_id=GUILD,
        channel_id=11,
        message_id=number,
        content=content,
        embedding=b"",
        status=FactStatus.ACTIVE,
        created_at=datetime(2026, 9, 1, 12, 0, tzinfo=UTC),
    )


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


class TestTheSharedFunctions:
    @pytest.mark.parametrize("text", [HOSTILE, HOSTILE_LINES, HOSTILE_LINES.upper()])
    def test_a_fact_line_label_has_nothing_active(self, text: str) -> None:
        assert _active(inline_fact_text(text)) == []

    def test_a_fact_line_label_cannot_end_its_link_early(self) -> None:
        label = inline_fact_text("a] (https://evil.example) [b")
        line = f"[{label}](https://discord.com/channels/1/2/3)"
        assert _active(line) == []
        assert "\\]" in label and "\\[" in label

    def test_a_fact_line_label_cut_never_ends_in_a_lone_backslash(self) -> None:
        label = inline_fact_text("[" * (ITEM_TEXT_LIMIT * 2))
        assert not label.endswith("\\")
        assert _active(f"[{label}](https://discord.com/channels/1/2/3)") == []

    def test_a_fact_line_label_of_only_invisible_characters_is_a_placeholder(self) -> None:
        assert inline_fact_text("\u200b\u202e\ufeff \n") == "…"

    def test_a_fact_line_label_keeps_ordinary_text_readable(self) -> None:
        assert inline_fact_text("Raid night is Friday at 20:00.") == (
            "Raid night is Friday at 20:00."
        )

    @pytest.mark.parametrize("text", [HOSTILE, HOSTILE_LINES])
    def test_a_legacy_answer_has_nothing_active(self, text: str) -> None:
        assert _active(legacy_answer_markdown(text)) == []

    @pytest.mark.parametrize("character", ["[", "\\", "*", "<", "`", "a"])
    def test_a_legacy_answer_of_any_length_fits_an_embed_description(self, character: str) -> None:
        shown = legacy_answer_markdown(character * (EMBED_DESCRIPTION_LIMIT * 2))
        assert 0 < len(shown) <= EMBED_DESCRIPTION_LIMIT

    def test_a_legacy_answer_keeps_emphasis_and_ordinary_text(self) -> None:
        assert legacy_answer_markdown("Saturday at **18:00**.") == "Saturday at **18:00**."

    def test_an_empty_legacy_answer_is_never_blank(self) -> None:
        assert legacy_answer_markdown(" \n\u200b ") == "…"

    def test_the_card_and_the_classic_look_show_the_same_answer_text(self) -> None:
        card = build_legacy_answer_card(
            HOSTILE_LINES, [_fact(1, HOSTILE)], question="q", locale="en-US", channel_names={}
        )
        assert card.paragraphs == (legacy_answer_markdown(HOSTILE_LINES),)

    def test_defuse_links_is_one_function_in_both_modules(self) -> None:
        from lyvure import rendering

        assert defuse_links is rendering.defuse_links


class TestClassicAnswers:
    async def test_ask_classic_embed_shows_no_link_from_the_answer(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        fact = await _add(conn, embedding_model, "The rules are at https://evil.example/rules.")
        result = SynthesisResult(
            answer=HOSTILE_LINES, used_fact_ids=[fact.id], answers_question=True
        )
        with (
            patch("lyvure.commands.ask.synthesize_answer", AsyncMock(return_value=result)),
            patch(
                "lyvure.commands.ask.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.GROUNDED),
            ),
            patch("lyvure.commands.ask.synthesize_contract_answer", _tripwire("v2")),
        ):
            interaction = _interaction(conn, embedding_model, _settings())
            await _ask(interaction)
        embed = _sent(interaction)["embed"]
        assert _active(embed.description) == []
        assert len(embed.description) <= EMBED_DESCRIPTION_LIMIT
        # The sources stay code-built permalinks, the only links in the message.
        assert embed.fields[0].value.startswith("https://discord.com/channels/")

    async def test_proactive_classic_post_shows_no_link_from_the_answer(
        self, conn: aiosqlite.Connection
    ) -> None:
        fact, message = await _proactive_setup(conn)
        result = SynthesisResult(
            answer=HOSTILE_LINES, used_fact_ids=[fact.id], answers_question=True
        )
        with (
            patch("lyvure.proactive.responder.synthesize_answer", AsyncMock(return_value=result)),
            patch(
                "lyvure.proactive.responder.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.GROUNDED),
            ),
            patch("lyvure.proactive.responder.synthesize_contract_answer", _tripwire("v2")),
        ):
            outcome = await _respond(conn, message, _settings())
        assert outcome.posted is True
        embed = message.channel.send.await_args.kwargs["embed"]
        assert _active(embed.description) == []

    def test_proactive_embed_with_an_oversized_answer_fits(self) -> None:
        result = SynthesisResult(answer="[" * 10_000, used_fact_ids=[1], answers_question=True)
        embed = _build_proactive_embed(result, [_fact(1, HOSTILE)], "en-US")
        assert 0 < len(embed.description or "") <= EMBED_DESCRIPTION_LIMIT

    async def test_the_free_fact_list_shows_no_link_from_a_fact(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        from lyvure.commands.ask import _fact_list_embed

        embed = _fact_list_embed("Note.", [_fact(1, HOSTILE_LINES), _fact(2, HOSTILE)])
        assert _active(embed.description or "") == []


class TestDigestAndOnboarding:
    def test_digest_lines_show_no_link_from_a_fact(self) -> None:
        change = DigestChange(
            previous=_fact(1, HOSTILE_LINES),
            current=_fact(2, HOSTILE),
            changed_at=datetime(2026, 9, 2, tzinfo=UTC),
            collapsed_steps=0,
        )
        assert _active(digest_fact_line(_fact(3, HOSTILE_LINES))) == []
        assert _active(_change_line(change, "en-US")) == []

    def test_onboarding_line_shows_no_link_from_a_fact(self) -> None:
        assert _active(onboarding_fact_line(_fact(1, HOSTILE_LINES))) == []


class TestModeratorViews:
    async def test_pending_shows_no_link_from_candidate_fact_or_reasoning(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        similar = await _add(conn, embedding_model, HOSTILE_LINES)
        candidate = PendingFact(
            id=7,
            guild_id=GUILD,
            channel_id=11,
            message_id=99,
            content=HOSTILE_LINES + "x" * 5000,
            embedding=b"",
            category=FactCategory.RULE,
            status=PendingFactStatus.PENDING,
            similar_fact_id=similar.id,
            similar_fact_score=0.9,
            relationship=SupersessionRelationship.CONTRADICTION,
            relationship_reasoning=HOSTILE_LINES,
            created_at=datetime(2026, 9, 1, tzinfo=UTC),
        )
        embed = await _build_candidate_embed(conn, candidate, remaining=1, locale="en-US")
        assert _active(embed.description or "") == []
        assert len(embed.description or "") <= EMBED_DESCRIPTION_LIMIT
        for field in embed.fields:
            assert _active(field.value or "") == [], field.name
            assert len(field.value or "") <= FIELD_VALUE_LIMIT
        # The source field is still the code-built permalink to the message.
        assert any(
            (field.value or "").startswith(f"https://discord.com/channels/{GUILD}/11/99")
            for field in embed.fields
        )

    def test_link_confirmation_shows_no_link_from_a_fact(self) -> None:
        embed = _build_link_embed(_fact(1, HOSTILE_LINES), _fact(2, "[" * 5000), "en-US")
        for field in embed.fields:
            assert _active(field.value or "") == []
            assert len(field.value or "") <= FIELD_VALUE_LIMIT

    async def test_forget_confirmation_shows_no_link_from_a_fact(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        fact = await _add(conn, embedding_model, HOSTILE_LINES)
        interaction = MagicMock()
        interaction.locale = "en-US"
        interaction.guild_id = fact.guild_id
        interaction.client.db = conn
        interaction.client.settings = _settings()
        interaction.response.send_message = AsyncMock()
        interaction.original_response = AsyncMock()
        with patch("lyvure.commands.data_admin.ForgetFactView", MagicMock()):
            await forget_command.callback(interaction, fact.id)  # type: ignore[call-arg, arg-type]  # pyright: ignore
        embed = interaction.response.send_message.await_args.kwargs["embed"]
        assert _active(embed.description or "") == []


_ONE_LINE: Final = (
    "[Rules](https://evil.example/rules) discord.gg/evil www.evil.example "
    "<https://evil.example/x> @everyone <@123> HTTPS://EVIL.EXAMPLE " + "Z" * 400
)


class TestV2Card:
    def test_lead_points_and_gaps_show_no_link(self) -> None:
        fact = _fact(1, HOSTILE)
        answer = _contract_for(
            fact,
            lead=_ONE_LINE[:LEAD_MAX_CHARS],
            points=[{"text": _ONE_LINE[:POINT_MAX_CHARS], "facts": [1]}],
            not_covered_topics=["evil example"],
        )
        card = build_answer_card(
            answer, [fact], question="q", locale="en-US", channel_names={11: "general"}
        )
        embed = card_to_embed(card)
        assert _active(embed.description or "") == []
        for field in embed.fields:
            assert _active(field.value or "") == []
