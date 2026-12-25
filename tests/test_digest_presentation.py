"""Summary limits, safe labels and deterministic omission counts."""

from __future__ import annotations

import re
from unittest.mock import patch

import discord
import pytest

from lyvure.answer_card import card_to_embed, card_to_layout_view
from lyvure.cards import build_digest_card
from lyvure.digest.formatter import build_digest_embed
from lyvure.i18n import SUPPORTED_LOCALES, t
from tests.test_digest_formatter import CHANNEL, WEEK, change, content, fact


def _units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _verify(embed: discord.Embed) -> None:
    fields = [str(field.value) for field in embed.fields]
    assert len(fields) <= 25
    assert all(0 < _units(value) <= 1024 for value in fields)
    texts = [embed.author.name, embed.title, embed.description, embed.footer.text, *fields]
    texts.extend(field.name for field in embed.fields)
    assert sum(_units(value) for value in texts if value) <= 6000
    assert _units(embed.description or "") <= 4096
    _verify_text("\n".join(fields))


def _verify_text(text: str) -> None:
    assert "\u202e" not in text and "\x00" not in text
    assert "@here" not in text and "@everyone" not in text
    assert "<@&777>" not in text and "[click](" not in text
    assert "https://example" not in text
    assert "https://discord.com/channels/" in text
    assert text.count("https://discord.com/") == len(
        re.findall(r"\]\(https://discord.com/channels/\d+/\d+/\d+\)", text)
    )


@pytest.mark.parametrize("locale", sorted(SUPPORTED_LOCALES))
@pytest.mark.parametrize("payload", ["🌌", "\\\\", "金曜日の夜", "회의"])
def test_full_fields_keep_whole_links_and_an_overflow_note(locale: str, payload: str) -> None:
    text = (
        "@here <@&777> [click](https://example.org) \x00\u202e@every\u200bone " + payload * 10_000
    )
    items = [fact(i, text) for i in range(25)]
    data = content(new_facts=items, milestones=items, changes=[change(f, f) for f in items])
    data.care_open = 12
    classic = build_digest_embed(data, locale=locale, interval_seconds=WEEK)
    card = build_digest_card(data, locale=locale, interval_label="7", channel_names={CHANNEL: text})
    _verify(classic)
    _verify(card_to_embed(card))
    blocks = [
        item.content
        for item in card_to_layout_view(card).walk_children()
        if isinstance(item, discord.ui.TextDisplay)
    ]
    assert sum(_units(block) for block in blocks) <= 4000
    rendered = "\n".join(blocks)
    _verify_text(rendered)
    assert "12" in rendered
    for field in classic.fields:
        value = str(field.value)
        assert (
            t("digest_more_items", locale, count=25 - value.count("https://discord.com/")) in value
        )


def test_a_redacted_source_does_not_link_to_the_guild_or_a_fake_message() -> None:
    redacted = fact(1, "Meet at the library.").model_copy(update={"message_id": 0})
    data = content(new_facts=[redacted])
    classic = build_digest_embed(data, locale="en-US", interval_seconds=WEEK)
    card = build_digest_card(data, locale="en-US", interval_label="weekly", channel_names={})
    for embed in (classic, card_to_embed(card)):
        assert "Meet at the library." in str(embed.to_dict())
        assert "discord.com" not in str(embed.to_dict())


def test_overflow_is_bounded_before_escaping_and_stops_at_a_word() -> None:
    sentence = "The event begins on Friday. " + "elephant " * 1200
    data = content(new_facts=[fact(i, sentence) for i in range(200)])
    with patch("lyvure.digest.formatter._fact_line", return_value="line") as line:
        classic = build_digest_embed(data, locale="en-US", interval_seconds=WEEK)
        assert line.call_count <= 10
        assert "190 more" in str(classic.fields[0].value)
    with patch("lyvure.cards._source_meta", return_value="source") as meta:
        card = build_digest_card(data, locale="en-US", interval_label="weekly", channel_names={})
        assert meta.call_count <= 10
        assert card.sections[0].hidden == 190
    classic = build_digest_embed(data, locale="en-US", interval_seconds=WEEK)
    assert "elephant…]" in str(classic.fields[0].value)
    assert card.sections[0].items[0].text.endswith("elephant…")


def test_supplementary_characters_do_not_double_the_wire_budget() -> None:
    items = [fact(i, "🌌" * 10000) for i in range(12)]
    data = content(new_facts=items, milestones=items, changes=[change(f, f) for f in items])
    _verify(build_digest_embed(data, locale="de", interval_seconds=WEEK))
    card = build_digest_card(data, locale="de", interval_label="7", channel_names={})
    _verify(card_to_embed(card))
    assert (
        sum(
            _units(item.content)
            for item in card_to_layout_view(card).walk_children()
            if isinstance(item, discord.ui.TextDisplay)
        )
        <= 4000
    )
