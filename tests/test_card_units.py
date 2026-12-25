"""The wire budgets apply after escaping, including on fallback transports."""

from __future__ import annotations

import re
from typing import Final

import discord
import pytest

from lyvure.answer_card import (
    PLAIN_MESSAGE_LIMIT,
    AnswerCard,
    build_fact_list_card,
    card_to_embed,
    card_to_layout_view,
    card_to_plain_text,
    compose_description,
)
from lyvure.cards import build_digest_card, build_legacy_answer_card
from lyvure.rendering import discord_units, inline_fact_text, shorten
from lyvure.theme import (
    COMPONENTS_V2_COMPONENT_LIMIT,
    COMPONENTS_V2_TEXT_LIMIT,
    DESCRIPTION_MAX_CHARS,
    EMBED_AUTHOR_NAME_LIMIT,
    EMBED_DESCRIPTION_LIMIT,
    EMBED_FIELD_VALUE_LIMIT,
    EMBED_TOTAL_LIMIT,
    LEAD_MAX_CHARS,
    MAX_POINTS,
    MAX_SOURCES,
    POINT_MAX_CHARS,
    MessageKind,
)
from tests.test_answer_card import _card, _fact
from tests.test_cards import _digest

_FAMILY: Final = "👩‍👩‍👦"
_TEXT: Final = "📅"
_CONTROLS: Final = "\u202e@every\u200bone @here <@&123> [menu](./file) \u2066"
_IDS: Final = 110_000_000_000_000_000


def _sample(kind: str) -> AnswerCard:
    rows = [_fact(i, _CONTROLS + _FAMILY * 2000, _IDS + i) for i in range(1, MAX_SOURCES + 1)]
    question = _TEXT * 1000
    names = {row.channel_id: _TEXT * 80 for row in rows}
    if kind == "legacy":
        return build_legacy_answer_card(
            _FAMILY * 1600, rows, question=question, locale="ja", channel_names=names
        )
    if kind == "list":
        return build_fact_list_card(MessageKind.LIMIT, "Limit", rows, question=question)
    if kind == "digest":
        return build_digest_card(
            _digest(new=rows, milestones=rows),
            locale="ko",
            interval_label="24h",
            channel_names=names,
        )
    assert kind == "v2"
    return _card(
        rows,
        question=question,
        channel_names=names,
        lead=_TEXT * LEAD_MAX_CHARS,
        points=[{"text": _TEXT * POINT_MAX_CHARS, "facts": [i + 1]} for i in range(MAX_POINTS)],
    )


def test_shorten_keeps_the_last_cluster_whole_in_both_budgets() -> None:
    exact = "a" + _FAMILY
    assert shorten(exact, discord_units(exact)) == exact
    assert shorten(exact + "x", discord_units(exact)) == "a…"
    assert shorten("a" + "\u0301" * 10_000, 12) == "…"
    assert "\u200d…" not in inline_fact_text("xx" + _FAMILY * 800)


@pytest.mark.parametrize("kind", ["v2", "list", "legacy", "digest"])
def test_plain_fallback_keeps_the_citations_it_shows_whole(kind: str) -> None:
    card = _sample(kind)
    text = card_to_plain_text(card)
    assert discord_units(text) <= PLAIN_MESSAGE_LIMIT
    assert not any(s in text for s in ("@everyone", "@here", "\u202e", "\u2066", "<@&123>"))
    assert len(re.findall(r"(?<!\\)\]\(", text)) == len(
        re.findall(r"(?<!\\)\]\(https://discord\.com/channels/\d+/\d+/\d+\)", text)
    )
    if kind == "v2":
        assert card.checked_points and all(bullet in text for bullet in card.bullets)
    if kind == "list":
        assert card.bullets and all(bullet in text for bullet in card.bullets)


@pytest.mark.parametrize("kind", ["v2", "list", "legacy", "digest"])
def test_embed_has_room_for_the_entire_displayed_answer_and_its_sources(kind: str) -> None:
    card = _sample(kind)
    embed = card_to_embed(card)
    assert discord_units(embed.author.name or "") <= EMBED_AUTHOR_NAME_LIMIT
    assert discord_units(embed.description or "") <= EMBED_DESCRIPTION_LIMIT
    fields: list[str] = []
    for field in embed.fields:
        assert field.name is not None and field.value is not None
        assert discord_units(field.value) <= EMBED_FIELD_VALUE_LIMIT
        fields.extend((field.name, field.value))
    parts = [embed.author.name, embed.description, embed.footer.text, *fields]
    assert sum(discord_units(part) for part in parts if part) <= EMBED_TOTAL_LIMIT
    assert all(any(line in part for part in fields) for line in card.sources)
    if kind in {"list", "v2"}:
        assert embed.description == compose_description(card, notes_as_subtext=False)
        assert discord_units(embed.description) <= DESCRIPTION_MAX_CHARS


@pytest.mark.parametrize("kind", ["v2", "list", "legacy", "digest"])
def test_components_allow_supplementary_characters_in_both_caption_and_body(kind: str) -> None:
    card = _sample(kind)
    view = card_to_layout_view(card, caption=_TEXT * 25)
    items = list(view.walk_children())
    texts = [item.content for item in items if isinstance(item, discord.ui.TextDisplay)]
    assert sum(map(discord_units, texts)) <= COMPONENTS_V2_TEXT_LIMIT
    assert len(items) <= COMPONENTS_V2_COMPONENT_LIMIT
    if kind in {"list", "v2"}:
        assert compose_description(card, notes_as_subtext=True) in texts
    if kind == "v2":
        assert all(any(line in part for part in texts) for line in card.sources)


def test_placeholder_and_local_discord_text_are_valid_utf8() -> None:
    raw = "before\ud800\u0000after"
    assert inline_fact_text(raw).encode("utf-8").decode() == "before� after"
    card = _card([_fact(1)], question=raw, channel_names={501: raw})
    assert "before� after" in card_to_plain_text(card)


def test_preview_label_yields_to_the_actual_answer() -> None:
    card = _sample("v2")
    caption = _TEXT * (COMPONENTS_V2_TEXT_LIMIT // 2)
    view = card_to_layout_view(card, caption=caption)
    values = [
        item.content for item in view.walk_children() if isinstance(item, discord.ui.TextDisplay)
    ]
    assert sum(map(discord_units, values)) <= COMPONENTS_V2_TEXT_LIMIT
    assert compose_description(card, notes_as_subtext=True) in values
