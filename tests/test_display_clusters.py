"""Summary limits refer to visible, normalized words and complete emoji."""

from __future__ import annotations

import pytest

from aura.display_safety import break_long_runs, summary_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("open    library downtown", "open…"),
        ("lobby   abcdefghi", "lobby…"),
        ("a b c d  longword", "a b c d…"),
        ("north   on friday", "north on…"),
        ("north\u202e   garden today", "north…"),
        ("north\u200b west wind", "north…"),
        ("north    west  building", "north…"),
    ],
)
def test_truncation_uses_collapsed_boundaries(text: str, expected: str) -> None:
    assert summary_text(text, 9) == expected


@pytest.mark.parametrize(
    "cluster", ["👩🏽‍🚒", "🏆\ufe0f", "e\u0301", "👨‍👨‍👧‍👦", "🇵🇱", "한", "か\u3099"]
)
def test_wrapping_and_shortening_keep_each_cluster(cluster: str) -> None:
    for position in range(1, len(cluster)):
        padding = "x" * (len(cluster) - position)
        body = padding + cluster + "next"
        assert break_long_runs(body, run=len(cluster)).startswith(padding + cluster + "\u200b")
        assert summary_text(body, len(cluster) + 1) == padding + "…"


def test_invalid_utf16_units_never_reach_discord() -> None:
    text = summary_text("a\ud800b\udfff", 20)
    assert text.encode("utf-8").decode() == text
    assert "a" in text and "b" in text


@pytest.mark.parametrize(
    "cluster", ["👩🏽‍🚒", "🏆\ufe0f", "e\u0301", "👨‍👨‍👧‍👦", "🇵🇱", "한", "か\u3099"]
)
def test_choice_cuts_fall_on_display_boundaries(cluster: str) -> None:
    from aura.commands.fact_lookup import choice_name
    from aura.db.models import FactStatus
    from aura.rendering import discord_units

    prefix = "#3 · "
    budget = 100 - discord_units(prefix) - 1
    for position in range(1, discord_units(cluster)):
        padding = "😇" + "x" * (budget - position - 2)
        assert (
            choice_name(3, padding + cluster + "end", FactStatus.ACTIVE) == prefix + padding + "…"
        )


def test_whitespace_is_collapsed_before_checking_for_omissions() -> None:
    assert summary_text("  north   on   ", 9) == "north on"


def test_pathological_clusters_do_not_trigger_unbounded_work() -> None:
    assert summary_text("a" + "\u0301" * 10_000, 30) == "…"
    assert summary_text("\u200b" * 10_000, 30) == "…"
    assert break_long_runs("🇯🇵" * 100, run=5).split("\u200b")[0] == "🇯🇵" * 3
