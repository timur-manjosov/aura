"""Stufe 6e's web redesign: promises the new pages make that no browser reports.

Each test reads the shipped components and catalogues (or runs a pure helper
through node as shipped, as the other frontend tests do): the pricing names
three plans and no amount, every example says it is one, a moving scene stops
off screen and is hidden from assistive technology, a name from Discord is
cleaned before the header shows it, and a hidden hint in a scrolling row never
widens the page.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Final

import pytest

FRONTEND: Final = Path(__file__).resolve().parents[2] / "frontend"
COMPONENTS: Final = FRONTEND / "components"
LOCALES: Final = FRONTEND / "lib" / "locales"
LANDING: Final = COMPONENTS / "landing"
PRICING: Final = LANDING / "PricingSection.tsx"
LANDING_PAGE: Final = LANDING / "LandingPage.tsx"
DISTILL_SCENE: Final = LANDING / "DistillScene.tsx"
HERO: Final = LANDING / "Hero.tsx"
SETUP_SHELL: Final = COMPONENTS / "setup" / "SetupShell.tsx"
SITE_HEADER_STYLES: Final = COMPONENTS / "site" / "SiteHeader.module.css"
GUILD_CARD: Final = COMPONENTS / "dashboard" / "GuildCard.tsx"
GUILD_LIST_TOOLS: Final = COMPONENTS / "dashboard" / "GuildListTools.tsx"
PLAN_VIEW: Final = COMPONENTS / "plan" / "PlanView.tsx"
SETUP_NOW: Final = COMPONENTS / "setup" / "SetupNow.tsx"

PLAN_KEYS: Final = ("free", "pro", "pro_plus")
LANDING_STORY: Final = (
    "Hero",
    "ProblemSection",
    "HowSection",
    "MomentsSection",
    "ChangeSection",
    "ControlSection",
    "PricingSection",
    "ClosingSection",
)
# A digit next to a currency sign or code, in either order: an amount.
CURRENCY_AMOUNT: Final = re.compile(
    r"(?:[$€£¥₩₺]|R\$|zł|USD|EUR|TL)\s*\d|\d[\d.,]*\s*(?:[$€£¥₩₺]|R\$|zł|USD|EUR|TL|円|원)"
)

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _catalogues() -> dict[str, dict[str, str]]:
    return {path.stem: json.loads(_read(path)) for path in sorted(LOCALES.glob("*.json"))}


def _source_files() -> list[Path]:
    return [
        path
        for folder in ("app", "components", "lib")
        for path in FRONTEND.joinpath(folder).rglob("*")
        if path.suffix in {".ts", ".tsx", ".json", ".css"}
    ]


class TestPricing:
    def test_the_landing_page_offers_exactly_the_three_plans(self) -> None:
        source = _read(PRICING)
        for plan in PLAN_KEYS:
            assert f'key: "{plan}"' in source
        assert len(re.findall(r'key: "(\w+)"', source)) == len(PLAN_KEYS)

    def test_every_plan_title_and_intro_exists_in_every_language(self) -> None:
        for locale, catalogue in _catalogues().items():
            for plan in PLAN_KEYS:
                for part in ("title", "intro"):
                    assert catalogue.get(f"pricing_{plan}_{part}", "").strip(), (locale, plan, part)

    def test_no_pricing_text_names_an_amount(self) -> None:
        for locale, catalogue in _catalogues().items():
            for key, text in catalogue.items():
                if key.startswith(("pricing_", "closing_", "plan_pro_plus_item_")):
                    assert CURRENCY_AMOUNT.search(text) is None, (locale, key, text)


class TestLandingStory:
    def test_the_sections_tell_problem_solution_proof_trust_plans_way_in(self) -> None:
        source = _read(LANDING_PAGE)
        positions = [source.index(f"<{section} />") for section in LANDING_STORY]
        assert positions == sorted(positions)


class TestExamples:
    def test_the_distill_scene_is_hidden_from_assistive_technology_and_captioned(self) -> None:
        source = _read(DISTILL_SCENE)
        assert 'aria-hidden="true"' in source
        assert 'translate("distill_caption")' in source
        assert 'translate("hero_record_label")' in source

    def test_the_hero_record_is_labelled_as_an_example(self) -> None:
        assert 'translate("hero_record_label")' in _read(HERO)

    def test_every_example_label_says_invented_in_english_and_german(self) -> None:
        catalogues = _catalogues()
        assert "invented" in catalogues["en-US"]["hero_record_label"].lower()
        assert "erfunden" in catalogues["de"]["hero_record_label"].lower()
        assert "invented" in catalogues["en-US"]["distill_caption"].lower()
        assert "erfunden" in catalogues["de"]["distill_caption"].lower()


class TestMotion:
    def test_the_distill_scene_pauses_off_screen_and_lets_go_of_its_observer(self) -> None:
        source = _read(DISTILL_SCENE)
        assert "new IntersectionObserver(" in source
        assert "observer.disconnect()" in source
        assert 'typeof IntersectionObserver === "undefined"' in source

    def test_the_overview_staggers_only_the_first_cards(self) -> None:
        source = _read(GUILD_CARD)
        assert re.search(r"const MAX_STAGGERED_CARDS = \d+;", source)
        assert "Math.min(order, MAX_STAGGERED_CARDS)" in source

    def test_the_usage_meter_moves_with_a_transform_and_is_decorative(self) -> None:
        source = _read(PLAN_VIEW)
        assert '<div className={styles.usageTrack} aria-hidden="true">' in source
        assert "transform: `scaleX(${usageShare(" in source


class TestNamesFromDiscord:
    def test_the_account_name_in_the_header_is_cleaned_and_bounded(self) -> None:
        source = _read(SETUP_SHELL)
        assert "cleanDisplayText(user.global_name ?? user.username" in source
        assert re.search(r"const MAX_ACCOUNT_NAME_LENGTH = \d+;", source)

    def test_what_applies_now_isolates_channel_names(self) -> None:
        assert "<bdi>{row.value}</bdi>" in _read(SETUP_NOW)


class TestLayout:
    def test_a_hidden_hint_in_the_scrolling_header_row_stays_inside_its_link(self) -> None:
        styles = _read(SITE_HEADER_STYLES)
        link_rule = re.search(r"\n\.link \{(.*?)\n\}", styles, re.DOTALL)
        assert link_rule is not None
        assert "position: relative;" in link_rule.group(1)


class TestOverview:
    def test_area_links_name_their_server(self) -> None:
        source = _read(GUILD_CARD)
        assert "aria-describedby={headingId}" in source
        assert "useId()" in source

    def test_long_server_lists_come_in_pages_and_get_a_filter(self) -> None:
        source = _read(GUILD_LIST_TOOLS)
        page_size = re.search(r"export const GUILD_PAGE_SIZE = (\d+);", source)
        filter_from = re.search(r"export const GUILD_FILTER_MIN_COUNT = (\d+);", source)
        assert page_size is not None and filter_from is not None
        assert 0 < int(filter_from.group(1)) <= int(page_size.group(1))


class TestRemovedText:
    def test_the_untrue_phase_notice_is_gone_everywhere(self) -> None:
        for path in _source_files():
            assert "phase_notice" not in _read(path), path


@needs_node
class TestUsageShare:
    @pytest.mark.parametrize(
        ("used", "limit", "expected"),
        [
            ("0", "100", 0),
            ("25", "100", 0.25),
            ("100", "100", 1),
            ("250", "100", 1),
            ("-5", "100", 0),
            ("5", "0", 0),
            ("5", "-1", 0),
            ("NaN", "100", 0),
            ("5", "Infinity", 0),
            ("Infinity", "100", 0),
        ],
    )
    def test_the_share_stays_between_zero_and_one(
        self, tmp_path: Path, used: str, limit: str, expected: float
    ) -> None:
        source = _read(PLAN_VIEW)
        function = re.search(r"function usageShare\(.*?\n\}\n", source, re.DOTALL)
        assert function is not None
        tmp_path.joinpath("main.ts").write_text(
            f"{function.group(0)}\nconsole.log(JSON.stringify(usageShare({used}, {limit})));\n",
            encoding="utf-8",
        )
        result = subprocess.run(
            ["node", str(tmp_path / "main.ts")],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        assert json.loads(result.stdout) == expected
