"""Stufe 6d's web additions: the /lyvure-ask example, the history chain, the review keys.

The pure queue order of the review inbox runs through node as shipped, as the
other frontend modules do; everything else is read out of the components and
catalogues, because these are promises a browser would never report as
broken: the example always says it is one, a shortcut never fires inside a
text field or with a modifier, and every new word exists in every language.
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
LIB: Final = FRONTEND / "lib"
LOCALES: Final = LIB / "locales"
ASK_DEMO: Final = FRONTEND / "components" / "landing" / "AskDemo.tsx"
ASK_DEMO_STYLES: Final = FRONTEND / "components" / "landing" / "AskDemo.module.css"
HERO: Final = FRONTEND / "components" / "landing" / "Hero.tsx"
FACT_DETAIL: Final = FRONTEND / "components" / "knowledge" / "FactDetail.tsx"
REVIEW_VIEW: Final = FRONTEND / "components" / "knowledge" / "ReviewView.tsx"
KNOWLEDGE_STYLES: Final = FRONTEND / "components" / "knowledge" / "knowledge.module.css"
REVIEW_QUEUE: Final = LIB / "reviewQueue.ts"

# Buttons that sit in one row with others at 320 px.
SHORT_LABELS: Final = {"review_skip_button": 24, "demo_card_example": 16, "demo_card_kind": 24}

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _catalogue(locale_file: Path) -> dict[str, str]:
    catalogue: dict[str, str] = json.loads(locale_file.read_text(encoding="utf-8"))
    return catalogue


def _locale_files() -> list[Path]:
    return sorted(LOCALES.glob("*.json"))


def _demo_keys() -> set[str]:
    return set(re.findall(r"\"(demo_\w+)\"", ASK_DEMO.read_text(encoding="utf-8")))


def _review_order(tmp_path: Path, candidate_ids: list[int], skipped: list[int]) -> list[int]:
    source = REVIEW_QUEUE.read_text(encoding="utf-8")
    tmp_path.joinpath("reviewQueue.ts").write_text(source, encoding="utf-8")
    tmp_path.joinpath("knowledgeShapes.ts").write_text("export {};\n", encoding="utf-8")
    candidates = [{"id": candidate_id} for candidate_id in candidate_ids]
    tmp_path.joinpath("main.mjs").write_text(
        'const queue = await import("./reviewQueue.ts");\n'
        f"const order = queue.reviewOrder({json.dumps(candidates)}, {json.dumps(skipped)});\n"
        "console.log(JSON.stringify(order.map((candidate) => candidate.id)));\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        ["node", "main.mjs"], capture_output=True, text=True, cwd=tmp_path, timeout=60, check=False
    )
    assert completed.returncode == 0, completed.stderr
    order: list[int] = json.loads(completed.stdout.strip().splitlines()[-1])
    return order


def _skip(tmp_path: Path, skipped: list[int], candidate_id: int) -> list[int]:
    tmp_path.joinpath("reviewQueue.ts").write_text(
        REVIEW_QUEUE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    tmp_path.joinpath("knowledgeShapes.ts").write_text("export {};\n", encoding="utf-8")
    tmp_path.joinpath("main.mjs").write_text(
        'const queue = await import("./reviewQueue.ts");\n'
        f"console.log(JSON.stringify(queue.skipCandidate({json.dumps(skipped)}, {candidate_id})));\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        ["node", "main.mjs"], capture_output=True, text=True, cwd=tmp_path, timeout=60, check=False
    )
    assert completed.returncode == 0, completed.stderr
    result: list[int] = json.loads(completed.stdout.strip().splitlines()[-1])
    return result


class TestTheAskExample:
    def test_it_sits_in_the_hero(self) -> None:
        assert "<AskDemo demo={demo} />" in HERO.read_text(encoding="utf-8")

    def test_it_says_twice_that_it_is_an_example(self) -> None:
        source = ASK_DEMO.read_text(encoding="utf-8")
        assert 'translate("demo_label")' in source
        assert 'translate("demo_card_example")' in source
        for locale_file in _locale_files():
            catalogue = _catalogue(locale_file)
            assert catalogue["demo_card_example"] in catalogue["demo_label"], locale_file.stem

    def test_every_key_exists_in_every_locale(self) -> None:
        keys = _demo_keys()
        assert len(keys) >= 20
        for locale_file in _locale_files():
            missing = keys - set(_catalogue(locale_file))
            assert not missing, (locale_file.stem, sorted(missing))

    def test_its_texts_carry_no_link_no_mention_and_no_markup(self) -> None:
        for locale_file in _locale_files():
            for key, value in _catalogue(locale_file).items():
                if not key.startswith("demo_"):
                    continue
                assert "://" not in value and "www." not in value, (locale_file.stem, key)
                assert "@" not in value and "<" not in value, (locale_file.stem, key)
                assert "**" not in value and "`" not in value, (locale_file.stem, key)

    def test_it_renders_text_only_and_reaches_nothing(self) -> None:
        source = ASK_DEMO.read_text(encoding="utf-8")
        for forbidden in ("dangerouslySetInnerHTML", "innerHTML", "fetch(", "http", "setInterval"):
            assert forbidden not in source

    def test_its_dates_are_fixed_days(self) -> None:
        source = ASK_DEMO.read_text(encoding="utf-8")
        assert "Date.now" not in source and "new Date()" not in source
        days = re.findall(r'"(\d{4}-\d{2}-\d{2}T\d\d:\d\d:00Z)"', source)
        assert days == ["2026-05-14T18:04:00Z", "2026-05-12T09:15:00Z"]
        assert 'timeZone: "UTC"' in source
        assert "source: null" in source and 'translate("demo_gap")' in source

    def test_switching_never_moves_the_page(self) -> None:
        css = ASK_DEMO_STYLES.read_text(encoding="utf-8")
        assert re.search(r"\.stack > \*\s*\{[^}]*grid-area:\s*1\s*/\s*1", css)
        assert re.search(
            r'\[aria-hidden="true"\]:is\(.message, .result, .waiting\)\s*\{\s*visibility: hidden;',
            css,
        )

    def test_the_hidden_cards_are_hidden_from_assistive_technology(self) -> None:
        source = ASK_DEMO.read_text(encoding="utf-8")
        assert source.count("aria-hidden={i !== index}") == 2
        assert "aria-hidden={step < 2}" in source
        assert "aria-pressed={i === step}" in source
        assert "showModal()" in source and 'aria-haspopup="dialog"' in source

    @pytest.mark.parametrize(("key", "limit"), sorted(SHORT_LABELS.items()))
    def test_labels_stay_short_in_every_locale(self, key: str, limit: int) -> None:
        for locale_file in _locale_files():
            assert len(_catalogue(locale_file)[key]) <= limit, locale_file.stem


class TestTheHistoryChain:
    def test_every_step_says_its_place_and_what_it_replaced(self) -> None:
        source = FACT_DETAIL.read_text(encoding="utf-8")
        assert '"knowledge_history_step"' in source
        assert '"knowledge_history_replaced"' in source
        assert '"knowledge_history_replaced_undated"' in source

    def test_a_missing_replacement_day_is_not_invented(self) -> None:
        source = FACT_DETAIL.read_text(encoding="utf-8")
        assert "previous.superseded_at === null" in source

    def test_the_arrow_is_decoration(self) -> None:
        source = FACT_DETAIL.read_text(encoding="utf-8")
        assert '<span className={styles.replacedArrow} aria-hidden="true" />' in source


class TestTheReviewKeys:
    def test_a_shortcut_never_fires_with_a_modifier_a_repeat_or_in_a_text_field(self) -> None:
        source = REVIEW_VIEW.read_text(encoding="utf-8")
        for guard in (
            "event.altKey",
            "event.ctrlKey",
            "event.metaKey",
            "event.repeat",
            "isComposing",
            '"INPUT"',
            '"TEXTAREA"',
            '"SELECT"',
            "isContentEditable",
        ):
            assert guard in source

    def test_the_keys_listen_on_the_candidate_only(self) -> None:
        source = REVIEW_VIEW.read_text(encoding="utf-8")
        assert "onKeyDown={onCandidateKey}" in source
        assert "addEventListener" not in source

    def test_a_contradiction_still_needs_its_second_step(self) -> None:
        source = REVIEW_VIEW.read_text(encoding="utf-8")
        handler = source[source.index("const onCandidateKey") :]
        handler = handler[: handler.index("\n  };\n")]
        assert "askConfirm()" in handler
        second_step = handler[handler.index("if (confirmStep) {") :]
        second_step = second_step[: second_step.index("\n      return;\n    }")]
        assert "REVIEW_KEYS.confirm && contradiction" in second_step
        assert '"escape"' in second_step

    def test_the_second_step_offers_no_key_its_buttons_do_not(self) -> None:
        """Only "confirm" and "cancel" are on screen there; discard and skip are not."""
        source = REVIEW_VIEW.read_text(encoding="utf-8")
        handler = source[source.index("const onCandidateKey") :]
        second_step = handler[handler.index("if (confirmStep) {") :]
        second_step = second_step[: second_step.index("\n      return;\n    }")]
        assert "REVIEW_KEYS.discard" not in second_step
        assert "REVIEW_KEYS.skip" not in second_step

    def test_no_shortcut_acts_while_a_decision_is_out_or_review_is_off(self) -> None:
        source = REVIEW_VIEW.read_text(encoding="utf-8")
        assert "if (!canAct || deciding || !isShortcut(event))" in source

    def test_the_hint_is_left_out_without_a_keyboard(self) -> None:
        css = KNOWLEDGE_STYLES.read_text(encoding="utf-8")
        assert re.search(
            r"@media \(hover: none\) and \(pointer: coarse\)\s*\{\s*\.keys\s*\{\s*display: none;",
            css,
        )

    def test_the_progress_line_is_decoration_next_to_its_words(self) -> None:
        source = REVIEW_VIEW.read_text(encoding="utf-8")
        assert '<div className={styles.progressTrack} aria-hidden="true">' in source
        assert '"review_progress"' in source


@needs_node
class TestTheReviewQueue:
    def test_nothing_skipped_keeps_the_backends_order(self, tmp_path: Path) -> None:
        assert _review_order(tmp_path, [5, 3, 9], []) == [5, 3, 9]

    def test_skipped_candidates_go_last_in_the_order_they_were_skipped(
        self, tmp_path: Path
    ) -> None:
        assert _review_order(tmp_path, [1, 2, 3, 4], [3, 1]) == [2, 4, 3, 1]

    def test_a_skipped_id_no_longer_listed_is_ignored(self, tmp_path: Path) -> None:
        assert _review_order(tmp_path, [1, 2], [99, 1]) == [2, 1]

    def test_every_candidate_appears_exactly_once(self, tmp_path: Path) -> None:
        order = _review_order(tmp_path, list(range(1, 51)), [7, 7, 3, 50])
        assert sorted(order) == list(range(1, 51))

    def test_an_empty_queue_stays_empty(self, tmp_path: Path) -> None:
        assert _review_order(tmp_path, [], [1, 2]) == []

    def test_skipping_again_moves_the_candidate_to_the_end(self, tmp_path: Path) -> None:
        assert _skip(tmp_path, [4, 5, 6], 4) == [5, 6, 4]
