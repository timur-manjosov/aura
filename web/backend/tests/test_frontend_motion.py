"""The frontend's motion rules, read out of its stylesheets and components.

docs/DESIGN.md, "Motion", makes promises that a browser would never report as
broken: a reader who asked for less motion sees none, only `opacity` and
`transform` move, the hero scene is short and pauses off screen, decoration is
hidden from assistive technology. A design change can quietly break any of
them, so each is checked here against the files themselves.

The CSS reader is deliberately small: it removes comments and walks the
braces, remembering which at-rules enclose each declaration. That is enough
for the plain CSS this frontend writes (no nesting, no preprocessor).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

FRONTEND: Final = Path(__file__).resolve().parents[2] / "frontend"
GLOBAL_STYLESHEET: Final = FRONTEND / "app" / "globals.css"
CHAIN_STYLESHEET: Final = FRONTEND / "components" / "landing" / "KnowledgeChain.module.css"
CHAIN_COMPONENT: Final = FRONTEND / "components" / "landing" / "KnowledgeChain.tsx"
DECORATIVE_SVG_COMPONENTS: Final = (
    CHAIN_COMPONENT,
    FRONTEND / "components" / "brand" / "CipherStrip.tsx",
)

NO_PREFERENCE: Final = re.compile(r"@media\s*\(\s*prefers-reduced-motion\s*:\s*no-preference\s*\)")
REDUCE: Final = re.compile(r"@media\s*\(\s*prefers-reduced-motion\s*:\s*reduce\s*\)")
MOTION_PROPERTIES: Final = {
    "animation",
    "animation-name",
    "animation-duration",
    "animation-iteration-count",
    "transition",
    "transition-property",
    "transition-duration",
    "transition-delay",
    "animation-delay",
}
ANIMATABLE: Final = {"opacity", "transform"}
TIMING_WORDS: Final = {
    "ease",
    "ease-in",
    "ease-out",
    "ease-in-out",
    "linear",
    "infinite",
    "alternate",
    "both",
    "forwards",
    "backwards",
    "none",
    "normal",
    "reverse",
    "alternate-reverse",
    "paused",
    "running",
}
MAX_SCENE_CYCLE_SECONDS: Final = 12.0


@dataclass(frozen=True)
class Declaration:
    file: Path
    selector: str
    property: str
    value: str
    at_rules: tuple[str, ...]


def stylesheets() -> list[Path]:
    return sorted(
        path
        for path in [
            *FRONTEND.joinpath("app").rglob("*.css"),
            *FRONTEND.joinpath("components").rglob("*.css"),
        ]
    )


def strip_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)


def blocks(css: str) -> list[tuple[tuple[str, ...], str, str]]:
    """Return (enclosing headers, own header, body) for every innermost block."""
    found: list[tuple[tuple[str, ...], str, str]] = []
    stack: list[str] = []
    header_start = 0
    body_start = 0
    for index, character in enumerate(css):
        if character == "{":
            stack.append(css[header_start:index].strip())
            body_start = index + 1
            header_start = index + 1
        elif character == "}":
            header = stack.pop()
            body = css[body_start:index]
            if "{" not in body and "}" not in body and body.strip():
                found.append((tuple(stack), header, body))
            header_start = index + 1
            body_start = index + 1
        elif character == ";" and not stack:
            header_start = index + 1
    return found


def declarations(path: Path) -> list[Declaration]:
    css = strip_comments(path.read_text(encoding="utf-8"))
    result = []
    for enclosing, header, body in blocks(css):
        for raw in body.split(";"):
            if ":" not in raw:
                continue
            name, value = raw.split(":", 1)
            result.append(
                Declaration(path, header, name.strip().lower(), " ".join(value.split()), enclosing)
            )
    return result


def keyframes(path: Path) -> dict[str, list[Declaration]]:
    found: dict[str, list[Declaration]] = {}
    for declaration in declarations(path):
        for at_rule in declaration.at_rules:
            if at_rule.startswith("@keyframes"):
                found.setdefault(at_rule.split()[1], []).append(declaration)
    return found


def all_declarations() -> list[Declaration]:
    return [declaration for path in stylesheets() for declaration in declarations(path)]


def is_inside(declaration: Declaration, pattern: re.Pattern[str]) -> bool:
    return any(pattern.search(at_rule) for at_rule in declaration.at_rules)


def is_keyframe_step(declaration: Declaration) -> bool:
    return any(at_rule.startswith("@keyframes") for at_rule in declaration.at_rules)


def seconds(value: str) -> float:
    if value.endswith("ms"):
        return float(value[:-2]) / 1000
    assert value.endswith("s"), value
    return float(value[:-1])


class TestTheReader:
    def test_it_finds_the_motion_it_must_police(self) -> None:
        """A reader that silently finds nothing would pass every check below."""
        motion = [d for d in all_declarations() if d.property in MOTION_PROPERTIES]
        assert len(motion) >= 10
        assert len(keyframes(CHAIN_STYLESHEET)) >= 5


class TestReducedMotionTurnsEverythingOff:
    def test_the_global_backstop_removes_every_animation_and_transition(self) -> None:
        backstop = {
            (d.property, d.value)
            for d in declarations(GLOBAL_STYLESHEET)
            if is_inside(d, REDUCE) and "".join(d.selector.split()) == "*,*::before,*::after"
        }
        assert ("animation", "none !important") in backstop
        assert ("transition", "none !important") in backstop

    def test_every_animation_and_transition_sits_in_a_no_preference_query(self) -> None:
        offenders = [
            f"{d.file.relative_to(FRONTEND)}: {d.selector} {{ {d.property}: {d.value} }}"
            for d in all_declarations()
            if d.property in MOTION_PROPERTIES
            and not is_keyframe_step(d)
            and not is_inside(d, NO_PREFERENCE)
            and not (is_inside(d, REDUCE) and d.value.startswith("none"))
        ]
        assert offenders == []

    def test_smooth_scrolling_is_turned_off_too(self) -> None:
        reduced = {
            (d.selector, d.property, d.value)
            for d in declarations(GLOBAL_STYLESHEET)
            if is_inside(d, REDUCE)
        }
        assert ("html", "scroll-behavior", "auto") in reduced


class TestOnlyOpacityAndTransformMove:
    @pytest.mark.parametrize("path", stylesheets(), ids=lambda path: path.name)
    def test_keyframes_change_only_opacity_and_transform(self, path: Path) -> None:
        for name, steps in keyframes(path).items():
            changed = {step.property for step in steps}
            assert changed <= ANIMATABLE, (name, changed - ANIMATABLE)

    def test_transitions_name_only_opacity_and_transform(self) -> None:
        for declaration in all_declarations():
            if declaration.property not in {"transition", "transition-property"}:
                continue
            for part in declaration.value.split(","):
                assert part.split()[0] in ANIMATABLE | {"none"}, declaration

    @pytest.mark.parametrize("path", stylesheets(), ids=lambda path: path.name)
    def test_every_animation_name_is_defined_in_its_own_file(self, path: Path) -> None:
        """A CSS module renames its keyframes; a name defined elsewhere never matches."""
        defined = set(keyframes(path)) | {"none"}
        for declaration in declarations(path):
            if declaration.property == "animation-name":
                used = {declaration.value}
            elif declaration.property == "animation":
                used = {
                    token
                    for token in declaration.value.replace(",", " ").split()
                    if token not in TIMING_WORDS
                    and token != "!important"
                    and not re.fullmatch(r"[\d.]+m?s", token)
                    and not token.startswith(("var(", "calc(", "cubic-bezier("))
                }
            else:
                continue
            assert used <= defined, (declaration.selector, used - defined)


class TestTheKnowledgeChainScene:
    def test_one_cycle_is_shorter_than_twelve_seconds(self) -> None:
        durations = [
            seconds(d.value)
            for d in declarations(CHAIN_STYLESHEET)
            if d.property == "animation-duration"
        ]
        assert durations
        assert all(0 < duration <= MAX_SCENE_CYCLE_SECONDS for duration in durations)

    def test_it_pauses_off_screen(self) -> None:
        source = CHAIN_COMPONENT.read_text(encoding="utf-8")
        assert "IntersectionObserver" in source
        assert "observer.disconnect()" in source
        paused = [
            d
            for d in declarations(CHAIN_STYLESHEET)
            if d.property == "animation-play-state" and d.value == "paused"
        ]
        assert paused and all('data-playing="false"' in d.selector for d in paused)

    def test_its_base_styles_are_the_end_state(self) -> None:
        """With reduced motion the base styles show: the old fact superseded, the new one linked."""
        base = {
            (d.selector, d.property): d.value
            for d in declarations(CHAIN_STYLESHEET)
            if not d.at_rules
        }
        assert base[(".replacedFill", "opacity")] == "0"
        assert base[(".oldLink", "opacity")] == "0"
        assert (".newFact", "opacity") not in base
        assert (".successorLink", "opacity") not in base

    def test_its_box_is_reserved_before_it_paints(self) -> None:
        reserved = {
            d.value
            for d in declarations(CHAIN_STYLESHEET)
            if d.selector == ".scene" and d.property == "aspect-ratio"
        }
        assert reserved == {"560 / 140"}
        assert 'viewBox="0 0 560 140"' in CHAIN_COMPONENT.read_text(encoding="utf-8")


class TestDecorationIsHiddenFromAssistiveTechnology:
    @pytest.mark.parametrize("path", DECORATIVE_SVG_COMPONENTS, ids=lambda path: path.name)
    def test_every_svg_is_aria_hidden(self, path: Path) -> None:
        source = path.read_text(encoding="utf-8")
        svg_tags = re.findall(r"<svg\b[^>]*>", source, flags=re.DOTALL)
        assert svg_tags
        assert all('aria-hidden="true"' in tag for tag in svg_tags)

    def test_the_scene_says_in_words_what_it_shows(self) -> None:
        assert "<figcaption" in CHAIN_COMPONENT.read_text(encoding="utf-8")
