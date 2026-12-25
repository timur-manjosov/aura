"""The dashboard's server cards: names shown safely, searched forgivingly, labels that fit.

lib/displayText.ts and lib/api.ts's `guildInitial` run through node as
shipped, the same way test_frontend_api_client.py runs the API client. The
source checks pin what a card may and may not render.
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
GUILD_CARD: Final = FRONTEND / "components" / "dashboard" / "GuildCard.tsx"
DASHBOARD_PAGE: Final = FRONTEND / "app" / "page.tsx"
SOURCE_SUFFIXES: Final = {".ts", ".tsx", ".mjs", ".css"}

# Labels that sit next to a mark, in a badge or on a button: they must stay
# short in every language or they wrap a card's header at 320 px.
SHORT_LABEL_KEYS: Final = (
    "guild_status_present",
    "guild_status_absent",
    "guilds_count",
    "guilds_filter_label",
    "guild_name_fallback",
    "control_open_source_link",
    "control_open_source_title",
    "footer_repository_note",
    "setup_nav_link",
)
MAX_SHORT_LABEL_LENGTH: Final = 40

# Every absolute URL the frontend's own source may name. Anything else would
# be a request (or a link) to a host nobody reviewed.
ALLOWED_URL_PREFIXES: Final = (
    # The site's own origin, for absolute Open Graph URLs; never fetched.
    "https://aura.timurmanjosov.com",
    "https://cdn.discordapp.com",
    "https://github.com/timur-manjosov/aura",
    "https://discord.com/oauth2/authorize",
    "http://127.0.0.1:",
    "http://backend:",
)
URL: Final = re.compile(r"https?://[^\s\"'`)<>]+")

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def run_module(directory: Path, module: str, expression: str) -> object:
    script = (
        f'const m = await import("./{module}");process.stdout.write(JSON.stringify({expression}));'
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        cwd=directory,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture
def lib_dir(tmp_path: Path) -> Path:
    api_source = (LIB / "api.ts").read_text(encoding="utf-8")
    (tmp_path / "api.ts").write_text(
        api_source.replace('from "./apiShapes";', 'from "./apiShapes.ts";'), encoding="utf-8"
    )
    for name in ("apiShapes.ts", "displayText.ts"):
        shutil.copy(LIB / name, tmp_path / name)
    return tmp_path


def clean(
    directory: Path, raw: object, fallback: str = "FALLBACK", limit: int | None = None
) -> str:
    arguments = f"{json.dumps(raw)}, {json.dumps(fallback)}"
    if limit is not None:
        arguments += f", {limit}"
    value = run_module(directory, "displayText.ts", f"m.cleanDisplayText({arguments})")
    assert isinstance(value, str)
    return value


@needs_node
class TestCleanDisplayText:
    @pytest.mark.parametrize(
        "raw",
        [
            "\u202eevil\u202c",
            "\u2066evil\u2069",
            "e\u200bv\u200di\u200cl",
            "evil\u2028",
            "\x00evil\x07",
            "\ufeffevil",
        ],
    )
    def test_invisible_and_control_characters_are_removed(self, lib_dir: Path, raw: str) -> None:
        assert clean(lib_dir, raw) == "evil"

    def test_markup_is_kept_as_text(self, lib_dir: Path) -> None:
        """React escapes it; removing it would only make a real name unrecognisable."""
        assert clean(lib_dir, "<img src=x onerror=alert(1)>") == "<img src=x onerror=alert(1)>"

    def test_whitespace_runs_collapse(self, lib_dir: Path) -> None:
        assert clean(lib_dir, "  a \n\t b  ") == "a b"

    @pytest.mark.parametrize("raw", ["", "   ", "\u202e\u200b", None, 42, {"name": "x"}])
    def test_nothing_usable_gives_the_fallback(self, lib_dir: Path, raw: object) -> None:
        assert clean(lib_dir, raw) == "FALLBACK"

    def test_length_is_cut_by_code_points_never_inside_a_surrogate_pair(
        self, lib_dir: Path
    ) -> None:
        result = clean(lib_dir, "🎮" * 150)
        assert result == "🎮" * 100

    def test_a_custom_limit_applies(self, lib_dir: Path) -> None:
        assert clean(lib_dir, "abcdef", limit=3) == "abc"

    def test_right_to_left_letters_are_kept(self, lib_dir: Path) -> None:
        assert clean(lib_dir, "שרת עברי") == "שרת עברי"


@needs_node
class TestMatchesFilter:
    @pytest.mark.parametrize(
        ("name", "query", "expected"),
        [
            ("Aura Test Lab", "", True),
            ("Aura Test Lab", "   ", True),
            ("Aura Test Lab", "test", True),
            ("Aura Test Lab", "TEST", True),
            ("Aura Test Lab", "lab x", False),
            ("Ｆｕｌｌｗｉｄｔｈ", "fullwidth", True),
            ("Café", "café", True),
            ("Server", "\u202eser", True),
            ("Server", ".*", False),
            ("日本語サーバー", "サーバー", True),
        ],
    )
    def test_it_matches_as_a_reader_expects(
        self, lib_dir: Path, name: str, query: str, expected: bool
    ) -> None:
        result = run_module(
            lib_dir, "displayText.ts", f"m.matchesFilter({json.dumps(name)}, {json.dumps(query)})"
        )
        assert result is expected


@needs_node
class TestGuildInitial:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("lyvure", "L"),
            ("éclair", "É"),
            ("e\u0301clair", "E\u0301"),
            ("\u0301combining first", "C"),
            ("🎮 Gaming", "🎮"),
            ("👨\u200d👩\u200d👧 family", "👨\u200d👩\u200d👧"),
            ("  ...  ", "?"),
            ("", "?"),
            ("日本", "日"),
            ("- 42 crew", "4"),
        ],
    )
    def test_it_is_one_whole_grapheme(self, lib_dir: Path, name: str, expected: str) -> None:
        assert run_module(lib_dir, "api.ts", f"m.guildInitial({json.dumps(name)})") == expected


class TestTheCardRendersSafely:
    def test_the_name_is_isolated_for_bidirectional_text(self) -> None:
        source = GUILD_CARD.read_text(encoding="utf-8")
        assert "<bdi>{shownName}</bdi>" in source
        assert "cleanDisplayText(name, fallbackName)" in source

    def test_a_broken_icon_falls_back_to_the_initial(self) -> None:
        source = GUILD_CARD.read_text(encoding="utf-8")
        assert "onError={() => setIconFailed(true)}" in source
        assert "naturalWidth === 0" in source

    def test_icons_load_lazily_and_send_no_referrer(self) -> None:
        source = GUILD_CARD.read_text(encoding="utf-8")
        assert 'loading="lazy"' in source
        assert 'referrerPolicy="no-referrer"' in source

    def test_no_server_or_user_id_is_rendered_as_text(self) -> None:
        for path in (GUILD_CARD, DASHBOARD_PAGE):
            source = path.read_text(encoding="utf-8")
            assert not re.search(r">\s*\{[^}]*\.id\}", source), path.name

    def test_nothing_in_the_frontend_injects_raw_html(self) -> None:
        offenders = [
            path.relative_to(FRONTEND).as_posix()
            for directory in ("app", "components", "lib")
            for path in (FRONTEND / directory).rglob("*.tsx")
            if "dangerouslySetInnerHTML" in path.read_text(encoding="utf-8")
        ]
        assert offenders == []


class TestNoUnreviewedHost:
    def test_the_frontend_names_only_known_hosts(self) -> None:
        found = {
            (path.relative_to(FRONTEND).as_posix(), url)
            for directory in ("app", "components", "lib")
            for path in (FRONTEND / directory).rglob("*")
            if path.suffix in SOURCE_SUFFIXES
            for url in URL.findall(path.read_text(encoding="utf-8"))
        }
        found |= {
            ("next.config.mjs", url)
            for url in URL.findall((FRONTEND / "next.config.mjs").read_text(encoding="utf-8"))
        }
        unknown = sorted(
            (source, url) for source, url in found if not url.startswith(ALLOWED_URL_PREFIXES)
        )
        assert unknown == []


class TestLabelsFitInEveryLanguage:
    @pytest.mark.parametrize("locale", sorted(path.stem for path in LOCALES.glob("*.json")))
    def test_short_labels_stay_short(self, locale: str) -> None:
        catalogue = json.loads((LOCALES / f"{locale}.json").read_text(encoding="utf-8"))
        too_long = {
            key: catalogue[key]
            for key in SHORT_LABEL_KEYS
            if len(catalogue[key]) > MAX_SHORT_LABEL_LENGTH
        }
        assert too_long == {}

    @pytest.mark.parametrize("locale", sorted(path.stem for path in LOCALES.glob("*.json")))
    def test_licence_texts_name_the_licence_exactly(self, locale: str) -> None:
        catalogue = json.loads((LOCALES / f"{locale}.json").read_text(encoding="utf-8"))
        for key in (
            "control_open_source_title",
            "control_open_source_body",
            "footer_repository_note",
        ):
            assert "AGPL-3.0-only" in catalogue[key], key


class TestFormFieldsHaveAVisibleEdge:
    def test_no_field_border_uses_a_decorative_line_token(self) -> None:
        """The gold line tokens reach about 2:1; a field's edge needs 3:1 (WCAG 1.4.11)."""
        offenders = []
        for path in (FRONTEND / "app").rglob("*.css"):
            offenders += field_border_offenders(path)
        for path in (FRONTEND / "components").rglob("*.css"):
            offenders += field_border_offenders(path)
        assert offenders == []


def field_border_offenders(path: Path) -> list[str]:
    css = re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    offenders = []
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        if not re.search(r"\binput\b|\.select\b|textarea", selector):
            continue
        for declaration in body.split(";"):
            name, _, value = declaration.partition(":")
            if (
                name.strip().startswith("border")
                and "--color-line" in value
                and ":focus" not in selector
            ):
                offenders.append(f"{path.name}: {selector.strip()}")
    return offenders
