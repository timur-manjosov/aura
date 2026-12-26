"""Stufe 6q.6. First paint, public metadata, product copy and server routing."""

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


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_first_paint_uses_only_an_explicit_dark_choice() -> None:
    """Execute the actual head script before there is a body or a React runtime."""
    source = read(COMPONENTS / "site/ThemeHead.tsx")
    script = re.search(r"const BOOTSTRAP = `([^`]+)`;", source)
    assert script and "${" not in script[1]
    result = subprocess.run(
        [
            "node",
            "-e",
            """
const boot = new Function("document", "localStorage", process.argv[1]);
const results = [null, "light", "dark", "Dark", "blocked"].map(choice => {
  const keys = [], tags = [], dataset = {};
  const document = { documentElement: { dataset }, createElement: tag => ({ tag }),
                     head: { appendChild: meta => tags.push(meta) } };
  boot(document, { getItem(key) {
    keys.push(key);
    if (choice === "blocked") throw new Error();
    return choice;
  }});
  return [keys, dataset, tags];
});
console.log(JSON.stringify(results));
""",
            script[1],
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    for row, theme in zip(
        json.loads(result.stdout), ["light", "light", "dark", "light", "light"], strict=True
    ):
        color = "#080F10" if theme == "dark" else "#F1F7F5"
        assert row == [
            ["lyvure.theme"],
            {"theme": theme},
            [{"tag": "meta", "name": "theme-color", "content": color}],
        ]
    for file in ("layout.tsx", "global-error.tsx"):
        shell = read(FRONTEND / "app" / file)
        assert shell.index("<ThemeHead />") < shell.index("<body")
        assert 'data-theme="light"' in shell


def test_metadata_is_public_and_the_provider_owns_the_document_title() -> None:
    layout = read(FRONTEND / "app/layout.tsx")
    assert 'metadataBase: new URL("https://lyvure.app")' in layout
    assert 'siteName: "Lyvure"' in layout
    assert "robots: { index: false, follow: false }" in layout
    assert 'card: "summary_large_image"' in layout
    titles = [
        path
        for folder in (COMPONENTS, FRONTEND / "app")
        for path in folder.rglob("*.tsx")
        if "<title>" in read(path)
    ]
    assert titles == [COMPONENTS / "i18n/LocaleProvider.tsx"]
    assert 'translate("meta_title")' in read(titles[0])


def test_web_copy_uses_current_name_and_commands_in_every_locale() -> None:
    for path in (FRONTEND / "lib/locales").glob("*.json"):
        catalogue = json.loads(read(path))
        assert catalogue["app_name"] == "Lyvure"
        assert all("Lyvure" in catalogue[key] for key in ("meta_title", "image_alt_social"))
        for key, text in catalogue.items():
            assert not re.search(r"Aura|/aura-|\b(?:Aury|Aurze|Aurą|Aurę)\b", text), (
                path.stem,
                key,
            )
            assert all(
                command.startswith("/lyvure-") for command in re.findall(r"/[a-z]+-[a-z]+", text)
            ), key


def test_overview_is_optional_and_reads_only_the_requested_server() -> None:
    route = read(COMPONENTS / "setup/SetupRoute.tsx")
    assert 'isGuildSection(raw) ? raw : "setup"' in route
    assert 'case "overview":' in route
    assert "<ServerOverview key={guild} guildId={guild}" in route
    overview = read(COMPONENTS / "dashboard/ServerOverview.tsx")
    assert sorted(re.findall(r"\b(fetch\w+)\(guildId\b", overview)) == [
        "fetchCandidatePage",
        "fetchDataOverview",
        "fetchSetupView",
    ]
    assert "not_authenticated" in overview
    for part in ("data", "review", "setup"):
        assert f'page.{part}.kind === "error"' in overview
    assert 'value ?? "—"' in overview
    assert "?? 0" not in overview
    for file in ("app/page.tsx", "components/setup/SetupOverview.tsx"):
        directory = read(FRONTEND / file)
        assert "useGuildList" in directory and "compact={list.compact}" in directory
        assert "fetchSetupView(" not in directory
