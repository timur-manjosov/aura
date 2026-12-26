"""The offline Discord export and the brand constraints shared across bot surfaces."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Final

from lyvure.glyphs import is_emoji

_ROOT: Final = Path(__file__).resolve().parents[1]
_BRAND: Final = _ROOT / "docs/brand"
_BOT: Final = _ROOT / "src/lyvure"


def test_discord_uploads_match_the_manifest_and_the_full_square_icon() -> None:
    entries = json.loads((_BRAND / "manifest.json").read_text(encoding="utf-8"))
    mapped = (_BRAND / "IMAGE-MAPPING.md").read_text(encoding="utf-8")
    uploads = {
        _ROOT / "assets" / row["file"] for row in entries if row["file"].startswith("discord/")
    }
    folder = _ROOT / "assets/discord"
    assert uploads == set(folder.glob("*.png"))
    assert all(path.name.startswith("lyvure-") and path.name in mapped for path in uploads)
    assert (folder / "lyvure-avatar-1024.png").read_bytes() == (
        _BRAND / "png/lyvure-dark-1024.png"
    ).read_bytes()


def test_every_embed_has_an_explicit_accent() -> None:
    """Catch classic command embeds that would otherwise use Discord's default."""
    for module in _BOT.rglob("*.py"):
        tree = ast.parse(module.read_text(encoding="utf-8"))
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and ast.unparse(call.func) == "discord.Embed":
                assert any(kw.arg in {"color", "colour"} for kw in call.keywords), (
                    module,
                    call.lineno,
                )


def test_discord_catalogues_use_text_symbols_in_every_language() -> None:
    """Member content stays outside this check, including any emoji it contains."""
    for path in (_BOT / "i18n/locales").glob("*.json"):
        templates = json.loads(path.read_text(encoding="utf-8"))
        for key, value in templates.items():
            assert not any(is_emoji(c) for c in value), (path.stem, key)
