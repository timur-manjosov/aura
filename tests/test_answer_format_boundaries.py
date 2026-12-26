"""The import boundaries of the v2 answer format, asserted statically (by AST).

The design (P4) places the new modules carefully:

* `lyvure.theme` is constants at the bottom of the graph: it imports nothing from
  lyvure.
* `lyvure.answer_contract` reaches the model but no Discord, database or retrieval
  module; `lyvure.answer_check` the same.
* `lyvure.answer_card` renders: it imports Discord's types but no LLM client, no
  database, no retrieval, no grounding.
* Only the two answering triggers (/lyvure-ask and the proactive responder) and
  the operator preview use the model-calling part of the format (the contract
  and the check). Since P5 the digest, onboarding, /lyvure-plan and the command
  notices also render through `lyvure.answer_card` -- via `lyvure.cards` and
  `lyvure.card_delivery` -- but only the renderer: no package outside the two
  answering triggers imports the contract or the check, and the digest and
  onboarding import no model-calling module at all, so they stay free of LLM
  calls. Extraction, backfill, retrieval, billing and the database layer import
  none of the format.
* The legacy grounding check (`lyvure.grounding`) and the legacy synthesis
  (`lyvure.synthesis`) import nothing of the new format: the legacy path does not
  depend on it at all.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parent.parent / "src" / "lyvure"
_NEW_MODULES = frozenset(
    {"lyvure.answer_contract", "lyvure.answer_card", "lyvure.answer_check", "lyvure.theme"}
)
_LLM_CLIENTS = frozenset({"litellm", "openai", "anthropic"})


def _imports(path: Path) -> Iterator[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            yield node.module


def _module_name(path: Path) -> str:
    return "lyvure." + ".".join(path.relative_to(_SRC).with_suffix("").parts)


def _files_importing_new_modules() -> set[str]:
    found = set()
    for path in _SRC.rglob("*.py"):
        name = _module_name(path)
        if name in _NEW_MODULES:
            continue
        if any(module in _NEW_MODULES for module in _imports(path)):
            found.add(name)
    return found


def test_the_theme_imports_nothing_from_lyvure() -> None:
    assert not [m for m in _imports(_SRC / "theme.py") if m == "lyvure" or m.startswith("lyvure.")]


@pytest.mark.parametrize("module", ["answer_contract.py", "answer_check.py"])
def test_the_model_calling_modules_reach_no_discord_database_or_retrieval(module: str) -> None:
    imported = set(_imports(_SRC / module))

    assert not {m for m in imported if m == "discord" or m.startswith("discord.")}
    assert not {
        m
        for m in imported
        if m.startswith(("lyvure.db.repository", "lyvure.retrieval", "aiosqlite"))
    }


def test_the_renderer_reaches_no_model_database_retrieval_or_grounding() -> None:
    imported = set(_imports(_SRC / "answer_card.py"))

    assert not imported & _LLM_CLIENTS
    assert not {
        m for m in imported if m.startswith(("lyvure.retrieval", "lyvure.grounding", "aiosqlite"))
    }
    assert not {m for m in imported if m.startswith("lyvure.db.") and m != "lyvure.db.models"}


_MODEL_CALLING_MODULES = frozenset({"lyvure.answer_contract", "lyvure.answer_check"})
_LEGACY_MODEL_CALLING_MODULES = frozenset(
    {
        "lyvure.synthesis",
        "lyvure.grounding",
        "lyvure.variants_service",
        "lyvure.extraction.distiller",
    }
)


def test_only_the_answering_triggers_and_the_preview_use_the_new_format() -> None:
    # Classic embeds share the palette, without importing answer logic.
    assert set(_imports(_SRC / "glyphs.py")) & _NEW_MODULES == {"lyvure.theme"}
    assert _files_importing_new_modules() == {
        "lyvure.glyphs",
        "lyvure.commands.ask",
        "lyvure.commands.operator",
        "lyvure.commands.preview_samples",
        "lyvure.proactive.responder",
        # P5: the card looks of the other message families, renderer only.
        "lyvure.cards",
        "lyvure.card_delivery",
        "lyvure.commands.notices",
        # Stufe 6a: the plan refusal's card look names its message kind.
        "lyvure.commands.plan",
    }


def test_only_the_answering_triggers_reach_the_contract_or_the_check() -> None:
    reaching = set()
    for path in _SRC.rglob("*.py"):
        name = _module_name(path)
        if name in _NEW_MODULES:
            continue
        if set(_imports(path)) & _MODEL_CALLING_MODULES:
            reaching.add(name)
    assert reaching == {
        "lyvure.commands.ask",
        "lyvure.commands.preview_samples",
        "lyvure.proactive.responder",
    }


@pytest.mark.parametrize("package", ["extraction", "backfill", "retrieval", "billing", "db"])
def test_no_other_path_imports_the_new_format(package: str) -> None:
    for path in (_SRC / package).rglob("*.py"):
        assert not set(_imports(path)) & _NEW_MODULES, path


@pytest.mark.parametrize("module", ["cards.py", "card_delivery.py", "commands/notices.py"])
def test_the_card_modules_reach_no_model(module: str) -> None:
    imported = set(_imports(_SRC / module))
    assert not imported & _LLM_CLIENTS
    assert not imported & (_MODEL_CALLING_MODULES | _LEGACY_MODEL_CALLING_MODULES)
    assert not {m for m in imported if m.startswith(("lyvure.retrieval", "aiosqlite"))}


@pytest.mark.parametrize("package", ["digest", "onboarding"])
def test_digest_and_onboarding_stay_free_of_model_calls(package: str) -> None:
    for path in (_SRC / package).rglob("*.py"):
        imported = set(_imports(path))
        assert not imported & _LLM_CLIENTS, path
        assert not imported & (_MODEL_CALLING_MODULES | _LEGACY_MODEL_CALLING_MODULES), path
        assert not {m for m in imported if m.startswith("lyvure.extraction")}, path


@pytest.mark.parametrize(
    "module", ["grounding.py", "synthesis.py", "embeddings.py", "llm_usage.py"]
)
def test_the_legacy_path_does_not_depend_on_the_new_format(module: str) -> None:
    assert not set(_imports(_SRC / module)) & _NEW_MODULES


def test_the_check_would_catch_a_violation(tmp_path: Path) -> None:
    probe = tmp_path / "probe.py"
    probe.write_text("from lyvure.answer_card import card_to_embed\n", encoding="utf-8")

    assert set(_imports(probe)) & _NEW_MODULES == {"lyvure.answer_card"}
