"""Catalogue references in product code, including dynamically formed keys."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Final

from lyvure.billing.entitlement import Standing
from lyvure.commands.help import HELP_ENTRIES
from lyvure.commands.operator import _PREVIEW_SETS, _PREVIEW_STYLES
from lyvure.commands.proactive import _FAILURE_REASON_KEYS, _OUTCOME_REASON_KEYS
from lyvure.db.backfill_runs import BackfillState
from lyvure.db.care import SuggestionKind
from lyvure.db.pending_facts import FactCategory, SupersessionRelationship
from lyvure.db.proactive_signals import _DELIVERY_STOPS, WITHHELD_REASONS
from lyvure.i18n import SUPPORTED_LOCALES, t
from lyvure.onboarding.listener import WelcomeResult
from lyvure.setup_flow import ChangeKind
from lyvure.setup_health import Issue

_ROOT: Final = Path(__file__).resolve().parents[1]
_BOT: Final = _ROOT / "src/lyvure"
_WEB: Final = _ROOT / "web/frontend"
_LITERAL: Final = re.compile(r"""["'](\w+)["']""")
_CALL: Final = re.compile(r"""\b(?:t|translate|command_text)\(\s*["'](\w+)["']""")


def _shared() -> set[str]:
    return {f"setup_change_{kind}" for kind in ChangeKind} | {f"health_{issue}" for issue in Issue}


def _check(path: Path, sources: str, dynamic: set[str]) -> None:
    """Check both directions without treating a prefix as a blanket exemption.

    Notes
    -----
    Literal references include mappings, menu entries and direct calls.
    Enumerate valid computed keys separately. This checks references, not
    runtime reachability of each individual branch.
    """
    catalogue = set(json.loads(path.read_text(encoding="utf-8")))
    missing = (dynamic | set(_CALL.findall(sources))) - catalogue
    unused = catalogue - dynamic - set(_LITERAL.findall(sources))
    assert not missing, sorted(missing)
    assert not unused, sorted(unused)


def test_bot_catalogue_references() -> None:
    sources = "\n".join(path.read_text(encoding="utf-8") for path in _BOT.rglob("*.py"))
    dynamic = _shared() | {entry.description_key for entry in HELP_ENTRIES}
    dynamic.update(_FAILURE_REASON_KEYS.values(), _OUTCOME_REASON_KEYS.values())
    dynamic.update(f"debug_signals_reason_{k}" for k in (*_DELIVERY_STOPS, *WITHHELD_REASONS))
    dynamic.update(f"operator_set_{k}" for k in _PREVIEW_SETS)
    dynamic.update(f"operator_style_{k}" for k in _PREVIEW_STYLES)
    dynamic.update(f"plan_standing_{k}" for k in Standing if k != Standing.NO_SUBSCRIPTION)
    dynamic.update(f"care_review_title_{k}" for k in SuggestionKind)
    dynamic.update(f"care_reason_{k}" for k in SuggestionKind if k != SuggestionKind.PAST)
    dynamic.update(f"welcome_dm_{k}" for k in WelcomeResult)
    dynamic.update(f"digest_preview_{k}" for k in ("off", "empty", "changed", "plan"))
    dynamic.update(f"backfill_state_{k}" for k in BackfillState)
    dynamic.update(f"pending_category_{k}" for k in FactCategory)
    for relation in SupersessionRelationship:
        dynamic.add(f"pending_relationship_{relation}")
        dynamic.add(f"pending_relationship_hint_{relation}")
    _check(_BOT / "i18n/locales/en-US.json", sources, dynamic)


def test_web_catalogue_references() -> None:
    files = [
        path
        for directory in ("lib", "app", "components")
        for path in (_WEB / directory).rglob("*.ts*")
    ]
    files.extend((_ROOT / "web/backend/lyvure_web").rglob("*.py"))
    sources = "\n".join(path.read_text(encoding="utf-8") for path in files)
    dynamic = _shared()
    for prefix in re.findall(r'key: "((?:moment|model)_\w+)"', sources):
        dynamic.update({f"{prefix}_title", f"{prefix}_body"})
    for prefix in (
        "change_sources",
        "control_review",
        "moment_proactive",
        "moment_onboarding",
        "moment_digest",
        "control_languages",
        "control_deletion",
        "control_encryption",
        "control_logs",
        "control_open_source",
    ):
        dynamic.update({f"{prefix}_title", f"{prefix}_body"})
    for plan in ("free", "pro", "pro_plus"):
        dynamic.update({f"pricing_{plan}_title", f"pricing_{plan}_intro"})
    dynamic.update(
        f"setup_permission_{k}" for k in ("view_channel", "send_messages", "embed_links")
    )
    _check(_WEB / "lib/locales/en-US.json", sources, dynamic)


def test_web_health_describes_both_paths_to_a_first_fact() -> None:
    menu = {
        "de": "Apps-Menü",
        "en-US": "Apps menu",
        "es-ES": "Aplicaciones",
        "fr": "Applications",
        "ja": "アプリメニュー",
        "ko": "앱 메뉴",
        "pl": "Aplikacje",
        "pt-BR": "Apps",
        "tr": "Uygulamalar",
    }
    for locale in SUPPORTED_LOCALES:
        catalogue = json.loads((_WEB / f"lib/locales/{locale}.json").read_text(encoding="utf-8"))
        hint = catalogue["health_no_facts"]
        assert "{review}" in hint
        assert "Discord" in hint and menu[locale] in hint
        assert t("fact_add_modal_title", locale) in hint


def test_discord_brand_and_modal_text_fit_without_runtime_rewrites() -> None:
    for locale in SUPPORTED_LOCALES:
        raw = (_BOT / f"i18n/locales/{locale}.json").read_text(encoding="utf-8")
        # Leave ordinary words such as "restauration" alone, including in prose.
        assert "/aura-" not in raw
        assert not re.search(r"\bAur(?:a|y|ę|ze)", raw), locale
        catalogue = json.loads(raw)
        menu = catalogue["fact_add_modal_title"]
        assert "Lyvure" in menu
        assert menu in catalogue["setup_try_pending"]
        for key in (
            "fact_add_modal_title",
            "fact_add_modal_label",
            "server_delete_modal_title",
            "server_delete_modal_label",
        ):
            assert 0 < len(catalogue[key]) <= 45, (locale, key)
