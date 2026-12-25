"""The setup page's frontend: what it accepts, what it sends, what it says.

lib/apiShapes.ts, lib/api.ts, lib/setupErrors.ts and lib/site.ts run through
node as shipped (the copies only rewrite import paths to name their `.ts`
extension), the same way test_frontend_api_client.py runs the API client.
The source checks cover every file of the setup page.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from lyvure_web.bot_setup import HEALTH_ISSUES
from lyvure_web.bot_setup import LOCALES as LANGUAGES
from lyvure_web.errors import ErrorCode

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
LIB = FRONTEND / "lib"
LOCALES = FRONTEND / "lib" / "locales"
SETUP_SOURCES = [
    *sorted((FRONTEND / "components" / "setup").glob("*.tsx")),
    FRONTEND / "app" / "setup" / "page.tsx",
    LIB / "setupChanges.ts",
    LIB / "setupText.ts",
    LIB / "setupErrors.ts",
]
GUILD = "111111111111111111"
REVISION = "a" * 64

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _copy_lib(directory: Path) -> None:
    for name in ("api.ts", "apiShapes.ts", "setupErrors.ts", "site.ts"):
        source = (LIB / name).read_text(encoding="utf-8")
        directory.joinpath(name).write_text(
            source.replace('from "./apiShapes";', 'from "./apiShapes.ts";'), encoding="utf-8"
        )


def _node(directory: Path, script: str) -> object:
    (directory / "main.mjs").write_text(script, encoding="utf-8")
    completed = subprocess.run(
        ["node", "main.mjs"], capture_output=True, text=True, cwd=directory, timeout=60, check=False
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _parse(tmp_path: Path, function: str, value: object, *extra: str) -> object:
    _copy_lib(tmp_path)
    (tmp_path / "value.json").write_text(json.dumps(value), encoding="utf-8")
    arguments = "".join(f", {json.dumps(item)}" for item in extra)
    return _node(
        tmp_path,
        'import { readFileSync } from "node:fs";\n'
        'const shapes = await import("./apiShapes.ts");\n'
        'const value = JSON.parse(readFileSync("value.json", "utf8"));\n'
        f"console.log(JSON.stringify(shapes.{function}(value{arguments}) ?? null));\n",
    )


def _channel(channel_id: str, name: str = "general") -> dict[str, object]:
    return {
        "id": channel_id,
        "name": name,
        "kind": "text",
        "problems": {"extraction": [], "digest": [], "onboarding": [], "proactive": []},
    }


def _view(**overrides: object) -> dict[str, object]:
    view: dict[str, object] = {
        "guild": {"id": GUILD, "name": "Server", "icon": None},
        "revision": REVISION,
        "state": {
            "extraction_channel_ids": ["222222222222222222"],
            "proactive_channel_ids": [],
            "digest_channel_id": None,
            "digest_interval_seconds": 604800,
            "onboarding_channel_id": None,
        },
        "channels": [_channel("222222222222222222")],
        "plan": {
            "tier": "free",
            "trial": False,
            "allowed_features": [],
            "capture_channel_limit": None,
        },
        "capture_notice": True,
        "digest_intervals": [86400, 604800],
    }
    view.update(overrides)
    return view


@needs_node
class TestSetupViewShape:
    @pytest.mark.parametrize("language", sorted(LANGUAGES))
    def test_server_check_preserves_language_and_every_reason(
        self, tmp_path: Path, language: str
    ) -> None:
        channels = ["222222222222222222"]
        health = {
            "language": language,
            "review_days": 14,
            "show_thread_hint": True,
            "issues": {code: channels for code in HEALTH_ISSUES},
        }
        view = _view(health=health)
        view["state"]["locale"] = language
        parsed = _parse(tmp_path, "parseSetupView", view, GUILD)
        assert parsed["health"] == health and parsed["state"]["locale"] == language
        catalogue = json.loads((LOCALES / f"{language}.json").read_text())
        assert all(catalogue[f"health_{code}"] for code in HEALTH_ISSUES)
        # Web setup can recover here, even when Discord is not open.
        assert "{apply}" in catalogue["health_no_channels"]
        assert "/aura-setup" not in catalogue["health_no_channels"]
        assert "/lyvure-setup" not in catalogue["health_no_channels"]
        assert "{retry}" in catalogue["health_unknown"]
        assert "{review}" in catalogue["health_review"]
        assert "{review}" in catalogue["health_no_facts"]
        assert catalogue["health_no_facts"].strip()

    @pytest.mark.parametrize(
        "invalid",
        [
            {"language": "unsupported"},
            {"review_days": True},
            {"issues": {"unknown": []}},
            {"issues": {"view": ["11", "11"]}},
            {"issues": {"view": [False]}},
            {"issues": None},
        ],
    )
    def test_invalid_diagnoses_are_not_ready(
        self, tmp_path: Path, invalid: dict[str, object]
    ) -> None:
        health = {
            "language": "fr",
            "review_days": 14,
            "show_thread_hint": False,
            "issues": {},
            **invalid,
        }
        assert _parse(tmp_path, "parseSetupView", _view(health=health), GUILD) is None

    def test_projected_overview_and_optional_status(self, tmp_path: Path) -> None:
        row = {**_view()["guild"], "lyvure_present": True}
        badge = {"tier": "pro", "trial": True, "features": 3}
        for summary in [badge, "disabled", "unknown"]:
            cards = [dict(row, summary=summary)]
            assert _parse(tmp_path, "parseSetupGuilds", cards) == cards
        for changes in [{"features": True}, {"features": 5}, {"tier": "free"}, {"trial": 1}]:
            assert (
                _parse(tmp_path, "parseSetupGuilds", [dict(row, summary=badge | changes)]) is None
            )

    def test_a_well_formed_view_is_accepted(self, tmp_path: Path) -> None:
        parsed = _parse(tmp_path, "parseSetupView", _view(), GUILD)
        assert isinstance(parsed, dict)
        assert parsed["revision"] == REVISION
        assert parsed["plan"] == {
            "tier": "free",
            "trial": False,
            "allowed_features": [],
            "capture_channel_limit": None,
        }

    def test_a_view_about_another_server_is_refused(self, tmp_path: Path) -> None:
        assert _parse(tmp_path, "parseSetupView", _view(), "333333333333333333") is None

    @pytest.mark.parametrize(
        "override",
        [
            {"revision": "not-a-revision"},
            {
                "plan": {
                    "tier": "gold",
                    "trial": False,
                    "allowed_features": [],
                    "capture_channel_limit": None,
                }
            },
            {"digest_intervals": [1]},
            {"digest_intervals": list(range(86400, 86400 + 13))},
            {"channels": [_channel("222222222222222222"), _channel("222222222222222222")]},
            {"channels": [_channel("0123")]},
            {"channels": [{**_channel("222222222222222222"), "kind": "voice"}]},
            {
                "channels": [
                    {**_channel("222222222222222222"), "problems": {"extraction": ["unknown"]}}
                ]
            },
            {"channels": [_channel(str(10**17 + i)) for i in range(501)]},
            {"capture_notice": "yes"},
        ],
    )
    def test_a_malformed_view_is_refused(self, tmp_path: Path, override: dict[str, object]) -> None:
        assert _parse(tmp_path, "parseSetupView", _view(**override), GUILD) is None

    def test_names_lose_control_and_direction_characters_and_are_bounded(
        self, tmp_path: Path
    ) -> None:
        name = "‮evil\u0000" + "x" * 300
        parsed = _parse(
            tmp_path,
            "parseSetupView",
            _view(channels=[_channel("222222222222222222", name)]),
            GUILD,
        )
        assert isinstance(parsed, dict)
        cleaned = parsed["channels"][0]["name"]
        assert cleaned.startswith("evilx")
        assert "‮" not in cleaned and "\u0000" not in cleaned
        assert len(cleaned) == 100

    def test_unknown_fields_are_dropped(self, tmp_path: Path) -> None:
        parsed = _parse(tmp_path, "parseSetupView", _view(secret="token"), GUILD)
        assert isinstance(parsed, dict)
        assert "secret" not in parsed


@needs_node
class TestApplyResultShape:
    def _result(self, **overrides: object) -> dict[str, object]:
        result: dict[str, object] = {
            "outcome": "partial",
            "results": [
                {
                    "kind": "digest_on",
                    "channel_id": "222222222222222222",
                    "interval_seconds": 604800,
                    "status": "skipped",
                    "problems": ["send_messages"],
                }
            ],
            "revision": REVISION,
            "state": _view()["state"],
        }
        result.update(overrides)
        return result

    def test_a_well_formed_result_is_accepted(self, tmp_path: Path) -> None:
        parsed = _parse(tmp_path, "parseApplyResult", self._result())
        assert isinstance(parsed, dict)
        assert parsed["outcome"] == "partial"

    @pytest.mark.parametrize(
        "override",
        [
            {"outcome": "refused_pro"},
            {"results": [{"kind": "ban_member", "channel_id": "2", "status": "applied"}]},
            {"state": None},
            {"revision": ""},
        ],
    )
    def test_a_malformed_result_is_refused(
        self, tmp_path: Path, override: dict[str, object]
    ) -> None:
        assert _parse(tmp_path, "parseApplyResult", self._result(**override)) is None


@needs_node
class TestRequests:
    HARNESS = (
        "const calls = [];\n"
        "globalThis.setTimeout = (callback) => { queueMicrotask(callback); return 0; };\n"
        "globalThis.clearTimeout = () => {};\n"
        "globalThis.fetch = (path, init) => {\n"
        "  calls.push({ path, method: init.method ?? 'GET', headers: init.headers, body: init.body ?? null });\n"
        "  return Promise.resolve(new Response(JSON.stringify({ error: 'setup_stale' }),"
        " { status: 409, headers: { 'Content-Type': 'application/json' } }));\n"
        "};\n"
        'const api = await import("./api.ts");\n'
    )

    def test_a_change_is_sent_once_with_the_marker_header_and_the_revision(
        self, tmp_path: Path
    ) -> None:
        _copy_lib(tmp_path)
        desired = _view()["state"]
        output = _node(
            tmp_path,
            self.HARNESS
            + f"const result = await api.applySetup({json.dumps(GUILD)}, {json.dumps(REVISION)},"
            f" {json.dumps(desired)});\n"
            "console.log(JSON.stringify({ result, calls }));\n",
        )
        assert isinstance(output, dict)
        assert output["result"] == {"kind": "error", "code": "setup_stale"}
        (call,) = output["calls"]
        assert call["path"] == f"/api/setup/guilds/{GUILD}/apply"
        assert call["method"] == "POST"
        assert call["headers"]["X-Lyvure-Request"] == "setup"
        assert call["headers"]["Content-Type"] == "application/json"
        assert json.loads(call["body"]) == {"expected_revision": REVISION, "desired": desired}

    @pytest.mark.parametrize("guild", ["../billing", "0123", "", "1" * 21, "12a"])
    def test_a_malformed_server_id_is_never_sent(self, tmp_path: Path, guild: str) -> None:
        _copy_lib(tmp_path)
        output = _node(
            tmp_path,
            self.HARNESS + f"const read = await api.fetchSetupView({json.dumps(guild)});\n"
            f"const write = await api.applySetup({json.dumps(guild)}, 'r', {{}});\n"
            "console.log(JSON.stringify({ read, write, calls }));\n",
        )
        assert isinstance(output, dict)
        assert output["calls"] == []
        assert output["read"] == output["write"] == {"kind": "error", "code": "invalid_request"}


@needs_node
class TestInviteLink:
    def test_no_invite_link_is_configured(self) -> None:
        assert "export const BOT_INVITE_URL: string | null = null;" in (LIB / "site.ts").read_text(
            encoding="utf-8"
        )

    @pytest.mark.parametrize(
        ("configured", "expected"),
        [
            (None, None),
            (
                "https://discord.com/oauth2/authorize?client_id=1",
                "https://discord.com/oauth2/authorize?client_id=1",
            ),
            ("http://discord.com/oauth2/authorize", None),
            ("https://discord.com.example.org/", None),
            ("javascript:alert(1)", None),
            ("https://user@discord.com/", None),
        ],
    )
    def test_only_an_https_discord_link_is_used(
        self, tmp_path: Path, configured: str | None, expected: str | None
    ) -> None:
        _copy_lib(tmp_path)
        output = _node(
            tmp_path,
            'const site = await import("./site.ts");\n'
            f"console.log(JSON.stringify(site.inviteUrl({json.dumps(configured)})));\n",
        )
        assert output == expected


class TestSetupTexts:
    def _catalogue(self, locale: str) -> dict[str, str]:
        catalogue: dict[str, str] = json.loads((LOCALES / f"{locale}.json").read_text("utf-8"))
        return catalogue

    def test_every_mapped_code_is_a_backend_code(self) -> None:
        source = (LIB / "setupErrors.ts").read_text(encoding="utf-8")
        mapping = source[source.index("SETUP_ERROR_KEYS") : source.index("};")]
        codes = set(re.findall(r"^\s+(\w+): \"", mapping, re.MULTILINE))
        assert codes
        assert codes <= {code.value for code in ErrorCode}

    def test_every_literal_key_of_the_setup_page_exists_in_every_locale(self) -> None:
        keys: set[str] = set()
        for path in SETUP_SOURCES:
            text = path.read_text(encoding="utf-8")
            keys |= set(re.findall(r"translate\(\s*\"(\w+)\"", text))
            keys |= set(re.findall(r"\"((?:setup|digest_interval|plan_badge|error)_\w+)\"", text))
        keys -= {code.value for code in ErrorCode}
        assert len(keys) > 40
        for locale_file in LOCALES.glob("*.json"):
            missing = keys - set(self._catalogue(locale_file.stem))
            assert not missing, (locale_file.stem, sorted(missing))

    def test_change_lines_exist_for_every_kind_in_every_locale(self) -> None:
        source = (LIB / "apiShapes.ts").read_text("utf-8")
        declared = source.split("const CHANGE_KINDS = [", 1)[1].split("]", 1)[0]
        kinds = re.findall(r'"(\w+)"', declared)
        assert len(kinds) == 10
        for locale_file in LOCALES.glob("*.json"):
            catalogue = self._catalogue(locale_file.stem)
            for kind in kinds:
                assert f"setup_change_{kind}" in catalogue

    @pytest.mark.parametrize(
        "key", ["setup_apply_button", "setup_discard_button", "setup_open_button"]
    )
    def test_button_labels_stay_short_in_every_locale(self, key: str) -> None:
        for locale_file in LOCALES.glob("*.json"):
            assert len(self._catalogue(locale_file.stem)[key]) <= 32, locale_file.stem

    def test_no_setup_text_carries_an_emoji_or_markdown(self) -> None:
        emoji = re.compile("[☀-➿\U0001f000-\U0001faff]")
        for locale_file in LOCALES.glob("*.json"):
            for key, value in self._catalogue(locale_file.stem).items():
                if key.startswith("setup_"):
                    assert not emoji.search(value), (locale_file.stem, key)
                    assert "**" not in value, (locale_file.stem, key)


class TestSetupSources:
    @pytest.mark.parametrize("path", SETUP_SOURCES, ids=lambda path: path.name)
    def test_names_are_never_markup_and_drafts_never_stored(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        for forbidden in (
            "dangerouslySetInnerHTML",
            "localStorage",
            "sessionStorage",
            "document.cookie",
            "innerHTML",
        ):
            assert forbidden not in text
