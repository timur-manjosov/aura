"""The knowledge, review and data pages' frontend: what they accept, send and say.

lib/knowledgeShapes.ts, lib/knowledgeApi.ts and lib/knowledgeErrors.ts run
through node as shipped (the copies only rewrite import paths to name their
`.ts` extension), the same way test_frontend_setup.py runs the setup client.
The source checks cover every file of the three pages.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Final

import pytest

from lyvure_web.errors import ErrorCode

FRONTEND: Final = Path(__file__).resolve().parents[2] / "frontend"
LIB: Final = FRONTEND / "lib"
LOCALES: Final = LIB / "locales"
KNOWLEDGE_COMPONENTS: Final = FRONTEND / "components" / "knowledge"
KNOWLEDGE_SOURCES: Final = [
    *sorted(KNOWLEDGE_COMPONENTS.glob("*.tsx")),
    *sorted(KNOWLEDGE_COMPONENTS.glob("*.ts")),
    LIB / "knowledgeShapes.ts",
    LIB / "knowledgeApi.ts",
    LIB / "knowledgeErrors.ts",
    LIB / "knowledgeText.ts",
]
LIB_FILES: Final = (
    "api.ts",
    "apiShapes.ts",
    "displayText.ts",
    "knowledgeShapes.ts",
    "knowledgeApi.ts",
    "knowledgeErrors.ts",
)
GUILD: Final = "111111111111111111"
OTHER_GUILD: Final = "222222222222222222"
LINK: Final = f"https://discord.com/channels/{GUILD}/333333333333333333/444444444444444444"

# Labels in the server navigation, on filter chips and on buttons: they must
# stay short in every language or they wrap a row at 320 px.
SHORT_KEYS: Final = {
    "nav_section_setup": 16,
    "nav_section_knowledge": 16,
    "nav_section_review": 16,
    "nav_section_data": 16,
    "knowledge_filter_active": 16,
    "knowledge_filter_superseded": 16,
    "knowledge_filter_all": 16,
    "knowledge_search_button": 24,
    "knowledge_open_in_discord": 32,
    "knowledge_show_details": 32,
    "knowledge_hide_details": 32,
    "knowledge_load_more": 32,
    "review_confirm_button": 24,
    "review_discard_button": 24,
    "review_cancel_button": 24,
    "review_contradiction_confirm_button": 32,
    "review_reload_button": 32,
}

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _copy_lib(directory: Path) -> None:
    for name in LIB_FILES:
        source = (LIB / name).read_text(encoding="utf-8")
        source = re.sub(r'from "\./(\w+)";', r'from "./\1.ts";', source)
        directory.joinpath(name).write_text(source, encoding="utf-8")


def _node(directory: Path, script: str) -> object:
    (directory / "main.mjs").write_text(script, encoding="utf-8")
    completed = subprocess.run(
        ["node", "main.mjs"], capture_output=True, text=True, cwd=directory, timeout=60, check=False
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _call(tmp_path: Path, expression: str, value: object = None) -> object:
    _copy_lib(tmp_path)
    (tmp_path / "value.json").write_text(json.dumps(value), encoding="utf-8")
    return _node(
        tmp_path,
        'import { readFileSync } from "node:fs";\n'
        'const shapes = await import("./knowledgeShapes.ts");\n'
        'const value = JSON.parse(readFileSync("value.json", "utf8"));\n'
        f"console.log(JSON.stringify(({expression}) ?? null));\n",
    )


def _fact(**overrides: object) -> dict[str, object]:
    fact: dict[str, object] = {
        "id": 4,
        "content": "Raid night is on Friday.",
        "status": "active",
        "created_at": "2026-11-02T10:00:00+00:00",
        "superseded_at": None,
        "category": "event",
        "successor_id": None,
        "predecessor_ids": [3],
        "source_url": LINK,
    }
    fact.update(overrides)
    return fact


def _page(**overrides: object) -> dict[str, object]:
    page: dict[str, object] = {
        "guild": {"id": GUILD, "name": "Server", "icon": None},
        "facts": [_fact()],
        "next_cursor": None,
    }
    page.update(overrides)
    return page


def _candidate(**overrides: object) -> dict[str, object]:
    candidate: dict[str, object] = {
        "id": 7,
        "content": "Raid night is on Thursday.",
        "category": "event",
        "created_at": "2026-12-10T10:00:00+00:00",
        "source_url": LINK,
        "similar_fact": _fact(),
        "relationship": {"kind": "contradiction", "reasoning": "Different weekday."},
    }
    candidate.update(overrides)
    return candidate


def _data() -> dict[str, object]:
    return {
        "guild": {"id": GUILD, "name": "Server", "icon": None},
        "counts": {
            "facts_active": 3,
            "facts_superseded": 1,
            "links": 0,
            "candidates_open": 2,
            "candidates_confirmed": 5,
            "candidates_discarded": 1,
        },
        "capture": {
            "extraction_channels": 2,
            "proactive_channels": 0,
            "digest_on": False,
            "onboarding_on": True,
        },
        "retention": {
            "guild_purge_grace_days": 30,
            "departure_purge_active": False,
            "proactive_signal_days": 90,
            "ask_member_id_days": 2,
            "onboarding_send_days": 30,
        },
        "privacy": {
            "privacy_info": False,
            "data_deletion": False,
            "data_export": False,
            "ai_label": False,
            "encryption_at_rest": True,
        },
    }


@needs_node
class TestSourceLinks:
    @pytest.mark.parametrize(
        "raw",
        [
            f"https://discord.com/channels/{OTHER_GUILD}/333333333333333333/444444444444444444",
            f"http://discord.com/channels/{GUILD}/3/4",
            f"https://discord.com.evil.example/channels/{GUILD}/3/4",
            f"https://user@discord.com/channels/{GUILD}/3/4",
            f"https://discord.com/channels/{GUILD}/3/4/5",
            f"https://discord.com/channels/{GUILD}/03/4",
            f"https://discord.com/channels/{GUILD}/3/4?x=1",
            f"https://discord.com/channels/{GUILD}/3/4#x",
            f" https://discord.com/channels/{GUILD}/3/4",
            f"https://discord.com/channels/{GUILD}/3/4\n",
            "javascript:alert(1)",
            "",
            5,
            None,
        ],
    )
    def test_anything_but_a_message_link_of_this_server_is_dropped(
        self, tmp_path: Path, raw: object
    ) -> None:
        assert _call(tmp_path, f"shapes.sourceLink(value, {json.dumps(GUILD)})", raw) is None

    def test_a_message_link_of_this_server_is_kept(self, tmp_path: Path) -> None:
        assert _call(tmp_path, f"shapes.sourceLink(value, {json.dumps(GUILD)})", LINK) == LINK


@needs_node
class TestFactShapes:
    def test_a_well_formed_page_is_accepted(self, tmp_path: Path) -> None:
        output = _call(tmp_path, f"shapes.parseFactPage(value, {json.dumps(GUILD)})", _page())
        assert isinstance(output, dict)
        assert output["facts"][0]["source_url"] == LINK

    def test_a_page_about_another_server_is_refused(self, tmp_path: Path) -> None:
        page = _page(guild={"id": OTHER_GUILD, "name": "Other", "icon": None})
        assert _call(tmp_path, f"shapes.parseFactPage(value, {json.dumps(GUILD)})", page) is None

    def test_a_foreign_source_link_is_dropped_not_shown(self, tmp_path: Path) -> None:
        page = _page(facts=[_fact(source_url="https://evil.example/")])
        output = _call(tmp_path, f"shapes.parseFactPage(value, {json.dumps(GUILD)})", page)
        assert isinstance(output, dict)
        assert output["facts"][0]["source_url"] is None

    @pytest.mark.parametrize(
        "override",
        [
            {"id": 0},
            {"id": 2**53},
            {"id": "4"},
            {"id": 1.5},
            {"status": "deleted"},
            {"content": None},
            {"created_at": "not a date"},
            {"created_at": "2026-11-02T10:00:00+00:00" + " " * 40},
            {"category": "meme"},
            {"successor_id": -1},
            {"predecessor_ids": [1] * 11},
            {"predecessor_ids": ["1"]},
        ],
    )
    def test_a_malformed_fact_refuses_the_page(
        self, tmp_path: Path, override: dict[str, object]
    ) -> None:
        page = _page(facts=[_fact(**override)])
        assert _call(tmp_path, f"shapes.parseFactPage(value, {json.dumps(GUILD)})", page) is None

    def test_a_page_longer_than_the_backend_sends_is_refused(self, tmp_path: Path) -> None:
        page = _page(facts=[_fact(id=index + 1) for index in range(51)])
        assert _call(tmp_path, f"shapes.parseFactPage(value, {json.dumps(GUILD)})", page) is None

    def test_texts_lose_direction_and_invisible_characters_and_are_bounded(
        self, tmp_path: Path
    ) -> None:
        content = "a\u202eb\u200bc<b>x</b>" + "z" * 2000
        output = _call(
            tmp_path,
            f"shapes.parseFact(value, {json.dumps(GUILD)})",
            _fact(content=content),
        )
        assert isinstance(output, dict)
        text = output["content"]
        assert text.startswith("abc<b>x</b>")
        assert "\u202e" not in text
        assert "\u200b" not in text
        assert len(text) == 1000

    def test_a_detail_about_another_fact_is_refused(self, tmp_path: Path) -> None:
        detail = {"fact": _fact(id=5), "history": [], "linked": []}
        assert (
            _call(tmp_path, f"shapes.parseFactDetail(value, {json.dumps(GUILD)}, 4)", detail)
            is None
        )


@needs_node
class TestCandidateShapes:
    def test_a_well_formed_page_is_accepted(self, tmp_path: Path) -> None:
        page = {
            "guild": {"id": GUILD, "name": "Server", "icon": None},
            "pending_count": 1,
            "candidates": [_candidate()],
            "next_cursor": None,
        }
        output = _call(tmp_path, f"shapes.parseCandidatePage(value, {json.dumps(GUILD)})", page)
        assert isinstance(output, dict)
        assert output["candidates"][0]["relationship"]["kind"] == "contradiction"

    @pytest.mark.parametrize(
        "override",
        [
            {"similar_fact": None},
            {"relationship": {"kind": "friendship", "reasoning": "x"}},
            {"relationship": {"kind": "contradiction"}},
            {"category": None},
            {"id": -7},
        ],
    )
    def test_a_malformed_candidate_is_refused(
        self, tmp_path: Path, override: dict[str, object]
    ) -> None:
        assert (
            _call(
                tmp_path,
                f"shapes.parseCandidate(value, {json.dumps(GUILD)})",
                _candidate(**override),
            )
            is None
        )

    def test_a_decision_needs_a_count(self, tmp_path: Path) -> None:
        assert _call(tmp_path, "shapes.parseDecision(value)", {"fact_id": 1}) is None
        assert _call(
            tmp_path, "shapes.parseDecision(value)", {"pending_count": 0, "fact_id": None}
        ) == {
            "pending_count": 0,
            "fact_id": None,
        }


@needs_node
class TestDataShape:
    def test_a_well_formed_overview_is_accepted(self, tmp_path: Path) -> None:
        output = _call(tmp_path, f"shapes.parseDataOverview(value, {json.dumps(GUILD)})", _data())
        assert isinstance(output, dict)
        assert output["retention"]["guild_purge_grace_days"] == 30

    @pytest.mark.parametrize(
        ("part", "key", "value"),
        [
            ("counts", "facts_active", -1),
            ("counts", "links", "7"),
            ("retention", "guild_purge_grace_days", 0),
            ("retention", "departure_purge_active", "no"),
            ("privacy", "data_deletion", 1),
            ("capture", "digest_on", None),
        ],
    )
    def test_a_malformed_overview_is_refused(
        self, tmp_path: Path, part: str, key: str, value: object
    ) -> None:
        data = _data()
        section = data[part]
        assert isinstance(section, dict)
        section[key] = value
        assert (
            _call(tmp_path, f"shapes.parseDataOverview(value, {json.dumps(GUILD)})", data) is None
        )


@needs_node
class TestKnowledgeClient:
    HARNESS: Final = (
        "const calls = [];\n"
        "globalThis.setTimeout = (callback) => { queueMicrotask(callback); return 0; };\n"
        "globalThis.clearTimeout = () => {};\n"
        "globalThis.fetch = (path, init) => {\n"
        "  calls.push({ path, method: init.method ?? 'GET', headers: init.headers, body: init.body ?? null });\n"
        "  return Promise.resolve(new Response(JSON.stringify({ error: 'candidate_resolved' }),"
        " { status: 409, headers: { 'Content-Type': 'application/json' } }));\n"
        "};\n"
        'const api = await import("./knowledgeApi.ts");\n'
    )

    @pytest.mark.parametrize("acknowledge", [True, False])
    def test_a_confirmation_is_sent_once_with_the_marker_header(
        self, tmp_path: Path, acknowledge: bool
    ) -> None:
        _copy_lib(tmp_path)
        output = _node(
            tmp_path,
            self.HARNESS
            + f"const result = await api.confirmCandidate({json.dumps(GUILD)}, 7, {json.dumps(acknowledge)});\n"
            "console.log(JSON.stringify({ result, calls }));\n",
        )
        assert isinstance(output, dict)
        assert output["result"] == {"kind": "error", "code": "candidate_resolved"}
        (call,) = output["calls"]
        assert call["path"] == f"/api/knowledge/guilds/{GUILD}/candidates/7/confirm"
        assert call["method"] == "POST"
        assert call["headers"]["X-Lyvure-Request"] == "setup"
        assert call["headers"]["Content-Type"] == "application/json"
        assert json.loads(call["body"]) == {"acknowledge_contradiction": acknowledge}

    def test_a_discard_sends_an_empty_object(self, tmp_path: Path) -> None:
        _copy_lib(tmp_path)
        output = _node(
            tmp_path,
            self.HARNESS + f"await api.discardCandidate({json.dumps(GUILD)}, 8);\n"
            "console.log(JSON.stringify(calls));\n",
        )
        assert isinstance(output, list)
        (call,) = output
        assert call["path"].endswith("/candidates/8/discard")
        assert json.loads(call["body"]) == {}

    def test_the_search_is_trimmed_bounded_and_encoded(self, tmp_path: Path) -> None:
        _copy_lib(tmp_path)
        query = "  a&b=c/" + "x" * 200 + "  "
        output = _node(
            tmp_path,
            self.HARNESS
            + f"await api.fetchFactPage({json.dumps(GUILD)}, {{ status: 'all', query: {json.dumps(query)}, cursor: 12 }});\n"
            "console.log(JSON.stringify(calls));\n",
        )
        assert isinstance(output, list)
        path = output[0]["path"]
        assert path.startswith(f"/api/knowledge/guilds/{GUILD}/facts?")
        params = dict(item.split("=", 1) for item in path.split("?", 1)[1].split("&"))
        assert params["status"] == "all"
        assert params["cursor"] == "12"
        assert params["q"].startswith("a%26b%3Dc%2F")

    @pytest.mark.parametrize("guild", ["../billing", "0123", "", "1" * 21, "12a"])
    def test_a_malformed_server_id_is_never_sent(self, tmp_path: Path, guild: str) -> None:
        _copy_lib(tmp_path)
        output = _node(
            tmp_path,
            self.HARNESS + f"const g = {json.dumps(guild)};\n"
            "const results = [await api.fetchFactPage(g, { status: 'active', query: '', cursor: null }),"
            " await api.fetchFactDetail(g, 1), await api.fetchCandidatePage(g, null),"
            " await api.fetchDataOverview(g), await api.confirmCandidate(g, 1, false),"
            " await api.discardCandidate(g, 1)];\n"
            "console.log(JSON.stringify({ results, calls }));\n",
        )
        assert isinstance(output, dict)
        assert output["calls"] == []
        assert all(
            result == {"kind": "error", "code": "invalid_request"} for result in output["results"]
        )

    @pytest.mark.parametrize("row", ["0", "-1", "1.5", "2 ** 53", "NaN", "'7'"])
    def test_a_malformed_row_id_is_never_sent(self, tmp_path: Path, row: str) -> None:
        _copy_lib(tmp_path)
        output = _node(
            tmp_path,
            self.HARNESS + f"const g = {json.dumps(GUILD)}; const r = {row};\n"
            "const results = [await api.fetchFactDetail(g, r), await api.fetchCandidatePage(g, r),"
            " await api.confirmCandidate(g, r, true), await api.discardCandidate(g, r),"
            " await api.fetchFactPage(g, { status: 'active', query: '', cursor: r })];\n"
            "console.log(JSON.stringify({ results, calls }));\n",
        )
        assert isinstance(output, dict)
        assert output["calls"] == []


class TestKnowledgeTexts:
    def _catalogue(self, locale: str) -> dict[str, str]:
        catalogue: dict[str, str] = json.loads((LOCALES / f"{locale}.json").read_text("utf-8"))
        return catalogue

    def test_every_mapped_code_is_a_backend_code(self) -> None:
        source = (LIB / "knowledgeErrors.ts").read_text(encoding="utf-8")
        mapping = source[source.index("KNOWLEDGE_ERROR_KEYS") : source.index("};")]
        codes = set(re.findall(r"^\s+(\w+): \"", mapping, re.MULTILINE))
        assert {"knowledge_disabled", "review_disabled", "candidate_resolved"} <= codes
        assert codes <= {code.value for code in ErrorCode}

    def test_every_literal_key_exists_in_every_locale(self) -> None:
        keys: set[str] = set()
        for path in KNOWLEDGE_SOURCES:
            text = path.read_text(encoding="utf-8")
            keys |= set(re.findall(r"translate\(\s*\"(\w+)\"", text))
            keys |= set(
                re.findall(r"\"((?:knowledge|review|data|nav|setup|error|image_alt)_\w+)\"", text)
            )
        keys -= {code.value for code in ErrorCode}
        # Field names of the data overview's answer, not catalogue keys.
        keys -= {"data_deletion", "data_export"}
        assert len(keys) > 100
        for locale_file in LOCALES.glob("*.json"):
            missing = keys - set(self._catalogue(locale_file.stem))
            assert not missing, (locale_file.stem, sorted(missing))

    @pytest.mark.parametrize(("key", "limit"), sorted(SHORT_KEYS.items()))
    def test_labels_stay_short_in_every_locale(self, key: str, limit: int) -> None:
        for locale_file in LOCALES.glob("*.json"):
            assert len(self._catalogue(locale_file.stem)[key]) <= limit, locale_file.stem

    def test_no_text_carries_an_emoji_or_markdown(self) -> None:
        emoji = re.compile("[☀-➿\U0001f000-\U0001faff]")
        for locale_file in LOCALES.glob("*.json"):
            for key, value in self._catalogue(locale_file.stem).items():
                if key.startswith(("knowledge_", "review_", "data_", "nav_section_")):
                    assert not emoji.search(value), (locale_file.stem, key)
                    assert "**" not in value, (locale_file.stem, key)

    def test_placeholders_match_english_in_every_locale(self) -> None:
        english = self._catalogue("en-US")
        for locale_file in LOCALES.glob("*.json"):
            catalogue = self._catalogue(locale_file.stem)
            for key, value in english.items():
                if key.startswith(("knowledge_", "review_", "data_")):
                    expected = set(re.findall(r"\{(\w+)\}", value))
                    assert set(re.findall(r"\{(\w+)\}", catalogue[key])) == expected, (
                        locale_file.stem,
                        key,
                    )

    def test_the_named_commands_are_the_bots_own(self) -> None:
        bot_commands = FRONTEND.parents[1] / "src" / "lyvure" / "commands"
        registered = set(
            re.findall(
                r'name="(lyvure-[a-z-]+)"',
                "".join(p.read_text("utf-8") for p in bot_commands.glob("*.py")),
            )
        )
        named = set(
            re.findall(
                r'"/(lyvure-[a-z-]+)"', (KNOWLEDGE_COMPONENTS / "DataView.tsx").read_text("utf-8")
            )
        )
        assert named
        assert named <= registered


class TestKnowledgeSources:
    @pytest.mark.parametrize("path", KNOWLEDGE_SOURCES, ids=lambda path: path.name)
    def test_texts_are_never_markup_and_nothing_is_stored(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        for forbidden in (
            "dangerouslySetInnerHTML",
            "localStorage",
            "sessionStorage",
            "indexedDB",
            "document.cookie",
            "innerHTML",
            "window.history.pushState",
        ):
            assert forbidden not in text

    @pytest.mark.parametrize("path", KNOWLEDGE_SOURCES, ids=lambda path: path.name)
    def test_every_new_tab_link_drops_the_opener_and_the_referrer(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r'target="_blank"', text):
            tag = text[text.rfind("<", 0, match.start()) : text.find(">", match.end())]
            assert 'rel="noopener noreferrer"' in tag

    def test_no_member_or_user_id_is_rendered(self) -> None:
        for path in KNOWLEDGE_SOURCES:
            text = path.read_text(encoding="utf-8")
            assert "user.id" not in text
            assert "author" not in text
            assert "resolved_by" not in text


@needs_node
def test_parses_only_bounded_digest_previews_of_the_requested_guild(tmp_path: Path) -> None:
    body = {"guild_id": GUILD, "status": "ready", "blocks": ["Title", f"[Source]({LINK})"]}
    expression = f"shapes.parseDigestPreview(value, '{GUILD}')"
    assert _call(tmp_path, expression, body) == {"status": "ready", "blocks": body["blocks"]}
    for change in (
        {"guild_id": OTHER_GUILD},
        {"blocks": ["x" * 6001]},
        {"blocks": ["x"] * 55},
        {"status": "empty"},
        {"blocks": []},
        {"blocks": [None]},
        {"status": "other"},
    ):
        assert _call(tmp_path, expression, body | change) is None
    for status in ("off", "empty", "plan", "changed"):
        result = {"status": status, "blocks": []}
        assert _call(tmp_path, expression, body | result) == result
