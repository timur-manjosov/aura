"""The plan page's client code (Stufe 6b): what it sends, what it accepts, and its words.

lib/planApi.ts, lib/planShapes.ts and lib/api.ts run through node exactly as
test_frontend_api_client.py runs lib/api.ts: the shipped TypeScript with
``fetch`` and ``setTimeout`` replaced, imports rewritten to name their ``.ts``
files. The words are checked against every catalogue.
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

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
LIB = FRONTEND / "lib"
LOCALES = LIB / "locales"
GUILD: Final = "111111111111111111"

node_only = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

HARNESS = """
const calls = [];
let script = [];
globalThis.setTimeout = (callback) => { queueMicrotask(callback); return 0; };
globalThis.clearTimeout = () => {};
globalThis.fetch = (path, init) => {
  calls.push({ path, method: init.method ?? "GET", headers: init.headers, body: init.body ?? null });
  const step = script.shift() ?? { status: 503, body: "{}" };
  const headers = { "Content-Type": "application/json" };
  return Promise.resolve(new Response(step.body, { status: step.status, headers }));
};
const api = await import("./api.ts");
const plan = await import("./planApi.ts");
const shapes = await import("./planShapes.ts");
"""

MODULES: Final = ("api.ts", "apiShapes.ts", "planApi.ts", "planShapes.ts")


@pytest.fixture
def client_dir(tmp_path: Path) -> Path:
    for name in MODULES:
        source = (LIB / name).read_text(encoding="utf-8")
        source = re.sub(r'from "\./(\w+)";', r'from "./\1.ts";', source)
        (tmp_path / name).write_text(source, encoding="utf-8")
    return tmp_path


def run(directory: Path, steps: list[dict[str, object]], call: str) -> dict[str, object]:
    script = (
        HARNESS
        + f"script = {json.dumps(steps)};\n"
        + f"const result = await {call};\n"
        + "console.log(JSON.stringify({ result, calls }));\n"
    )
    completed = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        cwd=directory,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    output: dict[str, object] = json.loads(completed.stdout.strip().splitlines()[-1])
    return output


def answer(status: int, body: object) -> dict[str, object]:
    return {"status": status, "body": json.dumps(body)}


GUILD_PLAN: Final = {
    "tier": "pro",
    "plan": "pro_plus",
    "tiers_enabled": True,
    "basis": "subscription",
    "standing": "active",
    "access_until": 1_900_000_000,
    "paid_through": 1_900_000_000,
    "active_subscription_count": 1,
    "can_subscribe": False,
    "is_billing_owner": True,
}

PAGE: Final = {
    "plan": GUILD_PLAN,
    "usage": {"month_used": 612, "month_limit": 750, "resets_at": 1_900_000_000},
    "offers": [
        {"plan": "pro", "interval": "month", "amounts": {"eur": 500, "usd": 600}, "founder": True},
        {"plan": "pro_plus", "interval": "month", "amounts": {"eur": 900}},
    ],
    "founder_until": 1_900_000_000,
    "own_subscription": {
        "plan": "pro_plus",
        "interval": "month",
        "current_period_end": 1_900_000_000,
        "cancel_at": None,
        "pending_change": {"plan": "pro", "at": 1_900_000_000},
    },
    "own_subscription_unavailable": False,
    "actions": {
        "buy": False,
        "upgrade": False,
        "downgrade": False,
        "cancel_downgrade": True,
        "cancel": True,
    },
}


@node_only
class TestThePlanPageAnswer:
    def test_a_well_formed_page_is_read(self, client_dir: Path) -> None:
        outcome = run(client_dir, [answer(200, PAGE)], f"plan.fetchPlanPage('{GUILD}')")
        value = outcome["result"]["value"]  # type: ignore[index]
        assert value["offers"][0]["founder"] is True
        assert value["offers"][1]["founder"] is False
        assert value["own_subscription"]["pending_change"] == {"plan": "pro", "at": 1_900_000_000}
        # Absent (a backend from before the field): nothing waits for a payment.
        assert value["own_subscription"]["upgrade_payment_pending"] is False
        assert outcome["calls"][0]["path"] == f"/api/billing/guilds/{GUILD}/plan"  # type: ignore[index]

    def test_an_upgrade_waiting_for_its_payment_is_read(self, client_dir: Path) -> None:
        body = {
            **PAGE,
            "own_subscription": {**PAGE["own_subscription"], "upgrade_payment_pending": True},
        }
        outcome = run(client_dir, [answer(200, body)], f"plan.fetchPlanPage('{GUILD}')")
        assert outcome["result"]["value"]["own_subscription"]["upgrade_payment_pending"] is True  # type: ignore[index]

    def test_without_prices_or_founder_window_the_page_still_reads(self, client_dir: Path) -> None:
        body = {key: value for key, value in PAGE.items() if key != "founder_until"}
        body["offers"] = None
        outcome = run(client_dir, [answer(200, body)], f"plan.fetchPlanPage('{GUILD}')")
        value = outcome["result"]["value"]  # type: ignore[index]
        assert value["offers"] is None
        assert value["founder_until"] is None

    @pytest.mark.parametrize(
        "change",
        [
            {"offers": [{"plan": "enterprise", "interval": "month", "amounts": {"eur": 5}}]},
            {"offers": [{"plan": "pro", "interval": "week", "amounts": {"eur": 5}}]},
            {"offers": [{"plan": "pro", "interval": "month", "amounts": {"usd": 5}}]},
            {"offers": [{"plan": "pro", "interval": "month", "amounts": {"eur": -5}}]},
            {"offers": [{"plan": "pro", "interval": "month", "amounts": {"eur": 1.5}}]},
            {"offers": [{"plan": "pro", "interval": "month", "amounts": {"eur": 10**9}}]},
            {
                "offers": [
                    {"plan": "pro", "interval": "month", "amounts": {"eur": 5}, "founder": False}
                ]
            },
            {"offers": [PAGE["offers"][0]] * 5},
            {"usage": {"month_used": -1, "month_limit": 750, "resets_at": 1}},
            {"actions": {"buy": "yes"}},
            {"checkout_countries_unconfirmed": 1},
            {"checkout_countries_unconfirmed": True, "actions": {**PAGE["actions"], "buy": True}},
            {"plan": {**GUILD_PLAN, "first_payment_pending": True}},
            {"own_subscription": {"plan": "gold"}},
            {"own_subscription": {**PAGE["own_subscription"], "upgrade_payment_pending": "yes"}},
            {"own_subscription_unavailable": None},
            {"founder_until": "soon"},
            {"plan": {**GUILD_PLAN, "plan": "free"}},
        ],
    )
    def test_anything_else_is_no_answer(self, client_dir: Path, change) -> None:
        outcome = run(
            client_dir, [answer(200, {**PAGE, **change})], f"plan.fetchPlanPage('{GUILD}')"
        )
        assert outcome["result"] == {"kind": "error", "code": "error_generic"}

    @pytest.mark.parametrize("guild", ["0111", "abc", "1/../2", "١١١"])
    def test_a_malformed_server_id_is_never_sent(self, client_dir: Path, guild: str) -> None:
        outcome = run(client_dir, [], f"plan.fetchPlanPage({json.dumps(guild)})")
        assert outcome["result"] == {"kind": "error", "code": "invalid_request"}
        assert outcome["calls"] == []


@node_only
class TestWhatTheBrowserSends:
    def test_only_uncertain_or_outdated_changes_require_a_refresh(self, client_dir: Path) -> None:
        outcome = run(client_dir, [], "[...plan.REFRESH_AFTER_CHANGE_ERROR]")
        assert set(outcome["result"]) == {  # type: ignore[arg-type]
            "payment_provider_unavailable",
            "payment_provider_error",
            "network_unreachable",
            "plan_change_conflict",
            "no_planned_change",
            "upgrade_payment_pending",
        }
        assert outcome["calls"] == []

    @pytest.mark.parametrize(
        ("change", "path"),
        [
            ("upgrade", "/api/billing/plan/upgrade"),
            ("downgrade", "/api/billing/plan/downgrade"),
            ("downgrade_cancel", "/api/billing/plan/downgrade/cancel"),
        ],
    )
    def test_a_plan_change_names_the_server_only_and_carries_the_header(
        self, client_dir: Path, change: str, path: str
    ) -> None:
        outcome = run(
            client_dir,
            [answer(200, {"status": "downgrade_planned", "at": 1_900_000_000})],
            f"plan.changePlan('{GUILD}', '{change}')",
        )
        (call,) = outcome["calls"]  # type: ignore[misc]
        assert call["path"] == path
        assert call["method"] == "POST"
        assert call["headers"]["X-Lyvure-Request"] == "setup"
        assert json.loads(call["body"]) == {"guild_id": GUILD}

    def test_trial_date_survives_the_plan_parser(self, client_dir: Path) -> None:
        payload = dict(
            PAGE,
            plan=dict(
                GUILD_PLAN,
                plan="pro",
                trial_ends_at=1_900_000_000,
                active_subscription_count=0,
                paid_through=None,
                standing="no_subscription",
                access_until=None,
            ),
        )
        result = run(client_dir, [answer(200, payload)], f"plan.fetchPlanPage('{GUILD}')")
        assert result["result"]["value"]["plan"]["trial_ends_at"] == 1_900_000_000

    def test_paid_sync_is_shown_as_pending_without_retry(self, client_dir: Path) -> None:
        payload = {"status": "upgrade_sync_pending"}
        result = run(client_dir, [answer(202, payload)], f"plan.changePlan('{GUILD}', 'upgrade')")
        assert result["result"] == {"kind": "ok", "value": payload}
        assert len(result["calls"]) == 1  # type: ignore[arg-type]

    def test_a_write_is_sent_exactly_once_even_on_a_transient_status(
        self, client_dir: Path
    ) -> None:
        outcome = run(
            client_dir,
            [answer(503, {"error": "billing_unavailable"})],
            f"plan.changePlan('{GUILD}', 'upgrade')",
        )
        assert len(outcome["calls"]) == 1  # type: ignore[arg-type]
        assert outcome["result"] == {"kind": "error", "code": "billing_unavailable"}

    def test_a_purchase_names_plan_and_interval_never_a_price(self, client_dir: Path) -> None:
        outcome = run(
            client_dir,
            [answer(200, {"url": "https://checkout.stripe.com/c/pay/cs_test_1"})],
            f"api.startCheckout('{GUILD}', {{ plan: 'pro_plus', interval: 'year' }})",
        )
        (call,) = outcome["calls"]  # type: ignore[misc]
        assert json.loads(call["body"]) == {
            "guild_id": GUILD,
            "plan": "pro_plus",
            "interval": "year",
        }

    @pytest.mark.parametrize(
        ("minutes", "shown"),
        [(4, 4), (0, None), (-1, None), (1.5, None), ("4", None), (10**6, None)],
    )
    def test_the_minutes_of_another_checkout_are_passed_on_only_when_sane(
        self, client_dir: Path, minutes, shown
    ) -> None:
        outcome = run(
            client_dir,
            [answer(409, {"error": "checkout_in_progress", "minutes": minutes})],
            f"api.startCheckout('{GUILD}', {{ plan: 'pro', interval: 'month' }})",
        )
        expected: dict[str, object] = {"kind": "error", "code": "checkout_in_progress"}
        if shown is not None:
            expected["minutes"] = shown
        assert outcome["result"] == expected


# --- words --------------------------------------------------------------------------


def catalogue(locale: str) -> dict[str, str]:
    data: dict[str, str] = json.loads((LOCALES / f"{locale}.json").read_text(encoding="utf-8"))
    return data


def keys_in(path: Path) -> set[str]:
    return set(re.findall(r'"((?:plan|pricing|nav_section|choose)_[a-z0-9_]+)"', path.read_text()))


class TestTheWords:
    def test_every_key_the_page_names_exists_in_every_locale(self) -> None:
        used = (
            keys_in(FRONTEND / "components" / "plan" / "PlanView.tsx")
            | keys_in(FRONTEND / "components" / "plan" / "BillingHelp.tsx")
            | keys_in(LIB / "planText.ts")
            | keys_in(LIB / "planErrors.ts")
        )
        used.discard("plan-interval")
        assert {
            "plan_confirm_upgrade",
            "plan_billing_help",
            "plan_checkout_total",
            "plan_upgrade_founder_loss",
            "plan_upgrade_sync_pending",
            "plan_country_restriction",
            "plan_checkout_countries_unconfirmed",
            "plan_first_payment_pending",
            "plan_portal_unsafe",
            "plan_upgrade_payment_pending",
            "plan_upgrade_method_unsupported",
        } <= used
        assert "plan_concurrent_continue" not in used
        for locale_file in LOCALES.glob("*.json"):
            missing = sorted(key for key in used if key not in catalogue(locale_file.stem))
            assert missing == [], (locale_file.stem, missing)

    def test_billing_help_survives_loss_of_all_manageable_servers(self) -> None:
        overview = (FRONTEND / "app/page.tsx").read_text()
        plan = (FRONTEND / "components/plan/PlanView.tsx").read_text()
        help_text = (FRONTEND / "components/plan/BillingHelp.tsx").read_text()
        assert "<BillingHelp" in overview.split("</GuildGrid>")[1]
        assert "<BillingHelp" in plan and "mailto:support@lyvure.app" in help_text
        assert "page.plan.is_billing_owner &&" in plan
        assert '"manage_billing_button"' in plan

    def test_every_mapped_code_is_a_real_backend_code(self) -> None:
        source = (LIB / "planErrors.ts").read_text(encoding="utf-8")
        mapping = dict(re.findall(r"^\s+(\w+): \"(\w+)\",$", source, flags=re.MULTILINE))
        codes = {str(code) for code in ErrorCode}
        assert set(mapping) <= codes, set(mapping) - codes
        for locale_file in LOCALES.glob("*.json"):
            for key in mapping.values():
                assert key in catalogue(locale_file.stem), (locale_file.stem, key)

    def test_no_amount_and_no_price_id_is_written_in_any_catalogue(self) -> None:
        money = re.compile(r"[€$£]\s?\d|\d\s?(€|EUR|USD)|price_[A-Za-z0-9]")
        for locale_file in LOCALES.glob("*.json"):
            for key, value in catalogue(locale_file.stem).items():
                assert not money.search(value), (locale_file.stem, key)

    def test_the_founder_text_names_its_window(self) -> None:
        for locale_file in LOCALES.glob("*.json"):
            assert "{date}" in catalogue(locale_file.stem)["plan_founder_window"]

    def test_the_navigation_label_stays_short(self) -> None:
        for locale_file in LOCALES.glob("*.json"):
            assert len(catalogue(locale_file.stem)["nav_section_plan"]) <= 16

    def test_the_page_preselects_monthly_never_yearly(self) -> None:
        source = (FRONTEND / "components" / "plan" / "PlanView.tsx").read_text(encoding="utf-8")
        assert 'useState<BillingInterval>("month")' in source
        assert "countdown" not in source.lower().replace("no countdown", "")

    def test_change_confirmation_uses_the_subscription_interval_and_takes_focus(self) -> None:
        source = (FRONTEND / "components" / "plan" / "PlanView.tsx").read_text(encoding="utf-8")
        assert "page.own_subscription?.interval ?? interval" in source
        assert "ref={feedback}" in source
        assert (
            "feedback.current?.focus(" in source and "feedback.current?.scrollIntoView(" in source
        )
        assert (
            "plan_upgrade_founder_loss"
            in source.split('if (pending.kind === "confirm")')[1].split("return null;")[0]
        )
