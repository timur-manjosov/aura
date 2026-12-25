"""The frontend's API client survives a backend that answers badly or not at all.

lib/api.ts and lib/apiShapes.ts are run through node, the way
test_frontend_i18n.py runs lib/i18n.ts: the shipped TypeScript, with only
``fetch`` and ``setTimeout`` replaced. A copy is made per test because node's
TypeScript support resolves only imports that name their ``.ts`` extension,
which the Next.js build does not want; the copy's one import is rewritten,
nothing else.

They skip where node is absent, like the i18n behaviour tests.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
LIB = FRONTEND / "lib"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

# Complete ordinary responses in the current turn. Run timeouts on the
# next turn and any late body after that, without wall-clock sleeps.
HARNESS = """
const calls = [];
let canceled = 0;
let script = [];
globalThis.setTimeout = (callback) => setImmediate(callback);
globalThis.clearTimeout = clearImmediate;
globalThis.fetch = (path, init) => {
  calls.push({ path, method: init.method ?? "GET", headers: init.headers,
               credentials: init.credentials, hasSignal: init.signal instanceof AbortSignal });
  const step = script.shift() ?? { hang: true };
  if (step.fail) return Promise.reject(new TypeError("network"));
  if (step.hang) {
    return new Promise((_, reject) => {
      init.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
    });
  }
  const headers = { "Content-Type": "application/json" };
  let data = step.status === 204 ? null : step.body;
  if (step.late || step.errorAfterHeaders) {
    data = new ReadableStream({
      start(c) {
        if (step.errorAfterHeaders) return c.error(new TypeError("disconnected"));
        c.enqueue(new TextEncoder().encode(step.body));
        init.signal.addEventListener("abort", () => c.error(new DOMException("late", "AbortError")));
        setImmediate(() => { if (!init.signal.aborted) c.close(); });
      },
    });
  }
  if (step.invalidUtf8) {
    const encoded = new TextEncoder().encode(step.body);
    encoded[step.body.indexOf("admin")] = 0xff;
    data = encoded;
  }
  if (step.bytes) {
    const encoded = new TextEncoder().encode(step.body);
    const padding = new Uint8Array(step.bytes - encoded.length).fill(32);
    data = new ReadableStream({
      start(c) {
        c.enqueue(padding);
        for (const byte of encoded) c.enqueue(Uint8Array.of(byte));
        if (step.extraChunk) c.enqueue(new Uint8Array(1));
        c.close();
      },
      cancel() { canceled += 1; },
    });
  }
  return Promise.resolve(new Response(data, { status: step.status, headers }));
};
const api = await import("./api.ts");
"""


@pytest.fixture
def client_dir(tmp_path: Path) -> Path:
    api_source = (LIB / "api.ts").read_text(encoding="utf-8")
    assert 'from "./apiShapes";' in api_source
    (tmp_path / "api.ts").write_text(
        api_source.replace('from "./apiShapes";', 'from "./apiShapes.ts";'), encoding="utf-8"
    )
    shutil.copy(LIB / "apiShapes.ts", tmp_path / "apiShapes.ts")
    return tmp_path


def run_client(directory: Path, steps: list[dict[str, object]], call: str) -> dict[str, object]:
    """Run `call` against the scripted backend and return its result and the requests sent."""
    script = (
        HARNESS
        + f"script = {json.dumps(steps)};\n"
        + f"const result = await {call};\n"
        + "console.log(JSON.stringify({ result, calls, canceled }));\n"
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


def ok(body: object) -> dict[str, object]:
    return {"status": 200, "body": json.dumps(body)}


USER = {"id": "123456789012345678", "username": "admin", "global_name": None, "avatar": None}
PLAN = {
    "tier": "free",
    "plan": "free",
    "tiers_enabled": False,
    "basis": "subscription",
    "standing": "no_subscription",
    "access_until": None,
    "paid_through": None,
    "active_subscription_count": 0,
    "can_subscribe": True,
    "is_billing_owner": False,
}


class TestTransport:
    def test_a_read_that_never_answers_is_abandoned_and_retried_once(
        self, client_dir: Path
    ) -> None:
        outcome = run_client(client_dir, [{"hang": True}, {"hang": True}], "api.fetchCurrentUser()")

        assert outcome["result"] == {"kind": "error", "code": "network_unreachable"}
        assert len(outcome["calls"]) == 2  # type: ignore[arg-type]

    def test_a_read_recovers_after_one_transient_proxy_error(self, client_dir: Path) -> None:
        outcome = run_client(
            client_dir, [{"status": 503, "body": "{}"}, ok(USER)], "api.fetchCurrentUser()"
        )

        assert outcome["result"] == {"kind": "ok", "value": USER}

    def test_a_read_is_tried_at_most_twice(self, client_dir: Path) -> None:
        outcome = run_client(
            client_dir,
            [{"status": 502, "body": ""}, {"status": 502, "body": ""}, ok(USER)],
            "api.fetchCurrentUser()",
        )

        assert outcome["result"] == {"kind": "error", "code": "error_generic"}
        assert len(outcome["calls"]) == 2  # type: ignore[arg-type]

    def test_a_rate_limited_read_is_not_retried(self, client_dir: Path) -> None:
        outcome = run_client(
            client_dir,
            [{"status": 429, "body": json.dumps({"error": "rate_limited"})}, ok(USER)],
            "api.fetchCurrentUser()",
        )

        assert outcome["result"] == {"kind": "error", "code": "rate_limited"}
        assert len(outcome["calls"]) == 1  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "call", ["api.startCheckout('1')", "api.openBillingPortal('1')", "api.logout()"]
    )
    def test_a_write_that_fails_in_transit_is_sent_exactly_once(
        self, client_dir: Path, call: str
    ) -> None:
        outcome = run_client(client_dir, [{"fail": True}, {"fail": True}], call)

        assert outcome["result"] == {"kind": "error", "code": "network_unreachable"}
        assert len(outcome["calls"]) == 1  # type: ignore[arg-type]

    def test_every_request_keeps_its_path_method_headers_and_cookie_mode(
        self, client_dir: Path
    ) -> None:
        outcome = run_client(
            client_dir,
            [ok({"url": "https://checkout.stripe.com/c/pay/cs_test_1"})],
            "api.startCheckout('42')",
        )

        (sent,) = outcome["calls"]  # type: ignore[misc]
        assert sent == {
            "path": "/api/billing/checkout",
            "method": "POST",
            "headers": {"Accept": "application/json", "Content-Type": "application/json"},
            "credentials": "same-origin",
            "hasSignal": True,
        }

    @pytest.mark.parametrize("failure", ["late", "errorAfterHeaders"])
    def test_read_budget_includes_the_body(self, client_dir: Path, failure: str) -> None:
        stale = {**ok({**USER, "username": "old"}), failure: True}
        outcome = run_client(client_dir, [stale, ok(USER)], "api.fetchCurrentUser()")
        assert outcome["result"] == {"kind": "ok", "value": USER}
        assert len(outcome["calls"]) == 2  # type: ignore[arg-type]

    @pytest.mark.parametrize("failure", ["late", "errorAfterHeaders"])
    def test_writes_are_not_repeated_after_headers(self, client_dir: Path, failure: str) -> None:
        redirect = ok({"url": "https://checkout.stripe.com/c/pay/cs_test_1"})
        outcome = run_client(
            client_dir, [{**redirect, failure: True}, redirect], "api.startCheckout('42')"
        )
        assert outcome["result"] == {"kind": "error", "code": "network_unreachable"}
        assert len(outcome["calls"]) == 1  # type: ignore[arg-type]

    @pytest.mark.parametrize("extra", [0, 1])
    def test_decoded_response_limit_in_bytes_across_chunks(
        self, client_dir: Path, extra: int
    ) -> None:
        from lyvure_web.upstream_http import MAX_UPSTREAM_RESPONSE_BYTES

        user = {**USER, "global_name": "다람쥐 🌰"}
        step = {
            "status": 200,
            "body": json.dumps(user, ensure_ascii=False),
            "bytes": MAX_UPSTREAM_RESPONSE_BYTES + extra,
            "extraChunk": bool(extra),
        }
        outcome = run_client(client_dir, [step, ok(USER)], "api.fetchCurrentUser()")
        expected = (
            {"kind": "error", "code": "error_generic"} if extra else {"kind": "ok", "value": user}
        )
        assert outcome["result"] == expected
        assert len(outcome["calls"]) == 1  # type: ignore[arg-type]
        assert outcome["canceled"] == extra


class TestMalformedAnswers:
    def test_incomplete_utf8_is_not_a_name(self, client_dir: Path) -> None:
        outcome = run_client(
            client_dir,
            [{**ok(USER), "invalidUtf8": True}],
            "api.fetchCurrentUser()",
        )
        assert outcome["result"] == {"kind": "error", "code": "error_generic"}

    @pytest.mark.parametrize(
        "body",
        [
            "<html>Bad Gateway</html>",
            "null",
            "[]",
            json.dumps({**USER, "username": 7}),
            json.dumps({**USER, "id": "../../x"}),
            json.dumps({**USER, "global_name": {"html": "<b>"}}),
        ],
    )
    def test_a_malformed_user_is_an_error_not_a_value(self, client_dir: Path, body: str) -> None:
        outcome = run_client(client_dir, [{"status": 200, "body": body}], "api.fetchCurrentUser()")

        assert outcome["result"] == {"kind": "error", "code": "error_generic"}

    @pytest.mark.parametrize(
        "body",
        [
            {"guilds": []},
            [{"id": "1", "name": None, "icon": None}],
            [{"id": "1/../2", "name": "x", "icon": None}],
            ["1"],
        ],
    )
    def test_a_malformed_server_list_is_an_error_not_a_value(
        self, client_dir: Path, body: object
    ) -> None:
        outcome = run_client(client_dir, [ok(body)], "api.fetchManageableGuilds()")

        assert outcome["result"] == {"kind": "error", "code": "error_generic"}

    def test_an_icon_that_is_not_an_icon_hash_is_dropped_and_the_server_kept(
        self, client_dir: Path
    ) -> None:
        guilds = [
            {"id": "1", "name": "a", "icon": "../../evil"},
            {"id": "2", "name": "b", "icon": "a_" + "0" * 32},
        ]
        outcome = run_client(client_dir, [ok(guilds)], "api.fetchManageableGuilds()")

        assert outcome["result"] == {
            "kind": "ok",
            "value": [
                {"id": "1", "name": "a", "icon": None},
                {"id": "2", "name": "b", "icon": "a_" + "0" * 32},
            ],
        }

    @pytest.mark.parametrize(
        "change",
        [
            {"standing": "something_new"},
            {"tier": "enterprise"},
            {"paid_through": "2026-01-01"},
            {"access_until": 1e300},
            {"active_subscription_count": -1},
            {"active_subscription_count": 1.5},
            {"can_subscribe": "yes"},
        ],
    )
    def test_a_malformed_plan_is_an_error_not_a_value(
        self, client_dir: Path, change: dict[str, object]
    ) -> None:
        body = [{"id": "1", "plan": {**PLAN, **change}}]
        outcome = run_client(client_dir, [ok(body)], "api.fetchBillingGuilds()")

        assert outcome["result"] == {"kind": "error", "code": "error_generic"}

    def test_a_plan_from_a_backend_before_stufe_6b_reads_as_its_tier_and_two_plans(
        self, client_dir: Path
    ) -> None:
        older = {key: value for key, value in PLAN.items() if key not in {"plan", "tiers_enabled"}}
        outcome = run_client(
            client_dir, [ok([{"id": "1", "plan": older}])], "api.fetchBillingGuilds()"
        )

        assert outcome["result"] == {"kind": "ok", "value": [{"id": "1", "plan": PLAN}]}

    @pytest.mark.parametrize(
        "change",
        [
            {"plan": "enterprise"},
            {"plan": "pro"},  # contradicts the tier "free"
            {"plan": None},
            {"tiers_enabled": "yes"},
        ],
    )
    def test_a_plan_that_contradicts_itself_is_no_answer(self, client_dir: Path, change) -> None:
        body = [{"id": "1", "plan": {**PLAN, **change}}]
        outcome = run_client(client_dir, [ok(body)], "api.fetchBillingGuilds()")

        assert outcome["result"] == {"kind": "error", "code": "error_generic"}

    def test_a_well_formed_plan_list_is_returned_as_sent(self, client_dir: Path) -> None:
        body = [{"id": "1", "plan": {**PLAN, "paid_through": 1_800_000_000}}]
        outcome = run_client(client_dir, [ok(body)], "api.fetchBillingGuilds()")

        assert outcome["result"] == {"kind": "ok", "value": body}

    @pytest.mark.parametrize(
        "url",
        [
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "http://checkout.stripe.com/c/pay/x",
            "https://checkout.stripe.com.example.com/x",
            "https://example.com/?next=https://checkout.stripe.com",
            "https://user@checkout.stripe.com/x",
            "https://checkout.stripe.com:8443/x",
            "//checkout.stripe.com/x",
            "",
        ],
    )
    def test_a_billing_redirect_off_stripes_hosted_pages_is_refused(
        self, client_dir: Path, url: str
    ) -> None:
        outcome = run_client(client_dir, [ok({"url": url})], "api.startCheckout('1')")

        assert outcome["result"] == {"kind": "error", "code": "error_generic"}

    @pytest.mark.parametrize(
        "url", ["https://checkout.stripe.com/c/pay/cs_1", "https://billing.stripe.com/p/session/1"]
    )
    def test_a_billing_redirect_to_stripe_is_followed(self, client_dir: Path, url: str) -> None:
        outcome = run_client(client_dir, [ok({"url": url})], "api.openBillingPortal('1')")

        assert outcome["result"] == {"kind": "ok", "value": {"url": url}}


class TestPageFrame:
    def test_the_framework_does_not_announce_itself(self) -> None:
        config = (FRONTEND / "next.config.mjs").read_text(encoding="utf-8")

        assert "poweredByHeader: false," in config

    @pytest.mark.parametrize("boundary", ["error.tsx", "global-error.tsx"])
    def test_a_rendering_failure_has_a_translated_page_that_hides_the_error(
        self, boundary: str
    ) -> None:
        source = (FRONTEND / "app" / boundary).read_text(encoding="utf-8")

        assert "<ErrorView" in source
        assert "error.message" not in source
        assert "error.stack" not in source
