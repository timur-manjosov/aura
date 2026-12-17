"""The response headers next.config.mjs sets, read from the real config through node.

The Content Security Policy is pinned word for word: a design change (an
animation, a font, an image) is exactly the kind of work that is tempted to
loosen it "just for this asset", and a loosened policy still renders the same
page, so nothing else would notice. Changing it must mean changing this test.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Final

import pytest

FRONTEND: Final = Path(__file__).resolve().parents[2] / "frontend"

PINNED_CSP: Final = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: https://cdn.discordapp.com",
        "connect-src 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
        "base-uri 'self'",
        "object-src 'none'",
        "worker-src 'none'",
        "manifest-src 'self'",
    ]
)
PINNED_SECURITY_HEADERS: Final = {
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Content-Security-Policy": PINNED_CSP,
}
IMAGE_CACHE_CONTROL: Final = "public, max-age=86400, must-revalidate"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture(scope="module")
def header_rules() -> list[dict[str, object]]:
    script = (
        "const { default: config } = await import('./next.config.mjs');"
        "process.stdout.write(JSON.stringify(await config.headers()));"
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        cwd=FRONTEND,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    rules = json.loads(result.stdout)
    assert isinstance(rules, list)
    return rules


def headers_of(rules: list[dict[str, object]], source: str) -> dict[str, str]:
    (rule,) = [rule for rule in rules if rule["source"] == source]
    entries = rule["headers"]
    assert isinstance(entries, list)
    return {entry["key"]: entry["value"] for entry in entries}


class TestTheSecurityHeaders:
    def test_every_path_gets_exactly_the_pinned_security_headers(
        self, header_rules: list[dict[str, object]]
    ) -> None:
        assert headers_of(header_rules, "/:path*") == PINNED_SECURITY_HEADERS

    def test_the_content_security_policy_is_unchanged(
        self, header_rules: list[dict[str, object]]
    ) -> None:
        assert headers_of(header_rules, "/:path*")["Content-Security-Policy"] == PINNED_CSP

    def test_there_are_exactly_two_rules(self, header_rules: list[dict[str, object]]) -> None:
        """A third rule could override a security header for some paths."""
        assert sorted(str(rule["source"]) for rule in header_rules) == ["/:path*", "/images/:path*"]


class TestTheImageCacheHeader:
    def test_images_are_cached_for_a_day_and_then_revalidated(
        self, header_rules: list[dict[str, object]]
    ) -> None:
        assert headers_of(header_rules, "/images/:path*") == {"Cache-Control": IMAGE_CACHE_CONTROL}

    def test_images_are_never_marked_immutable(self, header_rules: list[dict[str, object]]) -> None:
        """The file names carry no content hash, so a replaced image must reach browsers."""
        assert "immutable" not in IMAGE_CACHE_CONTROL
        assert "immutable" not in json.dumps(header_rules)
