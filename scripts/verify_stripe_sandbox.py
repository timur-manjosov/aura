"""Guided 7e.6 verification, only after Stripe confirms the sandbox country block.

Usage
-----
Run `stripe listen --forward-to http://127.0.0.1:3000/api/stripe/webhook`
on the same sandbox and copy its signing secret to web/.env locally.
Use the restricted sandbox key, all four prices, the dedicated portal ID,
and an explicit test confirmation. See DEPLOYMENT.md before running
`python scripts/verify_stripe_sandbox.py --run-sandbox --account acct_... --out /private/report.txt` on a local desktop.

Notes
-----
Real Stripe, real Next.js, backend and bot writer, disposable SQLite.
Discord is simulated on both sides. Only a human using hosted Checkout
can create the subscription. No direct subscription creation, test clock,
live keys, card data handling or fabricated proof of tax coverage.
The temporary captures are deleted on exit. Only the redacted report remains.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import re
import secrets
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
BACKEND_DIR: Final[Path] = REPO_ROOT / "web" / "backend"
SCRIPTS_DIR: Final[Path] = REPO_ROOT / "scripts"
FRONTEND_DIR: Final[Path] = REPO_ROOT / "web" / "frontend"
for _extra_path in (str(REPO_ROOT / "src"), str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if _extra_path not in sys.path:
        sys.path.insert(0, _extra_path)

import httpx  # noqa: E402  -- after the sys.path edit, like every harness here

STRIPE_API: Final[str] = "https://api.stripe.com"
STRIPE_VERSION: Final[str] = "2026-08-26.dahlia"

CAPTURE_PORT: Final[int] = 3000
FRONTEND_PORT: Final[int] = 3001
BACKEND_PORT: Final[int] = 8080
BOT_PORT: Final[int] = 18081
DISCORD_PORT: Final[int] = 18090
FIXTURE_USER: Final = "5000"
FIXTURE_GUILD: Final = "1000"

_CREDENTIAL_SHAPE: Final[re.Pattern[str]] = re.compile(
    r"((?:sk|rk|pk|oak|rak)_(?:test|live)_|whsec_)[A-Za-z0-9_]{6,}"
)
_MASKED_KEY_SHAPE: Final[re.Pattern[str]] = re.compile(
    r"((?:sk|rk|pk)_(?:test|live)_)\.\.\.[A-Za-z0-9]+"
)
_BEARER_URLS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"(billing\.stripe\.com/p/session\?secret=)[A-Za-z0-9_\-]+"), r"\1<REDACTED>"),
    (re.compile(r"(billing\.stripe\.com/p/session/)[A-Za-z0-9_\-]+"), r"\1<REDACTED>"),
    (
        re.compile(r"(checkout\.stripe\.com/c/pay/cs_(?:test|live)_[A-Za-z0-9]+)#[A-Za-z0-9%_\-]+"),
        r"\1#<REDACTED>",
    ),
)
_LIVE_VALUE: Final[re.Pattern[str]] = re.compile(r"(?:sk|rk)_live_[A-Za-z0-9]")


class SandboxRefusal(SystemExit):
    """A safety precondition failed; the run stops before touching anything."""


# --------------------------------------------------------------------------- secrets


def read_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines of a .env file into memory.

    Parameters
    ----------
    path
        The file to read.

    Returns
    -------
    dict[str, str]
        Every assignment, comments and blanks skipped, surrounding quotes removed.
    """
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


@dataclass
class Secrets:
    """Every credential on this machine, in memory only, and the redaction built from them."""

    web: dict[str, str]
    root: dict[str, str]

    @classmethod
    def load(cls) -> Secrets:
        """Read only the two local configuration files."""
        return cls(read_env_file(REPO_ROOT / "web" / ".env"), read_env_file(REPO_ROOT / ".env"))

    @property
    def restricted_key(self) -> str:
        """The application's Stripe key (web/.env)."""
        return self.web.get("LYVURE_WEB_STRIPE_SECRET_KEY", "")

    @property
    def webhook_secret(self) -> str:
        """The webhook endpoint secret (web/.env)."""
        return self.web.get("LYVURE_WEB_STRIPE_WEBHOOK_SECRET", "")

    @property
    def internal_secret(self) -> str:
        """The bot's internal API secret (root .env)."""
        return self.root.get("INTERNAL_API_SECRET", "")

    def validate(self) -> None:
        """Reject the wrong mode, legacy catalog or unconfirmed restriction before networking."""
        if (
            not self.restricted_key.startswith("rk_test_")
            or any(_LIVE_VALUE.search(v) for env in (self.root, self.web) for v in env.values())
            or self.web.get("LYVURE_WEB_STRIPE_ALLOW_LIVE_MODE", "false").lower() != "false"
            or self.web.get("LYVURE_WEB_STRIPE_API_BASE", STRIPE_API).rstrip("/") != STRIPE_API
            or self.web.get("LYVURE_WEB_STRIPE_MANAGED_PAYMENTS_COUNTRY_BLOCK") != "test"
            or not self.web.get("LYVURE_WEB_STRIPE_PORTAL_CONFIGURATION_ID", "").startswith("bpc_")
            or not self.web.get("LYVURE_WEB_STRIPE_PRICES")
            or not self.webhook_secret.startswith("whsec_")
            or len(self.internal_secret) < 32
            or not hmac.compare_digest(
                self.internal_secret, self.web.get("LYVURE_WEB_BOT_INTERNAL_API_SECRET", "")
            )
        ):
            raise SandboxRefusal(
                "Check sandbox-only settings, four prices, internal secret, portal and country confirmation."
            )
        if self.web.get("LYVURE_WEB_STRIPE_PRICE_ID"):
            raise SandboxRefusal("Use only the four-price catalog for this run.")
        self.catalog()

    def catalog(self) -> Any:
        """Use production catalog validation, including optional founder prices."""
        from lyvure_web.price_plans import build_catalog

        return build_catalog(
            prices=self.web["LYVURE_WEB_STRIPE_PRICES"],
            founder_prices=self.web.get("LYVURE_WEB_STRIPE_FOUNDER_PRICES", ""),
            founder_until=self.web.get("LYVURE_WEB_FOUNDER_UNTIL", ""),
            legacy_price_id=self.web.get("LYVURE_WEB_STRIPE_PRICE_ID", ""),
        )

    def labelled(self) -> dict[str, str]:
        """Every secret value by label, high-entropy values only (a date is not a secret).

        Returns
        -------
        dict[str, str]
            Label to value.
        """
        values = {
            "restricted key (LYVURE_WEB_STRIPE_SECRET_KEY)": self.web.get(
                "LYVURE_WEB_STRIPE_SECRET_KEY", ""
            ),
            "webhook secret (LYVURE_WEB_STRIPE_WEBHOOK_SECRET)": self.web.get(
                "LYVURE_WEB_STRIPE_WEBHOOK_SECRET", ""
            ),
            "web internal API secret": self.web.get("LYVURE_WEB_BOT_INTERNAL_API_SECRET", ""),
            "bot internal API secret (INTERNAL_API_SECRET)": self.root.get(
                "INTERNAL_API_SECRET", ""
            ),
            "web Discord client secret": self.web.get("LYVURE_WEB_DISCORD_CLIENT_SECRET", ""),
            "web Discord bot token": self.web.get("LYVURE_WEB_DISCORD_BOT_TOKEN", ""),
            "bot DISCORD_TOKEN": self.root.get("DISCORD_TOKEN", ""),
            "bot LLM_API_KEY": self.root.get("LLM_API_KEY", ""),
        }
        return {label: value for label, value in values.items() if len(value) >= 16}

    def redact(self, text: str) -> str:
        """Remove every secret value and every credential-shaped string from text.

        Parameters
        ----------
        text
            Anything about to be printed or written.

        Returns
        -------
        str
            The text with exact values, Stripe's masked key form, bearer URLs and
            anything shaped like a Stripe credential replaced.
        """
        for label, value in sorted(self.labelled().items(), key=lambda item: -len(item[1])):
            text = text.replace(value, f"<REDACTED:{label}>")
        for pattern, replacement in _BEARER_URLS:
            text = pattern.sub(replacement, text)
        text = _MASKED_KEY_SHAPE.sub(lambda match: f"{match.group(1)}...<REDACTED>", text)
        return _CREDENTIAL_SHAPE.sub(lambda match: f"{match.group(1)}<REDACTED>", text)


# --------------------------------------------------------------------------- report


@dataclass
class Report:
    """The transcript and the pass/fail tally, every line redacted on the way in."""

    secrets: Secrets
    lines: list[str] = field(default_factory=list)
    passed: int = 0
    failed: int = 0

    def section(self, title: str) -> None:
        """Start a titled section."""
        self.lines += ["", "=" * 78, title, "=" * 78]
        print(f"\n== {title}", flush=True)

    def note(self, text: str = "") -> None:
        """Add a line of prose or evidence."""
        clean = self.secrets.redact(text)
        self.lines.append(clean)
        print(clean, flush=True)

    def check(self, description: str, condition: bool, detail: str = "") -> bool:
        """Record one check.

        Parameters
        ----------
        description
            What is asserted.
        condition
            Whether it holds.
        detail
            Evidence shown on failure.

        Returns
        -------
        bool
            The condition, so a caller can branch on it.
        """
        if condition:
            self.passed += 1
            self.note(f"  [PASS] {description}")
        else:
            self.failed += 1
            self.note(f"  [FAIL] {description}" + (f" -- {detail}" if detail else ""))
        return condition


# --------------------------------------------------------------------------- Stripe CLI (harness)


class StripeCli:
    """The Stripe CLI as the harness: full sandbox permissions, never the application's key.

    Every call checks the sandbox banner and refuses a livemode object. The Checkout
    Session ID is retained only for this run’s cleanup.
    """

    def __init__(self, account: str) -> None:
        self.account = account
        self.checkout_id: str | None = None

    def _run(self, arguments: list[str]) -> Any:
        completed = subprocess.run(
            ["stripe", *arguments], capture_output=True, text=True, timeout=180
        )
        if completed.returncode or f"({self.account})" not in completed.stderr:
            raise SandboxRefusal(
                "the Stripe CLI did not report the expected sandbox account; stopping"
            )
        start = completed.stdout.find("{")
        if start < 0:
            raise RuntimeError(f"the Stripe CLI returned no JSON (exit {completed.returncode})")
        data = json.loads(completed.stdout[start:])
        if isinstance(data, dict) and data.get("livemode") is True:
            raise SandboxRefusal("a livemode object came back from the CLI; stopping")
        return data

    def call(
        self,
        method: str,
        path: str,
        params: dict[str, str] | list[tuple[str, str]] | None = None,
    ) -> Any:
        """Call the API through the CLI.

        Parameters
        ----------
        method
            get, post or delete.
        path
            The API path.
        params
            Form parameters (not secrets; the CLI supplies its own credential).
        Returns
        -------
        Any
            The decoded JSON body.

        Raises
        ------
        RuntimeError
            For a Stripe error body.
        """
        arguments = [method, path, "--stripe-version", STRIPE_VERSION] + (
            ["--confirm"] if method == "delete" else []
        )
        items = params.items() if isinstance(params, dict) else (params or [])
        for key, value in items:
            arguments += ["-d", f"{key}={value}"]
        data = self._run(arguments)
        if isinstance(data, dict) and "error" in data:
            raise RuntimeError("Sandbox CLI request failed")
        return data

    def get(self, path: str, params: dict[str, str] | list[tuple[str, str]] | None = None) -> Any:
        """GET through the CLI."""
        return self.call("get", path, params)


def _listening(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.3)
        return probe.connect_ex(("127.0.0.1", port)) == 0


@dataclass
class Stack:
    """The local processes of the run, each in its own session, all on 127.0.0.1."""

    work: Path
    processes: dict[str, subprocess.Popen[bytes]] = field(default_factory=dict)
    next_files_before: set[str] = field(default_factory=set)

    def _environment(self) -> dict[str, str]:
        environment = {
            k: os.environ[k]
            for k in ("PATH", "HOME", "LANG", "TMPDIR", "SYSTEMROOT")
            if k in os.environ
        }
        environment["HF_HUB_OFFLINE"] = "1"
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(BACKEND_DIR), str(SCRIPTS_DIR), str(REPO_ROOT / "src")]
        )
        environment["SBX_WORK_DIR"] = str(self.work)
        return environment

    def commands(self) -> dict[str, tuple[list[str], Path, dict[str, str], int]]:
        """The command, directory, environment and port of each process."""
        python = sys.executable
        environment = self._environment()
        script = str(Path(__file__).resolve())
        backend_env = {
            **environment,
            "SBX_DISCORD_API_BASE": f"http://127.0.0.1:{DISCORD_PORT}/api/v10",
            "SBX_BOT_API_URL": f"http://127.0.0.1:{BOT_PORT}",
        }
        return {
            "bot": ([python, script, "--serve", "bot"], REPO_ROOT, environment, BOT_PORT),
            "discord": (
                [
                    python,
                    "-m",
                    "uvicorn",
                    "verify_oauth_fixtures:build_fake",
                    "--factory",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(DISCORD_PORT),
                    "--log-level",
                    "warning",
                ],
                REPO_ROOT,
                environment,
                DISCORD_PORT,
            ),
            "backend": (
                [
                    python,
                    "-m",
                    "uvicorn",
                    "verify_stripe_sandbox:build_backend",
                    "--factory",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(BACKEND_PORT),
                    "--log-level",
                    "debug",
                ],
                REPO_ROOT,
                backend_env,
                BACKEND_PORT,
            ),
            "frontend": (
                [
                    str(FRONTEND_DIR / "node_modules" / ".bin" / "next"),
                    "dev",
                    "-p",
                    str(FRONTEND_PORT),
                    "-H",
                    "127.0.0.1",
                ],
                FRONTEND_DIR,
                {
                    **environment,
                    "LYVURE_WEB_BACKEND_ORIGIN": f"http://127.0.0.1:{BACKEND_PORT}",
                    "NEXT_TELEMETRY_DISABLED": "1",
                },
                FRONTEND_PORT,
            ),
            "capture": (
                [python, script, "--serve", "capture"],
                REPO_ROOT,
                environment,
                CAPTURE_PORT,
            ),
        }

    def start(self, *names: str) -> None:
        """Start the named processes and wait until each listens."""
        self.next_files_before = self.next_files_before or {p.name for p in FRONTEND_DIR.iterdir()}
        for name in names:
            command, directory, environment, port = self.commands()[name]
            if _listening(port):
                raise SandboxRefusal(
                    f"port {port} ({name}) is already in use; stop whatever holds it"
                )
            log = (self.work / "logs" / f"{name}.log").open("ab")
            process = subprocess.Popen(
                command,
                cwd=directory,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.processes[name] = process
            deadline = time.monotonic() + (180 if name == "frontend" else 45)
            while not _listening(port):
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(
                        f"{name} did not start; see {self.work / 'logs' / (name + '.log')}"
                    )
                time.sleep(0.2)

    def stop(self, *names: str) -> None:
        """Stop the named processes (all when none are named), children included."""
        for name in names or tuple(reversed(list(self.processes))):
            process = self.processes.pop(name, None)
            if process is None:
                continue
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
        if not self.processes:
            # next dev writes AGENTS.md and CLAUDE.md into the frontend on first
            # start; a verification run must leave the working tree as it found it.
            for created in (
                {p.name for p in FRONTEND_DIR.iterdir()} - self.next_files_before - {".next"}
            ):
                if created in {"AGENTS.md", "CLAUDE.md"}:
                    (FRONTEND_DIR / created).unlink()


def build_backend() -> Any:
    """uvicorn factory: the real web backend, web/.env's Stripe values, the Discord stand-in.

    Returns
    -------
    Any
        The FastAPI application.

    Notes
    -----
    The Discord client secret and bot token are replaced by the stand-in's
    fixtures. The isolated backend uses validated Stripe values from web/.env.
    """
    import logging

    from pydantic import SecretStr

    from lyvure_web.app import create_app
    from lyvure_web.config import WebSettings
    from verify_oauth_fixtures import BOT_TOKEN, CLIENT_ID, CLIENT_SECRET

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        stream=sys.stdout,
        force=True,
    )
    bag = Secrets.load()
    bag.validate()
    settings = WebSettings(  # type: ignore[call-arg]
        _env_file=None,
        stripe_secret_key=SecretStr(bag.restricted_key),
        stripe_webhook_secret=SecretStr(bag.webhook_secret),
        stripe_prices=bag.web["LYVURE_WEB_STRIPE_PRICES"],
        stripe_founder_prices=bag.web.get("LYVURE_WEB_STRIPE_FOUNDER_PRICES", ""),
        founder_until=bag.web.get("LYVURE_WEB_FOUNDER_UNTIL", ""),
        stripe_managed_payments_country_block="test",
        stripe_portal_configuration_id=bag.web["LYVURE_WEB_STRIPE_PORTAL_CONFIGURATION_ID"],
        bot_internal_api_secret=SecretStr(bag.internal_secret),
        discord_client_id=CLIENT_ID,
        discord_client_secret=SecretStr(CLIENT_SECRET),
        discord_bot_token=SecretStr(BOT_TOKEN),
        discord_api_base=os.environ["SBX_DISCORD_API_BASE"],
        bot_internal_api_url=os.environ["SBX_BOT_API_URL"],
        log_level="DEBUG",
    )
    return create_app(settings)


class FixtureDiscord:
    """The same single manageable guild and human as verify_oauth_fixtures."""

    def is_ready(self) -> bool:
        """Return the readiness of the fixed local roster."""
        return True

    def get_guild(self, guild_id: int, /) -> Any:
        """Expose the gateway view only for the test guild."""
        return self if guild_id == int(FIXTURE_GUILD) else None

    unavailable = False

    async def fetch_member(self, actor_id: int) -> Any:
        """Emulate the independent fresh member check on every billing write."""
        from types import SimpleNamespace

        return SimpleNamespace(
            bot=False,
            guild_permissions=SimpleNamespace(
                administrator=False, manage_guild=actor_id == int(FIXTURE_USER)
            ),
        )


def serve_bot_harness(work: Path) -> None:
    """The bot's side: the real internal API and plan gate, enforced, on a throwaway database.

    Parameters
    ----------
    work
        Private temporary directory for the disposable database.
    """
    import logging

    import aiosqlite
    from pydantic import SecretStr

    from lyvure.billing import PlanGate
    from lyvure.billing.internal_api import start_internal_api
    from lyvure.config import BillingMode, Settings
    from lyvure.db import init_schema
    from lyvure.db.subscriptions import load_subscription_records, verify_subscriptions_schema

    def clock() -> datetime:
        return datetime.now(UTC)

    async def run() -> None:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
            stream=sys.stdout,
        )
        logging.getLogger("aiosqlite").setLevel(logging.INFO)
        settings = Settings(  # type: ignore[call-arg]
            _env_file=None,
            discord_token=SecretStr("sandbox-harness-never-connects-to-discord"),
            billing_mode=BillingMode.ENFORCED,
            plan_tiers_enabled=True,
            internal_api_secret=SecretStr(read_env_file(REPO_ROOT / ".env")["INTERNAL_API_SECRET"]),
            internal_api_host="127.0.0.1",
            internal_api_port=BOT_PORT,
            database_path=str(work / "bot.db"),
        )
        connection = await aiosqlite.connect(work / "bot.db")
        await init_schema(connection)
        await verify_subscriptions_schema(connection)
        gate = PlanGate.from_settings(
            settings, records=await load_subscription_records(connection), clock=clock
        )
        assert settings.internal_api_secret is not None
        server = await start_internal_api(
            connection,
            gate,
            secret=settings.internal_api_secret,
            host="127.0.0.1",
            port=BOT_PORT,
            discord=FixtureDiscord(),
            clock=clock,
        )
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(signum, stop.set)
        await stop.wait()
        await server.stop()
        await connection.close()

    asyncio.run(run())


def serve_capture_hop(work: Path) -> None:
    """127.0.0.1:3000 -> Next.js on 3001, recording each webhook delivery's exact bytes first.

    Parameters
    ----------
    work
        The run's work directory; deliveries go to captures/ with mode 600.
    """
    import aiohttp
    from aiohttp import web

    captures = work / "captures"
    captures.mkdir(exist_ok=True)
    hop = {"host", "content-length", "connection", "transfer-encoding", "keep-alive"}

    async def forward(request: web.Request) -> web.StreamResponse:
        body = await request.read()
        stamp = f"{time.time():.6f}"
        is_webhook = request.method == "POST" and request.path == "/api/stripe/webhook"
        if is_webhook:
            (captures / f"{stamp}.body").write_bytes(body)
            (captures / f"{stamp}.headers.json").write_text(
                json.dumps(list(request.headers.items()))
            )
            for suffix in (".body", ".headers.json"):
                os.chmod(captures / f"{stamp}{suffix}", 0o600)
        headers = {k: v for k, v in request.headers.items() if k.lower() not in hop}
        async with (
            aiohttp.ClientSession(auto_decompress=True) as session,
            session.request(
                request.method,
                f"http://127.0.0.1:{FRONTEND_PORT}{request.path_qs}",
                headers=headers,
                data=body,
                allow_redirects=False,
            ) as upstream,
        ):
            payload = await upstream.read()
            response = web.Response(status=upstream.status, body=payload)
            for key, value in upstream.headers.items():
                if key.lower() not in hop and key.lower() != "content-encoding":
                    response.headers.add(key, value)
        if is_webhook:
            (captures / f"{stamp}.response.json").write_text(
                json.dumps({"status": upstream.status, "body": payload.decode("utf-8", "replace")})
            )
        return response

    app = web.Application(client_max_size=4 * 1024 * 1024)
    app.router.add_route("*", "/{tail:.*}", forward)
    web.run_app(app, host="127.0.0.1", port=CAPTURE_PORT, access_log=None, print=None)


# --------------------------------------------------------------------------- the run


@dataclass
class Run:
    """State shared by the steps of one verification run."""

    secrets: Secrets
    report: Report
    cli: StripeCli
    stack: Stack
    work: Path
    session_cookie: str = ""

    def key_headers(self, key: str | None = None) -> dict[str, str]:
        """Authorization and version headers for a direct call with the application's key."""
        return {
            "Authorization": f"Bearer {key or self.secrets.restricted_key}",
            "Stripe-Version": STRIPE_VERSION,
        }

    def db(self) -> sqlite3.Connection:
        """A read-only connection to the bot harness's database."""
        connection = sqlite3.connect(f"file:{self.work / 'bot.db'}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def stored(self, subscription_id: str) -> dict[str, Any] | None:
        """The bot's stored row for one subscription."""
        with self.db() as connection:
            row = connection.execute(
                "SELECT * FROM guild_subscriptions WHERE subscription_id = ?", (subscription_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def ledger(self, subscription_id: str | None = None) -> list[str]:
        """Event IDs in the bot's processed-event ledger."""
        with self.db() as connection:
            if subscription_id is None:
                rows = connection.execute("SELECT event_id FROM stripe_processed_events").fetchall()
            else:
                rows = connection.execute(
                    "SELECT event_id FROM stripe_processed_events WHERE subscription_id = ?",
                    (subscription_id,),
                ).fetchall()
        return [row[0] for row in rows]

    def settle(self, *, timeout: float = 60.0, quiet: float = 6.0) -> None:
        """Wait until the ledger has stopped growing for `quiet` seconds."""
        deadline = time.monotonic() + timeout
        last, last_change = len(self.ledger()), time.monotonic()
        while time.monotonic() < deadline:
            time.sleep(1.0)
            now = len(self.ledger())
            if now != last:
                last, last_change = now, time.monotonic()
            elif time.monotonic() - last_change >= quiet:
                return

    def plan(self, guild_id: str) -> dict[str, Any]:
        """The live gate's answer for one guild, through the internal API the web backend uses."""
        response = httpx.post(
            f"http://127.0.0.1:{BOT_PORT}/internal/v1/guilds/plans",
            headers={"Authorization": f"Bearer {self.secrets.internal_secret}"},
            json={"guild_ids": [guild_id]},
            timeout=10,
        )
        return dict(response.json()["plans"][guild_id])

    def subscription(self, subscription_id: str) -> dict[str, Any]:
        """Fetch a subscription with its latest invoice expanded in memory."""
        payload: dict[str, Any] = self.cli.get(
            f"/v1/subscriptions/{subscription_id}", [("expand[]", "latest_invoice")]
        )
        return payload

    def browser(self, method: str, path: str, body: dict[str, Any] | None = None) -> httpx.Response:
        """A same-origin browser request through localhost:3000 with the stand-in session."""
        headers = {"Cookie": f"lyvure_session={self.session_cookie}"}
        if body is not None:
            headers.update(
                {
                    "Content-Type": "application/json",
                    "Origin": "http://localhost:3000",
                    "Sec-Fetch-Site": "same-origin",
                    "X-Lyvure-Request": "setup",
                }
            )
        return httpx.request(
            method,
            f"http://localhost:{CAPTURE_PORT}{path}",
            headers=headers,
            content=None if body is None else json.dumps(body),
            timeout=60,
        )

    def login(self) -> None:
        """Log the fixture moderator in through the Discord stand-in."""
        with httpx.Client(timeout=30, follow_redirects=False) as http:
            start = http.get(f"http://localhost:{CAPTURE_PORT}/api/auth/login")
            state_match = re.search(r"[?&]state=([^&]+)", start.headers["location"])
            assert state_match is not None
            state = state_match.group(1)
            code = http.post(
                f"http://127.0.0.1:{DISCORD_PORT}/__fake__/issue-code",
                json={"user_id": FIXTURE_USER},
            ).json()["code"]
            callback = http.get(
                f"http://localhost:{CAPTURE_PORT}/api/auth/callback",
                params={"code": code, "state": state},
                headers={"Cookie": f"lyvure_oauth_state={start.cookies['lyvure_oauth_state']}"},
            )
        self.session_cookie = next(
            value.split(";", 1)[0].split("=", 1)[1]
            for value in callback.headers.get_list("set-cookie")
            if value.startswith("lyvure_session=")
        )


def step_safety(run: Run) -> None:
    """Refuse to go on unless every sandbox precondition holds."""
    report, bag = run.report, run.secrets
    report.section("STEP 0 -- sandbox-only preconditions")
    bag.validate()
    probe = httpx.get(
        f"{STRIPE_API}/v1/payouts",
        headers=run.key_headers(),
        params={"limit": "1"},
        timeout=30,
    )
    message = str((probe.json().get("error") or {}).get("message", ""))
    accounts = set(re.findall(r"acct_[A-Za-z0-9]+", message))
    if not report.check(
        "the key cannot read payouts, and Stripe names its account as the sandbox",
        probe.status_code == 403 and accounts == {run.cli.account},
        f"HTTP {probe.status_code}",
    ):
        raise SandboxRefusal("the key's account or its breadth is not what this run requires")
    account = run.cli.get("/v1/account")
    _require(
        run, "the Stripe CLI is logged in to the same sandbox", account.get("id") == run.cli.account
    )
    listeners = subprocess.run(
        ["pgrep", "-f", "stripe listen"], capture_output=True, text=True
    ).stdout.split()
    if not report.check("a `stripe listen` process is running", bool(listeners)):
        raise SandboxRefusal("start `stripe listen` first (see this script's docstring)")
    printed = subprocess.run(
        ["stripe", "listen", "--print-secret"], capture_output=True, text=True, timeout=60
    ).stdout.strip()
    if not report.check(
        "the listener's signing secret equals LYVURE_WEB_STRIPE_WEBHOOK_SECRET (by hash)",
        hmac.compare_digest(printed, bag.webhook_secret),
    ):
        raise SandboxRefusal("the listener signs with a different secret than web/.env holds")
    report.check(
        "INTERNAL_API_SECRET equals LYVURE_WEB_BOT_INTERNAL_API_SECRET (by hash)",
        hmac.compare_digest(
            bag.internal_secret, bag.web.get("LYVURE_WEB_BOT_INTERNAL_API_SECRET", "")
        ),
    )


def step_permissions(run: Run) -> None:
    """A1: what the application's key may do, probed without creating anything."""
    report = run.report
    report.section("STEP A1 -- the restricted key's permissions (probes create nothing)")
    report.note(
        "  A POST with an unknown parameter is refused by validation (400) when permitted and by the"
    )
    report.note("  permission check (403) when not; Stripe checks the permission first.")
    expectations = [
        ("POST", "/v1/checkout/sessions", True),
        ("POST", "/v1/billing_portal/sessions", True),
        ("GET", "/v1/subscriptions", True),
        ("GET", "/v1/invoices", True),
        # Stufe 6b: reading the prices, changing a plan (Subscriptions: Write)
        # and planning a downgrade (also covered by Subscriptions: Write).
        ("GET", "/v1/prices", True),
        ("GET", "/v1/billing_portal/configurations", True),
        ("POST", "/v1/subscription_schedules", True),
        ("GET", "/v1/customers", False),
        ("GET", "/v1/refunds", False),
        ("POST", "/v1/webhook_endpoints", False),
        ("GET", "/v1/balance", False),
        ("GET", "/v1/events", False),
    ]
    for method, path, allowed in expectations:
        if method == "POST":
            response = httpx.post(
                f"{STRIPE_API}{path}",
                headers=run.key_headers(),
                data={"lyvure_verification_probe": "1"},
                timeout=30,
            )
        else:
            response = httpx.get(
                f"{STRIPE_API}{path}", headers=run.key_headers(), params={"limit": "1"}, timeout=30
            )
        granted = response.status_code == (400 if method == "POST" else 200)
        report.check(
            f"{method} {path}: {'allowed' if allowed else 'denied'}",
            granted if allowed else response.status_code == 403,
            f"HTTP {response.status_code}",
        )
    listing = httpx.get(
        f"{STRIPE_API}/v1/subscriptions",
        headers=run.key_headers(),
        params=(("limit", "1"), ("status", "all"), ("expand[]", "data.latest_invoice")),
        timeout=30,
    )
    report.check(
        "expanding latest_invoice is permitted (it needs Invoices: Read)",
        listing.status_code == 200,
        f"HTTP {listing.status_code}",
    )
    report.check(
        "the backend's startup self-check found the Invoices (read) permission (V-02)",
        _wait_for_log_line(
            run.work / "logs" / "backend.log", "Stripe key self-check passed", timeout=30
        ),
    )


def _wait_for_log_line(path: Path, needle: str, *, timeout: float) -> bool:
    """Whether `needle` appears in the log at `path` within `timeout` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and needle in path.read_text(errors="replace"):
            return True
        time.sleep(0.5)
    return False


def _open_hosted(url: str, *, host: str) -> None:
    """Open bearer URLs locally without exposing them in the transcript."""
    parsed = httpx.URL(url)
    if parsed.scheme != "https" or parsed.host != host or not webbrowser.open(url):
        raise SandboxRefusal("Could not open Stripe in the local browser")


def _require(run: Run, description: str, ok: bool) -> None:
    if not run.report.check(description, ok):
        raise SandboxRefusal(description)


def step_catalog(run: Run) -> None:
    """Check all configured prices and their dashboard tax settings before a purchase.

    The operator's CLI can expand the product. The application key never
    needs Products access. The final choice of tax category belongs to 7b.
    """
    from lyvure_web.stripe_prices import parse_price, price_problems

    catalog = run.secrets.catalog()
    prices = {}
    codes: set[str] = set()
    for price_id in catalog.all_price_ids():
        payload = run.cli.get(
            f"/v1/prices/{price_id}", [("expand[]", "product"), ("expand[]", "currency_options")]
        )
        prices[price_id] = parse_price(payload, expected_id=price_id)
        product = payload.get("product")
        _require(
            run,
            "Active sandbox product and sandbox price",
            payload.get("livemode") is False
            and isinstance(product, dict)
            and product.get("livemode") is False
            and product.get("active") is True,
        )
        tax_code = product.get("tax_code")
        if isinstance(tax_code, dict):
            tax_code = tax_code.get("id")
        _require(
            run,
            "Explicit tax category on the product",
            isinstance(tax_code, str) and re.fullmatch(r"txcd_[0-9]+", tax_code) is not None,
        )
        codes.add(tax_code)
        behavior = payload.get("tax_behavior")
        _require(
            run,
            "Explicit tax behavior on the sandbox price",
            behavior in ("exclusive", "inclusive"),
        )
        run.report.note("  Tax behavior is " + behavior)
        for option in (payload.get("currency_options") or {}).values():
            _require(
                run,
                "No conflicting currency tax behavior",
                option.get("tax_behavior") in (None, "unspecified", behavior),
            )
    _require(run, "Both plans use the same tax category", len(codes) == 1)
    _require(
        run,
        "Configured recurring catalog matches the web contract",
        not price_problems(catalog, prices),
    )


def step_checkout(run: Run) -> None:
    """Exercise the two country cases in one real hosted Checkout Session."""
    from lyvure_web.stripe_api import (
        CHECKOUT_INTEGRATION_IDENTIFIER,
        GUILD_METADATA_KEY,
        PURCHASER_METADATA_KEY,
        is_stripe_id,
        parse_subscription,
    )

    run.login()
    body = {"guild_id": FIXTURE_GUILD}
    page = run.browser("GET", f"/api/billing/guilds/{FIXTURE_GUILD}/plan")
    _require(
        run,
        "All four offers visible to the fixture manager",
        page.status_code == 200
        and len(page.json().get("offers") or []) == 4
        and page.json()["actions"]["buy"] is True,
    )
    response = run.browser(
        "POST", "/api/billing/checkout", body | {"plan": "pro", "interval": "month"}
    )
    _require(run, "Checkout through the dashboard", response.status_code == 200)
    url = response.json()["url"]
    match = re.search(r"/(cs_test_[a-zA-Z0-9]+)(?:[#?]|$)", url)
    if match is None:
        raise SandboxRefusal("Missing sandbox session ID")
    session_id = match.group(1)
    run.cli.checkout_id = session_id
    path = f"/v1/checkout/sessions/{session_id}"
    session = run.cli.get(path)
    _require(
        run,
        "Test subscription Checkout with Managed Payments and Lyvure metadata",
        (
            session.get("id") == session_id
            and session.get("livemode") is False
            and session.get("mode") == "subscription"
            and session.get("status") == "open"
            and (session.get("managed_payments") or {}).get("enabled") is True
            and session.get("integration_identifier") == CHECKOUT_INTEGRATION_IDENTIFIER
            and bool(session.get("payment_method_types"))
            and session.get("metadata")
            == {GUILD_METADATA_KEY: FIXTURE_GUILD, PURCHASER_METADATA_KEY: FIXTURE_USER}
        ),
    )
    _open_hosted(url, host="checkout.stripe.com")
    answer = input(
        "Use synthetic data for an uncovered country. Only after Stripe explicitly blocks the country, type BLOCKED: "
    )
    blocked = run.cli.get(path)
    _require(
        run,
        "Operator witnessed native refusal and session remains unpaid without a subscription",
        answer == "BLOCKED"
        and blocked.get("status") == "open"
        and not blocked.get("subscription")
        and blocked.get("payment_status") == "unpaid"
        and run.plan(FIXTURE_GUILD)["tier"] == "free",
    )
    input(
        "Use a supported test address and a successful Stripe test payment in the same session. Press Enter after completion. "
    )
    completed = run.cli.get(path)
    sub_id = completed.get("subscription")
    _require(
        run,
        "Checkout created a paid sandbox subscription",
        completed.get("status") == "complete"
        and completed.get("payment_status") == "paid"
        and is_stripe_id(sub_id, "sub"),
    )
    run.settle()
    snapshot = parse_subscription(run.subscription(sub_id), catalog=run.secrets.catalog())
    _require(
        run,
        "Dahlia service invoice, price, payer, mode and customer match",
        (
            snapshot.managed_payments
            and not snapshot.livemode
            and snapshot.paid_invoice_id is not None
            and snapshot.subscription_id == sub_id
            and snapshot.customer_id == completed.get("customer")
            and snapshot.guild_id == FIXTURE_GUILD
            and snapshot.purchaser_user_id == FIXTURE_USER
            and snapshot.plan == "pro"
            and snapshot.interval == "month"
        ),
    )
    row = run.stored(sub_id) or {}
    _require(
        run,
        "Webhook ledger and persisted period agree with the live gate",
        bool(run.ledger(sub_id))
        and row.get("managed_payments") == 1
        and row.get("paid_invoice_id") == snapshot.paid_invoice_id
        and row.get("paid_through") == snapshot.current_period_end
        and run.plan(FIXTURE_GUILD)["paid_through"] == snapshot.current_period_end,
    )
    _require(
        run,
        "Duplicate purchase refused",
        run.browser("POST", "/api/billing/checkout", body).status_code == 409,
    )
    verify_delivery(run, sub_id)
    portal = run.browser("POST", "/api/billing/portal", body)
    _require(run, "Portal configuration verified by backend", portal.status_code == 200)
    _open_hosted(portal.json()["url"], host="billing.stripe.com")
    _require(
        run,
        "Portal UI matches configuration",
        input(
            "Confirm payment method editing and period-end cancellation, no billing address, plan or quantity editing. Type SAFE: "
        )
        == "SAFE",
    )
    for action in ("upgrade", "downgrade", "downgrade/cancel"):
        result = run.browser("POST", f"/api/billing/plan/{action}", body)
        _require(run, f"Dashboard {action} completed", result.status_code == 200)
        current = run.subscription(sub_id)
        view = parse_subscription(current, catalog=run.secrets.catalog())
        _require(
            run,
            "Managed Payments retained after change",
            view.managed_payments
            and not view.livemode
            and view.plan == "pro_plus"
            and (view.schedule_id is not None) == (action == "downgrade"),
        )
        if action == "upgrade":
            _require(
                run,
                "Confirmed proration before Pro Plus",
                view.paid_change_invoice_id is not None
                and run.plan(FIXTURE_GUILD)["plan"] == "pro_plus",
            )


def verify_delivery(run: Run, subscription_id: str) -> None:
    """Replay only a fresh signed delivery for the subscription under test."""
    ledger = set(run.ledger(subscription_id))
    captures = run.work / "captures"
    for path in sorted(captures.glob("*.body"), reverse=True):
        payload = path.read_bytes()
        if json.loads(payload).get("id") not in ledger:
            continue
        headers = httpx.Headers(json.loads(path.with_suffix(".headers.json").read_text()))

        def replay(data: bytes, headers: httpx.Headers = headers) -> httpx.Response:
            return httpx.post(
                f"http://127.0.0.1:{CAPTURE_PORT}/api/stripe/webhook",
                content=data,
                headers={
                    "Stripe-Signature": headers["Stripe-Signature"],
                    "Content-Type": "application/json",
                },
                timeout=30,
            )

        _require(
            run,
            "Signed duplicate is idempotent",
            replay(payload).json().get("status") == "duplicate",
        )
        _require(run, "Modified body refused", replay(payload + b" ").status_code == 400)
        return
    raise SandboxRefusal("No signed Checkout delivery captured")


def step_leak_scan(run: Run, fabricated: list[str], extra_files: list[Path]) -> None:
    """Attack 2: every produced file and the transcript, scanned for exact values, with a canary."""
    report = run.report
    report.section("ATTACK 2 -- secret leak scan by value (positive control: a planted canary)")
    values = dict(run.secrets.labelled())
    for index, value in enumerate(fabricated, start=1):
        values[f"fabricated key #{index}"] = value
    canary = "lyvure-canary-" + secrets.token_hex(16)
    values["positive control canary"] = canary
    planted = run.work / "logs" / "canary.log"
    planted.write_text(f"planted: {canary}\n")
    files = [p for p in run.work.rglob("*") if p.is_file() and p.suffix != ".db"] + [
        p for p in extra_files if p.exists()
    ]
    transcript = "\n".join(report.lines)
    hits: dict[str, list[str]] = {label: [] for label in values}
    for path in files:
        content = path.read_bytes().decode("utf-8", "replace")
        for label, value in values.items():
            if value in content:
                hits[label].append(path.name)
    for label, value in values.items():
        if value in transcript:
            hits[label].append("<transcript>")
    report.note(f"  files scanned: {len(files)}, values searched: {len(values)}")
    for label, where in hits.items():
        if label == "positive control canary":
            report.check(
                "positive control: the canary is found exactly where it was planted",
                where == [planted.name],
                str(where),
            )
        else:
            report.check(f"{label}: no occurrence", not where, ", ".join(where))
    planted.unlink()


def cleanup(run: Run) -> None:
    """Expire the current session or cancel only the subscription it created."""
    from lyvure_web.stripe_api import is_stripe_id

    session_id = run.cli.checkout_id
    if not session_id:
        return
    path = f"/v1/checkout/sessions/{session_id}"
    session = run.cli.get(path)
    _require(
        run,
        "Cleanup identifies this run's test session",
        session.get("id") == session_id and session.get("livemode") is False,
    )
    sub = session.get("subscription")
    if is_stripe_id(sub, "sub"):
        canceled = run.cli.call("delete", f"/v1/subscriptions/{sub}")
        _require(run, "Test subscription canceled", canceled.get("status") == "canceled")
    elif session.get("status") == "open":
        expired = run.cli.call("post", path + "/expire")
        _require(run, "Open checkout expired", expired.get("status") == "expired")


@contextmanager
def running_stack(work: Path) -> Iterator[Stack]:
    """Start the local stack and always stop it again."""
    stack = Stack(work)
    try:
        stack.start("bot", "discord", "backend", "frontend", "capture")
        yield stack
    finally:
        stack.stop()


def main() -> int:
    """Run the verification and write the transcript.

    Returns
    -------
    int
        0 when every check passed, 1 otherwise, 2 when a safety precondition refused the run.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--account", help="expected sandbox account ID")
    parser.add_argument("--out", type=Path, help="new private report file outside the repository")
    parser.add_argument(
        "--run-sandbox", action="store_true", help="authorize the guided test-mode purchase"
    )
    parser.add_argument(
        "--keep-objects", action="store_true", help="leave test subscription for inspection"
    )
    parser.add_argument("--serve", choices=["bot", "capture"], help=argparse.SUPPRESS)
    arguments = parser.parse_args()

    if arguments.serve is not None:
        work = Path(os.environ["SBX_WORK_DIR"])
        (serve_bot_harness if arguments.serve == "bot" else serve_capture_hop)(work)
        return 0

    if not arguments.run_sandbox:
        parser.error("7e.6 only. Explicit --run-sandbox required.")
    if not re.fullmatch(r"acct_[a-zA-Z0-9]+", arguments.account or ""):
        parser.error("Pass --account with the expected sandbox account ID")
    if os.environ.get("STRIPE_API_KEY"):
        parser.error("Remove the Stripe CLI key override before running")
    if (
        arguments.out is None
        or arguments.out.exists()
        or not arguments.out.parent.is_dir()
        or arguments.out.resolve().is_relative_to(REPO_ROOT)
    ):
        parser.error("Choose a new private transcript path outside the repository")
    bag = Secrets.load()
    report = Report(bag)
    with tempfile.TemporaryDirectory(prefix="lyvure-stripe-verify-") as directory:
        work = Path(directory)
        for sub in ("logs", "captures"):
            (work / sub).mkdir(mode=0o700)
        run = Run(bag, report, StripeCli(arguments.account), Stack(work), work)
        try:
            step_safety(run)
            if report.failed:
                raise SandboxRefusal("Sandbox safety checks failed")
            with running_stack(work) as stack:
                run.stack = stack
                step_permissions(run)
                if report.failed:
                    raise SandboxRefusal("Restricted key permissions failed")
                step_catalog(run)
                step_checkout(run)
        except SandboxRefusal as exc:
            report.check("Guided run completed", False, str(exc))
        except (Exception, KeyboardInterrupt) as exc:
            report.check("Guided run completed", False, type(exc).__name__)
        finally:
            if not arguments.keep_objects:
                try:
                    cleanup(run)
                except (SandboxRefusal, Exception):
                    report.check("Check sandbox manually for the test subscription", False)
            step_leak_scan(run, [], [])
    report.note(f"Checks passed {report.passed}, failed {report.failed}")
    with os.fdopen(
        os.open(arguments.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8"
    ) as output:
        output.write("\n".join(report.lines) + "\n")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
