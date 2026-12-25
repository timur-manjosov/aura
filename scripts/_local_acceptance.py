"""Run a fixed set of acceptance tests in a fresh, offline process."""

from __future__ import annotations

import ipaddress
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[1]
_ENV: Final = (
    "PATH",
    "HOME",
    "LANG",
    "TMPDIR",
    "SYSTEMROOT",
    "FASTEMBED_CACHE_PATH",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


def _require_loopback(event: str, args: tuple[object, ...]) -> None:
    """Permit only local fixture transports, including aiohttp's local TCP server."""
    if event not in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        return
    address = args[0] if event == "socket.getaddrinfo" else args[1]
    if isinstance(address, tuple):
        address = address[0]
    if address in {None, "localhost", b"localhost"}:
        return
    try:
        if ipaddress.ip_address(str(address)).is_loopback:
            return
    except ValueError:
        pass
    raise RuntimeError("The offline acceptance suite attempted a non-local connection")


def offline_environment() -> dict[str, str]:
    """Pass only local fixture settings into a fresh Python process."""
    env = {name: os.environ[name] for name in _ENV if name in os.environ}
    env.update(
        HF_HUB_OFFLINE="1",
        LITELLM_MODE="PRODUCTION",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    return env


def run_checks(*, bot: tuple[str, ...], web: tuple[str, ...]) -> int:
    """Run the specified modules under the same Python as the caller.

    Notes
    -----
    An allowlist removes service credentials and opt-ins before importing
    application code. The child installs its network check before pytest
    collection. The test fixtures provide all external services.
    """
    env = offline_environment()
    files = [
        f"{folder}/test_{module}.py"
        for folder, modules in (("tests", bot), ("web/backend/tests", web))
        for module in modules
    ]
    with tempfile.TemporaryDirectory(prefix="lyvure-check-") as directory:
        env["TMPDIR"] = directory
        command = [
            sys.executable,
            __file__,
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(Path(directory) / "fixtures"),
            *files,
        ]
        return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    sys.addaudithook(_require_loopback)
    import pytest

    sys.path.insert(0, str(ROOT))
    raise SystemExit(
        pytest.main(
            [
                "-p",
                "pytest_asyncio.plugin",
                "-q",
                "--tb=short",
                "--show-capture=no",
                "-rs",
                *sys.argv[1:],
            ]
        )
    )
