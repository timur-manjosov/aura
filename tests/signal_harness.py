"""Send real OS signals to a disposable service only at an explicit boundary."""

from __future__ import annotations

import asyncio
import os
import signal
import sys

from tests.offline_storage import LocalStore

_CHILD_TIMEOUT = 90


async def interrupt(store: LocalStore, how: str, *, busy: bool = False) -> None:
    """Arm either the offline startup probe or the fleet under load.

    Notes
    -----
    Material travels through a pipe, never the command line. The timeout
    only detects hangs. The child reports the precise point of interruption.
    """
    assert how in {"term", "crash"}
    env = {
        name: os.environ[name]
        for name in (
            "PATH",
            "TMPDIR",
            "HOME",
            "HF_HUB_OFFLINE",
            "FASTEMBED_CACHE_PATH",
            "PYTHONPYCACHEPREFIX",
        )
        if name in os.environ
    }
    env.update(
        PYTHONPATH="src:scripts:web/backend",
        PYTHONDONTWRITEBYTECODE="1",
        LITELLM_MODE="PRODUCTION",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        OPENBLAS_NUM_THREADS="1",
    )
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "tests.runtime_probe",
        str(store.directory),
        "busy" if busy else how,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        assert child.stdin is not None and child.stdout is not None
        child.stdin.write(((store.key or "") + "\n").encode())
        await child.stdin.drain()
        child.stdin.close()
        async with asyncio.timeout(_CHILD_TIMEOUT):
            line = await child.stdout.readline()
            assert line.strip() == b"COLLECTIBLE"
            while (line := await child.stdout.readline()) and line.strip() != b"ARMED":
                pass
            assert line.strip() == b"ARMED"
            child.send_signal(signal.SIGTERM if how == "term" else signal.SIGKILL)
            result = await child.wait()
            progress = await child.stdout.read()
            if how == "term":
                assert result == 0 and b"JOINED\nCLOSED" in progress
            else:
                assert result == -signal.SIGKILL
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
