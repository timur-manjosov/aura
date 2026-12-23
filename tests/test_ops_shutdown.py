"""Exercise process signals and cancellation order without a network."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from aura.privacy.requests import reapply_ledger
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.test_client_wiring import _client, _make_message, _started_client


@pytest.mark.skipif(sys.platform == "win32", reason="Linux container signals")
@pytest.mark.parametrize("how", ["term", "crash"])
async def test_real_signal_at_known_boundary(store: LocalStore, how: str) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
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
        PYTHONPATH="src:scripts",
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
        how,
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
        async with asyncio.timeout(90):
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
    async with store.open() as db, store.ledger() as ledger:
        removed = await reapply_ledger(db, ledger)
        assert bool(removed.total) is (how == "crash")
        assert await db.execute_fetchall("PRAGMA integrity_check") == [("ok",)]
        assert await db.execute_fetchall("SELECT COUNT(*) FROM facts") == [(int(how == "term"),)]
        assert await db.execute_fetchall("SELECT COALESCE(SUM(count),0) FROM proactive_intake") == [
            (int(how == "term"),)
        ]
        assert (await reapply_ledger(db, ledger)).total == 0


async def test_shutdown_continues_after_worker_and_listener_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _client()
    client.db = db = AsyncMock()
    client.internal_api = server = MagicMock()
    server.stop = AsyncMock(side_effect=RuntimeError("private sample"))
    client.deletion_ledger = ledger = MagicMock()
    ledger.close = AsyncMock()
    ended = asyncio.Event()

    async def failed() -> None:
        ended.set()
        raise RuntimeError("private sample")

    client.backfill_worker = task = asyncio.create_task(failed())
    await ended.wait()
    with patch.object(discord.Client, "close", AsyncMock()) as close:
        await asyncio.gather(client.close(), client.close())
        await client.close()
    assert task.done() and task.exception()
    close.assert_awaited_once()
    ledger.close.assert_awaited_once()
    db.close.assert_awaited_once()
    assert "private sample" not in caplog.text
    assert "SHUTDOWN" in caplog.text


async def test_incoming_work_finishes_before_the_writer_closes() -> None:
    client = _started_client()
    client.db = db = AsyncMock()
    active = asyncio.Event()
    order = []

    async def dispatch(*args: object, **kwargs: object) -> None:
        active.set()
        try:
            await asyncio.Event().wait()
        finally:
            order.append("dispatch")

    db.close.side_effect = lambda: order.append("db")
    with (
        patch.object(discord.Client, "close", AsyncMock()),
        patch("aura.main.handle_message", dispatch),
        patch("aura.main.handle_extraction_message", AsyncMock()),
    ):
        work = asyncio.create_task(client.on_message(_make_message()))
        await active.wait()
        try:
            await client.close()
            assert work.done()
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
    assert order == ["dispatch", "db"]
    assert client._dispatches == {}


@pytest.mark.parametrize("fault", [RuntimeError, OSError])
def test_unexpected_boot_errors_are_actionable_and_content_free(
    fault: type[Exception], caplog: pytest.LogCaptureFixture
) -> None:
    from aura import main

    detail = "synthetic untrusted input"
    with (
        patch.object(main, "configure_logging"),
        patch.object(main, "load_settings", return_value=MagicMock()),
        patch.object(main, "get_translator"),
        patch.object(main, "create_client"),
        patch.object(main, "serve", side_effect=fault(detail)),
        pytest.raises(SystemExit) as stopped,
    ):
        main.main()
    assert stopped.value.code == 1
    assert detail not in caplog.text and "OPERATOR ALARM" in caplog.text


def test_acceptance_removes_work_files_even_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed rehearsal must leave neither bodies nor a generated backup."""
    from pathlib import Path
    from subprocess import CompletedProcess

    from scripts import _local_acceptance as acceptance

    scratch: list[Path] = []
    monkeypatch.setenv("AURA_FAKE_SETTING", "local only")

    def fail(
        command: list[str], *, cwd: Path, env: dict[str, str], check: bool
    ) -> CompletedProcess[str]:
        assert "AURA_FAKE_SETTING" not in env and env["HF_HUB_OFFLINE"] == "1"
        assert cwd == acceptance.ROOT and not check
        assert "-p" in command and "no:cacheprovider" in command
        work = Path(command[command.index("--basetemp") + 1])
        assert work.parent.is_dir() and not work.exists()
        assert work.parent.stat().st_mode & 0o077 == 0
        assert env["TMPDIR"] == str(work.parent)
        work.mkdir()
        (work / "synthetic.db").touch()
        scratch.append(work)
        return CompletedProcess(command, 1)

    monkeypatch.setattr(acceptance.subprocess, "run", fail)
    assert acceptance.run_checks(bot=("ops_shutdown",), web=()) == 1
    assert len(scratch) == 1 and not scratch[0].parent.exists()
