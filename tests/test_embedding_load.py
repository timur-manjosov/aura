"""Fair access to the shared default executor under synthetic gateway pressure."""

from __future__ import annotations

import asyncio
from typing import Final
from unittest.mock import AsyncMock, patch

import discord
import numpy as np
import pytest

from lyvure.embeddings import embed_text, message_embeddings
from tests.test_client_wiring import _make_message, _started_client

# CPython starts the default pool with capacity for at least five workers.
_MAX_GATEWAY_WORK: Final = 4
_BURST: Final = _MAX_GATEWAY_WORK * 2
_TIMEOUT: Final = 10
_VECTOR: Final = np.arange(4, dtype=np.float32)


@pytest.mark.parametrize("native_error", [False, True])
async def test_gateway_work_waits_outside_the_pool_even_on_cancellation(
    native_error: bool,
) -> None:
    """Hold admitted worker jobs at a barrier. A direct request must pass the queue."""
    client = _started_client()
    model = client.embedding_model
    assert model is not None
    loop = asyncio.get_running_loop()
    jobs: asyncio.Queue[asyncio.Future[np.ndarray]] = asyncio.Queue()
    pending: list[asyncio.Future[np.ndarray]] = []
    ready = asyncio.Event()
    entered = 0

    def submit(*_: object) -> asyncio.Future[np.ndarray]:
        future: asyncio.Future[np.ndarray] = loop.create_future()
        jobs.put_nowait(future)
        pending.append(future)
        return future

    async def classify(message: discord.Message, **_: object) -> None:
        nonlocal entered
        with message_embeddings(message):
            entered += 1
            if entered == _BURST:
                ready.set()
            observed = await embed_text(model, message.content)
            assert np.array_equal(observed, _VECTOR)

    tasks: list[asyncio.Future[None]] = []
    direct: asyncio.Task[np.ndarray] | None = None
    with (
        patch("lyvure.main.handle_message", classify),
        patch("lyvure.main.handle_extraction_message", AsyncMock()),
        patch.object(loop, "run_in_executor", submit),
    ):
        try:
            async with asyncio.timeout(_TIMEOUT):
                for i in range(_BURST):
                    message = _make_message()
                    message.id += i
                    tasks.append(asyncio.ensure_future(client.on_message(message)))
                await ready.wait()
                count = jobs.qsize()
                assert 0 < count <= _MAX_GATEWAY_WORK
                admitted = [jobs.get_nowait() for _ in range(count)]

                direct = asyncio.create_task(embed_text(model, "direct request"))
                (await jobs.get()).set_result(_VECTOR)
                assert np.array_equal(await direct, _VECTOR)

                # Withdrawing a waiter starts no work. Withdrawing a reader
                # does not stop a native job that is already running.
                for cancelled in (tasks[-1], tasks[0]):
                    cancelled.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await cancelled
                assert jobs.empty() and not admitted[0].done()
                if native_error:
                    admitted[0].set_exception(RuntimeError("reader already gone"))
                else:
                    admitted[0].set_result(_VECTOR)

                for _ in range(_BURST - count - 1):
                    (await jobs.get()).set_result(_VECTOR)
                for other in admitted[1:]:
                    other.set_result(_VECTOR)
                await asyncio.gather(*tasks[1:-1])
                assert len(pending) == _BURST
                assert not client._dispatches
        finally:
            if direct:
                direct.cancel()
                await asyncio.gather(direct, return_exceptions=True)
            for task in tasks:
                task.cancel()
            for future in pending:
                if not future.done():
                    future.set_result(_VECTOR)
            await asyncio.gather(*tasks, return_exceptions=True)


async def test_submission_failures_leave_capacity_for_the_next_message() -> None:
    """A rejected worker submission has no completion callback to free its slot."""
    client = _started_client()
    model = client.embedding_model
    assert model is not None
    loop = asyncio.get_running_loop()

    async def rejected(message: discord.Message, **_: object) -> None:
        with pytest.raises(RuntimeError, match="worker stopped"):
            await embed_text(model, message.content)

    async with asyncio.timeout(_TIMEOUT):
        with (
            patch("lyvure.main.handle_message", rejected),
            patch("lyvure.main.handle_extraction_message", AsyncMock()),
            patch.object(loop, "run_in_executor", side_effect=RuntimeError("worker stopped")),
        ):
            for _ in range(_BURST):
                await client.on_message(_make_message())
    assert not client._dispatches
