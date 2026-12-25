"""One time budget per Discord operation. Cancellation stays with its owner."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from http import HTTPStatus
from typing import Final

import aiohttp
import discord

# Allow routine SDK waits. Do not retain a payload indefinitely on a stalled route.
STEP_TIMEOUT_SECONDS: Final = 60.0
NETWORK_ERRORS: Final = (aiohttp.ClientError, OSError, discord.RateLimited)
DISCORD_FAILURES: Final = (*NETWORK_ERRORS, discord.HTTPException)


async def discord_step[T](operation: Awaitable[T]) -> T:
    """Bound a lookup, a send or an interaction's wait for its turn.

    Notes
    -----
    A timed-out send may already have reached the recipient. This helper
    never retries. The caller owns any reservation and delivery receipt.
    """
    async with asyncio.timeout(STEP_TIMEOUT_SECONDS):
        return await operation


def temporary(error: discord.HTTPException) -> bool:
    """Keep transient errors separate from a missing channel or rejected card."""
    return (
        error.status in (HTTPStatus.REQUEST_TIMEOUT, HTTPStatus.TOO_MANY_REQUESTS)
        or error.status >= HTTPStatus.INTERNAL_SERVER_ERROR
    )
