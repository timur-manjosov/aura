"""The supersession chain stays a forest of same-guild paths under any mix of writes.

Random sequences of the three chain writers -- `supersede_fact`,
`supersede_fact_with_existing_successor` and `forget_fact` -- across two guilds,
with every invariant checked after every step:

1. an active fact names no successor;
2. no fact names itself;
3. a successor exists and belongs to the same guild;
4. following successors never revisits a fact (no cycle).

A successor may be OLDER than the fact it retires (a moderator may name an
existing fact as the replacement); acyclicity holds anyway because a successor
must be active when it is named and a retired fact never becomes active again.

Writers that refuse an operation (already superseded, successor not active,
self-supersession) must leave the database byte for byte unchanged.
"""

from __future__ import annotations

import random
from collections.abc import AsyncIterator

import aiosqlite
import pytest

from lyvure.db.deletion import forget_fact
from lyvure.db.repository import (
    RepositoryError,
    create_fact,
    supersede_fact,
    supersede_fact_with_existing_successor,
)
from tests.privacy_data import CHANNEL_A, GUILD_A, GUILD_B, open_database

_EMBEDDING = bytes(16)


@pytest.fixture
async def conn() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_database()
    yield connection
    await connection.close()


async def _rows(conn: aiosqlite.Connection) -> list[tuple[int, int, str, int | None]]:
    async with conn.execute(
        "SELECT id, guild_id, status, superseded_by_id FROM facts ORDER BY id"
    ) as cursor:
        return [tuple(row) for row in await cursor.fetchall()]  # type: ignore[misc]


def _assert_chain_invariants(rows: list[tuple[int, int, str, int | None]]) -> None:
    by_id = {fact_id: (guild, status, successor) for fact_id, guild, status, successor in rows}
    for fact_id, (guild, status, successor) in by_id.items():
        if status == "active":
            assert successor is None, f"active fact {fact_id} names a successor"
        if successor is None:
            continue
        assert successor != fact_id, f"fact {fact_id} names itself"
        assert successor in by_id, f"fact {fact_id} names a missing successor"
        assert by_id[successor][0] == guild, f"fact {fact_id} crosses guilds"
        seen = {fact_id}
        current: int | None = successor
        while current is not None:
            assert current not in seen, f"cycle through fact {fact_id}"
            seen.add(current)
            current = by_id[current][2]


@pytest.mark.parametrize("seed", range(12))
async def test_random_chain_writes_keep_every_invariant(
    conn: aiosqlite.Connection, seed: int
) -> None:
    rng = random.Random(seed)
    message_id = 1
    for guild in (GUILD_A, GUILD_B):
        for _ in range(4):
            await create_fact(
                conn,
                guild_id=guild,
                channel_id=CHANNEL_A,
                message_id=message_id,
                content=f"fact {message_id}",
                embedding=_EMBEDDING,
            )
            message_id += 1

    for _ in range(60):
        rows = await _rows(conn)
        ids = [row[0] for row in rows] or [1]
        guild = rng.choice((GUILD_A, GUILD_B))
        operation = rng.randrange(3)
        before = rows
        try:
            if operation == 0:
                message_id += 1
                await supersede_fact(
                    conn,
                    old_fact_id=rng.choice(ids),
                    guild_id=guild,
                    channel_id=CHANNEL_A,
                    message_id=message_id,
                    content=f"fact {message_id}",
                    embedding=_EMBEDDING,
                )
            elif operation == 1:
                await supersede_fact_with_existing_successor(
                    conn,
                    old_fact_id=rng.choice(ids),
                    new_fact_id=rng.choice(ids),
                    guild_id=guild,
                )
            else:
                await forget_fact(conn, guild_id=guild, fact_id=rng.choice(ids))
        except RepositoryError:
            assert await _rows(conn) == before, "a refused write changed the database"
        _assert_chain_invariants(await _rows(conn))
