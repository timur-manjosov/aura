"""Benchmark the similarity search and how long it holds the event loop (6c).

    python scripts/benchmark_similarity.py

Invented guilds of 200 to 5,000 facts with 0 or 6 variants each, random 384-
dimensional vectors, an in-memory database. Prints, per size: the database
reads, the scoring (old per-pair loop versus `rank_facts`), and the largest
event-loop stall seen during one search and while 20 run concurrently. No network, no
model download, no money. Not part of the test suite.
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import aiosqlite
import numpy as np

from aura.db.fact_variants import get_active_fact_variants
from aura.db.repository import get_active_facts, init_schema
from aura.embeddings import (
    EMBEDDING_DTYPE,
    best_similarity,
    find_similar_facts,
    group_variants_by_fact,
    rank_facts,
)

GUILD = 1
DIMENSION = 384
SIZES = ((200, 0), (200, 6), (2000, 0), (2000, 6), (5000, 6))
REPEATS = 15


class _RandomModel:
    """A stand-in for fastembed: a fixed pseudo-random vector per text."""

    def embed(self, documents: list[str], **_kwargs: object):
        for document in documents:
            seed = sum(document.encode()) % 2**32
            yield np.random.default_rng(seed).standard_normal(DIMENSION).astype(EMBEDDING_DTYPE)


async def _seed(conn: aiosqlite.Connection, facts: int, variants: int) -> None:
    rng = np.random.default_rng(0)
    created = "2026-12-01T00:00:00.000000+00:00"
    for index in range(facts):
        cursor = await conn.execute(
            "INSERT INTO facts (guild_id, channel_id, message_id, content, embedding, status, "
            "created_at) VALUES (?, 1, ?, ?, ?, 'active', ?)",
            (
                GUILD,
                index + 1,
                f"invented fact {index} " + "x" * 120,
                rng.standard_normal(DIMENSION).astype(EMBEDDING_DTYPE).tobytes(),
                created,
            ),
        )
        for variant in range(variants):
            await conn.execute(
                "INSERT INTO fact_variants (fact_id, content, embedding, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    cursor.lastrowid,
                    f"variant {variant}",
                    rng.standard_normal(DIMENSION).astype(EMBEDDING_DTYPE).tobytes(),
                    created,
                ),
            )
    await conn.commit()


async def _max_loop_stall(
    conn: aiosqlite.Connection, model: _RandomModel, concurrency: int
) -> float:
    stalls: list[float] = []
    running = True

    async def watch() -> None:
        while running:
            before = time.perf_counter()
            await asyncio.sleep(0.001)
            stalls.append(time.perf_counter() - before - 0.001)

    watcher = asyncio.create_task(watch())
    await asyncio.gather(
        *(
            find_similar_facts(conn, model, guild_id=GUILD, query=f"question {i}")  # type: ignore[arg-type]
            for i in range(concurrency)
        )
    )
    running = False
    await watcher
    return max(stalls) * 1000


async def main() -> None:
    model = _RandomModel()
    query = np.random.default_rng(1).standard_normal(DIMENSION).astype(EMBEDDING_DTYPE)
    print(
        "facts variants | read facts | read variants | old loop | rank_facts | "
        "max loop stall, 1 search | 20 concurrent"
    )
    for facts, variants in SIZES:
        conn = await aiosqlite.connect(":memory:")
        await init_schema(conn)
        await _seed(conn, facts, variants)
        reads_f, reads_v, old, new = [], [], [], []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            fact_rows = await get_active_facts(conn, GUILD)
            t1 = time.perf_counter()
            grouped = group_variants_by_fact(await get_active_fact_variants(conn, GUILD))
            t2 = time.perf_counter()
            scored = [(f, best_similarity(query, f, grouped)) for f in fact_rows]
            scored.sort(key=lambda pair: (-pair[1], pair[0].id))
            t3 = time.perf_counter()
            rank_facts(query, fact_rows, grouped, 5)
            t4 = time.perf_counter()
            reads_f.append(t1 - t0)
            reads_v.append(t2 - t1)
            old.append(t3 - t2)
            new.append(t4 - t3)
        stall_one = await _max_loop_stall(conn, model, 1)
        stall = await _max_loop_stall(conn, model, 20)
        await conn.close()
        print(
            f"{facts:5d} {variants:8d} | {statistics.median(reads_f) * 1e3:8.1f} ms | "
            f"{statistics.median(reads_v) * 1e3:10.1f} ms | {statistics.median(old) * 1e3:6.1f} ms"
            f" | {statistics.median(new) * 1e3:7.1f} ms | {stall_one:7.1f} ms | {stall:7.1f} ms"
        )


if __name__ == "__main__":
    asyncio.run(main())
