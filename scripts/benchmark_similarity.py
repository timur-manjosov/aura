"""Benchmark the similarity search and how long it holds the event loop (6c).

    python scripts/benchmark_similarity.py
    OPENBLAS_NUM_THREADS=1 python scripts/benchmark_similarity.py --hot-path

The hot-path mode measures independent cold and warm queries, paged
fact and variant reads, event-loop lag and ten concurrent callers. Use
`--samples` to pair identical query IDs across revisions.

Invented guilds of 200 to 5,000 facts with 0 or 6 variants each, random 384-
dimensional vectors, an in-memory database. Prints, per size: the database
reads, the scoring (old per-pair loop versus `rank_facts`), and the largest
event-loop stall seen during one search and while 20 run concurrently. No network, no
model download, no money. Not part of the test suite.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import aiosqlite
import numpy as np

from lyvure.db.fact_variants import get_active_fact_variants
from lyvure.db.repository import get_active_facts, init_schema
from lyvure.embeddings import (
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

    def embed(self, documents: list[str], **_kwargs: object) -> Iterator[np.ndarray]:
        for document in documents:
            # Preserve byte order so queries 12 and 21 do not share a seed.
            seed = list(document.encode("utf-8"))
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


def _summary(values: list[float]) -> dict[str, float]:
    """Report the median and the nearest-rank 95th percentile in milliseconds."""
    return {
        "median_ms": round(statistics.median(values), 3),
        "p95_ms": round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 3),
    }


async def _hot_path(facts: int, variants: int, *, samples: bool) -> None:
    """Measure the real async API on deterministic inputs. No provider traffic."""
    async with aiosqlite.connect(":memory:") as conn:
        await init_schema(conn)
        await _seed(conn, facts, variants)
        model = _RandomModel()
        reads = 0

        def trace(sql: str) -> None:
            nonlocal reads
            if sql.lstrip().upper().startswith("SELECT") and "embedding" in sql.lower():
                reads += 1

        async def query(number: int) -> list[int]:
            result = await find_similar_facts(
                conn, model, guild_id=GUILD, query=f"message {number}", top_k=5
            )
            return [fact.id for fact, _ in result]

        async def measure(number: int) -> tuple[float, float, list[int]]:
            # Observe the worst delay of a 1 ms heartbeat for this query.
            loop = asyncio.get_running_loop()
            start = loop.time()
            lags: list[float] = []
            done = asyncio.Event()
            running = True

            def tick(due: float) -> None:
                now = loop.time()
                lags.append(1000 * max(0.0, now - due))
                if running:
                    loop.call_at(now + 0.001, tick, now + 0.001)
                else:
                    done.set()

            loop.call_at(start + 0.001, tick, start + 0.001)
            try:
                ids = await query(number)
                elapsed = 1000 * (loop.time() - start)
            finally:
                running = False
            await done.wait()
            return elapsed, max(lags), ids

        await conn.set_trace_callback(trace)
        cold, cold_lag, _ = await measure(0)
        cold_reads = reads
        reads = 0
        warm = [await measure(i) for i in range(1, 31)]
        assert len({tuple(ids) for _, _, ids in warm}) == len(warm)
        bulk_reads = reads
        started = time.perf_counter()
        concurrent = await asyncio.gather(*(query(i) for i in range(1, 11)))
        elapsed = (time.perf_counter() - started) * 1000
        assert concurrent == [ids for _, _, ids in warm[:10]]
        row = {
            "facts": facts,
            "variants": variants,
            "n": len(warm),
            "cold_ms": round(cold, 3),
            "cold_lag_ms": round(cold_lag, 3),
            "cold_bulk_reads": cold_reads,
            "warm": _summary([t for t, _, _ in warm]),
            "loop_lag": _summary([lag for _, lag, _ in warm]),
            "warm_bulk_reads": bulk_reads,
            "ten_concurrent_ms": round(elapsed, 3),
        }
        if samples:
            row["samples"] = warm
        print(json.dumps(row), flush=True)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hot-path", action="store_true")
    parser.add_argument("--samples", action="store_true")
    args = parser.parse_args()
    if args.hot_path:
        for facts, variants in ((200, 0), (2000, 6)):
            await _hot_path(facts, variants, samples=args.samples)
        return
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
