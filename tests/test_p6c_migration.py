"""The 6c schema additions migrate a pre-6c database in place, also when it is encrypted."""

from __future__ import annotations

import asyncio
import secrets
import sqlite3
from pathlib import Path

import pytest

from lyvure.db.encryption import connect_database, export_encrypted
from lyvure.db.proactive_signals import verify_signal_schema
from lyvure.db.repository import init_schema

pytest.importorskip("sqlcipher3")


def _pre_6c_database(path: Path) -> None:
    """Build today's schema, then take the 6c additions away again."""

    async def build() -> None:
        conn = await connect_database(str(path), None)
        await init_schema(conn)
        await conn.commit()
        await conn.close()

    asyncio.run(build())
    raw = sqlite3.connect(path)
    raw.execute("ALTER TABLE proactive_signals DROP COLUMN synthesis_outcome")
    raw.execute("ALTER TABLE proactive_signals DROP COLUMN call_failure_kind")
    raw.execute("DROP TABLE proactive_intake")
    raw.execute(
        "INSERT INTO proactive_signals (guild_id, channel_id, message_id, stage1_score, "
        "stage1_passed, verdict, created_at, synthesis_answers_question, synthesis_posted) "
        "VALUES (1, 2, 3, 0.1, 1, 'eligible', '2026-12-01T00:00:00.000000+00:00', 1, 0)"
    )
    raw.commit()
    raw.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    raw.close()


async def _migrate_and_inspect(path: Path, key: str | None) -> tuple[set[str], set[str], list]:
    conn = await connect_database(str(path), key)
    try:
        for _ in range(2):  # every start runs both; the second must change nothing
            await init_schema(conn)
            await verify_signal_schema(conn)
        async with conn.execute("PRAGMA table_info(proactive_signals)") as cursor:
            columns = {row[1] for row in await cursor.fetchall()}
        async with conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'") as cursor:
            tables = {row[0] for row in await cursor.fetchall()}
        async with conn.execute(
            "SELECT verdict, synthesis_answers_question, synthesis_posted, synthesis_outcome "
            "FROM proactive_signals"
        ) as cursor:
            rows = [tuple(row) for row in await cursor.fetchall()]
        await conn.execute(
            "INSERT INTO proactive_intake VALUES (1, '2026-12-18', 'classified', 1, 'x')"
        )
        await conn.execute(
            "UPDATE proactive_signals SET synthesis_outcome = 'check_failed', "
            "call_failure_kind = 'key_limit'"
        )
        with pytest.raises(Exception, match="CHECK"):
            await conn.execute("UPDATE proactive_signals SET call_failure_kind = 'text'")
        return columns, tables, rows
    finally:
        await conn.close()


@pytest.mark.parametrize("encrypted", [False, True])
def test_a_pre_6c_database_migrates_without_losing_a_row(tmp_path: Path, encrypted: bool) -> None:
    plain = tmp_path / "plain.db"
    _pre_6c_database(plain)
    target, key = plain, None
    if encrypted:
        key = secrets.token_hex(32)
        target = tmp_path / "encrypted.db"
        export_encrypted(plain, target, key)
    columns, tables, rows = asyncio.run(_migrate_and_inspect(target, key))
    assert {"synthesis_outcome", "call_failure_kind"} <= columns
    assert "proactive_intake" in tables
    assert rows == [("eligible", 1, 0, None)]
