"""Hot queries use an index on the schema as shipped, without ANALYZE (6c)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from lyvure.db.cross_guild_budget import Ledger, ledger_table

SCHEMA = Path(__file__).resolve().parent.parent / "src" / "lyvure" / "db" / "schema.sql"


@pytest.fixture
def db() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.executescript(SCHEMA.read_text(encoding="utf-8"))
    return connection


def _plan(db: sqlite3.Connection, query: str, parameters: tuple[object, ...]) -> str:
    return " | ".join(row[3] for row in db.execute(f"EXPLAIN QUERY PLAN {query}", parameters))


@pytest.mark.parametrize("ledger", list(Ledger))
def test_the_cross_guild_day_count_searches_an_index(
    db: sqlite3.Connection, ledger: Ledger
) -> None:
    table, day_column = ledger_table(ledger)
    plan = _plan(db, f"SELECT COUNT(*) FROM {table} WHERE {day_column} = ?", ("2026-12-18",))
    assert plan.startswith("SEARCH"), plan


@pytest.mark.parametrize(
    "query",
    [
        "SELECT 1 FROM proactive_escalations WHERE channel_id = ? AND escalated_at > ?",
        "SELECT COUNT(*) FROM proactive_escalations WHERE guild_id = ? AND escalation_day = ?",
        "SELECT id FROM facts WHERE guild_id = ? AND status = ?",
        "SELECT COUNT(*) FROM ask_calls WHERE guild_id = ? AND call_day BETWEEN ? AND ?",
        "UPDATE proactive_signals SET synthesis_posted = 1 WHERE channel_id = ? AND message_id = ?",
    ],
)
def test_per_message_queries_search_an_index(db: sqlite3.Connection, query: str) -> None:
    parameters = tuple(1 for _ in range(query.count("?")))
    assert _plan(db, query, parameters).startswith("SEARCH")


@pytest.mark.parametrize("ledger", [Ledger.SUPERSESSION, Ledger.VARIANT])
@pytest.mark.parametrize("month", [False, True])
def test_both_pieces_of_spent_usage_are_indexed(
    db: sqlite3.Connection, ledger: Ledger, month: bool
) -> None:
    from lyvure.db.cross_guild_budget import ledger_count

    params = {"day": "2026-12-18", "guild": 1, "first": "2026-12-01", "last": "2026-12-31"}
    for scope in (True, False):
        sql = ledger_count(ledger, guild=scope, month=month)
        plan = [r[3] for r in db.execute(f"EXPLAIN QUERY PLAN SELECT {sql}", params)]
        for table in (ledger_table(ledger)[0], "detached_calls"):
            assert any(row.startswith(f"SEARCH {table} ") for row in plan), plan
