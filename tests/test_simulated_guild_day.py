"""The offline plan simulation uses distinct sources on the intended UTC clock."""

from __future__ import annotations

from unittest.mock import patch

import aiosqlite
import pytest

from game_night_acceptance import build_world
from game_night_cases import FACT_TIME, GERMAN
from lyvure.db.repository import get_active_facts, init_schema
from lyvure.fact_time import fact_written_at
from simulate_guild_day import FREE_GUILD, PRO_GUILD, simulate
from tests.test_answer_v2_paths import _MatchingModel


async def test_both_simulated_guilds_fit_in_one_source_millisecond() -> None:
    seen: set[int] = set()
    async with aiosqlite.connect(":memory:") as conn:
        await init_schema(conn)
        for guild_id in (PRO_GUILD, FREE_GUILD):
            await build_world(conn, _MatchingModel(), GERMAN, guild_id=guild_id)
            active = await get_active_facts(conn, guild_id=guild_id)
            assert active
            for fact in active:
                assert fact_written_at(fact) == FACT_TIME
                assert fact.message_id not in seen
                seen.add(fact.message_id)


async def test_simulation_closes_its_worker_on_failure() -> None:
    """An early failure must propagate without a worker blocking interpreter exit."""
    connection = aiosqlite.connect(":memory:")
    try:
        with (
            patch("simulate_guild_day.TextEmbedding", return_value=_MatchingModel()),
            patch("simulate_guild_day.aiosqlite.connect", return_value=connection),
            patch("simulate_guild_day.build_world", side_effect=ValueError("fixture failure")),
            pytest.raises(ValueError, match="fixture failure"),
        ):
            await simulate(seed=6)
        with pytest.raises(ValueError, match="no active connection"):
            await connection.execute("SELECT 1")
    finally:
        await connection.close()


async def test_last_classification_and_plan_pause_are_reported() -> None:
    """One message per plan stays below the periodic intake flush interval."""
    from proactive_funnel import START, Channel, ChatMessage

    transcript = Channel(GERMAN, [ChatMessage(START, 7, "Wann ist Spieleabend?", answerable=True)])
    with (
        patch("simulate_guild_day.TextEmbedding", return_value=_MatchingModel()),
        patch("simulate_guild_day.generate_channel", return_value=transcript),
    ):
        result = await simulate(seed=6)
    assert result["free"]["intake"] == {"plan_excludes": 1}
    assert result["pro"]["intake"] == {"classified": 1}
    assert "proactive: SILENT WITHOUT A REASON" not in result["pro"]["proactive"]
    assert all("/lyvure-ask: NO REPLY" not in row["ask"] for row in result.values())
