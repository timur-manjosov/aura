"""Storage and decisions of knowledge-care suggestions (Stufe 6h)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import aiosqlite
import numpy as np
import pytest

from lyvure.db.care import (
    PairVerdict,
    Resolution,
    SuggestionDecisionError,
    SuggestionKind,
    SuggestionSource,
    SuggestionStatus,
    accept_suggestion,
    candidate_verdict_seeds,
    count_open_suggestions,
    count_suggestions_made_on,
    dismiss_suggestion,
    get_suggestion,
    known_suggestion_keys,
    mark_obsolete_suggestions,
    open_suggestions,
    pair_digest,
    pair_verdicts,
    record_pair_verdict,
    record_suggestion,
    try_acquire_care_call_slot,
    undo_accepted_suggestion,
)
from lyvure.db.models import FactStatus
from lyvure.db.repository import (
    create_fact,
    get_active_facts,
    get_fact_by_id,
    init_schema,
    supersede_fact_with_existing_successor,
)
from lyvure.db.supersession_state import try_acquire_supersession_call_slot

GUILD = 111
OTHER_GUILD = 222
MOD = 999
NOW = datetime(2027, 1, 20, 12, tzinfo=UTC)
EMBEDDING = np.zeros(4, dtype=np.float32).tobytes()


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


async def _fact(conn: aiosqlite.Connection, content: str, guild: int = GUILD) -> int:
    fact = await create_fact(
        conn, guild_id=guild, channel_id=1, message_id=0, content=content, embedding=EMBEDDING
    )
    return fact.id


async def _suggest(
    conn: aiosqlite.Connection,
    kind: SuggestionKind,
    older: int,
    newer: int | None,
    guild: int = GUILD,
) -> int:
    row = await record_suggestion(
        conn,
        guild_id=guild,
        kind=kind,
        older_fact_id=older,
        newer_fact_id=newer,
        digest=pair_digest(f"{older}", None if newer is None else f"{newer}"),
        source=SuggestionSource.JUDGE,
        now=NOW,
        reasoning="r",
    )
    assert row is not None
    return row


async def _status(conn: aiosqlite.Connection, fact_id: int) -> tuple[FactStatus, int | None]:
    fact = await get_fact_by_id(conn, guild_id=GUILD, fact_id=fact_id)
    assert fact is not None
    return fact.status, fact.superseded_by_id


class TestRecording:
    async def test_concurrent_overlapping_inserts_claim_a_fact_only_once(
        self, conn: aiosqlite.Connection
    ) -> None:
        a, b, c = await _fact(conn, "A"), await _fact(conn, "B"), await _fact(conn, "C")
        rows = await asyncio.gather(
            *(
                record_suggestion(
                    conn,
                    guild_id=GUILD,
                    kind=SuggestionKind.CONFLICT,
                    older_fact_id=older,
                    newer_fact_id=newer,
                    digest="d",
                    source=SuggestionSource.JUDGE,
                    now=NOW,
                )
                for older, newer in ((a, b), (b, c), (a, c))
            )
        )
        assert sum(row is not None for row in rows) == 1

    async def test_the_same_suggestion_is_made_once_whatever_its_status(
        self, conn: aiosqlite.Connection
    ) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        first = await _suggest(conn, SuggestionKind.REPLACE, a, b)
        await dismiss_suggestion(
            conn, guild_id=GUILD, suggestion_id=first, resolved_by_id=MOD, now=NOW
        )
        again = await record_suggestion(
            conn,
            guild_id=GUILD,
            kind=SuggestionKind.REPLACE,
            older_fact_id=a,
            newer_fact_id=b,
            digest=pair_digest(f"{a}", f"{b}"),
            source=SuggestionSource.JUDGE,
            now=NOW,
        )
        assert again is None
        assert (SuggestionKind.REPLACE.value, a, b, pair_digest(f"{a}", f"{b}")) in (
            await known_suggestion_keys(conn, guild_id=GUILD)
        )

    @pytest.mark.parametrize(
        ("kind", "older", "newer"),
        [
            (SuggestionKind.PAST, 1, 2),
            (SuggestionKind.REPLACE, 1, None),
            (SuggestionKind.REPLACE, 2, 1),
            (SuggestionKind.CONFLICT, 1, 1),
        ],
    )
    async def test_malformed_suggestions_are_refused(
        self, conn: aiosqlite.Connection, kind: SuggestionKind, older: int, newer: int | None
    ) -> None:
        await _fact(conn, "A")
        await _fact(conn, "B")
        with pytest.raises(ValueError):
            await record_suggestion(
                conn,
                guild_id=GUILD,
                kind=kind,
                older_fact_id=older,
                newer_fact_id=newer,
                digest="d",
                source=SuggestionSource.CODE,
                now=NOW,
            )

    async def test_a_naive_time_is_refused(self, conn: aiosqlite.Connection) -> None:
        a = await _fact(conn, "A")
        with pytest.raises(ValueError):
            await record_suggestion(
                conn,
                guild_id=GUILD,
                kind=SuggestionKind.PAST,
                older_fact_id=a,
                newer_fact_id=None,
                digest="d",
                source=SuggestionSource.CODE,
                now=datetime(2027, 1, 1),
            )

    async def test_counts_and_open_list(self, conn: aiosqlite.Connection) -> None:
        a, b, c = await _fact(conn, "A"), await _fact(conn, "B"), await _fact(conn, "C")
        await _suggest(conn, SuggestionKind.REPLACE, a, b)
        await _suggest(conn, SuggestionKind.PAST, c, None)
        assert await count_open_suggestions(conn, guild_id=GUILD) == 2
        assert await count_suggestions_made_on(conn, guild_id=GUILD, day="2027-01-20") == 2
        assert await count_open_suggestions(conn, guild_id=OTHER_GUILD) == 0
        assert [s.kind for s in await open_suggestions(conn, guild_id=GUILD)] == [
            SuggestionKind.REPLACE,
            SuggestionKind.PAST,
        ]

    async def test_a_suggestion_whose_fact_retired_becomes_obsolete(
        self, conn: aiosqlite.Connection
    ) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        row = await _suggest(conn, SuggestionKind.REPLACE, a, b)
        await supersede_fact_with_existing_successor(
            conn, guild_id=GUILD, old_fact_id=a, new_fact_id=b
        )
        assert await open_suggestions(conn, guild_id=GUILD) == []
        assert await mark_obsolete_suggestions(conn, guild_id=GUILD) == 1
        suggestion = await get_suggestion(conn, guild_id=GUILD, suggestion_id=row)
        assert suggestion is not None and suggestion.status is SuggestionStatus.OBSOLETE


class TestAccepting:
    async def test_replace_retires_the_older_with_the_newer_as_successor(
        self, conn: aiosqlite.Connection
    ) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        row = await _suggest(conn, SuggestionKind.REPLACE, a, b)
        decided = await accept_suggestion(
            conn,
            guild_id=GUILD,
            suggestion_id=row,
            resolution=Resolution.RETIRE_OLDER,
            resolved_by_id=MOD,
            now=NOW,
        )
        assert decided.status is SuggestionStatus.ACCEPTED
        assert await _status(conn, a) == (FactStatus.SUPERSEDED, b)
        assert await _status(conn, b) == (FactStatus.ACTIVE, None)

    async def test_a_replace_never_retires_the_newer(self, conn: aiosqlite.Connection) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        row = await _suggest(conn, SuggestionKind.REPLACE, a, b)
        with pytest.raises(SuggestionDecisionError) as error:
            await accept_suggestion(
                conn,
                guild_id=GUILD,
                suggestion_id=row,
                resolution=Resolution.RETIRE_NEWER,
                resolved_by_id=MOD,
                now=NOW,
            )
        assert error.value.reason == "invalid"
        assert await _status(conn, a) == (FactStatus.ACTIVE, None)

    @pytest.mark.parametrize("kind", [SuggestionKind.CONFLICT, SuggestionKind.DUPLICATE])
    async def test_conflict_and_duplicate_may_keep_either(
        self, conn: aiosqlite.Connection, kind: SuggestionKind
    ) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        row = await _suggest(conn, kind, a, b)
        await accept_suggestion(
            conn,
            guild_id=GUILD,
            suggestion_id=row,
            resolution=Resolution.RETIRE_NEWER,
            resolved_by_id=MOD,
            now=NOW,
        )
        assert await _status(conn, b) == (FactStatus.SUPERSEDED, a)
        assert await _status(conn, a) == (FactStatus.ACTIVE, None)

    async def test_past_retires_with_no_successor(self, conn: aiosqlite.Connection) -> None:
        a = await _fact(conn, "Turnier am 5. Januar.")
        row = await _suggest(conn, SuggestionKind.PAST, a, None)
        await accept_suggestion(
            conn,
            guild_id=GUILD,
            suggestion_id=row,
            resolution=Resolution.RETIRE_OLDER,
            resolved_by_id=MOD,
            now=NOW,
        )
        assert await _status(conn, a) == (FactStatus.SUPERSEDED, None)
        assert await get_active_facts(conn, GUILD) == []

    async def test_keep_is_not_an_acceptance(self, conn: aiosqlite.Connection) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        row = await _suggest(conn, SuggestionKind.REPLACE, a, b)
        with pytest.raises(SuggestionDecisionError):
            await accept_suggestion(
                conn,
                guild_id=GUILD,
                suggestion_id=row,
                resolution=Resolution.KEEP,
                resolved_by_id=MOD,
                now=NOW,
            )

    async def test_another_servers_suggestion_is_never_matched(
        self, conn: aiosqlite.Connection
    ) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        row = await _suggest(conn, SuggestionKind.REPLACE, a, b)
        with pytest.raises(SuggestionDecisionError) as error:
            await accept_suggestion(
                conn,
                guild_id=OTHER_GUILD,
                suggestion_id=row,
                resolution=Resolution.RETIRE_OLDER,
                resolved_by_id=MOD,
                now=NOW,
            )
        assert error.value.reason == "missing"
        assert await _status(conn, a) == (FactStatus.ACTIVE, None)

    async def test_two_moderators_at_once_decide_once(self, conn: aiosqlite.Connection) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        row = await _suggest(conn, SuggestionKind.CONFLICT, a, b)

        async def decide(resolution: Resolution) -> str:
            try:
                await accept_suggestion(
                    conn,
                    guild_id=GUILD,
                    suggestion_id=row,
                    resolution=resolution,
                    resolved_by_id=MOD,
                    now=NOW,
                )
            except SuggestionDecisionError as error:
                return error.reason
            return "won"

        results = await asyncio.gather(
            decide(Resolution.RETIRE_OLDER), decide(Resolution.RETIRE_NEWER)
        )
        assert sorted(results) == ["missing", "won"]
        statuses = {await _status(conn, a), await _status(conn, b)}
        # Exactly one retired, pointing at the other, which is active.
        assert len([s for s in statuses if s[0] is FactStatus.SUPERSEDED]) == 1
        assert len(await get_active_facts(conn, GUILD)) == 1

    async def test_crossing_suggestions_can_never_make_a_cycle(
        self, conn: aiosqlite.Connection
    ) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        first = await _suggest(conn, SuggestionKind.CONFLICT, a, b)
        # Exercise databases created before reviews became exclusive.
        async with conn.execute(
            """INSERT INTO care_suggestions
               (guild_id, kind, older_fact_id, newer_fact_id, pair_digest, source, status, created_at)
               VALUES (?, 'duplicate', ?, ?, 'other', 'code', 'open', ?)""",
            (GUILD, a, b, NOW.isoformat()),
        ) as cursor:
            second = cursor.lastrowid
        await conn.commit()
        assert second is not None
        await accept_suggestion(
            conn,
            guild_id=GUILD,
            suggestion_id=first,
            resolution=Resolution.RETIRE_OLDER,
            resolved_by_id=MOD,
            now=NOW,
        )
        with pytest.raises(SuggestionDecisionError) as error:
            await accept_suggestion(
                conn,
                guild_id=GUILD,
                suggestion_id=second,
                resolution=Resolution.RETIRE_NEWER,
                resolved_by_id=MOD,
                now=NOW,
            )
        assert error.value.reason == "facts_changed"
        assert await _status(conn, a) == (FactStatus.SUPERSEDED, b)
        assert await _status(conn, b) == (FactStatus.ACTIVE, None)
        stale = await get_suggestion(conn, guild_id=GUILD, suggestion_id=second)
        assert stale is not None and stale.status is SuggestionStatus.OBSOLETE

    async def test_a_manual_supersede_in_between_wins(self, conn: aiosqlite.Connection) -> None:
        a, b, c = await _fact(conn, "A"), await _fact(conn, "B"), await _fact(conn, "C")
        row = await _suggest(conn, SuggestionKind.REPLACE, a, b)
        await supersede_fact_with_existing_successor(
            conn, guild_id=GUILD, old_fact_id=b, new_fact_id=c
        )
        with pytest.raises(SuggestionDecisionError) as error:
            await accept_suggestion(
                conn,
                guild_id=GUILD,
                suggestion_id=row,
                resolution=Resolution.RETIRE_OLDER,
                resolved_by_id=MOD,
                now=NOW,
            )
        assert error.value.reason == "facts_changed"
        assert await _status(conn, a) == (FactStatus.ACTIVE, None)


class TestUndo:
    async def test_undo_reinstates_and_remembers_keep(self, conn: aiosqlite.Connection) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        row = await _suggest(conn, SuggestionKind.REPLACE, a, b)
        await accept_suggestion(
            conn,
            guild_id=GUILD,
            suggestion_id=row,
            resolution=Resolution.RETIRE_OLDER,
            resolved_by_id=MOD,
            now=NOW,
        )
        assert (
            await undo_accepted_suggestion(
                conn, guild_id=GUILD, suggestion_id=row, resolved_by_id=MOD, now=NOW
            )
            == a
        )
        assert await _status(conn, a) == (FactStatus.ACTIVE, None)
        suggestion = await get_suggestion(conn, guild_id=GUILD, suggestion_id=row)
        assert suggestion is not None
        assert suggestion.status is SuggestionStatus.DISMISSED
        assert suggestion.resolution is Resolution.KEEP
        with pytest.raises(SuggestionDecisionError):
            await undo_accepted_suggestion(
                conn, guild_id=GUILD, suggestion_id=row, resolved_by_id=MOD, now=NOW
            )

    async def test_undo_after_the_chain_moved_is_refused(self, conn: aiosqlite.Connection) -> None:
        a = await _fact(conn, "A")
        row = await _suggest(conn, SuggestionKind.PAST, a, None)
        await accept_suggestion(
            conn,
            guild_id=GUILD,
            suggestion_id=row,
            resolution=Resolution.RETIRE_OLDER,
            resolved_by_id=MOD,
            now=NOW,
        )
        await conn.execute("UPDATE facts SET status = 'active' WHERE id = ?", (a,))
        await conn.commit()
        with pytest.raises(SuggestionDecisionError) as error:
            await undo_accepted_suggestion(
                conn, guild_id=GUILD, suggestion_id=row, resolved_by_id=MOD, now=NOW
            )
        assert error.value.reason == "facts_changed"

    async def test_undo_of_an_open_suggestion_is_missing(self, conn: aiosqlite.Connection) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        row = await _suggest(conn, SuggestionKind.REPLACE, a, b)
        with pytest.raises(SuggestionDecisionError):
            await undo_accepted_suggestion(
                conn, guild_id=GUILD, suggestion_id=row, resolved_by_id=MOD, now=NOW
            )


class TestVerdictsAndSeeds:
    async def test_a_verdict_is_upserted(self, conn: aiosqlite.Connection) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        for verdict in (PairVerdict.COMPLEMENTARY, PairVerdict.SUPERSESSION):
            await record_pair_verdict(
                conn,
                guild_id=GUILD,
                older_fact_id=a,
                newer_fact_id=b,
                digest="d",
                verdict=verdict,
                source=SuggestionSource.JUDGE,
                now=NOW,
            )
        assert await pair_verdicts(conn, guild_id=GUILD) == {
            (a, b): ("d", PairVerdict.SUPERSESSION)
        }

    async def test_code_is_not_a_verdict_source(self, conn: aiosqlite.Connection) -> None:
        a, b = await _fact(conn, "A"), await _fact(conn, "B")
        with pytest.raises(ValueError):
            await record_pair_verdict(
                conn,
                guild_id=GUILD,
                older_fact_id=a,
                newer_fact_id=b,
                digest="d",
                verdict=PairVerdict.SUPERSESSION,
                source=SuggestionSource.CODE,
                now=NOW,
            )

    async def test_seeds_come_from_confirmed_judged_candidates_only(
        self, conn: aiosqlite.Connection
    ) -> None:
        a, b = await _fact(conn, "Old"), await _fact(conn, "New")
        await conn.execute(
            """
            INSERT INTO pending_facts (guild_id, channel_id, message_id, content, embedding,
                category, status, similar_fact_id, similar_fact_score, relationship,
                relationship_reasoning, confirmed_fact_id, created_at)
            VALUES (?, 1, 5, 'New', ?, 'event', 'confirmed', ?, 0.8, 'supersession', 'moved', ?,
                    '2027-01-01T00:00:00Z'),
                   (?, 1, 6, 'Other', ?, 'event', 'confirmed', ?, 0.8, 'complementary', 'adds',
                    ?, '2027-01-01T00:00:00Z')
            """,
            (GUILD, EMBEDDING, a, b, GUILD, EMBEDDING, a, b),
        )
        await conn.commit()
        seeds = await candidate_verdict_seeds(conn, guild_id=GUILD)
        assert seeds == [(a, b, PairVerdict.SUPERSESSION, "moved")]


class TestSharedSlots:
    async def test_care_and_extraction_share_the_guilds_number(
        self, conn: aiosqlite.Connection
    ) -> None:
        a = await _fact(conn, "A")
        await conn.execute(
            """
            INSERT INTO pending_facts (guild_id, channel_id, message_id, content, embedding,
                category, status, created_at)
            VALUES (?, 1, 7, 'c', ?, 'event', 'pending', '2027-01-01T00:00:00Z')
            """,
            (GUILD, EMBEDDING),
        )
        await conn.commit()
        del a
        attempt = await try_acquire_supersession_call_slot(
            conn, guild_id=GUILD, pending_fact_id=1, daily_cap=3, now=NOW
        )
        assert attempt.granted
        granted = [
            await try_acquire_care_call_slot(
                conn, guild_id=GUILD, daily_cap=3, care_daily_cap=10, now=NOW
            )
            for _ in range(4)
        ]
        assert granted == [True, True, False, False]

    async def test_the_care_share_binds_on_its_own(self, conn: aiosqlite.Connection) -> None:
        granted = [
            await try_acquire_care_call_slot(
                conn, guild_id=GUILD, daily_cap=50, care_daily_cap=2, now=NOW
            )
            for _ in range(3)
        ]
        assert granted == [True, True, False]
        tomorrow = NOW + timedelta(days=1)
        assert await try_acquire_care_call_slot(
            conn, guild_id=GUILD, daily_cap=50, care_daily_cap=2, now=tomorrow
        )

    async def test_concurrent_claims_never_pass_the_cap(self, conn: aiosqlite.Connection) -> None:
        results = await asyncio.gather(
            *(
                try_acquire_care_call_slot(
                    conn, guild_id=GUILD, daily_cap=5, care_daily_cap=5, now=NOW
                )
                for _ in range(20)
            )
        )
        assert sum(results) == 5

    @pytest.mark.parametrize(("cap", "care"), [(-1, 1), (1, -1), (10**7, 1)])
    async def test_out_of_range_caps_are_refused(
        self, conn: aiosqlite.Connection, cap: int, care: int
    ) -> None:
        with pytest.raises(ValueError):
            await try_acquire_care_call_slot(
                conn, guild_id=GUILD, daily_cap=cap, care_daily_cap=care, now=NOW
            )
