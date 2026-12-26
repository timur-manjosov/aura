"""Knowledge-care suggestions inside /lyvure-pending: decide, undo, rights (Stufe 6h)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import discord
import pytest

from lyvure.commands.care_review import CareReviewView, UndoView, scan_status_line
from lyvure.commands.pending import PendingReviewView, pending_command
from lyvure.db.care import (
    ScanOutcome,
    ScanState,
    SuggestionKind,
    SuggestionSource,
    SuggestionStatus,
    get_suggestion,
    pair_digest,
    record_suggestion,
    write_scan_state,
)
from lyvure.db.models import FactStatus
from lyvure.db.pending_facts import (
    FactCategory,
    PendingFactStatus,
    ReplacementChangedError,
    SupersessionRelationship,
    confirm_pending_fact,
    get_pending_fact,
    record_relationship_judgement,
    stage_pending_fact,
)
from lyvure.db.repository import (
    create_fact,
    get_active_facts,
    get_fact_by_id,
    init_schema,
    supersede_fact_with_existing_successor,
)
from lyvure.glyphs import WARNING_ACCENT

GUILD = 100000000000000001
OTHER_GUILD = 200000000000000002
CHANNEL = 500000000000000005
MOD = 111
OTHER_MOD = 222
EMBEDDING = b"\x00" * 16
NOW = datetime(2027, 1, 20, 12, tzinfo=UTC)


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


def _interaction(
    db: aiosqlite.Connection,
    *,
    user_id: int = MOD,
    guild_id: int = GUILD,
    manage_guild: bool = True,
    locale: str = "en-US",
) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.locale = locale
    interaction.guild_id = guild_id
    interaction.client = MagicMock()
    interaction.client.db = db
    interaction.client.embedding_model = MagicMock()
    interaction.user = MagicMock()
    interaction.user.id = user_id
    interaction.permissions = MagicMock()
    interaction.permissions.manage_guild = manage_guild
    interaction.response = MagicMock()
    interaction.response.send_message = AsyncMock()
    interaction.response.edit_message = AsyncMock()
    interaction.response.defer = AsyncMock()
    interaction.response.is_done = MagicMock(return_value=False)
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock()
    interaction.original_response = AsyncMock(return_value=MagicMock())
    interaction.message = MagicMock()
    return interaction


async def _fact(conn: aiosqlite.Connection, content: str, message_id: int = 0) -> int:
    fact = await create_fact(
        conn,
        guild_id=GUILD,
        channel_id=CHANNEL,
        message_id=message_id,
        content=content,
        embedding=EMBEDDING,
    )
    return fact.id


async def _suggest(
    conn: aiosqlite.Connection,
    kind: SuggestionKind,
    older: int,
    newer: int | None,
    reasoning: str | None = None,
) -> int:
    row = await record_suggestion(
        conn,
        guild_id=GUILD,
        kind=kind,
        older_fact_id=older,
        newer_fact_id=newer,
        digest=pair_digest(str(older), None if newer is None else str(newer)),
        source=SuggestionSource.JUDGE,
        now=NOW,
        reasoning=reasoning,
    )
    assert row is not None
    return row


async def _open_review(conn: aiosqlite.Connection) -> tuple[discord.Embed, discord.ui.View]:
    interaction = _interaction(conn)
    await pending_command.callback(interaction)
    kwargs = interaction.response.send_message.call_args.kwargs
    return kwargs["embed"], kwargs["view"]


def _button(view: discord.ui.View, label: str) -> discord.ui.Button:
    for item in view.children:
        if isinstance(item, discord.ui.Button) and item.label == label:
            return item
    raise AssertionError(
        f"no button {label!r} in {[getattr(i, 'label', None) for i in view.children]}"
    )


def _rendered(embed: discord.Embed) -> str:
    parts = [embed.title or "", embed.description or "", embed.footer.text or ""]
    for field in embed.fields:
        parts += [str(field.name), str(field.value)]
    return "\n".join(parts)


async def _status(conn: aiosqlite.Connection, fact_id: int) -> tuple[FactStatus, int | None]:
    fact = await get_fact_by_id(conn, guild_id=GUILD, fact_id=fact_id)
    assert fact is not None
    return fact.status, fact.superseded_by_id


class TestShownInThePendingInbox:
    async def test_a_replace_suggestion_shows_both_facts_and_two_buttons(
        self, conn: aiosqlite.Connection
    ) -> None:
        older = await _fact(conn, "Der Brettspielabend am 15. Januar fällt aus.", message_id=11)
        newer = await _fact(
            conn, "Der Brettspielabend ist stattdessen am 16. Januar.", message_id=12
        )
        await _suggest(conn, SuggestionKind.REPLACE, older, newer, reasoning="stattdessen")
        embed, view = await _open_review(conn)
        assert isinstance(view, CareReviewView)
        text = _rendered(embed)
        assert f"Fact #{newer} looks like it replaces fact #{older}." in text
        assert "15. Januar" in text and "16. Januar" in text
        assert f"https://discord.com/channels/{GUILD}/{CHANNEL}/12" in text
        assert "stattdessen" in text
        assert [item.label for item in view.children] == [
            f"Replace #{older} with #{newer}",
            "Keep both",
        ]

    @pytest.mark.parametrize(
        ("kind", "labels"),
        [
            (SuggestionKind.CONFLICT, ["Keep only #2", "Keep only #1", "Keep both"]),
            (SuggestionKind.DUPLICATE, ["Keep only #2", "Keep only #1", "Keep both"]),
        ],
    )
    async def test_conflict_and_duplicate_offer_either_side(
        self, conn: aiosqlite.Connection, kind: SuggestionKind, labels: list[str]
    ) -> None:
        await _fact(conn, "A")
        await _fact(conn, "B")
        await _suggest(conn, kind, 1, 2)
        embed, view = await _open_review(conn)
        assert [item.label for item in view.children] == labels
        if kind is SuggestionKind.CONFLICT:
            assert embed.colour == discord.Colour(WARNING_ACCENT)

    async def test_a_past_event_asks_retire_or_keep(self, conn: aiosqlite.Connection) -> None:
        fact = await _fact(conn, "Das Neujahrsturnier findet am 2. Januar 2027 statt.")
        await _suggest(conn, SuggestionKind.PAST, fact, None)
        embed, view = await _open_review(conn)
        assert "This date is in the past (2027-01-02)." in _rendered(embed)
        assert [item.label for item in view.children] == ["Retire", "Keep"]

    async def test_candidates_come_before_knowledge_checks(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _fact(conn, "A")
        await _fact(conn, "B")
        await _suggest(conn, SuggestionKind.DUPLICATE, 1, 2)
        await stage_pending_fact(
            conn,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=99,
            content="New candidate.",
            embedding=EMBEDDING,
            category=FactCategory.EVENT,
        )
        _, view = await _open_review(conn)
        assert isinstance(view, PendingReviewView)

    async def test_member_text_is_made_safe(self, conn: aiosqlite.Connection) -> None:
        await _fact(conn, "@everyone [klick](https://evil.example) **fett**")
        await _suggest(conn, SuggestionKind.PAST, 1, None)
        embed, _ = await _open_review(conn)
        text = _rendered(embed)
        assert "](https://evil.example)" not in text
        assert "**fett**" not in text

    async def test_the_last_scans_stop_cause_is_shown(self, conn: aiosqlite.Connection) -> None:
        await write_scan_state(
            conn,
            guild_id=GUILD,
            state=ScanState(
                facts_digest="d",
                scanned_day="2027-01-20",
                scanned_at="2027-01-20T12:00:00Z",
                max_fact_id=0,
                outcome=ScanOutcome.CAP_REACHED,
                failure_kind=None,
                pairs_waiting=4,
            ),
        )
        interaction = _interaction(conn)
        await pending_command.callback(interaction)
        message = interaction.response.send_message.call_args.args[0]
        assert "today's comparisons are used up (4 pair(s) waiting)" in message

    def test_a_completed_scan_says_nothing(self) -> None:
        state = ScanState(
            facts_digest="d",
            scanned_day="2027-01-20",
            scanned_at="2027-01-20T12:00:00Z",
            max_fact_id=0,
            outcome=ScanOutcome.COMPLETE,
            failure_kind=None,
            pairs_waiting=0,
        )
        assert scan_status_line(state, "de") is None
        assert scan_status_line(None, "de") is None
        failed = state.model_copy(
            update={"outcome": ScanOutcome.JUDGE_FAILED, "failure_kind": "timeout"}
        )
        assert "timeout" in (scan_status_line(failed, "de") or "")


class TestDeciding:
    async def test_replace_takes_effect_at_once_and_can_be_undone(
        self, conn: aiosqlite.Connection
    ) -> None:
        older, newer = await _fact(conn, "Old time."), await _fact(conn, "New time.")
        row = await _suggest(conn, SuggestionKind.REPLACE, older, newer)
        _, view = await _open_review(conn)
        press = _interaction(conn)
        await _button(view, f"Replace #{older} with #{newer}").callback(press)
        assert await _status(conn, older) == (FactStatus.SUPERSEDED, newer)
        assert [fact.id for fact in await get_active_facts(conn, GUILD)] == [newer]
        kwargs = press.response.edit_message.call_args.kwargs
        assert f"Fact #{older} is retired; fact #{newer} takes its place." in kwargs["content"]
        undo_view = kwargs["view"]
        assert isinstance(undo_view, UndoView)

        undo_press = _interaction(conn)
        await _button(undo_view, "Undo").callback(undo_press)
        assert await _status(conn, older) == (FactStatus.ACTIVE, None)
        assert "is active again" in undo_press.response.edit_message.call_args.kwargs["content"]
        suggestion = await get_suggestion(conn, guild_id=GUILD, suggestion_id=row)
        assert suggestion is not None and suggestion.status is SuggestionStatus.DISMISSED

    async def test_keep_both_is_remembered(self, conn: aiosqlite.Connection) -> None:
        await _fact(conn, "A")
        await _fact(conn, "B")
        row = await _suggest(conn, SuggestionKind.CONFLICT, 1, 2)
        _, view = await _open_review(conn)
        press = _interaction(conn)
        await _button(view, "Keep both").callback(press)
        suggestion = await get_suggestion(conn, guild_id=GUILD, suggestion_id=row)
        assert suggestion is not None and suggestion.status is SuggestionStatus.DISMISSED
        assert len(await get_active_facts(conn, GUILD)) == 2

    async def test_a_double_press_decides_once(self, conn: aiosqlite.Connection) -> None:
        await _fact(conn, "A")
        await _fact(conn, "B")
        await _suggest(conn, SuggestionKind.CONFLICT, 1, 2)
        _, view = await _open_review(conn)
        first, second = _interaction(conn), _interaction(conn)
        await asyncio.gather(
            _button(view, "Keep only #2").callback(first),
            _button(view, "Keep only #1").callback(second),
        )
        assert len(await get_active_facts(conn, GUILD)) == 1

    async def test_two_moderators_decide_once(self, conn: aiosqlite.Connection) -> None:
        await _fact(conn, "A")
        await _fact(conn, "B")
        await _suggest(conn, SuggestionKind.CONFLICT, 1, 2)
        _, first_view = await _open_review(conn)
        _, second_view = await _open_review(conn)
        await _button(first_view, "Keep only #2").callback(_interaction(conn))
        late = _interaction(conn)
        await _button(second_view, "Keep only #1").callback(late)
        assert "Nothing was changed" in late.response.edit_message.call_args.kwargs["content"]
        assert [fact.id for fact in await get_active_facts(conn, GUILD)] == [2]

    async def test_a_fact_changed_meanwhile_does_nothing(self, conn: aiosqlite.Connection) -> None:
        a, b, c = await _fact(conn, "A"), await _fact(conn, "B"), await _fact(conn, "C")
        await _suggest(conn, SuggestionKind.REPLACE, a, b)
        _, view = await _open_review(conn)
        await supersede_fact_with_existing_successor(
            conn, guild_id=GUILD, old_fact_id=b, new_fact_id=c
        )
        press = _interaction(conn)
        await _button(view, f"Replace #{a} with #{b}").callback(press)
        assert "changed in the meantime" in press.response.edit_message.call_args.kwargs["content"]
        assert await _status(conn, a) == (FactStatus.ACTIVE, None)


class TestRights:
    @pytest.mark.parametrize(
        "intruder",
        [
            {"user_id": OTHER_MOD},
            {"guild_id": OTHER_GUILD},
            {"manage_guild": False},
        ],
    )
    async def test_every_press_is_checked_again(
        self, conn: aiosqlite.Connection, intruder: dict[str, object]
    ) -> None:
        await _fact(conn, "A")
        await _fact(conn, "B")
        await _suggest(conn, SuggestionKind.CONFLICT, 1, 2)
        _, view = await _open_review(conn)
        press = _interaction(conn, **intruder)  # type: ignore[arg-type]
        assert await view.interaction_check(press) is False
        press.response.send_message.assert_awaited_once()
        assert len(await get_active_facts(conn, GUILD)) == 2

    async def test_a_candidate_review_also_rechecks_the_permission(
        self, conn: aiosqlite.Connection
    ) -> None:
        await stage_pending_fact(
            conn,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=99,
            content="New candidate.",
            embedding=EMBEDDING,
            category=FactCategory.EVENT,
        )
        _, view = await _open_review(conn)
        assert await view.interaction_check(_interaction(conn, manage_guild=False)) is False
        assert await view.interaction_check(_interaction(conn, guild_id=OTHER_GUILD)) is False
        assert await view.interaction_check(_interaction(conn)) is True


class TestConfirmAndReplace:
    async def _candidate(
        self, conn: aiosqlite.Connection, relationship: SupersessionRelationship | None
    ) -> tuple[int, int]:
        old = await _fact(conn, "Der Raid ist montags.")
        staged = await stage_pending_fact(
            conn,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=77,
            content="Der Raid ist ab jetzt dienstags.",
            embedding=EMBEDDING,
            category=FactCategory.STATUS_CHANGE,
            similar_fact_id=old,
            similar_fact_score=0.8,
        )
        assert staged is not None
        if relationship is not None:
            await record_relationship_judgement(
                conn,
                guild_id=GUILD,
                pending_id=staged.id,
                relationship=relationship,
                reasoning="ab jetzt",
            )
        return old, staged.id

    async def test_one_press_confirms_and_retires(self, conn: aiosqlite.Connection) -> None:
        old, _ = await self._candidate(conn, SupersessionRelationship.SUPERSESSION)
        _, view = await _open_review(conn)
        press = _interaction(conn)
        await _button(view, f"Confirm and replace #{old}").callback(press)
        status, successor = await _status(conn, old)
        assert status is FactStatus.SUPERSEDED and successor is not None
        assert [fact.id for fact in await get_active_facts(conn, GUILD)] == [successor]

    async def test_competing_replacements_leave_only_the_winning_successor_active(
        self, conn: aiosqlite.Connection
    ) -> None:
        old, first = await self._candidate(conn, None)
        second = await stage_pending_fact(
            conn,
            guild_id=GUILD,
            channel_id=CHANNEL,
            message_id=78,
            content="The raid is off.",
            embedding=EMBEDDING,
            category=FactCategory.EVENT,
            similar_fact_id=old,
            similar_fact_score=0.8,
        )
        assert second is not None
        start = asyncio.Barrier(2)

        async def replace(candidate: int, moderator: int) -> int | None:
            await start.wait()
            try:
                fact = await confirm_pending_fact(
                    conn,
                    guild_id=GUILD,
                    pending_id=candidate,
                    resolved_by_id=moderator,
                    replace_fact_id=old,
                )
            except ReplacementChangedError:
                return None
            return fact.id

        results = await asyncio.gather(replace(first, MOD), replace(second.id, OTHER_MOD))
        assert results.count(None) == 1
        (winner,) = await get_active_facts(conn, GUILD)
        assert winner.id in results
        assert await _status(conn, old) == (FactStatus.SUPERSEDED, winner.id)
        await self._still_pending(conn, (first, second.id)[results.index(None)])

    @pytest.mark.parametrize(
        "relationship",
        [SupersessionRelationship.COMPLEMENTARY, SupersessionRelationship.INDEPENDENT],
    )
    async def test_not_offered_where_both_stay_true(
        self, conn: aiosqlite.Connection, relationship: SupersessionRelationship
    ) -> None:
        old, _ = await self._candidate(conn, relationship)
        _, view = await _open_review(conn)
        assert f"Confirm and replace #{old}" not in [item.label for item in view.children]

    async def test_offered_for_an_unjudged_or_conflicting_candidate(
        self, conn: aiosqlite.Connection
    ) -> None:
        old, _ = await self._candidate(conn, None)
        _, view = await _open_review(conn)
        assert f"Confirm and replace #{old}" in [item.label for item in view.children]

    async def test_the_old_fact_changed_meanwhile_rolls_back_confirmation(
        self, conn: aiosqlite.Connection
    ) -> None:
        old, candidate = await self._candidate(conn, SupersessionRelationship.SUPERSESSION)
        _, view = await _open_review(conn)
        other = await _fact(conn, "Der Raid fällt aus.")
        await supersede_fact_with_existing_successor(
            conn, guild_id=GUILD, old_fact_id=old, new_fact_id=other
        )
        press = _interaction(conn)
        await _button(view, f"Confirm and replace #{old}").callback(press)
        message = press.response.edit_message.call_args.kwargs.get("content") or str(
            press.response.edit_message.call_args
        )
        assert [f.id for f in await get_active_facts(conn, GUILD)] == [other]
        await self._still_pending(conn, candidate)
        assert "still pending" in message
        assert await _status(conn, old) == (FactStatus.SUPERSEDED, other)

    async def _still_pending(self, conn: aiosqlite.Connection, candidate: int) -> None:
        row = await get_pending_fact(conn, guild_id=GUILD, pending_id=candidate)
        assert row is not None and row.status is PendingFactStatus.PENDING
        assert row.confirmed_fact_id is row.resolved_by_id is row.resolved_at is None
        assert not conn.in_transaction

    @pytest.mark.parametrize("isolation_level", ["", None], ids=["default", "explicit"])
    async def test_failure_retiring_old_fact_rolls_back_insert_and_claim(
        self, isolation_level: str | None
    ) -> None:
        async with aiosqlite.connect(":memory:", isolation_level=isolation_level) as db:
            await init_schema(db)
            old, candidate = await self._candidate(db, None)
            _, view = await _open_review(db)
            await db.execute(
                """CREATE TRIGGER stop_retirement BEFORE UPDATE OF status ON facts
                   BEGIN SELECT RAISE(ABORT, 'retire failed'); END"""
            )
            with pytest.raises(aiosqlite.IntegrityError, match="retire failed"):
                await _button(view, f"Confirm and replace #{old}").callback(_interaction(db))
            await self._still_pending(db, candidate)
            assert [f.id for f in await get_active_facts(db, GUILD)] == [old]

    async def test_late_complementary_judgement_cancels_the_replacement(
        self, conn: aiosqlite.Connection
    ) -> None:
        old, candidate = await self._candidate(conn, None)
        _, view = await _open_review(conn)
        await record_relationship_judgement(
            conn,
            guild_id=GUILD,
            pending_id=candidate,
            relationship=SupersessionRelationship.COMPLEMENTARY,
            reasoning="Different series",
        )
        await _button(view, f"Confirm and replace #{old}").callback(_interaction(conn))
        await self._still_pending(conn, candidate)
        assert [f.id for f in await get_active_facts(conn, GUILD)] == [old]
