"""Fact tools at 2,000 facts: find by number or words, page, open, reactivate (Stufe 6h)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import discord
import pytest
from fastembed import TextEmbedding

from lyvure.commands.data_admin import forget_command
from lyvure.commands.fact_lookup import (
    MAX_CHOICES,
    active_fact_autocomplete,
    any_fact_autocomplete,
    choice_name,
    find_fact_choices,
    fold,
    matches,
    matching_facts,
    rank_fact_choices,
)
from lyvure.commands.facts import ReactivateView, list_facts_command
from lyvure.commands.links import link_command, unlink_command
from lyvure.commands.supersede import supersede_command
from lyvure.config import Settings
from lyvure.db.care import (
    Resolution,
    SuggestionKind,
    SuggestionSource,
    accept_suggestion,
    open_suggestions,
    pair_digest,
    record_suggestion,
    undo_accepted_suggestion,
)
from lyvure.db.deletion import forget_fact
from lyvure.db.models import FactStatus
from lyvure.db.repository import (
    create_fact,
    get_fact_by_id,
    init_schema,
    supersede_fact_with_existing_successor,
)
from lyvure.embeddings import embed_text, find_similar_facts
from lyvure.retrieval.hybrid import HybridRetrievalConfig, retrieve_for_question

GUILD = 100000000000000001
OTHER_GUILD = 200000000000000002
MOD = 111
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
    guild_id: int | None = GUILD,
    manage_guild: bool = True,
) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.locale = "en-US"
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
    interaction.original_response = AsyncMock(return_value=MagicMock())
    return interaction


async def _fact(
    conn: aiosqlite.Connection, content: str, guild: int = GUILD, message_id: int = 0
) -> int:
    fact = await create_fact(
        conn,
        guild_id=guild,
        channel_id=5,
        message_id=message_id,
        content=content,
        embedding=EMBEDDING,
    )
    return fact.id


class TestFolding:
    @pytest.mark.parametrize(
        ("content", "typed"),
        [
            ("Das Mentoriat trifft sich montags.", "mentoriat"),
            ("Über das Turnier", "uber"),
            ("Über das Turnier", "ÜBER turnier"),
            ("İstanbul buluşması", "istanbul"),
            ("ＡＢＣ full width", "abc"),
            ("Café Rose", "cafe rose"),
            ("ゲームナイトは金曜日", "金曜"),
        ],
    )
    def test_every_typed_word_is_found_folded(self, content: str, typed: str) -> None:
        assert matches(content, typed)

    def test_a_missing_word_does_not_match(self) -> None:
        assert not matches("Das Mentoriat trifft sich montags.", "mentoriat freitags")

    def test_zero_width_and_bidi_marks_do_not_break_folding(self) -> None:
        assert fold("\u200bQuiz\u200b") in ("\u200bquiz\u200b", "quiz")

    @pytest.mark.parametrize(
        "content",
        ["a" * 500, "line one\nline two\tthree", "👨‍👩‍👧‍👦 " * 40, "\u202eevil\u202c", ""],
    )
    def test_choice_names_fit_discord(self, content: str) -> None:
        name = choice_name(123456789, content, FactStatus.ACTIVE)
        assert 1 <= len(name) <= 100
        assert "\n" not in name and "\t" not in name


class TestAutocomplete:
    async def test_a_number_finds_that_fact_first(self, conn: aiosqlite.Connection) -> None:
        for index in range(1, 30):
            await _fact(conn, f"Fakt Nummer {index}")
        choices = await find_fact_choices(conn, guild_id=GUILD, typed="#12")
        assert choices[0].value == 12
        assert {choice.value for choice in choices} >= {12}

    async def test_words_find_facts_newest_first_and_at_most_25(
        self, conn: aiosqlite.Connection
    ) -> None:
        for index in range(40):
            await _fact(conn, f"Der Brettspielabend Nummer {index}")
        await _fact(conn, "Etwas ganz anderes")
        choices = await find_fact_choices(conn, guild_id=GUILD, typed="brettspielabend")
        assert len(choices) == MAX_CHOICES
        assert choices[0].value == 40

    async def test_retired_facts_only_where_asked(self, conn: aiosqlite.Connection) -> None:
        old, new = await _fact(conn, "Raid montags"), await _fact(conn, "Raid dienstags")
        await supersede_fact_with_existing_successor(
            conn, guild_id=GUILD, old_fact_id=old, new_fact_id=new
        )
        active = await find_fact_choices(conn, guild_id=GUILD, typed="raid")
        every = await find_fact_choices(conn, guild_id=GUILD, typed="raid", include_superseded=True)
        assert [choice.value for choice in active] == [new]
        assert [choice.value for choice in every] == [new, old]

    async def test_another_servers_facts_never_appear(self, conn: aiosqlite.Connection) -> None:
        await _fact(conn, "Geheimer Fakt", guild=OTHER_GUILD)
        assert await find_fact_choices(conn, guild_id=GUILD, typed="geheim") == []

    @pytest.mark.parametrize(
        "asker",
        [{"manage_guild": False}, {"guild_id": None}],
    )
    async def test_no_suggestions_without_manage_server(
        self, conn: aiosqlite.Connection, asker: dict[str, object]
    ) -> None:
        await _fact(conn, "Fakt, den nur Moderatoren sehen sollen")
        interaction = _interaction(conn, **asker)  # type: ignore[arg-type]
        assert await active_fact_autocomplete(interaction, "fakt") == []
        assert await any_fact_autocomplete(interaction, "") == []

    async def test_a_moderator_gets_suggestions(self, conn: aiosqlite.Connection) -> None:
        await _fact(conn, "Fakt")
        assert len(await active_fact_autocomplete(_interaction(conn), "")) == 1

    @pytest.mark.parametrize(
        "typed", ["", " ", "#", "##", "1" * 500, "%", "_", "'; DROP TABLE facts; --"]
    )
    async def test_odd_input_never_raises(self, conn: aiosqlite.Connection, typed: str) -> None:
        await _fact(conn, "Fakt 1")
        await find_fact_choices(conn, guild_id=GUILD, typed=typed)
        assert await get_fact_by_id(conn, guild_id=GUILD, fact_id=1) is not None

    @pytest.mark.parametrize(
        ("command", "parameters"),
        [
            (supersede_command, ["old_fact_id", "new_fact_id"]),
            (link_command, ["fact_a_id", "fact_b_id"]),
            (unlink_command, ["fact_a_id", "fact_b_id"]),
            (forget_command, ["fact_id"]),
            (list_facts_command, ["fact"]),
        ],
    )
    def test_every_fact_option_has_autocomplete(
        self, command: object, parameters: list[str]
    ) -> None:
        for name in parameters:
            assert command._params[name].autocomplete is not None  # type: ignore[attr-defined]

    async def test_two_thousand_facts_answer_quickly(self, conn: aiosqlite.Connection) -> None:
        import time

        await conn.executemany(
            "INSERT INTO facts (guild_id, channel_id, message_id, content, embedding, status, "
            "created_at) VALUES (?, 5, 0, ?, ?, 'active', '2027-01-01T00:00:00Z')",
            [(GUILD, f"Fakt Nummer {i} über Thema {i % 50}", EMBEDDING) for i in range(2000)],
        )
        await conn.commit()
        started = time.perf_counter()
        choices = await find_fact_choices(conn, guild_id=GUILD, typed="thema 7")
        assert time.perf_counter() - started < 1.0
        assert choices


class TestFactsCommand:
    async def _call(self, conn: aiosqlite.Connection, **options: object) -> MagicMock:
        interaction = _interaction(conn)
        await list_facts_command.callback(interaction, **options)  # type: ignore[arg-type]
        return interaction

    async def test_pages_reach_every_fact(self, conn: aiosqlite.Connection) -> None:
        await conn.executemany(
            "INSERT INTO facts (guild_id, channel_id, message_id, content, embedding, status, "
            "created_at) VALUES (?, 5, 0, ?, ?, 'active', '2027-01-01T00:00:00Z')",
            [(GUILD, f"Fakt {i}", EMBEDDING) for i in range(2000)],
        )
        await conn.commit()
        last = await self._call(conn, page=100)
        embed = last.response.send_message.call_args.kwargs["embed"]
        assert [field.name for field in embed.fields][-1] == "#1"
        assert "Page 100 of 100" in embed.footer.text
        beyond = await self._call(conn, page=500)
        assert (
            "Page 100 of 100" in beyond.response.send_message.call_args.kwargs["embed"].footer.text
        )

    async def test_a_fact_opens_with_its_history_and_can_be_reactivated(
        self, conn: aiosqlite.Connection
    ) -> None:
        old = await _fact(conn, "Raid montags", message_id=77)
        new = await _fact(conn, "Raid dienstags")
        await supersede_fact_with_existing_successor(
            conn, guild_id=GUILD, old_fact_id=old, new_fact_id=new
        )

        opened = await self._call(conn, fact=new)
        embed = opened.response.send_message.call_args.kwargs["embed"]
        fields = {field.name: field.value for field in embed.fields}
        assert f"#{old}" in fields["Replaces"]

        retired = await self._call(conn, fact=old)
        kwargs = retired.response.send_message.call_args.kwargs
        assert f"#{new}" in {f.name: f.value for f in kwargs["embed"].fields}["Replaced by"]
        assert (
            f"/{GUILD}/5/77" in {f.name: f.value for f in kwargs["embed"].fields}["Source message"]
        )
        view = kwargs["view"]
        assert isinstance(view, ReactivateView)

        assert await view.interaction_check(_interaction(conn, manage_guild=False)) is False
        press = _interaction(conn)
        await view.children[0].callback(press)  # type: ignore[attr-defined]
        fact = await get_fact_by_id(conn, guild_id=GUILD, fact_id=old)
        assert fact is not None and fact.status is FactStatus.ACTIVE

        again = _interaction(conn)
        second = ReactivateView(
            db=conn, guild_id=GUILD, fact_id=old, locale="en-US", invoker_id=MOD
        )
        await second.children[0].callback(again)  # type: ignore[attr-defined]
        assert "could not be reactivated" in again.response.edit_message.call_args.kwargs["content"]

    async def test_another_servers_fact_is_not_found(self, conn: aiosqlite.Connection) -> None:
        other = await _fact(conn, "Fremd", guild=OTHER_GUILD)
        called = await self._call(conn, fact=other)
        assert "has no fact" in called.response.send_message.call_args.args[0]

    async def test_word_search_finds_what_similarity_misses(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        for content in (
            "Das Mentoriat trifft sich montags.",
            "Die Snacks bringt jeder selbst mit.",
        ):
            vector = await embed_text(embedding_model, content)
            await create_fact(
                conn,
                guild_id=GUILD,
                channel_id=5,
                message_id=0,
                content=content,
                embedding=vector.tobytes(),
            )
        interaction = _interaction(conn)
        interaction.client.embedding_model = embedding_model
        await list_facts_command.callback(interaction, query="mentoriat")  # type: ignore[arg-type]
        embed = interaction.response.send_message.call_args.kwargs["embed"]
        assert embed.fields[0].name == "#1"


def _settings() -> Settings:
    return Settings(_env_file=None, discord_token="t", llm_api_key="k")  # type: ignore[arg-type]


class TestTheNextAnswerChangesAtOnce:
    """Every path that changes a fact is seen by the very next question (no stale cache)."""

    async def _selected(
        self, conn: aiosqlite.Connection, model: TextEmbedding, question: str
    ) -> list[int]:
        similar = await find_similar_facts(
            conn, model, guild_id=GUILD, query=question, top_k=1_000_000
        )
        config = HybridRetrievalConfig.from_settings(_settings(), fact_limit=5)
        retrieval = await retrieve_for_question(
            similar, question=question, guild_id=GUILD, config=config
        )
        return sorted(scored.fact.id for scored in retrieval.selected)

    async def test_accept_undo_supersede_and_forget(
        self, conn: aiosqlite.Connection, embedding_model: TextEmbedding
    ) -> None:
        texts = [
            "Der Brettspielabend am Freitag, 15. Januar, fällt aus.",
            "Der Brettspielabend findet stattdessen am Samstag, 16. Januar, statt.",
        ]
        ids = []
        for content in texts:
            vector = await embed_text(embedding_model, content)
            fact = await create_fact(
                conn,
                guild_id=GUILD,
                channel_id=5,
                message_id=0,
                content=content,
                embedding=vector.tobytes(),
            )
            ids.append(fact.id)
        cancelled, moved = ids
        question = "Wann ist der nächste Brettspielabend?"
        assert await self._selected(conn, embedding_model, question) == [cancelled, moved]

        row = await record_suggestion(
            conn,
            guild_id=GUILD,
            kind=SuggestionKind.REPLACE,
            older_fact_id=cancelled,
            newer_fact_id=moved,
            digest=pair_digest(*texts),
            source=SuggestionSource.JUDGE,
            now=NOW,
        )
        assert row is not None
        await accept_suggestion(
            conn,
            guild_id=GUILD,
            suggestion_id=row,
            resolution=Resolution.RETIRE_OLDER,
            resolved_by_id=MOD,
            now=NOW,
        )
        assert await self._selected(conn, embedding_model, question) == [moved]

        await undo_accepted_suggestion(
            conn, guild_id=GUILD, suggestion_id=row, resolved_by_id=MOD, now=NOW
        )
        assert await self._selected(conn, embedding_model, question) == [cancelled, moved]

        await supersede_fact_with_existing_successor(
            conn, guild_id=GUILD, old_fact_id=cancelled, new_fact_id=moved
        )
        assert await self._selected(conn, embedding_model, question) == [moved]

        await forget_fact(conn, guild_id=GUILD, fact_id=moved)
        assert await self._selected(conn, embedding_model, question) == []
        assert await open_suggestions(conn, guild_id=GUILD) == []


class TestRankingStaysCheap:
    def test_a_common_digit_prefix_fills_the_list_and_stops(self) -> None:
        facts = [(index, f"fact {index}", FactStatus.ACTIVE) for index in range(1, 50_001)]
        started = time.monotonic()
        ranked = rank_fact_choices(facts, "1")
        assert time.monotonic() - started < 1.0
        assert len(ranked) == MAX_CHOICES and ranked[0][0] == 1
        assert len({fact[0] for fact in ranked}) == MAX_CHOICES

    def test_a_number_inside_a_text_comes_after_matching_ids(self) -> None:
        facts = [
            (500, "Treffen um 7 Uhr", FactStatus.ACTIVE),
            (7, "anderes", FactStatus.ACTIVE),
            (70, "noch etwas", FactStatus.ACTIVE),
        ]
        assert [fact[0] for fact in rank_fact_choices(facts, "7")] == [7, 70, 500]

    def test_huge_rows_do_not_stall_word_matching(self) -> None:
        huge = "Brettspielabend " * 500_000
        facts = [(index, huge, FactStatus.ACTIVE) for index in range(1, 30)]
        started = time.monotonic()
        assert matching_facts(facts, "zzz", limit=25) == []
        assert time.monotonic() - started < 2.0

    def test_word_matching_stops_at_its_limit(self) -> None:
        facts = [(index, "Mentoriat am Montag", FactStatus.ACTIVE) for index in range(1, 100)]
        assert len(matching_facts(facts, "mentoriat", limit=3)) == 3
