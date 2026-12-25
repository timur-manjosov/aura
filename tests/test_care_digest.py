"""The digest's knowledge-care line: a count, never a fact, never content (Stufe 6h)."""

from __future__ import annotations

from datetime import UTC, datetime

import aiosqlite
import pytest

from lyvure.cards import build_digest_card
from lyvure.db.care import SuggestionKind, SuggestionSource, record_suggestion
from lyvure.db.repository import create_fact, init_schema
from lyvure.digest.builder import DigestContent, build_digest
from lyvure.digest.formatter import build_digest_embed

GUILD = 7
NOW = datetime(2027, 1, 20, 12, tzinfo=UTC)
SECRET_FACT = "Das Passwort des Lagers steht im Mod-Kanal."


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


async def _one_open_suggestion(conn: aiosqlite.Connection) -> None:
    fact = await create_fact(
        conn, guild_id=GUILD, channel_id=1, message_id=0, content=SECRET_FACT, embedding=b"\0" * 8
    )
    await record_suggestion(
        conn,
        guild_id=GUILD,
        kind=SuggestionKind.PAST,
        older_fact_id=fact.id,
        newer_fact_id=None,
        digest="d",
        source=SuggestionSource.CODE,
        now=NOW,
    )


class TestTheCount:
    async def test_counted_only_when_switched_on(self, conn: aiosqlite.Connection) -> None:
        await _one_open_suggestion(conn)
        window = {
            "since": "2027-01-21T00:00:00.000000+00:00",
            "until": "2027-01-22T00:00:00.000000+00:00",
        }
        off = await build_digest(conn, guild_id=GUILD, **window)
        on = await build_digest(conn, guild_id=GUILD, include_care_count=True, **window)
        assert off.care_open == 0 and on.care_open == 1

    async def test_a_count_alone_never_makes_a_digest_worth_posting(
        self, conn: aiosqlite.Connection
    ) -> None:
        await _one_open_suggestion(conn)
        content = await build_digest(
            conn,
            guild_id=GUILD,
            since="2027-01-21T00:00:00.000000+00:00",
            until="2027-01-22T00:00:00.000000+00:00",
            include_care_count=True,
        )
        assert content.is_empty


def _content(care_open: int) -> DigestContent:
    from lyvure.db.models import Fact, FactStatus

    fact = Fact(
        id=1,
        guild_id=GUILD,
        channel_id=1,
        message_id=1,
        content="Neu: Quiz am Freitag.",
        embedding=b"",
        status=FactStatus.ACTIVE,
        created_at=NOW,
    )
    return DigestContent(
        guild_id=GUILD,
        covered_from=NOW,
        covered_until=NOW,
        new_facts=[fact],
        milestones=[],
        changes=[],
        care_open=care_open,
    )


class TestRendering:
    @pytest.mark.parametrize("locale", ["en-US", "de", "ja"])
    def test_both_looks_show_the_count_and_the_command(self, locale: str) -> None:
        embed = build_digest_embed(_content(3), locale=locale, interval_seconds=604800)
        assert embed.footer.text is not None and "/lyvure-pending" in embed.footer.text
        assert "3" in embed.footer.text
        card = build_digest_card(_content(3), locale=locale, interval_label="x", channel_names={})
        assert "/lyvure-pending" in card.footer

    def test_no_line_without_open_checks(self) -> None:
        embed = build_digest_embed(_content(0), locale="en-US", interval_seconds=604800)
        assert "/lyvure-pending" not in (embed.footer.text or "")
        card = build_digest_card(_content(0), locale="en-US", interval_label="x", channel_names={})
        assert "/lyvure-pending" not in card.footer
