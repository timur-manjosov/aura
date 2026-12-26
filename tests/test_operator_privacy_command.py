"""/lyvure-operator-privacy beyond forget-member: forget-server, lookup-authors, status, errors.

tests/test_p7a_commands.py covers who may use the P7a commands and the
forget-member path. These tests drive the group's other three subcommands and
its error handler through their callbacks, against the shared invented
two-server database, so that the operator's tools are held to the same rules
as the member's: malformed input deletes nothing, one server's purge never
touches the other server or a billing row, and the status line holds counts
only.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import discord
import pytest
from discord import app_commands

import lyvure.commands.operator_privacy as operator_privacy
from lyvure.commands.operator_privacy import (
    forget_server_command,
    lookup_authors_command,
    status_command,
)
from lyvure.config import Settings
from lyvure.db.connection import utc_now
from lyvure.db.guild_departures import mark_departed
from lyvure.privacy.author_lookup import AuthorLookupResult
from lyvure.privacy.ledger import DeletionKind, DeletionLedger, DeletionReason
from tests.privacy_data import (
    BILLING_TABLES,
    GUILD_A,
    GUILD_B,
    MEMBER,
    open_database,
    populate,
    snapshot,
)


def _settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        discord_token="test",
        privacy_info_enabled=True,
        privacy_policy_url="https://example.org/privacy",
        privacy_contact="privacy@example.org",
        data_deletion_enabled=True,
    )


@pytest.fixture
async def db() -> AsyncIterator[aiosqlite.Connection]:
    connection = await open_database()
    yield connection
    await connection.close()


@pytest.fixture
async def ledger(tmp_path: Path) -> AsyncIterator[DeletionLedger]:
    opened = await DeletionLedger.open(str(tmp_path / "ledger.db"), None)
    yield opened
    await opened.close()


def _operator_interaction(db: aiosqlite.Connection, ledger: DeletionLedger) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.locale = "en-US"
    interaction.guild_id = GUILD_A
    interaction.client = MagicMock()
    interaction.client.db = db
    interaction.client.deletion_ledger = ledger
    interaction.client.settings = _settings()
    interaction.response = MagicMock()
    interaction.response.send_message = AsyncMock()
    interaction.response.defer = AsyncMock()
    interaction.response.is_done = MagicMock(return_value=False)
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock()
    return interaction


def _reply_text(interaction: MagicMock) -> str:
    """The one ephemeral reply a subcommand sent, whichever way it sent it."""
    sent = interaction.response.send_message.await_args or interaction.followup.send.await_args
    assert sent is not None
    assert sent.kwargs.get("ephemeral") is True
    return str(sent.args[0])


def _rows_of_guild(
    tables: dict[str, list[tuple[object, ...]]], guild_id: int
) -> dict[str, list[tuple[object, ...]]]:
    return {
        name: [row for row in rows if guild_id in row]
        for name, rows in tables.items()
        if name not in BILLING_TABLES
    }


class TestForgetServer:
    @pytest.mark.parametrize("raw", ["", "abc", "-1", "0", "1e5", " ", str(2**63), "１２３"])
    async def test_a_malformed_server_id_deletes_nothing(
        self, db: aiosqlite.Connection, ledger: DeletionLedger, raw: str
    ) -> None:
        await populate(db)
        before = await snapshot(db)
        interaction = _operator_interaction(db, ledger)

        await forget_server_command.callback(interaction, raw)  # type: ignore[call-arg]

        assert await snapshot(db) == before
        assert await ledger.count() == 0
        assert "nothing was deleted" in _reply_text(interaction)
        interaction.response.defer.assert_not_awaited()

    async def test_one_server_is_purged_and_the_other_server_and_billing_are_untouched(
        self, db: aiosqlite.Connection, ledger: DeletionLedger
    ) -> None:
        await populate(db)
        before = await snapshot(db)
        interaction = _operator_interaction(db, ledger)

        await forget_server_command.callback(interaction, str(GUILD_A))  # type: ignore[call-arg]

        after = await snapshot(db)
        assert _rows_of_guild(after, GUILD_B) == _rows_of_guild(before, GUILD_B)
        for table in BILLING_TABLES:
            assert after[table] == before[table]
        async with db.execute("SELECT COUNT(*) FROM facts WHERE guild_id = ?", (GUILD_A,)) as cur:
            row = await cur.fetchone()
        assert row is not None and row[0] == 0
        [entry] = await ledger.entries()
        assert entry.kind is DeletionKind.GUILD
        assert entry.reason is DeletionReason.OPERATOR_REQUEST
        assert entry.guild_id == GUILD_A
        assert _reply_text(interaction).startswith("Done: ")


class TestLookupAuthors:
    @pytest.mark.parametrize(
        ("rate_limited", "ending"),
        [(False, "still missing."), (True, "run it again in a minute.")],
    )
    async def test_the_reply_carries_the_counts_and_says_when_discord_stopped_it(
        self,
        db: aiosqlite.Connection,
        ledger: DeletionLedger,
        monkeypatch: pytest.MonkeyPatch,
        rate_limited: bool,
        ending: str,
    ) -> None:
        result = AuthorLookupResult(
            resolved=3, unknown=2, failed=1, remaining=4, rate_limited=rate_limited
        )
        lookup = AsyncMock(return_value=result)
        monkeypatch.setattr(operator_privacy, "lookup_missing_authors", lookup)
        interaction = _operator_interaction(db, ledger)

        await lookup_authors_command.callback(interaction)  # type: ignore[call-arg]

        lookup.assert_awaited_once()
        assert lookup.await_args is not None and lookup.await_args.args[0] is db
        text = _reply_text(interaction)
        assert "3 found, 2 unknown" in text and "1 failed" in text and "4 still missing" in text
        assert text.endswith(ending)


class TestStatus:
    async def test_counts_only_with_nothing_recorded(
        self, db: aiosqlite.Connection, ledger: DeletionLedger
    ) -> None:
        interaction = _operator_interaction(db, ledger)

        await status_command.callback(interaction)  # type: ignore[call-arg]

        text = _reply_text(interaction)
        assert "Deletion ledger: 0 entr(ies)" in text
        assert "Servers marked as left: 0 (0 past their 30-day period)" in text
        assert "Purge mode: report" in text
        assert text.endswith("author: 0.")

    async def test_departures_due_and_missing_authors_are_counted_and_no_id_is_shown(
        self, db: aiosqlite.Connection, ledger: DeletionLedger
    ) -> None:
        await populate(db)
        now = utc_now()
        # One server left long enough ago to be due, one only just now.
        await mark_departed(db, guild_id=GUILD_A, now=now - timedelta(days=31), grace_days=30)
        await mark_departed(db, guild_id=GUILD_B, now=now, grace_days=30)
        interaction = _operator_interaction(db, ledger)

        await status_command.callback(interaction)  # type: ignore[call-arg]

        text = _reply_text(interaction)
        assert "Servers marked as left: 2 (1 past their 30-day period)" in text
        # populate() stores one fact per server whose author was never looked up.
        assert text.endswith("author: 2.")
        for identifier in (GUILD_A, GUILD_B, MEMBER):
            assert str(identifier) not in text


class TestGroupErrors:
    async def test_a_failed_operator_check_gets_the_localized_refusal(
        self, db: aiosqlite.Connection, ledger: DeletionLedger
    ) -> None:
        interaction = _operator_interaction(db, ledger)
        handler = operator_privacy.privacy_group.on_error

        await handler(interaction, app_commands.CheckFailure())

        assert _reply_text(interaction) == "This command is restricted to Lyvure's operator."

    async def test_any_other_error_is_logged_and_not_answered(
        self,
        db: aiosqlite.Connection,
        ledger: DeletionLedger,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        interaction = _operator_interaction(db, ledger)
        handler = operator_privacy.privacy_group.on_error

        with caplog.at_level(logging.ERROR, logger=operator_privacy.__name__):
            await handler(interaction, app_commands.AppCommandError("boom"))

        assert "Unhandled error in /lyvure-operator-privacy" in caplog.text
        interaction.response.send_message.assert_not_awaited()
        interaction.followup.send.assert_not_awaited()
