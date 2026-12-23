"""A server export is one complete, vector-free revision on both storage drivers."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from datetime import datetime
from unittest.mock import patch

import aiosqlite
import pytest

from aura.commands import data_admin
from aura.db import repository
from aura.db.connection import connection_lock
from aura.db.models import Fact, FactStatus
from aura.privacy.export import ExportFile
from tests.offline_storage import LocalStore, local_store  # noqa: F401
from tests.privacy_data import GUILD_A, GUILD_B, MEMBER
from tests.test_p7a_commands import _interaction


async def _seed(db: aiosqlite.Connection) -> list[int]:
    """Two linked facts, a replacement and an unrelated reference pair."""
    ids: list[int] = []
    for guild in (GUILD_A, GUILD_B):
        for msg in (1, 2):
            fact = await repository.create_fact(
                db,
                guild_id=guild,
                channel_id=1,
                message_id=msg,
                content=f"entry-{guild}-{msg}",
                embedding=b"vector",
                source_author_id=MEMBER,
            )
            ids.append(fact.id)
        assert await repository.link_facts(db, guild_id=guild, fact_id_1=ids[-2], fact_id_2=ids[-1])
    new = await repository.supersede_fact(
        db,
        old_fact_id=ids[0],
        guild_id=GUILD_A,
        channel_id=1,
        message_id=3,
        content="new entry",
        embedding=b"updated",
    )
    return [*ids[:2], new.id]


async def test_export_takes_one_turn_and_only_reads_display_data(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with store.open() as db, store.ledger() as ledger:
        ids = await _seed(db)
        call = _interaction(db, ledger)
        lock = connection_lock(db)
        acquire = lock.acquire
        grants = 0
        statements: list[str] = []
        rendered: list[Fact] = []
        build = data_admin.build_export
        loop_thread = threading.get_ident()

        async def watch() -> bool:
            nonlocal grants
            grants += 1
            return await acquire()

        def render(
            facts: Sequence[Fact],
            links: Sequence[tuple[int, int]],
            *,
            locale: str,
            exported_at: datetime,
        ) -> tuple[ExportFile, ExportFile]:
            assert threading.get_ident() != loop_thread
            assert not lock.locked()
            assert list(links) == [(ids[0], ids[1])]
            rendered.extend(facts)
            return build(facts, links, locale=locale, exported_at=exported_at)

        monkeypatch.setattr(lock, "acquire", watch)
        await db.execute("PRAGMA query_only=ON")
        await db.set_trace_callback(statements.append)
        try:
            with (
                patch.object(data_admin, "_last_export", {}),
                patch.object(data_admin, "build_export", render),
            ):
                await data_admin.export_command.callback(call)
        finally:
            await db.set_trace_callback(None)
        sent = call.followup.send.await_args
        assert sent.kwargs["ephemeral"] and len(sent.kwargs["files"]) == 2
        assert [f.id for f in rendered] == ids
        assert all(f.guild_id == GUILD_A for f in rendered)
        assert (
            rendered[0].status == FactStatus.SUPERSEDED and rendered[0].superseded_by_id == ids[2]
        )
        assert grants == 1
        selects = [s for s in statements if s.strip().upper().startswith("SELECT")]
        assert len(selects) == 2
        assert all("embedding" not in s and "author" not in s for s in selects)
        assert all(f.embedding == b"" for f in rendered)
        assert not db.in_transaction


async def test_export_decodes_history_off_the_gateway(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        ids = await _seed(db)
        observed: list[int] = []
        validate = Fact.__init__

        def observe(self: Fact, **kwargs: object) -> None:
            observed.append(threading.get_ident())
            validate(self, **kwargs)

        with patch.object(data_admin, "_last_export", {}), patch.object(Fact, "__init__", observe):
            await data_admin.export_command.callback(_interaction(db, ledger))
        assert len(observed) == len(ids)
        assert threading.get_ident() not in observed


async def test_export_rejects_excess_before_rendering_history(store: LocalStore) -> None:
    """A raw payload larger than either upload already excludes a complete CSV."""
    from aura.i18n import t
    from aura.privacy.export import MAX_EXPORT_FILE_BYTES

    async with store.open() as db, store.ledger() as ledger:
        chunk = "資料" * 250
        copies = MAX_EXPORT_FILE_BYTES // len(chunk.encode()) + 1
        await db.executemany(
            """INSERT INTO facts(guild_id, channel_id, message_id, content, embedding, created_at)
               VALUES(?, 1, ?, ?, X'', '2026-01-01T00:00:00Z')""",
            ((GUILD_A, i, chunk) for i in range(1, copies + 1)),
        )
        await db.commit()
        call = _interaction(db, ledger)
        with (
            patch.object(data_admin, "_last_export", {}),
            patch.object(
                data_admin, "build_export", side_effect=AssertionError("oversized render")
            ) as render,
        ):
            await data_admin.export_command.callback(call)
            render.assert_not_called()
        call.followup.send.assert_awaited_once_with(t("export_too_large", "en-US"), ephemeral=True)
        assert not db.in_transaction


async def test_references_and_history_survive_a_commit_between_reads(store: LocalStore) -> None:
    """An independent WAL commit belongs entirely to the next export."""
    from contextlib import closing

    from aura.db.encryption import open_sync

    async with store.open() as db, store.ledger() as ledger:
        ids = await _seed(db)
        added: list[int] = []

        def intervene(query: str) -> None:
            if added or "fact_links" not in query:
                return
            with closing(open_sync(store.main, store.key)) as writer:
                result = writer.execute(
                    """INSERT INTO facts(guild_id,channel_id,message_id,content,embedding,created_at)
                       VALUES(?,1,4,'another entry',X'','2026-03-01T00:00:00Z')""",
                    (GUILD_A,),
                )
                new_id = result.lastrowid
                assert new_id is not None
                writer.execute(
                    "INSERT INTO fact_links VALUES(?, ?, '2026-03-01T00:00:00Z')",
                    (ids[1], new_id),
                )
                writer.commit()
                added.append(new_id)

        await db.set_trace_callback(intervene)
        try:
            with (
                patch.object(data_admin, "_last_export", {}),
                patch.object(data_admin, "build_export", wraps=data_admin.build_export) as render,
            ):
                await data_admin.export_command.callback(_interaction(db, ledger))
        finally:
            await db.set_trace_callback(None)
        assert len(added) == 1
        facts, links = render.call_args.args
        assert [f.id for f in facts] == ids
        assert links == [(ids[0], ids[1])]
        assert await repository.get_guild_links(db, GUILD_A) == [*links, (ids[1], added[0])]
