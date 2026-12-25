"""Exercise actual service startup, migrations, replay and teardown without a gateway."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import SecretStr

from lyvure import main
from lyvure.config import Settings
from lyvure.db.connection import connection_lock
from lyvure.db.encryption import DatabaseOpenError
from lyvure.db.recovery import LEDGER, MAIN, backup_pair, bootstrap, restore_pair, verify_pair
from lyvure.privacy.ledger import DeletionKind, DeletionReason, LedgerEntry, MemberDeletionMode
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import BEFORE, GUILD_A, MEMBER, OTHER, REQUEST, add_fact


@asynccontextmanager
async def _offline(folder: Path, store: LocalStore) -> AsyncIterator[main.LyvureClient]:
    settings = Settings(
        _env_file=None,
        discord_token=SecretStr("local-only"),
        database_path=str(folder / MAIN),
        deletion_ledger_path=str(folder / LEDGER),
        database_encryption_key=SecretStr(store.key) if store.key else None,
    )
    client = main.create_client(main.get_translator(), settings)
    with (
        patch.object(main, "TextEmbedding"),
        patch.object(main.QuestionDetector, "create", new_callable=AsyncMock),
        patch.object(main, "create_fact_worthiness_detector", new_callable=AsyncMock),
        patch.object(client, "is_ready", return_value=True),
        patch.object(client.tree, "sync", new_callable=AsyncMock),
    ):
        async with client:
            yield client
    assert client.db is None and client.deletion_ledger is None and client.readiness is None
    assert client.is_closed() and not client.active


async def test_real_startup_orders_replay_workers_and_gateway_readiness(store: LocalStore) -> None:
    """Every restart must see the latest erasure before the command tree syncs."""
    live = store.directory / "app"
    main_path = live / MAIN
    ledger_path = live / LEDGER
    if store.key:
        assert (await asyncio.to_thread(bootstrap, live, store.key)).sequence == 0
    else:
        live.mkdir(mode=0o700)

    async with _offline(live, store) as client:
        with patch.object(main, "TextEmbedding") as load:
            await client.setup_hook()
        load.assert_called_once_with(client.settings.embedding_model, threads=1)
        db, ledger = client.db, client.deletion_ledger
        assert db is not None and ledger is not None
        assert client.readiness is not None and not await client.readiness.check()
        assert await ledger.count() == 0
        # Workers are live. The fixture uses direct SQL, so we own its lock.
        async with connection_lock(db):
            for author in (MEMBER, OTHER):
                await add_fact(db, guild_id=GUILD_A, author=author, when=BEFORE)
        await asyncio.to_thread(
            backup_pair, main_path, ledger_path, store.directory / "image", store.key
        )
        # Reproduce interruption between the two independent commits.
        await ledger.record(
            LedgerEntry(
                kind=DeletionKind.MEMBER,
                reason=DeletionReason.MEMBER_REQUEST,
                mode=MemberDeletionMode.DELETE_FACTS,
                requested_at=REQUEST,
                guild_id=GUILD_A,
                user_id=MEMBER,
            )
        )

    async def verify_start(folder: Path) -> None:
        async with _offline(folder, store) as restarted:

            async def sync() -> None:
                db, ledger = restarted.db, restarted.deletion_ledger
                assert db is not None and ledger is not None
                async with connection_lock(db):
                    assert await db.execute_fetchall("SELECT source_author_id FROM facts") == [
                        (OTHER,)
                    ]
                    assert not await db.execute_fetchall("PRAGMA foreign_key_check")
                    assert not db.in_transaction
                assert (await ledger.entries())[0].completed_at is not None
                assert restarted._workers_running()

            with patch.object(restarted.tree, "sync", side_effect=sync) as publish:
                await restarted.setup_hook()
                publish.assert_awaited_once()
            ready = restarted.readiness
            assert ready is not None and not await ready.check()
            await restarted.on_ready()
            assert await ready.check() and restarted._workers_running()
            await restarted.on_disconnect()
            assert not await ready.check()
            await restarted.on_resumed()
            assert await ready.check()
            await asyncio.gather(restarted.close(), restarted.close())

    await verify_start(live)
    current = await asyncio.to_thread(verify_pair, main_path, ledger_path, store.key)
    assert current.sequence == 1
    restored = store.directory / "recovered"
    assert (
        await asyncio.to_thread(
            restore_pair,
            store.directory / "image" / MAIN,
            ledger_path,
            restored,
            store.key,
            expected=current.fingerprint,
        )
        == current
    )
    for _ in range(2):
        await verify_start(restored)

    (restored / LEDGER).rename(restored / "retained.db")
    async with _offline(restored, store) as incomplete:
        with (
            patch.object(incomplete.tree, "sync", new_callable=AsyncMock) as publish,
            pytest.raises(DatabaseOpenError),
        ):
            await incomplete.setup_hook()
        publish.assert_not_awaited()
        assert incomplete.readiness is None and not (restored / LEDGER).exists()


@pytest.mark.parametrize("operation", ["write", "probe", "vector", "delivery"])
async def test_transaction_state_stays_on_the_driver_thread(
    store: LocalStore, operation: str
) -> None:
    """The loop must not wait on a native mutex held by a worker callback."""
    import aiosqlite

    from lyvure.db.availability import write_probe
    from lyvure.db.connection import write_transaction
    from lyvure.db.repository import facts_still_current, get_active_facts
    from lyvure.vector_index import active_index

    def reject(_: aiosqlite.Connection) -> None:
        raise AssertionError("Driver state was read directly from the loop")

    async with store.open() as db:
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        facts = await get_active_facts(db, GUILD_A)
        with (
            patch.object(aiosqlite.Connection, "in_transaction", property(reject)),
            patch.object(aiosqlite.Connection, "isolation_level", property(reject)),
        ):
            if operation == "write":
                for immediate in (False, True):
                    async with write_transaction(db, immediate=immediate):
                        await db.execute("UPDATE facts SET content=content")
            elif operation == "probe":
                async with write_probe(db):
                    assert await db.execute_fetchall("SELECT 1") == [(1,)]
            elif operation == "vector":
                index = await active_index(db, GUILD_A, 384)
                assert index.facts
                assert await active_index(db, GUILD_A, 384) is index
            else:
                assert await facts_still_current(db, guild_id=GUILD_A, facts=facts)


async def test_idle_only_operations_preserve_a_pending_transaction(store: LocalStore) -> None:
    """A probe, dispatch or second writer must leave the caller's work alone."""
    from lyvure.db.availability import write_probe
    from lyvure.db.connection import write_transaction
    from lyvure.db.repository import facts_still_current, get_active_facts

    async with store.open() as db:
        await add_fact(db, guild_id=GUILD_A, author=MEMBER, when=BEFORE)
        facts = await get_active_facts(db, GUILD_A)
        await db.execute("BEGIN")
        try:
            for immediate in (False, True):
                with pytest.raises(RuntimeError, match="idle connection"):
                    async with write_transaction(db, immediate=immediate):
                        pytest.fail("A foreign transaction must stay private")
            with pytest.raises(DatabaseOpenError):
                async with write_probe(db):
                    pytest.fail("A foreign transaction must stay private")
            assert not await facts_still_current(db, guild_id=GUILD_A, facts=facts)
            assert db.in_transaction
        finally:
            await db.rollback()
        assert await facts_still_current(db, guild_id=GUILD_A, facts=facts)
