"""One migration sequence for recovery and the bot's first login."""

from __future__ import annotations

import re

import pytest

from lyvure.db.encryption import connect_database
from lyvure.db.privacy_schema import ADDED_COLUMNS
from lyvure.db.proactive_signals import OutdatedDiagnosticTableError
from lyvure.privacy.ledger import DeletionLedger
from lyvure.privacy.requests import reapply_ledger
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import BEFORE, GUILD_A, OTHER, add_fact
from tests.test_pending_facts import TestSchemaMigration as LegacyPending
from tests.test_proactive_signals import _PHASE_2A_2_TABLE
from tests.test_subscriptions_db import PRE_FIX_TABLE


async def test_mixed_early_schema_restarts_in_place(store: LocalStore) -> None:
    from lyvure.db.bootstrap import migrate

    async with store.open() as db:
        reference = {
            name: {r[1] for r in await db.execute_fetchall(f"PRAGMA table_info({name})")}
            for (name,) in await db.execute_fetchall(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
    async with connect_database(str(store.main), store.key) as db:
        # SQLite before 3.47 can misparse DROP COLUMN after a line comment.
        # Build each empty legacy table from its uncommented declaration.
        for table, _column, _ in ADDED_COLUMNS:
            if table != "pending_facts":
                [(ddl,)] = await db.execute_fetchall(
                    "SELECT sql FROM sqlite_master WHERE name=?", (table,)
                )
                await db.execute(f"DROP TABLE {table}")
                await db.execute(re.sub(r"--.*", "", ddl))
        await add_fact(db, guild_id=GUILD_A, author=OTHER, when=BEFORE)
        await db.executescript("DROP TABLE proactive_signals; DROP TABLE guild_subscriptions;")
        await db.execute(_PHASE_2A_2_TABLE)
        await db.execute(PRE_FIX_TABLE)
        await LegacyPending._phase_3a2_table(db)
        await db.executescript("""
        ALTER TABLE proactive_escalations DROP COLUMN actor_tag;
        ALTER TABLE proactive_escalations DROP COLUMN stood_down_at;
        ALTER TABLE proactive_escalations DROP COLUMN extra_answer_calls;
        DROP TABLE guild_departures;
        DROP TABLE privacy_checkpoint;
        DROP TABLE detached_calls;
        """)
        for table, column, _ in ADDED_COLUMNS:
            if table != "pending_facts":
                await db.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        await db.commit()
    for cycle in range(3):
        async with connect_database(str(store.main), store.key) as db:
            ledger = await DeletionLedger.open(str(store.journal), store.key, database=db)
            try:
                assert bool(await migrate(db)) is (cycle == 0)
                assert (await reapply_ledger(db, ledger, bind_empty=True)).total == 0
                for table, expected in reference.items():
                    assert {
                        r[1] for r in await db.execute_fetchall(f"PRAGMA table_info({table})")
                    } == expected
                assert await db.execute_fetchall("SELECT source_author_id FROM facts") == [(None,)]
                assert not await db.execute_fetchall("PRAGMA foreign_key_check")
                assert not db.in_transaction
            finally:
                await ledger.close()


async def test_incompatible_diagnostic_shape_requires_operator(store: LocalStore) -> None:
    from lyvure.db.bootstrap import migrate

    async with store.open() as db:
        await db.executescript("""
        DROP TABLE proactive_signals;
        CREATE TABLE proactive_signals (id INTEGER PRIMARY KEY, guild_id INTEGER, score REAL,created_at TEXT);
        INSERT INTO proactive_signals VALUES (1,1,1.0,'2026');
        """)
        with pytest.raises(OutdatedDiagnosticTableError):
            await migrate(db)
        assert await db.execute_fetchall("SELECT score FROM proactive_signals") == [(1.0,)]
