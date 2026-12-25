"""The single ordered schema bootstrap for first login and offline recovery."""

from __future__ import annotations

import aiosqlite

from lyvure.db import init_schema
from lyvure.db.pending_facts import verify_pending_facts_schema
from lyvure.db.privacy_schema import verify_data_obligations_schema
from lyvure.db.proactive_signals import verify_signal_schema
from lyvure.db.proactive_state import verify_escalation_schema
from lyvure.db.subscriptions import verify_subscriptions_schema


async def migrate(db: aiosqlite.Connection) -> list[str]:
    """Install current tables, connection-local guards and additive columns.

    Notes
    -----
    CREATE IF NOT EXISTS leaves old column layouts intact. Each step must
    tolerate a prior partial run. Refuse incompatible diagnostic data before
    enabling workers. Bind and replay the ledger after this sequence.
    """
    await init_schema(db)
    await verify_signal_schema(db)
    await verify_escalation_schema(db)
    await verify_pending_facts_schema(db)
    await verify_subscriptions_schema(db)
    return await verify_data_obligations_schema(db)
