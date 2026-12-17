"""When a guild gets its one 14-day trial (Stufe 6a).

A guild gets Pro for PLAN_TRIAL_DAYS days once per guild ID, and only if its
knowledge base is empty -- no fact and no candidate -- at the moment Aura first
sees it with plans switched on: when it joins, or, for a guild Aura is already
in, at the first start with PLAN_TIERS_ENABLED. A guild that already had a
trial never gets another, whether it is re-invited, waited out the purge period
(guild_trials outlives purge_guild) or arrives twice at once (the INSERT is
idempotent).

Only while billing is enforced: with BILLING_MODE=disabled every guild is Pro
anyway, and spending the one trial then would take it from a guild for nothing.

Imports aura.billing.plan_gate and aura.db; no Discord, no model.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Final

import aiosqlite

from aura.billing.plan_gate import PlanGate, tiers_on
from aura.db.connection import connection_lock
from aura.db.guild_trials import has_trial_record, start_trial

logger = logging.getLogger(__name__)

_MAX_GUILD_ID: Final = 2**63 - 1

_KNOWLEDGE_ROWS_SQL: Final = """
SELECT EXISTS (SELECT 1 FROM facts WHERE guild_id = ?)
    OR EXISTS (SELECT 1 FROM pending_facts WHERE guild_id = ?)
"""


async def knowledge_base_is_empty(conn: aiosqlite.Connection, *, guild_id: int) -> bool:
    """Report whether a guild has no fact and no candidate at all.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The guild.

    Returns
    -------
    bool
        True only when neither table holds a row for it, whatever its status:
        a superseded fact or a discarded candidate is still knowledge Aura
        gathered for this server.
    """
    async with connection_lock(conn):
        async with conn.execute(_KNOWLEDGE_ROWS_SQL, (guild_id, guild_id)) as cursor:
            row = await cursor.fetchone()
    return not (row is not None and bool(row[0]))


async def start_trial_if_eligible(
    conn: aiosqlite.Connection,
    gate: PlanGate,
    *,
    guild_id: int,
    now: datetime,
    days: int,
) -> datetime | None:
    """Start a guild's trial when it is eligible, and tell the plan gate.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The process's plan gate; updated in the same step as the row.
    guild_id
        The guild Aura just joined or first saw.
    now
        Timezone-aware moment.
    days
        PLAN_TRIAL_DAYS.

    Returns
    -------
    datetime or None
        When the new trial ends; None when nothing was started -- plans off,
        billing not enforced, a guild ID that is not a real ID, a trial already
        held, or a knowledge base that is not empty.
    """
    if not tiers_on(gate) or not gate.enforced:
        return None
    if not 0 < guild_id <= _MAX_GUILD_ID:
        return None
    if gate.trial_ends_at(guild_id) is not None:
        return None
    if await has_trial_record(conn, guild_id=guild_id):
        return None
    if not await knowledge_base_is_empty(conn, guild_id=guild_id):
        return None
    ends_at = await start_trial(conn, guild_id=guild_id, now=now, days=days)
    if ends_at is None:
        return None
    gate.record_trial(guild_id, ends_at)
    logger.info("Started a %d-day trial for a new server", days)
    return ends_at
