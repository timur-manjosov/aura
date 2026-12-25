"""When a guild gets its one 14-day trial (Stufe 6a).

A guild gets Pro for PLAN_TRIAL_DAYS days once per guild ID, and only if its
knowledge base is empty -- no fact and no candidate -- at the moment Lyvure first
sees it with plans switched on: when it joins, or, for a guild Lyvure is already
in, at the first start with PLAN_TIERS_ENABLED. A guild that already had a
trial never gets another, whether it is re-invited, waited out the purge period
(guild_trials outlives purge_guild) or arrives twice at once (the INSERT is
idempotent).

Only while billing is enforced: with BILLING_MODE=disabled every guild is Pro
anyway, and spending the one trial then would take it from a guild for nothing.

Imports lyvure.billing.plan_gate and lyvure.db; no Discord, no model.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Final

import aiosqlite

from lyvure.billing.plan_gate import PlanGate, tiers_on
from lyvure.db.connection import write_through
from lyvure.db.guild_trials import knowledge_base_is_empty as knowledge_base_is_empty
from lyvure.db.guild_trials import start_trial

logger = logging.getLogger(__name__)

_MAX_GUILD_ID: Final = 2**63 - 1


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
        The guild Lyvure just joined or first saw.
    now
        Timezone-aware moment.
    days
        PLAN_TRIAL_DAYS.

    Returns
    -------
    datetime or None
        Trial end or None. Skip a disabled plan gate, an invalid server ID,
        a previous trial or a server with knowledge.

    Notes
    -----
    The database checks eligibility as it creates the record. Cancellation
    must never consume the one trial without updating the running bot.
    """
    if not tiers_on(gate) or not gate.enforced:
        return None
    if not 0 < guild_id <= _MAX_GUILD_ID:
        return None
    if gate.trial_ends_at(guild_id) is not None:
        return None

    async def commit_and_publish() -> datetime | None:
        ends_at = await start_trial(conn, guild_id=guild_id, now=now, days=days)
        if ends_at is not None:
            gate.record_trial(guild_id, ends_at)
            logger.info("Started a %d-day trial for a new server", days)
        return ends_at

    return await write_through(commit_and_publish())
