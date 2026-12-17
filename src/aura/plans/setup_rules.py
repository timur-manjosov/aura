"""The plan's rules for switching features on, in the shape aura.setup_flow checks.

/aura-config, the setup assistant and the web's setup routes all decide with
aura.setup_flow.plan_refusal; this module builds its input from the plan gate
and the database, so the three cannot disagree about what a plan allows.

Imports aura.billing, aura.db, aura.plans and aura.setup_flow.
"""

from __future__ import annotations

from typing import Final

import aiosqlite

from aura.billing.plan_gate import PlanGate, tiers_on
from aura.plans.capture import enabled_capture_channels
from aura.plans.limits import Capability
from aura.setup_flow import Feature, SetupPlanRules

_FEATURE_CAPABILITIES: Final = {
    Feature.EXTRACTION: Capability.CAPTURE,
    Feature.DIGEST: Capability.DIGEST,
    Feature.ONBOARDING: Capability.ONBOARDING,
    Feature.PROACTIVE: Capability.PROACTIVE,
}


async def setup_plan_rules(
    conn: aiosqlite.Connection, gate: PlanGate, *, guild_id: int
) -> SetupPlanRules | None:
    """Return the guild's plan rules for setup changes, or None while plans are off.

    Parameters
    ----------
    conn
        Open database connection.
    gate
        The plan gate.
    guild_id
        The guild being set up.

    Returns
    -------
    SetupPlanRules or None
        None with PLAN_TIERS_ENABLED off -- callers then use the two-plan rule.
        Otherwise the features the plan includes, its capture channel limit and
        the channels capture is on in now. A failing plan decision reads as
        Free (`safe_limits_for`).
    """
    if not tiers_on(gate):
        return None
    limits = gate.safe_limits_for(guild_id)
    return SetupPlanRules(
        allowed_features=frozenset(
            feature
            for feature, capability in _FEATURE_CAPABILITIES.items()
            if limits.includes(capability)
        ),
        capture_channel_limit=limits.capture_channels,
        enabled_capture_channels=frozenset(await enabled_capture_channels(conn, guild_id=guild_id)),
    )
