"""The plan's rules for switching features on, in the shape lyvure.setup_flow checks.

/lyvure-config, the setup assistant and the web's setup routes all decide with
lyvure.setup_flow.plan_refusal; this module builds its input from the plan gate
and the database, so the three cannot disagree about what a plan allows.

Imports lyvure.billing, lyvure.db, lyvure.plans and lyvure.setup_flow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import aiosqlite

from lyvure.billing.entitlement import GuildPlan
from lyvure.billing.plan_gate import PlanGate, tiers_on
from lyvure.plans.capture import enabled_capture_channels
from lyvure.plans.limits import Capability, PlanLimits
from lyvure.setup_flow import Feature, SetupPlanRules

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
    enabled = frozenset(await enabled_capture_channels(conn, guild_id=guild_id))
    return _rules(gate.safe_limits_for(guild_id), enabled)


@dataclass(frozen=True)
class SetupPlan:
    """Keep the plan label, rules and limits together across a trial boundary."""

    plan: GuildPlan
    rules: SetupPlanRules
    limits: PlanLimits | None


def plan_for_setup(gate: PlanGate, *, guild_id: int, enabled: frozenset[int]) -> SetupPlan:
    """Project a single plan decision onto a loaded setup.

    Notes
    -----
    Both setup clients already read the channel set. Reuse it for preview
    and apply so a second database read cannot mix two revisions.
    """
    plan, limits = gate.plan_with_limits(guild_id)
    if limits is None:
        allowed = frozenset(Feature) if plan.is_pro else frozenset()
        return SetupPlan(plan, SetupPlanRules(allowed, None, enabled), None)
    return SetupPlan(plan, _rules(limits, enabled), limits)


def _rules(limits: PlanLimits, enabled: frozenset[int]) -> SetupPlanRules:
    """Map the four settings to the capabilities used at runtime."""
    return SetupPlanRules(
        allowed_features=frozenset(
            feature
            for feature, capability in _FEATURE_CAPABILITIES.items()
            if limits.includes(capability)
        ),
        capture_channel_limit=limits.capture_channels,
        enabled_capture_channels=enabled,
    )
