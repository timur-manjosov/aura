"""What each plan allows: the capabilities and the frozen limits built from settings.

Every number of the plan table is a setting (PLAN_FREE_*, PLAN_PRO_*,
PLAN_PRO_PLUS_*), validated at startup by lyvure.config; this module only groups
them into one immutable `PlanLimits` per plan, so a call site asks "what may
this guild do" once and reads every answer from the same object.

Which features a plan has is a product decision, not a number, and lives here
as code: Free has capture, the import, supersession hints, onboarding and
/lyvure-ask; Pro and Pro Plus have everything; proactive relief and the digest
need Pro (or the trial, which is Pro). Pro Plus differs from Pro only in its
numbers -- it buys larger limits, never a different model.

Imports lyvure.billing.entitlement (for PlanTier) and lyvure.config only.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from lyvure.billing.entitlement import PlanTier
from lyvure.config import Settings


class Capability(StrEnum):
    """A feature a plan may or may not include."""

    PROACTIVE = "proactive"
    CAPTURE = "capture"
    DIGEST = "digest"
    IMPORT = "import"
    SUPERSESSION_HINTS = "supersession_hints"
    ONBOARDING = "onboarding"


class ImportWindow(StrEnum):
    """Over which period a plan's import allowance is counted."""

    ONCE = "once"
    MONTH = "month"


# Free: the knowledge features, so a server sees Lyvure learn and answer, but
# not the two that post on their own or cost the most per guild.
_FREE_CAPABILITIES: Final = frozenset(
    {
        Capability.CAPTURE,
        Capability.IMPORT,
        Capability.SUPERSESSION_HINTS,
        Capability.ONBOARDING,
    }
)
_EVERY_CAPABILITY: Final = frozenset(Capability)

# The largest value any count limit may take; it is bound into SQL, so it must
# fit the ledgers' own MAX_DAILY_CAP.
MAX_LIMIT: Final = 1_000_000


class PlanLimits(BaseModel):
    """Everything one plan allows, as numbers and capabilities.

    Attributes
    ----------
    tier
        The plan these limits belong to.
    capabilities
        The features the plan includes.
    monthly_answers
        AI answers per guild per UTC calendar month (/lyvure-ask from the slot,
        proactive answers once posted).
    daily_answers
        /lyvure-ask answers per guild per UTC day.
    member_daily_answers
        /lyvure-ask answers per member per guild per UTC day.
    capture_channels
        Channels capture runs in; None for no limit.
    capture_daily_batches
        Distillation batches per guild per UTC day.
    supersession_daily_hints
        Supersession-judge calls per guild per UTC day.
    import_batches
        Import (backfill) batches per `import_window`.
    import_window
        ONCE: over the guild ID's whole life. MONTH: per UTC calendar month.
    full_use_cost_eur
        What this plan costs the operator per month at full use, for the
        monthly cost brake.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    tier: PlanTier
    capabilities: frozenset[Capability]
    monthly_answers: int = Field(ge=0, le=MAX_LIMIT)
    daily_answers: int = Field(ge=0, le=MAX_LIMIT)
    member_daily_answers: int = Field(ge=0, le=MAX_LIMIT)
    capture_channels: int | None = Field(ge=0, le=MAX_LIMIT)
    capture_daily_batches: int = Field(ge=0, le=MAX_LIMIT)
    supersession_daily_hints: int = Field(ge=0, le=MAX_LIMIT)
    import_batches: int = Field(ge=0, le=MAX_LIMIT)
    import_window: ImportWindow
    full_use_cost_eur: float = Field(gt=0.0)

    def includes(self, capability: Capability) -> bool:
        """Report whether this plan includes a feature.

        Parameters
        ----------
        capability
            The feature.

        Returns
        -------
        bool
            Whether it is among `capabilities`.
        """
        return capability in self.capabilities


class PlanTable(BaseModel):
    """The three plans' limits, built once from settings.

    Attributes
    ----------
    free, pro, pro_plus
        One `PlanLimits` each.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    free: PlanLimits
    pro: PlanLimits
    pro_plus: PlanLimits

    def for_tier(self, tier: PlanTier) -> PlanLimits:
        """Return the limits of one plan.

        Parameters
        ----------
        tier
            The plan.

        Returns
        -------
        PlanLimits
            That plan's limits.
        """
        if tier is PlanTier.PRO_PLUS:
            return self.pro_plus
        if tier is PlanTier.PRO:
            return self.pro
        return self.free


def plan_table_from_settings(settings: Settings) -> PlanTable:
    """Build the three plans' limits from the PLAN_* settings.

    Parameters
    ----------
    settings
        Loaded configuration.

    Returns
    -------
    PlanTable
        Immutable; validated again here, so a value pydantic's settings parsing
        let through (it cannot, with the bounds on each field) would still stop
        the bot at startup rather than reach a ledger.
    """
    return PlanTable(
        free=PlanLimits(
            tier=PlanTier.FREE,
            capabilities=_FREE_CAPABILITIES,
            monthly_answers=settings.plan_free_monthly_answers,
            daily_answers=settings.plan_free_daily_answers,
            member_daily_answers=settings.plan_free_member_daily_answers,
            capture_channels=settings.plan_free_capture_channels,
            capture_daily_batches=settings.plan_free_capture_daily_batches,
            supersession_daily_hints=settings.plan_free_supersession_daily_hints,
            import_batches=settings.plan_free_import_batches_once,
            import_window=ImportWindow.ONCE,
            full_use_cost_eur=settings.plan_free_full_use_cost_eur,
        ),
        pro=PlanLimits(
            tier=PlanTier.PRO,
            capabilities=_EVERY_CAPABILITY,
            monthly_answers=settings.plan_pro_monthly_answers,
            daily_answers=settings.plan_pro_daily_answers,
            member_daily_answers=settings.plan_pro_member_daily_answers,
            capture_channels=settings.plan_pro_capture_channels,
            capture_daily_batches=settings.plan_pro_capture_daily_batches,
            supersession_daily_hints=settings.plan_pro_supersession_daily_hints,
            import_batches=settings.plan_pro_import_monthly_batches,
            import_window=ImportWindow.MONTH,
            full_use_cost_eur=settings.plan_pro_full_use_cost_eur,
        ),
        pro_plus=PlanLimits(
            tier=PlanTier.PRO_PLUS,
            capabilities=_EVERY_CAPABILITY,
            monthly_answers=settings.plan_pro_plus_monthly_answers,
            daily_answers=settings.plan_pro_plus_daily_answers,
            member_daily_answers=settings.plan_pro_plus_member_daily_answers,
            capture_channels=settings.plan_pro_plus_capture_channels,
            capture_daily_batches=settings.plan_pro_plus_capture_daily_batches,
            supersession_daily_hints=settings.plan_pro_plus_supersession_daily_hints,
            import_batches=settings.plan_pro_plus_import_monthly_batches,
            import_window=ImportWindow.MONTH,
            full_use_cost_eur=settings.plan_pro_plus_full_use_cost_eur,
        ),
    )
