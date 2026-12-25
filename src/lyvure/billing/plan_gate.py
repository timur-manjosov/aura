"""The runtime answer to "may this guild use Pro features right now?".

Every Pro trigger asks this object, and nothing else, so there is exactly one
place where Free and Pro are told apart -- the same "one seam" shape
Settings.resolve_model gives model selection.

AN IN-MEMORY VIEW OF THE SUBSCRIPTION TABLE, WRITTEN THROUGH, NEVER RE-READ.
The gate is consulted on every message in every proactive- or extraction-enabled
channel, so it must be cheap, and it must not be able to fail. Both follow
from the architecture Phase 4c chose: this process is the only writer of its
database, and the only writer of subscription rows is lyvure.billing.apply, which
updates this view in the same step it commits. The view therefore cannot drift
from the table while the process runs, and a subscription check never touches
the database -- so "the subscription store was unreachable" is not a state a
Pro trigger can observe. The one channel that CAN be unreachable is the one
that brings Stripe's news to this process, and its bounded grace lives in the
rules themselves (lyvure.billing.entitlement), where it is tested to the second.

Versions only move forward in this view: a record replaces the one it holds
only if its version is higher. The database already guarantees writes commit in
version order; this makes the view hold that property even if two applies ever
finished their bookkeeping in the opposite order to their commits.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from lyvure.billing.entitlement import (
    GracePolicy,
    GuildPlan,
    SubscriptionRecord,
    TierInputs,
    decide_plan,
)
from lyvure.config import BillingMode, Settings
from lyvure.db.connection import utc_now

if TYPE_CHECKING:
    # Only for annotations: lyvure.plans.limits imports lyvure.billing.entitlement,
    # so a runtime import here would make the package import itself.
    from lyvure.plans.limits import Capability, PlanLimits, PlanTable

logger = logging.getLogger(__name__)


def grace_policy_from_settings(settings: Settings) -> GracePolicy:
    """Build the grace policy from the two configured periods.

    Parameters
    ----------
    settings
        Loaded configuration; only the two grace periods are read.

    Returns
    -------
    GracePolicy
        The renewal and payment-failure windows, as durations.
    """
    return GracePolicy(
        renewal_grace=timedelta(hours=settings.billing_renewal_grace_hours),
        payment_failure_grace=timedelta(days=settings.billing_payment_grace_days),
    )


@dataclass
class PlanTiers:
    """What the gate needs to decide three plans (Stufe 6a, PLAN_TIERS_ENABLED on).

    Attributes
    ----------
    table
        The three plans' limits.
    complimentary_plus_guild_ids
        Guilds on Pro Plus by the operator's decision.
    trial_ends_at
        Every guild that has had its trial, and when the trial ends. Loaded
        from guild_trials at startup and written through by
        lyvure.plans.trials, the only writer, so it never needs re-reading.
    """

    table: PlanTable
    complimentary_plus_guild_ids: frozenset[int] = frozenset()
    trial_ends_at: dict[int, datetime] = field(default_factory=dict)


class PlanGate:
    """Decides each guild's plan from the subscriptions this process knows about.

    Parameters
    ----------
    enforced
        Whether this gate may ever answer Free. False makes every guild Pro,
        which is what BILLING_MODE=disabled means.
    policy
        The grace periods to decide with.
    complimentary_guild_ids
        Guilds on Pro by the operator's decision rather than a subscription.
    records
        The subscriptions known at construction, typically every stored row.
    clock
        Reads the current time. Injected so the grace boundaries are testable to
        the second.
    tiers
        The three-plan inputs, or None while PLAN_TIERS_ENABLED is off -- then
        every answer is exactly the two-plan one and `limits_for` / `allows`
        must not be asked.
    """

    def __init__(
        self,
        *,
        enforced: bool,
        policy: GracePolicy,
        complimentary_guild_ids: frozenset[int],
        records: Iterable[SubscriptionRecord],
        clock: Callable[[], datetime] = utc_now,
        tiers: PlanTiers | None = None,
    ) -> None:
        self._tiers = tiers
        self._enforced = enforced
        self._policy = policy
        self._complimentary_guild_ids = complimentary_guild_ids
        self._clock = clock
        self._by_subscription: dict[str, SubscriptionRecord] = {}
        self._by_guild: dict[int, dict[str, SubscriptionRecord]] = {}
        for record in records:
            self.record_applied(record)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        records: Iterable[SubscriptionRecord],
        clock: Callable[[], datetime] = utc_now,
        trials: Mapping[int, datetime] | None = None,
    ) -> PlanGate:
        """Build the production gate from settings.

        Parameters
        ----------
        settings
            Loaded configuration: billing mode, grace periods, complimentary
            guilds and, with PLAN_TIERS_ENABLED, the plan limits.
        records
            The subscriptions known at startup.
        clock
            Reads the current time.
        trials
            Every stored trial (guild ID to end), read only with
            PLAN_TIERS_ENABLED on.

        Returns
        -------
        PlanGate
            A gate that enforces exactly when BILLING_MODE is `enforced`, and
            decides three plans exactly when PLAN_TIERS_ENABLED is on.
        """
        tiers: PlanTiers | None = None
        if settings.plan_tiers_enabled:
            from lyvure.plans.limits import plan_table_from_settings

            tiers = PlanTiers(
                table=plan_table_from_settings(settings),
                complimentary_plus_guild_ids=settings.complimentary_plus_guild_ids,
                trial_ends_at=dict(trials or {}),
            )
        return cls(
            enforced=settings.billing_mode is BillingMode.ENFORCED,
            policy=grace_policy_from_settings(settings),
            complimentary_guild_ids=settings.complimentary_guild_ids,
            records=records,
            clock=clock,
            tiers=tiers,
        )

    @classmethod
    def unenforced(cls) -> PlanGate:
        """Build a gate that allows every Pro feature.

        Returns
        -------
        PlanGate
            A gate whose `allows_pro` is unconditionally True -- what
            BILLING_MODE=disabled means, and what the tests of non-billing behaviour
            use so a plan decision can never be what makes them fail.
        """
        return cls(
            enforced=False,
            policy=GracePolicy(renewal_grace=timedelta(0), payment_failure_grace=timedelta(0)),
            complimentary_guild_ids=frozenset(),
            records=(),
        )

    @property
    def enforced(self) -> bool:
        """Report whether this gate can ever answer Free.

        Returns
        -------
        bool
            False when billing is switched off, in which case every guild is Pro.
        """
        return self._enforced

    @property
    def policy(self) -> GracePolicy:
        """Return the grace periods this gate decides with.

        Returns
        -------
        GracePolicy
            The renewal and payment-failure windows.
        """
        return self._policy

    @property
    def complimentary_guild_ids(self) -> frozenset[int]:
        """Return the guilds on Pro by operator decision rather than subscription.

        Returns
        -------
        frozenset[int]
            Guild IDs, possibly empty.
        """
        return self._complimentary_guild_ids

    def record_applied(self, record: SubscriptionRecord) -> bool:
        """Adopt a newly committed subscription record.

        Parameters
        ----------
        record
            The record just committed to the database.

        Returns
        -------
        bool
            Whether the view changed. False for a record whose version is not newer
            than the one already held, so the view can only ever move forward.

        Notes
        -----
        A record that moved to a different guild is removed from its previous
        guild's index in the same step, so one subscription is never counted for two
        guilds.
        """
        existing = self._by_subscription.get(record.subscription_id)
        if existing is not None and existing.version >= record.version:
            return False
        if existing is not None and existing.guild_id != record.guild_id:
            previous_guild = self._by_guild.get(existing.guild_id, {})
            previous_guild.pop(record.subscription_id, None)
            if not previous_guild:
                self._by_guild.pop(existing.guild_id, None)
        self._by_subscription[record.subscription_id] = record
        self._by_guild.setdefault(record.guild_id, {})[record.subscription_id] = record
        return True

    def records_for(self, guild_id: int) -> tuple[SubscriptionRecord, ...]:
        """Return every known subscription for one guild.

        Parameters
        ----------
        guild_id
            Guild to look up.

        Returns
        -------
        tuple[SubscriptionRecord, ...]
            Newest period first, ties broken by subscription ID so the order is
            fully determined by the data. Empty for a guild with no subscription.
        """
        records = self._by_guild.get(guild_id, {}).values()
        return tuple(
            sorted(
                records,
                key=lambda record: (record.current_period_end, record.subscription_id),
                reverse=True,
            )
        )

    def plan_for(self, guild_id: int) -> GuildPlan:
        """Return the guild's plan at this instant, with its full standing.

        Parameters
        ----------
        guild_id
            Guild to decide for.

        Returns
        -------
        GuildPlan
            The plan and the standing behind it, including the basis -- subscription,
            complimentary, or unenforced -- so a display surface can explain itself.
        """
        tier_inputs: TierInputs | None = None
        if self._tiers is not None:
            tier_inputs = TierInputs(
                complimentary_plus=guild_id in self._tiers.complimentary_plus_guild_ids,
                trial_ends_at=self._tiers.trial_ends_at.get(guild_id),
            )
        return decide_plan(
            guild_id=guild_id,
            records=self._by_guild.get(guild_id, {}).values(),
            now=self._clock(),
            policy=self._policy,
            enforced=self._enforced,
            complimentary=guild_id in self._complimentary_guild_ids,
            tiers=tier_inputs,
        )

    def allows_pro(self, guild_id: int) -> bool:
        """Report whether Pro-only triggers may run for this guild right now.

        Parameters
        ----------
        guild_id
            Guild to check.

        Returns
        -------
        bool
            True whenever the gate is unenforced; otherwise whether the guild's
            current plan is Pro. This is the single question every Pro trigger asks.
        """
        if not self._enforced:
            return True
        return self.plan_for(guild_id).is_pro

    @property
    def tiers_enabled(self) -> bool:
        """Report whether this gate decides three plans (PLAN_TIERS_ENABLED).

        Returns
        -------
        bool
            False while the switch is off: every call site then takes its
            pre-Stufe-6a path.
        """
        return self._tiers is not None

    def _require_tiers(self) -> PlanTiers:
        if self._tiers is None:
            raise RuntimeError("plan limits are only defined while PLAN_TIERS_ENABLED is on")
        return self._tiers

    def free_limits(self) -> PlanLimits:
        """Return the Free plan's limits: the answer whenever a plan cannot be decided.

        Returns
        -------
        PlanLimits
            The smallest limits, the cheaper direction for every failure.

        Raises
        ------
        RuntimeError
            If PLAN_TIERS_ENABLED is off.
        """
        return self._require_tiers().table.free

    def plan_with_limits(self, guild_id: int) -> tuple[GuildPlan, PlanLimits | None]:
        """Resolve the label and capabilities at the same instant.

        Notes
        -----
        A trial can expire between clock reads. Derive both from one decision.
        Legacy installations keep the two-tier rule and no quantity table.
        """
        plan = self.plan_for(guild_id)
        return plan, self._tiers.table.for_tier(plan.tier) if self._tiers is not None else None

    def limits_for(self, guild_id: int) -> PlanLimits:
        """Return the limits of the guild's plan at this instant.

        Parameters
        ----------
        guild_id
            Guild to decide for.

        Returns
        -------
        PlanLimits
            Free, Pro or Pro Plus; a trial reads as Pro. With BILLING_MODE
            disabled every guild is Pro, so the Pro limits apply.

        Raises
        ------
        RuntimeError
            If PLAN_TIERS_ENABLED is off.

        Notes
        -----
        Never fails on its own inputs. A caller that must keep working whatever
        happens uses `safe_limits_for`.
        """
        tiers = self._require_tiers()
        return tiers.table.for_tier(self.plan_for(guild_id).tier)

    def safe_limits_for(self, guild_id: int) -> PlanLimits:
        """Return `limits_for`, or the Free limits if deciding the plan failed.

        Parameters
        ----------
        guild_id
            Guild to decide for.

        Returns
        -------
        PlanLimits
            The guild's limits, or Free's on any exception (logged, without
            content).

        Raises
        ------
        RuntimeError
            If PLAN_TIERS_ENABLED is off.
        """
        tiers = self._require_tiers()
        try:
            return tiers.table.for_tier(self.plan_for(guild_id).tier)
        except Exception:
            logger.exception("The plan gate failed for a guild; using the Free limits")
            return tiers.table.free

    def allows(self, guild_id: int, capability: Capability) -> bool:
        """Report whether the guild's plan includes a feature right now.

        Parameters
        ----------
        guild_id
            Guild to check.
        capability
            The feature.

        Returns
        -------
        bool
            Whether the plan's limits include it. A failing decision answers
            with the Free plan's capabilities.

        Raises
        ------
        RuntimeError
            If PLAN_TIERS_ENABLED is off.
        """
        return self.safe_limits_for(guild_id).includes(capability)

    def trial_ends_at(self, guild_id: int) -> datetime | None:
        """Return when the guild's trial ends, or None if it never had one.

        Parameters
        ----------
        guild_id
            Guild to look up.

        Returns
        -------
        datetime or None
            The stored end; None also while PLAN_TIERS_ENABLED is off.
        """
        if self._tiers is None:
            return None
        return self._tiers.trial_ends_at.get(guild_id)

    def record_trial(self, guild_id: int, ends_at: datetime) -> None:
        """Adopt a trial just committed to guild_trials.

        Parameters
        ----------
        guild_id
            The guild.
        ends_at
            When its trial ends. Timezone-aware.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If PLAN_TIERS_ENABLED is off.
        ValueError
            If `ends_at` is naive.

        Notes
        -----
        Called only by lyvure.plans.trials after its INSERT committed, the same
        write-through as `record_applied`. A trial already held is never
        replaced: one trial per guild ID.
        """
        tiers = self._require_tiers()
        if ends_at.tzinfo is None:
            raise ValueError("ends_at must be timezone-aware")
        tiers.trial_ends_at.setdefault(guild_id, ends_at)


def tiers_on(gate: PlanGate | None) -> bool:
    """Report whether a gate decides three plans, treating anything doubtful as off.

    Parameters
    ----------
    gate
        The running plan gate, or None before it is built.

    Returns
    -------
    bool
        True only when `gate.tiers_enabled` is exactly True.

    Notes
    -----
    Every Stufe 6a call site asks through here rather than reading the
    property directly, so that only a real yes switches a path over: a
    missing gate, or a stand-in object whose attribute is merely truthy,
    keeps the pre-Stufe-6a path that PLAN_TIERS_ENABLED=false promises.
    """
    return gate is not None and gate.tiers_enabled is True


def gate_permits(gate: PlanGate, guild_id: int, capability: Capability) -> bool:
    """Report whether a feature may run for a guild, under either plan model.

    Parameters
    ----------
    gate
        The running plan gate.
    guild_id
        Guild to check.
    capability
        The feature.

    Returns
    -------
    bool
        With plans off (see `tiers_on`), exactly `gate.allows_pro`; with them
        on, `gate.allows`.
    """
    if not tiers_on(gate):
        return gate.allows_pro(guild_id)
    return gate.allows(guild_id, capability)
