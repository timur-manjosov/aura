"""Stufe 6a: the plan settings, the three-plan decision and the gate's new questions.

Covers Part 1's foundations: the defaults equal the agreed table, invalid
values are refused at start, Pro Plus comes only from the operator's list,
the trial is a basis of its own, the web contract still sees only free/pro,
and every new gate question fails toward Free -- never toward Pro.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from lyvure.billing import GuildPlan, PlanBasis, PlanGate, PlanTier, decide_plan
from lyvure.billing.entitlement import TierInputs, contract_basis, contract_tier
from lyvure.billing.plan_gate import gate_permits, grace_policy_from_settings, tiers_on
from lyvure.config import BillingMode, Settings
from lyvure.plans.limits import Capability, ImportWindow, plan_table_from_settings

GUILD = 100000000000000001
OTHER = 200000000000000002
NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "discord_token": "t",
        "billing_mode": BillingMode.ENFORCED,
        "internal_api_secret": "s" * 40,
        "plan_tiers_enabled": True,
    }
    values.update(overrides)
    return Settings(**values)


def _gate(settings: Settings | None = None, **kwargs: Any) -> PlanGate:
    return PlanGate.from_settings(settings or _settings(), records=[], clock=lambda: NOW, **kwargs)


class TestTheDefaultsAreTheAgreedTable:
    def test_the_switch_is_off_by_default(self) -> None:
        settings = Settings(_env_file=None, discord_token="t")  # type: ignore[call-arg]
        assert settings.plan_tiers_enabled is False
        assert settings.billing_mode is BillingMode.DISABLED

    def test_free(self) -> None:
        free = plan_table_from_settings(_settings()).free
        assert free.tier is PlanTier.FREE
        assert (free.monthly_answers, free.daily_answers, free.member_daily_answers) == (100, 10, 5)
        assert free.capture_channels == 2
        assert free.capture_daily_batches * 20 == 100
        assert free.supersession_daily_hints == 2
        assert (free.import_batches, free.import_window) == (25, ImportWindow.ONCE)
        assert free.import_batches * 20 == 500
        assert free.capabilities == frozenset(
            {
                Capability.CAPTURE,
                Capability.IMPORT,
                Capability.SUPERSESSION_HINTS,
                Capability.ONBOARDING,
            }
        )

    def test_pro(self) -> None:
        pro = plan_table_from_settings(_settings()).pro
        assert (pro.monthly_answers, pro.daily_answers, pro.member_daily_answers) == (750, 100, 20)
        assert pro.capture_channels is None
        assert pro.capture_daily_batches * 20 == 240
        assert pro.supersession_daily_hints == 3
        assert (pro.import_batches * 20, pro.import_window) == (2000, ImportWindow.MONTH)
        assert pro.capabilities == frozenset(Capability)

    def test_pro_plus_sells_only_bigger_limits(self) -> None:
        table = plan_table_from_settings(_settings())
        plus = table.pro_plus
        assert (plus.monthly_answers, plus.daily_answers, plus.member_daily_answers) == (
            2500,
            300,
            30,
        )
        assert plus.capture_daily_batches * 20 == 700
        assert plus.supersession_daily_hints == 8
        assert plus.import_batches * 20 == 4000
        assert plus.capabilities == table.pro.capabilities

    def test_the_other_defaults(self) -> None:
        settings = _settings()
        assert settings.plan_trial_days == 14
        assert settings.plan_message_prompt_chars == 1000
        assert settings.plan_held_queue_days == 7
        assert settings.plan_free_review_pause_days == 14
        assert settings.free_global_daily_budget_usd == 3.0
        assert settings.plan_cost_brake_factor == 2.0
        assert (
            settings.plan_free_full_use_cost_eur * settings.plan_cost_brake_factor,
            settings.plan_pro_full_use_cost_eur * settings.plan_cost_brake_factor,
            settings.plan_pro_plus_full_use_cost_eur * settings.plan_cost_brake_factor,
        ) == (0.80, 3.42, 10.60)

    def test_the_limits_are_frozen(self) -> None:
        free = plan_table_from_settings(_settings()).free
        with pytest.raises(Exception):  # noqa: B017 -- pydantic's frozen error type
            free.monthly_answers = 10**6  # type: ignore[misc]


class TestInvalidValuesAreRefusedAtStart:
    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("plan_free_monthly_answers", -1),
            ("plan_pro_daily_answers", 10**7),
            ("plan_pro_plus_member_daily_answers", -5),
            ("plan_free_capture_channels", -1),
            ("plan_free_capture_daily_batches", 10**9),
            ("plan_trial_days", 0),
            ("plan_trial_days", 91),
            ("plan_message_prompt_chars", 99),
            ("plan_message_prompt_chars", 6001),
            ("plan_held_queue_days", 0),
            ("plan_free_review_pause_days", 0),
            ("plan_cost_brake_factor", 0.5),
            ("plan_free_full_use_cost_eur", 0.0),
            ("plan_typical_cost_ask_eur", -0.01),
            ("free_global_daily_budget_usd", -1.0),
            ("plan_free_monthly_answers", "many"),
        ],
    )
    def test_out_of_range_or_garbage(self, name: str, value: object) -> None:
        with pytest.raises(ValidationError):
            _settings(**{name: value})

    @pytest.mark.parametrize(
        "name",
        [
            "plan_free_full_use_cost_eur",
            "plan_cost_brake_factor",
            "plan_typical_cost_ask_eur",
            "free_global_daily_budget_usd",
        ],
    )
    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    def test_nan_and_infinity(self, name: str, value: float) -> None:
        with pytest.raises(ValidationError):
            _settings(**{name: value})

    def test_a_blank_channel_limit_means_unlimited(self) -> None:
        assert _settings(plan_free_capture_channels="").plan_free_capture_channels is None

    def test_a_mistyped_switch_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            _settings(plan_tiers_enabled="perhaps")


class TestTheProPlusList:
    def test_spaces_and_empty_entries_are_tolerated(self) -> None:
        settings = _settings(billing_complimentary_plus_guild_ids=f" {GUILD} , ,{OTHER} ")
        assert settings.complimentary_plus_guild_ids == frozenset({GUILD, OTHER})

    @pytest.mark.parametrize("garbage", ["abc", "12x", "-5", "0", "1.5", f"{GUILD};{OTHER}"])
    def test_garbage_is_refused_and_named(self, garbage: str) -> None:
        with pytest.raises(ValidationError, match="BILLING_COMPLIMENTARY_PLUS_GUILD_IDS"):
            _settings(billing_complimentary_plus_guild_ids=garbage)

    def test_the_pro_list_still_names_itself(self) -> None:
        with pytest.raises(ValidationError, match="BILLING_COMPLIMENTARY_GUILD_IDS"):
            _settings(billing_complimentary_guild_ids="nope")


def _decide(**kwargs: Any) -> GuildPlan:
    values: dict[str, Any] = {
        "guild_id": GUILD,
        "records": [],
        "now": NOW,
        "policy": grace_policy_from_settings(_settings()),
        "enforced": True,
        "complimentary": False,
    }
    values.update(kwargs)
    return decide_plan(**values)


class TestDecidePlan:
    def test_without_tier_inputs_the_answer_is_the_old_one(self) -> None:
        plan = _decide()
        assert (plan.tier, plan.basis) == (PlanTier.FREE, PlanBasis.SUBSCRIPTION)

    def test_disabled_billing_is_pro_whatever_the_lists_say(self) -> None:
        plan = _decide(enforced=False, tiers=TierInputs(complimentary_plus=True))
        assert (plan.tier, plan.basis) == (PlanTier.PRO, PlanBasis.BILLING_NOT_ENFORCED)

    def test_the_plus_list_wins_over_the_pro_list(self) -> None:
        plan = _decide(complimentary=True, tiers=TierInputs(complimentary_plus=True))
        assert (plan.tier, plan.basis) == (PlanTier.PRO_PLUS, PlanBasis.COMPLIMENTARY)
        assert plan.is_pro

    def test_a_running_trial_is_pro_on_its_own_basis(self) -> None:
        plan = _decide(tiers=TierInputs(trial_ends_at=NOW + timedelta(seconds=1)))
        assert (plan.tier, plan.basis) == (PlanTier.PRO, PlanBasis.TRIAL)

    def test_a_trial_ends_on_the_second(self) -> None:
        plan = _decide(tiers=TierInputs(trial_ends_at=NOW))
        assert (plan.tier, plan.basis) == (PlanTier.FREE, PlanBasis.SUBSCRIPTION)

    def test_the_web_contract_never_sees_a_third_tier_or_the_trial(self) -> None:
        assert contract_tier(PlanTier.PRO_PLUS) == "pro"
        assert contract_tier(PlanTier.PRO) == "pro"
        assert contract_tier(PlanTier.FREE) == "free"
        assert contract_basis(PlanBasis.TRIAL) == "subscription"
        for basis in (
            PlanBasis.BILLING_NOT_ENFORCED,
            PlanBasis.COMPLIMENTARY,
            PlanBasis.SUBSCRIPTION,
        ):
            assert contract_basis(basis) == basis.value


class TestTheGate:
    def test_off_the_gate_has_no_tiers_and_refuses_the_new_questions(self) -> None:
        gate = _gate(_settings(plan_tiers_enabled=False))
        assert not tiers_on(gate)
        with pytest.raises(RuntimeError):
            gate.limits_for(GUILD)
        with pytest.raises(RuntimeError):
            gate.record_trial(GUILD, NOW)

    def test_free_pro_and_plus_limits(self) -> None:
        settings = _settings(
            billing_complimentary_guild_ids=str(GUILD),
            billing_complimentary_plus_guild_ids=str(OTHER),
        )
        gate = _gate(settings)
        assert gate.limits_for(GUILD).tier is PlanTier.PRO
        assert gate.limits_for(OTHER).tier is PlanTier.PRO_PLUS
        assert gate.limits_for(3).tier is PlanTier.FREE
        assert gate.allows(3, Capability.CAPTURE)
        assert not gate.allows(3, Capability.PROACTIVE)
        assert not gate.allows(3, Capability.DIGEST)
        assert gate.allows(GUILD, Capability.DIGEST)

    def test_disabled_billing_gives_every_server_the_pro_rows(self) -> None:
        gate = _gate(_settings(billing_mode=BillingMode.DISABLED, internal_api_secret=None))
        assert gate.limits_for(GUILD).tier is PlanTier.PRO
        assert gate.allows(GUILD, Capability.PROACTIVE)

    def test_the_plus_list_is_ignored_while_billing_is_disabled(self) -> None:
        gate = _gate(
            _settings(
                billing_mode=BillingMode.DISABLED,
                internal_api_secret=None,
                billing_complimentary_plus_guild_ids=str(GUILD),
            )
        )
        assert gate.limits_for(GUILD).tier is PlanTier.PRO

    def test_a_failing_decision_reads_as_free_never_pro(self) -> None:
        gate = _gate(_settings(billing_complimentary_guild_ids=str(GUILD)))
        gate.plan_for = MagicMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
        assert gate.safe_limits_for(GUILD).tier is PlanTier.FREE

    def test_a_trial_from_storage_is_honoured(self) -> None:
        gate = _gate(trials={GUILD: NOW + timedelta(days=3)})
        assert gate.plan_for(GUILD).basis is PlanBasis.TRIAL
        assert gate.allows(GUILD, Capability.PROACTIVE)

    def test_a_held_trial_is_never_replaced(self) -> None:
        gate = _gate(trials={GUILD: NOW - timedelta(days=1)})
        gate.record_trial(GUILD, NOW + timedelta(days=14))
        assert gate.trial_ends_at(GUILD) == NOW - timedelta(days=1)
        assert gate.plan_for(GUILD).tier is PlanTier.FREE

    def test_a_naive_trial_end_is_refused(self) -> None:
        with pytest.raises(ValueError):
            _gate().record_trial(GUILD, datetime(2027, 1, 1))

    def test_tiers_on_needs_a_real_yes(self) -> None:
        assert not tiers_on(None)
        stand_in = MagicMock(spec=PlanGate)
        assert not tiers_on(stand_in)

    def test_gate_permits_is_allows_pro_while_plans_are_off(self) -> None:
        stand_in = MagicMock(spec=PlanGate)
        stand_in.allows_pro.return_value = False
        assert not gate_permits(stand_in, GUILD, Capability.ONBOARDING)
        stand_in.allows.assert_not_called()

    def test_gate_permits_follows_the_plan_while_plans_are_on(self) -> None:
        gate = _gate()
        assert gate_permits(gate, GUILD, Capability.ONBOARDING)
        assert not gate_permits(gate, GUILD, Capability.DIGEST)
