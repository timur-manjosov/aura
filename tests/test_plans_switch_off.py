"""Stufe 6a with PLAN_TIERS_ENABLED off: everything is what it was before.

The whole existing suite runs with the switch off and pins the old messages
and rows; these tests pin the few places where Stufe 6a code is reached even
with the switch off, and show that each one takes the old path.
"""

from __future__ import annotations

from lyvure.billing import PlanGate
from lyvure.billing.plan_gate import tiers_on
from lyvure.config import BillingMode, Settings
from lyvure.db.ask_state import _ACQUIRE_ASK_SLOT_SQL, _ACQUIRE_ASK_SLOT_WITH_MONTH_SQL
from lyvure.privacy.sweeper import retention_policy


def _off(**overrides: object) -> Settings:
    return Settings(_env_file=None, discord_token="t", **overrides)  # type: ignore[arg-type]


def test_the_gate_has_no_tiers() -> None:
    gate = PlanGate.from_settings(
        _off(billing_mode=BillingMode.ENFORCED, internal_api_secret="s" * 40), records=[]
    )
    assert not tiers_on(gate)


def test_retention_does_not_touch_the_queue() -> None:
    assert retention_policy(_off()).held_queue_days is None


def test_the_ask_statement_is_the_old_one_plus_a_clause() -> None:
    assert _ACQUIRE_ASK_SLOT_WITH_MONTH_SQL.startswith(_ACQUIRE_ASK_SLOT_SQL.rstrip())
