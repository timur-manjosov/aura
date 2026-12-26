"""Run 6i locally with synthetic purchases, clock transitions and real storage.

Usage
-----
python scripts/billing_acceptance.py

Notes
-----
Journey tests cross the browser API, provider stand-in and bot writer.
Boundary tests contend on independent connections, both plain and encrypted.
No provider credentials or test-mode accounts are needed.
"""

from __future__ import annotations

from _local_acceptance import run_checks

if __name__ == "__main__":
    raise SystemExit(
        run_checks(
            bot=(
                "billing_journey",
                "plan_boundaries",
                "plan_notices",
                "checkout_state",
                "billing_contract",
                "stripe_sandbox_harness",
                "billing_config",
                "billing_entitlement",
                "billing_gating",
                "audit_4c_whole_path",
                "payment_grace_ordering",
                "subscriptions_db",
                "internal_api",
                "plan_gate",
                "plans_settings_and_gate",
                "plans_monthly_quota",
                "plans_ask_wiring",
                "plans_proactive_wiring",
                "plans_capture_import_trial",
                "plans_switch_off",
                "plans_stripe_6b",
                "plans_cost_brakes",
                "plans_plan_and_setup",
                "ask_cost_bounds",
                "cross_guild_budget",
                "extraction_queue",
                "extraction_pipeline",
                "backfill_worker",
                "facts_commands",
                "link_command",
                "pending_command",
                "p7a_commands",
                "digest_scheduler",
                "onboarding_listener",
            ),
            web=(
                "billing_routes",
                "billing_sync",
                "plans_web_6b",
                "prices_6b_units",
                "stripe_api",
                "stripe_sandbox_findings",
                "web_config",
                "stripe_webhook",
                "audit_4c_webhook_and_csrf",
                "frontend_plan",
            ),
        )
    )
