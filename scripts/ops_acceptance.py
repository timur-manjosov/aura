"""Exercise recovery and process boundaries with local fakes and both database drivers.

Run with the development dependencies and cached embedding model. Every
service is a test double. No production settings, keys or files are required.
"""

from __future__ import annotations

from _local_acceptance import run_checks

if __name__ == "__main__":
    raise SystemExit(
        run_checks(
            bot=(
                "capture_window",
                "ops_backup",
                "ops_bootstrap",
                "ops_service",
                "ops_shutdown",
                "fact_lifecycle",
                "ops_health",
                "ops_alerts",
                "ops_resources",
                "ops_transport",
                "privacy_interruptions",
                "privacy_recovery",
                "database_encryption",
                "p6c_migration",
                "cross_guild_budget",
                "plans_cost_brakes",
                "checkout_state",
                "proactive_intake",
                "vector_cache",
                "cooldown_stamps",
                "backfill_history",
                "digest_delivery",
                "onboarding_delivery",
            ),
            web=(
                "ops_health",
                "ops_startup",
                "ops_lifetime",
                "frontend_events",
                "upstream_bounds",
                "billing_sync",
                "billing_routes",
                "stripe_webhook",
                "rate_limit",
                "session_lifecycle",
                "bot_guilds_cache",
                "user_guilds_cache",
                "setup_routes",
            ),
        )
    )
