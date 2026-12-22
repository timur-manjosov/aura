"""Exercise the 6l welcome and private-copy journeys offline.

Usage
-----
python scripts/onboarding_acceptance.py

Notes
-----
Synthetic channel and DM adapters cover a 100-member burst, permissions,
UTC rollover, replays, plan gates, outages, nine locales and both storage
engines. Only local test transports are available to the child process.
"""

from __future__ import annotations

from _local_acceptance import run_checks

if __name__ == "__main__":
    raise SystemExit(
        run_checks(
            bot=(
                "onboarding_delivery",
                "onboarding_counts",
                "p7a_surface",
                "onboarding_builder",
                "onboarding_formatter",
                "onboarding_gateway",
                "onboarding_state",
                "onboarding_config",
                "onboarding_listener",
                "onboarding_command",
                "setup_health",
                "help_command",
                "card_looks_wiring",
                "data_deletion",
                "answer_format_boundaries",
            ),
            web=("frontend_setup",),
        )
    )
