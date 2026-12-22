"""Trace 6j from a simulated invite through both setup surfaces to two answers.

Usage
-----
python scripts/setup_acceptance.py

Notes
-----
The web journeys cross the real HTTP boundary to the local bot writer.
Command journeys exercise the welcome button, manual fact entry and both
answer triggers. Node checks the actual browser codecs and edit logic.
Run scripts/benchmark_setup.py separately for timing on an idle machine.
"""

from __future__ import annotations

from _local_acceptance import run_checks

if __name__ == "__main__":
    raise SystemExit(
        run_checks(
            bot=(
                "setup_journey",
                "setup_health",
                "setup_consistency",
                "setup_contract",
                "setup_command",
                "setup_api",
                "setup_flow",
                "help_command",
                "welcome",
                "config_command",
                "proactive_commands",
                "plans_plan_and_setup",
                "web_setup_changes_parity",
            ),
            web=("setup_routes", "setup_units", "frontend_setup"),
        )
    )
