"""Run 6k delivery, storage, formatting and both private previews locally.

Usage
-----
python scripts/digest_acceptance.py

Notes
-----
Synthetic guilds exercise both storage engines, DST, real plan gates, a
2,000-fact workload and interrupted deliveries. Discord and the web caller
are local stand-ins. The network guard permits loopback fixtures only.
"""

from __future__ import annotations

from _local_acceptance import run_checks

if __name__ == "__main__":
    raise SystemExit(
        run_checks(
            bot=(
                "digest_delivery",
                "knowledge_event_order",
                "digest_preview",
                "digest_presentation",
                "digest_builder",
                "digest_config",
                "digest_state",
                "digest_scheduler",
                "digest_gateway",
                "digest_formatter",
                "digest_command",
                "care_digest",
                "card_looks_wiring",
                "knowledge_api",
                "setup_health",
            ),
            web=("knowledge_routes", "frontend_knowledge", "frontend_setup"),
        )
    )
