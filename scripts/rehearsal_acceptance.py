"""Run the 6p fleet, service failures and contract checks. Offline, synthetic, no USD.

Examples
--------
python scripts/rehearsal_acceptance.py
python scripts/rehearsal_acceptance.py --profile --days 35 --archive-rows 5000
python scripts/rehearsal_acceptance.py --pressure
python scripts/rehearsal_acceptance.py --saturation --archive-rows 5000
python scripts/rehearsal_acceptance.py --inference

Notes
-----
The fixed acceptance includes both databases. Profiling instead runs
each requested engine in a clean process for every consecutive UTC day.
By default saturation covers January 15 through the first day of February,
including the monthly reset. Time and memory are observations, never synchronization conditions.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from typing import Final

from _local_acceptance import ROOT, offline_environment, run_checks

_BOT: Final = (
    "rehearsal",
    "care_rank",
    "care_window",
    "summary_pages",
    "digest_preview",
    "onboarding_counts",
    "onboarding_delivery",
    "link_work",
    "answer_queue_work",
    "successor_work",
    "dashboard_work",
    "export_snapshot",
    "vector_handoff",
    "index_pages",
    "index_coordination",
    "latin_folding",
    "welcome_selection",
    "proactive_contract_variant",
    "ask_hybrid_retrieval",
    "retrieval_hybrid",
    "care_review",
    "pending_command",
    "setup_command",
    "schedule_review",
    "answer_deadlines",
    "answer_freshness",
    "proactive_freshness",
    "capture_admission",
    "capture_window",
    "cross_guild_budget",
    "proactive_gate",
    "daily_volume",
    "plans_cost_brakes",
    "card_units",
    "display_clusters",
    "cards",
    "classic_link_defusing",
    "embeddings",
    "embedding_load",
    "question_detector",
    "fact_worthiness",
    "answer_date_paths",
    "answer_dates",
    "game_night_cases",
    "retrieval_index_cache",
    "ops_service",
    "ops_shutdown",
    "ops_transport",
    "ops_alerts",
    "ops_health",
    "ops_resources",
    "privacy_recovery",
    "privacy_interruptions",
    "privacy_memory",
    "privacy_actions",
    "plan_boundaries",
    "plans_capture_import_trial",
    "billing_journey",
    "billing_gating",
    "setup_journey",
    "setup_health",
    "knowledge_api",
    "internal_api",
    "internal_lifetime",
    "internal_json",
    "setup_api",
    "answer_format_boundaries",
    "proactive_isolation",
    "retrieval_lexical",
)
_WEB: Final = (
    "session_refresh",
    "sessions",
    "plans_web_6b",
    "oauth_flow",
    "setup_routes",
    "billing_routes",
    "billing_sync",
    "session_lifecycle",
    "ops_health",
    "knowledge_routes",
    "upstream_bounds",
    "wire_limits",
    "audit_4c_webhook_and_csrf",
    "stripe_webhook",
    "rate_limit",
    "frontend_api_client",
)
_ENGINES: Final = ("sqlite", "sqlcipher")
_MAX_DAYS: Final = 120
_DEFAULT_DAYS: Final = 15
_SATURATION_DAYS: Final = 18
_MAX_ARCHIVE: Final = 50_000
_GUARD: Final = """
import sys
sys.path[:0]=['scripts','src','web/backend']
from _local_acceptance import _require_loopback
sys.addaudithook(_require_loopback)
"""
_INFERENCE: Final = (
    _GUARD
    + """
import asyncio, json, logging
from unittest.mock import patch
import lyvure.main as bot
from tests.rehearsal.inference import run
logging.disable(logging.CRITICAL)
with patch.object(bot, 'main', lambda: print(json.dumps(asyncio.run(run())))):
    bot.run_standalone()
"""
)
_PROFILE: Final = (
    _GUARD
    + """
from tests.rehearsal.profile import profile
profile(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),reference_gc=sys.argv[4]=='reference',
        pressure=sys.argv[5]=='pressure',saturate=sys.argv[5]=='saturation',
        spread=sys.argv[6]=='spread')
"""
)


def main() -> int:
    """Run only isolated children and propagate the first nonzero status."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--pressure",
        action="store_true",
        help="Measure gateway, joins, cold capture, budgets and daily limits.",
    )
    mode.add_argument(
        "--saturation",
        action="store_true",
        help="Reach daily and monthly limits while all other flows remain active.",
    )
    mode.add_argument(
        "--profile",
        action="store_true",
        help="Measure the continuous workload instead of running the fixed acceptance.",
    )
    mode.add_argument(
        "--inference",
        action="store_true",
        help="Compare both classifiers with scalar cosine and profile cached inference under load.",
    )
    parser.add_argument("--days", type=int)
    parser.add_argument("--archive-rows", type=int)
    parser.add_argument(
        "--spread",
        action="store_true",
        help="Interleave the same archive across all twenty guilds.",
    )
    parser.add_argument("--engine", choices=(*_ENGINES, "both"), default="both")
    parser.add_argument(
        "--reference-gc",
        action="store_true",
        help="Compare the same workload with ordinary Python collection.",
    )
    args = parser.parse_args()
    if args.inference:
        if len(sys.argv) > 2:
            parser.error("--inference runs independently of database options")
        with tempfile.TemporaryDirectory(prefix="lyvure-inference-") as directory:
            env = offline_environment()
            env["TMPDIR"] = directory
            return subprocess.run(
                [sys.executable, "-c", _INFERENCE], cwd=ROOT, env=env, check=False
            ).returncode
    if args.spread and not (args.saturation or args.profile):
        parser.error("--spread requires --saturation or --profile")
    if args.pressure and (args.days is not None or args.archive_rows is not None):
        parser.error("Use --profile to choose a timeline or archive")
    if not args.profile and not args.pressure and not args.saturation:
        if len(sys.argv) > 1:
            parser.error(
                "Use --profile, --pressure, --saturation or --inference to select a measurement workload"
            )
        return run_checks(bot=_BOT, web=_WEB)
    if args.days is None:
        args.days = _SATURATION_DAYS if args.saturation else _DEFAULT_DAYS
    if args.archive_rows is None:
        args.archive_rows = 2000
    if not 1 <= args.days <= _MAX_DAYS or not 0 <= args.archive_rows <= _MAX_ARCHIVE:
        parser.error(f"Choose 1 to {_MAX_DAYS} days and 0 to {_MAX_ARCHIVE} archive rows")
    env = offline_environment()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(name, "1")
    engines = _ENGINES if args.engine == "both" else (args.engine,)
    for engine in engines:
        with tempfile.TemporaryDirectory(prefix="lyvure-profile-") as directory:
            env["TMPDIR"] = directory
            phase = "pressure" if args.pressure else "saturation" if args.saturation else "timeline"
            command = [
                sys.executable,
                "-c",
                _PROFILE,
                engine,
                str(args.days),
                str(args.archive_rows),
                "reference" if args.reference_gc else "standalone",
                phase,
                "spread" if args.spread else "single",
            ]
            code = subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
            if code:
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
