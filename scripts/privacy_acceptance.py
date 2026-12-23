"""6o acceptance with private local files, generated keys and offline doubles.

Run with `python scripts/privacy_acceptance.py` from the repository root.
Use both storage drivers and the cached local embedder. No remote model,
operator file or gateway is used.
"""

from __future__ import annotations

from _local_acceptance import run_checks

if __name__ == "__main__":
    raise SystemExit(
        run_checks(
            bot=(
                "capture_window",
                "fact_lifecycle",
                "privacy_actions",
                "privacy_capture",
                "privacy_interruptions",
                "privacy_lifecycle",
                "privacy_logs",
                "privacy_memory",
                "privacy_origins",
                "privacy_recovery",
                "privacy_staging",
                "privacy_storage",
                "deletion_ledger",
                "data_deletion",
                "care_deletion_and_migration",
                "database_encryption",
                "p7a_answer_paths",
                "p7a_commands",
                "p7a_surface",
                "operator_privacy_command",
                "pending_command",
                "pending_facts",
                "vector_cache",
                "knowledge_api",
                "internal_api",
            ),
            web=(
                "privacy_output",
                "ops_lifetime",
                "session_lifecycle",
                "access_log",
                "knowledge_routes",
                "frontend_knowledge",
                "web_secret_typing",
            ),
        )
    )
