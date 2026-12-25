"""Operator commands for the database file: verify, encrypt, decrypt, back up, rotate the key.

Run inside the bot's container, where the key is in the environment:

    docker compose exec lyvure python -m lyvure.db.maintenance verify data/lyvure.db
    docker compose run --rm --no-deps --entrypoint python lyvure \\
        -m lyvure.db.maintenance encrypt data/lyvure.db data/lyvure.encrypted.db

Stop all writers for conversion, rotation and restore. Inspection and
encrypted online backup are safe during writes. Only verification can
run without a key. Reports show integrity and known table counts or a
verified journal head. Failures exit nonzero. The key is read
from `DATABASE_ENCRYPTION_KEY` (and the new key for `rekey` from
`DATABASE_ENCRYPTION_NEW_KEY`), never from the command line, so it does not
land in a shell history or a process list.

Paired commands run the same schema and deletion checks as bot startup.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from lyvure.db.encryption import (
    DATABASE_KEY_ENV,
    NEW_DATABASE_KEY_ENV,
    DatabaseOpenError,
    DatabaseReport,
    backup_database,
    export_encrypted,
    export_plaintext,
    inspect_database,
    rekey_database,
    validate_database_key,
)


def _key_from_env(name: str, *, required: bool) -> str | None:
    """Return the validated key in an environment variable, or None when unset and optional."""
    if os.environ.get("DB_ENCRYPTION_KEY", "").strip():
        raise DatabaseOpenError("Use DATABASE_ENCRYPTION_KEY.")
    raw = os.environ.get(name, "").strip()
    if not raw:
        if required:
            raise DatabaseOpenError(f"{name} is not set.")
        return None
    try:
        return validate_database_key(raw)
    except ValueError as exc:
        raise DatabaseOpenError(str(exc).replace(DATABASE_KEY_ENV, name)) from exc


def format_report(label: str, report: DatabaseReport) -> str:
    """Render a report as the lines this tool prints.

    Parameters
    ----------
    label
        What the report is about, e.g. "backup".
    report
        The checks and counts.

    Returns
    -------
    str
        One summary line plus one line per table: counts only.
    """
    lines = [
        f"{label}: integrity={report.integrity} cipher={report.cipher_integrity} "
        f"schema={report.schema_hash} tables={len(report.table_counts)} "
        f"rows={sum(report.table_counts.values())}"
    ]
    # Database-provided object names can contain arbitrary strings.
    schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    known = set(re.findall(r"^CREATE TABLE IF NOT EXISTS (\w+)", schema, re.MULTILINE))
    known.update({"deletions", "journal_head"})
    lines.extend(
        f"  {table}\t{count}" for table, count in report.table_counts.items() if table in known
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m lyvure.db.maintenance")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="check a file with the configured key (or none)")
    verify.add_argument("path")
    encrypt = commands.add_parser("encrypt", help="write an encrypted copy of a plaintext file")
    encrypt.add_argument("source")
    encrypt.add_argument("target")
    decrypt = commands.add_parser("decrypt", help="write a plaintext copy of an encrypted file")
    decrypt.add_argument("source")
    decrypt.add_argument("target")
    backup = commands.add_parser("backup", help="encrypted online backup with the same key")
    backup.add_argument("source")
    backup.add_argument("target")
    rekey = commands.add_parser("rekey", help="re-encrypt a file under DATABASE_ENCRYPTION_NEW_KEY")
    rekey.add_argument("path")
    bootstrap = commands.add_parser("bootstrap", help="initialize a new encrypted installation")
    bootstrap.add_argument("target", type=Path)
    ledger = commands.add_parser(
        "verify-ledger", help="verify the current independent deletion log"
    )
    ledger.add_argument("ledger", type=Path)
    for name in ("verify-pair", "backup-pair", "restore-pair"):
        pair = commands.add_parser(name, help=f"{name} with the current ledger")
        pair.add_argument("source", type=Path)
        pair.add_argument("ledger", type=Path)
        if name != "verify-pair":
            pair.add_argument("target", type=Path)
        if name == "restore-pair":
            pair.add_argument("--expect-head", required=True)
    return parser


def run(argv: Sequence[str]) -> int:
    """Run one maintenance command and print its report.

    Parameters
    ----------
    argv
        The arguments after the program name.

    Returns
    -------
    int
        0 on success, 1 on any refusal or failure (the reason is printed to
        stderr, without content or key).
    """
    args = _build_parser().parse_args(list(argv))
    try:
        if args.command == "verify":
            key = _key_from_env(DATABASE_KEY_ENV, required=False)
            print(format_report("verify", inspect_database(args.path, key)))
        elif args.command == "encrypt":
            key = _key_from_env(DATABASE_KEY_ENV, required=True)
            assert key is not None
            print(format_report("source", inspect_database(args.source, None)))
            print(format_report("encrypted copy", export_encrypted(args.source, args.target, key)))
        elif args.command == "decrypt":
            key = _key_from_env(DATABASE_KEY_ENV, required=True)
            assert key is not None
            print(format_report("plaintext copy", export_plaintext(args.source, args.target, key)))
        elif args.command == "backup":
            key = _key_from_env(DATABASE_KEY_ENV, required=True)
            print(format_report("backup", backup_database(args.source, args.target, key)))
        elif args.command == "rekey":
            old_key = _key_from_env(DATABASE_KEY_ENV, required=True)
            new_key = _key_from_env(NEW_DATABASE_KEY_ENV, required=True)
            assert old_key is not None and new_key is not None
            print(format_report("rekeyed", rekey_database(args.path, old_key, new_key)))
        else:
            from lyvure.db import recovery

            key = _key_from_env(DATABASE_KEY_ENV, required=True)
            assert key is not None
            if args.command == "bootstrap":
                head = recovery.bootstrap(args.target, key)
            elif args.command == "verify-ledger":
                head = recovery.verify_ledger(args.ledger, key)
            elif args.command == "verify-pair":
                head = recovery.verify_pair(args.source, args.ledger, key)
            elif args.command == "backup-pair":
                head = recovery.backup_pair(args.source, args.ledger, args.target, key)
            else:
                head = recovery.restore_pair(
                    args.source, args.ledger, args.target, key, expected=args.expect_head
                )
            print(f"{args.command} ok sequence={head.sequence} head={head.fingerprint}")
    except Exception as exc:
        # Keep database messages, command arguments and storage paths out of job logs.
        print(
            f"refused: {args.command} failed ({type(exc).__name__}). Check storage, file pair and key configuration.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through run()
    sys.exit(run(sys.argv[1:]))
