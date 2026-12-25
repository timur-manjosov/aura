"""Why proactive relief answers or stays silent in a server, from counts only (6c).

Run inside the bot's container, where the key is in the environment (safe
while the bot runs; it only reads):

    docker compose exec lyvure python -m lyvure.db.proactive_diagnosis data/lyvure.db
    docker compose exec lyvure python -m lyvure.db.proactive_diagnosis data/lyvure.db --days 7 --json

or from a checkout with `python scripts/diagnose_proactive.py <database>`.

What it reads: `proactive_intake` (what happened before the gate),
`proactive_signals` (the gate's verdict and, for eligible messages, the grace
period, the paid stage's outcome and the failure kind), `proactive_escalations`
(the daily ledger) and `proactive_channel_config` (how many channels are on).
What it prints: per server, counts, shares and a few score quantiles, then
hints derived from them. Never a message text, a member ID, a channel or
message ID, or the key: no query selects any of those columns.

The key comes only from `DATABASE_ENCRYPTION_KEY`; without it the file is
opened as plaintext. A database from before 6c (no `proactive_intake`, no
outcome columns) is read with what it has.

Imports only lyvure.db.encryption.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from lyvure.db.encryption import (
    DATABASE_KEY_ENV,
    DatabaseOpenError,
    open_sync,
    validate_database_key,
)

DEFAULT_DAYS: Final = 14
MAX_DAYS: Final = 3650

# A share of daily_cap_reached verdicts above this among gate decisions means
# the cap, not the question, decides most outcomes.
_CAP_DOMINANT_SHARE: Final = 0.25
# A share of eligible messages the model declines above this means Stage 1/2
# let mostly non-questions through (see the hint).
_DECLINE_DOMINANT_SHARE: Final = 0.5


@dataclass
class GuildDiagnosis:
    """Everything printed about one server.

    Attributes
    ----------
    guild_id
        The server.
    enabled_channels
        Channels with proactive relief switched on now.
    intake
        Count per pre-gate reason (empty before 6c or with nothing seen).
    verdicts
        Count per gate verdict.
    grace
        Count per grace-period outcome, eligible messages only.
    outcomes
        Count per paid-stage outcome ("not recorded" for rows before 6c).
    failures
        Count per call failure kind; an unusable reply cut off at the output
        ceiling counts as "cut_off" (Stufe 6g).
    retried
        Eligible messages whose answer call ran a second time (Stufe 6g).
    extra_calls
        Answer calls beyond the first, from the escalation ledger.
    posted
        Messages answered.
    escalation_days
        Escalations per UTC day.
    daily_cap
        The cap the latest decision saw, when any row recorded it.
    stage1_quantiles, stage2_quantiles
        Deciles of the Stage 1 and Stage 2 scores (empty with fewer than two).
    hints
        Plain-language readings of the numbers above.
    """

    guild_id: int
    enabled_channels: int = 0
    intake: dict[str, int] = field(default_factory=dict)
    verdicts: dict[str, int] = field(default_factory=dict)
    grace: dict[str, int] = field(default_factory=dict)
    outcomes: dict[str, int] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)
    first_failures: dict[str, int] = field(default_factory=dict)
    retried: int = 0
    extra_calls: int = 0
    posted: int = 0
    escalation_days: dict[str, int] = field(default_factory=dict)
    daily_cap: int | None = None
    stage1_quantiles: list[float] = field(default_factory=list)
    stage2_quantiles: list[float] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)


def _tables(conn: Any) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _columns(conn: Any, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _deciles(values: list[float]) -> list[float]:
    if len(values) < 2:
        return []
    return [round(value, 3) for value in statistics.quantiles(values, n=10)]


def diagnose(
    conn: Any, *, now: datetime, days: int, guild_id: int | None = None
) -> list[GuildDiagnosis]:
    """Return one diagnosis per server with any proactive data in the window.

    Parameters
    ----------
    conn
        An open DB-API connection (sqlite3 or sqlcipher3).
    now
        Timezone-aware end of the window.
    days
        Length of the window in days, 1 to MAX_DAYS.
    guild_id
        Only this server; None for every server.

    Returns
    -------
    list[GuildDiagnosis]
        Sorted by server ID.

    Raises
    ------
    ValueError
        If `now` is naive or `days` is outside 1..MAX_DAYS.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    if not 1 <= days <= MAX_DAYS:
        raise ValueError(f"days must be between 1 and {MAX_DAYS}")
    since = (now - timedelta(days=days)).astimezone(UTC)
    since_iso = since.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
    since_day = since.strftime("%Y-%m-%d")
    tables = _tables(conn)
    guild_filter = "" if guild_id is None else " AND guild_id = ?"
    guild_args: tuple[int, ...] = () if guild_id is None else (guild_id,)
    result: dict[int, GuildDiagnosis] = {}

    def entry(gid: int) -> GuildDiagnosis:
        if gid not in result:
            result[gid] = GuildDiagnosis(guild_id=gid)
        return result[gid]

    if "proactive_intake" in tables:
        for gid, reason, count in conn.execute(
            "SELECT guild_id, reason, SUM(count) FROM proactive_intake "
            f"WHERE day >= ?{guild_filter} GROUP BY guild_id, reason",
            (since_day, *guild_args),
        ):
            entry(gid).intake[reason] = int(count)

    if "proactive_signals" in tables:
        columns = _columns(conn, "proactive_signals")
        # Each migration is additive. A pre-upgrade snapshot keeps NULLs.
        optional = ", ".join(
            name if name in columns else "NULL"
            for name in (
                "synthesis_outcome",
                "call_failure_kind",
                "call_cut_off",
                "answer_retried",
                "first_failure_kind",
                "delivery_stop",
                "withheld_reason",
            )
        )
        rows = conn.execute(
            "SELECT guild_id, verdict, grace_period_outcome, synthesis_posted, "
            f"stage1_score, stage2_top_score, daily_cap, {optional} "
            f"FROM proactive_signals WHERE created_at >= ?{guild_filter} ORDER BY id",
            (since_iso, *guild_args),
        ).fetchall()
        stage1: dict[int, list[float]] = {}
        stage2: dict[int, list[float]] = {}
        for (
            gid,
            verdict,
            grace,
            posted,
            score1,
            score2,
            cap,
            outcome,
            failure,
            cut,
            retried,
            first,
            stop,
            withheld,
        ) in rows:
            diagnosis = entry(gid)
            diagnosis.verdicts[verdict] = diagnosis.verdicts.get(verdict, 0) + 1
            if score1 is not None:
                stage1.setdefault(gid, []).append(float(score1))
            if score2 is not None:
                stage2.setdefault(gid, []).append(float(score2))
            if cap is not None:
                diagnosis.daily_cap = int(cap)
            if verdict != "eligible":
                continue
            grace_key = grace or "not recorded"
            diagnosis.grace[grace_key] = diagnosis.grace.get(grace_key, 0) + 1
            if grace == "expired_and_proceeded":
                outcome_key = withheld or stop or outcome or "not recorded"
                diagnosis.outcomes[outcome_key] = diagnosis.outcomes.get(outcome_key, 0) + 1
            if failure:
                kind = "cut_off" if cut else failure
                diagnosis.failures[kind] = diagnosis.failures.get(kind, 0) + 1
            if first:
                diagnosis.first_failures[first] = diagnosis.first_failures.get(first, 0) + 1
            if retried:
                diagnosis.retried += 1
            if posted:
                diagnosis.posted += 1
        for gid, scores in stage1.items():
            result[gid].stage1_quantiles = _deciles(scores)
        for gid, scores in stage2.items():
            result[gid].stage2_quantiles = _deciles(scores)

    if "proactive_escalations" in tables:
        for gid, day, count in conn.execute(
            "SELECT guild_id, escalation_day, COUNT(*) FROM proactive_escalations "
            f"WHERE escalation_day >= ?{guild_filter} GROUP BY guild_id, escalation_day",
            (since_day, *guild_args),
        ):
            entry(gid).escalation_days[day] = int(count)
        if "extra_answer_calls" in _columns(conn, "proactive_escalations"):
            for gid, extra in conn.execute(
                "SELECT guild_id, SUM(extra_answer_calls) FROM proactive_escalations "
                f"WHERE escalation_day >= ?{guild_filter} GROUP BY guild_id",
                (since_day, *guild_args),
            ):
                entry(gid).extra_calls = int(extra or 0)

    if "proactive_channel_config" in tables:
        for gid, count in conn.execute(
            "SELECT guild_id, COUNT(*) FROM proactive_channel_config "
            f"WHERE proactive_enabled = 1{guild_filter} GROUP BY guild_id",
            guild_args,
        ):
            entry(gid).enabled_channels = int(count)

    for diagnosis in result.values():
        diagnosis.hints = _hints(diagnosis)
    return [result[gid] for gid in sorted(result)]


def _hints(d: GuildDiagnosis) -> list[str]:
    """Return plain-language readings of one server's numbers, most important first."""
    hints: list[str] = []
    classified = sum(d.verdicts.values())
    if d.enabled_channels == 0:
        hints.append(
            "No channel has proactive relief switched on (/lyvure-config or /lyvure-setup)."
        )
    lost_threads = d.intake.get("thread_not_followed", 0)
    if lost_threads:
        hints.append(
            f"{lost_threads} message(s) in threads of switched-on channels were ignored; "
            "PROACTIVE_FOLLOW_THREADS=true would consider them."
        )
    paused = {
        reason: d.intake.get(reason, 0)
        for reason in ("plan_excludes", "cost_brake", "monthly_quota", "check_failed")
        if d.intake.get(reason, 0)
    }
    if paused:
        hints.append(
            "Proactive relief was paused by the plan before any evaluation: "
            + ", ".join(f"{reason} {count}" for reason, count in paused.items())
            + "."
        )
    if d.enabled_channels and classified == 0 and not paused and not d.intake:
        hints.append(
            "Channels are switched on but nothing was classified in the window: either "
            "nobody wrote there, or this database predates the intake counts."
        )
    capped = d.verdicts.get("daily_cap_reached", 0)
    if classified and capped / classified >= _CAP_DOMINANT_SHARE:
        hints.append(
            f"{capped} of {classified} gate decisions hit the daily cap: escalations are "
            "used up before the day ends. When the paid stage also shows mostly declined "
            "attempts, the slots go to chat; a higher PROACTIVE_SIMILARITY_THRESHOLD "
            "spends them on real questions."
        )
    proceeded = sum(d.outcomes.values())
    declined = d.outcomes.get("declined", 0) + d.outcomes.get("not_a_request", 0)
    if proceeded and declined / proceeded >= _DECLINE_DOMINANT_SHARE:
        hints.append(
            f"The model declined {declined} of {proceeded} paid attempts: Stage 1 and 2 let "
            "mostly non-questions through, and each one spends a cooldown and a daily slot."
        )
    key_failures = d.failures.get("key_limit", 0) + d.failures.get("key_invalid", 0)
    if key_failures:
        hints.append(
            f"{key_failures} call(s) were refused because of the LLM key (spending limit, "
            "credits or an invalid key): a provider setting, not the model or a threshold."
        )
    cut_offs = d.failures.get("cut_off", 0)
    first_cut_offs = d.first_failures.get("cut_off", 0)
    if cut_offs or first_cut_offs:
        hints.append(
            f"Cut off before a retry {first_cut_offs} time(s), terminal cut-offs {cut_offs}. "
            "Check PROACTIVE_MAX_OUTPUT_TOKENS and reasoning settings against recorded usage."
        )
    other_failures = sum(d.failures.values()) - key_failures - cut_offs
    if other_failures:
        hints.append(
            f"{other_failures} call(s) failed for other reasons ("
            + ", ".join(
                f"{kind} {count}"
                for kind, count in sorted(d.failures.items())
                if kind not in ("key_limit", "key_invalid", "cut_off")
            )
            + ")."
        )
    if d.outcomes.get("not recorded"):
        hints.append(
            f"{d.outcomes['not recorded']} eligible message(s) predate the outcome column "
            "or ended in an exception; their reason is not recorded."
        )
    for outcome in ("check_refused", "check_failed", "moved_on", "too_late", "send_failed"):
        if d.outcomes.get(outcome):
            hints.append(f"{d.outcomes[outcome]} answer(s) were written but withheld: {outcome}.")
    return hints


def format_text(diagnoses: Sequence[GuildDiagnosis], *, days: int) -> str:
    """Return the diagnoses as a plain-text report."""
    if not diagnoses:
        return f"No proactive data in the last {days} day(s)."

    def counts(values: dict[str, int]) -> str:
        if not values:
            return "-"
        return ", ".join(f"{key} {value}" for key, value in sorted(values.items()))

    lines = [f"Proactive relief, last {days} day(s). Counts only."]
    for d in diagnoses:
        busiest = max(d.escalation_days.values(), default=0)
        lines += [
            "",
            f"Server {d.guild_id}",
            f"  channels switched on: {d.enabled_channels}",
            f"  before the gate:      {counts(d.intake)}",
            f"  gate verdicts:        {counts(d.verdicts)}",
            f"  grace period:         {counts(d.grace)}",
            f"  paid stage:           {counts(d.outcomes)}",
            f"  before a retry:       {counts(d.first_failures)}",
            f"  call failures:        {counts(d.failures)}",
            f"  retried answer calls: {d.retried} ({d.extra_calls} extra call(s) counted)",
            f"  posted:               {d.posted}",
            f"  escalations:          {sum(d.escalation_days.values())} on "
            f"{len(d.escalation_days)} day(s), busiest {busiest}, daily cap {d.daily_cap}",
            f"  stage 1 deciles:      {d.stage1_quantiles or '-'}",
            f"  stage 2 deciles:      {d.stage2_quantiles or '-'}",
        ]
        lines += [f"  * {hint}" for hint in d.hints] or ["  * nothing stands out"]
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lyvure.db.proactive_diagnosis",
        description="Why proactive relief answers or stays silent, from counts only.",
    )
    parser.add_argument("database", help="the database file, e.g. data/lyvure.db")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="window in days")
    parser.add_argument("--guild", type=int, default=None, help="only this server ID")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    return parser


def run(argv: Sequence[str], *, now: datetime | None = None) -> int:
    """Run the command line; return the exit status.

    Parameters
    ----------
    argv
        The arguments after the program name.
    now
        The end of the window; the current time when None.

    Returns
    -------
    int
        0 on success, 2 when the file cannot be opened or the arguments are
        invalid. The error line names the file and the problem, never the key.
    """
    args = _build_parser().parse_args(list(argv))
    raw_key = os.environ.get(DATABASE_KEY_ENV, "").strip()
    try:
        key = validate_database_key(raw_key) if raw_key else None
    except ValueError:
        print(f"{DATABASE_KEY_ENV} is set but is not a valid key.", file=sys.stderr)
        return 2
    try:
        conn = open_sync(args.database, key)
    except DatabaseOpenError as exc:
        print(f"Cannot open the database: {exc}", file=sys.stderr)
        return 2
    try:
        diagnoses = diagnose(
            conn, now=now or datetime.now(UTC), days=args.days, guild_id=args.guild
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    finally:
        conn.close()
    if args.json:
        print(json.dumps([asdict(d) for d in diagnoses], indent=2, sort_keys=True))
    else:
        print(format_text(diagnoses, days=args.days))
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
