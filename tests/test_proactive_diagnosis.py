"""The operator's proactive diagnosis: counts only, any schema age, key from the environment (6c)."""

from __future__ import annotations

import asyncio
import json
import secrets
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from lyvure.db.encryption import connect_database, export_encrypted
from lyvure.db.proactive_diagnosis import GuildDiagnosis, _hints, diagnose, format_text, run
from lyvure.db.repository import init_schema

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
GUILD_MAIN = 111111111111111111
GUILD_QUIET = 222222222222222222
CHANNEL = 333333333333333333
MEMBER_LIKE_ID = 444444444444444444
REPO = Path(__file__).resolve().parent.parent


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _build(path: Path) -> None:
    async def create() -> None:
        conn = await connect_database(str(path), None)
        await init_schema(conn)
        await conn.commit()
        await conn.close()

    asyncio.run(create())
    db = sqlite3.connect(path)
    recent = _iso(NOW - timedelta(days=1))
    old = _iso(NOW - timedelta(days=40))
    signal = (
        "INSERT INTO proactive_signals (guild_id, channel_id, message_id, stage1_score, "
        "stage1_passed, stage2_top_score, verdict, created_at, grace_period_outcome, "
        "synthesis_posted, synthesis_outcome, call_failure_kind, daily_cap) "
        "VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, 60)"
    )
    rows = [
        (GUILD_MAIN, 1, "eligible", recent, "expired_and_proceeded", 0, "call_failed", "key_limit"),
        (GUILD_MAIN, 2, "eligible", recent, "expired_and_proceeded", 0, "call_failed", "key_limit"),
        (GUILD_MAIN, 3, "eligible", recent, "expired_and_proceeded", 0, "check_failed", "timeout"),
        (GUILD_MAIN, 4, "cooldown_active", recent, None, None, None, None),
        (GUILD_MAIN, 5, "daily_cap_reached", recent, None, None, None, None),
        (GUILD_MAIN, 8, "daily_cap_reached", recent, None, None, None, None),
        (GUILD_QUIET, 6, "eligible", recent, "expired_and_proceeded", 1, "posted", None),
        (GUILD_QUIET, 7, "eligible", old, "expired_and_proceeded", 1, "posted", None),
    ]
    for guild, message, verdict, at, grace, posted, outcome, failure in rows:
        db.execute(
            signal,
            (
                guild,
                CHANNEL,
                MEMBER_LIKE_ID + message,
                0.1,
                0.5,
                verdict,
                at,
                grace,
                posted,
                outcome,
                failure,
            ),
        )
    db.execute(
        "INSERT INTO proactive_escalations (guild_id, channel_id, message_id, escalated_at, "
        "escalation_day) VALUES (?, ?, ?, ?, ?)",
        (GUILD_MAIN, CHANNEL, MEMBER_LIKE_ID, recent, recent[:10]),
    )
    db.executemany(
        "INSERT INTO proactive_intake VALUES (?, ?, ?, ?, ?)",
        [
            (GUILD_MAIN, recent[:10], "channel_off", 900, recent),
            (GUILD_MAIN, recent[:10], "thread_not_followed", 40, recent),
            (GUILD_MAIN, recent[:10], "classified", 5, recent),
            (GUILD_MAIN, old[:10], "channel_off", 7, old),
        ],
    )
    db.execute(
        "INSERT INTO proactive_channel_config VALUES (?, ?, 1, ?, ?)",
        (CHANNEL, GUILD_MAIN, MEMBER_LIKE_ID, recent),
    )
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "lyvure.db"
    _build(path)
    return path


class TestTheNumbers:
    def test_counts_per_server_inside_the_window(self, database: Path) -> None:
        conn = sqlite3.connect(database)
        main, quiet = diagnose(conn, now=NOW, days=14)
        conn.close()
        assert main.guild_id == GUILD_MAIN and quiet.guild_id == GUILD_QUIET
        assert main.enabled_channels == 1
        assert main.intake == {"channel_off": 900, "thread_not_followed": 40, "classified": 5}
        assert main.verdicts == {"eligible": 3, "cooldown_active": 1, "daily_cap_reached": 2}
        assert main.outcomes == {"call_failed": 2, "check_failed": 1}
        assert main.failures == {"key_limit": 2, "timeout": 1}
        assert main.posted == 0 and main.daily_cap == 60
        assert sum(main.escalation_days.values()) == 1
        assert quiet.posted == 1  # the 40-day-old post is outside the window

    def test_hints_name_the_key_the_threads_and_the_cap(self, database: Path) -> None:
        conn = sqlite3.connect(database)
        main = diagnose(conn, now=NOW, days=14)[0]
        conn.close()
        text = " ".join(main.hints)
        assert "LLM key" in text
        assert "PROACTIVE_FOLLOW_THREADS" in text
        assert "daily cap" in text

    def test_one_server_only(self, database: Path) -> None:
        conn = sqlite3.connect(database)
        (only,) = diagnose(conn, now=NOW, days=14, guild_id=GUILD_QUIET)
        conn.close()
        assert only.guild_id == GUILD_QUIET and only.intake == {}

    def test_a_pre_6c_database_is_read_with_what_it_has(self, database: Path) -> None:
        db = sqlite3.connect(database)
        db.execute("DROP TABLE proactive_intake")
        db.execute("ALTER TABLE proactive_signals DROP COLUMN synthesis_outcome")
        db.execute("ALTER TABLE proactive_signals DROP COLUMN call_failure_kind")
        db.commit()
        main = diagnose(db, now=NOW, days=14)[0]
        db.close()
        assert main.outcomes == {"not recorded": 3} and main.failures == {}
        assert any("predate" in hint for hint in main.hints)

    def test_an_empty_database(self, tmp_path: Path) -> None:
        db = sqlite3.connect(tmp_path / "empty.db")
        assert diagnose(db, now=NOW, days=14) == []
        assert format_text([], days=14) == "No proactive data in the last 14 day(s)."
        db.close()

    @pytest.mark.parametrize("days", [0, -1, 3651])
    def test_an_impossible_window_is_refused(self, database: Path, days: int) -> None:
        conn = sqlite3.connect(database)
        with pytest.raises(ValueError):
            diagnose(conn, now=NOW, days=days)
        with pytest.raises(ValueError):
            diagnose(conn, now=NOW.replace(tzinfo=None), days=14)
        conn.close()


class TestTheCommandLine:
    def test_text_and_json_hold_counts_and_no_channel_message_or_member_id(
        self, database: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DATABASE_ENCRYPTION_KEY", raising=False)
        assert run([str(database)], now=NOW) == 0
        text = capsys.readouterr().out
        assert run([str(database), "--json"], now=NOW) == 0
        as_json = capsys.readouterr().out
        json.loads(as_json)
        for output in (text, as_json):
            assert str(GUILD_MAIN) in output
            assert str(CHANNEL) not in output
            assert str(MEMBER_LIKE_ID)[:12] not in output

    def test_an_encrypted_database_opens_with_the_key_from_the_environment(
        self,
        database: Path,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pytest.importorskip("sqlcipher3")
        key = secrets.token_hex(32)
        encrypted = tmp_path / "encrypted.db"
        export_encrypted(database, encrypted, key)
        monkeypatch.setenv("DATABASE_ENCRYPTION_KEY", key)
        assert run([str(encrypted)], now=NOW) == 0
        out = capsys.readouterr()
        assert "key_limit 2" in out.out and key not in out.out + out.err

        wrong = secrets.token_hex(32)
        monkeypatch.setenv("DATABASE_ENCRYPTION_KEY", wrong)
        assert run([str(encrypted)], now=NOW) == 2
        out = capsys.readouterr()
        assert wrong not in out.out + out.err and key not in out.out + out.err

        monkeypatch.delenv("DATABASE_ENCRYPTION_KEY")
        assert run([str(encrypted)], now=NOW) == 2

    def test_an_invalid_key_is_refused_without_echoing_it(
        self, database: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_ENCRYPTION_KEY", "not-hex-but-secret-ish")
        assert run([str(database)], now=NOW) == 2
        out = capsys.readouterr()
        assert "not-hex-but-secret-ish" not in out.out + out.err

    def test_a_missing_file_is_not_created(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DATABASE_ENCRYPTION_KEY", raising=False)
        missing = tmp_path / "missing.db"
        assert run([str(missing)], now=NOW) == 2
        assert not missing.exists()

    def test_the_script_wrapper_runs(self, database: Path) -> None:
        completed = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "diagnose_proactive.py"), str(database)],
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin"},
            check=False,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr
        assert "Proactive relief, last 14 day(s)" in completed.stdout

    def test_it_never_writes(self, database: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DATABASE_ENCRYPTION_KEY", raising=False)
        before = database.read_bytes()
        assert run([str(database)], now=NOW) == 0
        assert database.read_bytes() == before


class TestHintBoundaries:
    def test_the_cap_hint_starts_at_exactly_a_quarter_of_the_decisions(self) -> None:
        at_share = GuildDiagnosis(
            guild_id=1, enabled_channels=1, verdicts={"daily_cap_reached": 1, "eligible": 3}
        )
        below = GuildDiagnosis(
            guild_id=1, enabled_channels=1, verdicts={"daily_cap_reached": 1, "eligible": 4}
        )
        assert any("daily cap" in hint for hint in _hints(at_share))
        assert not any("daily cap" in hint for hint in _hints(below))

    def test_the_decline_hint_starts_at_exactly_half_the_paid_attempts(self) -> None:
        at_share = GuildDiagnosis(
            guild_id=1, enabled_channels=1, outcomes={"declined": 1, "posted": 1}
        )
        below = GuildDiagnosis(
            guild_id=1, enabled_channels=1, outcomes={"not_a_request": 1, "posted": 2}
        )
        assert any("declined" in hint for hint in _hints(at_share))
        assert not any("declined" in hint for hint in _hints(below))


class TestCutOffsAndRetries:
    """Stufe 6g: a cut-off reply and a retried call are counted, not just "unusable"."""

    def test_cut_offs_and_retries_are_counted_apart(self, database: Path) -> None:
        db = sqlite3.connect(database)
        recent = _iso(NOW - timedelta(hours=2))
        db.execute(
            "INSERT INTO proactive_signals (guild_id, channel_id, message_id, stage1_score, "
            "stage1_passed, stage2_top_score, verdict, created_at, grace_period_outcome, "
            "synthesis_posted, synthesis_outcome, call_failure_kind, call_cut_off, "
            "answer_retried, daily_cap) VALUES (?, ?, ?, 0.1, 1, 0.5, 'eligible', ?, "
            "'expired_and_proceeded', 0, 'call_failed', 'unusable_reply', 1, 1, 60)",
            (GUILD_MAIN, CHANNEL, MEMBER_LIKE_ID + 50, recent),
        )
        db.execute(
            "INSERT INTO proactive_escalations (guild_id, channel_id, message_id, escalated_at, "
            "escalation_day, extra_answer_calls) VALUES (?, ?, ?, ?, ?, 1)",
            (GUILD_MAIN, CHANNEL, MEMBER_LIKE_ID + 50, recent, recent[:10]),
        )
        db.commit()

        main = diagnose(db, now=NOW, days=14)[0]
        db.close()

        assert main.failures == {"key_limit": 2, "timeout": 1, "cut_off": 1}
        assert main.retried == 1
        assert main.extra_calls == 1
        assert any("PROACTIVE_MAX_OUTPUT_TOKENS" in hint for hint in main.hints)
        assert "retried answer calls: 1" in format_text([main], days=14)


def test_recovered_cutoff_and_changed_facts_are_distinct_from_terminal_failures(
    database: Path,
) -> None:
    with sqlite3.connect(database) as db:
        db.execute(
            "UPDATE proactive_signals SET first_failure_kind='cut_off', answer_retried=1 "
            "WHERE guild_id=? AND synthesis_posted=1",
            (GUILD_QUIET,),
        )
        db.execute(
            "UPDATE proactive_signals SET delivery_stop='facts_changed', synthesis_outcome='no_facts', "
            "call_failure_kind=NULL WHERE guild_id=? AND message_id=?",
            (GUILD_MAIN, MEMBER_LIKE_ID + 3),
        )
        main, recovered = diagnose(db, now=NOW, days=14)
    assert main.outcomes["facts_changed"] == 1
    assert recovered.first_failures == {"cut_off": 1}
    assert recovered.retried == recovered.posted == 1
    assert recovered.failures == {}
    assert "cut_off 1" in format_text([recovered], days=14)


def test_quota_at_handoff_does_not_count_as_a_model_failure(database: Path) -> None:
    with sqlite3.connect(database) as db:
        db.execute(
            "UPDATE proactive_signals SET withheld_reason='monthly_quota', "
            "call_failure_kind=NULL WHERE guild_id=? AND message_id=?",
            (GUILD_MAIN, MEMBER_LIKE_ID + 3),
        )
        main, _ = diagnose(db, now=NOW, days=14)
    assert main.outcomes["monthly_quota"] == 1
    assert "check_failed" not in main.outcomes
    assert main.failures == {"key_limit": 2}
