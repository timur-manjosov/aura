"""Where each eligible message's paid stage ended, and why a call produced nothing (6c).

Every way between "the gate said ELIGIBLE" and "Lyvure posted" must leave a
distinct, content-free mark, so an operator can tell a refused key from a
cautious model, a refused check, a busy channel or a failed send.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest

from lyvure.db.proactive_signals import (
    CALL_FAILURE_LABELS,
    DecisionTrail,
    GateVerdict,
    SynthesisOutcome,
    get_recent_signals,
    record_signal,
    update_synthesis_outcome,
    verify_signal_schema,
)
from lyvure.db.repository import init_schema
from lyvure.grounding import GroundingOutcome
from lyvure.llm_failures import FailureLabel, note_unusable_reply, record_call_failure
from lyvure.synthesis import SynthesisResult
from tests.test_proactive_responder import (
    CHANNEL,
    GUILD_A,
    _confident,
    _configured_settings,
    _enable,
    _make_message,
    _respond,
    _seed_fact,
    _unconfigured_settings,
)


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await init_schema(connection)
    yield connection
    await connection.close()


class _Status(Exception):
    def __init__(self, status: int) -> None:
        super().__init__("provider text that must never be stored")
        self.status_code = status


def _failing_synthesis(fail: Callable[[], None]) -> AsyncMock:
    async def synthesize(*_args: Any, **_kwargs: Any) -> None:
        fail()
        return None

    return AsyncMock(side_effect=synthesize)


def _failing_check(fail: Callable[[], None]) -> AsyncMock:
    async def check(*_args: Any, **_kwargs: Any) -> GroundingOutcome:
        fail()
        return GroundingOutcome.CHECK_FAILED

    return AsyncMock(side_effect=check)


class TestTheOutcomeOfEveryPath:
    async def test_not_configured(self, conn: aiosqlite.Connection) -> None:
        await _seed_fact(conn)
        await _enable(conn)
        outcome = await _respond(conn, _make_message(), _unconfigured_settings())
        assert outcome.outcome is SynthesisOutcome.NOT_CONFIGURED
        assert not outcome.posted and outcome.call_failure_kind is None

    async def test_no_facts(self, conn: aiosqlite.Connection) -> None:
        await _enable(conn)
        outcome = await _respond(conn, _make_message(), _configured_settings())
        assert outcome.outcome is SynthesisOutcome.NO_FACTS

    @pytest.mark.parametrize(
        ("status", "label"),
        [
            (402, FailureLabel.KEY_LIMIT),
            (401, FailureLabel.KEY_INVALID),
            (503, FailureLabel.TRANSPORT),
            (400, FailureLabel.REQUEST),
        ],
    )
    async def test_a_failed_answer_call_names_its_kind(
        self, conn: aiosqlite.Connection, status: int, label: FailureLabel
    ) -> None:
        await _seed_fact(conn)
        await _enable(conn)
        synth = _failing_synthesis(
            lambda: record_call_failure(_Status(status), purpose="synthesis", model="m")
        )
        with patch("lyvure.proactive.responder.synthesize_answer", synth):
            outcome = await _respond(conn, _make_message(), _configured_settings())
        assert outcome.outcome is SynthesisOutcome.CALL_FAILED
        assert outcome.call_failure_kind == label.value
        assert outcome.answers_question is None

    async def test_an_unusable_reply(self, conn: aiosqlite.Connection) -> None:
        await _seed_fact(conn)
        await _enable(conn)
        with patch(
            "lyvure.proactive.responder.synthesize_answer", _failing_synthesis(note_unusable_reply)
        ):
            outcome = await _respond(conn, _make_message(), _configured_settings())
        assert outcome.outcome is SynthesisOutcome.CALL_FAILED
        assert outcome.call_failure_kind == "unusable_reply"

    async def test_a_deadline_past(self, conn: aiosqlite.Connection) -> None:
        """asyncio.wait_for raising TimeoutError (the hard deadline) is a timeout."""
        await _seed_fact(conn)
        await _enable(conn)
        settings = _configured_settings(proactive_request_timeout_seconds=5.0)
        with patch(
            "lyvure.proactive.responder.synthesize_answer", AsyncMock(side_effect=TimeoutError)
        ):
            outcome = await _respond(conn, _make_message(), settings)
        assert outcome.outcome is SynthesisOutcome.CALL_FAILED
        assert outcome.call_failure_kind == "timeout"

    async def test_declined_and_uncited(self, conn: aiosqlite.Connection) -> None:
        fact_id = await _seed_fact(conn)
        await _enable(conn)
        declined = SynthesisResult(answer="no", used_fact_ids=[fact_id], answers_question=False)
        with patch(
            "lyvure.proactive.responder.synthesize_answer", AsyncMock(return_value=declined)
        ):
            outcome = await _respond(conn, _make_message(), _configured_settings())
        assert outcome.outcome is SynthesisOutcome.DECLINED
        assert outcome.answers_question is False
        uncited = SynthesisResult(answer="yes", used_fact_ids=[], answers_question=True)
        with patch("lyvure.proactive.responder.synthesize_answer", AsyncMock(return_value=uncited)):
            outcome = await _respond(conn, _make_message(), _configured_settings())
        assert outcome.outcome is SynthesisOutcome.UNCITED

    async def test_a_refused_check_carries_no_failure_kind(
        self, conn: aiosqlite.Connection
    ) -> None:
        fact_id = await _seed_fact(conn)
        await _enable(conn)
        with (
            patch(
                "lyvure.proactive.responder.synthesize_answer",
                AsyncMock(return_value=_confident(fact_id)),
            ),
            patch(
                "lyvure.proactive.responder.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.UNGROUNDED),
            ),
        ):
            outcome = await _respond(conn, _make_message(), _configured_settings())
        assert outcome.outcome is SynthesisOutcome.CHECK_REFUSED
        assert outcome.answers_question is True
        assert outcome.call_failure_kind is None

    async def test_a_check_refused_by_the_key_says_so(self, conn: aiosqlite.Connection) -> None:
        fact_id = await _seed_fact(conn)
        await _enable(conn)
        with (
            patch(
                "lyvure.proactive.responder.synthesize_answer",
                AsyncMock(return_value=_confident(fact_id)),
            ),
            patch(
                "lyvure.proactive.responder.verify_answer_grounded",
                _failing_check(
                    lambda: record_call_failure(_Status(402), purpose="grounding", model="m")
                ),
            ),
        ):
            outcome = await _respond(conn, _make_message(), _configured_settings())
        assert outcome.outcome is SynthesisOutcome.CHECK_FAILED
        assert outcome.call_failure_kind == "key_limit"

    async def test_the_channel_switched_off_mid_flight(self, conn: aiosqlite.Connection) -> None:
        fact_id = await _seed_fact(conn)
        await _enable(conn)

        async def disable(**_kwargs: object) -> GroundingOutcome:
            await conn.execute("UPDATE proactive_channel_config SET proactive_enabled = 0")
            await conn.commit()
            return GroundingOutcome.GROUNDED

        with (
            patch(
                "lyvure.proactive.responder.synthesize_answer",
                AsyncMock(return_value=_confident(fact_id)),
            ),
            patch(
                "lyvure.proactive.responder.verify_answer_grounded",
                disable,
            ),
        ):
            outcome = await _respond(conn, _make_message(), _configured_settings())
        assert outcome.outcome is SynthesisOutcome.CHANNEL_DISABLED

    @pytest.mark.parametrize(
        ("reason", "expected"),
        [
            ("the conversation moved on", SynthesisOutcome.MOVED_ON),
            ("too late", SynthesisOutcome.TOO_LATE),
            ("an unknown future label", SynthesisOutcome.MOVED_ON),
        ],
    )
    async def test_a_stale_answer(
        self, conn: aiosqlite.Connection, reason: str, expected: SynthesisOutcome
    ) -> None:
        from lyvure.proactive.responder import respond_with_synthesis
        from tests.test_proactive_responder import _MatchingModel

        fact_id = await _seed_fact(conn)
        await _enable(conn)
        watch = MagicMock()
        watch.stale_reason.return_value = reason
        with (
            patch(
                "lyvure.proactive.responder.synthesize_answer",
                AsyncMock(return_value=_confident(fact_id)),
            ),
            patch(
                "lyvure.proactive.responder.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.GROUNDED),
            ),
        ):
            outcome = await respond_with_synthesis(
                _make_message(),
                db=conn,
                model=_MatchingModel(),  # type: ignore[arg-type]
                settings=_configured_settings(),
                freshness=watch,
            )
        assert outcome.outcome is expected and not outcome.posted

    async def test_a_failed_send_and_a_post(self, conn: aiosqlite.Connection) -> None:
        fact_id = await _seed_fact(conn)
        await _enable(conn)
        message = _make_message()
        message.channel.send = AsyncMock(side_effect=RuntimeError("403 Forbidden"))
        patches = (
            patch(
                "lyvure.proactive.responder.synthesize_answer",
                AsyncMock(return_value=_confident(fact_id)),
            ),
            patch(
                "lyvure.proactive.responder.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.GROUNDED),
            ),
        )
        with patches[0], patches[1]:
            failed = await _respond(conn, message, _configured_settings())
            message.channel.send = AsyncMock()
            posted = await _respond(conn, message, _configured_settings())
        assert failed.outcome is SynthesisOutcome.SEND_FAILED and not failed.posted
        assert posted.outcome is SynthesisOutcome.POSTED and posted.posted

    async def test_the_switch_of_the_governing_channel_is_rechecked(
        self, conn: aiosqlite.Connection
    ) -> None:
        """A followed thread's answer obeys its PARENT's switch, not the thread's ID."""
        from lyvure.proactive.responder import respond_with_synthesis
        from tests.test_proactive_responder import _MatchingModel

        fact_id = await _seed_fact(conn)
        parent = CHANNEL + 1
        await _enable(conn, channel_id=parent)
        with (
            patch(
                "lyvure.proactive.responder.synthesize_answer",
                AsyncMock(return_value=_confident(fact_id)),
            ),
            patch(
                "lyvure.proactive.responder.verify_answer_grounded",
                AsyncMock(return_value=GroundingOutcome.GROUNDED),
            ),
        ):
            outcome = await respond_with_synthesis(
                _make_message(),
                db=conn,
                model=_MatchingModel(),  # type: ignore[arg-type]
                settings=_configured_settings(),
                config_channel_id=parent,
            )
        assert outcome.posted


class TestThePersistedTrail:
    async def _eligible_row(self, conn: aiosqlite.Connection) -> None:
        await record_signal(
            conn,
            guild_id=GUILD_A,
            channel_id=CHANNEL,
            message_id=1,
            decision=DecisionTrail(
                verdict=GateVerdict.ELIGIBLE, stage1_score=0.1, stage1_passed=True
            ),
        )

    async def test_outcome_and_kind_round_trip(self, conn: aiosqlite.Connection) -> None:
        await self._eligible_row(conn)
        await update_synthesis_outcome(
            conn,
            channel_id=CHANNEL,
            message_id=1,
            answers_question=None,
            posted=False,
            outcome=SynthesisOutcome.CALL_FAILED,
            call_failure_kind="key_limit",
        )
        (signal,) = await get_recent_signals(conn, guild_id=GUILD_A, limit=5)
        assert signal.synthesis_outcome is SynthesisOutcome.CALL_FAILED
        assert signal.call_failure_kind == "key_limit"

    async def test_an_unknown_kind_and_a_contradiction_are_refused(
        self, conn: aiosqlite.Connection
    ) -> None:
        await self._eligible_row(conn)
        with pytest.raises(ValueError, match="unknown call failure kind"):
            await update_synthesis_outcome(
                conn,
                channel_id=CHANNEL,
                message_id=1,
                answers_question=None,
                posted=False,
                call_failure_kind="the provider said: secret text",
            )
        with pytest.raises(ValueError, match="contradicts"):
            await update_synthesis_outcome(
                conn,
                channel_id=CHANNEL,
                message_id=1,
                answers_question=True,
                posted=False,
                outcome=SynthesisOutcome.POSTED,
            )

    async def test_the_database_refuses_a_label_outside_the_closed_set(
        self, conn: aiosqlite.Connection
    ) -> None:
        await self._eligible_row(conn)
        with pytest.raises(aiosqlite.IntegrityError):
            await conn.execute("UPDATE proactive_signals SET synthesis_outcome = 'free text'")
        with pytest.raises(aiosqlite.IntegrityError):
            await conn.execute("UPDATE proactive_signals SET call_failure_kind = 'free text'")

    def test_the_labels_match_the_failure_trace(self) -> None:
        assert set(CALL_FAILURE_LABELS) == {label.value for label in FailureLabel}

    async def test_the_schema_file_and_the_migration_agree(self) -> None:
        """A fresh table and a migrated one accept and refuse the same values."""
        fresh = await aiosqlite.connect(":memory:")
        old = await aiosqlite.connect(":memory:")
        try:
            await init_schema(fresh)
            await old.execute(
                "CREATE TABLE proactive_signals (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "guild_id INTEGER NOT NULL, channel_id INTEGER NOT NULL, message_id INTEGER "
                "NOT NULL, stage1_score REAL NOT NULL, stage1_passed INTEGER NOT NULL, "
                "stage2_top_score REAL, stage2_runner_up_score REAL, stage2_gap REAL, "
                "stage2_passed INTEGER, cooldown_seconds_remaining REAL, daily_count INTEGER, "
                "daily_cap INTEGER, synthesis_answers_question INTEGER, synthesis_posted "
                "INTEGER, grace_period_outcome TEXT, verdict TEXT NOT NULL, created_at TEXT "
                "NOT NULL, UNIQUE (channel_id, message_id))"
            )
            await old.execute(
                "INSERT INTO proactive_signals (guild_id, channel_id, message_id, stage1_score, "
                "stage1_passed, verdict, created_at) VALUES (1, 2, 3, 0.1, 1, 'eligible', "
                "'2026-12-01T00:00:00.000000+00:00')"
            )
            await old.commit()
            await verify_signal_schema(old)
            await verify_signal_schema(old)  # idempotent
            for db in (fresh, old):
                if db is fresh:
                    await db.execute(
                        "INSERT INTO proactive_signals (guild_id, channel_id, message_id, "
                        "stage1_score, stage1_passed, verdict, created_at) VALUES "
                        "(1, 2, 3, 0.1, 1, 'eligible', '2026-12-01T00:00:00.000000+00:00')"
                    )
                for outcome in SynthesisOutcome:
                    await db.execute(
                        "UPDATE proactive_signals SET synthesis_outcome = ?", (outcome.value,)
                    )
                for label in CALL_FAILURE_LABELS:
                    await db.execute("UPDATE proactive_signals SET call_failure_kind = ?", (label,))
                with pytest.raises(aiosqlite.IntegrityError):
                    await db.execute("UPDATE proactive_signals SET synthesis_outcome = 'x'")
            async with old.execute("SELECT verdict FROM proactive_signals") as cursor:
                assert [row[0] for row in await cursor.fetchall()] == ["eligible"]
        finally:
            await fresh.close()
            await old.close()


class TestTheV2Refusal:
    """Why a v2 answer may not be posted unprompted, in the order that names the real reason."""

    @staticmethod
    def _answer(*, kind: object = None, relations: tuple[object, ...] = (), answers: bool = True):
        answer = MagicMock()
        answer.message_kind = kind
        answer.answers_question = answers
        answer.has_relation = lambda relation: relation in relations
        return answer

    def test_each_reason(self) -> None:
        from lyvure.answer_contract import ProactiveMessageKind, RelationKind
        from lyvure.proactive.responder import _v2_refusal

        not_sincere = next(
            kind
            for kind in ProactiveMessageKind
            if kind is not ProactiveMessageKind.SINCERE_REQUEST
        )
        assert _v2_refusal(self._answer(kind=not_sincere)) is SynthesisOutcome.NOT_A_REQUEST
        assert (
            _v2_refusal(self._answer(relations=(RelationKind.SAME_DETAIL_CONFLICT,)))
            is SynthesisOutcome.CONFLICT
        )
        assert (
            _v2_refusal(self._answer(relations=(RelationKind.UNCLEAR_IF_SAME,)))
            is SynthesisOutcome.CONFLICT
        )
        assert _v2_refusal(self._answer(answers=False)) is SynthesisOutcome.DECLINED
        assert _v2_refusal(self._answer()) is SynthesisOutcome.UNCITED
