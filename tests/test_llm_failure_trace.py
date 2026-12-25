"""Content-free failure descriptions and the per-task failure trace (6c, lyvure.llm_failures)."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import httpx
import pytest

from lyvure.llm_failures import (
    CallFailureKind,
    FailureLabel,
    capture_call_failure,
    classify_call_failure,
    describe_call_failure,
    note_call_timeout,
    note_unusable_reply,
    record_call_failure,
)

SRC = Path(__file__).resolve().parent.parent / "src" / "lyvure"
CANARY = "CANARY-6c-member-wrote-this"


class _StatusError(Exception):
    def __init__(self, status: int, text: str) -> None:
        super().__init__(text)
        self.status_code = status


def _raised(exc: BaseException) -> BaseException:
    try:
        raise exc
    except BaseException as caught:
        return caught


class TestDescribeCallFailure:
    def test_names_kind_class_status_and_line_but_never_the_text(self) -> None:
        exc = _raised(_StatusError(403, f'{{"message":"flagged input: {CANARY}"}}'))
        text = describe_call_failure(exc, classify_call_failure(exc))
        assert CANARY not in text
        assert text.startswith("request: _StatusError, HTTP 403 at test_llm_failure_trace.py:")

    def test_an_exception_without_status_or_traceback(self) -> None:
        exc = TimeoutError(CANARY)
        text = describe_call_failure(exc, CallFailureKind.TRANSPORT)
        assert text == "transport: TimeoutError at unknown location"

    def test_a_key_limit_is_described_as_such(self) -> None:
        exc = _raised(_StatusError(402, "Insufficient credits https://example.invalid/keys/abc"))
        text = describe_call_failure(exc, classify_call_failure(exc))
        assert text.startswith("key_limit: _StatusError, HTTP 402")
        assert "example.invalid" not in text

    def test_an_exception_whose_str_raises_is_still_described(self) -> None:
        class Hostile(Exception):
            def __str__(self) -> str:
                raise RuntimeError("no")

        assert describe_call_failure(Hostile(), CallFailureKind.REQUEST).startswith(
            "request: Hostile"
        )


class TestFailureTrace:
    def test_a_recorded_failure_is_noted_by_kind(self) -> None:
        with capture_call_failure() as trace:
            record_call_failure(_StatusError(402, "x"), purpose="test", model="m")
        assert trace.label is FailureLabel.KEY_LIMIT

    @pytest.mark.parametrize(
        ("exc", "label"),
        [
            (_StatusError(401, "x"), FailureLabel.KEY_INVALID),
            (_StatusError(503, "x"), FailureLabel.TRANSPORT),
            (httpx.ConnectError("x"), FailureLabel.TRANSPORT),
            (_StatusError(400, "x"), FailureLabel.REQUEST),
            (ValueError("x"), FailureLabel.REQUEST),
        ],
    )
    def test_every_kind_maps_to_its_label(self, exc: BaseException, label: FailureLabel) -> None:
        with capture_call_failure() as trace:
            record_call_failure(exc, purpose="test", model="m")
        assert trace.label is label

    def test_unusable_reply_and_timeout(self) -> None:
        with capture_call_failure() as trace:
            note_unusable_reply()
        assert trace.label is FailureLabel.UNUSABLE_REPLY
        with capture_call_failure() as trace:
            note_call_timeout()
        assert trace.label is FailureLabel.TIMEOUT

    def test_the_latest_failure_wins_and_an_empty_block_stays_empty(self) -> None:
        with capture_call_failure() as trace:
            note_unusable_reply()
            record_call_failure(_StatusError(429, "x"), purpose="test", model="m")
        assert trace.label is FailureLabel.TRANSPORT
        with capture_call_failure() as empty:
            pass
        assert empty.label is None

    def test_outside_a_block_nothing_is_noted_and_nothing_raises(self) -> None:
        note_unusable_reply()
        note_call_timeout()
        record_call_failure(_StatusError(402, "x"), purpose="test", model="m")

    def test_a_nested_block_shadows_the_outer_one(self) -> None:
        with capture_call_failure() as outer:
            with capture_call_failure() as inner:
                note_call_timeout()
            assert outer.label is None
            note_unusable_reply()
        assert inner.label is FailureLabel.TIMEOUT
        assert outer.label is FailureLabel.UNUSABLE_REPLY

    async def test_concurrent_tasks_never_see_each_others_trace(self) -> None:
        started = asyncio.Event()

        async def fails_late() -> FailureLabel | None:
            with capture_call_failure() as trace:
                started.set()
                await asyncio.sleep(0.01)
                note_call_timeout()
            return trace.label

        async def stays_clean() -> FailureLabel | None:
            with capture_call_failure() as trace:
                await started.wait()
                await asyncio.sleep(0.02)
            return trace.label

        late, clean = await asyncio.gather(fails_late(), stays_clean())
        assert late is FailureLabel.TIMEOUT
        assert clean is None

    def test_an_exception_inside_the_block_still_restores_the_context(self) -> None:
        with pytest.raises(RuntimeError), capture_call_failure():
            raise RuntimeError("boom")
        note_call_timeout()  # no active trace: nothing to assert but no error


def test_no_model_call_failure_is_logged_with_its_traceback() -> None:
    """An except block that records a model-call failure never logs the exception text.

    `logger.exception` (or exc_info) would print the provider's text, which can
    quote the request; describe_call_failure is the content-free alternative.
    """
    offenders = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for handler in ast.walk(tree):
            if not isinstance(handler, ast.ExceptHandler):
                continue
            calls = [node for node in ast.walk(handler) if isinstance(node, ast.Call)]
            records = any(
                isinstance(call.func, ast.Name) and call.func.id == "record_call_failure"
                for call in calls
            )
            leaks = any(
                isinstance(call.func, ast.Attribute)
                and (
                    call.func.attr == "exception"
                    or any(keyword.arg == "exc_info" for keyword in call.keywords)
                )
                for call in calls
            )
            if records and leaks:
                offenders.append(f"{path.name}:{handler.lineno}")
    assert offenders == []
