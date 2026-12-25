"""Exercise the two local classifiers with real embeddings and an independent score oracle."""

from __future__ import annotations

import asyncio
import math
import secrets
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Final
from unittest.mock import patch

import numpy as np
from fastembed import TextEmbedding

from game_night_cases import SERVERS
from lyvure.embeddings import (
    INFERENCE_THREADS,
    MAX_MESSAGE_INFERENCES,
    cosine_similarity,
    embed_text,
    message_embeddings,
)
from lyvure.extraction.fact_worthiness import create_fact_worthiness_detector
from lyvure.proactive.question_detector import _MAX_CLASSIFIED_CHARACTERS, QuestionDetector
from multilingual_cases import groups
from tests.offline_storage import LocalStore
from tests.rehearsal.fleet import Fleet, fleet
from tests.rehearsal.inflow import inflow
from tests.rehearsal.metrics import Distribution, Watch
from tests.test_plans_cost_brakes import _settings

_BURST: Final = 64
_ANALYSIS_RATES: Final = (40, 100, 200, 400, 40)
_PERIOD_SECONDS: Final = 8
BOUNDARIES: Final = (
    "   İĞDE, straße, łódź, são paulo?   ",
    "👩🏿‍🔬\u200b\u2066９：００\u2069" * 250,
    "학교에서\u202e金曜日\u202cは？" * 1000,
    "a" + "\u0301" * 10_000,
)


def cases() -> list[str]:
    """Exercise all nine languages, including statements and non-ASCII text at the cut."""
    return [
        *(q.text for server in SERVERS for q in server.questions),
        *(q.text for _, server, _ in groups() for q in server.questions),
        *(f.text for _, server, _ in groups() for f in server.facts),
        *BOUNDARIES,
    ]


def _check(detector: QuestionDetector, vector: np.ndarray, score: float) -> None:
    expected = max(cosine_similarity(v, vector) for v in detector._question_embeddings) - max(
        cosine_similarity(v, vector) for v in detector._statement_embeddings
    )
    assert math.isfinite(score) and score == expected


@contextmanager
def _calls(model: TextEmbedding) -> Iterator[Callable[[], int]]:
    """Count in the actual worker threads without charging the exemplar banks."""
    embed = model.embed
    calls = 0
    lock = threading.Lock()
    main_thread = threading.get_ident()

    def counted(documents: list[str]) -> Iterable[np.ndarray]:
        nonlocal calls
        assert threading.get_ident() != main_thread
        (text,) = documents
        assert 0 < len(text) <= _MAX_CLASSIFIED_CHARACTERS
        with lock:
            calls += 1
        return embed(documents)

    with patch.object(model, "embed", new=counted):
        yield lambda: calls


@contextmanager
def _scores(detector: QuestionDetector) -> Iterator[Callable[[], int]]:
    """Count completed classifier decisions on the event loop."""
    score = detector.question_likeness
    scores = 0

    async def counted(text: str) -> float:
        nonlocal scores
        value = await score(text)
        scores += 1
        return value

    with patch.object(detector, "question_likeness", new=counted):
        yield lambda: scores


async def measure(model: TextEmbedding, messages: Sequence[str]) -> dict[str, object]:
    """Compare every score using the exact vector seen during dispatch.

    Notes
    -----
    Count only live inference, after both reference banks are ready. Keep
    scalar validation outside the timed section and off the event loop.
    """
    questions = await QuestionDetector.create(model)
    statements = await create_fact_worthiness_detector(model)
    watch = Watch()
    latency = Distribution()
    workers = asyncio.BoundedSemaphore(MAX_MESSAGE_INFERENCES)

    async def dispatch(text: str) -> tuple[np.ndarray, float, float]:
        started = perf_counter()
        with message_embeddings(object(), workers=workers):
            ask, capture = await asyncio.gather(
                questions.question_likeness(text), statements.question_likeness(text)
            )
            vector = await embed_text(model, text.strip()[:_MAX_CLASSIFIED_CHARACTERS])
        latency.add(perf_counter() - started)
        return vector, ask, capture

    readings: list[tuple[np.ndarray, float, float]] = []
    with _calls(model) as calls, watch.track():
        for start in range(0, len(messages), _BURST):
            readings.extend(
                await asyncio.gather(*(dispatch(text) for text in messages[start : start + _BURST]))
            )
    assert calls() == len(messages) == len(readings)

    def verify() -> None:
        for vector, ask, capture in readings:
            _check(questions, vector, ask)
            _check(statements, vector, capture)

    await asyncio.to_thread(verify)
    return {
        "calls": calls(),
        "checked_scores": 2 * len(readings),
        "burst": _BURST,
        "request_ms": latency.report(),
        **watch.report(),
    }


async def classified(
    run: Fleet,
    model: TextEmbedding,
    *,
    rates: Sequence[int] = _ANALYSIS_RATES,
    seconds: int = _PERIOD_SECONDS,
) -> dict[str, object]:
    """Measure live capture and proactive classification on one incoming stream.

    Notes
    -----
    These statements pass capture in all nine locales. No active knowledge
    can support a reply. Every accepted source, including the recovery probe,
    must reach capture and only eligible guilds pay the CPU cost of both
    classifiers. The two paths must reuse one inference even when overloaded.
    """
    questions = await QuestionDetector.create(model)
    statements = await create_fact_worthiness_detector(model)
    with _calls(model) as calls, _scores(questions) as ask, _scores(statements) as capture:
        stats = await inflow(
            run, rates=rates, seconds=seconds, classifiers=(model, questions, statements)
        )
    accepted, recovery = stats["accepted"], stats["recovery"]
    assert isinstance(accepted, int) and isinstance(recovery, int)
    assert capture() == calls() == accepted + recovery
    assert ask() == stats["eligible_for_classification"]
    return {**stats, "calls": calls(), "capture_scores": capture(), "question_scores": ask()}


async def run() -> dict[str, object]:
    """Compare scores and then measure sustained intake with the cached bot model.

    Notes
    -----
    Keep normal model threading. Include neither startup nor exemplar
    preparation in the timings. Each engine starts with an empty store.
    """
    model = await asyncio.to_thread(
        TextEmbedding, _settings().embedding_model, local_files_only=True, threads=INFERENCE_THREADS
    )
    result = await measure(model, cases())
    for engine in ("sqlite", "sqlcipher"):
        with tempfile.TemporaryDirectory(prefix="stream-") as directory:
            key = secrets.token_hex(32) if engine == "sqlcipher" else None
            async with fleet(LocalStore(Path(directory), key)) as active:
                await active.configure()
                result[engine] = await classified(active, model)
    return result
