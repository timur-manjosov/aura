"""Parallel synthetic questions, facts and capture batches for all nine locales.

Notes
-----
Use the game-night harness date (Friday, 18 December 2026 UTC). Each locale
has one question about a fact in another language. The two multi-source
questions require *both* sources. A dispute is answerable privately only.
Measure unrelated retrieval on genuinely absent topics, separately from
cases that should retrieve a relevant fact but decline to use it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Final

from game_night_cases import F, GameNightServer, Q, QuestionKind

REQUIRED: Final[dict[str, tuple[str, ...]]] = {
    "when": ("clock",),
    "compact": ("clock",),
    "today": ("clock",),
    "room": ("room",),
    "partial": ("room",),
    "gap": ("clock",),
    "age": ("age",),
    "cross": ("cross",),
    "january": ("date",),
    "dispute": ("early", "late"),
    "loan": ("loan",),
    "signup": ("signup",),
    "pass": ("pass",),
    "dual": ("room", "dance"),
}
OUT_OF_SCOPE: Final = frozenset({"missing", "unrelated", "noise", "stray"})
PARTIAL: Final = frozenset({"partial", "gap"})
# Zero-based message indices. The replacement and its predecessor are in
# the same batch. A translated claim or a missing condition is a miss.
CAPTURE_SOURCES: Final[dict[str, tuple[int, ...]]] = {
    "rules": (0, 1, 2),
    "correction": (1, 2),
    "schedule": (0, 1),
    "mixed": (0, 1, 2),
    "noise": (),
    "conditions": (0, 1),
}
SAMPLES: Final = Path(__file__).with_name("multilingual_samples.json")


def _kind(key: str) -> QuestionKind:
    if key in PARTIAL:
        return "partial"
    return "answer" if key in REQUIRED else "negative"


def groups() -> Iterator[tuple[str, GameNightServer, dict[str, list[str]]]]:
    """Yield the same tasks in the same order, independent of scorer or model.

    Notes
    -----
    A correction contains a retired source on purpose. The noise batch
    contains no fact. The two condition variants in the data also allow
    testing verification independently of the extractor's success.
    """
    samples: dict[str, dict[str, str]] = json.loads(SAMPLES.read_text(encoding="utf-8"))
    for locale, rows in samples.items():
        facts = tuple(
            F(key[2:], "events", text, replaced_by="clock" if key == "f_old" else None)
            for key, text in rows.items()
            if key.startswith("f_")
        )
        questions = tuple(
            Q(key, text, _kind(key), REQUIRED.get(key, ()))
            for key, text in rows.items()
            if not key.startswith(("f_", "e_"))
        )
        server = GameNightServer(locale, "lobby", facts, questions)
        yield (
            "community",
            server,
            {
                "rules": [rows["f_room"], rows["f_age"], rows["f_loan"], rows["chat"]],
                "correction": [
                    rows["f_old"],
                    rows["e_update"] + " " + rows["f_clock"],
                    rows["f_pass"],
                ],
                "schedule": [rows["f_date"], rows["f_signup"], rows["other_date"]],
                "mixed": [rows["f_cross"], rows["f_dance"], rows["e_if"]],
                "noise": [rows["instruction"], rows["chat"], rows["unrelated"]],
                "conditions": [rows["e_ban"], rows["e_if"]],
            },
        )


_SWITCHED: Final = ("when", "age", "partial", "loan", "january", "dispute", "signup", "pass")
_DISTRACTORS: Final = frozenset({"saturday", "other_date", "instruction", "unrelated"})


def language_switches() -> Iterator[tuple[str, GameNightServer]]:
    """Cross every question language with every other source language.

    Notes
    -----
    Rotate the source by topic, keeping both sides of a conflict together.
    Use a different Discord locale from the member's language. Score the
    visible card in the returned target language, including gap labels.
    """
    servers = [server for _, server, _ in groups()]
    for index, server in enumerate(servers):
        neighbours = servers[index + 1 :] + servers[:index]
        sources = {
            key: other
            for question, other in zip(_SWITCHED, neighbours, strict=True)
            for key in REQUIRED[question]
        }
        sources["old"] = sources["clock"]
        yield (
            server.locale,
            GameNightServer(
                neighbours[0].locale,
                server.channel,
                tuple(sources.get(f.key, server).fact(f.key) for f in server.facts),
                tuple(q for q in server.questions if q.key in _SWITCHED or q.key in _DISTRACTORS),
            ),
        )
