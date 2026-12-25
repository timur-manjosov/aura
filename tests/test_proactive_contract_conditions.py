"""Stufe 6g's two sentences in the proactive contract prompt, and only there.

Measured on the game-night acceptance (scripts/game_night_acceptance.py): a
place recorded "from June to August" next to the usual place was read as
"unclear if same", and proactive relief stayed silent on every "where" question.
/lyvure-ask's contract stays byte for byte (its fingerprint test is unchanged).
"""

from __future__ import annotations

from datetime import UTC, datetime

from lyvure.answer_contract import build_contract_messages, build_proactive_contract_messages
from lyvure.db.models import Fact, FactStatus

_FACT = Fact(
    id=1,
    guild_id=1,
    channel_id=2,
    message_id=3,
    content="Game night is at the north library.",
    embedding=b"",
    status=FactStatus.ACTIVE,
    created_at=datetime(2026, 11, 2, tzinfo=UTC),
)
_CONDITIONS = "names the period or condition its value holds for"
_UNASKED = "a conflict about a detail\nthe person did not ask about"


def _system(messages: list[dict[str, str]]) -> str:
    return messages[0]["content"]


def test_the_proactive_prompt_treats_conditioned_values_as_complementary() -> None:
    prompt = _system(
        build_proactive_contract_messages(
            [_FACT], "where?", "en-US", posted_at=datetime(2026, 12, 18, tzinfo=UTC)
        )
    )

    assert _CONDITIONS in prompt
    assert "add no condition a fact does not state" in prompt.replace("\n", " ")
    assert _UNASKED.replace("\n", " ") in prompt.replace("\n", " ")


def test_the_ask_prompt_is_untouched() -> None:
    prompt = _system(build_contract_messages([_FACT], "where?", "en-US"))

    assert _CONDITIONS not in prompt
    assert "did not ask about" not in prompt
