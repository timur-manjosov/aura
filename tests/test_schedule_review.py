"""Independent schedule reports must not turn into a single guessed time."""

from __future__ import annotations

from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest

from lyvure.answer_dates import AnswerTime
from lyvure.db.models import FactStatus
from lyvure.db.pending_facts import FactCategory
from lyvure.extraction.distiller import DistilledFact
from lyvure.extraction.verifier import build_verification_messages, verify_if_configured
from multilingual_cases import groups
from tests.test_answer_dates import FRIDAY, _fact
from tests.test_extraction_verifier import MODEL, _check, _queued, _response, _settings

_PAIRS = [(s.locale, s.fact("early").text, s.fact("late").text) for _, s, _ in groups()]


def _event(number: int, content: str) -> DistilledFact:
    return DistilledFact(message_id=number, content=content, category=FactCategory.EVENT)


@pytest.mark.parametrize(("locale", "first", "second"), _PAIRS)
@pytest.mark.parametrize("stage", ["first", "second", "verified", "both"])
async def test_parallel_schedules_reach_review_together(
    locale: str, first: str, second: str, stage: str
) -> None:
    """Independent clocks need separate proposals even when one verdict is missing."""
    messages = [_queued(11, first), _queued(12, second), _queued(13, "Workshop at 16:00.")]
    a, b, other = [_event(m.message_id, m.content) for m in messages]
    proposals = [*{"first": [a], "second": [b]}.get(stage, [a, b]), other]
    checks = [_check(i + 1) for i in range(len(proposals))]
    if stage == "verified":
        checks[0] = _check(1, issues=["corrected_later"], verdict="drop")
    with patch(
        "lyvure.extraction.verifier.litellm.acompletion",
        AsyncMock(return_value=_response({"checks": checks})),
    ):
        result = await verify_if_configured(
            messages,
            proposals,
            channel_name="events",
            settings=_settings(
                extraction_verify_model=MODEL if stage in {"verified", "both"} else None
            ),
        )
    assert result == ([a, b, other] if stage == "both" else [other]), locale


@pytest.mark.parametrize(
    "earlier",
    [
        "Workshop starts on Sundays at 16:00.",
        "Seminar starts on Tuesdays at 16:00.",
        "Workshop starts on Tuesdays at 5 PM.",
        "Workshop starts on Tuesdays at 16:00 and 18:00.",
        "Workshop starts on Tuesdays at 16:00?",
    ],
)
async def test_other_reports_do_not_veto_supported_times(earlier: str) -> None:
    event = _event(12, "Workshop starts on Tuesdays at 17:00.")
    result = await verify_if_configured(
        [_queued(11, earlier), _queued(12, event.content)],
        [event],
        channel_name="events",
        settings=_settings(),
    )
    assert result == [event]


async def test_a_real_correction_replaces_the_prior_value() -> None:
    event = _event(12, "Workshop starts at 17:00.")
    result = await verify_if_configured(
        [
            _queued(11, "Workshop starts at 16:00."),
            _queued(12, "Correction: workshop starts at 17:00."),
        ],
        [event],
        channel_name="events",
        settings=_settings(),
    )
    assert result == [event]


@pytest.mark.parametrize(("locale", "first", "second"), _PAIRS)
def test_a_single_citation_cannot_settle_different_active_start_times(
    locale: str, first: str, second: str
) -> None:
    a, b = _fact(first), _fact(second, number=2)
    other = _fact("Workshop at 17:00.", number=3)
    for left, right in ((a, b), (b, a)):
        evidence = AnswerTime.read("When?", FRIDAY, [left, other, right])
        assert evidence.conflicting_sources([left.id]) == [left, right], locale
        assert evidence.conflicting_sources([other.id]) == []
    retired = a.model_copy(update={"status": FactStatus.SUPERSEDED})
    assert not AnswerTime.read("When?", FRIDAY, [retired, b]).conflicting_sources([b.id])


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Workshop starts at 17:00.", "Workshop starts at 5 PM."),
        ("Workshop on Monday at 16:00.", "Workshop on Tuesday at 17:00."),
        ("The first class starts at 16:00.", "The second class starts at 17:00."),
        ("Tour tomorrow at 16:00.", "Tour tomorrow at 17:00."),
        ("Studio A at 16:00.", "Studio Á at 17:00."),
        ("Workshop runs 16:00 to 18:00.", "Workshop runs 17:00 to 19:00."),
    ],
)
def test_distinct_appointments_and_equivalent_clocks_do_not_create_a_dispute(
    first: str, second: str
) -> None:
    a, b = _fact(first, written=FRIDAY), _fact(second, number=2, written=FRIDAY + timedelta(days=1))
    assert not AnswerTime.read("When?", FRIDAY, [a, b]).conflicting_sources([1, 2])


@pytest.mark.parametrize("bad_proposal", ["17:00", "18:00", "16:00 and 17:00", "an unknown hour"])
async def test_counts_are_insufficient_without_matching_each_source(bad_proposal: str) -> None:
    """A second proposal with the first reading missing is still one-sided."""
    other = _event(13, "Dinner starts at 17:00.")
    batch = [
        _queued(11, "Workshop starts at 16:00."),
        _queued(12, "Workshop starts at 17:00."),
        _queued(13, other.content),
    ]
    offered = [
        _event(11, f"Workshop starts at {bad_proposal}."),
        _event(12, batch[1].content),
        other,
    ]
    for messages in (batch, batch[::-1]):
        results = await verify_if_configured(
            messages, offered, channel_name="events", settings=_settings()
        )
        assert results == [other]


async def test_repeated_announcement_does_not_require_a_duplicate_proposal() -> None:
    early = _event(11, "Workshop starts at 16:00.")
    late = _event(12, "Workshop starts at 17:00.")
    batch = [_queued(11, early.content), _queued(12, late.content), _queued(13, early.content)]
    assert await verify_if_configured(
        batch, [early, late], channel_name="events", settings=_settings()
    ) == [early, late]
    batch.append(_queued(14, "Workshop starts at 18:00."))
    assert (
        await verify_if_configured(
            batch, [early, late], channel_name="events", settings=_settings()
        )
        == []
    )


async def test_capture_does_not_group_messages_across_utc_dates() -> None:
    today = _event(12, "Workshop starts tomorrow at 17:00.")
    old = _queued(11, "Workshop starts tomorrow at 16:00.")
    old = old.model_copy(update={"message_created_at": old.message_created_at - timedelta(days=1)})
    assert await verify_if_configured(
        [old, _queued(12, today.content)], [today], channel_name="events", settings=_settings()
    ) == [today]


@pytest.mark.parametrize(("locale", "first", "second"), _PAIRS)
def test_clock_groups_use_source_positions_without_repeating_the_input(
    locale: str, first: str, second: str
) -> None:
    """The verifier receives a cue about peers. No untrusted words enter its rules."""
    other = "Yoga starts at 12:00."
    batch = [
        _queued(817, first),
        _queued(305, other),
        _queued(224, second),
        _queued(653, "Yoga starts at 14:00."),
    ]
    messages = build_verification_messages(batch, [(3, second), (1, first)], "events")
    baseline = build_verification_messages(batch[:2], [(1, first)], "events")
    assert messages[0] == baseline[0]
    assert baseline[1]["content"].endswith("CANDIDATES")
    note = messages[1]["content"].rsplit("CANDIDATES", 1)[1]
    assert "[1, 3], [2, 4]" in note, locale
    assert all(str(m.message_id) not in note and m.content not in note for m in batch)


@pytest.mark.parametrize("difference", ["day", "channel", "guild", "correction", "repeat"])
def test_a_clock_note_requires_attested_peers_in_one_batch(difference: str) -> None:
    first = _queued(1, "Tour at 16:00.")
    second = _queued(2, "Tour at 17:00.")
    updates: dict[str, dict[str, object]] = {
        "day": {"message_created_at": first.message_created_at + timedelta(days=1)},
        "channel": {"channel_id": first.channel_id + 1},
        "guild": {"guild_id": first.guild_id + 1},
        "correction": {"content": "Correction, tour at 17:00."},
        "repeat": {"content": "Tour at 4 pm."},
    }
    batch = [first, second.model_copy(update=updates[difference])]
    result = build_verification_messages(batch, [(1, first.content)], "events")
    assert result[1]["content"].endswith("CANDIDATES")
