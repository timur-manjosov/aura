"""Trigger 2's policy: when an eligible message becomes an actual public post.

This is the first place in Lyvure's whole existence where money is spent and a
message is posted unprompted. Everything upstream (question_detector, gate,
proactive_state) is free and silent; the gate's ELIGIBLE verdict is the line
this module sits behind.

The core policy distinction, kept explicit here rather than left implicit in
code: **Trigger 1 (/lyvure-ask) answers an explicit request, so a wrong or
unconfident answer is a bounded risk the asker opted into. Trigger 2 is
unprompted, so an unconfident answer nobody asked for damages trust in the bot
as a whole.** Trigger 2 must therefore be willing to stay silent far more often
than Trigger 1 -- but when it is genuinely confident it should post, because
that is exactly what earns Lyvure its reputation as useful rather than annoying.

Both triggers call the same synthesis function (lyvure.synthesis.synthesize_answer)
-- one mechanism, not two. What lives here is only the *policy* applied to its
result: the hard code-gate below, and the distinguishable, transparent framing
of the post.

**The hard code-gate.** A message is posted only if every one of these agrees,
and any single "no" is silence:
  1. The channel is proactive-enabled (checked as the pipeline's first gate,
     and RE-checked here right before posting, in case a moderator toggled it
     off mid-flight).
  2. An LLM is configured for this trigger.
  3. Synthesis returned a well-formed result.
  4. The result's own answers_question self-assessment is true, AND it actually
     cited at least one fact.
  5. The independent grounding check agrees the cited facts actually support the
     answer that was written (see lyvure.grounding). A rejection, a timeout, and
     any other failure of that check are all silence here -- unlike /lyvure-ask,
     which replies honestly in the same two situations, because somebody asked
     it. Nobody asked Trigger 2, so an unsolicited "I could not verify my own
     answer" would be exactly the unwanted interruption CLAUDE.md's
     "deliberately conservative" instruction exists to prevent: it carries no
     information a reader can use and costs the same attention a real answer
     would. It is logged at WARNING instead, which is where an operator can see
     it without a channel having to.
The numeric Stage 1/2 gates (question-likeness, similarity) and the budget gate
were already satisfied upstream, computed from the message
geometry alone and entirely independent of anything the LLM concludes here.
That independence is the defense against prompt injection: a message crafted to
flip answers_question to true can, at most, affect that one field -- it can
never make a message that failed the numeric gates reach this code at all,
because this code only runs behind the gate's ELIGIBLE verdict.

**The v2 answer format** (PROACTIVE_ANSWER_FORMAT, default legacy). Selected,
the same gate runs on the PROACTIVE VARIANT of the structured answer contract
(P5): the model first names what the message is (`message_kind`), and it posts
only when that is a sincere request, the answer answers the question, cites a
fact, and involves neither a same-detail conflict nor an "unclear if same" pair
(lyvure.answer_contract.ContractAnswer.answers_unprompted); the statement check of
lyvure.answer_check replaces the legacy grounding check; and the post is a
proactive answer card with at most two points. PROACTIVE_PROVIDERS and its
siblings route the answer, PROACTIVE_MAX_OUTPUT_TOKENS bounds it. Everything upstream -- the gate,
the thresholds, the budget, the facts retrieved -- is identical in both formats.

**Late answers (P5c), both formats.** PROACTIVE_REQUEST_TIMEOUT_SECONDS, when
set, is a hard deadline on the answer call (the client's own timeout is per
read on OpenRouter, measured in P5c, so it bounds nothing on its own). And the
caller (lyvure.proactive.listener) hands in a freshness watch: right before the
post, after the channel re-check, an answer whose conversation moved on -- a
different member wrote in the channel, or the question was edited or deleted,
since the grace period ended -- or that took longer than
`answer_deadline_seconds` after the grace period is silence and an INFO line.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final, Protocol

import aiosqlite
import discord
from fastembed import TextEmbedding
from pydantic import BaseModel

from lyvure.answer_card import (
    build_answer_card,
    card_to_embed,
    card_to_layout_view,
    components_v2_available,
    label_legacy_embed,
    with_answer_labels,
)
from lyvure.answer_check import build_statements, verify_answer_v2
from lyvure.answer_contract import (
    ContractAnswer,
    ProactiveMessageKind,
    RelationKind,
    synthesize_contract_answer,
)
from lyvure.answer_dates import AnswerTime
from lyvure.card_delivery import send_card_to_channel
from lyvure.cards import build_legacy_answer_card, legacy_answer_markdown
from lyvure.config import AnswerFormat, CardStyle, MessageLook, ModelComponent, Settings
from lyvure.db.connection import utc_now
from lyvure.db.cross_guild_budget import BudgetExhausted
from lyvure.db.guild_locale import guild_locale
from lyvure.db.models import Fact
from lyvure.db.proactive_channel_config import is_channel_enabled
from lyvure.db.proactive_signals import SynthesisOutcome
from lyvure.db.proactive_state import record_extra_answer_call
from lyvure.db.repository import facts_still_current
from lyvure.discord_context import channel_display_name, fact_channel_names
from lyvure.discord_transport import discord_step
from lyvure.embeddings import SYNTHESIS_FACT_LIMIT, find_similar_facts
from lyvure.grounding import (
    PROACTIVE_GROUNDING_TIMEOUT_SECONDS,
    GroundingOutcome,
    verify_answer_grounded,
)
from lyvure.i18n import t
from lyvure.language import question_locale, unsolicited_aside
from lyvure.links_service import expand_with_linked_facts
from lyvure.llm_failures import FailureLabel, FailureTrace, capture_call_failure
from lyvure.llm_request_options import (
    ReasoningSetting,
    openrouter_extra_body,
    parse_provider_list,
)
from lyvure.plans.answers import PostReservation
from lyvure.plans.text_limit import cut_message
from lyvure.rendering import source_link
from lyvure.synthesis import SynthesisResult, synthesize_answer

logger = logging.getLogger(__name__)

# The client timeout both answer calls pass when PROACTIVE_REQUEST_TIMEOUT_SECONDS
# is unset (lyvure.synthesis and lyvure.answer_contract, both 30; a test keeps the
# three equal). Used here only to state the posting deadline.
DEFAULT_ANSWER_TIMEOUT_SECONDS: Final = 30.0

# Added to the two calls' own limits for the posting deadline: the retrieval,
# the channel re-check and the scheduling around them. Small next to the two
# calls, large enough never to cut an answer that met both of them.
_ANSWER_DEADLINE_SLACK_SECONDS: Final = 15.0


class AnswerFreshness(Protocol):
    """Whether an answer may still be posted (lyvure.proactive.grace.AnswerWatch)."""

    def stale_reason(self, *, deadline_seconds: float) -> str | None:
        """Return why the answer is stale, or None when it may be posted."""
        ...


def answer_deadline_seconds(settings: Settings) -> float:
    """Return how long after the grace period an unprompted answer may still be posted.

    Parameters
    ----------
    settings
        Loaded configuration: PROACTIVE_REQUEST_TIMEOUT_SECONDS.

    Returns
    -------
    float
        The answer call's limit (PROACTIVE_REQUEST_TIMEOUT_SECONDS, or the 30
        seconds of before when it is unset) plus the check's deadline
        (PROACTIVE_GROUNDING_TIMEOUT_SECONDS) plus a 15-second allowance: 75 s
        by default, 105 s at a 60-second timeout.

    Notes
    -----
    An answer that met both calls' limits is never cut by this; it exists for
    the one that did not -- a client timeout the provider kept alive, a stalled
    event loop or database -- so that no setting and no library can make a
    proactive post arrive later than this.
    """
    timeout = settings.proactive_request_timeout_seconds
    call_limit = timeout if timeout is not None else DEFAULT_ANSWER_TIMEOUT_SECONDS
    return call_limit + PROACTIVE_GROUNDING_TIMEOUT_SECONDS + _ANSWER_DEADLINE_SLACK_SECONDS


async def _within_deadline[T](call: Awaitable[T], settings: Settings) -> T:
    """Await the proactive answer call, under its hard deadline when one is configured.

    Raises
    ------
    TimeoutError
        When PROACTIVE_REQUEST_TIMEOUT_SECONDS is set and the call ran past it.
    """
    timeout = settings.proactive_request_timeout_seconds
    if timeout is None:
        return await call
    return await asyncio.wait_for(call, timeout=timeout)


# AnswerWatch.stale_reason's log labels, mapped to the trail's outcome.
_STALE_OUTCOMES: Final[dict[str, SynthesisOutcome]] = {
    "the conversation moved on": SynthesisOutcome.MOVED_ON,
    "too late": SynthesisOutcome.TOO_LATE,
}


def _stale(
    freshness: AnswerFreshness | None, settings: Settings, channel: object
) -> SynthesisOutcome | None:
    """Return (and log) why the answer must not be posted any more, or None when it may."""
    if freshness is None:
        return None
    reason = freshness.stale_reason(deadline_seconds=answer_deadline_seconds(settings))
    if reason is None:
        return None
    logger.info(
        "Proactive answer withheld in channel %s: %s",
        getattr(channel, "id", "<unknown>"),
        reason,
    )
    # An unknown label is still a stale answer; MOVED_ON is the conservative name.
    return _STALE_OUTCOMES.get(reason, SynthesisOutcome.MOVED_ON)


# A deliberately distinct colour so an unsolicited proactive answer never looks
# like a plain /lyvure-ask reply (which carries no colour). This is a transparency
# measure, not decoration -- see the localized framing label and footer below.
_PROACTIVE_EMBED_COLOR = discord.Color.blurple()


class ProactiveResponseOutcome(BaseModel):
    """What synthesis decided for one eligible message, for the debug trail.

    answers_question mirrors the LLM's self-assessment, or is None when
    synthesis produced no usable result at all (not configured, call failed,
    knowledge model changed out from under it). posted is always definite:
    True only if a message was genuinely sent. outcome (6c) names where the
    paid stage ended -- None only when it never started (the grace period
    stood the message down) -- and call_failure_kind why a model call
    produced nothing (lyvure.llm_failures.FailureLabel's value), else None;
    call_cut_off (Stufe 6g) whether that failure was a reply cut off at the
    output ceiling.
    """

    answers_question: bool | None
    posted: bool
    outcome: SynthesisOutcome | None = None
    call_failure_kind: str | None = None
    call_cut_off: bool = False
    answer_retried: bool = False
    first_failure_kind: str | None = None
    delivery_stop: str | None = None


def _ended(
    outcome: SynthesisOutcome,
    *,
    answers_question: bool | None = None,
    trace: FailureTrace | None = None,
    first_failure_kind: str | None = None,
    delivery_stop: str | None = None,
) -> ProactiveResponseOutcome:
    """Return the outcome record for a paid stage that ended at `outcome`."""
    label = trace.label.value if trace is not None and trace.label is not None else None
    return ProactiveResponseOutcome(
        answers_question=answers_question,
        posted=outcome is SynthesisOutcome.POSTED,
        outcome=outcome,
        call_failure_kind=label,
        call_cut_off=trace is not None and trace.cut_off,
        answer_retried=first_failure_kind is not None,
        first_failure_kind=first_failure_kind,
        delivery_stop=delivery_stop,
    )


def _proactive_route(
    settings: Settings, model: str, *, reasoning: ReasoningSetting | None = None
) -> dict[str, object] | None:
    """Return PROACTIVE_MODEL's OpenRouter request options, or None when none are set.

    Parameters
    ----------
    settings
        Loaded configuration: PROACTIVE_PROVIDERS, PROACTIVE_REASONING and
        PROACTIVE_DENY_DATA_COLLECTION.
    model
        The resolved proactive model.
    reasoning
        A reasoning level for this call instead of PROACTIVE_REASONING (the
        retry's PROACTIVE_RETRY_REASONING); None or "" keeps the configured one.

    Returns
    -------
    dict[str, object] or None
        The `extra_body` both answer formats send; None (nothing extra) when
        every option is unset or the model is not routed through OpenRouter.
    """
    return openrouter_extra_body(
        model,
        providers=parse_provider_list(settings.proactive_providers),
        deny_data_collection=settings.proactive_deny_data_collection,
        reasoning=reasoning or settings.proactive_reasoning,
    )


@dataclass(frozen=True)
class _AnswerAttempts[T]:
    """What the answer call (and its one retry, if any) produced.

    Attributes
    ----------
    result
        The usable answer, or None.
    trace
        The failure trace of the LAST call made.
    first_failure_kind
        Only set when another call was actually made. One retry at most.
    """

    result: T | None
    trace: FailureTrace
    first_failure_kind: str | None = None
    delivery_stop: str | None = None

    @property
    def retried(self) -> bool:
        """Return whether this answer consumed a second call."""
        return self.first_failure_kind is not None

    def ended(
        self,
        outcome: SynthesisOutcome,
        *,
        answers_question: bool | None = None,
        trace: FailureTrace | None = None,
        delivery_stop: str | None = None,
    ) -> ProactiveResponseOutcome:
        """Preserve the first failure independently of the final result."""
        return _ended(
            outcome,
            answers_question=answers_question,
            trace=trace,
            first_failure_kind=self.first_failure_kind,
            delivery_stop=delivery_stop or self.delivery_stop,
        )


@dataclass
class _DeliveryGuard:
    """Check paid answers at handoff, including a refused card's fallback.

    Only failure diagnosis may perform another read. On success the last
    await reads current facts and the channel switch. The human check is
    synchronous so a cancellation during that read is still observed.
    """

    db: aiosqlite.Connection
    settings: Settings
    message: discord.Message
    config_channel_id: int
    freshness: AnswerFreshness | None
    sources: list[Fact]
    slot: PostReservation | None = None
    stop: SynthesisOutcome | None = None
    reason: str | None = None

    async def ready(self) -> bool:
        """Return true only for the current conversation and evidence."""
        self.reason = None
        guild = self.message.guild
        assert guild is not None
        try:
            if self.slot is not None:
                self.slot.handed_off = False
                if not await self.slot.acquire(utc_now()):
                    logger.info("Proactive handoff withheld on plan recheck")
                    self.reason = self.slot.withheld_reason
                    self.stop = SynthesisOutcome.CHECK_FAILED
                    return False
            if not await facts_still_current(
                self.db,
                guild_id=guild.id,
                facts=self.sources,
                proactive_channel_id=self.config_channel_id,
            ):
                if not await is_channel_enabled(self.db, channel_id=self.config_channel_id):
                    self.stop = SynthesisOutcome.CHANNEL_DISABLED
                else:
                    logger.info("Proactive answer withheld: facts_changed")
                    self.reason = "facts_changed"
                    self.stop = SynthesisOutcome.NO_FACTS
                return False
        except Exception as exc:
            logger.warning("Proactive evidence_check_failed (%s)", type(exc).__name__)
            self.stop = SynthesisOutcome.CHECK_FAILED
            self.reason = "evidence_check"
            return False
        self.stop = _stale(self.freshness, self.settings, self.message.channel)
        if self.stop is None and self.slot is not None:
            self.slot.handed_off = True
        return self.stop is None


def _worth_a_retry(trace: FailureTrace) -> bool:
    """Report whether a second answer call could plausibly succeed.

    Returns
    -------
    bool
        True for a reply cut off at the output ceiling and for a failure
        outside the request (TRANSPORT); False for everything else -- a
        timeout (already slow), a refused key or request (would fail again),
        and any other unusable reply (the model's answer, not chance).
    """
    return trace.cut_off or trace.label is FailureLabel.TRANSPORT


def _answer_call_seconds(settings: Settings) -> float:
    """Return the longest one answer call may take (its timeout, or the 30 s default)."""
    timeout = settings.proactive_request_timeout_seconds
    return timeout if timeout is not None else DEFAULT_ANSWER_TIMEOUT_SECONDS


async def _answer_with_one_retry[T](
    call: Callable[[ReasoningSetting | None], Awaitable[T | None]],
    *,
    db: aiosqlite.Connection,
    settings: Settings,
    config_channel_id: int,
    message_id: int,
    freshness: AnswerFreshness | None,
) -> _AnswerAttempts[T]:
    """Make the answer call, and once more if the first failed in a retryable way.

    Parameters
    ----------
    call
        Makes one answer call, already wrapped in the posting deadline; its
        argument is the reasoning level to send (None = the configured one).
    db
        Open database connection: the retry is counted on the slot first.
    settings
        Loaded configuration: PROACTIVE_ANSWER_RETRIES,
        PROACTIVE_RETRY_REASONING, the deadlines.
    config_channel_id, message_id
        The slot the calls run under.
    freshness
        The conversation's watch; a stale answer is not retried.

    Returns
    -------
    _AnswerAttempts
        The result and the last call's trace. A call past its deadline is a
        None result with the TIMEOUT label (silence), never an exception.

    Notes
    -----
    At most two calls, never a loop. The retry runs only when (1) retries are
    on, (2) the first failure was a cut-off or a transport error, (3) the
    conversation has not moved on and a whole second call still fits before
    the posting deadline, and (4) the retry was counted on the slot's row
    (`record_extra_answer_call`), so the spend is recorded before it happens.
    """
    result, first_trace = await _one_answer_call(call, None)
    if result is not None or settings.proactive_answer_retries < 1:
        return _AnswerAttempts(result=result, trace=first_trace)
    if not _worth_a_retry(first_trace):
        return _AnswerAttempts(result=None, trace=first_trace)
    room = answer_deadline_seconds(settings) - _answer_call_seconds(settings)
    if freshness is not None and freshness.stale_reason(deadline_seconds=room) is not None:
        return _AnswerAttempts(result=None, trace=first_trace)
    try:
        granted = await record_extra_answer_call(
            db, channel_id=config_channel_id, message_id=message_id, now=utc_now(), budget=settings
        )
    except BudgetExhausted:
        return _AnswerAttempts(result=None, trace=first_trace, delivery_stop="retry_budget")
    # A human reply or the deadline may have won while waiting for SQLite.
    # Keep the conservative reservation, but never start a known stale call.
    if not granted or (
        freshness is not None and freshness.stale_reason(deadline_seconds=room) is not None
    ):
        return _AnswerAttempts(result=None, trace=first_trace)
    logger.info(
        "Retrying a proactive answer call once (%s)",
        "cut off" if first_trace.cut_off else "transport failure",
    )
    result, second_trace = await _one_answer_call(call, settings.proactive_retry_reasoning or None)
    return _AnswerAttempts(
        result=result,
        trace=second_trace,
        first_failure_kind="cut_off" if first_trace.cut_off else "transport",
    )


async def _one_answer_call[T](
    call: Callable[[ReasoningSetting | None], Awaitable[T | None]],
    reasoning: ReasoningSetting | None,
) -> tuple[T | None, FailureTrace]:
    """Make one answer call and return its result with its own failure trace.

    Returns
    -------
    tuple
        The result (None on any failure) and the trace; a call past its
        deadline is (None, a TIMEOUT trace).
    """
    with capture_call_failure() as trace:
        try:
            result = await call(reasoning)
        except TimeoutError:
            trace.label = FailureLabel.TIMEOUT
            trace.cut_off = False
            result = None
    return result, trace


def _log_deadline_passed(channel: object, settings: Settings) -> None:
    """Log that the answer call ran past PROACTIVE_REQUEST_TIMEOUT_SECONDS."""
    logger.warning(
        "Proactive answer withheld in channel %s: the answer call ran past its "
        "%.0f-second deadline (PROACTIVE_REQUEST_TIMEOUT_SECONDS)",
        getattr(channel, "id", "<unknown>"),
        _answer_call_seconds(settings),
    )


def _build_proactive_embed(
    result: SynthesisResult, facts: list[Fact], locale: str
) -> discord.Embed:
    """Build the visibly-distinct embed for an unsolicited proactive answer.

    Distinguishable from a /lyvure-ask reply three ways, all localized: a
    coloured embed (ask replies have none), an author line framing it as Lyvure
    volunteering information, and a footer stating it was automatic and how to
    turn it off. Server members must be able to tell at a glance that nobody
    asked Lyvure this -- it spoke up on its own.
    """
    # The same escaping as the card look: a link in the answer is never
    # clickable, in a message nobody asked Lyvure for least of all.
    embed = discord.Embed(
        description=legacy_answer_markdown(result.answer), color=_PROACTIVE_EMBED_COLOR
    )
    embed.set_author(name=t("proactive_reply_label", locale))

    cited_facts = [fact for fact in facts if fact.id in result.used_fact_ids]
    if cited_facts:
        links = "\n".join(source_link(fact) for fact in cited_facts)
        embed.add_field(name=t("ask_sources_label", locale), value=links, inline=False)

    embed.set_footer(text=t("proactive_reply_footer", locale))
    return embed


async def _respond_in_v2(
    message: discord.Message,
    *,
    db: aiosqlite.Connection,
    settings: Settings,
    synthesis_facts: list[Fact],
    locale: str,
    proactive_model: str,
    freshness: AnswerFreshness | None,
    question: str,
    config_channel_id: int,
    slot: PostReservation | None,
) -> ProactiveResponseOutcome:
    """Trigger 2 in the v2 answer format: the same hard code-gate, an answer card.

    Parameters
    ----------
    message
        The message that cleared the gate.
    question
        Its text as it goes into the prompt (`question_text`).
    db
        Open database connection, for the channel re-check.
    settings
        Loaded configuration: the checker and the card style.
    synthesis_facts
        The retrieved facts plus their links.
    locale
        The guild's locale.
    proactive_model
        The resolved proactive model. It is sent with its own PROACTIVE_*
        route, never the ANSWER_V2_* one, which describes ANSWER_V2_MODEL;
        the check is sent with its own route, since both triggers use the
        same checker.
    freshness
        The caller's watch over the conversation; None skips the freshness
        check (direct callers, tests).
    config_channel_id
        The channel whose proactive switch governs this message (the thread's
        parent when threads are followed).

    Returns
    -------
    ProactiveResponseOutcome
        What happened; never raises for an expected failure.

    Notes
    -----
    The order is the legacy one: synthesis, the model's own verdict, the check,
    the channel re-check, the freshness check, the post. A refused or failed
    check is silence and a WARNING, as in the legacy format; an answer call
    past its deadline is silence and a WARNING. Every post disables mentions.
    """
    channel = message.channel
    clock = await asyncio.to_thread(
        AnswerTime.read, question, message.created_at, synthesis_facts, original=message.content
    )
    if clock.target.directive or unsolicited_aside(question):
        return _ended(SynthesisOutcome.NOT_A_REQUEST)
    synthesis_facts = clock.select(synthesis_facts)
    if not synthesis_facts:
        logger.info("Proactive answer withheld without applicable evidence")
        reason = "date_gap" if clock.target.bounded or clock.target.ambiguous else None
        return _ended(SynthesisOutcome.NO_FACTS, delivery_stop=reason)
    if (stale := _stale(freshness, settings, channel)) is not None:
        return _ended(stale)

    def answer_call(reasoning: ReasoningSetting | None) -> Awaitable[ContractAnswer | None]:
        return _within_deadline(
            synthesize_contract_answer(
                synthesis_facts,
                question,
                locale,
                model=proactive_model,
                settings=settings,
                extra_body=_proactive_route(settings, proactive_model, reasoning=reasoning),
                # P5: the proactive variant of the contract -- the model first
                # says what the message is, and only a sincere request may be
                # answered (ContractAnswer.answers_unprompted); it is told the
                # posting date so a fact about a date already past is not
                # offered as current.
                proactive_posted_at=message.created_at,
                clock=clock,
                max_output_tokens=settings.proactive_max_output_tokens,
                timeout_seconds=settings.proactive_request_timeout_seconds,
            ),
            settings,
        )

    attempts = await _answer_with_one_retry(
        answer_call,
        db=db,
        settings=settings,
        config_channel_id=config_channel_id,
        message_id=message.id,
        freshness=freshness,
    )
    answer = attempts.result
    if answer is None:
        if attempts.trace.label is FailureLabel.TIMEOUT:
            _log_deadline_passed(channel, settings)
        return attempts.ended(SynthesisOutcome.CALL_FAILED, trace=attempts.trace)
    if clock.conflicting_sources(answer.used_fact_ids):
        return attempts.ended(SynthesisOutcome.CONFLICT, answers_question=answer.answers_question)
    if not answer.answers_unprompted:
        return attempts.ended(_v2_refusal(answer), answers_question=answer.answers_question)
    if clock.missing_requested_detail(
        question, answer.used_fact_ids, answer.not_covered_topics, answer.lead
    ):
        return attempts.ended(SynthesisOutcome.DECLINED, answers_question=answer.answers_question)

    guild = message.guild
    assert guild is not None  # only reached for a guild message
    facts_by_id = {fact.id: fact for fact in synthesis_facts}
    card = build_answer_card(
        answer,
        synthesis_facts,
        question=question,
        locale=locale,
        channel_names=fact_channel_names(
            guild, {facts_by_id[fact_id].channel_id for fact_id in answer.used_fact_ids}
        ),
        proactive=True,
    )
    assert card.checked_lead is not None  # always set on an answer card
    if (stale := _stale(freshness, settings, channel)) is not None:
        return attempts.ended(stale, answers_question=answer.answers_question)
    with capture_call_failure() as check_trace:
        grounding = await verify_answer_v2(
            build_statements(
                card.checked_lead,
                [(point.text, point.fact_ids) for point in card.checked_points],
                card.cited_fact_ids,
            ),
            [facts_by_id[fact_id] for fact_id in card.cited_fact_ids],
            settings=settings,
            timeout_seconds=PROACTIVE_GROUNDING_TIMEOUT_SECONDS,
            clock=clock,
            locale=locale,
        )
    if grounding is not GroundingOutcome.GROUNDED:
        logger.warning(
            "Proactive answer withheld in channel %s: v2 answer check returned %s",
            getattr(channel, "id", "<unknown>"),
            grounding.value,
        )
        return attempts.ended(
            _check_outcome(grounding),
            answers_question=answer.answers_question,
            trace=check_trace if grounding is not GroundingOutcome.UNGROUNDED else None,
        )

    guard = _DeliveryGuard(
        db,
        settings,
        message,
        config_channel_id,
        freshness,
        [facts_by_id[fact_id] for fact_id in card.cited_fact_ids],
        slot,
    )
    if not await guard.ready():
        assert guard.stop is not None
        return attempts.ended(
            guard.stop, delivery_stop=guard.reason, answers_question=answer.answers_question
        )

    card = with_answer_labels(
        card,
        locale=locale,
        ai_label=settings.ai_label_enabled,
        privacy_line=settings.privacy_info_enabled,
    )
    try:
        if settings.answer_card_style is CardStyle.CONTAINER and components_v2_available():
            await discord_step(
                channel.send(
                    view=card_to_layout_view(card), allowed_mentions=discord.AllowedMentions.none()
                )
            )
        else:
            await discord_step(
                channel.send(
                    embed=card_to_embed(card), allowed_mentions=discord.AllowedMentions.none()
                )
            )
    except Exception as exc:
        logger.error("Proactive post unconfirmed (%s)", type(exc).__name__)
        return attempts.ended(
            SynthesisOutcome.SEND_FAILED, answers_question=answer.answers_question
        )
    return attempts.ended(SynthesisOutcome.POSTED, answers_question=answer.answers_question)


def _v2_refusal(answer: ContractAnswer) -> SynthesisOutcome:
    """Return why a v2 answer may not be posted unprompted (`answers_unprompted` is false)."""
    if answer.message_kind not in (None, ProactiveMessageKind.SINCERE_REQUEST):
        return SynthesisOutcome.NOT_A_REQUEST
    if answer.has_relation(RelationKind.SAME_DETAIL_CONFLICT) or answer.has_relation(
        RelationKind.UNCLEAR_IF_SAME
    ):
        return SynthesisOutcome.CONFLICT
    if not answer.answers_question:
        return SynthesisOutcome.DECLINED
    return SynthesisOutcome.UNCITED


def _check_outcome(grounding: GroundingOutcome) -> SynthesisOutcome:
    """Return the trail's outcome for a check that did not pass the answer."""
    if grounding is GroundingOutcome.UNGROUNDED:
        return SynthesisOutcome.CHECK_REFUSED
    return SynthesisOutcome.CHECK_FAILED


def question_text(content: str, settings: Settings) -> str:
    """Return a member's message as it may enter a proactive prompt.

    Parameters
    ----------
    content
        The message text as Discord delivered it.
    settings
        Loaded configuration.

    Returns
    -------
    str
        `content` unchanged with PLAN_TIERS_ENABLED off (exactly the text used
        before Stufe 6a); with it on, cut to PLAN_MESSAGE_PROMPT_CHARS without
        splitting a character (lyvure.plans.text_limit), because the cost ceiling
        of one answer depends on its prompt's size.
    """
    if not settings.plan_tiers_enabled:
        return content
    return cut_message(content, settings.plan_message_prompt_chars)


async def respond_with_synthesis(
    message: discord.Message,
    *,
    db: aiosqlite.Connection,
    model: TextEmbedding,
    settings: Settings,
    freshness: AnswerFreshness | None = None,
    config_channel_id: int | None = None,
    slot: PostReservation | None = None,
) -> ProactiveResponseOutcome:
    """Synthesize an answer for an already-eligible message and post it, if confident.

    Parameters
    ----------
    message
        The message that cleared the gate.
    db
        Open database connection.
    model
        The loaded embedding model.
    settings
        Loaded configuration: which model to use, and whether one is configured
        at all.
    freshness
        The listener's watch over the conversation since the grace period
        ended (lyvure.proactive.grace.AnswerWatch); None skips the freshness
        check.
    config_channel_id
        The channel whose proactive switch is re-checked before the post; None
        means the message's own channel.

    Returns
    -------
    ProactiveResponseOutcome
        What happened, for the caller to record onto the message's trail. Never
        raises for an expected failure -- missing config, empty facts, a failed
        LLM call, a rejected post -- so the caller's single record path always
        runs.

    Notes
    -----
    Called only behind the gate's ELIGIBLE verdict, by which point a budget slot
    has already been spent for this message, whatever happens next.

    The order of checks is the hard code-gate documented at module level:
    configured -> facts still present -> synthesis succeeded (within its
    deadline) -> model confident and cited -> channel still enabled ->
    conversation still fresh -> post.
    """
    guild = message.guild
    assert guild is not None  # only reached for a guild message (see should_classify)
    channel = message.channel
    if config_channel_id is None:
        config_channel_id = channel.id

    if not settings.is_llm_configured(ModelComponent.PROACTIVE):
        # Proactive relief is not operational here: no funded LLM. The eligible
        # message already spent a budget slot (bounded by the daily cap, no
        # money, no post), and it shows in the debug trail as ELIGIBLE with
        # synthesis_outcome not_configured -- exactly the signal a moderator
        # needs that a channel was enabled but no model is configured.
        return _ended(SynthesisOutcome.NOT_CONFIGURED)

    # PROACTIVE_SIMILARITY_THRESHOLD, not the direct-query SIMILARITY_THRESHOLD.
    # Through Phase 2b-3 this filtered on the latter (0.40) while the gate that
    # authorized the call used the former (0.30), and the mismatch was a live
    # defect rather than a stylistic one: any message whose best fact scored
    # between the two bars was granted an escalation slot upstream and then
    # found nothing to answer from here -- a spent slot, permanent silence, and
    # a trail row indistinguishable from a failed LLM call. Measured at 45 of
    # 580 cases on the Phase 2b-2 corpus, so roughly one eligible message in
    # eight. Trigger 2 now uses one bar end to end, which is what makes the
    # gate's verdict mean what it says.
    #
    # Bounded explicitly rather than by find_similar_facts' default: for an
    # unprompted call the number of facts entering the prompt is a cost ceiling
    # (see SYNTHESIS_FACT_LIMIT), and a ceiling should be stated where it is
    # relied upon.
    question = question_text(message.content, settings)
    results = await find_similar_facts(
        db, model, guild_id=guild.id, query=question.strip(), top_k=SYNTHESIS_FACT_LIMIT
    )
    relevant_facts = [
        fact for fact, score in results if score >= settings.proactive_similarity_threshold
    ]
    if not relevant_facts:
        # The knowledge model moved between the gate and here (a fact was
        # superseded, say). No basis to answer; stay silent.
        return _ended(SynthesisOutcome.NO_FACTS)

    # Link expansion, identical to /lyvure-ask's -- one mechanism, two triggers,
    # per CLAUDE.md. Placed strictly AFTER the emptiness check above, which is
    # what keeps it out of the gate's business: a message that found no fact of
    # its own still posts nothing, so a link can widen an answer Lyvure was
    # already going to give but can never authorize one it wasn't. Nothing here
    # touches the budget either -- the escalation slot was spent upstream, and
    # this adds facts to one prompt, not a second call.
    synthesis_facts = await expand_with_linked_facts(db, guild_id=guild.id, facts=relevant_facts)
    # No settings query for ordinary chat, disabled models or an empty retrieval.
    locale = await guild_locale(
        db, guild_id=guild.id, preferred=getattr(guild, "preferred_locale", None)
    )

    # Retrieval can yield to another gateway dispatch after the grace timer.
    if (stale := _stale(freshness, settings, channel)) is not None:
        return _ended(stale)
    proactive_model = settings.resolve_model(ModelComponent.PROACTIVE)
    assert proactive_model is not None  # guaranteed by is_llm_configured() above
    if settings.proactive_answer_format is AnswerFormat.V2:
        # Ships dark (PROACTIVE_ANSWER_FORMAT defaults to legacy); see
        # _respond_in_v2 and this module's docstring.
        return await _respond_in_v2(
            message,
            db=db,
            settings=settings,
            synthesis_facts=synthesis_facts,
            locale=question_locale(question, locale),
            proactive_model=proactive_model,
            freshness=freshness,
            question=question,
            config_channel_id=config_channel_id,
            slot=slot,
        )

    def answer_call(reasoning: ReasoningSetting | None) -> Awaitable[SynthesisResult | None]:
        return _within_deadline(
            synthesize_answer(
                synthesis_facts,
                question,
                locale,
                model=proactive_model,
                question_channel_name=channel_display_name(channel, channel.id),
                question_asked_at=message.created_at,
                fact_channel_names=fact_channel_names(
                    guild, {fact.channel_id for fact in synthesis_facts}
                ),
                extra_body=_proactive_route(settings, proactive_model, reasoning=reasoning),
                timeout_seconds=settings.proactive_request_timeout_seconds,
            ),
            settings,
        )

    attempts = await _answer_with_one_retry(
        answer_call,
        db=db,
        settings=settings,
        config_channel_id=config_channel_id,
        message_id=message.id,
        freshness=freshness,
    )
    result = attempts.result
    if result is None:
        if attempts.trace.label is FailureLabel.TIMEOUT:
            _log_deadline_passed(channel, settings)
        return attempts.ended(SynthesisOutcome.CALL_FAILED, trace=attempts.trace)

    # The hard code-gate. answers_question is an additional requirement on top
    # of the numeric gates, never a substitute -- and a claim to answer with no
    # cited fact is treated as not-confident, since a confident answer that
    # draws from nothing is a contradiction.
    if not result.answers_question:
        return attempts.ended(SynthesisOutcome.DECLINED, answers_question=False)
    if not result.used_fact_ids:
        return attempts.ended(SynthesisOutcome.UNCITED, answers_question=True)

    # Against synthesis_facts, not relevant_facts, for the reason /lyvure-ask
    # states at its own copy of this line: a fact cited only because a link
    # made it available must still reach the grounding check below and the
    # source list in the embed.
    cited_facts = [fact for fact in synthesis_facts if fact.id in result.used_fact_ids]
    if {fact.id for fact in cited_facts} != set(result.used_fact_ids):
        return attempts.ended(SynthesisOutcome.UNCITED, answers_question=True)

    # The independent grounding check. It runs before the channel re-check
    # below rather than after, so the ordering stays the one the module
    # docstring states -- everything about whether the answer is FIT to post is
    # settled first, and the freshest-setting read stays the last word before
    # the send. It also means a moderator who disables the channel mid-check is
    # still obeyed either way.
    #
    # A rejection and a failure are both silence, and both are logged rather
    # than posted; see the module docstring for why Trigger 2 differs from
    # /lyvure-ask here. The escalation slot stays spent, the same documented
    # direction every other refusal on this path takes.
    if (stale := _stale(freshness, settings, channel)) is not None:
        return attempts.ended(stale, answers_question=result.answers_question)
    with capture_call_failure() as check_trace:
        grounding = await verify_answer_grounded(
            answer=result.answer,
            cited_facts=cited_facts,
            settings=settings,
            timeout_seconds=PROACTIVE_GROUNDING_TIMEOUT_SECONDS,
        )
    if grounding in (GroundingOutcome.UNGROUNDED, GroundingOutcome.CHECK_FAILED):
        logger.warning(
            "Proactive answer withheld in channel %s: grounding check returned %s",
            getattr(channel, "id", "<unknown>"),
            grounding.value,
        )
        return attempts.ended(
            _check_outcome(grounding),
            answers_question=result.answers_question,
            trace=check_trace if grounding is GroundingOutcome.CHECK_FAILED else None,
        )

    guard = _DeliveryGuard(db, settings, message, config_channel_id, freshness, cited_facts, slot)
    if not await guard.ready():
        assert guard.stop is not None
        return attempts.ended(
            guard.stop, delivery_stop=guard.reason, answers_question=result.answers_question
        )

    if settings.proactive_look is MessageLook.CARD:
        card = with_answer_labels(
            build_legacy_answer_card(
                result.answer,
                cited_facts,
                question=None,
                locale=locale,
                channel_names=fact_channel_names(
                    getattr(channel, "guild", None), {fact.channel_id for fact in cited_facts}
                ),
                proactive=True,
            ),
            locale=locale,
            ai_label=settings.ai_label_enabled,
            privacy_line=settings.privacy_info_enabled,
        )
        try:
            await discord_step(
                send_card_to_channel(
                    channel, card, style=settings.answer_card_style, can_fallback=guard.ready
                )
            )
            if guard.stop is not None:
                return attempts.ended(
                    guard.stop, delivery_stop=guard.reason, answers_question=result.answers_question
                )
        except Exception as exc:
            logger.error("Proactive post unconfirmed (%s)", type(exc).__name__)
            return attempts.ended(
                SynthesisOutcome.SEND_FAILED, answers_question=result.answers_question
            )
        return attempts.ended(SynthesisOutcome.POSTED, answers_question=result.answers_question)

    embed = label_legacy_embed(
        _build_proactive_embed(result, synthesis_facts, locale),
        locale=locale,
        ai_label=settings.ai_label_enabled,
        privacy_line=settings.privacy_info_enabled,
    )
    try:
        await discord_step(channel.send(embed=embed))
    except Exception as exc:
        # A post can fail for reasons entirely outside Lyvure's control: the
        # channel was deleted, send permissions were revoked, Discord returned
        # an error. Fail closed -- no post recorded -- and let the caller record
        # the outcome. CancelledError is a BaseException and still propagates.
        logger.error("Proactive post unconfirmed (%s)", type(exc).__name__)
        return attempts.ended(
            SynthesisOutcome.SEND_FAILED, answers_question=result.answers_question
        )

    return attempts.ended(SynthesisOutcome.POSTED, answers_question=result.answers_question)
