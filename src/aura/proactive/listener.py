"""The passive on_message path: gate it, record it, and -- when confident -- answer.

This is where Phase 2a-3 closed the loop, and where Phase 2b-1 inserts one more
step into it. Each qualifying message in a proactive-enabled channel goes
through the full gate (see aura.proactive.gate), its decision trail is written
to the diagnostic table, and a message the gate finds ELIGIBLE now waits out a
grace period (see aura.proactive.grace) before being handed to the responder
(see aura.proactive.responder), which is the only thing here that spends money
or posts -- and only when its own hard code-gate agrees.

The pipeline order is deliberate:
  0. should_classify -- is this human guild text at all? (pure, free)
  0.5. grace-period cancellation notice -- could this message be a different
     human answering someone else's still-pending question in this channel?
     An in-memory dict lookup, unconditional and free, so it runs before any
     other gate and regardless of what this message's own pipeline decides.
  1. channel-enabled -- has a moderator opted this channel in? THE cheapest
     gate among the ones that cost a DB read, so a disabled channel incurs
     zero further computation: no embedding inference, no fact scan, no
     diagnostic write.
  2. the staged gate -- question-likeness, fact confidence, budget (free/local
     until the slot claim), recorded as a trail.
  2.5. the grace period -- behind the ELIGIBLE verdict, with the escalation
     slot already spent: wait for a human to answer first, then recheck
     freshness before ever reaching Stage 3.
  3. the responder -- paid synthesis + self-assessment + public post.

The filtering half is a pure predicate (should_classify) rather than inline
conditions, so every exclusion is independently testable without a Discord
connection, per CLAUDE.md's testing principle.
"""

from __future__ import annotations

import logging
import unicodedata
from datetime import datetime

import aiosqlite
import discord
from fastembed import TextEmbedding

from aura.billing import PlanGate
from aura.billing.plan_gate import tiers_on
from aura.config import Settings
from aura.db.connection import utc_now
from aura.db.proactive_channel_config import is_channel_enabled
from aura.db.proactive_intake import IntakeReason
from aura.db.proactive_signals import (
    GracePeriodOutcome,
    record_signal,
    update_grace_outcome,
    update_synthesis_outcome,
)
from aura.db.proactive_state import (
    is_still_freshest_escalation,
    mark_escalation_stood_down,
)
from aura.embeddings import message_embeddings
from aura.plans.answers import (
    PostReservation,
    ProactiveAllowance,
    proactive_allowance,
    proactive_answer_allowed,
)
from aura.plans.notices import report_usage
from aura.proactive.channels import governing_channel_id, thread_parent_id
from aura.proactive.gate import ProactiveGateConfig, evaluate_message
from aura.proactive.grace import GraceRegistry, GraceWaitOutcome
from aura.proactive.intake import IntakeCounter
from aura.proactive.question_detector import QuestionDetector
from aura.proactive.responder import (
    ProactiveResponseOutcome,
    question_text,
    respond_with_synthesis,
)

logger = logging.getLogger(__name__)

# Everything else Discord sends through this event is text Discord itself
# wrote -- join notices, pin notifications, boost announcements, thread
# creation, call updates -- not a member asking anything.
_CLASSIFIABLE_MESSAGE_TYPES = frozenset({discord.MessageType.default, discord.MessageType.reply})

# Unicode general categories that render as nothing. Cf is the one that
# matters in practice (zero-width space/joiner, bidi marks, BOM); Cc and the
# three separator categories are included because they are equally invisible
# and equally cheap to exclude. Kept as a duplicate of
# aura.extraction.pipeline._INVISIBLE_CATEGORIES rather than a shared
# constant -- see should_classify's docstring for why the two paths do not
# share code.
_INVISIBLE_CATEGORIES = frozenset({"Cf", "Cc", "Zs", "Zl", "Zp"})


def _has_visible_content(content: str) -> bool:
    """Whether content contains at least one character a human could actually read.

    str.strip() is not enough: it removes whitespace as Python defines it,
    which does NOT include the Unicode format characters (category Cf) a
    Discord message can be composed entirely of -- zero-width space,
    zero-width joiner, the bidi marks, the byte-order mark.
    `"\\u200b\\u200b".strip()` is still truthy, so a message nobody can see
    would otherwise reach the question detector.

    Identical in behaviour and reasoning to
    aura.extraction.pipeline._has_visible_content, found and fixed there in
    Phase 3a-2's adversarial pass (reports/phase-3a-2.txt Section 10), which
    flagged this exact gap here as real but out of that sub-phase's scope.
    Duplicated rather than imported for the same reason should_classify as a
    whole is a duplicate of should_extract -- see should_classify's
    docstring.
    """
    return any(
        not character.isspace() and unicodedata.category(character) not in _INVISIBLE_CATEGORIES
        for character in content
    )


def _human_post(message: discord.Message) -> bool:
    """Accept human guild posts and replies, including those without text."""
    return (
        message.guild is not None
        and not message.author.bot
        and message.webhook_id is None
        and message.interaction_metadata is None
        and message.type in _CLASSIFIABLE_MESSAGE_TYPES
    )


def should_classify(message: discord.Message) -> bool:
    """Report whether a message is human-written guild text worth scoring.

    Parameters
    ----------
    message
        The incoming Discord message.

    Returns
    -------
    bool
        True only for guild text written by a human that carries at least one
        visible character. Every exclusion is a rule about the message itself.

    Notes
    -----
    Pure and side-effect free, and deliberately independent of any client state,
    so each exclusion can be verified on its own.
    """
    # Attachment-only, sticker-only, or embed-only messages carry no text to
    # score. Whitespace-only content is the same case wearing a disguise --
    # and so, per _has_visible_content, is content built entirely from
    # Unicode format characters that render as nothing.
    return _human_post(message) and _has_visible_content(message.content)


def _log_reference(message: discord.Message) -> str:
    """Best-effort "channel/message" identifier for a log line, safe on a broken message.

    Called only from the failure path below, where raising would defeat the
    very guarantee that path exists to provide. On the installed discord.py
    every attribute it reads is a plain slot that cannot raise -- but a
    "never raises" contract that depends on a third-party library's internal
    storage choice is not one this project gets to claim, so it is made true
    here instead of assumed.
    """
    try:
        return f"{message.channel.id}/{message.id}"
    except Exception:
        return "<unidentifiable message>"


async def handle_message(
    message: discord.Message,
    *,
    db: aiosqlite.Connection,
    detector: QuestionDetector,
    model: TextEmbedding,
    config: ProactiveGateConfig,
    settings: Settings,
    grace_registry: GraceRegistry,
    plan_gate: PlanGate,
    intake: IntakeCounter | None = None,
) -> None:
    """Run message through the full proactive pipeline, recording and (if confident) answering.

    Parameters
    ----------
    message
        The incoming Discord message.
    db
        Open database connection.
    detector
        The question detector, built once at startup.
    model
        The loaded embedding model.
    config
        The gate's thresholds.
    settings
        Loaded configuration.
    grace_registry
        Tracks the in-flight grace period for each channel.
    plan_gate
        Decides whether each guild may use this Pro trigger.
    intake
        Counts what happened to each human guild message before the gate
        (aura.db.proactive_intake); None counts nothing.

    Returns
    -------
    None

    Notes
    -----
    Catches every exception on purpose, and catches it around the filtering
    and the channel-enabled gate as well as the evaluation and the response.
    This runs on every message in every channel Aura can see, so one malformed
    message, one embedding failure, one busy database or one failed post must
    degrade into a log line -- never into an exception travelling back up
    through the gateway's event dispatch. discord.py would log an unhandled
    exception here rather than drop the connection, but "the framework probably
    survives it" is exactly the grey area CLAUDE.md rules out.

    The failure direction matters and is deliberate: an exception anywhere in
    here means the gate fails closed -- a broken evaluation can never authorize
    spending, and a broken response never posts. The escalation slot is claimed
    atomically inside the gate and is never refunded, so a crash after it is
    claimed spends the slot rather than reopening it (the conservative
    direction for a spend limit).

    asyncio.CancelledError inherits from BaseException, not Exception, so a
    shutdown cancelling this task still propagates as it should.
    """
    try:
        if not should_classify(message):
            # A human reply can be a screenshot or a voice note. Never
            # classify the file, but give its sender the conversation.
            if (
                message.type is discord.MessageType.reply
                and _human_post(message)
                and (message.attachments or message.stickers)
            ):
                grace_registry.notice_human_message(
                    channel_id=message.channel.id,
                    author_id=message.author.id,
                    message_id=message.id,
                )
            return

        assert message.guild is not None  # guaranteed by should_classify

        # Classifying, checking eligibility and persisting outcomes all await.
        # Keep the registration across every one of these boundaries.
        with (
            message_embeddings(message),
            grace_registry.observe(
                channel_id=message.channel.id,
                asker_id=message.author.id,
                message_id=message.id,
            ) as owner,
        ):
            if not owner:
                return
            now = utc_now()
            try:
                config_channel_id = await _admitted_channel(
                    message, db=db, settings=settings, plan_gate=plan_gate, intake=intake, now=now
                )
            finally:
                if intake is not None:
                    await intake.flush_if_due(db, now=now)
            if config_channel_id is None:
                return

            decision = await evaluate_message(
                db,
                model,
                detector,
                guild_id=message.guild.id,
                # The governing channel, not the thread: a followed thread shares
                # its parent's cooldown, so following threads cannot multiply how
                # often Aura speaks up in one channel.
                channel_id=config_channel_id,
                message_id=message.id,
                content=question_text(message.content, settings),
                config=config,
                # One clock read for the whole decision, taken here rather than
                # inside the gate so the cooldown cutoff and the daily-cap day key
                # are derived from the same instant -- two reads could straddle
                # midnight and file a row under one day using another day's window.
                now=utc_now(),
            )

            # Record the gate trail immediately, BEFORE the seconds-long synthesis
            # call. If synthesis later fails or a redelivered duplicate arrives
            # while it runs, the ELIGIBLE trail is already on the row and cannot be
            # overwritten by a DUPLICATE_DELIVERY artefact (see
            # update_synthesis_outcome).
            await record_signal(
                db,
                guild_id=message.guild.id,
                channel_id=message.channel.id,
                message_id=message.id,
                decision=decision,
            )

            if decision.would_escalate:
                # Behind the ELIGIBLE verdict only, and behind a slot that has
                # already been spent: wait out the grace period, then hand off to
                # the responder if nothing stood it down, then record what it
                # decided onto the same trail row so the full decision -- gate,
                # grace period AND synthesis -- is visible to a moderator.
                slot = (
                    PostReservation(db, plan_gate, settings, message.guild.id)
                    if tiers_on(plan_gate)
                    else None
                )
                try:
                    outcome = await _wait_then_respond(
                        message,
                        db=db,
                        model=model,
                        settings=settings,
                        grace_registry=grace_registry,
                        plan_gate=plan_gate,
                        config_channel_id=config_channel_id,
                        slot=slot,
                    )
                except BaseException:
                    # An interrupted external send has an unknown outcome.
                    if slot is not None and not slot.handed_off:
                        await slot.finish(posted=False)
                    raise
                if slot is not None:
                    await slot.finish(posted=outcome.posted)
                if not outcome.posted:
                    # Stufe 6g: a silence interrupts nobody, so it holds the
                    # channel only for the silent cooldown. Marked before the
                    # diagnostic update, and never for a post.
                    await mark_escalation_stood_down(
                        db, channel_id=config_channel_id, message_id=message.id, now=utc_now()
                    )
                await update_synthesis_outcome(
                    db,
                    channel_id=message.channel.id,
                    message_id=message.id,
                    answers_question=outcome.answers_question,
                    posted=outcome.posted,
                    outcome=outcome.outcome,
                    call_failure_kind=outcome.call_failure_kind,
                    call_cut_off=outcome.call_cut_off,
                    answer_retried=outcome.answer_retried,
                    first_failure_kind=outcome.first_failure_kind,
                    delivery_stop=outcome.delivery_stop,
                )
                if outcome.posted:
                    if slot is not None and slot.reserved_at is not None:
                        # Sending can finish after a UTC month boundary.
                        await report_usage(db, plan_gate, message.guild, now=slot.reserved_at)
                    logger.info(
                        "Aura posted a proactive answer to message %s", _log_reference(message)
                    )
    except Exception:
        logger.exception("Proactive pipeline failed for message %s", _log_reference(message))


_ALLOWANCE_REASONS: dict[ProactiveAllowance, IntakeReason] = {
    ProactiveAllowance.PLAN_EXCLUDES: IntakeReason.PLAN_EXCLUDES,
    ProactiveAllowance.COST_BRAKE: IntakeReason.COST_BRAKE,
    ProactiveAllowance.MONTHLY_QUOTA: IntakeReason.MONTHLY_QUOTA,
    ProactiveAllowance.CHECK_FAILED: IntakeReason.CHECK_FAILED,
}


async def _admitted_channel(
    message: discord.Message,
    *,
    db: aiosqlite.Connection,
    settings: Settings,
    plan_gate: PlanGate,
    intake: IntakeCounter | None,
    now: datetime,
) -> int | None:
    """Return the governing channel's ID when the message may go to the gate, else None.

    Parameters
    ----------
    message
        A message `should_classify` accepted.
    db
        Open database connection.
    settings
        Loaded configuration.
    plan_gate
        The plan gate.
    intake
        The pre-gate counter; None counts nothing.
    now
        Timezone-aware moment of this decision.

    Returns
    -------
    int or None
        The ID of the channel whose switch governs the message (its own, or a
        followed thread's parent), or None when the message stops here. Every
        outcome is counted on `intake` under exactly one reason.

    Notes
    -----
    The channel switch comes first and is the cheapest gate that costs a DB
    read: a channel no moderator opted in stops here, before any embedding
    inference, fact scan or diagnostic write. The plan comes second (Phase 4c,
    Stufe 6a): proactive relief is a Pro trigger, checked before any embedding
    or budget claim, so a paused guild costs one lookup. The grace-period
    notice in the caller deliberately runs before both: a human answer must
    stand down a pending answer whatever this channel or plan says.
    """
    assert message.guild is not None  # guaranteed by should_classify
    guild_id = message.guild.id

    def count(reason: IntakeReason) -> None:
        if intake is not None:
            intake.note(guild_id, reason, now=now)

    config_channel_id = governing_channel_id(
        message.channel, follow_threads=settings.proactive_follow_threads
    )
    if config_channel_id is None:
        # A thread that is not followed. Counted as a lost thread message only
        # when its parent is switched on; anything else is an ordinary
        # switched-off channel.
        parent_id = thread_parent_id(message.channel)
        parent_on = parent_id is not None and await is_channel_enabled(db, channel_id=parent_id)
        count(IntakeReason.THREAD_NOT_FOLLOWED if parent_on else IntakeReason.CHANNEL_OFF)
        return None
    if not await is_channel_enabled(db, channel_id=config_channel_id):
        count(IntakeReason.CHANNEL_OFF)
        return None

    if not tiers_on(plan_gate):
        if not plan_gate.allows_pro(guild_id):
            count(IntakeReason.PLAN_EXCLUDES)
            return None
    else:
        # Stufe 6a: the plan must include proactive relief (Pro, Pro Plus, the
        # trial), no cost brake may be engaged and the month's answers must be
        # below the quota -- a read; the post is what counts. Nothing is
        # posted; since 6c the pause is counted.
        allowance = await proactive_allowance(
            db, plan_gate, guild_id=guild_id, settings=settings, now=now
        )
        if allowance is not ProactiveAllowance.ALLOWED:
            count(_ALLOWANCE_REASONS[allowance])
            return None

    count(IntakeReason.CLASSIFIED)
    return config_channel_id


async def _wait_then_respond(
    message: discord.Message,
    *,
    db: aiosqlite.Connection,
    model: TextEmbedding,
    settings: Settings,
    grace_registry: GraceRegistry,
    plan_gate: PlanGate,
    config_channel_id: int | None = None,
    slot: PostReservation | None = None,
) -> ProactiveResponseOutcome:
    """Phase 2b-1's policy: wait for a human first, recheck freshness, then respond.

    Called only behind the gate's ELIGIBLE verdict, with an escalation slot
    already spent (see aura.proactive.gate) -- this function's whole job is
    deciding whether that already-paid-for chance is actually spent on a
    synthesis call or given up to a human instead. Never raises for any of
    its own outcomes (cancellation, a stale recheck); the caller's single
    record-and-log path always runs regardless of which one occurs.

    grace_period_outcome is written PENDING the instant the wait starts and
    exactly once more when it ends, mirroring the split-write pattern
    update_synthesis_outcome already uses one stage later -- see
    aura.db.proactive_signals.GracePeriodOutcome.

    P5c: the same registration keeps watching the channel from the end of the
    wait until the post, and an answer whose conversation moved on in the
    meantime is not posted (aura.proactive.grace.AnswerWatch).
    """
    assert message.guild is not None  # guaranteed by should_classify, upstream
    channel_id = message.channel.id
    if config_channel_id is None:
        config_channel_id = channel_id

    await update_grace_outcome(
        db, channel_id=channel_id, message_id=message.id, outcome=GracePeriodOutcome.PENDING
    )

    wait_outcome = await grace_registry.wait(
        channel_id=channel_id,
        asker_id=message.author.id,
        message_id=message.id,
        seconds=settings.proactive_grace_period_seconds,
    )

    if wait_outcome is GraceWaitOutcome.CANCELLED_BY_HUMAN:
        await update_grace_outcome(
            db,
            channel_id=channel_id,
            message_id=message.id,
            outcome=GracePeriodOutcome.CANCELLED_BY_HUMAN,
        )
        return ProactiveResponseOutcome(answers_question=None, posted=False)

    # The timer expired with nobody else answering. Recheck freshness before
    # spending the paid call at all -- one step earlier than
    # aura.proactive.responder's own pre-post recheck -- so a channel disabled
    # mid-wait, or a channel a newer grant has since superseded, never even
    # reaches synthesis.
    if not await _still_fresh_enough_for_synthesis(
        db,
        guild_id=message.guild.id,
        channel_id=channel_id,
        message_id=message.id,
        plan_gate=plan_gate,
        settings=settings,
        config_channel_id=config_channel_id,
    ):
        await update_grace_outcome(
            db,
            channel_id=channel_id,
            message_id=message.id,
            outcome=GracePeriodOutcome.STOOD_DOWN_ON_RECHECK,
        )
        return ProactiveResponseOutcome(answers_question=None, posted=False)

    await update_grace_outcome(
        db,
        channel_id=channel_id,
        message_id=message.id,
        outcome=GracePeriodOutcome.EXPIRED_AND_PROCEEDED,
    )
    # P5c: the grace period's watch continues while the answer is written and
    # checked, so a member answering, or the question vanishing, after the
    # grace period still stops the post (aura.proactive.grace.AnswerWatch).
    with grace_registry.watch_answer(
        channel_id=channel_id, asker_id=message.author.id, message_id=message.id
    ) as watch:
        return await respond_with_synthesis(
            message,
            db=db,
            model=model,
            settings=settings,
            freshness=watch,
            slot=slot,
            config_channel_id=config_channel_id,
        )


async def _still_fresh_enough_for_synthesis(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    channel_id: int,
    message_id: int,
    plan_gate: PlanGate,
    settings: Settings | None = None,
    config_channel_id: int | None = None,
) -> bool:
    """The wake-time freshness recheck, run once the grace period expires normally.

    Generalizes the same "recheck immediately before acting on delayed state"
    principle Phase 2a-3 already applied to a mid-flight /aura-config change
    (see aura.proactive.responder's own pre-post recheck) -- applied one stage
    earlier here, before the paid call rather than only before the post it
    might produce.

    Checks channel-enabled state and per-channel cooldown freshness.
    Deliberately does NOT re-check the daily cap: this message's own
    escalation slot was already granted atomically before the wait began (see
    aura.proactive.gate), the ledger it was granted against only ever grows,
    and a cap that can never be exceeded cannot retroactively un-grant a slot
    that already exists -- there is no stale state for a cap recheck to catch
    that the original atomic grant did not already rule out. What CAN go
    stale is the channel switch (hot-toggleable via /aura-config at any time)
    and, only under a misconfigured PROACTIVE_GRACE_PERIOD_SECONDS that isn't
    comfortably below PROACTIVE_COOLDOWN_SECONDS, whether a second message in
    the same channel has since earned a newer grant; both are checked here.

    Phase 4c adds the guild's plan to what can go stale during the wait: a
    subscription that ended during the grace period must not still buy the
    paid call it was granted a moment before.

    With tier limits, preflight avoids an unnecessary synthesis. The final
    handoff reserves capacity under the same writer lock as a direct question.
    """
    if settings is None or not settings.plan_tiers_enabled or not tiers_on(plan_gate):
        if not plan_gate.allows_pro(guild_id):
            return False
    elif not await proactive_answer_allowed(
        conn, plan_gate, guild_id=guild_id, settings=settings, now=utc_now()
    ):
        return False
    switch_channel_id = channel_id if config_channel_id is None else config_channel_id
    if not await is_channel_enabled(conn, channel_id=switch_channel_id):
        return False
    return await is_still_freshest_escalation(
        conn, channel_id=switch_channel_id, message_id=message_id
    )
