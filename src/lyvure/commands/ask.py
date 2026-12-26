"""/lyvure-ask: anyone can ask Lyvure a question, answered by synthesizing the server's facts.

The direct-query trigger from CLAUDE.md's knowledge model -- the one this
whole project exists to serve. Unlike every other command so far, this has
no permission gate; it's explicitly open to any member.

**Every paid answer is bounded.** A question that matches at least one fact
reserves a guild slot and its estimated operator cost together before
synthesis. When a cap or the brake says no, the asker gets a private
notice and up to three retrieved facts at no model cost.

**Which facts an answer is built from** is decided by lyvure.retrieval.hybrid:
every active fact is scored by embedding similarity (score_active_facts)
and by how much of the question's own wording it contains,
and a fact qualifies on either. A keyword, an inflected form or a compound
finds the fact that contains it even where the embedding scores it as noise.

**Two answer formats** (ANSWER_FORMAT). LEGACY, the default, is the free-text
answer of lyvure.synthesis checked by lyvure.grounding. Both paths use a
fixed notice for missing citations. V2 is the structured answer
contract (lyvure.answer_contract), checked statement by statement
(lyvure.answer_check) and sent as an answer card (lyvure.answer_card) -- and every
other reply of this command (no information, possibly related, the daily limit,
the errors) as a card of the same design. V2 ships dark: retrieval, the slot,
the caps and the free answer's rules are the same in both formats; only the
synthesis, the check and the look differ.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable
from datetime import UTC, datetime, time, timedelta
from typing import TYPE_CHECKING, Any, Final

import aiosqlite
import discord
from discord import app_commands

from lyvure.answer_card import (
    AnswerCard,
    build_answer_card,
    build_fact_list_card,
    build_notice_card,
    card_actions_view,
    card_to_embed,
    card_to_layout_view,
    card_to_plain_text,
    components_v2_available,
    label_legacy_embed,
    with_answer_labels,
)
from lyvure.answer_check import build_statements, verify_answer_v2
from lyvure.answer_contract import RelationKind, synthesize_contract_answer
from lyvure.answer_dates import AnswerTime
from lyvure.billing import PlanGate
from lyvure.billing.plan_gate import tiers_on
from lyvure.cards import build_legacy_answer_card, legacy_answer_markdown
from lyvure.commands.metadata import command_text
from lyvure.config import AnswerFormat, CardStyle, MessageLook, ModelComponent, Settings
from lyvure.cooldown_stamps import member_bucket
from lyvure.db.ask_state import AskCallOutcome, try_acquire_ask_call_slot
from lyvure.db.connection import utc_now
from lyvure.db.cross_guild_budget import BudgetExhausted
from lyvure.db.models import Fact
from lyvure.db.repository import facts_still_current
from lyvure.db.source_guard import observe
from lyvure.discord_context import channel_display_name, fact_channel_names
from lyvure.discord_transport import DISCORD_FAILURES, discord_step, temporary
from lyvure.embeddings import SYNTHESIS_FACT_LIMIT, score_active_facts
from lyvure.grounding import (
    ASK_GROUNDING_TIMEOUT_SECONDS,
    GroundingOutcome,
    verify_answer_grounded,
)
from lyvure.i18n import t
from lyvure.language import question_locale
from lyvure.links_service import expand_with_linked_facts
from lyvure.plans.answers import claim_ask_on_plan
from lyvure.plans.calendar import month_window
from lyvure.plans.notices import report_usage
from lyvure.plans.text_limit import cut_message
from lyvure.rendering import discord_timestamp, inline_fact_text, source_link
from lyvure.retrieval.hybrid import HybridRetrievalConfig, retrieve_for_question
from lyvure.synthesis import synthesize_answer
from lyvure.theme import ACCENT_COLORS, EMBED_DESCRIPTION_LIMIT, MessageKind

if TYPE_CHECKING:
    from lyvure.main import LyvureClient

logger = logging.getLogger(__name__)

# The moment a command can trigger a real, metered API call, an unthrottled
# command is a live cost-exposure problem, not a hypothetical one. This is
# a safety margin, not a tunable feature -- a plain constant, not a config
# value (the OpenRouter account's own spending cap is the outer safety net;
# this is the inner one).
_COOLDOWN_USES = 1
_COOLDOWN_SECONDS = 30.0

# A question is cut to this many characters before it is embedded and sent to
# the model. Discord lets a slash-command option carry 6,000, which made the
# question the one input of a paid call with no bound of its own; no genuine
# question about a server needs more than this.
_MAX_QUESTION_CHARS: Final = 1000

# How many retrieved facts the free, no-model answer lists. Retrieval returns
# them best match first, and three keeps the reply a pointer to the sources
# rather than a wall of text standing in for the answer it could not write.
_FREE_ANSWER_FACT_LIMIT: Final = 3

# How much of a guild ID a log line may carry: enough to tell a handful of
# guilds apart while reading the log, not enough to identify one.
_LOGGED_GUILD_ID_DIGITS: Final = 4


def _truncate(content: str, limit: int) -> str:
    """Truncate content to limit characters, appending an ellipsis if it was cut."""
    if len(content) <= limit:
        return content
    return content[: limit - 1] + "…"


def _guild_log_label(guild_id: int) -> str:
    """Return the shortened guild ID a log line may carry."""
    return f"{str(guild_id)[:_LOGGED_GUILD_ID_DIGITS]}…"


def _next_utc_midnight(now: datetime) -> datetime:
    """Return the start of the UTC day after `now` -- when every daily cap resets."""
    today = now.astimezone(UTC).date()
    return datetime.combine(today + timedelta(days=1), time(0), tzinfo=UTC)


async def _claim_paid_answer(
    db: aiosqlite.Connection,
    *,
    settings: Settings,
    plan_gate: PlanGate,
    guild_id: int,
    user_id: int,
    now: datetime,
) -> AskCallOutcome:
    """Decide whether this question may spend a paid answer, claiming the slot if so.

    Parameters
    ----------
    db
        Open database connection.
    settings
        Loaded configuration: the three caps and the operator-wide budget.
    plan_gate
        Decides whether the guild is on Pro at this moment.
    guild_id, user_id
        Who is asking, and where.
    now
        One clock read for the brake and the slot, so both see the same UTC day.

    Returns
    -------
    AskCallOutcome
        GRANTED when a slot was claimed and synthesis may run. Otherwise the
        reason it may not; a HARD-mode operator budget reports as
        GUILD_CAP_REACHED, since the asker sees the same thing either way.

    Notes
    -----
    The plan is read for each question. The daily operator budget and
    the guild's own limits are reserved together before any paid work.
    """
    if settings.plan_tiers_enabled and tiers_on(plan_gate):
        return await _claim_paid_answer_on_plan(
            db,
            settings=settings,
            plan_gate=plan_gate,
            guild_id=guild_id,
            user_id=user_id,
            now=now,
        )

    # /lyvure-ask is a Free feature: the plan only picks which cap applies, it
    # never decides whether the question is answered. The gate is an in-memory
    # view that is not supposed to fail, but if it ever did, this command must
    # keep answering (the Phase 4c audit's invariant for Free features), so a
    # failure means the smaller Free caps -- the cheaper direction -- and never
    # an error reply.
    try:
        is_pro = plan_gate.allows_pro(guild_id)
    except Exception:
        logger.exception(
            "/lyvure-ask in guild %s: the plan gate failed; using the Free caps",
            _guild_log_label(guild_id),
        )
        is_pro = False

    if is_pro:
        guild_cap, user_cap = settings.ask_daily_cap_pro, None
    else:
        guild_cap, user_cap = settings.ask_daily_cap_free, settings.ask_user_daily_cap_free

    try:
        attempt = await try_acquire_ask_call_slot(
            db,
            guild_id=guild_id,
            user_id=user_id,
            guild_cap=guild_cap,
            user_cap=user_cap,
            now=now,
            budget=settings,
        )
    except BudgetExhausted:
        return AskCallOutcome.GUILD_CAP_REACHED
    logger.info(
        "/lyvure-ask in guild %s: %s (guild %d of %d today, member %d of %s)",
        _guild_log_label(guild_id),
        attempt.outcome.value,
        attempt.guild_count,
        attempt.guild_cap,
        attempt.user_count,
        "no cap" if attempt.user_cap is None else attempt.user_cap,
    )
    return attempt.outcome


async def _claim_paid_answer_on_plan(
    db: aiosqlite.Connection,
    *,
    settings: Settings,
    plan_gate: PlanGate,
    guild_id: int,
    user_id: int,
    now: datetime,
) -> AskCallOutcome:
    """Stufe 6a's claim (PLAN_TIERS_ENABLED): the brakes, then all three ceilings in one slot.

    Parameters
    ----------
    db
        Open database connection.
    settings
        Loaded configuration.
    plan_gate
        The plan gate, with plans switched on.
    guild_id, user_id
        Who is asking, and where.
    now
        The same clock read the operator-wide brake used.

    Returns
    -------
    AskCallOutcome
        GRANTED with a slot claimed; MONTH_CAP_REACHED for the monthly quota
        or the monthly cost brake; GUILD_CAP_REACHED for the day's cap or the
        Free-wide daily brake; USER_CAP_REACHED for the member's day.

    Notes
    -----
    Fails closed: if deciding the plan, reading a brake or claiming the slot
    raises, the asker gets the free fact list (GUILD_CAP_REACHED) and no model
    is called -- never an error, never an answer nobody could account for. A
    failing plan decision already reads as the Free limits (`safe_limits_for`).
    """
    try:
        limits, attempt = await claim_ask_on_plan(
            db, plan_gate, guild_id=guild_id, user_id=user_id, settings=settings, now=now
        )
    except Exception:
        logger.exception(
            "/lyvure-ask in guild %s: the plan check failed; answering from the fact list",
            _guild_log_label(guild_id),
        )
        return AskCallOutcome.GUILD_CAP_REACHED
    logger.info(
        "/lyvure-ask in guild %s: %s (%s plan; month %s of %s, guild %d of %d today, "
        "member %d of %s)",
        _guild_log_label(guild_id),
        attempt.outcome.value,
        limits.tier.value,
        attempt.month_count,
        attempt.month_cap,
        attempt.guild_count,
        attempt.guild_cap,
        attempt.user_count,
        attempt.user_cap,
    )
    return attempt.outcome


def _free_answer_embed(
    facts: list[Fact], outcome: AskCallOutcome, locale: str, *, now: datetime
) -> discord.Embed:
    """Build the no-model reply: the limit note and the best-matching facts, with sources.

    Parameters
    ----------
    facts
        Retrieved facts, best match first, at least one. Only the first
        `_FREE_ANSWER_FACT_LIMIT` are shown.
    outcome
        Which ceiling refused the paid answer; picks the member or guild note.
    locale
        The asker's locale.
    now
        The moment of the question, for when the caps reset.

    Returns
    -------
    discord.Embed
        The note, then one line per fact: its sentence as a link to the source
        message, and the date it was recorded.

    Notes
    -----
    Each fact goes through lyvure.rendering, the same escaping the digest and
    onboarding use: a fact containing `]` cannot break out of its link label,
    and whitespace or invisible characters cannot hide one. The fact text is
    shown, never rephrased -- the answer is true by construction because it is
    only what was recorded.
    """
    return _fact_list_embed(
        _limit_note(outcome, locale, now=now),
        facts[:_FREE_ANSWER_FACT_LIMIT],
        kind=MessageKind.LIMIT,
    )


def _limit_note(outcome: AskCallOutcome, locale: str, *, now: datetime) -> str:
    """Return the note a capped question gets: which cap, and when it resets.

    Parameters
    ----------
    outcome
        Which ceiling refused the paid answer; picks the member or guild note.
    locale
        The asker's locale.
    now
        The moment of the question.

    Returns
    -------
    str
        The localized note, with the reset as a relative Discord timestamp.
    """
    if outcome is AskCallOutcome.MONTH_CAP_REACHED:
        # Stufe 6a: the monthly quota names the date it comes back. No word
        # about plans or upgrading -- this note is read by members.
        month_reset = int(month_window(now).resets_at.timestamp())
        return t("ask_limit_month_reached", locale, reset=f"<t:{month_reset}:D>")
    key = (
        "ask_limit_user_reached"
        if outcome is AskCallOutcome.USER_CAP_REACHED
        else "ask_limit_guild_reached"
    )
    reset = int(_next_utc_midnight(now).timestamp())
    return t(key, locale, reset=f"<t:{reset}:R>")


def _fact_list_embed(
    note: str, facts: list[Fact], *, kind: MessageKind = MessageKind.RELATED
) -> discord.Embed:
    """Build a no-model reply: a note, then each fact verbatim with its source and date.

    Parameters
    ----------
    note
        The localized sentence above the list.
    facts
        The facts to list, in order. Every one is shown.
    kind
        Select the related-facts or daily-limit accent.

    Returns
    -------
    discord.Embed
        The note, a blank line, then one line per fact: its sentence as a link
        to the source message and the date it was recorded, cut to Discord's
        description limit.
    """
    lines = [
        f"• [{inline_fact_text(fact.content)}]({source_link(fact)}) · "
        f"{discord_timestamp(fact.created_at)}"
        for fact in facts
    ]
    return discord.Embed(
        color=ACCENT_COLORS[kind],
        description=_truncate(note + "\n\n" + "\n".join(lines), EMBED_DESCRIPTION_LIMIT),
    )


async def _answer_delivery(operation: Awaitable[object]) -> bool:
    """Stop after an ambiguous handoff. Preserve explicit formatting refusals.

    Notes
    -----
    A channel may already contain the reply when an acknowledgement is
    lost. Only the existing HTTP 400 path may send a different format.
    """
    try:
        await discord_step(operation)
    except DISCORD_FAILURES as exc:
        if isinstance(exc, discord.HTTPException) and not temporary(exc):
            raise
        logger.error("Discord could not confirm an answer (%s)", type(exc).__name__)
        return False
    return True


async def _sources_ready(
    interaction: discord.Interaction[LyvureClient],
    sources: list[Fact],
    *,
    ephemeral: bool = False,
) -> bool:
    """Compare every source in one snapshot immediately before a send.

    A deferred public answer must be removed before the private notice.
    No database lock is held during the Discord request.
    """
    guild_id = interaction.guild_id
    db = interaction.client.db
    assert guild_id is not None and db is not None
    try:
        if await facts_still_current(db, guild_id=guild_id, facts=sources):
            return True
    except Exception as exc:
        # Both SQLite drivers may fail here. Never log inputs or driver text.
        logger.warning("/lyvure-ask evidence_check_failed (%s)", type(exc).__name__)
        key = "ask_error"
    else:
        logger.info("/lyvure-ask in guild %s: facts_changed", _guild_log_label(guild_id))
        key = "ask_facts_changed"
    if not ephemeral and not await _remove_public_deferral(interaction):
        return False
    await _answer_delivery(
        interaction.followup.send(t(key, str(interaction.locale)), ephemeral=True)
    )
    return False


async def _send_free_answer(
    interaction: discord.Interaction[LyvureClient], embed: discord.Embed, sources: list[Fact]
) -> None:
    """Send the no-model reply so that only the asker sees it.

    Parameters
    ----------
    interaction
        The deferred interaction.
    embed
        The reply built by `_free_answer_embed`.
    sources
        Facts displayed in the reply.

    Returns
    -------
    None

    Notes
    -----
    The interaction was deferred publicly, before anyone knew a cap would
    bind, and Discord turns the first followup after a defer into the deferred
    message itself -- public, whatever flag the followup carries. Deleting the
    deferred message first makes the followup a message of its own, which
    honours the ephemeral flag. Only deliver once the public deferral is gone.
    """
    if not await _remove_public_deferral(interaction):
        return
    if await _sources_ready(interaction, sources, ephemeral=True):
        await _answer_delivery(interaction.followup.send(embed=embed, ephemeral=True))


async def _remove_public_deferral(interaction: discord.Interaction[LyvureClient]) -> bool:
    """Return whether Discord can now honor a private follow-up.

    Notes
    -----
    An already removed response is safe. If its state is unknown, never
    put a member's private quota response in the deferred public slot.
    """
    try:
        await discord_step(interaction.delete_original_response())
    except discord.NotFound:
        return True
    except DISCORD_FAILURES:
        logger.warning("/lyvure-ask could not clear a deferred public response")
        return False
    return True


async def _send_card(
    interaction: discord.Interaction[LyvureClient],
    card: AnswerCard,
    *,
    style: CardStyle,
    ephemeral: bool = False,
    sources: list[Fact] | None = None,
) -> None:
    """Send a v2 card in the configured style, falling back to plain text if Discord refuses it.

    Parameters
    ----------
    interaction
        The deferred interaction.
    card
        The card to send.
    style
        ANSWER_CARD_STYLE: a classic embed or a Components V2 container.
    ephemeral
        Whether only the asker may see it (the daily-limit answer).
    sources
        Facts to revalidate before each attempt. None for a notice.

    Returns
    -------
    None

    Notes
    -----
    Every send disables mentions: an embed would not notify anyone anyway, but
    a container's text and the plain-text fallback could. A 400 from Discord
    means the card itself was refused (a limit this module did not foresee);
    the same content then goes out once more as plain text, so the asker still
    gets the answer. Any other failure propagates, as in the legacy format.
    """
    if sources is not None and not await _sources_ready(interaction, sources, ephemeral=ephemeral):
        return
    no_mentions = discord.AllowedMentions.none()
    if style is CardStyle.CONTAINER and not components_v2_available():
        logger.warning(
            "/lyvure-ask: ANSWER_CARD_STYLE=container needs discord.py 2.6 or later; "
            "sending the card as an embed"
        )
        style = CardStyle.EMBED
    # Stufe 6d: a card with source buttons carries them as a view; a card
    # without (every v2 card) is sent exactly as before.
    actions = card_actions_view(card)
    extra: dict[str, Any] = {} if actions is None else {"view": actions}
    try:
        if style is CardStyle.CONTAINER:
            await _answer_delivery(
                interaction.followup.send(
                    view=card_to_layout_view(card),
                    ephemeral=ephemeral,
                    allowed_mentions=no_mentions,
                )
            )
        else:
            await _answer_delivery(
                interaction.followup.send(
                    embed=card_to_embed(card),
                    ephemeral=ephemeral,
                    allowed_mentions=no_mentions,
                    **extra,
                )
            )
    except discord.HTTPException as exc:
        if exc.status != 400:
            raise
        logger.warning(
            "/lyvure-ask: Discord refused a %s card (HTTP 400); sending it as plain text",
            style.value,
        )
        if sources is not None and not await _sources_ready(
            interaction, sources, ephemeral=ephemeral
        ):
            return
        await _answer_delivery(
            interaction.followup.send(
                card_to_plain_text(card), ephemeral=ephemeral, allowed_mentions=no_mentions, **extra
            )
        )


async def _send_deadline_notice(
    interaction: discord.Interaction[LyvureClient],
    *,
    settings: Settings,
    locale: str,
    question: str,
    as_card: bool,
) -> None:
    """Tell the asker, privately, that the answer took too long.

    Parameters
    ----------
    interaction
        The deferred interaction; its paid slot is already claimed.
    settings
        Loaded configuration: the card style in v2.
    locale
        The asker's locale.
    question
        The question, shown on the v2 card.
    as_card
        Whether the reply is a card (the v2 format, or ANSWER_LOOK=card) or
        plain text.

    Returns
    -------
    None

    Notes
    -----
    The answer call has already been cancelled by `asyncio.wait_for`, so no
    late answer can follow this notice; nothing was written. The public
    "thinking" message is removed first, because Discord makes the first
    followup after a public deferral public (the same step the daily-limit
    answer takes). The slot stays spent, like any failed answer's.
    """
    assert interaction.guild_id is not None  # guaranteed by guild_only()
    logger.info(
        "/lyvure-ask answer in guild %s: the answer call passed its %.0f-second deadline",
        _guild_log_label(interaction.guild_id),
        settings.ask_request_timeout_seconds,
    )
    if not await _remove_public_deferral(interaction):
        return
    if as_card:
        await _send_card(
            interaction,
            build_notice_card(MessageKind.ERROR, t("ask_timeout", locale), question=question),
            style=settings.answer_card_style,
            ephemeral=True,
        )
        return
    await _answer_delivery(interaction.followup.send(t("ask_timeout", locale), ephemeral=True))


async def _answer_in_v2(
    interaction: discord.Interaction[LyvureClient],
    *,
    settings: Settings,
    question: str,
    locale: str,
    synthesis_facts: list[Fact],
    clock: AnswerTime,
) -> None:
    """Answer in the v2 format: contract synthesis, the statement check, an answer card.

    Parameters
    ----------
    interaction
        The deferred interaction; its paid slot is already claimed.
    settings
        Loaded configuration: the v2 model, its checker and the card style.
    question
        The question, already cut to `_MAX_QUESTION_CHARS`.
    locale
        The asker's locale.
    synthesis_facts
        The retrieved facts plus their links -- the only content the answer may use.

    Returns
    -------
    None

    Notes
    -----
    An answer that cites no fact is shown as the "no information" notice, not
    as the model's own sentence: with no fact behind it there is nothing for
    the reader to check, and nothing the model may have said. The check reads
    exactly the lead and the points the card displays, each against the facts
    it rests on (lyvure.answer_check); the card's notes are templates and are not
    checked. A refused or unverified answer gets the same honest notice the
    legacy format gives, as a card. One INFO line per answer records the
    outcome, never content.
    """
    style = settings.answer_card_style
    assert interaction.guild_id is not None  # guaranteed by guild_only()
    guild_label = _guild_log_label(interaction.guild_id)
    model_name = settings.resolve_model(ModelComponent.ANSWER_V2)
    assert model_name is not None  # guaranteed by is_llm_configured() in the caller
    try:
        answer = await asyncio.wait_for(
            synthesize_contract_answer(
                synthesis_facts,
                question,
                locale,
                model=model_name,
                settings=settings,
                use_answer_route=True,
                clock=clock,
            ),
            timeout=settings.ask_request_timeout_seconds,
        )
    except TimeoutError:
        await _send_deadline_notice(
            interaction, settings=settings, locale=locale, question=question, as_card=True
        )
        return
    if answer is None:
        logger.info("/lyvure-ask v2 answer in guild %s: synthesis failed", guild_label)
        await _send_card(
            interaction,
            build_notice_card(MessageKind.ERROR, t("ask_error", locale), question=question),
            style=style,
        )
        return
    disputed = clock.conflicting_sources(answer.used_fact_ids)
    if disputed and not (
        any(
            relation.kind is RelationKind.SAME_DETAIL_CONFLICT
            and set(relation.fact_ids) == {fact.id for fact in disputed}
            for relation in answer.relations
        )
        and clock.shows_disputed_hours(disputed, [answer.lead, *(p.text for p in answer.points)])
    ):
        # A recognized, fully cited conflict still goes through verification.
        # If the model selects just one side, show the original sources.
        await _send_card(
            interaction,
            build_fact_list_card(
                MessageKind.RELATED, t("answer_note_conflict", locale), disputed, question=question
            ),
            style=style,
            sources=disputed,
        )
        return
    disputed_answer = answer.has_relation(RelationKind.SAME_DETAIL_CONFLICT) or answer.has_relation(
        RelationKind.UNCLEAR_IF_SAME
    )
    if not answer.used_fact_ids or (
        not disputed_answer
        and (
            not answer.answers_question
            or clock.missing_requested_detail(
                question, answer.used_fact_ids, answer.not_covered_topics, answer.lead
            )
        )
    ):
        logger.info("/lyvure-ask v2 answer in guild %s: no supported answer", guild_label)
        gap = "ask_date_gap" if clock.target.bounded else "ask_no_info"
        await _send_card(
            interaction,
            build_notice_card(MessageKind.RELATED, t(gap, locale), question=question),
            style=style,
        )
        return

    facts_by_id = {fact.id: fact for fact in synthesis_facts}
    cited_facts = [facts_by_id[fact_id] for fact_id in answer.used_fact_ids]
    card = build_answer_card(
        answer,
        synthesis_facts,
        question=question,
        locale=locale,
        channel_names=fact_channel_names(
            interaction.guild, {fact.channel_id for fact in cited_facts}
        ),
    )
    assert card.checked_lead is not None  # always set on an answer card
    outcome = await verify_answer_v2(
        build_statements(
            card.checked_lead,
            [(point.text, point.fact_ids) for point in card.checked_points],
            card.cited_fact_ids,
        ),
        [facts_by_id[fact_id] for fact_id in card.cited_fact_ids],
        settings=settings,
        timeout_seconds=ASK_GROUNDING_TIMEOUT_SECONDS,
        clock=clock,
        locale=locale,
    )
    logger.info(
        "/lyvure-ask v2 answer in guild %s: %s (%d point(s), %d source(s), answers_question=%s)",
        guild_label,
        outcome.value,
        len(card.checked_points),
        len(card.cited_fact_ids),
        answer.answers_question,
    )
    if outcome is not GroundingOutcome.GROUNDED:
        key = (
            "ask_grounding_rejected"
            if outcome is GroundingOutcome.UNGROUNDED
            else "ask_grounding_unverified"
        )
        await _send_card(
            interaction,
            build_notice_card(MessageKind.ERROR, t(key, locale), question=question),
            style=style,
        )
        return
    await _send_card(
        interaction,
        with_answer_labels(
            card,
            locale=locale,
            ai_label=settings.ai_label_enabled,
            privacy_line=settings.privacy_info_enabled,
        ),
        style=style,
        sources=[facts_by_id[fact_id] for fact_id in card.cited_fact_ids],
    )


async def _handle_ask_command_error(
    interaction: discord.Interaction[LyvureClient], error: app_commands.AppCommandError
) -> None:
    """The cooldown is the only check /lyvure-ask has (no permission gate) -- handle it cleanly.

    Attaching this via .error() stops CommandTree's default logging for
    this command (it only logs when a command has no local handler), so
    anything other than the cooldown is logged here instead of silently
    disappearing.
    """
    if isinstance(error, app_commands.CommandOnCooldown):
        locale = str(interaction.locale)
        message = t("ask_cooldown", locale, seconds=max(1, round(error.retry_after)))
        if interaction.response.is_done():
            await _answer_delivery(interaction.followup.send(message, ephemeral=True))
        else:
            await _answer_delivery(interaction.response.send_message(message, ephemeral=True))
        return

    logger.error("Unhandled error in /lyvure-ask (%s)", type(error).__name__)


class _AskCooldown(app_commands.checks.Cooldown):
    """Charge the next question at the exact end of a half-open window."""

    def update_rate_limit(self, current: float | None = None, *, tokens: int = 1) -> float | None:
        """Consume once at the deadline, then start a full new window.

        Notes
        -----
        discord.py can return zero seconds of refusal on equality. Letting
        that request through without consuming again would allow a burst.
        """
        remaining = super().update_rate_limit(current, tokens=tokens)
        if remaining == 0:
            self.reset()
            return super().update_rate_limit(current, tokens=tokens)
        return remaining


@app_commands.command(name="lyvure-ask", description=command_text("help_cmd_lyvure_ask"))
@app_commands.describe(question=command_text("ask_option_question"))
@app_commands.guild_only()
@app_commands.checks.dynamic_cooldown(
    lambda _: _AskCooldown(_COOLDOWN_USES, _COOLDOWN_SECONDS),
    key=lambda interaction: member_bucket(interaction.user.id),
)
async def ask_command(interaction: discord.Interaction[LyvureClient], question: str) -> None:
    """Answer question by synthesizing across the guild's relevant active facts, with sources.

    Parameters
    ----------
    interaction
        The command invocation. Carries the invoker's locale, the guild it was
        run in, and the client the database, models and plan gate hang off.
    question
        What the user asked, taken verbatim and fenced as untrusted input in the
        synthesis prompt.

    Returns
    -------
    None
    """
    assert interaction.guild_id is not None  # guaranteed by guild_only()
    db = interaction.client.db
    task = asyncio.current_task()
    if db is None or task is None:
        await _process_question(interaction, question)
        return

    def stop_question() -> None:
        task.cancel()

    with observe(
        db,
        interaction.guild_id,
        user_id=interaction.user.id,
        on_change=stop_question,
        erasure_only=True,
    ) as request:
        try:
            await _process_question(interaction, question)
        except asyncio.CancelledError:
            if not request.expired or task.cancelling() > 1:
                raise
            task.uncancel()
            await _remove_public_deferral(interaction)


async def _process_question(interaction: discord.Interaction[LyvureClient], question: str) -> None:
    """Run inside the invoker's erasure scope, including the first await."""
    assert interaction.guild_id is not None
    assert interaction.channel_id is not None  # guaranteed by guild_only(): always a real channel
    locale = str(interaction.locale)

    # Discord requires an initial response within 3 seconds; an LLM call
    # will essentially never be that fast. Deferring first, before any of
    # the slow work below starts, is not an edge case to catch later --
    # get this wrong and the feature fails on every single use, not
    # occasionally.
    if not await _answer_delivery(interaction.response.defer()):
        return

    client = interaction.client
    settings = client.settings

    # ANSWER_FORMAT=v2 ships dark: with the default, every branch below sends
    # exactly the legacy reply, and only a deployment that selects v2 takes the
    # card branches.
    answer_v2 = settings.answer_format is AnswerFormat.V2
    if answer_v2:
        locale = question_locale(question, locale)
    answer_component = ModelComponent.ANSWER_V2 if answer_v2 else ModelComponent.SYNTHESIS
    # Stufe 6d: ANSWER_LOOK=card draws the legacy replies as cards too -- the
    # same text, arranged as the v2 format arranges its own. Classic, the
    # default, leaves every legacy branch below exactly as it was.
    cards_on = answer_v2 or settings.answer_look is MessageLook.CARD

    if not settings.is_llm_configured(answer_component):
        if cards_on:
            await _send_card(
                interaction,
                build_notice_card(
                    MessageKind.ERROR, t("ask_not_configured", locale), question=question
                ),
                style=settings.answer_card_style,
            )
            return
        await _answer_delivery(interaction.followup.send(t("ask_not_configured", locale)))
        return

    db = client.db
    assert db is not None  # setup_hook always finishes before commands go live
    model = client.embedding_model
    assert model is not None  # setup_hook always finishes before commands go live

    # Cut before the embedding as well as before synthesis, so the question
    # retrieval matched is the question the model reads.
    # Stufe 6a: with plans on, the cut is PLAN_MESSAGE_PROMPT_CHARS and never
    # splits a character (lyvure.plans.text_limit); off, it is the plain slice.
    original = question
    if settings.plan_tiers_enabled and tiers_on(client.plan_gate):
        question = cut_message(question, settings.plan_message_prompt_chars)
    else:
        question = question[:_MAX_QUESTION_CHARS]

    # The whole field participates in ranking. Do not retain it across
    # synthesis, where the model and network can keep a task open for minutes.
    retrieval = await retrieve_for_question(
        await score_active_facts(db, model, guild_id=interaction.guild_id, query=question),
        question=question,
        guild_id=interaction.guild_id,
        config=HybridRetrievalConfig.from_settings(settings, fact_limit=SYNTHESIS_FACT_LIMIT),
    )
    relevant_facts = retrieval.facts
    logger.info(
        "/lyvure-ask retrieval in guild %s: %d of %d active fact(s) selected, %d by words "
        "alone, %d possibly related%s",
        _guild_log_label(interaction.guild_id),
        len(relevant_facts),
        retrieval.active_fact_count,
        retrieval.found_by_words_only,
        len(retrieval.related),
        "" if retrieval.lexical_available else " (word matching unavailable)",
    )

    synthesis_facts = (
        await expand_with_linked_facts(db, guild_id=interaction.guild_id, facts=relevant_facts)
        if relevant_facts
        else []
    )
    related = retrieval.related_facts
    clock = None
    if answer_v2:
        # Apply the same date to linked evidence, free lists and the paid
        # path. A calendar gap consumes no paid slot or checker call.
        clock = await asyncio.to_thread(
            AnswerTime.read,
            question,
            interaction.created_at,
            synthesis_facts or related,
            original=original,
        )
        if clock.target.directive:
            await _send_card(
                interaction,
                build_notice_card(MessageKind.RELATED, t("ask_rephrase", locale), question=None),
                style=settings.answer_card_style,
            )
            return
        synthesis_facts = clock.select(synthesis_facts)
        related = clock.select(related) if not relevant_facts else []
        relevant_facts = clock.select(relevant_facts) or synthesis_facts
        if not relevant_facts and not related and (clock.target.bounded or clock.target.ambiguous):
            await _send_card(
                interaction,
                build_notice_card(
                    MessageKind.RELATED, t("ask_date_gap", locale), question=question
                ),
                style=settings.answer_card_style,
            )
            return

    if not relevant_facts:
        # A normal outcome, not an error -- Lyvure simply doesn't have
        # anything relevant yet. No LLM call: this both saves cost and
        # avoids handing the model irrelevant facts and having it try to
        # answer anyway. Facts that contain part of what was asked are
        # listed verbatim, as possibly related -- shown, never interpreted,
        # so nothing in the reply can be invented; still no slot, no cost,
        # and as visible as the plain reply it replaces.
        if cards_on:
            await _send_card(
                interaction,
                (
                    with_answer_labels(
                        build_fact_list_card(
                            MessageKind.RELATED,
                            t("ask_no_info_related", locale),
                            related,
                            question=question,
                        ),
                        locale=locale,
                        ai_label=False,
                        privacy_line=settings.privacy_info_enabled,
                    )
                    if related
                    else build_notice_card(
                        MessageKind.RELATED, t("ask_no_info", locale), question=question
                    )
                ),
                style=settings.answer_card_style,
                sources=related if related else None,
            )
            return
        if related:
            if not await _sources_ready(interaction, related):
                return
            await _answer_delivery(
                interaction.followup.send(
                    embed=_fact_list_embed(t("ask_no_info_related", locale), related)
                )
            )
        else:
            await _answer_delivery(interaction.followup.send(t("ask_no_info", locale)))
        return

    # The slot is claimed here and nowhere earlier: only now is a paid call
    # certain, since a question with no matching fact returned above without
    # one. It is never refunded -- a failed or rejected answer still spent it.
    plan_gate = client.plan_gate
    assert plan_gate is not None  # setup_hook always finishes before commands go live
    now = utc_now()
    outcome = await _claim_paid_answer(
        db,
        settings=settings,
        plan_gate=plan_gate,
        guild_id=interaction.guild_id,
        user_id=interaction.user.id,
        now=now,
    )
    if outcome is not AskCallOutcome.GRANTED:
        if cards_on:
            if not await _remove_public_deferral(interaction):
                return
            await _send_card(
                interaction,
                with_answer_labels(
                    build_fact_list_card(
                        MessageKind.LIMIT,
                        _limit_note(outcome, locale, now=now),
                        relevant_facts[:_FREE_ANSWER_FACT_LIMIT],
                        question=question,
                    ),
                    locale=locale,
                    ai_label=False,
                    privacy_line=settings.privacy_info_enabled,
                ),
                style=settings.answer_card_style,
                ephemeral=True,
                sources=relevant_facts[:_FREE_ANSWER_FACT_LIMIT],
            )
            return
        await _send_free_answer(
            interaction,
            _free_answer_embed(relevant_facts, outcome, locale, now=now),
            relevant_facts[:_FREE_ANSWER_FACT_LIMIT],
        )
        return

    try:
        if answer_v2:
            assert clock is not None
            await _answer_in_v2(
                interaction,
                settings=settings,
                question=question,
                locale=locale,
                synthesis_facts=synthesis_facts,
                clock=clock,
            )
        else:
            await _answer_in_legacy(
                interaction,
                settings=settings,
                question=question,
                locale=locale,
                synthesis_facts=synthesis_facts,
                cards_on=cards_on,
            )
    finally:
        if settings.plan_tiers_enabled and tiers_on(plan_gate):
            await report_usage(db, plan_gate, interaction.guild, now=now)


async def _answer_in_legacy(
    interaction: discord.Interaction[LyvureClient],
    *,
    settings: Settings,
    question: str,
    locale: str,
    synthesis_facts: list[Fact],
    cards_on: bool,
) -> None:
    """Respond after the paid claim, leaving notification to the caller."""
    assert interaction.channel_id is not None
    # Resolve the model through the one seam every trigger uses; is_llm_configured
    # above already guaranteed this component resolves to a non-empty model.
    model_name = settings.resolve_model(ModelComponent.SYNTHESIS)
    assert model_name is not None  # guaranteed by is_llm_configured() above
    try:
        result = await asyncio.wait_for(
            synthesize_answer(
                synthesis_facts,
                question,
                locale,
                model=model_name,
                question_channel_name=channel_display_name(
                    interaction.channel, interaction.channel_id
                ),
                question_asked_at=interaction.created_at,
                fact_channel_names=fact_channel_names(
                    interaction.guild, {fact.channel_id for fact in synthesis_facts}
                ),
            ),
            timeout=settings.ask_request_timeout_seconds,
        )
    except TimeoutError:
        await _send_deadline_notice(
            interaction, settings=settings, locale=locale, question=question, as_card=cards_on
        )
        return

    if result is None:
        if cards_on:
            await _send_card(
                interaction,
                build_notice_card(MessageKind.ERROR, t("ask_error", locale), question=question),
                style=settings.answer_card_style,
            )
            return
        await _answer_delivery(interaction.followup.send(t("ask_error", locale)))
        return

    # Filtered against synthesis_facts, not relevant_facts: a fact the model
    # cited only because a link made it available must still reach the
    # grounding check below and the source list further down. Narrowing this
    # back to the similarity hits would hide exactly the citations this phase
    # exists to produce -- from the check that verifies them, and from the
    # reader who has to be able to follow them.
    cited_facts = [fact for fact in synthesis_facts if fact.id in result.used_fact_ids]

    if not cited_facts or set(result.used_fact_ids) != {fact.id for fact in cited_facts}:
        # Even a confident model cannot turn a missing citation into evidence.
        if cards_on:
            await _send_card(
                interaction,
                build_notice_card(MessageKind.RELATED, t("ask_no_info", locale), question=question),
                style=settings.answer_card_style,
            )
        else:
            await _answer_delivery(
                interaction.followup.send(
                    embed=discord.Embed(
                        description=t("ask_no_info", locale),
                        color=ACCENT_COLORS[MessageKind.RELATED],
                    )
                )
            )
        return
    # Only independently checked model text can reach the source recheck.
    grounding = await verify_answer_grounded(
        answer=result.answer,
        cited_facts=cited_facts,
        settings=settings,
        timeout_seconds=ASK_GROUNDING_TIMEOUT_SECONDS,
    )
    if grounding is not GroundingOutcome.GROUNDED and cards_on:
        key = (
            "ask_grounding_rejected"
            if grounding is GroundingOutcome.UNGROUNDED
            else "ask_grounding_unverified"
        )
        await _send_card(
            interaction,
            build_notice_card(MessageKind.ERROR, t(key, locale), question=question),
            style=settings.answer_card_style,
        )
        return
    if grounding is GroundingOutcome.UNGROUNDED:
        await _answer_delivery(interaction.followup.send(t("ask_grounding_rejected", locale)))
        return
    if grounding is GroundingOutcome.CHECK_FAILED:
        await _answer_delivery(interaction.followup.send(t("ask_grounding_unverified", locale)))
        return

    if cards_on:
        await _send_card(
            interaction,
            with_answer_labels(
                build_legacy_answer_card(
                    result.answer,
                    cited_facts,
                    question=question,
                    locale=locale,
                    channel_names=fact_channel_names(
                        interaction.guild, {fact.channel_id for fact in cited_facts}
                    ),
                ),
                locale=locale,
                ai_label=settings.ai_label_enabled,
                privacy_line=settings.privacy_info_enabled,
            ),
            style=settings.answer_card_style,
            sources=cited_facts,
        )
        return

    # The same escaping as the card look: a link in the answer is never clickable.
    embed = discord.Embed(
        description=legacy_answer_markdown(result.answer), color=ACCENT_COLORS[MessageKind.ANSWER]
    )
    if cited_facts:
        links = "\n".join(source_link(fact) for fact in cited_facts)
        embed.add_field(name=t("ask_sources_label", locale), value=links, inline=False)
    label_legacy_embed(
        embed,
        locale=locale,
        ai_label=settings.ai_label_enabled,
        privacy_line=settings.privacy_info_enabled,
    )

    # A normal, visible message -- not ephemeral. Unlike the moderator
    # debug tools, a good answer has value to everyone who can see the
    # channel it was asked in.
    if await _sources_ready(interaction, cited_facts):
        await _answer_delivery(interaction.followup.send(embed=embed))


ask_command.error(_handle_ask_command_error)


def register_ask_command(tree: app_commands.CommandTree) -> None:
    """Register /lyvure-ask onto tree.

    Parameters
    ----------
    tree
        The command tree to register into.

    Returns
    -------
    None
    """
    tree.add_command(ask_command)
