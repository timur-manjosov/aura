"""/lyvure-plan, and the one refusal every Pro-only command gives on a Free server.

Phase 4c's promise to an admin is that a plan is never a silent state. Two
things in this module keep it:

  * pro_feature_refusal -- called by every command that would switch a Pro
    trigger ON (/lyvure-config's proactive and extraction switches,
    /lyvure-digest, /lyvure-onboarding, /lyvure-backfill start) before it writes
    anything. On a Free server the command answers with this refusal and
    changes nothing, rather than saving a setting that then does nothing.
    Switching a feature OFF is never refused: nobody should need a
    subscription to make Lyvure do less.

  * /lyvure-plan -- what plan the server is on, why, and until when. When a
    renewal payment has failed this is where an admin sees the date Pro ends
    unless the payment method is fixed, which is the in-Discord half of the
    grace-period communication (the other half is Stripe's own failed-payment
    email to the payer).

Dates are rendered as Discord timestamp markup (<t:...:f>), which every client
displays in its reader's own locale and time zone. That keeps date formats out
of nine locale files and out of this module entirely.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING

import discord
from discord import app_commands

from lyvure.billing import GuildPlan, PlanBasis, PlanGate, PlanTier, Standing
from lyvure.billing.plan_gate import tiers_on
from lyvure.card_delivery import reply_with_card
from lyvure.cards import (
    build_notice,
    build_plan_card,
    build_pro_refusal_card,
    build_tiered_plan_card,
)
from lyvure.commands.metadata import command_text
from lyvure.config import MessageLook
from lyvure.db.connection import utc_now
from lyvure.db.plan_notices import configure_notices
from lyvure.i18n import t
from lyvure.plans.calendar import month_window
from lyvure.plans.imports import import_batches_left
from lyvure.plans.limits import Capability, ImportWindow
from lyvure.plans.notices import private_target
from lyvure.plans.setup_rules import setup_plan_rules
from lyvure.plans.usage import PlanUsage, read_plan_usage
from lyvure.setup_flow import PlanRefusal, SetupChange, plan_refusal
from lyvure.theme import MessageKind

if TYPE_CHECKING:
    from lyvure.main import LyvureClient

logger = logging.getLogger(__name__)

_STANDING_KEYS: dict[Standing, str] = {
    Standing.NO_SUBSCRIPTION: "plan_state_no_subscription",
    Standing.ENDED: "plan_state_ended",
    Standing.ACTIVE: "plan_state_active",
    Standing.RENEWAL_PENDING: "plan_state_renewal_pending",
    Standing.PAYMENT_PENDING: "plan_state_payment_pending",
    Standing.CANCELING: "plan_state_canceling",
    Standing.PAYMENT_GRACE: "plan_state_payment_grace",
}


def discord_timestamp(moment: datetime) -> str:
    """Render a moment as Discord timestamp markup.

    Parameters
    ----------
    moment
        The instant to show.

    Returns
    -------
    str
        A `<t:UNIX:f>` token, rendered by each client in its own locale and
        timezone.
    """
    return f"<t:{int(moment.timestamp())}:f>"


_PLAN_NAME_KEYS: dict[PlanTier, str] = {
    PlanTier.FREE: "plan_name_free",
    PlanTier.PRO: "plan_name_pro",
    PlanTier.PRO_PLUS: "plan_name_pro_plus",
}


def plan_name(tier: PlanTier, locale: str) -> str:
    """Return a plan's display name.

    Parameters
    ----------
    tier
        The plan.
    locale
        Language to write in.

    Returns
    -------
    str
        "Free", "Pro" or "Pro Plus", from the locale files.
    """
    return t(_PLAN_NAME_KEYS[tier], locale)


def _with_upgrade_link(interaction: discord.Interaction[LyvureClient], text: str) -> str:
    dashboard_url = interaction.client.settings.billing_dashboard_url
    if not dashboard_url:
        return text
    return text + "\n" + t("plan_upgrade_link", str(interaction.locale), url=dashboard_url)


def plan_refusal_text(interaction: discord.Interaction[LyvureClient], refusal: PlanRefusal) -> str:
    """Return the localized text for a setup change the plan refuses (Stufe 6a).

    Parameters
    ----------
    interaction
        The refused invocation (an admin's command or the assistant's Apply).
    refusal
        Why the plan refused it.

    Returns
    -------
    str
        FEATURE: the feature is not part of this plan, nothing was changed.
        CAPTURE_LIMIT: the plan's channel limit is reached, nothing was
        changed. Both with the dashboard link when one is configured -- an
        admin sees this, never a member.
    """
    assert interaction.guild_id is not None  # every caller is guild_only
    gate = interaction.client.plan_gate
    assert gate is not None  # setup_hook always finishes before commands go live
    locale = str(interaction.locale)
    limits = gate.safe_limits_for(interaction.guild_id)
    if refusal is PlanRefusal.CAPTURE_LIMIT:
        text = t("plan_capture_limit_reached", locale, limit=limits.capture_channels)
    else:
        text = t("plan_feature_unavailable", locale, plan=plan_name(limits.tier, locale))
    return _with_upgrade_link(interaction, text)


async def setup_change_refusal(
    interaction: discord.Interaction[LyvureClient], changes: Sequence[SetupChange]
) -> str | None:
    """Return the refusal for switching features on, under either plan model.

    Parameters
    ----------
    interaction
        The invocation; guild-only.
    changes
        What the command would change.

    Returns
    -------
    str or None
        None when the changes are allowed. With PLAN_TIERS_ENABLED off, the
        two-plan rule: any change that leaves a feature on needs Pro
        (`pro_feature_refusal`). With it on, lyvure.setup_flow.plan_refusal --
        the rule the setup assistant and the web apply too.
    """
    assert interaction.guild_id is not None  # every caller is guild_only
    gate = interaction.client.plan_gate
    assert gate is not None  # setup_hook always finishes before commands go live
    if not tiers_on(gate):
        if any(change.leaves_feature_on for change in changes):
            return pro_feature_refusal(interaction)
        return None
    db = interaction.client.db
    assert db is not None  # setup_hook always finishes before commands go live
    rules = await setup_plan_rules(db, gate, guild_id=interaction.guild_id)
    assert rules is not None  # plans are on
    refused = plan_refusal(changes, rules)
    return None if refused is None else plan_refusal_text(interaction, refused)


async def import_refusal(interaction: discord.Interaction[LyvureClient]) -> str | None:
    """Return the refusal for starting an import of older messages, or None.

    Parameters
    ----------
    interaction
        The /lyvure-backfill start invocation; guild-only.

    Returns
    -------
    str or None
        With PLAN_TIERS_ENABLED off, `pro_feature_refusal`. With it on: None
        while the plan's import allowance has batches left; otherwise that the
        one-time import is used up (Free) or this month's is, and when it is
        back (Pro, Pro Plus).
    """
    assert interaction.guild_id is not None  # every caller is guild_only
    gate = interaction.client.plan_gate
    assert gate is not None  # setup_hook always finishes before commands go live
    if not tiers_on(gate):
        return pro_feature_refusal(interaction)
    db = interaction.client.db
    assert db is not None  # setup_hook always finishes before commands go live
    locale = str(interaction.locale)
    limits = gate.safe_limits_for(interaction.guild_id)
    if not limits.includes(Capability.IMPORT):
        return plan_refusal_text(interaction, PlanRefusal.FEATURE)
    now = utc_now()
    if await import_batches_left(db, guild_id=interaction.guild_id, limits=limits, now=now) > 0:
        return None
    if limits.import_window is ImportWindow.ONCE:
        return _with_upgrade_link(interaction, t("plan_import_used_once", locale))
    return t(
        "plan_import_used_month",
        locale,
        date=discord_timestamp(month_window(now).resets_at),
    )


def pro_feature_refusal(interaction: discord.Interaction[LyvureClient]) -> str | None:
    """Return the localized refusal for a Pro feature, or None if it may run.

    Parameters
    ----------
    interaction
        The command invocation. Guild-only, so its `guild_id` is always set.

    Returns
    -------
    str or None
        None when this guild may use Pro features right now; otherwise the text
        to send. The refusal says three things, because a moderator who hits it
        needs all three: this is a Pro feature, nothing was changed, and what
        still works. The dashboard link is added only when the operator
        configured one.
    """
    assert interaction.guild_id is not None  # every caller is guild_only
    gate = interaction.client.plan_gate
    assert gate is not None  # setup_hook always finishes before commands go live
    if gate.allows_pro(interaction.guild_id):
        return None

    locale = str(interaction.locale)
    lines = [t("plan_pro_required", locale)]
    dashboard_url = interaction.client.settings.billing_dashboard_url
    if dashboard_url:
        lines.append(t("plan_upgrade_link", locale, url=dashboard_url))
    return "\n".join(lines)


def _shown_date(plan: GuildPlan) -> datetime | None:
    """The one date the standing's sentence carries, or None for a sentence without one.

    "Paid through" is only ever said of `paid_through`, which the entitlement
    rules set exactly when the period's invoice is paid; a payment still being
    confirmed has no date to promise, and every other standing names the moment
    Pro ends.
    """
    standing = plan.standing
    if standing.standing is Standing.ACTIVE:
        return standing.paid_through
    if standing.standing is Standing.PAYMENT_PENDING:
        return None
    return standing.access_until


def standing_lines(plan: GuildPlan, *, locale: str) -> list[str]:
    """Return the sentences that say which plan the server is on, and why.

    Parameters
    ----------
    plan
        The guild's decided plan and standing.
    locale
        Language to write in.

    Returns
    -------
    list[str]
        The basis sentence (billing not enforced, complimentary) when it
        applies, then the subscription's standing whenever it decides the plan
        or grants access anyway. Shared by the classic reply and the card
        (lyvure.cards.build_plan_card), so both say the same thing.
    """
    standing = plan.standing
    lines: list[str] = []

    if plan.basis is PlanBasis.BILLING_NOT_ENFORCED:
        lines.append(t("plan_state_not_enforced", locale))
    elif plan.basis is PlanBasis.COMPLIMENTARY:
        lines.append(t("plan_state_complimentary", locale))

    # The subscription line is shown whenever it decides the plan, and also
    # when a guild on a non-subscription basis is paying anyway -- otherwise a
    # complimentary guild with a forgotten subscription could never find out.
    if plan.basis is PlanBasis.SUBSCRIPTION or standing.grants_access or standing.billing_review:
        key = (
            "plan_first_payment_pending"
            if standing.first_payment_pending
            else "plan_billing_review"
            if standing.billing_review
            else _STANDING_KEYS[standing.standing]
        )
        shown_date = _shown_date(plan)
        if shown_date is None:
            lines.append(t(key, locale))
        else:
            lines.append(t(key, locale, date=discord_timestamp(shown_date)))
    return lines


def describe_plan(plan: GuildPlan, *, locale: str, dashboard_url: str | None) -> str:
    """Build the /lyvure-plan reply text.

    Parameters
    ----------
    plan
        The guild's decided plan and standing.
    locale
        Language to write in.
    dashboard_url
        The operator's billing dashboard, or None when none is configured.

    Returns
    -------
    str
        The reply body. Pure, so every standing is testable without Discord.
    """
    standing = plan.standing
    lines = standing_lines(plan, locale=locale)

    if not plan.is_pro:
        lines.append(t("plan_free_includes", locale))

    granting = len(standing.granting_subscription_ids)
    if granting > 1:
        lines.append(t("plan_multiple_subscriptions", locale, count=granting))

    if dashboard_url:
        lines.append(t("plan_manage_link", locale, url=dashboard_url))
    return "\n".join(lines)


async def _handle_plan_command_error(
    interaction: discord.Interaction[LyvureClient], error: app_commands.AppCommandError
) -> None:
    """Turn the permission check's failure into a clean localized reply, log everything else."""
    if isinstance(error, app_commands.MissingPermissions):
        locale = str(interaction.locale)
        message = t("plan_permission_error", locale)
        if interaction.response.is_done():
            await interaction.followup.send(message, ephemeral=True)
        else:
            await interaction.response.send_message(message, ephemeral=True)
        return

    logger.error("Unhandled error in /lyvure-plan", exc_info=error)


@app_commands.command(
    name="lyvure-plan",
    description=command_text("help_cmd_lyvure_plan"),
)
@app_commands.guild_only()
@app_commands.checks.has_permissions(manage_guild=True)
@app_commands.describe(notices=command_text("plan_notice_option"))
async def plan_command(
    interaction: discord.Interaction[LyvureClient], notices: bool | None = None
) -> None:
    """Reply with the server's plan, its standing and, when configured, where to manage it.

    Parameters
    ----------
    interaction
        The command invocation. Carries the invoker's locale, the guild it was
        run in, and the client the database, models and plan gate hang off.
    notices
        Enable in this private admin channel, disable, or leave unchanged.

    Returns
    -------
    None

    Notes
    -----
    Mod-gated like every other configuration command: whether a payment failed
    is the admins' business, not every member's. Ephemeral for the same reason.
    """
    assert interaction.guild_id is not None  # guaranteed by guild_only()
    gate = interaction.client.plan_gate
    assert gate is not None  # setup_hook always finishes before commands go live
    settings = interaction.client.settings
    locale = str(interaction.locale)
    if notices is not None:
        if not tiers_on(gate):
            await interaction.response.send_message(
                t("plan_notice_unavailable", locale), ephemeral=True
            )
            return
        db = interaction.client.db
        assert db is not None
        channel_id = None
        if notices:
            guild, channel = interaction.guild, interaction.channel
            if guild is None or not private_target(channel, guild):
                await interaction.response.send_message(
                    t("plan_notice_private", locale),
                    ephemeral=True,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return
            channel_id = channel.id
        await configure_notices(db, interaction.guild_id, channel_id, now=utc_now())
        await interaction.response.send_message(
            t("plan_notice_on" if notices else "plan_notice_off", locale), ephemeral=True
        )
        return
    if tiers_on(gate):
        await _reply_with_tiered_plan(interaction, gate=gate, locale=locale)
        return
    plan = gate.plan_for(interaction.guild_id)
    if settings.plan_look is MessageLook.CARD:
        # P5's card look (lyvure.cards), switched by PLAN_LOOK: the same standing
        # sentences, with what the plan includes and the management link.
        card = build_plan_card(
            plan,
            locale=locale,
            standing_lines=standing_lines(plan, locale=locale),
            dashboard_url=settings.billing_dashboard_url,
            ask_caps=(
                settings.ask_daily_cap_free,
                settings.ask_user_daily_cap_free,
                settings.ask_daily_cap_pro,
            ),
        )
        await reply_with_card(interaction, card, style=settings.answer_card_style)
        return
    message = describe_plan(plan, locale=locale, dashboard_url=settings.billing_dashboard_url)
    await interaction.response.send_message(message, ephemeral=True)


def _basis_line(usage: PlanUsage, *, locale: str) -> str | None:
    """The sentence saying why the plan is what it is, when the tier line needs one."""
    basis = usage.plan.basis
    if basis is PlanBasis.TRIAL and usage.trial_ends_at is not None:
        key = "plan_trial_status" if usage.plan.standing.billing_review else "plan_basis_trial"
        return t(key, locale, date=discord_timestamp(usage.trial_ends_at))
    if basis is PlanBasis.COMPLIMENTARY:
        return t("plan_basis_complimentary", locale)
    if basis is PlanBasis.BILLING_NOT_ENFORCED:
        return t("plan_billing_off", locale)
    return None


def tiered_plan_lines(usage: PlanUsage, *, locale: str) -> list[str]:
    """Return /lyvure-plan's sentences while plans are on (Stufe 6a).

    Parameters
    ----------
    usage
        The guild's plan and its use.
    locale
        Language to write in.

    Returns
    -------
    list[str]
        Access, billing, usage, resets and pauses for both classic replies and cards.

    Notes
    -----
    A cancellation ends one subscription. Other subscriptions, a trial or
    complimentary access can determine the tier after that date. Keep the
    subscription's dates separate from the current tier and its allowances.
    """
    plan = usage.plan
    limits = usage.limits
    lines = [t("plan_tier_line", locale, plan=plan_name(plan.tier, locale))]
    basis = _basis_line(usage, locale=locale)
    if basis is not None:
        lines.append(basis)
    standing = plan.standing
    if (
        (plan.basis is PlanBasis.SUBSCRIPTION and standing.standing is not Standing.NO_SUBSCRIPTION)
        or standing.grants_access
        or standing.billing_review
    ):
        # Legacy status text names the single paid tier. Use the same
        # standing as the dashboard and let the tier line identify access.
        shown_date = _shown_date(plan)
        lines.append(
            t(
                "plan_first_payment_pending"
                if standing.first_payment_pending
                else "plan_billing_review"
                if standing.billing_review
                else f"plan_standing_{standing.standing.value}",
                locale,
                date=discord_timestamp(shown_date) if shown_date is not None else "",
            )
        )
    lines.append(
        t(
            "plan_usage_month",
            locale,
            used=usage.month_used,
            cap=limits.monthly_answers,
            date=discord_timestamp(usage.month_resets_at),
        )
    )
    lines.append(
        t(
            "plan_usage_today",
            locale,
            used=usage.today_used,
            cap=limits.daily_answers,
            member=limits.member_daily_answers,
            date=discord_timestamp(usage.today_resets_at),
        )
    )
    if usage.capture_running < usage.capture_enabled:
        lines.append(
            t(
                "plan_capture_channels_over",
                locale,
                running=usage.capture_running,
                enabled=usage.capture_enabled,
                limit=limits.capture_channels,
            )
        )
    if usage.capture_enabled or usage.capture_today or usage.queued_messages:
        lines.append(
            t(
                "plan_capture_today",
                locale,
                used=usage.capture_today,
                cap=limits.capture_daily_batches,
            )
        )
    if usage.queued_messages:
        lines.append(t("plan_capture_waiting", locale, count=usage.queued_messages))
    if usage.review_waiting:
        lines.append(t("plan_review_waiting", locale, count=usage.review_waiting))
    if usage.capture_paused:
        lines.append(t("plan_capture_paused", locale, days=usage.review_pause_days))
    if usage.answers_braked:
        lines.append(t("plan_answers_braked", locale))
    return lines


async def _reply_with_tiered_plan(
    interaction: discord.Interaction[LyvureClient], *, gate: PlanGate, locale: str
) -> None:
    """Send /lyvure-plan while plans are on: classic text or the card, per PLAN_LOOK."""
    assert interaction.guild_id is not None  # guaranteed by guild_only()
    client = interaction.client
    settings = client.settings
    db = client.db
    assert db is not None  # setup_hook always finishes before commands go live
    usage = await read_plan_usage(
        db, gate, guild_id=interaction.guild_id, settings=settings, now=utc_now()
    )
    lines = tiered_plan_lines(usage, locale=locale)
    if settings.plan_look is MessageLook.CARD:
        card = build_tiered_plan_card(
            usage,
            locale=locale,
            lines=lines,
            dashboard_url=settings.billing_dashboard_url,
        )
        await reply_with_card(interaction, card, style=settings.answer_card_style)
        return
    if usage.limits.tier is PlanTier.FREE:
        lines.append(t("plan_includes_free_tiers", locale, channels=usage.limits.capture_channels))
    granting = len(usage.plan.standing.granting_subscription_ids)
    if granting > 1:
        lines.append(t("plan_multiple_subscriptions", locale, count=granting))
    if settings.billing_dashboard_url:
        lines.append(t("plan_manage_link", locale, url=settings.billing_dashboard_url))
    await interaction.response.send_message("\n".join(lines), ephemeral=True)


async def send_pro_refusal(interaction: discord.Interaction[LyvureClient], refusal: str) -> None:
    """Send the refusal `pro_feature_refusal` returned, in the configured look.

    Parameters
    ----------
    interaction
        The refused command invocation; not yet responded to.
    refusal
        The classic refusal text from `pro_feature_refusal`.

    Returns
    -------
    None

    Notes
    -----
    With NOTICE_LOOK=classic (the default) this is exactly the call every
    caller made before P5. With the card look it is the plan notice of
    lyvure.cards: the same sentence, and the upgrade link as a masked link.
    """
    settings = interaction.client.settings
    gate = interaction.client.plan_gate
    if settings.notice_look is MessageLook.CARD and gate is not None and tiers_on(gate):
        # Stufe 6a: the refusal text names the plan or the limit, so the card
        # carries that text rather than the two-plan sentence.
        await reply_with_card(
            interaction,
            build_notice(MessageKind.PLAN, refusal),
            style=settings.answer_card_style,
        )
        return
    if settings.notice_look is MessageLook.CARD:
        card = build_pro_refusal_card(
            str(interaction.locale), dashboard_url=settings.billing_dashboard_url
        )
        await reply_with_card(interaction, card, style=settings.answer_card_style)
        return
    await interaction.response.send_message(refusal, ephemeral=True)


plan_command.error(_handle_plan_command_error)


def register_plan_command(tree: app_commands.CommandTree) -> None:
    """Register /lyvure-plan onto tree.

    Parameters
    ----------
    tree
        The command tree to register into.

    Returns
    -------
    None
    """
    tree.add_command(plan_command)
