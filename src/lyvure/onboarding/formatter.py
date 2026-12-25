"""Rendering an assembled onboarding summary as one Discord embed, in the new
member's language.

Structurally the digest's sibling (lyvure.digest.formatter) and deliberately so:
the same localization approach (translated headings, untranslated fact text --
see that module's docstring for why), and the same shared, security-critical
line-rendering primitives from lyvure.rendering, so the digest's link-hijack fix
(reports/phase-3e.txt Section 7b) protects this message too without having
been re-derived or forgotten here.

What differs from the digest, beyond section labels: there is no "period"
line (onboarding has no window, see lyvure.onboarding.builder), and there is an
extra note for the case the digest never has to handle -- a global item cap
that left facts out entirely rather than a single field's character budget
doing the truncating. See _content_note.
"""

from __future__ import annotations

import discord

from lyvure.db.models import Fact
from lyvure.display_safety import summary_text
from lyvure.i18n import DEFAULT_LOCALE, t
from lyvure.onboarding.builder import OnboardingContent
from lyvure.rendering import ITEM_TEXT_LIMIT, discord_timestamp, fit_lines, source_link

# How many entries one section lists before collapsing the rest into a count.
# Same value and same reasoning as the digest's _MAX_ITEMS_PER_SECTION: it is
# what fits the 1,024-character field budget at roughly full-length sentences,
# and about as much as anyone reads in a single section. The onboarding
# message's overall size is bounded separately and earlier, by
# onboarding_fact_limit (see lyvure.onboarding.builder) -- this is the
# per-field safety net underneath that product decision, not a second version
# of it.
_MAX_ITEMS_PER_SECTION = 10

# A colour distinct from every other embed Lyvure sends (gold is the digest's;
# blurple is proactive relief's; /lyvure-ask has none), so an onboarding message
# is recognisable as one before a word of it is read.
_ONBOARDING_COLOUR = discord.Colour.green()


def onboarding_locale(guild: discord.Guild | None) -> str:
    """Return the language one guild's onboarding message is written in.

    Parameters
    ----------
    guild
        The guild the member joined, or None when it cannot be resolved.

    Returns
    -------
    str
        The guild's preferred locale, or the default locale when the guild is
        unknown or has none.

    Notes
    -----
    Onboarding has no asking user whose interaction.locale could be read --
    the reader is a member who has not typed anything yet -- so it uses the
    guild's own preferred locale, the same signal and fallback
    lyvure.digest.formatter.digest_locale uses for the same reason. Kept as its
    own function rather than shared with that one because the two are free to
    diverge if either ever grows a per-guild language override.
    """
    preferred = getattr(guild, "preferred_locale", None) if guild is not None else None
    return str(preferred) if preferred else DEFAULT_LOCALE


def _fact_line(fact: Fact) -> str:
    """Render bounded member text and only an intact, non-erased source."""
    label = summary_text(fact.content, ITEM_TEXT_LIMIT)
    if min(fact.guild_id, fact.channel_id, fact.message_id) > 0:
        label = f"[{label}]({source_link(fact)})"
    return f"• {label} · {discord_timestamp(fact.created_at)}"


def _fit_section(facts: list[Fact], locale: str) -> str:
    """Join as many fact lines as fit one onboarding field. See lyvure.rendering.fit_lines."""
    return fit_lines(
        [_fact_line(fact) for fact in facts[:_MAX_ITEMS_PER_SECTION]],
        locale,
        max_items=_MAX_ITEMS_PER_SECTION,
        more_items_key="onboarding_more_items",
        total=len(facts),
    )


def build_onboarding_embed(
    content: OnboardingContent, *, locale: str, privacy_line: bool = False
) -> discord.Embed:
    """Render an assembled onboarding summary as the embed that gets posted.

    Parameters
    ----------
    content
        The assembled content. Never empty: that case is decided before this
        function is reached, because "post nothing" is not a rendering decision
        (mirrors `build_digest_embed` exactly).
    locale
        Language to render in.
    privacy_line
        Explain possible processing of configured channels and point to
        the privacy command only when that command is available.

    Returns
    -------
    discord.Embed
        The embed to post, within Discord's field and value limits.

    Notes
    -----
    Sections are ordered by CLAUDE.md's onboarding priority, decided in
    lyvure.onboarding.builder and simply read off here in the order the content
    already carries it: rules first, current status second, everything else
    last. A section with nothing in it is omitted entirely rather than shown
    as "Rules (0)" -- the same choice build_digest_embed makes, for the same
    reason: this is only ever called for non-empty content (see
    OnboardingContent.is_empty), so an empty section is a real absence.
    """
    embed = discord.Embed(
        title=t("onboarding_title", locale),
        description=t("onboarding_intro", locale),
        colour=_ONBOARDING_COLOUR,
    )

    if content.rules:
        embed.add_field(
            name=t("onboarding_rules_label", locale, count=len(content.rules)),
            value=_fit_section(content.rules, locale),
            inline=False,
        )

    if content.status_changes:
        embed.add_field(
            name=t("onboarding_status_label", locale, count=len(content.status_changes)),
            value=_fit_section(content.status_changes, locale),
            inline=False,
        )

    if content.other:
        embed.add_field(
            name=t("onboarding_other_label", locale, count=len(content.other)),
            value=_fit_section(content.other, locale),
            inline=False,
        )

    footer = t("onboarding_footer", locale)
    if content.omitted_count > 0:
        # The global item cap (lyvure.onboarding.builder) left facts out
        # entirely, in a section that may not even be shown here -- distinct
        # from a single field's own "…and N more" line, which only ever
        # speaks about the section it is attached to. Named once, at the
        # message level, so the gap is never silent.
        footer = footer + " " + t("onboarding_capped_note", locale, count=content.omitted_count)
    if privacy_line:
        footer = footer + " " + t("privacy_welcome_line", locale)
    embed.set_footer(text=footer)
    return embed
