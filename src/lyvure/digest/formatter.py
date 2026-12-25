"""Rendering an assembled digest as one Discord embed, in the reader's language.

Everything localizable here goes through the existing translation-key system --
headings, labels, the period line, the footer. What deliberately does NOT get
translated is the fact sentences themselves: a fact is stored in whatever
language it was written in, and CLAUDE.md's i18n rule is that Lyvure frames
content in the user's language rather than rewriting the content. The same
choice /lyvure-pending already makes when it shows a candidate's own words beside
translated labels, for the same reason -- translating a stored fact would mean
generating text, which is exactly what this sub-phase has no LLM call for.

**Every list in here is bounded twice, by item count and by character budget.**
That is not decoration. A guild that confirms two hundred facts in a week, or a
single fact whose text is 4,000 characters (the modal's own limit), would
otherwise produce an embed Discord refuses outright -- and a digest that fails
to send is indistinguishable, from the outside, from a digest that had nothing
to say. Both bounds degrade the same way: the section is truncated and says so.

The actual escaping, link-building and two-tier truncation are shared with
onboarding (lyvure.onboarding.formatter) through lyvure.rendering -- see that
module's docstring for why a link-hijack fix must live in exactly one place
rather than being copied.
"""

from __future__ import annotations

import discord

from lyvure.db.models import Fact
from lyvure.digest.builder import DigestChange, DigestContent
from lyvure.digest.intervals import describe_interval
from lyvure.display_safety import summary_text
from lyvure.i18n import DEFAULT_LOCALE, t
from lyvure.rendering import ITEM_TEXT_LIMIT, discord_timestamp, fit_lines, source_link

# How many entries one section lists before collapsing the rest into a count.
# Ten is what fits the field budget above at roughly full-length sentences, and
# also about as much as anyone reads in a summary post.
_MAX_ITEMS_PER_SECTION = 10

# A distinct colour from every other embed Lyvure sends -- /lyvure-ask has none,
# proactive relief is blurple, a contradiction warning is red -- so a digest is
# recognisable as a digest before a word of it is read.
_DIGEST_COLOUR = discord.Colour.gold()

# The highlight on the milestone section, kept out of the locale files for the
# same reason /lyvure-pending keeps its contradiction icon out of them: it is not
# text, it must not vary by language, and a translator must not be able to drop
# it by leaving a value empty.
_MILESTONE_ICON = "🏆"


def digest_locale(guild: discord.Guild | None) -> str:
    """Return the language one guild's digest is written in.

    Parameters
    ----------
    guild
        The guild the digest is for, or None when it cannot be resolved.

    Returns
    -------
    str
        The guild's preferred locale, or the default locale when the guild is
        unknown or its locale is not one Lyvure supports.

    Notes
    -----
    A digest has no asking user whose interaction.locale could be read, so it
    uses the guild's own preferred locale -- the same signal, and the same
    fallback, that an unprompted proactive answer uses (see
    lyvure.proactive.responder). Kept as its own function rather than shared with
    that one because the two answers are free to diverge: a per-guild digest
    language is a plausible future setting on digest_config, where forcing the
    same choice onto proactive replies to individual members would be wrong.
    """
    preferred = getattr(guild, "preferred_locale", None) if guild is not None else None
    return str(preferred) if preferred else DEFAULT_LOCALE


def _linked(fact: Fact) -> str:
    """Omit the link when the original reference has been erased."""
    text = summary_text(fact.content, ITEM_TEXT_LIMIT)
    if min(fact.guild_id, fact.channel_id, fact.message_id) <= 0:
        return text
    return f"[{text}]({source_link(fact)})"


def _fact_line(fact: Fact) -> str:
    """One fact with a complete source and client-side date."""
    return f"• {_linked(fact)} · {discord_timestamp(fact.created_at)}"


def _change_line(change: DigestChange, locale: str) -> str:
    """One "before -> now" pair, on two lines so the change itself is readable.

    The old sentence is not linked and the new one is: the reader's next
    question about a change is "what does it say now", and the answer is the
    thing worth being one click from its source. A run of collapsed intermediate
    steps is named rather than hidden, so the digest never implies a single tidy
    edit where there was a series of corrections.
    """
    previous = summary_text(change.previous.content, ITEM_TEXT_LIMIT)
    current = _linked(change.current)
    line = f"• {previous}\n→ {current} · {discord_timestamp(change.changed_at)}"
    if change.collapsed_steps > 0:
        line += " " + t("digest_change_collapsed", locale, count=change.collapsed_steps)
    return line


def _fit_lines(lines: list[str], locale: str, total: int) -> str:
    """Join as many rendered lines as fit for one digest field. See lyvure.rendering.fit_lines."""
    return fit_lines(
        lines,
        locale,
        max_items=_MAX_ITEMS_PER_SECTION,
        more_items_key="digest_more_items",
        total=total,
    )


def build_digest_embed(
    content: DigestContent, *, locale: str, interval_seconds: int
) -> discord.Embed:
    """Render an assembled digest as the embed that gets posted.

    Parameters
    ----------
    content
        The assembled digest. Never empty: that case is decided before this
        function is reached, because "post nothing" is not a rendering decision.
    locale
        Language to render in.
    interval_seconds
        The guild's cadence, named in the embed so a reader knows what period
        the digest covers.

    Returns
    -------
    discord.Embed
        The embed to post, within Discord's field and value limits (see
        `lyvure.rendering`).

    Notes
    -----
    Sections are ordered by how much a reader cares: milestones first because
    they are the reason that category exists as its own thing, then what is new,
    then what changed. A section with nothing in it is omitted entirely rather
    than shown as "New facts (0)" -- a digest is only ever built when at least
    one section has content (see DigestContent.is_empty), so an empty section is
    a real absence, not a nothing-happened digest.
    """
    embed = discord.Embed(
        title=t("digest_title", locale),
        description=t(
            "digest_period",
            locale,
            start=discord_timestamp(content.covered_from),
            end=discord_timestamp(content.covered_until),
        ),
        colour=_DIGEST_COLOUR,
    )

    if content.milestones:
        embed.add_field(
            name=f"{_MILESTONE_ICON} "
            + t("digest_milestones_label", locale, count=len(content.milestones)),
            value=_fit_lines(
                [_fact_line(fact) for fact in content.milestones[:_MAX_ITEMS_PER_SECTION]],
                locale,
                len(content.milestones),
            ),
            inline=False,
        )

    if content.new_facts:
        embed.add_field(
            name=t("digest_new_facts_label", locale, count=len(content.new_facts)),
            value=_fit_lines(
                [_fact_line(fact) for fact in content.new_facts[:_MAX_ITEMS_PER_SECTION]],
                locale,
                len(content.new_facts),
            ),
            inline=False,
        )

    if content.changes:
        embed.add_field(
            name=t("digest_changes_label", locale, count=len(content.changes)),
            value=_fit_lines(
                [
                    _change_line(change, locale)
                    for change in content.changes[:_MAX_ITEMS_PER_SECTION]
                ],
                locale,
                len(content.changes),
            ),
            inline=False,
        )

    footer = t("digest_footer", locale, interval=describe_interval(interval_seconds, locale))
    if content.care_open > 0:
        # Stufe 6h: a count and the command, never a fact -- this embed is
        # posted in a public channel and the suggestions are moderators' work.
        footer = f"{footer}\n{t('digest_care_line', locale, count=content.care_open)}"
    embed.set_footer(text=footer)
    return embed
