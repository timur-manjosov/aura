"""The card looks of the digest, onboarding, /aura-plan and command notices (P5).

P4 gave Aura's answers a design system (aura.theme) and a renderer
(aura.answer_card). This module builds the other message families out of the
same parts, so every message Aura sends reads as one family: a kind's symbol in
a small top line, a lead, titled sections of lines each with a quiet source
line under it, a quiet footer, and the kind's accent colour.

* **Digest** -- a summary line on top ("Neu: 3 · Geändert: 1"), the period as
  Discord timestamps, then milestones, new facts and changed facts, each with
  its channel and date; a changed fact shows its old wording struck through.
* **Onboarding** -- a greeting with the server's name, the rules numbered first,
  then what currently holds, then the rest.
* **/aura-plan** -- the standing sentence, what this plan includes, and on Free
  a short, factual "with Pro" list; the management link as a masked link. Shown
  only to an admin who asked; nothing here nags anyone else.
* **Notices** -- one line after the kind's symbol: a confirmation, a refusal.

Each family is switched separately (DIGEST_LOOK, ONBOARDING_LOOK, PLAN_LOOK,
NOTICE_LOOK); with the default `classic` the caller never reaches this module.

**No model, ever.** Everything here renders structured data that already
exists -- fact sentences written when the facts were created, their channels,
their dates, a plan's state. CLAUDE.md's "judgment, never knowledge" cuts the
same way in reverse: nothing needs judging, so nothing is generated. Every piece
of member-written text (fact sentences, channel names, the server's name) is
collapsed, cut and escaped before it reaches markup.

Pure: imports no LLM client, database, retrieval or Discord network code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from aura.answer_card import (
    MAX_CARD_ACTIONS,
    AnswerCard,
    CardItem,
    CardLink,
    CardSection,
    build_notice_card,
    numbered_source_line,
    question_line,
)
from aura.billing import GuildPlan, PlanBasis
from aura.db.models import Fact
from aura.display_safety import safe_plain, safe_prose, summary_text
from aura.glyphs import ARROW, OUTLINE, SOLID
from aura.i18n import t
from aura.rendering import (
    discord_timestamp,
    link_label,
    shorten,
    source_link,
)
from aura.theme import (
    CHANNEL_LABEL_MAX_CHARS,
    EMBED_DESCRIPTION_LIMIT,
    KIND_SYMBOLS,
    MAX_SECTION_ITEMS,
    MAX_SOURCES,
    SECTION_ITEM_MAX_CHARS,
    SOURCE_SEPARATOR,
    MessageKind,
)

if TYPE_CHECKING:
    # Types only: importing the digest or onboarding package at runtime would
    # run its __init__, which imports the scheduler or listener that imports
    # this module.
    from aura.digest.builder import DigestChange, DigestContent
    from aura.onboarding.builder import OnboardingContent
    from aura.plans.usage import PlanUsage

# How much of a server's name the onboarding greeting shows.
_SERVER_NAME_MAX_CHARS: Final = 60

# How much of a superseded sentence a changed-fact line shows: shorter than the
# current one, which is what the reader came for.
_PREVIOUS_ITEM_MAX_CHARS: Final = 90

# The separator of the digest's summary line ("Neu: 3 · Geändert: 1").
_SUMMARY_SEPARATOR: Final = " · "


def _fact_text(text: str, limit: int = SECTION_ITEM_MAX_CHARS) -> str:
    """Return one fact's sentence as a single safe line of at most `limit` characters.

    Notes
    -----
    Stufe 6d: through `aura.display_safety.safe_inline`, so on top of the
    escaping a pasted address or invite in a fact is shown, never linked.
    """
    return summary_text(text, limit)


def _source_meta(fact: Fact, channel_names: Mapping[int, str], locale: str) -> str:
    """Return the quiet source line of one fact: the channel as a link, then the date."""
    if min(fact.guild_id, fact.channel_id, fact.message_id) <= 0:
        return discord_timestamp(fact.created_at)
    name = channel_names.get(fact.channel_id)
    if name and name != str(fact.channel_id):
        label = summary_text(f"#{name}", CHANNEL_LABEL_MAX_CHARS)
    else:
        label = link_label(t("answer_source_message", locale), CHANNEL_LABEL_MAX_CHARS)
    return f"[{label}]({source_link(fact)}){SOURCE_SEPARATOR}{discord_timestamp(fact.created_at)}"


def _section(
    heading: str,
    items: Sequence[CardItem],
    *,
    more_template: str,
    numbered: bool = False,
    marker: str = SOLID,
    total: int | None = None,
) -> CardSection:
    """Return a section showing at most `MAX_SECTION_ITEMS` lines, the rest counted.

    Notes
    -----
    Stufe 6d: a line of a current fact starts with the solid square, a changed
    fact with the outlined one -- the brand's shapes, next to words that say
    the same (the section heading), never instead of them.
    """
    shown = tuple(items[:MAX_SECTION_ITEMS])
    return CardSection(
        heading=heading,
        items=shown,
        hidden=(len(items) if total is None else total) - len(shown),
        more_template=more_template,
        numbered=numbered,
        marker=marker,
    )


def _change_item(change: DigestChange, channel_names: Mapping[int, str], locale: str) -> CardItem:
    """Return one changed fact: the old wording struck through, then the current one."""
    previous = _fact_text(change.previous.content, _PREVIOUS_ITEM_MAX_CHARS)
    current = _fact_text(change.current.content)
    meta = _source_meta(change.current, channel_names, locale)
    if change.collapsed_steps > 0:
        meta += " " + t("digest_change_collapsed", locale, count=change.collapsed_steps)
    return CardItem(text=f"~~{previous}~~ {ARROW} {SOLID} {current}", meta=meta)


def digest_source_channels(content: DigestContent) -> set[int]:
    """Bound channel lookups by the visible rows in the three sections.

    Notes
    -----
    Hidden rows only contribute to counts and never need a channel name.
    """
    shown = [*content.milestones[:MAX_SECTION_ITEMS], *content.new_facts[:MAX_SECTION_ITEMS]]
    shown.extend(change.current for change in content.changes[:MAX_SECTION_ITEMS])
    return {fact.channel_id for fact in shown}


def build_digest_card(
    content: DigestContent,
    *,
    locale: str,
    interval_label: str,
    channel_names: Mapping[int, str],
) -> AnswerCard:
    """Render an assembled digest as a card.

    Parameters
    ----------
    content
        The assembled digest; never empty (decided before rendering).
    locale
        The guild's language.
    interval_label
        The guild's cadence in words (aura.digest.intervals.describe_interval),
        named in the footer.
    channel_names
        Channel names by channel id, for every fact shown.

    Returns
    -------
    AnswerCard
        Kind DIGEST: the title, a summary line and the period, then the
        milestones, new facts and changed facts as sections. Sections with
        nothing in them are left out.
    """
    counts = [
        (t("digest_card_count_new", locale, count=len(content.new_facts)), content.new_facts),
        (t("digest_card_count_changed", locale, count=len(content.changes)), content.changes),
        (
            t("digest_card_count_milestones", locale, count=len(content.milestones)),
            content.milestones,
        ),
    ]
    summary = _SUMMARY_SEPARATOR.join(label for label, items in counts if items)
    more = t("digest_more_items", locale, count="{count}")
    sections: list[CardSection] = []
    if content.milestones:
        sections.append(
            _section(
                t("digest_card_milestones", locale),
                [
                    CardItem(_fact_text(fact.content), _source_meta(fact, channel_names, locale))
                    for fact in content.milestones[:MAX_SECTION_ITEMS]
                ],
                total=len(content.milestones),
                more_template=more,
            )
        )
    if content.new_facts:
        sections.append(
            _section(
                t("digest_card_new", locale),
                [
                    CardItem(_fact_text(fact.content), _source_meta(fact, channel_names, locale))
                    for fact in content.new_facts[:MAX_SECTION_ITEMS]
                ],
                total=len(content.new_facts),
                more_template=more,
            )
        )
    if content.changes:
        sections.append(
            _section(
                t("digest_card_changed", locale),
                [
                    _change_item(change, channel_names, locale)
                    for change in content.changes[:MAX_SECTION_ITEMS]
                ],
                total=len(content.changes),
                more_template=more,
                marker=OUTLINE,
            )
        )
    return AnswerCard(
        kind=MessageKind.DIGEST,
        top_line=f"{KIND_SYMBOLS[MessageKind.DIGEST]} {t('digest_card_title', locale)}",
        paragraphs=(
            f"**{summary}**",
            t(
                "digest_card_period",
                locale,
                start=discord_timestamp(content.covered_from),
                end=discord_timestamp(content.covered_until),
            ),
        ),
        footer=t("digest_card_footer", locale, interval=interval_label)
        + (
            f"\n{t('digest_care_line', locale, count=content.care_open)}"
            if content.care_open > 0
            else ""
        ),
        sections=tuple(sections),
    )


def build_onboarding_card(
    content: OnboardingContent,
    *,
    locale: str,
    server_name: str,
    channel_names: Mapping[int, str],
    privacy_line: bool = False,
) -> AnswerCard:
    """Render an assembled onboarding summary as a card.

    Parameters
    ----------
    content
        The assembled content; never empty (decided before rendering).
    locale
        The guild's language.
    server_name
        The server's name, member-controlled text: collapsed and cut here, and
        escaped wherever it renders as markup.
    channel_names
        Channel names by channel id, for every fact shown.
    privacy_line
        PRIVACY_INFO_ENABLED (P7a): add the line telling new members that Aura
        reads some channels, and where to read more.

    Returns
    -------
    AnswerCard
        Kind ONBOARDING: a greeting with the server's name, a short intro, the
        rules numbered, then what currently holds, then the rest.
    """
    more = t("onboarding_more_items", locale, count="{count}")
    name = safe_plain(server_name.strip() or "Discord", _SERVER_NAME_MAX_CHARS)

    def items(facts: Sequence[Fact]) -> list[CardItem]:
        return [
            CardItem(_fact_text(fact.content), _source_meta(fact, channel_names, locale))
            for fact in facts[:MAX_SECTION_ITEMS]
        ]

    sections: list[CardSection] = []
    if content.rules:
        sections.append(
            _section(
                t("onboarding_card_rules", locale),
                items(content.rules),
                total=len(content.rules),
                more_template=more,
                numbered=True,
            )
        )
    if content.status_changes:
        sections.append(
            _section(
                t("onboarding_card_status", locale),
                items(content.status_changes),
                total=len(content.status_changes),
                more_template=more,
            )
        )
    if content.other:
        sections.append(
            _section(
                t("onboarding_card_other", locale),
                items(content.other),
                total=len(content.other),
                more_template=more,
            )
        )
    footer = t("onboarding_card_footer", locale)
    if content.omitted_count > 0:
        footer += " " + t("onboarding_capped_note", locale, count=content.omitted_count)
    if privacy_line:
        footer += " " + t("privacy_welcome_line", locale)
    return AnswerCard(
        kind=MessageKind.ONBOARDING,
        top_line=(
            f"{KIND_SYMBOLS[MessageKind.ONBOARDING]} "
            f"{t('onboarding_card_title', locale, server=name)}"
        ),
        paragraphs=(t("onboarding_card_intro", locale),),
        footer=footer,
        sections=tuple(sections),
    )


_PRO_FEATURE_KEYS: Final[tuple[str, ...]] = (
    "plan_card_feature_proactive",
    "plan_card_feature_extraction",
    "plan_card_feature_digest",
    "plan_card_feature_onboarding",
    "plan_card_feature_backfill",
)


def build_plan_card(
    plan: GuildPlan,
    *,
    locale: str,
    standing_lines: Sequence[str],
    dashboard_url: str | None,
    ask_caps: tuple[int, int, int],
) -> AnswerCard:
    """Render /aura-plan as a card.

    Parameters
    ----------
    plan
        The guild's decided plan.
    locale
        The admin's language.
    standing_lines
        The standing sentences /aura-plan already writes (trusted locale text),
        from `aura.commands.plan.standing_lines`.
    dashboard_url
        The operator's billing dashboard, or None.
    ask_caps
        (Free per-guild, Free per-member, Pro per-guild) daily /aura-ask
        answers, from the settings.

    Returns
    -------
    AnswerCard
        Kind PLAN: the standing, what the plan includes, on Free the features
        Pro adds, and the management link when one is configured.

    Notes
    -----
    The Free view lists what Pro adds as plain facts under a neutral heading --
    no exclamation marks, no "upgrade now". It is shown only to an admin who ran
    /aura-plan; the refusal a Pro-only command gives is the only other place a
    plan is mentioned, and only when that admin tried to switch the feature on.
    """
    free_guild, free_member, pro_guild = ask_caps
    manual = CardItem(t("plan_card_feature_manual", locale))
    pro_items = [CardItem(t(key, locale)) for key in _PRO_FEATURE_KEYS]
    sections: list[CardSection]
    if plan.is_pro:
        heading = (
            t("plan_card_included", locale)
            if plan.basis is PlanBasis.BILLING_NOT_ENFORCED
            else t("plan_card_included_pro", locale)
        )
        sections = [
            CardSection(
                heading=heading,
                items=(
                    CardItem(t("plan_card_feature_ask_pro", locale, guild=pro_guild)),
                    manual,
                    *pro_items,
                ),
            )
        ]
    else:
        sections = [
            CardSection(
                heading=t("plan_card_included_free", locale),
                items=(
                    CardItem(
                        t(
                            "plan_card_feature_ask_free",
                            locale,
                            guild=free_guild,
                            member=free_member,
                        )
                    ),
                    manual,
                ),
            ),
            CardSection(heading=t("plan_card_with_pro", locale), items=tuple(pro_items)),
        ]
    paragraphs = list(standing_lines)
    notes: list[str] = []
    granting = len(plan.standing.granting_subscription_ids)
    if granting > 1:
        notes.append(t("plan_multiple_subscriptions", locale, count=granting))
    if dashboard_url:
        paragraphs.append(f"[{link_label(t('plan_card_manage', locale), 80)}](<{dashboard_url}>)")
    return AnswerCard(
        kind=MessageKind.PLAN,
        top_line=f"{KIND_SYMBOLS[MessageKind.PLAN]} {t('plan_card_title', locale)}",
        paragraphs=tuple(paragraphs),
        notes=tuple(notes),
        footer=t("plan_card_footer", locale),
        sections=tuple(sections),
    )


# Stufe 6a: which feature line each capability shows on the tiered plan card.
_CAPABILITY_FEATURE_KEYS: Final[tuple[tuple[str, str], ...]] = (
    ("capture", "plan_card_feature_extraction"),
    ("import", "plan_card_feature_backfill"),
    ("onboarding", "plan_card_feature_onboarding"),
    ("proactive", "plan_card_feature_proactive"),
    ("digest", "plan_card_feature_digest"),
)


def build_tiered_plan_card(
    usage: PlanUsage,
    *,
    locale: str,
    lines: Sequence[str],
    dashboard_url: str | None,
) -> AnswerCard:
    """Render /aura-plan as a card while plans are on (Stufe 6a).

    Parameters
    ----------
    usage
        The guild's plan and its use.
    locale
        The admin's language.
    lines
        The sentences /aura-plan already writes (trusted locale text), from
        `aura.commands.plan.tiered_plan_lines`.
    dashboard_url
        The operator's billing dashboard, or None.

    Returns
    -------
    AnswerCard
        Kind PLAN: the plan, its use and its notes, then one section listing
        what the plan includes -- the answer numbers first, then each feature
        -- and the management link when one is configured. The same neutral
        wording as the two-plan card: what is included, no call to upgrade.
    """
    limits = usage.limits
    included = [
        CardItem(
            t(
                "plan_card_feature_answers",
                locale,
                month=limits.monthly_answers,
                daily=limits.daily_answers,
            )
        ),
        CardItem(t("plan_card_feature_manual", locale)),
        *(
            CardItem(t(key, locale))
            for capability, key in _CAPABILITY_FEATURE_KEYS
            if capability in {c.value for c in limits.capabilities}
        ),
    ]
    paragraphs = list(lines)
    notes: list[str] = []
    granting = len(usage.plan.standing.granting_subscription_ids)
    if granting > 1:
        notes.append(t("plan_multiple_subscriptions", locale, count=granting))
    if dashboard_url:
        paragraphs.append(f"[{link_label(t('plan_card_manage', locale), 80)}](<{dashboard_url}>)")
    return AnswerCard(
        kind=MessageKind.PLAN,
        top_line=f"{KIND_SYMBOLS[MessageKind.PLAN]} {t('plan_card_title', locale)}",
        paragraphs=tuple(paragraphs),
        notes=tuple(notes),
        footer=t("plan_card_footer", locale),
        sections=(CardSection(heading=t("plan_card_included", locale), items=tuple(included)),),
    )


def build_pro_refusal_card(locale: str, *, dashboard_url: str | None) -> AnswerCard:
    """Render the refusal a Pro-only command gives on a Free server, as a PLAN notice.

    Parameters
    ----------
    locale
        The admin's language.
    dashboard_url
        The operator's billing dashboard, or None (then no link).

    Returns
    -------
    AnswerCard
        The plan symbol, the existing refusal sentence (nothing changed, what
        still works), and a masked upgrade link when one is configured.
    """
    card = build_notice_card(MessageKind.PLAN, t("plan_pro_required", locale), question=None)
    if not dashboard_url:
        return card
    link = f"[{link_label(t('plan_card_upgrade', locale), 80)}](<{dashboard_url}>)"
    return AnswerCard(kind=card.kind, top_line=None, paragraphs=(*card.paragraphs, link))


def build_notice(kind: MessageKind, text: str) -> AnswerCard:
    """Render one command reply as a notice card: the kind's symbol, then the text.

    Parameters
    ----------
    kind
        CONFIRM for a confirmation, ERROR for a refusal or failure, PLAN for a
        plan message.
    text
        The reply's localized text, exactly what the classic look sends; it may
        carry markdown and channel mentions the locale file wrote.

    Returns
    -------
    AnswerCard
        A card with no top line, one paragraph per line of `text`, the first
        prefixed with the symbol.
    """
    lines = [line for line in text.split("\n") if line.strip()] or [text]
    first = f"{KIND_SYMBOLS[kind]} {lines[0]}"
    return AnswerCard(kind=kind, top_line=None, paragraphs=(first, *lines[1:]))


# --- Stufe 6d: the answer look of the legacy format ---------------------------

# How much of a legacy answer the card shows. The legacy embed allowed the whole
# description (4,096); the card keeps room for the sources and the frame inside
# a Components V2 message's 4,000 characters. The legacy answer is bounded by
# ASK_SYNTHESIS_MAX_OUTPUT_TOKENS (700) long before this.
LEGACY_ANSWER_MAX_CHARS: Final = 3000


def legacy_answer_markdown(answer: str) -> str:
    """Return a legacy answer's text as safe markdown for an embed description.

    Parameters
    ----------
    answer
        The legacy synthesis's answer text, already checked: model-written,
        from member-written facts, so untrusted.

    Returns
    -------
    str
        The answer through `aura.display_safety.safe_prose` (emphasis kept;
        masked links, raw addresses, invites, mentions, timestamps and block
        markup neutralised), cut to `LEGACY_ANSWER_MAX_CHARS` before escaping
        and to `EMBED_DESCRIPTION_LIMIT` after it. Non-empty.

    Notes
    -----
    One function for every place the legacy answer is shown -- the card look
    and the classic embeds of `/aura-ask` and proactive relief -- so the
    classic look, the live default, can never again show a link that the card
    look defuses. A fact can carry a member's address or invite, and a model
    can repeat it; in a message posted by Aura it must not be clickable.
    """
    return shorten(safe_prose(answer, LEGACY_ANSWER_MAX_CHARS), EMBED_DESCRIPTION_LIMIT)


def source_actions(facts: Sequence[Fact], locale: str) -> tuple[CardLink, ...]:
    """Return one "Source N" link button per cited fact, at most `MAX_CARD_ACTIONS`.

    Parameters
    ----------
    facts
        The cited facts, in citation order.
    locale
        The reader's locale.

    Returns
    -------
    tuple[CardLink, ...]
        Buttons numbered as the sources lines are; each URL built from IDs by
        `source_link`. A fact whose link was removed (message ID 0) gets no
        button: its link leads to the server, not to a message.
    """
    return tuple(
        CardLink(label=t("card_source_button", locale, number=number), url=source_link(fact))
        for number, fact in enumerate(facts, start=1)
        if fact.message_id != 0
    )[:MAX_CARD_ACTIONS]


def build_legacy_answer_card(
    answer: str,
    cited_facts: Sequence[Fact],
    *,
    question: str | None,
    locale: str,
    channel_names: Mapping[int, str],
    proactive: bool = False,
) -> AnswerCard:
    """Render a legacy-format answer as an answer card (ANSWER_LOOK / PROACTIVE_LOOK=card).

    Parameters
    ----------
    answer
        The legacy synthesis's answer text, already checked -- exactly the text
        the classic embed would show.
    cited_facts
        The facts the answer cites, in the order the classic embed lists them.
    question
        The asker's question (/aura-ask); ignored for a proactive answer.
    locale
        The reader's locale.
    channel_names
        Channel names by channel ID, for the sources lines.
    proactive
        Render proactive relief's framing label and footer.

    Returns
    -------
    AnswerCard
        Kind ANSWER or PROACTIVE: the context line, the answer as escaped prose
        (`aura.display_safety.safe_prose`: emphasis kept, links, mentions and
        markup neutralised), one sources line per cited fact and one link
        button for each of the first three, the footer.

    Notes
    -----
    Nothing is added to or taken from what the answer says. The card only
    arranges it: the classic embed's raw permalinks become readable
    "#channel · date" lines that link to the same messages.
    """
    kind = MessageKind.PROACTIVE if proactive else MessageKind.ANSWER
    sources = tuple(
        numbered_source_line(number, fact, channel_names, locale)
        for number, fact in enumerate(cited_facts[:MAX_SOURCES], start=1)
    )
    top_line = (
        f"{KIND_SYMBOLS[MessageKind.PROACTIVE]} {t('proactive_card_label', locale)}"
        if proactive
        else question_line(question)
    )
    return AnswerCard(
        kind=kind,
        top_line=top_line,
        paragraphs=(legacy_answer_markdown(answer),),
        sources_label=t("ask_sources_label", locale) if sources else None,
        sources=sources,
        footer=t("proactive_reply_footer", locale) if proactive else t("answer_footer", locale),
        actions=source_actions(cited_facts[:MAX_SOURCES], locale),
    )


def build_answer_look_notice(kind: MessageKind, text: str, *, question: str | None) -> AnswerCard:
    """Render a no-answer reply of /aura-ask (error, nothing recorded) in ANSWER_LOOK=card.

    Parameters
    ----------
    kind
        ERROR or RELATED.
    text
        The localized reply, exactly the classic text.
    question
        The asker's question, shown on top.

    Returns
    -------
    AnswerCard
        The kind's symbol before the text, the question on top.
    """
    return build_notice_card(kind, text, question=question)
