"""Shared, security-critical primitives for rendering a Fact as one public line.

Two features render lists of facts as bulleted, source-linked lines inside
embed fields -- the periodic digest (`lyvure.digest.formatter`) and onboarding
(`lyvure.onboarding.formatter`) -- and both face the same vulnerability: a fact's
own text can contain `[` or `]` that would otherwise hijack the markdown link
built around it (see reports/phase-3e.txt Section 7b for how that was found and
fixed for the digest). That fix, and the two-tier item-count/character-budget
truncation beside it, lives in exactly ONE place, so a future change to either
reaches every fact-list renderer instead of relying on each new caller to copy
it correctly.

Invariants this module maintains
--------------------------------
* A rendered line is always safe to embed as a markdown link label: escaping
  happens after truncation, so a cut can never land inside an escape sequence.
* A rendered line is never empty. An empty markdown label renders as a broken
  link, so text that collapses to nothing becomes a visible placeholder.
* A joined field value never exceeds `FIELD_VALUE_LIMIT`, including the
  overflow note, which is budgeted before the last line is accepted.

Everything here is pure and Discord-connection-free, per CLAUDE.md's testing
rule: escaping, truncation and the "and N more" note are testable without a
gateway, an embed, or a locale beyond the string handed in. Imports only
`lyvure.db.models` and `lyvure.i18n`, never a gateway or a service.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from typing import Final

import regex  # type: ignore[import-untyped]

from lyvure.db.models import Fact
from lyvure.i18n import t

# Discord's own hard cap on an embed field's value, not a choice made here.
# Exceeding it is a 400 from the API, i.e. no message at all.
FIELD_VALUE_LIMIT: Final = 1024

# How much of one fact's sentence a rendered line shows. A rendered line is an
# index of what a fact says, not a replacement for reading it: the sentence is
# a link to its own source message, so anyone who wants the whole of a long
# one is one click away from the message it was distilled from.
ITEM_TEXT_LIMIT: Final = 140


def inline_fact_text(text: str) -> str:
    """Flatten one fact's sentence into a single, link-safe line.

    Parameters
    ----------
    text
        A fact's stored content, which may contain newlines, arbitrary
        Unicode, and markdown metacharacters.

    Returns
    -------
    str
        A non-empty single-line string, at most `ITEM_TEXT_LIMIT` characters
        before escaping, safe to use as a markdown link label.

    Notes
    -----
    Three transformations, each load-bearing rather than cosmetic:

    * Whitespace runs collapse to single spaces. A fact entered through the
      modal can contain newlines, and one multi-line fact in a bulleted list
      turns the whole section into unreadable mush.
    * Every markdown character is escaped (`escape_display_markdown`), the
      square brackets first among them. The sentence becomes the label of a
      markdown link to its source message, and an unescaped `]` inside the
      label ends the link early, leaving the rest of the sentence and the raw
      URL spilled across the line. Escaping the rest keeps a fact from
      showing a mention, a timestamp, a spoiler or a mass mention that no
      reader can tell from Lyvure's own text.
    * Addresses and invites are defused (`defuse_links`): a fact distilled
      from a member's message may carry a URL or an invite, and Lyvure's message
      must never turn it into a link the reader can click. The only link on
      the line is the one code builds to the source message.

    Truncation happens BEFORE escaping, so a cut can never land inside an
    escape sequence and leave a trailing backslash that would eat the closing
    bracket.
    """
    # collapse_display_text also drops the format characters (category Cf:
    # bidirectional overrides, U+200B ZERO WIDTH SPACE, U+FEFF BOM, ...) a
    # member can paste, apart from the two joiners. Text that collapses to
    # nothing but those joiners is exactly as blank to a reader as true
    # whitespace, so it gets the same placeholder rather than rendering as an
    # invisible-but-technically-present link label.
    collapsed = collapse_display_text(text)
    if not collapsed or all(unicodedata.category(ch) == "Cf" for ch in collapsed):
        # A fact whose text is nothing but whitespace or zero-width
        # characters. Unreachable through the modal (it rejects blank input)
        # but cheap to survive, and an empty markdown label renders as a
        # broken link.
        return "…"
    collapsed = shorten(collapsed, ITEM_TEXT_LIMIT)
    return defuse_links(escape_display_markdown(collapsed, at_line_start=False))


def collapse_display_text(text: str) -> str:
    """Return `text` on one line, with invisible format characters removed.

    Parameters
    ----------
    text
        Text written by a model or a member, about to be displayed.

    Returns
    -------
    str
        One line: whitespace runs collapsed to single spaces, leading and
        trailing whitespace removed, and every Unicode format character
        (category Cf) dropped except the zero-width joiner and non-joiner.

    Notes
    -----
    Cf covers zero-width spaces, byte-order marks and the bidirectional
    overrides. An override can make a displayed sentence read differently from
    the text that was checked; a zero-width space can hide a word or make a
    blank label look non-empty. The two joiners are kept because emoji
    sequences and some scripts need them.
    """
    return " ".join(strip_invisible(text).split())


_KEPT_FORMAT: Final = frozenset({"\u200c", "\u200d"})


def strip_invisible(text: str) -> str:
    """Return `text` without control and format characters, newlines included.

    Parameters
    ----------
    text
        Any text.

    Returns
    -------
    str
        The text with every character of category Cc (controls, newlines and
        tabs turned into spaces) and Cf (format characters, except the
        zero-width joiner and non-joiner) removed. Replace lone surrogates
        before passing a string to Discord's UTF-8 encoder.

    Notes
    -----
    Keep joiners required by scripts and emoji. Replacing controls with
    spaces preserves word boundaries on a single line.
    """
    kept: list[str] = []
    for character in text:
        category = unicodedata.category(character)
        if category == "Cc":
            kept.append(" ")
        elif category == "Cs":
            kept.append("\ufffd")
        elif category == "Cf" and character not in _KEPT_FORMAT:
            continue
        else:
            kept.append(character)
    return "".join(kept)


# One Unicode extended grapheme cluster, including emoji and Hangul Jamo.
GRAPHEME: Final = regex.compile(r"\X")


def whole_prefix(text: str, end: int) -> str:
    """Return a prefix ending at the last display boundary at or before end.

    Notes
    -----
    One extra code point distinguishes a complete last cluster from a
    prefix of it. Neither truncation nor line wrapping rescans a long run.
    """
    if text.isascii():
        return text[:end].rstrip()
    cut = 0
    for cluster in GRAPHEME.finditer(text, 0, end + 1):
        if cluster.end() > end:
            break
        cut = cluster.end()
    return text[:cut].rstrip()


def shorten(text: str, limit: int, *, utf16: bool = True) -> str:
    """Fit a display string, reserving one unit for the ellipsis on overflow.

    Notes
    -----
    Discord wire limits count UTF-16 units. Some pre-escape editorial
    limits count code points. In both cases cut only between graphemes.
    Encoding a bounded prefix keeps the extra space O(limit).
    """
    if limit <= 0:
        return ""
    if len(text) <= limit and (not utf16 or text.isascii() or discord_units(text) <= limit):
        return text
    end = limit - 1
    if utf16 and not text.isascii():
        budget = text[:end].encode("utf-16-le", errors="replace")[: end * 2]
        end = len(budget.decode("utf-16-le", errors="ignore"))
    return whole_prefix(text, end) + "…"


# Every character Discord's markdown gives a meaning to inside a line: emphasis,
# strikethrough, spoilers, code, link labels, the angle brackets of mention,
# channel, emoji, timestamp and suppressed-link tokens, and block quotes.
_MARKDOWN_SPECIAL: Final = frozenset("\\*_~`|[]<>")

# What turns the START of a line into a block: a heading or subtext (#, -#), a
# list item (-, +, "1."), a block quote (>). Escaped only there -- in the middle
# of a sentence these characters are ordinary punctuation.
_LINE_START_SPECIAL: Final = frozenset("#-+")

# The two mentions that need no ID. A zero-width space after the "@" keeps them
# literal text wherever a message could still notify (a Components V2 text
# display, which pings like plain content); an embed never pings at all.
_MASS_MENTIONS: Final = ("@everyone", "@here")


def escape_display_markdown(text: str, *, at_line_start: bool = True) -> str:
    """Make one line of untrusted text display literally inside Discord markdown.

    Parameters
    ----------
    text
        One line of text written by a model or a member, already collapsed by
        `collapse_display_text` and cut to its display bound.
    at_line_start
        Whether the text may begin a line, where a heading, list or quote
        marker takes effect. False for text that always follows something on
        its line, such as a link label.

    Returns
    -------
    str
        The text with every markdown character backslash-escaped, so it renders
        exactly as written, and with "@everyone" and "@here" defused.

    Notes
    -----
    Escaping, not stripping: a fact or an answer may legitimately contain an
    asterisk or an underscore, and it should display. What must never happen is
    model text becoming markup -- a masked link whose label says one thing and
    whose target is another, a `<t:...>` timestamp or `<#id>` channel token
    naming something no fact says, a spoiler or code block hiding part of an
    answer, a heading or list breaking the card's layout, a mass mention. Bare
    URLs are left as they are (Discord links them, as it did in every legacy
    answer).

    Call it after cutting, never before: a cut after escaping can land between
    a backslash and the character it escapes.
    """
    escaped = "".join(
        "\\" + character if character in _MARKDOWN_SPECIAL else character for character in text
    )
    for mention in _MASS_MENTIONS:
        escaped = escaped.replace(mention, "@\u200b" + mention[1:])
    if not at_line_start:
        return escaped
    if escaped[:1] in _LINE_START_SPECIAL:
        escaped = "\\" + escaped
    else:
        # "1. text" at the start of a line is an ordered list item.
        digits = len(escaped) - len(escaped.lstrip("0123456789"))
        if digits and escaped[digits : digits + 1] in {".", ")"}:
            escaped = escaped[:digits] + "\\" + escaped[digits:]
    return escaped


# A URL scheme Discord links automatically ("https://", "http://", and any
# other "word://" a client might link). The colon is escaped.
_SCHEME: Final = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]{0,31}):(?=//)")

# Invite and link hosts Discord turns into a link or an invite card even
# without a scheme. The dot before the top-level domain is escaped.
_BARE_LINK_HOSTS: Final = re.compile(r"(?i)\b(discord|discordapp|dsc)\.(gg|com|io|me)\b|\b(www)\.")


def defuse_links(markdown: str) -> str:
    """Escape what makes Discord link an address automatically.

    Parameters
    ----------
    markdown
        Text already escaped for a markdown slot.

    Returns
    -------
    str
        The text with the colon of every "scheme://" and the dot of every bare
        invite or "www." host backslash-escaped. Discord shows the escaped
        character as itself, so the address stays readable and is not a link.

    Notes
    -----
    Lives here rather than in `lyvure.display_safety`, which re-exports it, so
    that `inline_fact_text` can use it without an import cycle.
    """
    defused = _SCHEME.sub(r"\1\\:", markdown)
    return _BARE_LINK_HOSTS.sub(_escape_host_dot, defused)


def _escape_host_dot(match: re.Match[str]) -> str:
    """Return a matched invite or "www." host with its first dot escaped."""
    host = match.group(0)
    dot = host.index(".")
    return host[:dot] + "\\" + host[dot:]


def link_label(text: str, limit: int) -> str:
    """Return untrusted text as a one-line, escaped masked-link label.

    Parameters
    ----------
    text
        The label, e.g. a channel name. Member-controlled.
    limit
        Display bound before escaping.

    Returns
    -------
    str
        A non-empty label, at most `limit` characters before escaping; "…"
        when the text collapses to nothing.
    """
    collapsed = collapse_display_text(text)
    if not collapsed:
        return "…"
    return escape_display_markdown(shorten(collapsed, limit), at_line_start=False)


def source_link(fact: Fact) -> str:
    """Return the Discord permalink to the message a fact was distilled from.

    Parameters
    ----------
    fact
        The fact whose origin to link. Its guild, channel and message IDs are
        the three components of a Discord permalink.

    Returns
    -------
    str
        An absolute `discord.com/channels/...` URL.

    Notes
    -----
    The knowledge model stores this reference instead of a second copy of the
    original text (CLAUDE.md's Fact component), and every place that renders a
    fact list pays that off the same way: a line the reader can click through
    to the message behind it is a citation, while the same line without one is
    a claim.

    A fact whose link was removed at its author's request (P7a: message ID 0)
    links to its server instead: still a working link, no longer to anyone's
    message.
    """
    if fact.message_id == 0:
        return f"https://discord.com/channels/{fact.guild_id}"
    return f"https://discord.com/channels/{fact.guild_id}/{fact.channel_id}/{fact.message_id}"


def discord_timestamp(moment: datetime) -> str:
    """Render a date that Discord localises per reader.

    Parameters
    ----------
    moment
        The instant to show. Only its date part is displayed.

    Returns
    -------
    str
        A `<t:UNIX:d>` token.

    Notes
    -----
    `<t:...:d>` is resolved by the Discord client, not by Lyvure, which is the
    only way one posted message shows a German reader 16.08.2026 and an
    American one 8/16/2026. Formatting the date here would pick one of those
    for everybody and would need a date format per locale file on top.
    """
    return f"<t:{int(moment.timestamp())}:d>"


def discord_units(text: str) -> int:
    """Budget in UTF-16 units so supplementary characters fit every client."""
    return len(text.encode("utf-16-le", errors="replace")) // 2


def fit_lines(
    lines: list[str], locale: str, *, max_items: int, more_items_key: str, total: int | None = None
) -> str:
    """Join as many rendered lines as fit, and say how many were left out.

    Parameters
    ----------
    lines
        Already-rendered prefix in display order.
    total
        Full count if the caller only rendered the first few lines.
    locale
        Locale for the overflow note.
    max_items
        Hard ceiling on how many lines may be shown, whatever the budget
        allows.
    more_items_key
        Translation key for the overflow note, taking one `count` argument.
        Supplied by the caller rather than hardcoded, so the digest and
        onboarding can each phrase their own note without this shared module
        owning either feature's vocabulary.

    Returns
    -------
    str
        The kept lines joined by newlines, with the overflow note appended
        when anything was left out. At most `FIELD_VALUE_LIMIT` characters.
        The note alone if not even one line fits.

    Notes
    -----
    Bounded by both `max_items` and `FIELD_VALUE_LIMIT`, because either alone
    leaves a hole: ten items of 4,000 characters overflow the field, and a
    hundred one-word facts fit the field but make an unreadable wall.

    Room for the note is reserved before the last line is accepted, so the note
    itself can never be what pushes the value over the limit. The "note alone"
    case is reachable only by a pathological fact, and is still preferable to
    an empty field value, which Discord rejects outright.
    """
    count = len(lines) if total is None else total
    kept: list[str] = []
    used = 0
    for index, line in enumerate(lines[:max_items]):
        would_omit = count - index - 1
        reserve = (
            discord_units(t(more_items_key, locale, count=would_omit)) + 1 if would_omit > 0 else 0
        )
        cost = discord_units(line) + (1 if kept else 0)
        if used + cost + reserve > FIELD_VALUE_LIMIT:
            break
        kept.append(line)
        used += cost

    omitted = count - len(kept)
    if omitted > 0:
        kept.append(t(more_items_key, locale, count=omitted))
    return "\n".join(kept)
