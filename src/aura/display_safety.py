"""The one place member-written text is made safe to show in a Discord message (Stufe 6d).

Facts, channel names and server names come from server chats. Wherever the
Stufe 6d looks show such text, it passes through exactly one of the three
functions here, chosen by where it lands:

* `safe_inline` -- a markdown slot (an embed description or field value, a
  Components V2 text display, a message's content), one line;
* `safe_prose` -- a markdown slot holding several lines of model-written prose
  (the legacy answer text), where emphasis may stay;
* `safe_plain` -- a slot Discord shows as plain text (an embed's author line,
  title or footer, a button label, a select option, a placeholder), one line.

Invariants this module maintains
--------------------------------
* No output contains a control character or a Unicode format character (the
  bidirectional overrides and isolates, zero-width spaces, byte-order marks),
  apart from the zero-width joiner and non-joiner some scripts and emoji
  sequences need, and the zero-width spaces this module itself inserts as
  break opportunities.
* In a markdown slot nothing member-written becomes markup: no masked link, no
  user, role or channel mention, no timestamp token, no heading, list, quote,
  spoiler or code block, no mass mention, and no automatically linked URL or
  invite -- a scheme's "://" and the dot of a known invite host are escaped,
  so the address reads as text and cannot be clicked.
* Every output is non-empty (an ellipsis stands in for text that collapses to
  nothing) and at most its limit in characters before escaping; a cut never
  lands inside an escape sequence, because escaping happens after it.
* A run of more than `LONG_RUN_CHARS` characters without a space gets a
  break opportunity at the first whole grapheme after `LONG_RUN_CHARS`, so a long
  word or a pasted hash cannot push a card wider than a phone screen.

Source links are never built from text.
`aura.rendering.source_link` builds them from IDs, and nothing here ever
produces a link.
"""

from __future__ import annotations

import unicodedata
from typing import Final

import regex  # type: ignore[import-untyped]

from aura.rendering import (
    ITEM_TEXT_LIMIT,
    defuse_links,
    discord_units,
    escape_display_markdown,
    shorten,
)

# Re-exported: the link defusing lives in aura.rendering so that the classic fact
# lines (aura.rendering.inline_fact_text) can use it without an import cycle.
__all__ = [
    "LONG_RUN_CHARS",
    "PREVIOUS_ITEM_MAX_CHARS",
    "PROSE_MAX_LINES",
    "break_long_runs",
    "defuse_links",
    "has_summary_text",
    "safe_inline",
    "safe_plain",
    "safe_prose",
    "strip_invisible",
    "summary_text",
]

# A run of non-space characters longer than this gets a break opportunity. Long
# enough that no word of any supported language is touched (German compounds in
# real chats stay under it), short enough that a phone never scrolls sideways.
LONG_RUN_CHARS: Final = 32

# One Unicode extended grapheme cluster, including emoji and Hangul Jamo.
_CLUSTER: Final = regex.compile(r"\X")
# Keep more space for the current wording than the struck-out predecessor.
PREVIOUS_ITEM_MAX_CHARS: Final = 90
# Allow for collapsed whitespace without reading an unbounded fact.
_SUMMARY_LOOKAHEAD: Final = 4

# The invisible break opportunity inserted into long runs.
_BREAK: Final = "\u200b"

# What stands in for text that collapses to nothing.
_EMPTY_PLACEHOLDER: Final = "…"

# The emphasis characters model prose may keep; everything else markdown gives
# a meaning to is escaped.
_PROSE_EMPHASIS: Final = frozenset("*_")

# How many lines of prose are kept at most; the rest is joined into the last.
PROSE_MAX_LINES: Final = 12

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


def break_long_runs(text: str, run: int = LONG_RUN_CHARS) -> str:
    """Insert a zero-width break opportunity into every run longer than `run`.

    Parameters
    ----------
    text
        One line, already collapsed.
    run
        The longest run left untouched, at least 1.

    Returns
    -------
    str
        The text with U+200B only between whole graphemes.

    Notes
    -----
    Count code points for layout. A cluster can outgrow the target
    width. Never insert an invisible character inside that cluster.
    """
    if len(text) <= run:
        return text
    pieces: list[str] = []
    streak = 0
    for cluster in text if text.isascii() else _CLUSTER.findall(text):
        if cluster.isspace():
            streak = 0
        else:
            if streak >= run:
                pieces.append(_BREAK)
                streak = 0
            streak += len(cluster)
        pieces.append(cluster)
    return "".join(pieces)


def _whole_prefix(text: str, end: int) -> str:
    """Return a prefix ending at the last display boundary at or before end.

    Notes
    -----
    One extra code point distinguishes a complete last cluster from a
    prefix of it. Neither truncation nor line wrapping rescans a long run.
    """
    if text.isascii():
        return text[:end].rstrip()
    cut = 0
    for cluster in _CLUSTER.finditer(text, 0, end + 1):
        if cluster.end() > end:
            break
        cut = cluster.end()
    return text[:cut].rstrip()


def _clean_line(text: str) -> str:
    """Collapse whitespace after one pass over controls and format characters."""
    return " ".join(strip_invisible(text).split())


def _one_line(text: str, limit: int, *, utf16: bool = False) -> str:
    """Measure whole characters in a plain or pre-escape Discord slot."""
    collapsed = _clean_line(text)
    if not collapsed:
        return _EMPTY_PLACEHOLDER
    if (discord_units(collapsed) if utf16 else len(collapsed)) <= limit:
        return collapsed
    end = max(0, limit - 1)
    if utf16:
        # Count supplementary characters twice. A split pair contributes
        # nothing, and the cluster check also protects a multi-emoji sequence.
        budget = collapsed[:end].encode("utf-16-le")[: end * 2]
        end = len(budget.decode("utf-16-le", errors="ignore"))
    return _whole_prefix(collapsed, end) + _EMPTY_PLACEHOLDER


def safe_inline(text: str, limit: int, *, at_line_start: bool = True) -> str:
    """Return member-written text as one safe line for a markdown slot.

    Parameters
    ----------
    text
        A fact's sentence, a channel or server name: untrusted.
    limit
        The most characters shown, before escaping; at least 2.
    at_line_start
        Whether the text may begin a line, where a heading, list or quote
        marker would take effect.

    Returns
    -------
    str
        One non-empty line: collapsed, cut, escaped, links defused, long runs
        broken. Displays exactly the (cut) text as written.
    """
    return _escape_inline(_one_line(text, limit), at_line_start=at_line_start)


def _escape_inline(line: str, *, at_line_start: bool) -> str:
    """Only call with a normalized, bounded line, before adding any links."""
    wrapped = break_long_runs(line)
    return defuse_links(escape_display_markdown(wrapped, at_line_start=at_line_start))


def safe_plain(text: str, limit: int, *, utf16: bool = False) -> str:
    """Return untrusted text as one line for a slot Discord shows as plain text.

    Parameters
    ----------
    text
        Untrusted text.
    limit
        The most characters, at least 2.
    utf16
        Count UTF-16 units for a slot such as a Discord autocomplete choice.

    Returns
    -------
    str
        One non-empty line, collapsed and cut. Not escaped: a plain slot shows
        a backslash literally and never renders markup or links.
    """
    return _one_line(text, limit, utf16=utf16)


def _escape_prose_line(line: str) -> str:
    """Escape one prose line for a markdown slot, keeping emphasis."""
    escaped = escape_display_markdown(line, at_line_start=True)
    # escape_display_markdown escapes the emphasis characters too; prose keeps
    # them. Undoing an escape can only ever re-enable emphasis, never a link,
    # mention or block, whose characters stay escaped.
    for character in _PROSE_EMPHASIS:
        escaped = escaped.replace("\\" + character, character)
    return escaped


def safe_prose(text: str, limit: int) -> str:
    """Return model-written prose as safe markdown, line breaks and emphasis kept.

    Parameters
    ----------
    text
        A legacy answer: free text a model wrote from member-written facts.
    limit
        The most characters shown, before escaping, at least 2.

    Returns
    -------
    str
        At most `PROSE_MAX_LINES` non-empty lines, each collapsed and escaped
        like `safe_inline` except that `*` and `_` keep their emphasis meaning;
        links defused, mass mentions defused, long runs broken. Non-empty.

    Notes
    -----
    Bold and italics are kept because the legacy prompt's answers use them and
    they cannot hide or redirect anything. Everything that could -- a masked
    link, a mention, a spoiler, a code block, a heading -- is escaped.
    """
    cut = shorten(text.replace("\r\n", "\n").replace("\r", "\n"), limit)
    lines = [_clean_line(line) for line in cut.split("\n")]
    lines = [line for line in lines if line]
    if not lines:
        return _EMPTY_PLACEHOLDER
    if len(lines) > PROSE_MAX_LINES:
        lines = [*lines[: PROSE_MAX_LINES - 1], " ".join(lines[PROSE_MAX_LINES - 1 :])]
    return "\n".join(defuse_links(_escape_prose_line(break_long_runs(line))) for line in lines)


def has_summary_text(text: str, limit: int = ITEM_TEXT_LIMIT) -> bool:
    """Require a readable item even in the shorter summary layout.

    Notes
    -----
    A format control, a lone mark or an oversized grapheme can occupy a
    database row but leave only a placeholder on screen. Check the same
    bounded prefix before ranking items or claiming an automatic post.
    Most facts start with a letter that fits without any normalization.
    """
    if limit < 2:
        return False
    if text and text[0].isalnum() and (len(text) <= limit or text[1].isascii()):
        return True
    visible = _summary_prefix(text, limit)
    return any(
        char != _EMPTY_PLACEHOLDER and unicodedata.category(char)[0] in "LNPS" for char in visible
    )


def summary_text(text: str, limit: int) -> str:
    """Return one safe summary label with a visible omission marker.

    Notes
    -----
    Reserve room before escaping and constructing any Markdown. Prefer word
    boundaries in spaced prose. In unsegmented text, keep whole code points
    and avoid a dangling joiner, combining sequence or variation selector.
    Bound work before normalizing a pathological input.
    """
    line = _summary_prefix(text, limit)
    return _escape_inline(line or _EMPTY_PLACEHOLDER, at_line_start=False)


def _summary_prefix(text: str, limit: int) -> str:
    """Use one cutoff for eligibility and rendering, before adding markup."""
    prefix = text[: limit * _SUMMARY_LOOKAHEAD]
    line = _clean_line(prefix)
    if len(line) > limit or len(text) > len(prefix):
        cut = min(len(line), max(0, limit - 1))
        if cut and not line[cut : cut + 1].isspace():
            boundary = line.rfind(" ", 0, cut)
            if boundary > 0 and unicodedata.east_asian_width(line[cut - 1]) not in {"W", "F"}:
                cut = boundary
        line = _whole_prefix(line, cut) + _EMPTY_PLACEHOLDER
    return line
