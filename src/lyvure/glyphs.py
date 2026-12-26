"""The symbols Lyvure's Discord messages may use, and the check that nothing else slips in (Stufe 6d).

The brand has no colourful emoji. Discord's clients turn many ordinary symbols
into colour emoji on their own -- every character Unicode marks as `Emoji`
(✅, ❌, ⚠, ▪, ↗, ⌛ ...), and any character followed by the variation
selector U+FE0F -- and they do it differently on Android, iOS and the desktop.
So the Stufe 6d looks use only the short list below, each checked against
Unicode 16.0's emoji-data.txt: none of them has the Emoji property, so no
client draws them in colour.

The shapes carry the brand's shape language into text: the slanted cut is Lyvure,
the solid square a current fact, the outlined square something superseded or
still open. Words always say the same thing next to them -- a shape is never
the only carrier of a meaning.

Share the theme with classic embeds and Components V2.
"""

from __future__ import annotations

import unicodedata
from typing import Final

from lyvure.theme import ACCENT_COLORS, KIND_SYMBOLS, MessageKind

CUT: Final = KIND_SYMBOLS[MessageKind.ANSWER]
OPEN_CUT: Final = KIND_SYMBOLS[MessageKind.PROACTIVE]
SOLID: Final = "\u25a0"  # ■ a current fact
OUTLINE: Final = "\u25a1"  # □ superseded, or still open
DIAMOND: Final = "\u25c6"  # ◆ the plan
QUARTER: Final = "\u25d4"  # ◔ a limit (a clock face)
LINES: Final = "\u2261"  # ≡ a digest: a short page of lines
ARROW: Final = "\u2192"  # → replaced by; leads to
HOOK: Final = "\u21b3"  # ↳ a detail under the line above
CHECK: Final = "\u2713"  # ✓ done
CROSS: Final = "\u2715"  # ✕ refused or failed
TRIANGLE: Final = "\u25b3"  # △ attention
DOT: Final = "\u00b7"  # · separator
BULLET: Final = "\u2022"  # • list item
ELLIPSIS: Final = "\u2026"  # … cut

# Classic embeds use the same strips as the corresponding cards.
BRAND_ACCENT: Final = ACCENT_COLORS[MessageKind.ANSWER]
REVIEW_ACCENT: Final = ACCENT_COLORS[MessageKind.RELATED]
WARNING_ACCENT: Final = ACCENT_COLORS[MessageKind.ERROR]
DIGEST_ACCENT: Final = ACCENT_COLORS[MessageKind.DIGEST]
ONBOARDING_ACCENT: Final = ACCENT_COLORS[MessageKind.ONBOARDING]
PROACTIVE_ACCENT: Final = ACCENT_COLORS[MessageKind.PROACTIVE]

# Every non-letter, non-digit symbol the Stufe 6d looks may draw. Punctuation of
# running text (Unicode categories P*), the superscript digits of citations and
# letters of every script are allowed anyway; see `unapproved_symbols`.
APPROVED_SYMBOLS: Final[frozenset[str]] = frozenset(
    {
        CUT,
        OPEN_CUT,
        SOLID,
        OUTLINE,
        DIAMOND,
        QUARTER,
        LINES,
        ARROW,
        HOOK,
        CHECK,
        CROSS,
        TRIANGLE,
        DOT,
        BULLET,
        ELLIPSIS,
        "\u2009",  # thin space between citations
        "\u200b",  # zero-width break opportunity (lyvure.display_safety)
    }
)

# Characters the Emoji property covers below U+10000 (Unicode 16.0,
# emoji-data.txt), as inclusive ranges.
_BMP_EMOJI_RANGES: Final[tuple[tuple[int, int], ...]] = (
    (0x00A9, 0x00A9), (0x00AE, 0x00AE), (0x203C, 0x203C), (0x2049, 0x2049),
    (0x2122, 0x2122), (0x2139, 0x2139), (0x2194, 0x2199), (0x21A9, 0x21AA),
    (0x231A, 0x231B), (0x2328, 0x2328), (0x23CF, 0x23CF), (0x23E9, 0x23F3),
    (0x23F8, 0x23FA), (0x24C2, 0x24C2), (0x25AA, 0x25AB), (0x25B6, 0x25B6),
    (0x25C0, 0x25C0), (0x25FB, 0x25FE), (0x2600, 0x2604), (0x260E, 0x260E),
    (0x2611, 0x2611), (0x2614, 0x2615), (0x2618, 0x2618), (0x261D, 0x261D),
    (0x2620, 0x2620), (0x2622, 0x2623), (0x2626, 0x2626), (0x262A, 0x262A),
    (0x262E, 0x262F), (0x2638, 0x263A), (0x2640, 0x2640), (0x2642, 0x2642),
    (0x2648, 0x2653), (0x265F, 0x2660), (0x2663, 0x2663), (0x2665, 0x2666),
    (0x2668, 0x2668), (0x267B, 0x267B), (0x267E, 0x267F), (0x2692, 0x2697),
    (0x2699, 0x2699), (0x269B, 0x269C), (0x26A0, 0x26A1), (0x26A7, 0x26A7),
    (0x26AA, 0x26AB), (0x26B0, 0x26B1), (0x26BD, 0x26BE), (0x26C4, 0x26C5),
    (0x26C8, 0x26C8), (0x26CE, 0x26CF), (0x26D1, 0x26D1), (0x26D3, 0x26D4),
    (0x26E9, 0x26EA), (0x26F0, 0x26F5), (0x26F7, 0x26FA), (0x26FD, 0x26FD),
    (0x2702, 0x2702), (0x2705, 0x2705), (0x2708, 0x270D), (0x270F, 0x270F),
    (0x2712, 0x2712), (0x2714, 0x2714), (0x2716, 0x2716), (0x271D, 0x271D),
    (0x2721, 0x2721), (0x2728, 0x2728), (0x2733, 0x2734), (0x2744, 0x2744),
    (0x2747, 0x2747), (0x274C, 0x274C), (0x274E, 0x274E), (0x2753, 0x2755),
    (0x2757, 0x2757), (0x2763, 0x2764), (0x2795, 0x2797), (0x27A1, 0x27A1),
    (0x27B0, 0x27B0), (0x27BF, 0x27BF), (0x2934, 0x2935), (0x2B05, 0x2B07),
    (0x2B1B, 0x2B1C), (0x2B50, 0x2B50), (0x2B55, 0x2B55), (0x3030, 0x3030),
    (0x303D, 0x303D), (0x3297, 0x3297), (0x3299, 0x3299),
)  # fmt: skip

_VARIATION_SELECTOR_16: Final = "\ufe0f"
_ASCII_END: Final = 0x80
_KEPT_JOINERS: Final = frozenset({"\u200c", "\u200d"})
# The supplementary planes' symbol and pictograph blocks, where every emoji
# above U+FFFF lives (Mahjong tiles to Symbols and Pictographs Extended-A).
# Treated as emoji as a whole, which is stricter than the data.
_SUPPLEMENTARY_EMOJI_START: Final = 0x1F000
_SUPPLEMENTARY_EMOJI_END: Final = 0x1FAFF


def is_emoji(character: str) -> bool:
    """Report whether a client may draw `character` as a colour emoji.

    Parameters
    ----------
    character
        One character.

    Returns
    -------
    bool
        True for U+FE0F, for every character with the Emoji property below
        U+10000, and for everything in U+1F000-U+1FAFF.
    """
    code = ord(character)
    if character == _VARIATION_SELECTOR_16:
        return True
    if _SUPPLEMENTARY_EMOJI_START <= code <= _SUPPLEMENTARY_EMOJI_END:
        return True
    return any(low <= code <= high for low, high in _BMP_EMOJI_RANGES)


def unapproved_symbols(text: str) -> set[str]:
    """Return every symbol in `text` the Stufe 6d looks may not draw.

    Parameters
    ----------
    text
        A rendered message part.

    Returns
    -------
    set[str]
        Each character that may render as an emoji, and each symbol (Unicode
        category S*) or format character outside `APPROVED_SYMBOLS`. ASCII,
        the two zero-width joiners, and letters, digits (superscripts
        included), punctuation and spaces of every script are always allowed.
        Empty when the text is clean.

    Notes
    -----
    Meant for what Lyvure itself draws -- templates, labels, symbols. A fact a
    member wrote may contain any emoji; that is their content, shown as written.
    """
    found: set[str] = set()
    for character in text:
        if character in APPROVED_SYMBOLS:
            continue
        if is_emoji(character):
            found.add(character)
            continue
        if ord(character) < _ASCII_END or character in _KEPT_JOINERS:
            continue
        category = unicodedata.category(character)
        if category.startswith("S") or category == "Cf":
            found.add(character)
    return found
