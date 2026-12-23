"""Pure Unicode comparisons for lookup, calendars and knowledge review.

Notes
-----
Comparison forms must never replace stored text, source quotations or model
input. Search tolerates omitted Latin accents. Claim equality retains them.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Final

_NON_ASCII_RUN: Final = re.compile(r"[^\x00-\x7f]+")
UNSEGMENTED_LETTERS: Final = "぀-ヿ㐀-䶿一-鿿가-힯"
_CJK_BOUNDARY: Final = re.compile(rf"(?<=[{UNSEGMENTED_LETTERS}]) (?=[{UNSEGMENTED_LETTERS}])")


def join_unsegmented(text: str) -> str:
    """Ignore optional spaces within kana, ideographs and Hangul only."""
    return _CJK_BOUNDARY.sub("", text) if not text.isascii() else text


def comparable(text: str) -> str:
    """Fold width and case and remove invisible formatting, keeping diacritics."""
    if text.isascii():
        return text.casefold()
    # A printable string contains no format characters, even in scripts
    # outside the compact Latin lookup below.
    visible = text if text.isprintable() else _NON_ASCII_RUN.sub(_without_format_characters, text)
    return unicodedata.normalize("NFKC", visible).casefold()


# Latin letters with a stroke or a ligature have no canonical decomposition, so
# removing combining marks cannot fold them. Folded explicitly, for the same
# reason umlauts are: people type without them ("nasil" for "nasıl", "lodz" for
# "łódź", "oeuvre" for "œuvre").
_UNDECOMPOSABLE_LATIN: Final[Mapping[int, str]] = str.maketrans(
    {"ı": "i", "ł": "l", "đ": "d", "ø": "o", "ħ": "h", "ŧ": "t", "œ": "oe", "æ": "ae"}
)


def normalize(text: str) -> str:
    """Return text in the one form every comparison here uses.

    Parameters
    ----------
    text
        Any string.

    Returns
    -------
    str
        `text` with invisible format characters (category Cf: zero-width
        space, joiners, soft hyphen, BOM) removed, NFKC-normalized (full-width
        Latin becomes ASCII), case-folded (Greek final sigma becomes sigma,
        "ß" becomes "ss"), and with diacritics removed from Latin letters only
        ("Ü" -> "u", "İ" -> "i", "ł" -> "l").

    Notes
    -----
    Removing Cf characters keeps "Mentor<ZWSP>iat" one word; without it the
    zero-width space split the word and the match dropped from 0.89 to 0.26
    (the diagnosis' attack pass).

    Marks are removed only after a Latin letter. Elsewhere a mark can carry
    meaning, and after NFC the common ones are part of their letter anyway.

    Width and case folding must precede the compact lookup. If any
    remaining mark might depend on a neighbour, use the contextual
    rule for the entire string. Neither path retains any user text.
    """
    if text.isascii():
        # Nothing below could change an ASCII string except its case.
        return text.casefold()
    folded = comparable(text)
    if not _CONTEXTUAL.search(folded):
        return folded.translate(_LATIN_TABLE)
    return _remove_accents(folded)


def _remove_accents(text: str) -> str:
    """Apply the reference rule, preserving marks after non-Latin bases."""
    decomposed = unicodedata.normalize("NFD", text.translate(_UNDECOMPOSABLE_LATIN))
    pieces: list[str] = []
    copied_up_to = 0
    for run in _NON_ASCII_RUN.finditer(decomposed):
        start, end = run.span()
        pieces.append(decomposed[copied_up_to:start])
        # The character a mark would belong to: the last one kept. Before the
        # run that is an ASCII character, and ASCII is never removed.
        previous = decomposed[start - 1] if start else ""
        for character in run.group():
            if unicodedata.category(character) == "Mn" and previous and _is_latin(previous):
                continue
            pieces.append(character)
            previous = character
        copied_up_to = end
    pieces.append(decomposed[copied_up_to:])
    return unicodedata.normalize("NFC", "".join(pieces))


def _without_format_characters(run: re.Match[str]) -> str:
    """Return one matched run of characters without its category-Cf characters."""
    return "".join(
        character for character in run.group() if unicodedata.category(character) != "Cf"
    )


def _is_latin(character: str) -> bool:
    """Report whether a character is a Latin letter."""
    return unicodedata.name(character, "").startswith("LATIN")


# Basic and extended Latin through Extended-B, Latin Extended Additional
# and general punctuation. No combining mark starts a decomposition in
# these ranges. Each folded character therefore contributes independently.
_BLOCKS: Final = ((0, 0x024F), (0x1E00, 0x1EFF), (0x2000, 0x206F))
_CONTEXTUAL: Final = re.compile("[^" + "".join(f"{chr(a)}-{chr(b)}" for a, b in _BLOCKS) + "]")


def _latin_table() -> dict[int, str]:
    """Derive the fast substitutions from the reference rule at import time."""
    return {
        code: plain
        for start, end in _BLOCKS
        for code in range(start, end + 1)
        if (plain := _remove_accents(chr(code))) != chr(code)
    }


_LATIN_TABLE: Final = _latin_table()
