"""Cutting a member's message to the prompt limit without breaking a character.

The cost ceiling of one answer depends on how large its prompt can get, so
every proactive message and every /lyvure-ask question is cut to
PLAN_MESSAGE_PROMPT_CHARS characters before it is scored or put in a prompt
(Stufe 6a). A plain slice can cut between a base letter and the combining
mark, variation selector or zero-width joiner that belongs to it, leaving a
different visible character, or keep a lone surrogate that no encoder
accepts. This module cuts only at a boundary where both sides are complete.

Imports only the standard library.
"""

from __future__ import annotations

import unicodedata
from typing import Final

ELLIPSIS: Final = "…"

# Code points that attach to the character before them: cutting right before
# one would separate it from its base.
_ZERO_WIDTH_JOINER: Final = "\u200d"
_JOINING_CATEGORIES: Final = frozenset({"Mn", "Mc", "Me"})


def _is_surrogate(character: str) -> bool:
    return "\ud800" <= character <= "\udfff"


def _attaches_to_previous(character: str) -> bool:
    """Report whether `character` belongs to the cluster of the character before it."""
    if unicodedata.category(character) in _JOINING_CATEGORIES:
        return True
    if "\ufe00" <= character <= "\ufe0f" or "\U000e0100" <= character <= "\U000e01ef":
        return True  # variation selectors
    if "\U0001f3fb" <= character <= "\U0001f3ff":
        return True  # emoji skin-tone modifiers
    return "\U000e0020" <= character <= "\U000e007f"  # emoji tag sequences


def _is_regional_indicator(character: str) -> bool:
    return "\U0001f1e6" <= character <= "\U0001f1ff"


def _splits_a_flag(text: str, end: int) -> bool:
    """Report whether cutting at `end` separates the two halves of a flag."""
    run = 0
    index = end - 1
    while index >= 0 and _is_regional_indicator(text[index]):
        run += 1
        index -= 1
    return run % 2 == 1 and end < len(text) and _is_regional_indicator(text[end])


def _safe_cut(text: str, end: int) -> int:
    """Move `end` left until text[:end] ends on a complete cluster."""
    while end > 0:
        if _splits_a_flag(text, end):
            end -= 1
            continue
        following = text[end] if end < len(text) else ""
        previous = text[end - 1]
        if following and (_attaches_to_previous(following) or following == _ZERO_WIDTH_JOINER):
            end -= 1
            continue
        if previous == _ZERO_WIDTH_JOINER or _is_surrogate(previous):
            end -= 1
            continue
        break
    return end


def cut_message(text: str, limit: int) -> str:
    """Cut `text` to at most `limit` characters, the ellipsis included.

    Parameters
    ----------
    text
        The member's message, as Discord delivered it.
    limit
        The most characters the result may have. At least 1.

    Returns
    -------
    str
        `text` when it fits (only lone surrogates removed). Otherwise its longest prefix that ends
        on a complete character cluster (never between a base and a combining
        mark, a variation selector, a skin-tone modifier, a zero-width joiner
        sequence or the two halves of a flag, and never on a lone surrogate), followed by "…", in at
        most `limit` characters. Lone surrogates anywhere in the kept part are
        dropped, so the result always encodes as UTF-8.

    Raises
    ------
    ValueError
        If `limit` is smaller than 1.

    Notes
    -----
    A cluster longer than the whole limit (a pathological run of combining
    marks) leaves nothing to keep; the result is then the ellipsis alone, which
    is still within the limit and still valid text.
    """
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    if len(text) <= limit:
        return "".join(character for character in text if not _is_surrogate(character))
    end = _safe_cut(text, limit - len(ELLIPSIS))
    kept = "".join(character for character in text[:end] if not _is_surrogate(character))
    return kept + ELLIPSIS
