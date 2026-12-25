"""Accelerated calendar and word comparisons remain character exact."""

from __future__ import annotations

import unicodedata
from unittest.mock import patch

from lyvure.text_normalization import comparable, normalize
from tests.test_retrieval_lexical import reference_normalize

_RANGES = ((0, 0x250), (0x1E00, 0x1F00), (0x2000, 0x2070))


def test_latin_blocks_and_join_boundaries_use_the_same_reference() -> None:
    for start, end in _RANGES:
        for i in range(start, end):
            letter = chr(i)
            for raw in (letter, f"Æ{letter}ą", f"ç{letter}カ\u3099", f"q{letter}\u0301"):
                assert normalize(raw) == reference_normalize(raw)
                visible = "".join(c for c in raw if unicodedata.category(c) != "Cf")
                assert comparable(raw) == unicodedata.normalize("NFKC", visible).casefold()


def test_repeated_latin_accents_do_not_need_per_letter_property_lookups() -> None:
    """Compare a full-length rule without repeatedly asking for Unicode names."""
    text = "L’étage réservé près du café. Łódź – Straße, ação, Çarşamba. " * 30
    expected = reference_normalize(text)
    with patch.object(unicodedata, "name", wraps=unicodedata.name) as lookup:
        folded = normalize(text)
    assert folded == expected
    assert lookup.call_count == 0
