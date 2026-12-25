"""Only JSON values representable on the next transport may enter the bot."""

from __future__ import annotations

import json

import pytest

from lyvure.internal_json import parse_strict_json_object


@pytest.mark.parametrize("item", [b"1e309", b"-1e999", rb'"\ud800"', rb'{"\udc00":0}'])
def test_nested_values_remain_finite_and_valid_unicode(item: bytes) -> None:
    assert parse_strict_json_object(b'{"data":[[' + item + b"]]}") is None


def test_a_complete_unicode_pair_and_a_finite_value_round_trip() -> None:
    data = {"🍎": [1.25e200, "☆", "\\ud800"]}
    assert parse_strict_json_object(json.dumps(data).encode()) == data
