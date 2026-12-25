"""The cooldown tables drop only stamps that can no longer block anything."""

from __future__ import annotations

from lyvure.cooldown_stamps import forget_expired


def test_a_small_table_is_left_alone_even_with_expired_stamps() -> None:
    stamps = {1: 0.0, 2: 1.0}
    assert forget_expired(stamps, now=1_000.0, window=10.0, soft_limit=4) == 0
    assert stamps == {1: 0.0, 2: 1.0}


def test_a_large_table_drops_exactly_the_expired_stamps() -> None:
    stamps = {key: float(key) for key in range(10)}
    dropped = forget_expired(stamps, now=12.0, window=5.0, soft_limit=3)
    assert dropped == 8
    assert stamps == {8: 8.0, 9: 9.0}


def test_a_stamp_exactly_one_window_old_is_expired() -> None:
    stamps = {1: 0.0, 2: 0.0, 3: 9.0}
    forget_expired(stamps, now=10.0, window=10.0, soft_limit=1)
    assert stamps == {3: 9.0}


def test_live_and_future_stamps_are_always_kept() -> None:
    stamps = {key: 100.0 for key in range(50)}
    stamps[99] = 500.0
    assert forget_expired(stamps, now=101.0, window=10.0, soft_limit=1) == 0
    assert len(stamps) == 51


def test_dropping_never_changes_a_cooldown_decision() -> None:
    window = 30.0
    stamps = {key: float(key * 7 % 97) for key in range(200)}
    now = 90.0

    def blocked(table: dict[int, float], key: int) -> bool:
        last = table.get(key)
        return last is not None and now - last < window

    before = {key: blocked(stamps, key) for key in range(300)}
    forget_expired(stamps, now=now, window=window, soft_limit=10)
    assert {key: blocked(stamps, key) for key in range(300)} == before


def test_the_limit_itself_is_still_small_and_one_more_is_large() -> None:
    at_limit = {1: 0.0, 2: 0.0}
    assert forget_expired(at_limit, now=100.0, window=1.0, soft_limit=2) == 0
    over_limit = {1: 0.0, 2: 0.0, 3: 0.0}
    assert forget_expired(over_limit, now=100.0, window=1.0, soft_limit=2) == 3
