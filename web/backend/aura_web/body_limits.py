"""Bounds shared by the two independent HTTP transports."""

from __future__ import annotations


def declared_over_limit(header: str | None, limit: int) -> bool:
    """Compare an ASCII byte count without parsing an unbounded integer.

    Notes
    -----
    A missing or unusable hint never waives the check on each frame.
    Compare significant digits first so padding cannot change the result.
    """
    if not header or not header.isascii() or not header.isdecimal():
        return False
    digits = header.lstrip("0") or "0"
    bound = str(limit)
    return (len(digits), digits) > (len(bound), bound)
