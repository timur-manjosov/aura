"""The UTC windows every plan quota counts in: the day and the calendar month.

A daily cap resets at 00:00 UTC, the same boundary every ledger already uses
(lyvure.db.connection.utc_day). The monthly answer quota and the monthly import
reset on the first of the month at 00:00 UTC. Both windows are derived here,
from one timezone-aware moment, so a day and the month it belongs to can never
disagree.

Pure functions over an injected moment: no clock is read here. A naive
datetime is refused rather than assumed to be UTC, for the reason
lyvure.db.connection.utc_day gives.

Imports only the standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise ValueError(f"a timezone-aware datetime is required, got {moment!r}")
    return moment.astimezone(UTC)


@dataclass(frozen=True)
class MonthWindow:
    """One UTC calendar month.

    Attributes
    ----------
    first_day
        The month's first day, as the `YYYY-MM-DD` day key the ledgers store.
    last_day
        The month's last day, in the same format. A row whose day key lies
        between the two (inclusive) belongs to the month.
    starts_at
        The first instant of the month (00:00 UTC on the 1st).
    resets_at
        The first instant of the next month: when the month's quota resets.
    """

    first_day: str
    last_day: str
    starts_at: datetime
    resets_at: datetime


def _first_of_next_month(day: date) -> date:
    if day.month == 12:
        return date(day.year + 1, 1, 1)
    return date(day.year, day.month + 1, 1)


def month_window(moment: datetime) -> MonthWindow:
    """Return the UTC calendar month a moment falls in.

    Parameters
    ----------
    moment
        A timezone-aware instant, in any offset.

    Returns
    -------
    MonthWindow
        The month's day keys and its two boundaries.

    Raises
    ------
    ValueError
        If `moment` is naive, or lies in December of year 9999 (no next month
        to reset at).

    Notes
    -----
    Day keys rather than timestamps are what a count compares, because every
    ledger already stores a UTC day key and indexes it; a row is in the month
    exactly when its day is, so the window and the daily cap share one notion
    of "when".
    """
    today = _as_utc(moment).date()
    first = today.replace(day=1)
    next_first = _first_of_next_month(first)
    last = next_first - timedelta(days=1)
    return MonthWindow(
        first_day=first.isoformat(),
        last_day=last.isoformat(),
        starts_at=datetime.combine(first, time(0), tzinfo=UTC),
        resets_at=datetime.combine(next_first, time(0), tzinfo=UTC),
    )


def next_day_start(moment: datetime) -> datetime:
    """Return 00:00 UTC of the day after `moment`: when every daily cap resets.

    Parameters
    ----------
    moment
        A timezone-aware instant.

    Returns
    -------
    datetime
        Timezone-aware, UTC.

    Raises
    ------
    ValueError
        If `moment` is naive.
    """
    today = _as_utc(moment).date()
    return datetime.combine(today + timedelta(days=1), time(0), tzinfo=UTC)
