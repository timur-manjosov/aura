"""Source times shared by answer validity and care, without either workflow."""

from datetime import UTC, datetime, timedelta
from typing import Final

from aura.db.models import Fact

# Discord snowflakes carry their creation time; a fact's message ID is the
# moment its source was written, which is what "tomorrow" in it refers to.
_DISCORD_EPOCH_MS: Final = 1_420_070_400_000
_SNOWFLAKE_TIME_SHIFT: Final = 22

_CLOCK_SKEW: Final = timedelta(minutes=5)


def fact_written_at(fact: Fact) -> datetime:
    """Return when a fact's source message was written.

    Parameters
    ----------
    fact
        The fact.

    Returns
    -------
    datetime
        The time in its Discord message ID, when that is a plausible moment
        (after Discord's epoch, not after the fact was stored); otherwise the
        fact's own creation time.

    Notes
    -----
    A relative word ("tomorrow") is read relative to when it was written. A
    fact confirmed days after its message must not move "tomorrow" by those
    days, so the message's time wins whenever it can be trusted.
    """
    created = fact.created_at if fact.created_at.tzinfo else fact.created_at.replace(tzinfo=UTC)
    if fact.message_id >> _SNOWFLAKE_TIME_SHIFT <= 0:
        return created
    millis = (fact.message_id >> _SNOWFLAKE_TIME_SHIFT) + _DISCORD_EPOCH_MS
    try:
        written = datetime.fromtimestamp(millis / 1000, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return created
    if written - created > _CLOCK_SKEW:
        return created
    return written
