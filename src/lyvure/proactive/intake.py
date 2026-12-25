"""An in-memory buffer for the pre-gate message counts (6c, lyvure.db.proactive_intake).

Counting every message Lyvure sees with one write each would put a commit on the
hot path of every human message in every server. The buffer counts in memory
and writes the totals at most once per `flush_interval` -- from the message
handler itself, so no extra task exists -- and once more at shutdown.

Invariants
----------
* Bounded: at most `max_keys` distinct (guild, day, reason) keys are held; a
  count for a new key beyond that is dropped (and counted in `dropped`), never
  allowed to grow memory without bound.
* A failed write drops the batch with one WARNING; the counts are diagnostics,
  and keeping them would let a broken database grow the buffer.
* Never raises out of `note` or `flush_if_due`: the message pipeline must not
  fail because a counter did.

Imports lyvure.db only.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timedelta
from typing import Final

import aiosqlite

from lyvure.db.connection import utc_day
from lyvure.db.proactive_intake import IntakeReason, add_intake_counts

logger = logging.getLogger(__name__)

DEFAULT_FLUSH_INTERVAL: Final = timedelta(seconds=60)
DEFAULT_MAX_KEYS: Final = 10_000


class IntakeCounter:
    """Counts pre-gate outcomes per guild and UTC day and writes them in batches.

    Parameters
    ----------
    flush_interval
        The least time between two writes.
    max_keys
        The most distinct (guild, day, reason) keys held between writes.

    Attributes
    ----------
    dropped
        Counts lost because the buffer was full or a write failed.
    """

    def __init__(
        self,
        *,
        flush_interval: timedelta = DEFAULT_FLUSH_INTERVAL,
        max_keys: int = DEFAULT_MAX_KEYS,
    ) -> None:
        if max_keys < 1:
            raise ValueError("max_keys must be at least 1")
        self._flush_interval = flush_interval
        self._max_keys = max_keys
        self._counts: Counter[tuple[int, str, IntakeReason]] = Counter()
        self._last_flush: datetime | None = None
        self._draining: dict[int, Counter[tuple[int, str, IntakeReason]]] = {}
        self.dropped = 0

    def note(self, guild_id: int, reason: IntakeReason, *, now: datetime) -> None:
        """Count one message for `guild_id` under `reason` on `now`'s UTC day.

        Parameters
        ----------
        guild_id
            The guild.
        reason
            What happened to the message.
        now
            Timezone-aware moment.

        Returns
        -------
        None
        """
        try:
            key = (guild_id, utc_day(now), reason)
        except ValueError:
            self.dropped += 1
            return
        if key not in self._counts and len(self._counts) >= self._max_keys:
            self.dropped += 1
            return
        self._counts[key] += 1

    def forget_guild(self, guild_id: int) -> None:
        """Withdraw live and queued aggregates before a purge can finish."""
        for batch in (self._counts, *self._draining.values()):
            for key in list(batch):
                if key[0] == guild_id:
                    del batch[key]

    def pending(self) -> dict[tuple[int, str, IntakeReason], int]:
        """Return a copy of the counts not yet written."""
        return dict(self._counts)

    async def flush_if_due(self, conn: aiosqlite.Connection, *, now: datetime) -> None:
        """Write the buffered counts when `flush_interval` has passed since the last write.

        Parameters
        ----------
        conn
            Open database connection.
        now
            Timezone-aware moment.

        Returns
        -------
        None
        """
        if self._last_flush is None:
            # The first call only starts the clock, so a restart loop cannot
            # turn every first message into a write.
            self._last_flush = now
            return
        if now - self._last_flush < self._flush_interval and now >= self._last_flush:
            return
        await self.flush(conn, now=now)

    async def flush(self, conn: aiosqlite.Connection, *, now: datetime) -> None:
        """Write every buffered count now; drop them on failure.

        Parameters
        ----------
        conn
            Open database connection.
        now
            Timezone-aware moment.

        Returns
        -------
        None
        """
        self._last_flush = now
        if not self._counts:
            return
        batch, self._counts = self._counts, Counter()
        self._draining[id(batch)] = batch
        try:
            await add_intake_counts(conn, batch, now=now)
        except Exception:
            self.dropped += sum(batch.values())
            logger.warning("Could not write %d proactive intake counts; dropped", len(batch))
        finally:
            del self._draining[id(batch)]
