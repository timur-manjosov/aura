"""The purge job: re-applies the deletion ledger, purges servers Lyvure left, applies retention.

One cycle (`run_purge_cycle`), run at start-up's end and then every
DATA_PURGE_CHECK_INTERVAL_SECONDS by `run_purge_sweeper`:

1. **Ledger.** Pending and restored operations are re-applied (see
   `lyvure.privacy.requests.reapply_ledger`). Always on, whatever the mode:
   requested deletions are not the purge job's to postpone.
2. **Servers Lyvure left.** For every departure whose period has ended: if Lyvure
   is back in that server, the mark is cleared; otherwise, in DELETE mode the
   server's data is purged (and recorded in the ledger), in REPORT mode the
   purge is run as a dry run and its counts are logged. Nothing happens while
   the gateway is not ready, because "not in the server" can only be judged
   from a live, complete guild list.
3. **Retention.** The retention rules run for real in DELETE mode and as a
   dry run in REPORT mode.

Every log line is counts and guild IDs, never content. A failing cycle is
logged and the next one runs on schedule; the job never stops on its own.

Imports `lyvure.db.deletion`, `lyvure.db.guild_departures` and `lyvure.privacy`.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Protocol

import aiosqlite

from lyvure.config import DataPurgeMode, Settings
from lyvure.db.connection import connection_lock, utc_now
from lyvure.db.deletion import (
    DeletionCounts,
    RetentionPolicy,
    apply_retention,
    checkpoint_erasure,
    purge_guild,
)
from lyvure.db.guild_departures import clear_departure, due_departures
from lyvure.privacy.ledger import DeletionLedger
from lyvure.privacy.requests import execute_departure, reapply_ledger

logger = logging.getLogger(__name__)


class GuildPresence(Protocol):
    """What the purge job needs to know from the Discord gateway."""

    def is_ready(self) -> bool:
        """Report whether the gateway connection is live and its guild list complete."""
        ...

    def is_member_of(self, guild_id: int) -> bool:
        """Report whether Lyvure is in this server right now (an unavailable server counts)."""
        ...


def _absent(presence: GuildPresence, guild_id: int) -> bool:
    """Read both gateway signals in the claim's critical section."""
    return presence.is_ready() and not presence.is_member_of(guild_id)


@dataclass
class PurgeCycleReport:
    """What one cycle did or, in report mode, would have done.

    Attributes
    ----------
    reapplied
        Rows removed again by the ledger.
    purged
        Per server purged in this cycle (DELETE mode).
    would_purge
        Per server due but only reported (REPORT mode).
    returned
        Servers whose departure was cleared because Lyvure is back.
    retention
        The retention rules' counts (real or dry, by mode).
    skipped_not_ready
        True when the departure step was skipped because the gateway was not ready.
    """

    reapplied: DeletionCounts = field(default_factory=DeletionCounts)
    purged: dict[int, DeletionCounts] = field(default_factory=dict)
    would_purge: dict[int, DeletionCounts] = field(default_factory=dict)
    returned: list[int] = field(default_factory=list)
    retention: DeletionCounts = field(default_factory=DeletionCounts)
    skipped_not_ready: bool = False


def retention_policy(settings: Settings) -> RetentionPolicy:
    """Return the retention periods configured in the settings.

    Parameters
    ----------
    settings
        Loaded configuration.

    Returns
    -------
    RetentionPolicy
        The three periods, and with PLAN_TIERS_ENABLED the held queue's.
    """
    return RetentionPolicy(
        proactive_signal_days=settings.proactive_signal_retention_days,
        ask_member_id_days=settings.ask_member_id_retention_days,
        onboarding_send_days=settings.onboarding_send_retention_days,
        held_queue_days=(settings.plan_held_queue_days if settings.plan_tiers_enabled else None),
    )


async def prepare_for_service(
    db: aiosqlite.Connection, *, settings: Settings, now: datetime
) -> None:
    """Finish local cleanup before any restored row becomes visible.

    Notes
    -----
    Apply age limits only in delete mode. Always checkpoint: an interrupted
    scrub may already have removed the rows while old WAL frames survived.
    Determining guild membership still requires a connected gateway.
    """
    if settings.data_purge_mode is DataPurgeMode.DELETE:
        counts = await apply_retention(db, now=now, policy=retention_policy(settings))
        if counts.total:
            logger.info("Startup retention removed or detached %d records.", counts.total)
    async with connection_lock(db):
        await checkpoint_erasure(db)


async def run_purge_cycle(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    presence: GuildPresence,
    *,
    settings: Settings,
    now: datetime,
) -> PurgeCycleReport:
    """Run one cycle of the purge job.

    Parameters
    ----------
    db
        The main database.
    ledger
        The deletion ledger.
    presence
        The gateway's view of which servers Lyvure is in.
    settings
        Loaded configuration (mode and periods).
    now
        The cycle's moment; also the bound of any purge it executes.

    Returns
    -------
    PurgeCycleReport
        What happened.
    """
    report = PurgeCycleReport()
    report.reapplied = await reapply_ledger(db, ledger)
    deleting = settings.data_purge_mode is DataPurgeMode.DELETE

    if not presence.is_ready():
        report.skipped_not_ready = True
    else:
        for departure in await due_departures(db, now=now):
            # The last check before anything is destroyed: Discord's own
            # current answer, not the mark written when Lyvure left.
            if not presence.is_ready():
                report.skipped_not_ready = True
                break
            if presence.is_member_of(departure.guild_id):
                if await clear_departure(db, guild_id=departure.guild_id, expected=departure):
                    report.returned.append(departure.guild_id)
                continue
            if deleting:
                result = await execute_departure(
                    db,
                    ledger,
                    departure=departure,
                    still_absent=partial(_absent, presence, departure.guild_id),
                    now=now,
                )
                if result is not None:
                    report.purged[departure.guild_id] = result
                elif not presence.is_ready():
                    report.skipped_not_ready = True
                    break
            else:
                report.would_purge[departure.guild_id] = await purge_guild(
                    db, guild_id=departure.guild_id, before=now, dry_run=True
                )

    report.retention = await apply_retention(
        db, now=now, policy=retention_policy(settings), dry_run=not deleting
    )

    for guild_id, counts in report.would_purge.items():
        logger.info(
            "Purge job (report only): server %s left Lyvure more than %d day(s) ago; a purge "
            "would delete %s",
            guild_id,
            settings.guild_purge_grace_days,
            counts.summary(),
        )
    for guild_id in report.returned:
        logger.info("Purge job: Lyvure is back in server %s; its data is kept", guild_id)
    if report.retention.total:
        logger.info(
            "Purge job retention (%s): %s",
            "deleted" if deleting else "report only, nothing deleted",
            report.retention.summary(),
        )
    if report.skipped_not_ready:
        logger.info("Purge job: gateway not ready; departed servers are checked next cycle")
    return report


async def run_purge_sweeper(
    db: aiosqlite.Connection,
    ledger: DeletionLedger,
    presence: GuildPresence,
    *,
    settings: Settings,
) -> None:
    """Run the purge job forever, one cycle per interval.

    Parameters
    ----------
    db
        The main database.
    ledger
        The deletion ledger.
    presence
        The gateway's view of which servers Lyvure is in.
    settings
        Loaded configuration.

    Returns
    -------
    None
        Only ever ends by cancellation.
    """
    interval = settings.data_purge_check_interval_seconds
    logger.info(
        "Purge job started: every %.0fs, mode=%s, %d day(s) after Lyvure leaves a server",
        interval,
        settings.data_purge_mode.value,
        settings.guild_purge_grace_days,
    )
    while True:
        try:
            await run_purge_cycle(db, ledger, presence, settings=settings, now=utc_now())
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Purge job cycle failed; the next cycle runs on schedule")
        await asyncio.sleep(interval)
