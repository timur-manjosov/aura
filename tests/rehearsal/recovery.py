"""Online snapshot, member UI, departure, ledger suffix replay and physical checks."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final
from unittest.mock import patch

import aiosqlite
import discord

from discord_fakes import FakeAuthor, FakeGuild
from lyvure.commands.privacy import DeletionConfirmView, PrivacyView, privacy_command
from lyvure.db import encryption, recovery
from lyvure.db.connection import connection_lock, utc_day, utc_iso, write_transaction
from lyvure.db.deletion import OPERATION_HISTORY_DAYS, REMOVED_ID
from lyvure.db.guild_departures import mark_departed
from lyvure.db.models import Fact
from lyvure.db.repository import create_fact, get_export_snapshot, get_guild_facts, link_facts
from lyvure.i18n import t
from lyvure.privacy.export import MAX_EXPORT_FILE_BYTES, build_export
from lyvure.privacy.ledger import LedgerEntry
from lyvure.privacy.requests import reapply_ledger
from lyvure.privacy.sweeper import run_purge_cycle
from lyvure.vector_index import VectorIndex, active_index
from tests.offline_storage import LocalStore
from tests.rehearsal.fleet import GUILDS, Community, Fleet
from tests.rehearsal.invocation import Invocation
from tests.rehearsal.traffic import ARCHIVE, DIMENSION, Work, traffic, vector
from tests.test_deletion_ledger import FakePresence

ERASE: Final = "retired-rehearsal-marker"
DEPARTED: Final = 90_001
ARCHIVE_ROWS: Final = 512
WAIT: Final = 30
AUTHOR_BASE: Final = 500_000
MESSAGE_BASE: Final = 800_000


async def _prime(run: Fleet) -> None:
    """Include live and departing tenants. Place enough pages to span multiple steps."""
    now = run.now()
    blob = vector(ARCHIVE).tobytes()
    async with write_transaction(run.db):
        site = GUILDS[0]
        await run.db.executemany(
            """INSERT INTO facts (guild_id,channel_id,message_id,content,embedding,created_at)
               VALUES (?,?,?,?,?,?)""",
            (
                (
                    site.id,
                    site.capture,
                    MESSAGE_BASE + n,
                    f"{site.marker} index {n}",
                    blob,
                    utc_iso(now),
                )
                for n in range(ARCHIVE_ROWS)
            ),
        )
    await prepare_retirements(run)


def _check_retirement(index: VectorIndex, g: Community, expected: int | None) -> int:
    """Check both index representations and return a surviving neighbour.

    Notes
    -----
    Inspect the immutable rows in one worker pass with constant extra space.
    Rebuilding every model on the gateway would measure the probe itself.
    """
    survivor: int | None = None
    observed: int | None = None
    for row, (fact_id, text) in zip(index._facts, index.texts.pairs, strict=True):
        assert row.guild_id == g.id and row.id == fact_id and row.content == text
        if ERASE in text:
            assert observed is None
            observed = fact_id
        elif survivor is None:
            survivor = fact_id
    assert observed == expected and survivor is not None
    return survivor


async def prepare_retirements(run: Fleet) -> None:
    """Warm the index with a removable item in each active and departing server."""
    now = run.now()
    blob = vector(ARCHIVE).tobytes()
    for g in GUILDS:
        victim = await create_fact(
            run.db,
            guild_id=g.id,
            channel_id=g.capture,
            message_id=MESSAGE_BASE + g.id,
            content=f"{g.marker} {ERASE}",
            embedding=blob,
            source_author_id=AUTHOR_BASE + g.id,
        )
        index = await active_index(run.db, g.id, DIMENSION)
        neighbour = await asyncio.to_thread(_check_retirement, index, g, victim.id)
        assert await link_facts(run.db, guild_id=g.id, fact_id_1=victim.id, fact_id_2=neighbour)
    await create_fact(
        run.db,
        guild_id=DEPARTED,
        channel_id=DEPARTED,
        message_id=MESSAGE_BASE + DEPARTED,
        content=ERASE,
        embedding=blob,
    )
    assert (await active_index(run.db, DEPARTED, DIMENSION)).texts.pairs
    days = run.settings.guild_purge_grace_days
    assert await mark_departed(
        run.db, guild_id=DEPARTED, now=now - timedelta(days=days), grace_days=days
    )


async def erase_member(work: Work, g: Community) -> None:
    """Exercise an access request and explicit opt-out before the actual confirmation."""
    run = work.run
    guild = FakeGuild(g.id, g.locale)
    member = AUTHOR_BASE + g.id

    def request() -> Invocation:
        return Invocation(
            client=work.client,
            guild=guild,
            channel=guild.add_channel(g.chat, "chat"),
            user=FakeAuthor(member),
            created_at=run.now(),
        )

    interaction = request()
    await privacy_command.callback(interaction)  # type: ignore[call-arg,arg-type]
    card = await interaction.original_response()
    assert card.ephemeral and isinstance(card.view, PrivacyView)
    view = card.view
    for button, paused in ((view.access, False), (view.pause, True)):
        click = request()
        await button.callback(click)  # type: ignore[arg-type]
        feedback = await click.original_response()
        assert feedback.ephemeral
        assert (
            t("privacy_paused" if paused else "privacy_resumed", g.locale)
            in feedback.visible_text()
        )
    assert await run.ledger.paused(g.id, member)
    run.counts["privacy_views"] += 1
    (delete,) = (
        item
        for item in view.children
        if isinstance(item, discord.ui.Button)
        and item.label == t("privacy_delete_button", g.locale)
    )
    choice = request()
    await delete.callback(choice)  # type: ignore[arg-type]
    prompt = await choice.original_response()
    assert prompt.ephemeral and isinstance(prompt.view, DeletionConfirmView)
    confirm = prompt.view
    final = request()
    await confirm.confirm.callback(final)  # type: ignore[arg-type]
    result = await final.original_response()
    assert result.content and result.content != t(
        "privacy_delete_failed", g.locale, contact=run.settings.privacy_contact
    )
    assert confirm.message is None and confirm.is_finished()
    index = await active_index(run.db, g.id, DIMENSION)
    await asyncio.to_thread(_check_retirement, index, g, None)
    run.counts["members_deleted"] += 1
    view.stop()


async def purge_departure(run: Fleet) -> None:
    presence = FakePresence(ready=True, members_of={g.id for g in GUILDS})
    report = await run_purge_cycle(
        run.db, run.ledger, presence, settings=run.settings, now=run.now()
    )
    assert list(report.purged) == [DEPARTED]
    assert not (await active_index(run.db, DEPARTED, DIMENSION)).texts.pairs
    run.counts["purged"] += 1


def _check_export(
    g: Community, facts: list[Fact], links: list[tuple[int, int]], now: datetime
) -> None:
    """Check every link, rendered source and marker away from the heartbeat.

    Notes
    -----
    Both file formats can approach the upload limit. Charge their rendering
    and inspection to a worker just as the real exporter does.
    """
    assert facts and all(f.guild_id == g.id and not f.embedding for f in facts)
    ids = {f.id for f in facts}
    ((a, b),) = links
    assert a in ids and b in ids and a < b
    for export in build_export(facts, links, locale=g.locale, exported_at=now):
        text = export.data.decode()
        g.assert_local(text)
        assert ERASE not in text


async def inspect_exports(db: aiosqlite.Connection, run: Fleet) -> None:
    """Inspect both export formats and all relationships at an idle writer boundary."""
    assert not await db.execute_fetchall("PRAGMA foreign_key_check")
    assert not await get_guild_facts(db, DEPARTED)
    for g in GUILDS:
        snapshot = await get_export_snapshot(db, g.id, max_bytes=MAX_EXPORT_FILE_BYTES)
        assert snapshot is not None
        await asyncio.to_thread(_check_export, g, *snapshot, run.now())
        run.counts["verified_links"] += 1
        run.counts["exports"] += 1


def _check_markers(main: Path, key: str | None, *, before: bool) -> None:
    """Inspect logical rows even for SQLCipher. Also scan the actual restored files."""
    with closing(encryption.open_sync(main, key)) as db:
        count = db.execute(
            "SELECT COUNT(*) FROM facts WHERE instr(content,?)", (ERASE,)
        ).fetchone()[0]
        assert count == (len(GUILDS) + 1 if before else 0)
        if not before:
            for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
                assert name.isidentifier()
                for row in db.execute(f'SELECT * FROM "{name}"'):
                    assert ERASE not in str(tuple(row)), name
    if not before:
        assert all(
            ERASE.encode() not in p.read_bytes() for p in main.parent.iterdir() if p.is_file()
        )


@contextmanager
def _hold_copy() -> Iterator[tuple[asyncio.Event, threading.Event]]:
    """Stop a real copy after its first chunk until the live writers arrive."""
    progress = encryption.check_progress
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def chunk(deadline: float, status: int, remaining: int, total: int) -> None:
        if remaining and not release.is_set():
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(WAIT)
        progress(deadline, status, remaining, total)

    with patch.object(encryption, "check_progress", chunk):
        try:
            yield entered, release
        finally:
            release.set()


async def _overlap(work: Work, store: LocalStore, target: Path) -> None:
    """Hold only the snapshot reader until intake and one durable intent overlap it.

    Notes
    -----
    A reader can delay a truncating WAL checkpoint. Release the reader on
    ledger append, before waiting for erasure to finish. Timeouts bound a
    broken test. Events and barriers establish the order.
    """
    run = work.run
    recording = run.ledger.record
    barrier = work.before_flush = asyncio.Barrier(len(GUILDS) + 1)

    async def record(entry: LedgerEntry) -> int:
        number = await recording(entry)
        assert run.counts["capture"] == len(GUILDS)
        release.set()
        return number

    with (
        patch.object(run.ledger, "record", record),
        patch("lyvure.commands.privacy._last_request", {}),
    ):
        async with asyncio.TaskGroup() as writing:
            with _hold_copy() as (entered, release):
                writing.create_task(
                    asyncio.to_thread(
                        recovery.backup_pair, store.main, store.journal, target, store.key
                    )
                )
                async with asyncio.timeout(WAIT):
                    await entered.wait()
                    for g in GUILDS:
                        writing.create_task(work.capture(g))
                    await barrier.wait()
                    for g in GUILDS:
                        writing.create_task(erase_member(work, g))
                    writing.create_task(purge_departure(run))
                    assert await asyncio.to_thread(release.wait, WAIT)


async def _recover_while_live(
    work: Work, store: LocalStore, old: Path, latest: Path, target: Path, expected: str
) -> None:
    """Replay the detached pair while a second day of live intake is being processed.

    Notes
    -----
    The original databases stay online. The restore never opens those
    paths. After the drill only the live fleet may have today's new facts.
    """
    work.day = 1
    await work.run.advance(work.day)
    barrier = work.before_flush = asyncio.Barrier(len(GUILDS) + 1)
    async with asyncio.TaskGroup() as writers:
        with _hold_copy() as (entered, release):
            restore = writers.create_task(
                asyncio.to_thread(
                    recovery.restore_pair,
                    old / recovery.MAIN,
                    latest,
                    target,
                    store.key,
                    expected=expected,
                )
            )
            async with asyncio.timeout(WAIT):
                await entered.wait()
                for g in GUILDS:
                    writers.create_task(work.capture(g))
                await barrier.wait()
                assert work.run.counts["capture"] == 2 * len(GUILDS)
                release.set()
    assert restore.result() == await work.run.ledger.verify_head()
    await asyncio.gather(*(work.check_index(g) for g in GUILDS))


async def overlap_and_restore(store: LocalStore, run: Fleet) -> None:
    """Restore only to fresh storage using a later, independently checked ledger."""
    old = store.directory / "earlier"
    target = store.directory / "restored"
    with traffic(run) as work:
        await run.advance(0)
        await asyncio.gather(*(work.seed(g) for g in GUILDS))
        await _prime(run)
        run.now.instant += timedelta(minutes=1)
        await _overlap(work, store, old)
        await inspect_exports(run.db, run)
        await asyncio.gather(*(work.check_index(g) for g in GUILDS))
        await asyncio.to_thread(_check_markers, old / recovery.MAIN, store.key, before=True)
        await asyncio.to_thread(_check_markers, store.main, store.key, before=False)
        head = await run.ledger.verify_head()
        assert head.sequence == 2 * len(GUILDS) + 1
        # The operator command takes an offline source. Use a completed,
        # independent copy of the newer history, never a live restore.
        latest = await store.backup("latest.db", ledger=True)
        earlier = await asyncio.to_thread(
            recovery.verify_pair, old / recovery.MAIN, old / recovery.LEDGER, store.key
        )
        assert earlier.sequence <= head.sequence
        await _recover_while_live(work, store, old, latest, target, head.fingerprint)
        for boot in range(2):
            async with (
                store.open(target / recovery.MAIN) as db,
                store.ledger(target / recovery.LEDGER) as ledger,
            ):
                assert not (await reapply_ledger(db, ledger)).total
                assert await ledger.verify_head() == head
                restored_ids = {row[0] for row in await db.execute_fetchall("SELECT id FROM facts")}
                assert restored_ids.isdisjoint(work.lockers.values())
                if not boot:
                    await inspect_exports(db, run)
                run.counts["reopens"] += 1
        await asyncio.to_thread(_check_markers, target / recovery.MAIN, store.key, before=False)


async def maintain(run: Fleet, usage: dict[date, int]) -> None:
    """Apply the real sweeper at quiescence. Check both retention and accounting.

    Notes
    -----
    A member's link to a call has a shorter life than its debit. Verify
    the exact counter range against consecutive days or a shorter run
    with gaps. A lifetime import allowance must survive compaction.
    """
    now = run.now()
    report = await run_purge_cycle(
        run.db,
        run.ledger,
        FakePresence(ready=True, members_of={g.id for g in GUILDS}),
        settings=run.settings,
        now=now,
    )
    assert not (report.purged or report.reapplied.total or report.skipped_not_ready)
    run.counts["retention"] += 1
    run.counts["retired_rows"] += report.retention.total
    ask_boundary = now - timedelta(days=run.settings.ask_member_id_retention_days)
    async with connection_lock(run.db):
        [(kept, billed, lagging, stale, imported)] = await run.db.execute_fetchall(
            """
            SELECT COUNT(*),
                   COUNT(*) FILTER (WHERE call_day=?),
                   COUNT(*) FILTER (WHERE user_id!=? AND created_at<?),
                   (SELECT COUNT(*) FROM onboarding_sends WHERE sent_at<?),
                   (SELECT SUM(batches_used) FROM guild_import_allowance)
            FROM ask_calls
            """,
            (
                utc_day(now),
                REMOVED_ID,
                utc_iso(ask_boundary),
                utc_iso(now - timedelta(days=run.settings.onboarding_send_retention_days)),
            ),
        )
    assert not lagging and not stale
    assert billed == usage[now.date()]
    oldest = now.date() - timedelta(days=OPERATION_HISTORY_DAYS)
    assert kept == sum(n for day, n in usage.items() if day >= oldest)
    assert imported == run.counts["backfill"]
