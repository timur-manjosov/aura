"""Production recovery commands against disposable databases and a real second writer."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from lyvure.db import encryption
from lyvure.db.encryption import DatabaseOpenError, backup_database, open_sync
from lyvure.db.maintenance import run
from lyvure.privacy.history import Head
from lyvure.privacy.requests import reapply_ledger
from tests.offline_storage import LocalStore, local_store  # noqa:F401
from tests.privacy_data import populate, snapshot
from tests.test_privacy_recovery import remove_member

CANARY = "synthetic restore record"


def test_pre_rename_ledger_seed_is_stable() -> None:
    """A synthetic journal opened on 041d160 must still have the same head."""
    assert (
        Head.empty("00" * 16).fingerprint
        == "e568972de4724396db20e079a6841878d964552ac2b5e83bc199913c25e4652a"
    )


def test_invalid_references_refuse_publication(store: LocalStore) -> None:
    async def invalid() -> None:
        async with store.open() as db:
            await db.execute("PRAGMA foreign_keys=OFF")
            await db.execute(
                "INSERT INTO facts(guild_id,channel_id,message_id,content,embedding,status,created_at,superseded_by_id) VALUES(1,2,3,?,X'00','superseded','2026',99)",
                (CANARY,),
            )
            await db.commit()

    asyncio.run(invalid())
    target = store.directory / "copy.db"
    with pytest.raises(DatabaseOpenError):
        backup_database(store.main, target, store.key)
    assert not list(store.directory.glob("copy.db*"))


def test_reports_only_known_counters(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def create() -> None:
        async with store.open() as db:
            await db.execute(f'CREATE TABLE "{CANARY}"(id INTEGER)')

    asyncio.run(create())
    if store.key:
        monkeypatch.setenv(encryption.DATABASE_KEY_ENV, store.key)
    else:
        monkeypatch.delenv(encryption.DATABASE_KEY_ENV, raising=False)
    assert run(["verify", str(store.main)]) == 0
    captured = capsys.readouterr()
    assert CANARY not in captured.out + captured.err


def test_invalid_files_are_refused_quietly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(encryption.DATABASE_KEY_ENV, raising=False)
    target = tmp_path / CANARY
    target.write_text(CANARY)
    assert run(["verify", str(target)]) == 1
    assert run(["backup", str(tmp_path / "missing"), str(tmp_path / "copy")]) == 1
    captured = capsys.readouterr()
    assert not captured.out and CANARY not in captured.err and str(tmp_path) not in captured.err


@contextmanager
def _release_on_exit(event: threading.Event) -> Iterator[None]:
    try:
        yield
    finally:
        event.set()


async def test_live_snapshot_has_one_commit_boundary(store: LocalStore) -> None:
    """Hold the first copy chunk until a WAL writer commits and starts another update."""
    from lyvure.db import recovery

    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        await populate(db)
        await db.execute("CREATE TABLE sample(id INTEGER PRIMARY KEY, rev INTEGER, data BLOB)")
        await db.executemany("INSERT INTO sample(rev,data) VALUES(1,zeroblob(8192))", [()] * 320)
        await db.commit()
        target = store.directory / "snapshot"
        entered = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        original = encryption.check_progress

        def block_first_chunk(deadline: float, status: int, remaining: int, total: int) -> None:
            if remaining and not release.is_set():
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(20)
            original(deadline, status, remaining, total)

        with patch.object(encryption, "check_progress", block_first_chunk):
            task = asyncio.create_task(
                asyncio.to_thread(
                    recovery.backup_pair, store.main, store.journal, target, store.key
                )
            )
            with _release_on_exit(release):
                async with asyncio.timeout(20):
                    await entered.wait()
                await db.execute("UPDATE sample SET rev=2")
                await db.commit()
                await db.execute("BEGIN IMMEDIATE")
                await db.execute("UPDATE sample SET rev=3 WHERE id<=160")
            try:
                head = await task
            finally:
                await db.rollback()
        assert head.sequence == 0
        assert target.stat().st_mode & 0o777 == 0o700
        assert sorted(f.name for f in target.iterdir()) == ["deletion-ledger.db", "lyvure.db"]
        for file in target.iterdir():
            assert file.stat().st_mode & 0o777 == 0o600
        with closing(open_sync(target / "lyvure.db", store.key)) as copied:
            assert copied.execute("SELECT MIN(rev),MAX(rev),COUNT(*) FROM sample").fetchone() == (
                1,
                1,
                320,
            )
            assert copied.execute("PRAGMA foreign_key_check").fetchall() == []
        assert await db.execute_fetchall("SELECT DISTINCT rev FROM sample") == [(2,)]


@pytest.mark.parametrize("snapshot_name", ["aura.db", "lyvure.db"])
async def test_deletion_between_copies_and_later_loss(
    store: LocalStore, snapshot_name: str
) -> None:
    from lyvure.db import recovery

    target = store.directory / "snapshot"
    first = recovery.backup_database
    async with store.open() as db, store.ledger() as ledger:
        await populate(db)
        await reapply_ledger(db, ledger, bind_empty=True)
        loop = asyncio.get_running_loop()

        def copy(source: Path, dest: Path, key: str | None) -> encryption.DatabaseReport:
            report = first(source, dest, key)
            if source == store.main:
                asyncio.run_coroutine_threadsafe(remove_member(db, ledger), loop).result(timeout=20)
            return report

        with patch.object(recovery, "backup_database", copy):
            head = await asyncio.to_thread(
                recovery.backup_pair, store.main, store.journal, target, store.key
            )
        assert head.sequence == 1
        expected = await snapshot(db)
    store.main.write_bytes(b"damage")
    with pytest.raises(DatabaseOpenError):
        open_sync(store.main, store.key)
    # Older snapshots have a different filename but the same storage contract.
    snapshot_main = target / snapshot_name
    if snapshot_name != "lyvure.db":
        (target / "lyvure.db").rename(snapshot_main)
    restored = store.directory / "staged"
    after = await asyncio.to_thread(
        recovery.restore_pair,
        snapshot_main,
        store.journal,
        restored,
        store.key,
        expected=head.fingerprint,
    )
    assert after == head
    for _ in range(2):
        async with (
            store.open(restored / "lyvure.db") as db,
            store.ledger(restored / "deletion-ledger.db") as ledger,
        ):
            assert (await reapply_ledger(db, ledger)).total == 0
            assert await snapshot(db) == expected
    if store.key:
        assert all(b"a fact" not in p.read_bytes() for d in (target, restored) for p in d.iterdir())


@pytest.mark.parametrize(
    "problem", ["behind", "foreign", "edited", "missing", "rollback", "destination"]
)
async def test_invalid_pair_never_publishes(store: LocalStore, problem: str) -> None:
    from lyvure.db import recovery

    target = store.directory / "copy"
    main = store.main
    async with store.open() as db, store.ledger() as ledger:
        await populate(db)
        await reapply_ledger(db, ledger, bind_empty=True)
        before = await store.backup("old.db", ledger=True)
        original = await store.backup("original.db")
        await remove_member(db, ledger)
        head = await ledger.verify_head()
    history = store.journal
    if problem == "behind":
        history = before
    elif problem == "foreign":
        history = store.directory / "other.db"
        async with store.ledger(history):
            pass
    elif problem == "edited":
        with closing(open_sync(history, store.key)) as journal:
            journal.execute("UPDATE deletions SET counts='{}'")
            journal.commit()
    elif problem == "missing":
        history.unlink()
    elif problem == "rollback":
        main = original
        history = before
    elif problem == "destination":
        target.mkdir()
        (target / "keep").write_text("unchanged")
    with pytest.raises(DatabaseOpenError):
        await asyncio.to_thread(
            recovery.restore_pair, main, history, target, store.key, expected=head.fingerprint
        )
    if problem == "destination":
        assert (target / "keep").read_text() == "unchanged"
    else:
        assert not target.exists()
    assert not [p for p in store.directory.iterdir() if p.name.startswith(".")]


async def test_progress_deadline_removes_partial_output(store: LocalStore) -> None:
    async with store.open():
        pass
    target = store.directory / "expired.db"
    with patch.object(encryption, "BACKUP_SECONDS", -1), pytest.raises(DatabaseOpenError):
        await asyncio.to_thread(backup_database, store.main, target, store.key)
    assert not list(store.directory.glob("expired.db*"))


def test_encrypted_bootstrap_and_restore_cli(
    store: LocalStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    d = store.directory
    genesis = d / "fresh"
    if store.key is None:
        monkeypatch.delenv(encryption.DATABASE_KEY_ENV, raising=False)
        assert run(["bootstrap", str(genesis)]) == 1
        assert not genesis.exists()
        return
    monkeypatch.setenv(encryption.DATABASE_KEY_ENV, store.key)
    assert run(["bootstrap", str(genesis)]) == 0
    assert run(["bootstrap", str(genesis)]) == 1
    pair = [str(genesis / "lyvure.db"), str(genesis / "deletion-ledger.db")]
    assert run(["verify-pair", *pair]) == 0
    assert run(["backup-pair", *pair, str(d / "backup")]) == 0
    assert run(["verify-ledger", pair[1]]) == 0
    proof = capsys.readouterr().out.split("head=")[-1].split()[0]
    assert len(proof) == 64
    assert (
        run(
            [
                "restore-pair",
                str(d / "backup" / "lyvure.db"),
                pair[1],
                str(d / "staged"),
                "--expect-head",
                proof,
            ]
        )
        == 0
    )
    assert (
        run(
            [
                "verify-pair",
                str(d / "staged" / "lyvure.db"),
                str(d / "staged" / "deletion-ledger.db"),
            ]
        )
        == 0
    )
    assert all(not p.read_bytes().startswith(b"SQLite format") for p in d.glob("*/*.db"))


async def test_runtime_tightens_legacy_permissions_after_successful_open(store: LocalStore) -> None:
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
    for path in (store.main, store.journal):
        path.chmod(0o644)
    async with store.open() as db, store.ledger() as ledger:
        await reapply_ledger(db, ledger, bind_empty=True)
        for file in store.directory.iterdir():
            assert file.stat().st_mode & 0o077 == 0


def test_wrong_or_missing_file_errors_do_not_render_the_path(tmp_path: Path) -> None:
    path = tmp_path / CANARY
    for damaged in (False, True):
        if damaged:
            path.write_bytes(b"bad database" * 100)
        with pytest.raises(DatabaseOpenError) as raised:
            open_sync(path, None)
        assert CANARY not in str(raised.value)


def test_wrong_variable_never_selects_a_plain_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "storage.db"
    with closing(open_sync(path, None, must_exist=False)) as connection:
        connection.execute("CREATE TABLE sample(i INTEGER)")
    monkeypatch.delenv(encryption.DATABASE_KEY_ENV, raising=False)
    monkeypatch.setenv("DB_ENCRYPTION_KEY", CANARY)
    target = tmp_path / "offline.db"
    assert run(["backup", str(path), str(target)]) == 1
    assert not target.exists()
    output = capsys.readouterr()
    assert CANARY not in output.out + output.err


def test_backup_cli_requires_encryption_even_for_a_legacy_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The offline migration command is the only way forward from a plain store."""
    path = tmp_path / "legacy.db"
    with closing(open_sync(path, None, must_exist=False)) as connection:
        connection.execute("CREATE TABLE sample(i INTEGER)")
    monkeypatch.delenv(encryption.DATABASE_KEY_ENV, raising=False)
    monkeypatch.delenv("DB_ENCRYPTION_KEY", raising=False)
    target = tmp_path / "backup.db"
    assert run(["verify", str(path)]) == 0
    assert run(["backup", str(path), str(target)]) == 1
    assert not target.exists()
