"""An explicitly memory-only, bounded text window over durable source references."""

from __future__ import annotations

import sqlite3
import time
from typing import Final

import aiosqlite

from lyvure.db.connection import write_transaction
from lyvure.db.deletion import checkpoint_erasure

MAX_WINDOW_ROWS: Final = 2048
MAX_WINDOW_CHARS: Final = 8192
MAX_CHANNEL_CHARS: Final = 128
# Long enough for the final sweep of a full batch window. Never held for days.
SWEEP_MARGIN_SECONDS: Final = 60.0


async def install_window(conn: aiosqlite.Connection) -> None:
    """Scrub legacy payloads and install the per-connection RAM window.

    Notes
    -----
    Only references enter the durable database. SQLite TEMP operates in
    memory, including rollback. Its trigger removes both halves in the same
    transaction on withdrawal, retention, explicit erasure or guild purge.
    A new opt-in gets a fresh sequence number even if the system clock
    repeats a value. Keep at most one row per configured channel. No
    admission can outlive the connection, so no sequence needs to persist.
    """
    [(mode,)] = await conn.execute_fetchall("PRAGMA temp_store")
    if mode != 2:
        raise RuntimeError("Capture requires memory-only temporary storage")
    await conn.executescript("""
        CREATE TEMP TABLE IF NOT EXISTS volatile_sources (
            slot INTEGER PRIMARY KEY,
            channel_id INTEGER NOT NULL,
            message_id INTEGER NOT NULL,
            channel_name TEXT NOT NULL,
            content TEXT NOT NULL,
            expires REAL NOT NULL,
            UNIQUE(channel_id,message_id)
        );
        CREATE INDEX IF NOT EXISTS temp.idx_window_expiry ON volatile_sources(expires);
        CREATE TEMP TRIGGER IF NOT EXISTS lyvure_drop_source AFTER DELETE ON main.extraction_queue
        BEGIN
            DELETE FROM volatile_sources
            WHERE channel_id=OLD.channel_id AND message_id=OLD.message_id;
        END;
        CREATE TEMP TABLE IF NOT EXISTS capture_windows (
            revision INTEGER PRIMARY KEY AUTOINCREMENT,
            channel_id INTEGER NOT NULL UNIQUE
        );
        CREATE TEMP TRIGGER IF NOT EXISTS lyvure_new_capture
        AFTER INSERT ON main.extraction_channel_config
        WHEN NEW.extraction_enabled=1
        BEGIN
            DELETE FROM capture_windows WHERE channel_id=NEW.channel_id;
            INSERT INTO capture_windows(channel_id) VALUES(NEW.channel_id);
        END;
        CREATE TEMP TRIGGER IF NOT EXISTS lyvure_resume_capture
        AFTER UPDATE OF extraction_enabled ON main.extraction_channel_config
        WHEN OLD.extraction_enabled=0 AND NEW.extraction_enabled=1
        BEGIN
            DELETE FROM capture_windows WHERE channel_id=NEW.channel_id;
            INSERT INTO capture_windows(channel_id) VALUES(NEW.channel_id);
        END;
        CREATE TEMP TRIGGER IF NOT EXISTS lyvure_forget_capture
        AFTER DELETE ON main.extraction_channel_config
        BEGIN
            DELETE FROM capture_windows WHERE channel_id=OLD.channel_id;
        END;
        CREATE TEMP TRIGGER IF NOT EXISTS lyvure_stop_capture
        AFTER UPDATE OF extraction_enabled ON main.extraction_channel_config
        WHEN NEW.extraction_enabled=0
        BEGIN
            DELETE FROM capture_windows WHERE channel_id=NEW.channel_id;
            DELETE FROM extraction_queue WHERE guild_id=NEW.guild_id AND channel_id=NEW.channel_id;
        END;
    """)
    async with write_transaction(conn):
        result = await conn.execute(
            "UPDATE extraction_queue SET content='',channel_name='' WHERE content<>'' OR channel_name<>''"
        )
    if result.rowcount:
        await checkpoint_erasure(conn)


def keep_source_locked(
    conn: sqlite3.Connection,
    *,
    channel_id: int,
    message_id: int,
    name: str,
    content: str,
    window: float,
) -> None:
    """Keep the live payload in memory inside the reference transaction.

    Notes
    -----
    Run on the writer thread. Eviction costs a later source read.
    """
    if len(content) > MAX_WINDOW_CHARS or len(name) > MAX_CHANNEL_CHARS:
        return
    cursor = conn.execute(
        "INSERT INTO volatile_sources(channel_id,message_id,channel_name,content,expires) "
        "VALUES(?,?,?,?,?)",
        (channel_id, message_id, name, content, time.monotonic() + window + SWEEP_MARGIN_SECONDS),
    )
    assert cursor.lastrowid is not None
    if cursor.lastrowid > MAX_WINDOW_ROWS:
        conn.execute(
            "DELETE FROM volatile_sources WHERE slot<=?", (cursor.lastrowid - MAX_WINDOW_ROWS,)
        )


async def expire_sources(conn: aiosqlite.Connection) -> None:
    """Keep cold/held work independent of raw message lifetime."""
    async with write_transaction(conn):
        await conn.execute("DELETE FROM volatile_sources WHERE expires<=?", (time.monotonic(),))
