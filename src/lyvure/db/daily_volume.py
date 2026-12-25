"""Transaction-local day totals shared by the independent spending limits."""

from __future__ import annotations

import sqlite3
from enum import StrEnum
from typing import Final
from weakref import WeakSet

import aiosqlite

from lyvure.db.connection import connection_lock, on_worker_locked


class Ledger(StrEnum):
    """The per-guild daily-cap ledgers, named the way call sites already do."""

    PROACTIVE = "proactive"
    EXTRACTION = "extraction"
    SUPERSESSION = "supersession"
    VARIANT = "variant"
    BACKFILL = "backfill"
    # Added after Phase 4a-2, when /lyvure-ask got a ledger of its own (see
    # lyvure.db.ask_state). The brake's design did not change; it simply has one
    # more table to count.
    ASK = "ask"
    # Stufe 6h: the knowledge-care scan's judge calls (lyvure.care.scan). The
    # same call as SUPERSESSION, sharing its per-guild daily number, but its
    # own table, so an operator can see which of the two spent it.
    CARE = "care"


# (table, UTC-day column) for each ledger. Copied from the INSERT statements in
# lyvure.db.{proactive,extraction,supersession,variant,backfill}_state rather
# than imported from them, because those modules expose typed acquire/count
# functions, not their raw table names -- and a raw table name is all a
# cross-guild COUNT needs.
_LEDGER_TABLES: Final[dict[Ledger, tuple[str, str]]] = {
    Ledger.PROACTIVE: ("proactive_escalations", "escalation_day"),
    Ledger.EXTRACTION: ("extraction_calls", "call_day"),
    Ledger.SUPERSESSION: ("supersession_calls", "call_day"),
    Ledger.VARIANT: ("variant_calls", "call_day"),
    Ledger.BACKFILL: ("backfill_calls", "call_day"),
    Ledger.ASK: ("ask_calls", "call_day"),
    Ledger.CARE: ("care_calls", "call_day"),
}

# What one ledger row counts as, in calls. A row is one call everywhere except
# proactive relief since Stufe 6g, whose slot may carry one more answer call
# (the bounded retry, proactive_escalations.extra_answer_calls) -- priced at a
# whole row, which overstates the retry (no second check) on purpose.
_EXTRA: Final = {Ledger.PROACTIVE: "extra_answer_calls"}


def ledger_calls_expression(ledger: Ledger) -> str:
    """Return the SQL aggregate that counts a ledger's calls over its matching rows.

    Parameters
    ----------
    ledger
        Which ledger.

    Returns
    -------
    str
        A fixed aggregate expression from this module: "COUNT(*)" for every
        ledger except PROACTIVE, which adds its rows' extra answer calls.

    Notes
    -----
    An extra answer attempt consumes budget without consuming another
    proactive admission. Keep both counters on the original receipt.
    """
    extra = _EXTRA.get(ledger)
    return f"COUNT(*) + COALESCE(SUM({extra}), 0)" if extra else "COUNT(*)"


def ledger_table(ledger: Ledger) -> tuple[str, str]:
    """Return a ledger's table and its UTC-day column.

    Parameters
    ----------
    ledger
        Which ledger.

    Returns
    -------
    tuple[str, str]
        (table name, day column), both fixed names from this module.

    Notes
    -----
    Daily summaries and independent recounts need identical partitions.
    All names come from a fixed mapping.
    """
    return _LEDGER_TABLES[ledger]


DAILY_COUNTS: Final = (
    " UNION ALL ".join(
        f"SELECT guild_id, '{item.value}', {ledger_calls_expression(item)} "
        f"FROM {table} WHERE {column} = :day GROUP BY guild_id"
        for item in Ledger
        for table, column in (ledger_table(item),)
    )
    + " UNION ALL SELECT guild_id,purpose,COUNT(*) FROM detached_calls "
    "WHERE call_day=:day GROUP BY guild_id,purpose ORDER BY guild_id"
)

_INSTALLED: Final[WeakSet[aiosqlite.Connection]] = WeakSet()
_CURRENT: Final = """
INSERT OR REPLACE INTO charge_window(slot,day,version)
SELECT 1,:day,data_version FROM pragma_data_version
WHERE NOT EXISTS (SELECT 1 FROM charge_window WHERE day=:day AND version=data_version)
"""
BY_GUILD: Final = "SELECT guild_id,purpose,units FROM charge_units ORDER BY guild_id"
_KINDS: Final = ",".join(f"('{item.value}',0)" for item in Ledger)


def _triggers(ledger: Ledger | None) -> str:
    """Apply the exact row delta only to the materialized UTC day.

    Notes
    -----
    A retry changes the original escalation. Erasure may move a paid unit
    from a linked row to detached_calls. Updating an unrelated field (such
    as the actor tag) never changes a price. All identifiers are constants.
    """
    table, day = ledger_table(ledger) if ledger else ("detached_calls", "call_day")
    fields = f"guild_id,{day}"
    extra = _EXTRA.get(ledger) if ledger else None
    if extra:
        fields += f",{extra}"
    if ledger is None:
        fields += ",purpose"
        old, new = "OLD.purpose", "NEW.purpose"
    else:
        old = new = f"'{ledger.value}'"
    before = f"1+OLD.{extra}" if extra else "1"
    after = f"1+NEW.{extra}" if extra else "1"
    drop = f"""
        UPDATE charge_units SET units=units-({before})
        WHERE guild_id=OLD.guild_id AND purpose={old} AND OLD.{day}=(SELECT day FROM charge_window);
        DELETE FROM charge_units WHERE guild_id=OLD.guild_id AND purpose={old} AND units<=0;
    """
    add = f"""
        INSERT INTO charge_units(guild_id,purpose,units)
        SELECT NEW.guild_id,{new},{after} WHERE NEW.{day}=(SELECT day FROM charge_window)
        ON CONFLICT(guild_id,purpose) DO UPDATE SET units=units+excluded.units;
    """
    return f"""
        CREATE TEMP TRIGGER IF NOT EXISTS charge_{table}_insert AFTER INSERT ON main.{table}
        WHEN NEW.{day}=(SELECT day FROM charge_window) BEGIN {add} END;
        CREATE TEMP TRIGGER IF NOT EXISTS charge_{table}_delete AFTER DELETE ON main.{table}
        WHEN OLD.{day}=(SELECT day FROM charge_window) BEGIN {drop} END;
        CREATE TEMP TRIGGER IF NOT EXISTS charge_{table}_edit AFTER UPDATE OF {fields} ON main.{table}
        BEGIN {drop} {add} END;
    """


async def install(conn: aiosqlite.Connection) -> None:
    """Keep at most one temporary count per active (guild, ledger) for one day.

    Notes
    -----
    The database owns both the receipts and their derivative. Commit,
    rollback and savepoints affect them together. An external writer or
    changed UTC day forces a cold read before the next reservation. There
    are no member references, prices, limits or entitlements in these tables.
    """
    load = DAILY_COUNTS.replace(":day", "NEW.day")
    await conn.executescript(
        f"""
        CREATE TEMP TABLE IF NOT EXISTS charge_window (
            slot INTEGER PRIMARY KEY CHECK (slot=1), day TEXT NOT NULL, version INTEGER NOT NULL
        );
        CREATE TEMP TABLE IF NOT EXISTS charge_units (
            guild_id INTEGER NOT NULL, purpose TEXT NOT NULL, units INTEGER NOT NULL,
            PRIMARY KEY(guild_id,purpose)
        ) WITHOUT ROWID;
        CREATE TEMP TABLE IF NOT EXISTS charge_totals (
            purpose TEXT PRIMARY KEY, units INTEGER NOT NULL
        ) WITHOUT ROWID;
        INSERT OR IGNORE INTO charge_totals VALUES {_KINDS};
        CREATE TEMP TRIGGER IF NOT EXISTS charge_add AFTER INSERT ON temp.charge_units BEGIN
            UPDATE charge_totals SET units=units+NEW.units WHERE purpose=NEW.purpose;
        END;
        CREATE TEMP TRIGGER IF NOT EXISTS charge_change AFTER UPDATE ON temp.charge_units BEGIN
            UPDATE charge_totals SET units=units-OLD.units+NEW.units WHERE purpose=NEW.purpose;
        END;
        CREATE TEMP TRIGGER IF NOT EXISTS charge_remove AFTER DELETE ON temp.charge_units BEGIN
            UPDATE charge_totals SET units=units-OLD.units WHERE purpose=OLD.purpose;
        END;
        CREATE TEMP TRIGGER IF NOT EXISTS charge_reload AFTER INSERT ON temp.charge_window BEGIN
            DELETE FROM charge_units;
            INSERT INTO charge_units(guild_id,purpose,units)
            WITH entries(owner,kind,n) AS ({load})
            SELECT owner,kind,SUM(n) FROM entries GROUP BY owner,kind;
        END;
    """
        + "".join(_triggers(item) for item in (*Ledger, None))
    )
    _INSTALLED.add(conn)


async def reserved_counts_locked(conn: aiosqlite.Connection, day: str) -> dict[Ledger, int] | None:
    """Read the fixed-size totals only inside a reservation transaction.

    Notes
    -----
    BEGIN IMMEDIATE prevents another writer changing data_version between
    validation and use. Standalone reads and auxiliary connections without
    the TEMP triggers always consult the original ledgers. Rebuilding the
    first time costs one indexed daily scan per ledger. The warm check
    costs O(number of ledgers), independent of receipt and guild counts.
    """
    if conn not in _INSTALLED or not connection_lock(conn).locked():
        return None

    def read(db: sqlite3.Connection) -> dict[Ledger, int] | None:
        if not db.in_transaction:
            return None
        db.execute(_CURRENT, {"day": day})
        counts = {
            Ledger(key): int(n) for key, n in db.execute("SELECT purpose,units FROM charge_totals")
        }
        if len(counts) != len(Ledger) or any(units < 0 for units in counts.values()):
            raise RuntimeError("Incomplete daily charge snapshot")
        return counts

    return await on_worker_locked(conn, read)
