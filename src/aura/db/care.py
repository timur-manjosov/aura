"""Storage of knowledge-care suggestions, pair verdicts, spend slots and scan state (Stufe 6h).

NOT part of the knowledge model (see schema.sql): a suggestion is a question
to the moderators derived from facts' own text. The one exception to "nothing
here writes a fact" is deliberate and narrow: accepting a suggestion retires
the fact the moderator chose, through
`aura.db.repository.retire_fact_within_transaction`, in the same transaction
that marks the suggestion decided -- so a decision and its effect can never be
separated by a crash or a race. Nothing here deletes a row of the knowledge
model (that is `aura.db.deletion`'s alone).

Invariants
----------
* A suggestion is decided at most once: every decision is a guarded
  ``UPDATE ... WHERE status = 'open'``, and its rowcount decides who won.
* A suggestion is never made twice for the same text: the identity index
  covers kind, facts and `pair_digest`, whatever the row's status.
* Accepting never breaks the supersession chain: the retired fact and the
  kept fact are both re-checked as active in the same transaction.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import StrEnum
from typing import Final

import aiosqlite
from pydantic import BaseModel

from aura.db.connection import connection_lock, utc_day, utc_iso
from aura.db.models import FactStatus
from aura.db.repository import RepositoryError, retire_fact_within_transaction

# The bound a daily cap is checked against in SQL (the ledgers' own maximum).
MAX_DAILY_CAP: Final = 1_000_000

_DIGEST_LENGTH: Final = 32


class SuggestionKind(StrEnum):
    """What a suggestion asks a moderator about."""

    REPLACE = "replace"
    """The newer fact replaces the older one (the judge's "supersession")."""

    CONFLICT = "conflict"
    """Two values for one detail, nothing says which holds (the judge's "contradiction")."""

    DUPLICATE = "duplicate"
    """One fact is the other with an introduction or a closing added (decided in code)."""

    PAST = "past"
    """Every date the fact names has passed (decided in code); no second fact."""


class SuggestionSource(StrEnum):
    """Who found a suggestion."""

    JUDGE = "judge"
    CANDIDATE = "candidate"
    CODE = "code"


class SuggestionStatus(StrEnum):
    """Where a suggestion stands."""

    OPEN = "open"
    ACCEPTED = "accepted"
    DISMISSED = "dismissed"
    OBSOLETE = "obsolete"
    """A fact it names stopped being active some other way before anyone decided."""


class Resolution(StrEnum):
    """What a moderator chose."""

    RETIRE_OLDER = "retire_older"
    RETIRE_NEWER = "retire_newer"
    KEEP = "keep"


class PairVerdict(StrEnum):
    """The judge's four categories, as stored for a pair (aura.db.pending_facts')."""

    SUPERSESSION = "supersession"
    COMPLEMENTARY = "complementary"
    CONTRADICTION = "contradiction"
    INDEPENDENT = "independent"


class ScanOutcome(StrEnum):
    """How a scan of one server ended (content-free; shown to moderators)."""

    COMPLETE = "complete"
    CAP_REACHED = "cap_reached"
    BUDGET_REFUSED = "budget_refused"
    JUDGE_FAILED = "judge_failed"
    NO_MODEL = "no_model"
    SUGGESTION_LIMIT = "suggestion_limit"
    NOT_ALLOWED = "not_allowed"


class CareSuggestion(BaseModel):
    """One suggestion as read back.

    Attributes
    ----------
    id, guild_id
        Row and server.
    kind
        What it asks.
    older_fact_id, newer_fact_id
        The fact(s); `newer_fact_id` is None exactly for PAST.
    pair_digest
        Hash of the text(s) it was made from.
    reasoning
        The judge's sentence, for REPLACE and CONFLICT from the judge.
    source
        Who found it.
    status, resolution
        Where it stands and what was chosen.
    created_at, resolved_at, resolved_by_id
        When it was made and decided, and by whom.
    """

    id: int
    guild_id: int
    kind: SuggestionKind
    older_fact_id: int
    newer_fact_id: int | None
    pair_digest: str
    reasoning: str | None
    source: SuggestionSource
    status: SuggestionStatus
    resolution: Resolution | None
    created_at: str
    resolved_at: str | None
    resolved_by_id: int | None


class ScanState(BaseModel):
    """The last scan of one server.

    Attributes
    ----------
    facts_digest
        Digest of the active facts it saw.
    scanned_day, scanned_at
        When it ran.
    max_fact_id
        The newest fact it saw; facts above it are "new" to the next scan.
    outcome, failure_kind
        Why it stopped; a model failure's content-free kind.
    pairs_waiting
        Candidate pairs it had to leave unjudged.
    """

    facts_digest: str
    scanned_day: str
    scanned_at: str
    max_fact_id: int
    outcome: ScanOutcome
    failure_kind: str | None
    pairs_waiting: int


class SuggestionDecisionError(RepositoryError):
    """Raised when a suggestion cannot be decided as asked.

    Attributes
    ----------
    reason
        "missing" (no such open suggestion in the guild, decided already
        included), "facts_changed" (a fact it names is no longer active; the
        suggestion is marked obsolete) or "invalid" (the resolution does not
        fit the kind).
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


_COLUMNS: Final = (
    "id, guild_id, kind, older_fact_id, newer_fact_id, pair_digest, reasoning, source, "
    "status, resolution, created_at, resolved_at, resolved_by_id"
)


def _row_to_suggestion(row: tuple[object, ...]) -> CareSuggestion:
    keys = [name.strip() for name in _COLUMNS.split(",")]
    return CareSuggestion.model_validate(dict(zip(keys, row, strict=True)))


def pair_digest(older: str, newer: str | None) -> str:
    """Return the digest a decision about this text is remembered under.

    Parameters
    ----------
    older
        The older fact's sentence (the only one for PAST).
    newer
        The newer fact's sentence, or None.

    Returns
    -------
    str
        32 hex characters of SHA-256 over both texts, separated so that no
        pair of texts can collide with another split of the same characters.
    """
    payload = older.encode("utf-8") + b"\x00\x01" + (newer or "").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:_DIGEST_LENGTH]


def facts_digest(facts: list[tuple[int, str]]) -> str:
    """Return the digest of a server's active facts (IDs and texts), order-free.

    Parameters
    ----------
    facts
        (fact ID, sentence) pairs.

    Returns
    -------
    str
        32 hex characters; equal exactly when the same facts with the same
        texts are active.
    """
    hasher = hashlib.sha256()
    for fact_id, content in sorted(facts):
        hasher.update(f"{fact_id}\x00".encode())
        hasher.update(content.encode("utf-8"))
        hasher.update(b"\x00\x01")
    return hasher.hexdigest()[:_DIGEST_LENGTH]


async def known_suggestion_keys(
    conn: aiosqlite.Connection, *, guild_id: int
) -> set[tuple[str, int, int | None, str]]:
    """Return (kind, older, newer, digest) of every suggestion ever made in a guild.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.

    Returns
    -------
    set[tuple[str, int, int | None, str]]
        Whatever the status, so a dismissed suggestion is never made again.
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT kind, older_fact_id, newer_fact_id, pair_digest FROM care_suggestions "
            "WHERE guild_id = ?",
            (guild_id,),
        ) as cursor:
            rows = await cursor.fetchall()
    return {(str(row[0]), int(row[1]), row[2], str(row[3])) for row in rows}


async def record_suggestion(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    kind: SuggestionKind,
    older_fact_id: int,
    newer_fact_id: int | None,
    digest: str,
    source: SuggestionSource,
    now: datetime,
    reasoning: str | None = None,
) -> int | None:
    """Store one new open suggestion, unless the same one was ever made.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    kind
        What it asks.
    older_fact_id, newer_fact_id
        The fact(s), older first; `newer_fact_id` None exactly for PAST.
    digest
        `pair_digest` of the text(s).
    source
        Who found it.
    now
        Timezone-aware moment.
    reasoning
        The judge's sentence, if any.

    Returns
    -------
    int or None
        The new row's ID, or None when an identical suggestion already exists
        (in any status).

    Raises
    ------
    ValueError
        If the facts do not fit the kind or are not in order, or `now` is
        naive.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    if (kind is SuggestionKind.PAST) != (newer_fact_id is None):
        raise ValueError("a PAST suggestion has exactly one fact; every other kind has two")
    if newer_fact_id is not None and older_fact_id >= newer_fact_id:
        raise ValueError("older_fact_id must be below newer_fact_id")
    async with connection_lock(conn):
        try:
            cursor = await conn.execute(
                """
                INSERT OR IGNORE INTO care_suggestions
                    (guild_id, kind, older_fact_id, newer_fact_id, pair_digest, reasoning,
                     source, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    guild_id,
                    kind,
                    older_fact_id,
                    newer_fact_id,
                    digest,
                    reasoning,
                    source,
                    utc_iso(now),
                ),
            )
            inserted = cursor.lastrowid if cursor.rowcount == 1 else None
        except BaseException:
            await conn.rollback()
            raise
        await conn.commit()
    return inserted


async def mark_obsolete_suggestions(conn: aiosqlite.Connection, *, guild_id: int) -> int:
    """Close every open suggestion that names a fact which is no longer active.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.

    Returns
    -------
    int
        How many were closed.
    """
    async with connection_lock(conn):
        try:
            cursor = await conn.execute(
                """
                UPDATE care_suggestions SET status = 'obsolete'
                WHERE guild_id = ? AND status = 'open' AND (
                    NOT EXISTS (SELECT 1 FROM facts f WHERE f.id = care_suggestions.older_fact_id
                                AND f.guild_id = care_suggestions.guild_id AND f.status = ?)
                    OR (newer_fact_id IS NOT NULL AND NOT EXISTS (
                        SELECT 1 FROM facts f WHERE f.id = care_suggestions.newer_fact_id
                        AND f.guild_id = care_suggestions.guild_id AND f.status = ?))
                )
                """,
                (guild_id, FactStatus.ACTIVE, FactStatus.ACTIVE),
            )
            closed = cursor.rowcount
        except BaseException:
            await conn.rollback()
            raise
        await conn.commit()
    return closed


_OPEN_AND_CURRENT: Final = """
    s.guild_id = ? AND s.status = 'open'
    AND EXISTS (SELECT 1 FROM facts f WHERE f.id = s.older_fact_id AND f.guild_id = s.guild_id
                AND f.status = 'active')
    AND (s.newer_fact_id IS NULL OR EXISTS (
        SELECT 1 FROM facts f WHERE f.id = s.newer_fact_id AND f.guild_id = s.guild_id
        AND f.status = 'active'))
"""


async def open_suggestions(
    conn: aiosqlite.Connection, *, guild_id: int, limit: int = 50
) -> list[CareSuggestion]:
    """Return the guild's open suggestions whose facts are all still active, oldest first.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    limit
        At most this many (at least 1).

    Returns
    -------
    list[CareSuggestion]
        Possibly empty.
    """
    columns = ", ".join(f"s.{name.strip()}" for name in _COLUMNS.split(","))
    async with connection_lock(conn):
        async with conn.execute(
            f"SELECT {columns} FROM care_suggestions s WHERE {_OPEN_AND_CURRENT} "
            "ORDER BY s.created_at, s.id LIMIT ?",
            (guild_id, max(1, limit)),
        ) as cursor:
            rows = await cursor.fetchall()
    return [_row_to_suggestion(tuple(row)) for row in rows]


async def count_open_suggestions(conn: aiosqlite.Connection, *, guild_id: int) -> int:
    """Return how many open suggestions with all facts active the guild has.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.

    Returns
    -------
    int
        At least 0.
    """
    async with connection_lock(conn):
        async with conn.execute(
            f"SELECT COUNT(*) FROM care_suggestions s WHERE {_OPEN_AND_CURRENT}", (guild_id,)
        ) as cursor:
            row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def get_suggestion(
    conn: aiosqlite.Connection, *, guild_id: int, suggestion_id: int
) -> CareSuggestion | None:
    """Return one suggestion of a guild, any status, or None.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server; another server's suggestion is never returned.
    suggestion_id
        The row.

    Returns
    -------
    CareSuggestion or None
    """
    async with connection_lock(conn):
        async with conn.execute(
            f"SELECT {_COLUMNS} FROM care_suggestions WHERE id = ? AND guild_id = ?",
            (suggestion_id, guild_id),
        ) as cursor:
            row = await cursor.fetchone()
    return _row_to_suggestion(tuple(row)) if row else None


async def count_suggestions_made_on(conn: aiosqlite.Connection, *, guild_id: int, day: str) -> int:
    """Return how many suggestions were made in a guild on one UTC day.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    day
        "YYYY-MM-DD".

    Returns
    -------
    int
        Whatever their status now.
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT COUNT(*) FROM care_suggestions WHERE guild_id = ? AND substr(created_at, 1, 10) = ?",
            (guild_id, day),
        ) as cursor:
            row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def pair_verdicts(
    conn: aiosqlite.Connection, *, guild_id: int
) -> dict[tuple[int, int], tuple[str, PairVerdict]]:
    """Return every stored verdict of a guild: (older, newer) -> (digest, verdict).

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.

    Returns
    -------
    dict[tuple[int, int], tuple[str, PairVerdict]]
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT older_fact_id, newer_fact_id, pair_digest, verdict FROM care_pair_verdicts "
            "WHERE guild_id = ?",
            (guild_id,),
        ) as cursor:
            rows = await cursor.fetchall()
    return {(int(row[0]), int(row[1])): (str(row[2]), PairVerdict(row[3])) for row in rows}


async def record_pair_verdict(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    older_fact_id: int,
    newer_fact_id: int,
    digest: str,
    verdict: PairVerdict,
    source: SuggestionSource,
    now: datetime,
) -> None:
    """Store (or replace) the verdict on one pair.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    older_fact_id, newer_fact_id
        The pair, older first.
    digest
        `pair_digest` of their texts.
    verdict
        The judge's category.
    source
        JUDGE or CANDIDATE (a verdict taken over from extraction's review).
    now
        Timezone-aware moment.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the pair is not in order, the source is CODE, or `now` is naive.
    """
    if older_fact_id >= newer_fact_id:
        raise ValueError("older_fact_id must be below newer_fact_id")
    if source is SuggestionSource.CODE:
        raise ValueError("a pair verdict comes from the judge or a candidate")
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    async with connection_lock(conn):
        try:
            await conn.execute(
                """
                INSERT INTO care_pair_verdicts
                    (guild_id, older_fact_id, newer_fact_id, pair_digest, verdict, source,
                     judged_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (older_fact_id, newer_fact_id) DO UPDATE SET
                    pair_digest = excluded.pair_digest, verdict = excluded.verdict,
                    source = excluded.source, judged_at = excluded.judged_at
                """,
                (guild_id, older_fact_id, newer_fact_id, digest, verdict, source, utc_iso(now)),
            )
        except BaseException:
            await conn.rollback()
            raise
        await conn.commit()


_ACQUIRE_CARE_SLOT_SQL: Final = """
INSERT INTO care_calls (guild_id, called_at, call_day)
SELECT ?, ?, ?
WHERE (
        (SELECT COUNT(*) FROM care_calls WHERE guild_id = ? AND call_day = ?)
      + (SELECT COUNT(*) FROM supersession_calls WHERE guild_id = ? AND call_day = ?)
    ) < ?
  AND (SELECT COUNT(*) FROM care_calls WHERE guild_id = ? AND call_day = ?) < ?
"""


async def try_acquire_care_call_slot(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    daily_cap: int,
    care_daily_cap: int,
    now: datetime,
) -> bool:
    """Atomically take one judge slot from the guild's daily supersession budget.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    daily_cap
        The plan's daily supersession hints (SUPERSESSION_DAILY_CAP with plans
        off). 0 means never.
    care_daily_cap
        CARE_DAILY_JUDGEMENTS: the scan's own share of that budget, so the
        scan alone never spends what extraction's review needs.
    now
        Timezone-aware moment; supplies the timestamp and the UTC day.

    Returns
    -------
    bool
        True when a slot was taken (the row is committed before the call).

    Raises
    ------
    ValueError
        If either cap is outside [0, MAX_DAILY_CAP] or `now` is naive.

    Notes
    -----
    The scan's judge calls and extraction's judge calls are one kind of call,
    so they share one budget: the cap is checked against both ledgers' rows
    for the day inside the INSERT's own WHERE, atomic against a second process
    on the same file. A slot is spent when claimed, never refunded.
    """
    if not 0 <= daily_cap <= MAX_DAILY_CAP:
        raise ValueError(f"daily_cap must be between 0 and {MAX_DAILY_CAP}, got {daily_cap}")
    if not 0 <= care_daily_cap <= MAX_DAILY_CAP:
        raise ValueError(
            f"care_daily_cap must be between 0 and {MAX_DAILY_CAP}, got {care_daily_cap}"
        )
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    day = utc_day(now)
    async with connection_lock(conn):
        try:
            cursor = await conn.execute(
                _ACQUIRE_CARE_SLOT_SQL,
                (
                    guild_id,
                    utc_iso(now),
                    day,
                    guild_id,
                    day,
                    guild_id,
                    day,
                    daily_cap,
                    guild_id,
                    day,
                    care_daily_cap,
                ),
            )
            granted = cursor.rowcount == 1
        except BaseException:
            await conn.rollback()
            raise
        if granted:
            await conn.commit()
        else:
            await conn.rollback()
    return granted


async def read_scan_state(conn: aiosqlite.Connection, *, guild_id: int) -> ScanState | None:
    """Return the guild's last scan, or None if it was never scanned.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.

    Returns
    -------
    ScanState or None
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT facts_digest, scanned_day, scanned_at, max_fact_id, outcome, failure_kind, "
            "pairs_waiting FROM care_scan_state WHERE guild_id = ?",
            (guild_id,),
        ) as cursor:
            row = await cursor.fetchone()
    if row is None:
        return None
    return ScanState(
        facts_digest=row[0],
        scanned_day=row[1],
        scanned_at=row[2],
        max_fact_id=row[3],
        outcome=ScanOutcome(row[4]),
        failure_kind=row[5],
        pairs_waiting=row[6],
    )


async def write_scan_state(conn: aiosqlite.Connection, *, guild_id: int, state: ScanState) -> None:
    """Store how a scan of the guild ended.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    state
        The scan's state.

    Returns
    -------
    None
    """
    async with connection_lock(conn):
        try:
            await conn.execute(
                """
                INSERT INTO care_scan_state
                    (guild_id, facts_digest, scanned_day, scanned_at, max_fact_id, outcome,
                     failure_kind, pairs_waiting)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (guild_id) DO UPDATE SET
                    facts_digest = excluded.facts_digest, scanned_day = excluded.scanned_day,
                    scanned_at = excluded.scanned_at, max_fact_id = excluded.max_fact_id,
                    outcome = excluded.outcome, failure_kind = excluded.failure_kind,
                    pairs_waiting = excluded.pairs_waiting
                """,
                (
                    guild_id,
                    state.facts_digest,
                    state.scanned_day,
                    state.scanned_at,
                    state.max_fact_id,
                    state.outcome,
                    state.failure_kind,
                    state.pairs_waiting,
                ),
            )
        except BaseException:
            await conn.rollback()
            raise
        await conn.commit()


def _fact_to_retire(suggestion: CareSuggestion, resolution: Resolution) -> tuple[int, int | None]:
    """Return (retired fact, successor) for an accepted suggestion, or raise."""
    if suggestion.kind is SuggestionKind.PAST:
        if resolution is not Resolution.RETIRE_OLDER:
            raise SuggestionDecisionError("invalid")
        return suggestion.older_fact_id, None
    assert suggestion.newer_fact_id is not None  # every other kind names two facts
    if resolution is Resolution.RETIRE_OLDER:
        return suggestion.older_fact_id, suggestion.newer_fact_id
    if resolution is Resolution.RETIRE_NEWER and suggestion.kind is not SuggestionKind.REPLACE:
        # A replacement is directional: the judge found the newer fact's own
        # words saying the older one changed. Retiring the newer one instead
        # is a different decision -- the moderator dismisses and acts by hand.
        return suggestion.newer_fact_id, suggestion.older_fact_id
    raise SuggestionDecisionError("invalid")


async def accept_suggestion(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    suggestion_id: int,
    resolution: Resolution,
    resolved_by_id: int,
    now: datetime,
) -> CareSuggestion:
    """Decide one open suggestion by retiring the fact the moderator chose, atomically.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server; another server's suggestion is never matched.
    suggestion_id
        The suggestion.
    resolution
        RETIRE_OLDER (every kind), or RETIRE_NEWER (CONFLICT and DUPLICATE).
        PAST retires its one fact with no successor; the others make the kept
        fact the retired one's successor.
    resolved_by_id
        The moderator.
    now
        Timezone-aware moment.

    Returns
    -------
    CareSuggestion
        The suggestion as decided.

    Raises
    ------
    SuggestionDecisionError
        "missing" if no open suggestion of the guild has this ID (another
        moderator decided first); "invalid" if the resolution does not fit the
        kind; "facts_changed" if a fact it names is no longer active (the
        suggestion is then marked obsolete). Nothing else is written.
    ValueError
        If `now` is naive.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    if resolution is Resolution.KEEP:
        raise SuggestionDecisionError("invalid")
    moment = utc_iso(now)
    async with connection_lock(conn):
        try:
            async with conn.execute(
                f"SELECT {_COLUMNS} FROM care_suggestions WHERE id = ? AND guild_id = ? "
                "AND status = 'open'",
                (suggestion_id, guild_id),
            ) as cursor:
                row = await cursor.fetchone()
            if row is None:
                raise SuggestionDecisionError("missing")
            suggestion = _row_to_suggestion(tuple(row))
            retired, successor = _fact_to_retire(suggestion, resolution)
            claim = await conn.execute(
                "UPDATE care_suggestions SET status = 'accepted', resolution = ?, resolved_at = ?, "
                "resolved_by_id = ? WHERE id = ? AND guild_id = ? AND status = 'open'",
                (resolution, moment, resolved_by_id, suggestion_id, guild_id),
            )
            if claim.rowcount != 1:
                raise SuggestionDecisionError("missing")
            if not await retire_fact_within_transaction(
                conn, guild_id=guild_id, fact_id=retired, successor_id=successor, retired_at=moment
            ):
                await conn.rollback()
                await conn.execute(
                    "UPDATE care_suggestions SET status = 'obsolete' WHERE id = ? AND status = 'open'",
                    (suggestion_id,),
                )
                await conn.commit()
                raise SuggestionDecisionError("facts_changed")
        except SuggestionDecisionError:
            if conn.in_transaction:
                await conn.rollback()
            raise
        except BaseException:
            await conn.rollback()
            raise
        await conn.commit()
    return suggestion.model_copy(
        update={
            "status": SuggestionStatus.ACCEPTED,
            "resolution": resolution,
            "resolved_at": moment,
            "resolved_by_id": resolved_by_id,
        }
    )


async def dismiss_suggestion(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    suggestion_id: int,
    resolved_by_id: int,
    now: datetime,
) -> None:
    """Decide one open suggestion as "keep both" (or "keep" for a date); remembered for its text.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    suggestion_id
        The suggestion.
    resolved_by_id
        The moderator.
    now
        Timezone-aware moment.

    Returns
    -------
    None

    Raises
    ------
    SuggestionDecisionError
        "missing" if no open suggestion of the guild has this ID.
    ValueError
        If `now` is naive.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    async with connection_lock(conn):
        try:
            cursor = await conn.execute(
                "UPDATE care_suggestions SET status = 'dismissed', resolution = 'keep', "
                "resolved_at = ?, resolved_by_id = ? WHERE id = ? AND guild_id = ? "
                "AND status = 'open'",
                (utc_iso(now), resolved_by_id, suggestion_id, guild_id),
            )
            if cursor.rowcount != 1:
                raise SuggestionDecisionError("missing")
        except BaseException:
            await conn.rollback()
            raise
        await conn.commit()


async def undo_accepted_suggestion(
    conn: aiosqlite.Connection,
    *,
    guild_id: int,
    suggestion_id: int,
    resolved_by_id: int,
    now: datetime,
) -> int:
    """Take an accepted suggestion back: the retired fact becomes active again.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.
    suggestion_id
        An ACCEPTED suggestion.
    resolved_by_id
        The moderator undoing it.
    now
        Timezone-aware moment.

    Returns
    -------
    int
        The fact that is active again.

    Raises
    ------
    SuggestionDecisionError
        "missing" if the guild has no accepted suggestion with this ID;
        "facts_changed" if the retired fact is no longer the one this
        suggestion retired (someone changed it since: reactivated, deleted,
        or its successor pointer moved). Nothing is written then.
    ValueError
        If `now` is naive.

    Notes
    -----
    The suggestion becomes DISMISSED ("keep both"), so the same suggestion is
    not made again for the same text. The chain stays sound for the reasons
    `aura.db.repository.reinstate_fact` gives.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    async with connection_lock(conn):
        try:
            async with conn.execute(
                f"SELECT {_COLUMNS} FROM care_suggestions WHERE id = ? AND guild_id = ? "
                "AND status = 'accepted'",
                (suggestion_id, guild_id),
            ) as cursor:
                row = await cursor.fetchone()
            if row is None:
                raise SuggestionDecisionError("missing")
            suggestion = _row_to_suggestion(tuple(row))
            assert suggestion.resolution is not None  # every accepted row has one
            retired, successor = _fact_to_retire(suggestion, suggestion.resolution)
            successor_condition = (
                "superseded_by_id IS NULL" if successor is None else "superseded_by_id = ?"
            )
            parameters: tuple[object, ...] = (retired, guild_id) + (
                () if successor is None else (successor,)
            )
            cursor = await conn.execute(
                "UPDATE facts SET status = 'active', superseded_by_id = NULL, superseded_at = NULL "
                f"WHERE id = ? AND guild_id = ? AND status = 'superseded' AND {successor_condition}",
                parameters,
            )
            if cursor.rowcount != 1:
                raise SuggestionDecisionError("facts_changed")
            await conn.execute(
                "UPDATE care_suggestions SET status = 'dismissed', resolution = 'keep', "
                "resolved_at = ?, resolved_by_id = ? WHERE id = ?",
                (utc_iso(now), resolved_by_id, suggestion_id),
            )
        except BaseException:
            await conn.rollback()
            raise
        await conn.commit()
    return retired


async def guilds_with_active_facts(conn: aiosqlite.Connection) -> list[int]:
    """Return every server that has at least one active fact.

    Parameters
    ----------
    conn
        Open database connection.

    Returns
    -------
    list[int]
        Server IDs, ascending.
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT DISTINCT guild_id FROM facts WHERE status = ? ORDER BY guild_id",
            (FactStatus.ACTIVE,),
        ) as cursor:
            rows = await cursor.fetchall()
    return [int(row[0]) for row in rows]


async def active_fact_texts(conn: aiosqlite.Connection, *, guild_id: int) -> list[tuple[int, str]]:
    """Return (ID, text) of every active fact of a server, by ID.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.

    Returns
    -------
    list[tuple[int, str]]
        Without embeddings: what the sweeper hashes to see whether a server's
        knowledge changed since its last scan.
    """
    async with connection_lock(conn):
        async with conn.execute(
            "SELECT id, content FROM facts WHERE guild_id = ? AND status = ? ORDER BY id",
            (guild_id, FactStatus.ACTIVE),
        ) as cursor:
            rows = await cursor.fetchall()
    return [(int(row[0]), str(row[1])) for row in rows]


async def candidate_verdict_seeds(
    conn: aiosqlite.Connection, *, guild_id: int
) -> list[tuple[int, int, PairVerdict, str]]:
    """Return judgements extraction's review already made about two facts that are now active.

    Parameters
    ----------
    conn
        Open database connection.
    guild_id
        The server.

    Returns
    -------
    list[tuple[int, int, PairVerdict, str]]
        (older fact, newer fact, verdict, reasoning) for every CONFIRMED
        candidate judged a replacement or a contradiction of its most similar
        fact, where that fact and the confirmed fact are both still active and
        the similar fact is the older one.

    Notes
    -----
    The judge already ran on exactly this pair (the candidate's text is the
    confirmed fact's text); taking its verdict over costs nothing and turns
    a judgement a moderator could only read into a decision they can make.
    """
    async with connection_lock(conn):
        async with conn.execute(
            """
            SELECT p.similar_fact_id, p.confirmed_fact_id, p.relationship,
                   p.relationship_reasoning
            FROM pending_facts p
            JOIN facts older ON older.id = p.similar_fact_id
            JOIN facts newer ON newer.id = p.confirmed_fact_id
            WHERE p.guild_id = ? AND p.status = 'confirmed'
              AND p.relationship IN ('supersession', 'contradiction')
              AND older.guild_id = p.guild_id AND newer.guild_id = p.guild_id
              AND older.status = ? AND newer.status = ?
              AND older.id < newer.id
            ORDER BY p.id
            """,
            (guild_id, FactStatus.ACTIVE, FactStatus.ACTIVE),
        ) as cursor:
            rows = await cursor.fetchall()
    return [(int(row[0]), int(row[1]), PairVerdict(row[2]), str(row[3] or "")) for row in rows]
