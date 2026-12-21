"""The knowledge-care scan: compare a server's active facts and store suggestions (Stufe 6h).

Extraction compares a new candidate with its single most similar fact, once,
and only proposes; two facts that are already active are never compared
again, so an appointment that was cancelled and moved stays active twice
until a moderator happens to notice. This module is the comparison that was
missing. Per server it:

1. closes open suggestions whose facts are no longer active;
2. turns judgements already made into suggestions (free): a stored pair
   verdict of SUPERSESSION or CONTRADICTION, and extraction's own verdict on
   a candidate that was confirmed next to the fact it was judged against;
3. finds near-identical duplicates by code (`aura.care.pairs.is_duplicate`);
4. asks the supersession judge about the narrowest candidate pairs
   (`aura.care.pairs.choose_pairs`), new facts first, within the guild's
   supersession budget, the scan's own share of it and the operator's
   cross-guild budget;
5. finds single-date events that are over by code (`aura.care.dates`).

Invariants
----------
* Nothing here changes a fact. A suggestion waits for a moderator.
* Every stop has a stored, content-free cause (`ScanOutcome`, and the
  failure's label for a failed call), so a quiet scan is never a silent one.
* The model only sees two fact texts, never a member message.
* CPU work (pair choice, date reading) runs in a worker thread.

Imports: the database layers, `aura.care` siblings, the supersession judge
and the plan gate. Nothing from Discord.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Final, Protocol

import aiosqlite
import numpy as np

from aura.billing.plan_gate import PlanGate, tiers_on
from aura.care.dates import is_past_event
from aura.care.pairs import CareFact, FactPair, PairChoice, choose_pairs
from aura.care.wake import CareScanWaker
from aura.config import ModelComponent, Settings
from aura.db.care import (
    PairVerdict,
    ScanOutcome,
    ScanState,
    SuggestionKind,
    SuggestionSource,
    active_fact_texts,
    candidate_verdict_seeds,
    count_open_suggestions,
    count_suggestions_made_on,
    facts_digest,
    guilds_with_active_facts,
    known_suggestion_keys,
    mark_obsolete_suggestions,
    open_suggestions,
    pair_digest,
    pair_verdicts,
    read_scan_state,
    record_pair_verdict,
    record_suggestion,
    try_acquire_care_call_slot,
    write_scan_state,
)
from aura.db.connection import utc_day, utc_iso, utc_now
from aura.db.cross_guild_budget import enforce_cross_guild_budget
from aura.db.models import Fact
from aura.db.pending_facts import get_milestone_fact_ids
from aura.db.repository import get_active_facts
from aura.embeddings import EMBEDDING_DTYPE
from aura.extraction.supersession import RelationshipJudgement, judge_relationship
from aura.llm_failures import FailureLabel, capture_call_failure, note_call_timeout
from aura.plans.limits import Capability

logger = logging.getLogger(__name__)

# Discord snowflakes carry their creation time; a fact's message ID is the
# moment its source was written, which is what "tomorrow" in it refers to.
_DISCORD_EPOCH_MS: Final = 1_420_070_400_000
_SNOWFLAKE_TIME_SHIFT: Final = 22

# A scan that stopped on a failed call is tried again after this pause, not
# at every sweep, so a provider outage costs one call per hour per guild.
FAILED_SCAN_RETRY: Final = timedelta(hours=1)


class Judge(Protocol):
    """The supersession judge's call shape (`judge_relationship`)."""

    def __call__(
        self, *, predecessor: str, candidate: str, model: str
    ) -> Awaitable[RelationshipJudgement | None]:
        """Judge `candidate` against the older `predecessor`."""
        ...


@dataclass
class ScanReport:
    """What one scan of one server did.

    Attributes
    ----------
    guild_id
        The server.
    outcome
        Why it stopped.
    failure_kind
        The failed call's content-free label, for JUDGE_FAILED.
    facts_scanned
        Active facts it looked at.
    suggestions_made
        New open suggestions, by kind.
    judge_calls
        Paid judge calls it made.
    pairs_waiting
        Candidate pairs it had to leave unjudged.
    """

    guild_id: int
    outcome: ScanOutcome = ScanOutcome.COMPLETE
    failure_kind: str | None = None
    facts_scanned: int = 0
    suggestions_made: dict[SuggestionKind, int] = field(default_factory=dict)
    judge_calls: int = 0
    pairs_waiting: int = 0

    @property
    def total_suggestions(self) -> int:
        """Return how many suggestions the scan made, of every kind."""
        return sum(self.suggestions_made.values())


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
    if fact.message_id <= 0:
        return created
    millis = (fact.message_id >> _SNOWFLAKE_TIME_SHIFT) + _DISCORD_EPOCH_MS
    try:
        written = datetime.fromtimestamp(millis / 1000, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return created
    if written > created + timedelta(minutes=5):
        return created
    return written


def judge_daily_cap(gate: PlanGate | None, guild_id: int, settings: Settings) -> int:
    """Return the guild's daily supersession budget, shared by extraction and the scan.

    Parameters
    ----------
    gate
        The plan gate, or None when none is built (tests, plans off).
    guild_id
        The server.
    settings
        SUPERSESSION_DAILY_CAP.

    Returns
    -------
    int
        With plans on, the plan's supersession hints (0 without that
        capability); with plans off, SUPERSESSION_DAILY_CAP for a guild Pro
        triggers may run in, else 0 -- extraction's own rule.
    """
    if gate is None:
        return settings.supersession_daily_cap
    if tiers_on(gate):
        limits = gate.safe_limits_for(guild_id)
        if not limits.includes(Capability.SUPERSESSION_HINTS):
            return 0
        return limits.supersession_daily_hints
    try:
        allowed = gate.allows_pro(guild_id)
    except Exception:
        logger.exception("The plan gate failed for a guild; the care scan judges nothing")
        return 0
    return settings.supersession_daily_cap if allowed else 0


@dataclass(frozen=True)
class _Analysis:
    """The worker thread's result."""

    choice: PairChoice
    past_fact_ids: tuple[int, ...]


def _analyse(
    facts: list[Fact], milestone_ids: set[int], settings: Settings, today: datetime
) -> _Analysis:
    """Choose pairs and find past events; CPU only, run in a worker thread."""
    care_facts: list[CareFact] = []
    for fact in facts:
        try:
            vector = np.frombuffer(fact.embedding, dtype=EMBEDDING_DTYPE)
        except ValueError:
            # Let pair selection count malformed buffers with other invalid vectors.
            vector = np.empty(0, dtype=EMBEDDING_DTYPE)
        care_facts.append(CareFact(fact_id=fact.id, content=fact.content, vector=vector))
    choice = choose_pairs(
        care_facts,
        pair_similarity=settings.care_pair_similarity,
        subject_overlap=settings.care_subject_overlap,
        subject_similarity_floor=settings.care_subject_similarity_floor,
        neighbours_per_fact=settings.care_neighbours_per_fact,
    )
    today_date = today.astimezone(UTC).date()
    past = tuple(
        fact.id
        for fact in facts
        if fact.id not in milestone_ids
        and is_past_event(fact.content, written_at=fact_written_at(fact), today=today_date)
    )
    return _Analysis(choice=choice, past_fact_ids=past)


class _Suggester:
    """Stores suggestions within the day's budget, never one twice."""

    def __init__(
        self,
        db: aiosqlite.Connection,
        *,
        guild_id: int,
        budget: int,
        known: set[tuple[str, int, int | None, str]],
        now: datetime,
        report: ScanReport,
    ) -> None:
        self._db = db
        self._guild_id = guild_id
        self.budget = budget
        self._known = known
        self._now = now
        self._report = report
        self.pairs_with_suggestion: set[tuple[int, int]] = {
            (older, newer) for _, older, newer, _ in known if newer is not None
        }
        self.facts_in_open_suggestion: set[int] = set()

    def available(self, older: int, newer: int | None) -> bool:
        """Keep both ends of a proposed decision free until it is recorded."""
        return older not in self.facts_in_open_suggestion and (
            newer is None or newer not in self.facts_in_open_suggestion
        )

    def knows(self, kind: SuggestionKind, older: int, newer: int | None, digest: str) -> bool:
        """Report whether exactly this suggestion was ever made."""
        return (kind.value, older, newer, digest) in self._known

    async def make(
        self,
        kind: SuggestionKind,
        older: int,
        newer: int | None,
        digest: str,
        source: SuggestionSource,
        reasoning: str | None = None,
    ) -> bool:
        """Store one suggestion; False when the budget is spent or it already exists."""
        if (
            self.budget <= 0
            or not self.available(older, newer)
            or self.knows(kind, older, newer, digest)
        ):
            return False
        row = await record_suggestion(
            self._db,
            guild_id=self._guild_id,
            kind=kind,
            older_fact_id=older,
            newer_fact_id=newer,
            digest=digest,
            source=source,
            now=self._now,
            reasoning=reasoning,
        )
        self._known.add((kind.value, older, newer, digest))
        if row is None:
            return False
        self.budget -= 1
        self._report.suggestions_made[kind] = self._report.suggestions_made.get(kind, 0) + 1
        if newer is not None:
            self.pairs_with_suggestion.add((older, newer))
        self.facts_in_open_suggestion.update(i for i in (older, newer) if i is not None)
        return True


_SUGGESTION_FOR_VERDICT: Final[dict[PairVerdict, SuggestionKind]] = {
    PairVerdict.SUPERSESSION: SuggestionKind.REPLACE,
    PairVerdict.CONTRADICTION: SuggestionKind.CONFLICT,
}


def _judging_order(candidates: Iterable[FactPair], newest_seen: int) -> list[FactPair]:
    """Pairs with a fact the last scan did not see first, then by priority."""
    return sorted(
        candidates,
        key=lambda pair: (pair.newer_id <= newest_seen, -pair.priority, pair.older_id),
    )


async def scan_guild(
    db: aiosqlite.Connection,
    *,
    guild_id: int,
    settings: Settings,
    plan_gate: PlanGate | None,
    now: datetime,
    judge: Judge = judge_relationship,
) -> ScanReport:
    """Scan one server's active facts and store suggestions for its moderators.

    Parameters
    ----------
    db
        Open database connection.
    guild_id
        The server.
    settings
        The CARE_* settings, the supersession model and the budgets.
    plan_gate
        Decides the guild's supersession budget; None means plans off and no
        billing (SUPERSESSION_DAILY_CAP).
    now
        Timezone-aware moment.
    judge
        The judge to ask (the real one in production).

    Returns
    -------
    ScanReport
        Also stored, content-free, as the guild's scan state.

    Raises
    ------
    ValueError
        If `now` is naive.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    report = ScanReport(guild_id=guild_id)
    today = utc_day(now)
    await mark_obsolete_suggestions(db, guild_id=guild_id)

    all_facts = sorted(await get_active_facts(db, guild_id), key=lambda fact: fact.id)
    if len(all_facts) > settings.care_max_facts:
        logger.info(
            "Care scan of guild %s looks at its newest %d of %d active facts",
            guild_id,
            settings.care_max_facts,
            len(all_facts),
        )
    facts = all_facts[-settings.care_max_facts :]
    report.facts_scanned = len(facts)
    by_id = {fact.id: fact for fact in facts}
    digest_of_facts = facts_digest([(fact.id, fact.content) for fact in all_facts])
    previous = await read_scan_state(db, guild_id=guild_id)
    newest_seen = previous.max_fact_id if previous is not None else 0

    milestone_ids = await get_milestone_fact_ids(db, guild_id=guild_id)
    analysis = await asyncio.to_thread(_analyse, facts, milestone_ids, settings, now)

    made_today = await count_suggestions_made_on(db, guild_id=guild_id, day=today)
    open_now = await count_open_suggestions(db, guild_id=guild_id)
    budget = min(
        settings.care_daily_suggestions - made_today,
        settings.care_max_open_suggestions - open_now,
    )
    suggester = _Suggester(
        db,
        guild_id=guild_id,
        budget=budget,
        known=await known_suggestion_keys(db, guild_id=guild_id),
        now=now,
        report=report,
    )
    for suggestion in await open_suggestions(
        db, guild_id=guild_id, limit=settings.care_max_open_suggestions
    ):
        suggester.facts_in_open_suggestion.add(suggestion.older_fact_id)
        if suggestion.newer_fact_id is not None:
            suggester.facts_in_open_suggestion.add(suggestion.newer_fact_id)

    # 1. Judgements already made, free.
    verdicts = await pair_verdicts(db, guild_id=guild_id)
    for older, newer, verdict, reasoning in await candidate_verdict_seeds(db, guild_id=guild_id):
        if (
            older not in by_id
            or newer not in by_id
            or (older, newer) in verdicts
            or not suggester.available(older, newer)
        ):
            continue
        digest = pair_digest(by_id[older].content, by_id[newer].content)
        await record_pair_verdict(
            db,
            guild_id=guild_id,
            older_fact_id=older,
            newer_fact_id=newer,
            digest=digest,
            verdict=verdict,
            source=SuggestionSource.CANDIDATE,
            now=now,
        )
        verdicts[(older, newer)] = (digest, verdict)
        await suggester.make(
            _SUGGESTION_FOR_VERDICT[verdict],
            older,
            newer,
            digest,
            SuggestionSource.CANDIDATE,
            reasoning or None,
        )
    for (older, newer), (digest, verdict) in sorted(verdicts.items()):
        kind = _SUGGESTION_FOR_VERDICT.get(verdict)
        if (
            kind is None
            or older not in by_id
            or newer not in by_id
            or not suggester.available(older, newer)
        ):
            continue
        if digest != pair_digest(by_id[older].content, by_id[newer].content):
            continue
        await suggester.make(kind, older, newer, digest, SuggestionSource.JUDGE)

    # 2. Duplicates, by code.
    for pair in analysis.choice.duplicates:
        if not suggester.available(pair.older_id, pair.newer_id):
            continue
        digest = pair_digest(by_id[pair.older_id].content, by_id[pair.newer_id].content)
        await suggester.make(
            SuggestionKind.DUPLICATE, pair.older_id, pair.newer_id, digest, SuggestionSource.CODE
        )

    # 3. The judge, on the narrowest pairs nobody has decided yet.
    duplicate_pairs = {(pair.older_id, pair.newer_id) for pair in analysis.choice.duplicates}
    to_judge = [
        pair
        for pair in analysis.choice.candidates
        if suggester.available(pair.older_id, pair.newer_id)
        and (pair.older_id, pair.newer_id) not in duplicate_pairs
        and (pair.older_id, pair.newer_id) not in suggester.pairs_with_suggestion
        and verdicts.get((pair.older_id, pair.newer_id), ("", None))[0]
        != pair_digest(by_id[pair.older_id].content, by_id[pair.newer_id].content)
    ]
    await _judge_pairs(
        db,
        pairs=_judging_order(to_judge, newest_seen),
        by_id=by_id,
        suggester=suggester,
        settings=settings,
        plan_gate=plan_gate,
        now=now,
        report=report,
        judge=judge,
    )

    # 4. Events that are over, by code; never a fact already in a suggestion.
    for fact_id in analysis.past_fact_ids:
        if fact_id in suggester.facts_in_open_suggestion:
            continue
        digest = pair_digest(by_id[fact_id].content, None)
        made = await suggester.make(
            SuggestionKind.PAST, fact_id, None, digest, SuggestionSource.CODE
        )
        if not made and suggester.budget <= 0:
            break

    if suggester.budget <= 0 and report.outcome is ScanOutcome.COMPLETE:
        report.outcome = ScanOutcome.SUGGESTION_LIMIT
    await write_scan_state(
        db,
        guild_id=guild_id,
        state=ScanState(
            facts_digest=digest_of_facts,
            scanned_day=today,
            scanned_at=utc_iso(now),
            max_fact_id=max((fact.id for fact in all_facts), default=0),
            outcome=report.outcome,
            failure_kind=report.failure_kind,
            pairs_waiting=report.pairs_waiting,
        ),
    )
    logger.info(
        "Care scan of guild %s: %d facts, %d new suggestion(s), %d judge call(s), "
        "%d pair(s) waiting, outcome %s%s",
        guild_id,
        report.facts_scanned,
        report.total_suggestions,
        report.judge_calls,
        report.pairs_waiting,
        report.outcome.value,
        f" ({report.failure_kind})" if report.failure_kind else "",
    )
    return report


async def _judge_pairs(
    db: aiosqlite.Connection,
    *,
    pairs: list[FactPair],
    by_id: dict[int, Fact],
    suggester: _Suggester,
    settings: Settings,
    plan_gate: PlanGate | None,
    now: datetime,
    report: ScanReport,
    judge: Judge,
) -> None:
    """Ask the judge about `pairs` in order until a bound stops it; record why."""
    if not pairs:
        return

    def stop(outcome: ScanOutcome, index: int, failure: str | None = None) -> None:
        report.outcome = outcome
        report.failure_kind = failure
        report.pairs_waiting = sum(
            suggester.available(p.older_id, p.newer_id) for p in pairs[index:]
        )

    if suggester.budget <= 0:
        stop(ScanOutcome.SUGGESTION_LIMIT, 0)
        return
    model = settings.resolve_model(ModelComponent.SUPERSESSION)
    if model is None or not settings.is_llm_configured(ModelComponent.SUPERSESSION):
        stop(ScanOutcome.NO_MODEL, 0)
        return
    daily_cap = judge_daily_cap(plan_gate, by_id[pairs[0].older_id].guild_id, settings)
    if daily_cap <= 0 or settings.care_daily_judgements <= 0:
        stop(ScanOutcome.NOT_ALLOWED, 0)
        return

    for index, pair in enumerate(pairs):
        # A previous judgement in this very loop can have occupied either end.
        if not suggester.available(pair.older_id, pair.newer_id):
            continue
        if suggester.budget <= 0:
            stop(ScanOutcome.SUGGESTION_LIMIT, index)
            return
        older, newer = by_id[pair.older_id], by_id[pair.newer_id]
        if not await enforce_cross_guild_budget(
            db,
            day=utc_day(now),
            budget_usd=settings.cross_guild_daily_budget_usd,
            mode=settings.cross_guild_budget_mode,
        ):
            stop(ScanOutcome.BUDGET_REFUSED, index)
            return
        granted = await try_acquire_care_call_slot(
            db,
            guild_id=older.guild_id,
            daily_cap=daily_cap,
            care_daily_cap=settings.care_daily_judgements,
            now=now,
        )
        if not granted:
            stop(ScanOutcome.CAP_REACHED, index)
            return
        report.judge_calls += 1
        with capture_call_failure() as trace:
            try:
                judgement = await asyncio.wait_for(
                    judge(predecessor=older.content, candidate=newer.content, model=model),
                    timeout=settings.care_judge_timeout_seconds,
                )
            except TimeoutError:
                note_call_timeout()
                judgement = None
            except Exception as exc:
                # The shipped judge never raises; anything that does is a bug
                # in it, and must end this scan like a failed call -- with its
                # state written, so the next try waits FAILED_SCAN_RETRY
                # instead of spending a slot on every sweep.
                logger.error(
                    "The care judge raised %s for guild %s; treated as a failed call",
                    type(exc).__name__,
                    older.guild_id,
                )
                judgement = None
        if judgement is None:
            label = trace.label or FailureLabel.UNUSABLE_REPLY
            stop(ScanOutcome.JUDGE_FAILED, index, label.value)
            logger.warning(
                "Care scan of guild %s stopped: a judge call failed (%s); it is tried "
                "again in %d minutes",
                older.guild_id,
                label.value,
                int(FAILED_SCAN_RETRY.total_seconds() // 60),
            )
            return
        verdict = PairVerdict(judgement.relationship.value)
        digest = pair_digest(older.content, newer.content)
        await record_pair_verdict(
            db,
            guild_id=older.guild_id,
            older_fact_id=older.id,
            newer_fact_id=newer.id,
            digest=digest,
            verdict=verdict,
            source=SuggestionSource.JUDGE,
            now=now,
        )
        kind = _SUGGESTION_FOR_VERDICT.get(verdict)
        if kind is not None:
            await suggester.make(
                kind, older.id, newer.id, digest, SuggestionSource.JUDGE, judgement.reasoning
            )


def needs_scan(state: ScanState | None, digest: str, now: datetime) -> bool:
    """Report whether a server's knowledge changed enough since its last scan to scan again.

    Parameters
    ----------
    state
        The last scan, or None.
    digest
        `facts_digest` of the server's active facts now.
    now
        Timezone-aware moment.

    Returns
    -------
    bool
        True when it was never scanned, its facts changed, the UTC day turned
        (events become past, budgets renew), or the last scan stopped on a
        failed call at least `FAILED_SCAN_RETRY` ago.
    """
    if state is None or state.facts_digest != digest or state.scanned_day != utc_day(now):
        return True
    if state.outcome is ScanOutcome.JUDGE_FAILED:
        scanned_at = datetime.fromisoformat(state.scanned_at)
        if scanned_at.tzinfo is None:
            scanned_at = scanned_at.replace(tzinfo=UTC)
        return now - scanned_at >= FAILED_SCAN_RETRY
    return False


async def sweep_once(
    db: aiosqlite.Connection,
    *,
    settings: Settings,
    plan_gate: PlanGate | None,
    now: datetime,
    judge: Judge = judge_relationship,
) -> list[ScanReport]:
    """Scan every server whose knowledge changed since its last scan.

    Parameters
    ----------
    db
        Open database connection.
    settings
        Loaded configuration.
    plan_gate
        The plan gate.
    now
        Timezone-aware moment.
    judge
        The judge to ask.

    Returns
    -------
    list[ScanReport]
        One per scanned server. A server whose scan raised is logged and
        skipped; the others still run.
    """
    if not settings.care_scan_enabled:
        return []
    reports: list[ScanReport] = []
    for guild_id in await guilds_with_active_facts(db):
        try:
            texts = await active_fact_texts(db, guild_id=guild_id)
            digest = await asyncio.to_thread(facts_digest, texts)
            state = await read_scan_state(db, guild_id=guild_id)
            if not needs_scan(state, digest, now):
                continue
            reports.append(
                await scan_guild(
                    db,
                    guild_id=guild_id,
                    settings=settings,
                    plan_gate=plan_gate,
                    now=now,
                    judge=judge,
                )
            )
        except Exception:
            logger.exception("Care scan of guild %s failed; the next sweep tries again", guild_id)
    return reports


async def run_care_sweeper(
    db: aiosqlite.Connection,
    *,
    settings: Settings,
    plan_gate: PlanGate | None,
    waker: CareScanWaker | None = None,
) -> None:
    """Sweep for servers to scan, every CARE_SCAN_INTERVAL_SECONDS or when woken.

    Parameters
    ----------
    db
        Open database connection.
    settings
        Loaded configuration.
    plan_gate
        The plan gate.
    waker
        Wakes the sweeper when a fact becomes active.

    Returns
    -------
    None
        Runs until cancelled.

    Notes
    -----
    Never dies of a failure it can survive (logged, next sweep), the
    extraction sweeper's rule. CancelledError still propagates.
    """
    logger.info(
        "Care sweeper started: %s, every %.0fs, up to %d judge call(s) and %d suggestion(s) "
        "per guild per UTC day (suggests only -- a moderator decides in /aura-pending)",
        "on" if settings.care_scan_enabled else "off",
        settings.care_scan_interval_seconds,
        settings.care_daily_judgements,
        settings.care_daily_suggestions,
    )
    while True:
        try:
            await sweep_once(db, settings=settings, plan_gate=plan_gate, now=utc_now())
        except Exception:
            logger.exception("Care sweep failed; continuing")
        if waker is None:
            await asyncio.sleep(settings.care_scan_interval_seconds)
        else:
            await waker.wait(settings.care_scan_interval_seconds)
