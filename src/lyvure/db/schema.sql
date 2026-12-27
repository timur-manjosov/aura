CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding BLOB NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'superseded')) DEFAULT 'active',
    superseded_by_id INTEGER REFERENCES facts(id),
    created_at TEXT NOT NULL,
    superseded_at TEXT,
    -- P7a: the Discord user who wrote the source message, kept so a member's
    -- deletion request can find what was taken from their messages even after
    -- the message itself is gone. NULL = never looked up (rows from before
    -- P7a), 0 = looked up and unknown. A deletion request deletes the row or
    -- clears this column with the message link. Not a knowledge-model
    -- component: like `embedding`, it is derived from the origin reference.
    source_author_id INTEGER,
    -- Older backups may lack an author that was learned later.
    author_looked_up INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_facts_guild_status ON facts(guild_id, status);
-- Mixed-status keyset pages also need guild followed directly by rowid.
CREATE INDEX IF NOT EXISTS idx_facts_guild ON facts(guild_id);
CREATE INDEX IF NOT EXISTS idx_facts_active_created
    ON facts(guild_id, created_at, id) WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_facts_retired_time
    ON facts(guild_id, superseded_at, id) WHERE status = 'superseded';

-- CLAUDE.md's fourth knowledge-model component: two DIFFERENT facts a
-- moderator decided belong in one answer. Not "the same fact worded
-- differently" (that is fact_variants) and not "this replaced that" (that is
-- facts.status + superseded_by_id) -- the relationship no similarity search
-- can derive, which is why the only writer is the mod-gated /lyvure-link.
--
-- UNDIRECTED, enforced in the data rather than only in the reader's head. The
-- CHECK plus the two-column primary key together make one row per unordered
-- pair a hard guarantee: sorting the pair before insert (see
-- lyvure.db.repository.link_facts) is then the only way a row can be written at
-- all, so "linked" cannot depend on which ID a moderator typed first, and no
-- second row for the reverse direction is representable.
--
-- NO STATUS COLUMN, and no rewrite when either end is superseded. A link
-- points at a fact ID for the fact's whole life; retrieval follows the
-- supersession chain forward at read time (lyvure.db.repository's
-- resolve_active_successors) so the link lands on whatever is current. Storing
-- a resolved target instead would need every supersession to rewrite every
-- link touching it -- more writes, and a chance for one to be missed.
--
-- NO GUILD COLUMN, because it would be derivable and therefore a second copy
-- of the truth that could disagree with facts.guild_id. Guild isolation is
-- enforced at write time (link_facts refuses a pair that is not wholly inside
-- one guild) AND re-checked at read time by joining both ends back to facts,
-- so a row written by anything other than link_facts still cannot leak one
-- server's fact into another's answer.
CREATE TABLE IF NOT EXISTS fact_links (
    fact_a_id INTEGER NOT NULL REFERENCES facts(id),
    fact_b_id INTEGER NOT NULL REFERENCES facts(id),
    created_at TEXT NOT NULL,
    PRIMARY KEY (fact_a_id, fact_b_id),
    CHECK (fact_a_id < fact_b_id)
);

-- ---------------------------------------------------------------------------
-- Everything above is the knowledge model (fact, timestamp, status, link).
-- Everything below is NOT, and must never be treated as if it were.
-- ---------------------------------------------------------------------------

-- Phase 2 diagnostic scaffolding: the gate's full decision trail per message.
-- A classifier score is none of the four things CLAUDE.md admits into the
-- knowledge model, so it gets its own table with no foreign key to facts in
-- either direction -- this table can be dropped wholesale once proactive
-- relief is tuned, without the knowledge model noticing.
--
-- Stores no message text, deliberately: guild/channel/message ID resolves to
-- a Discord permalink, exactly as a fact references its own origin, so raw
-- message content is never duplicated into Lyvure's database.
--
-- Grows by one ~120-byte row per human message Lyvure can see. Not pruned: this
-- is short-lived debugging scaffolding meant to be watched and then removed,
-- and a retention policy would be more machinery than the thing it protects.
--
-- Every stage column past Stage 1 is nullable because the gate short-circuits:
-- a message that fails Stage 1 has no Stage 2 score to record, and NULL says
-- "never evaluated" where 0.0 would falsely say "evaluated and scored zero".
-- The cooldown and cap columns record the state observed *at evaluation time*
-- rather than being recomputed later, since that state is exactly what cannot
-- be reconstructed after the fact.
CREATE TABLE IF NOT EXISTS proactive_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    -- Contrastive: question-exemplar similarity minus statement-exemplar
    -- similarity, so it spans [-2, 2] and not [0, 1]. Deliberately NOT named
    -- `score` like the Phase 2a-1 column it replaces: that one held a
    -- one-sided similarity, the two numbers are not comparable, and a shared
    -- name would have silently mixed both scales into one recalibration set.
    actor_tag BLOB,
    stage1_score REAL NOT NULL,
    stage1_passed INTEGER NOT NULL CHECK (stage1_passed IN (0, 1)),
    stage2_top_score REAL,
    stage2_runner_up_score REAL,
    stage2_gap REAL,
    stage2_passed INTEGER CHECK (stage2_passed IN (0, 1)),
    cooldown_seconds_remaining REAL,
    daily_count INTEGER,
    daily_cap INTEGER,
    -- Phase 2a-3 synthesis outcome, filled in AFTER the gate trail is first
    -- recorded (see update_synthesis_outcome). Both nullable, and NULL means
    -- three honest things at once: the message never reached synthesis (any
    -- verdict other than ELIGIBLE), or synthesis produced no result (the LLM
    -- call failed or is not configured), depending on the verdict beside them.
    -- These columns are additive over Phase 2a-2's shape and are back-filled by
    -- an ALTER TABLE migration on an existing table (see verify_signal_schema),
    -- NOT by dropping it: unlike the 2a-1 -> 2a-2 change, no existing column's
    -- meaning changes, so the collected tuning data stays valid.
    synthesis_answers_question INTEGER CHECK (synthesis_answers_question IN (0, 1)),
    synthesis_posted INTEGER CHECK (synthesis_posted IN (0, 1)),
    -- Phase 2b-1's grace-period outcome, filled in AFTER the gate trail is
    -- first recorded (see update_grace_outcome), same split-write pattern as
    -- the synthesis columns above and for the same reason: the ELIGIBLE trail
    -- must exist before the (now longer) wait begins, so a concurrent
    -- redelivery cannot win the (channel_id, message_id) ON CONFLICT and
    -- replace it with a DUPLICATE_DELIVERY artefact. NULL means "never
    -- reached a grace period" (any verdict other than ELIGIBLE); a non-NULL
    -- value distinguishes a wait still in flight (pending) from every way it
    -- can end. See GracePeriodOutcome for the closed set of values.
    grace_period_outcome TEXT CHECK (
        grace_period_outcome IN (
            'pending', 'cancelled_by_human', 'expired_and_proceeded', 'stood_down_on_recheck'
        )
    ),
    verdict TEXT NOT NULL,
    created_at TEXT NOT NULL,
    -- 6c: where the paid stage of an ELIGIBLE message ended, and why a model
    -- call produced nothing (see lyvure.db.proactive_signals.SynthesisOutcome
    -- and CALL_FAILURE_LABELS). NULL for every other verdict and for rows
    -- written before 6c. Fixed labels only: no message or answer text.
    synthesis_outcome TEXT CHECK (
        synthesis_outcome IN (
            'posted', 'not_configured', 'no_facts', 'call_failed', 'declined',
            'not_a_request', 'conflict', 'uncited', 'check_refused', 'check_failed',
            'channel_disabled', 'moved_on', 'too_late', 'send_failed'
        )
    ),
    call_failure_kind TEXT CHECK (
        call_failure_kind IN (
            'key_limit', 'key_invalid', 'transport', 'request', 'unusable_reply', 'timeout'
        )
    ),
    -- Stufe 6g, additive (verify_signal_schema): whether the answer call's
    -- unusable reply was cut off at its output ceiling, and whether a second
    -- answer call was made under the same slot. NULL on older rows.
    call_cut_off INTEGER CHECK (call_cut_off IN (0, 1)),
    answer_retried INTEGER CHECK (answer_retried IN (0, 1)),
    first_failure_kind TEXT CHECK (first_failure_kind IN ('cut_off', 'transport')),
    delivery_stop TEXT CHECK (delivery_stop IN ('facts_changed', 'retry_budget')),
    -- Extended labels for evidence and plan checks, without rewriting older rows.
    withheld_reason TEXT CHECK (withheld_reason IN (
        'date_gap', 'plan_excludes', 'monthly_quota', 'cost_brake', 'month_changed', 'evidence_check'
    )),
    -- Discord's gateway can redeliver an event after a resumed session; the
    -- same message classified twice is one observation, not two, and a
    -- duplicate row would quietly skew every reading taken from this table.
    -- Scoped per channel rather than trusting snowflakes to be globally
    -- unique, since nothing here depends on that being true.
    UNIQUE (channel_id, message_id)
);

CREATE INDEX IF NOT EXISTS idx_proactive_signals_guild_id
    ON proactive_signals(guild_id, id DESC);

-- The durable budget ledger: one row per message that became eligible for
-- (future) paid synthesis. Deliberately one table serving both protections,
-- because both are questions about the same set of events:
--
--   * per-channel cooldown -- is there a row for this channel newer than
--     (now - cooldown)?
--   * per-guild daily cap   -- how many rows does this guild have for today?
--
-- Two separate mechanisms (say, a "last escalation" row per channel plus a
-- counter row per guild) would need to be kept in step with each other; one
-- append-only ledger cannot disagree with itself. It is also why both survive
-- a container restart for free: there is no in-memory state to lose.
--
-- Rows are written *before* any expensive work, never after it, so a crash
-- mid-synthesis spends the slot rather than silently refunding it -- the
-- conservative direction for something whose whole job is bounding spend.
CREATE TABLE IF NOT EXISTS proactive_escalations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    actor_tag BLOB,
    escalated_at TEXT NOT NULL,
    -- The UTC calendar day (YYYY-MM-DD) escalated_at falls in, stored rather
    -- than derived per query so the daily count is one indexed equality
    -- lookup and cannot drift from how a query happens to parse timestamps.
    -- UTC, not local time: see lyvure.db.proactive_state for why.
    escalation_day TEXT NOT NULL,
    -- Stufe 6g, additive (verify_escalation_schema adds both to an older
    -- table). When the escalation ended without a post: NULL while it runs,
    -- after a post, and after a crash -- all three keep the full cooldown, so
    -- only a settled silence shortens it (PROACTIVE_SILENT_COOLDOWN_SECONDS).
    stood_down_at TEXT,
    -- Answer calls made beyond the first under this one slot (the bounded
    -- retry after a cut-off or transport failure), so the cross-guild budget
    -- and the plan cost brake count every paid call, not only the slot.
    extra_answer_calls INTEGER NOT NULL DEFAULT 0 CHECK (extra_answer_calls >= 0),
    -- Idempotency against Discord redelivering the same message event after a
    -- resumed session: a duplicate must not consume a second slot from either
    -- the cooldown or the daily cap.
    --
    -- Load-bearing, not defensive decoration. Verified against the installed
    -- discord.py: ConnectionState.parse_message_create dispatches 'message'
    -- unconditionally, and the message deque it appends to afterwards is only a
    -- cache for get_message -- it is never consulted to suppress a repeat. So
    -- when the gateway replays events after a RESUME, on_message fires again
    -- with the same message ID and nothing upstream of this constraint stops
    -- the second delivery from spending a second slot.
    UNIQUE (channel_id, message_id)
);

CREATE INDEX IF NOT EXISTS idx_proactive_escalations_guild_day
    ON proactive_escalations(guild_id, escalation_day);

CREATE INDEX IF NOT EXISTS idx_proactive_escalations_channel_time
    ON proactive_escalations(channel_id, escalated_at DESC);

-- Per-channel on/off switch for proactive relief (CLAUDE.md's second
-- trigger), set by a moderator via /lyvure-config. NOT part of the knowledge
-- model -- it is a configuration of the existing Trigger 2 mechanism, not a
-- fifth mechanism, and like the two tables above it has no foreign key to
-- facts in either direction.
--
-- A channel with NO row here is OFF. Proactive relief is opt-in per channel by
-- design, not opt-out: this phase is the first time Lyvure spends money and
-- posts publicly, its thresholds are still un-recalibrated placeholders, and
-- CLAUDE.md requires the trigger to be "deliberately conservative, to avoid
-- unwanted interruptions." A bot that started volunteering answers in every
-- channel the moment it joined a server -- against placeholder thresholds --
-- is exactly the trust-damaging behaviour this phase is built to avoid. So a
-- moderator must consciously choose each channel Lyvure may speak up in.
--
-- channel_id is the primary key: a Discord channel (including a thread, which
-- gets its own channel ID) is globally unique, and the on/off state is a
-- property of the channel, not of the guild. guild_id is kept for isolation
-- queries and for showing a moderator their own channels.
CREATE TABLE IF NOT EXISTS proactive_channel_config (
    channel_id INTEGER PRIMARY KEY,
    guild_id INTEGER NOT NULL,
    proactive_enabled INTEGER NOT NULL CHECK (proactive_enabled IN (0, 1)),
    -- Who last changed it and when, for a moderator auditing why a channel is
    -- (or isn't) speaking. Not load-bearing; purely diagnostic.
    updated_by_id INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_proactive_channel_config_guild
    ON proactive_channel_config(guild_id);

-- Per-channel on/off switch for automatic fact extraction (Phase 3a), set by a
-- moderator via /lyvure-config. Deliberately its OWN table, not a second column
-- read off proactive_channel_config: extraction and proactive relief are two
-- independent mechanisms that happen to both hang off on_message, and
-- reports/phase-3-pre-analysis.md Section 1c found a real collision risk in
-- reusing proactive relief's gate for extraction -- a channel a moderator
-- opted into *answering* questions in is not necessarily one they want every
-- message *read for facts*, and the reverse holds just as much. One shared
-- gate would silently couple two decisions CLAUDE.md treats as separate.
--
-- Same invariant as proactive_channel_config for the same reason: a channel
-- with NO row is OFF. Phase 3a-1 ships only the local, free first filter,
-- unwired from any live path (see lyvure.extraction) -- but the gate that will
-- eventually guard it is built now, opt-in by default, consistent with every
-- other Lyvure mechanism that posts or reads at volume.
CREATE TABLE IF NOT EXISTS extraction_channel_config (
    channel_id INTEGER PRIMARY KEY,
    guild_id INTEGER NOT NULL,
    extraction_enabled INTEGER NOT NULL CHECK (extraction_enabled IN (0, 1)),
    updated_by_id INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    -- P7a: when Lyvure posted its one-time "messages here are read" notice in
    -- this channel; NULL = never. Set once, never cleared.
    privacy_notice_posted_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_extraction_channel_config_guild
    ON extraction_channel_config(guild_id);

-- Phase 3a-2's batch collector: candidate messages waiting for their channel's
-- batch window to close (see lyvure.extraction.pipeline).
--
-- Only references survive restart. The two legacy text fields stay empty for
-- schema compatibility. Live payloads use the volatile_sources TEMP table.
-- A cold batch must revalidate the original sources before any model call.
--
-- The primary key is (channel_id, message_id) rather than a surrogate id, so a
-- redelivered gateway event cannot enqueue the same message twice and pay to
-- distill it twice within one batch.
--
-- enqueued_at is Lyvure's own clock; message_created_at is Discord's timestamp
-- for the message itself. Both are kept because they answer different
-- questions: the first decides when this channel's window closes, the second
-- is context the distillation model is actually shown (see the phase brief's
-- "channel context" decision).
CREATE TABLE IF NOT EXISTS extraction_queue (
    channel_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    guild_id INTEGER NOT NULL,
    channel_name TEXT NOT NULL,
    content TEXT NOT NULL,
    message_created_at TEXT NOT NULL,
    enqueued_at TEXT NOT NULL,
    -- P7a: the message's author, so a deletion request can remove a message
    -- still waiting here. NULL only for rows queued before P7a (minutes).
    author_id INTEGER,
    PRIMARY KEY (channel_id, message_id)
);

-- Enforce the same invariant on a new database and on the previous table
-- layout. A migration may clear old text without rebuilding the queue.
CREATE TRIGGER IF NOT EXISTS require_capture_reference_insert
BEFORE INSERT ON extraction_queue
WHEN NEW.channel_name IS NOT '' OR NEW.content IS NOT ''
BEGIN
    SELECT RAISE(ABORT, 'The capture queue only stores references.');
END;

CREATE TRIGGER IF NOT EXISTS require_capture_reference_update
BEFORE UPDATE OF channel_name, content ON extraction_queue
WHEN NEW.channel_name IS NOT '' OR NEW.content IS NOT ''
BEGIN
    SELECT RAISE(ABORT, 'The capture queue only stores references.');
END;

CREATE INDEX IF NOT EXISTS idx_extraction_queue_enqueued
    ON extraction_queue(enqueued_at);

-- Phase 3a-2's staging area: fact CANDIDATES produced by the distillation
-- model, before any human has confirmed them.
--
-- WHY A SEPARATE TABLE RATHER THAN A THIRD `facts.status` VALUE. Both were on
-- the table; this is the reasoning, recorded because the choice is not obvious
-- either way:
--
--   1. Every read path over `facts` today filters on status = 'active' and
--      nothing else. Adding a 'pending' status would make each of those a
--      place where forgetting one predicate silently leaks an unconfirmed,
--      machine-written sentence into a cited public answer -- across
--      get_active_facts, find_similar_facts, /lyvure-facts, /lyvure-supersede and
--      both synthesis triggers. A separate table cannot be read by accident:
--      no existing query names it. That asymmetry is the whole argument.
--   2. A candidate carries fields a real fact must never have -- the model's
--      category, the possible-predecessor hint and its score, who resolved it
--      and when. On `facts` those are columns that are NULL for every genuine
--      row, and their presence invites the question of whether a fact might
--      legitimately have one.
--   3. CLAUDE.md admits exactly four things into the knowledge model. A
--      sentence no human has confirmed is not a fact yet; it is extraction
--      scaffolding, the same category as the two Phase 2 tables above, and it
--      belongs on this side of the line drawn at the top of this file.
--
-- Confirming a candidate creates an ordinary row in `facts` through the
-- ordinary insert path, so there stays exactly one way a fact comes into
-- existence. confirmed_fact_id records which one, so the trail from an
-- automatic fact back to the message and the model output that produced it
-- stays walkable.
--
-- Resolved candidates are kept rather than deleted, mirroring how a superseded
-- fact is kept: "the model proposed this and a moderator rejected it" is the
-- only evidence a later phase has for whether extraction is worth its cost.
--
-- The UNIQUE constraint makes staging idempotent. A batch re-distilled after a
-- crash (see lyvure.extraction.pipeline) produces the same sentences from the
-- same messages, and those must land as the same candidates, not as duplicates
-- a moderator has to reject one by one. It is deliberately (channel, message,
-- content) and not (channel, message): one message can legitimately assert two
-- separate things.
CREATE TABLE IF NOT EXISTS pending_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    -- The DISTILLED sentence the model wrote, never a copy of the source
    -- message. Whether that is actually true of a given row is a property of
    -- the prompt, measured in reports/phase-3a-2.txt, not something this
    -- schema can enforce.
    content TEXT NOT NULL,
    embedding BLOB NOT NULL,
    category TEXT NOT NULL CHECK (
        category IN (
            'announcement', 'rule', 'decision', 'event', 'status_change', 'milestone'
        )
    ),
    status TEXT NOT NULL CHECK (status IN ('pending', 'confirmed', 'discarded'))
        DEFAULT 'pending',
    -- The possible predecessor this candidate may restate, and how similar it
    -- scored. Advisory: it is shown to the confirming moderator and decides
    -- nothing.
    similar_fact_id INTEGER REFERENCES facts(id),
    similar_fact_score REAL,
    -- Phase 3a-3: what a model judged that similarity to actually MEAN, and the
    -- one sentence it gave for why. Filled in at staging time, and only for a
    -- candidate whose similar_fact_id above is set -- the judgment call fires
    -- for nothing else, which is what keeps it a small slice of extraction's
    -- volume.
    --
    -- STILL ADVISORY, and this is the property the whole sub-phase rests on: a
    -- 'supersession' here is a PROPOSAL a moderator reads, never an action.
    -- Nothing in this codebase supersedes a fact from these columns; the only
    -- caller of supersede_fact is /lyvure-supersede, run by a human. Storing a
    -- judgment beside the candidate rather than acting on it is the entire
    -- design.
    --
    -- Both NULL means "never judged", which is an ordinary, expected state with
    -- three causes: the candidate was never flagged for dedup at all, the daily
    -- cap refused the call, or the call failed. All three fall back to Phase
    -- 3a-2's plain similarity hint rather than blocking the review.
    relationship TEXT CHECK (
        relationship IN (
            'supersession', 'complementary', 'contradiction', 'independent'
        )
    ),
    -- The model's own reasoning sentence, written in the candidate's language
    -- (see lyvure.extraction.supersession) and shown to the moderator as the
    -- model's words rather than as Lyvure's conclusion.
    relationship_reasoning TEXT,
    -- The real fact a confirmation produced, NULL until then.
    confirmed_fact_id INTEGER REFERENCES facts(id),
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    resolved_by_id INTEGER,
    -- P7a: the source message's author; same meaning as facts.source_author_id.
    source_author_id INTEGER,
    author_looked_up INTEGER NOT NULL DEFAULT 0,
    UNIQUE (channel_id, message_id, content)
);

CREATE INDEX IF NOT EXISTS idx_pending_facts_guild_status
    ON pending_facts(guild_id, status, id);
-- Capture checks for an outstanding review and a recent decision at intake.
CREATE INDEX IF NOT EXISTS idx_pending_review_open
    ON pending_facts(guild_id, created_at) WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS idx_pending_review_action
    ON pending_facts(guild_id, resolved_at) WHERE resolved_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_pending_confirmed_category
    ON pending_facts(guild_id, confirmed_fact_id, id DESC, category) WHERE status = 'confirmed';

-- The distillation call's spend ledger: one row per paid call, per guild, per
-- UTC day. A deliberate structural twin of proactive_escalations above -- same
-- append-only shape, same stored UTC day key, same "written before the work it
-- authorizes, never refunded" rule -- so the two spend limits behave
-- identically and neither can be reasoned about in isolation from the other.
--
-- Two differences from proactive_escalations, both intentional:
--
--   * No cooldown column and no cooldown concept. The batch window already
--     bounds how often one channel can produce a call (at most one per
--     window), which is what a cooldown would have been for. Adding a second,
--     overlapping rate limit would mean two numbers that have to be kept
--     consistent with each other to mean anything.
--   * No UNIQUE (channel_id, message_id) idempotency key. There is no gateway
--     redelivery to absorb here: calls originate from Lyvure's own sweeper, not
--     from a Discord event. A crash between claiming a slot and finishing the
--     batch therefore spends the slot and re-does the work, which is the same
--     conservative direction proactive_escalations chose for the same reason:
--     for a spend limit, erring toward "already spent" is the only safe way to
--     err. Duplicate CANDIDATES from that retry are prevented by
--     pending_facts' own UNIQUE constraint instead.
CREATE TABLE IF NOT EXISTS extraction_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    message_count INTEGER NOT NULL,
    called_at TEXT NOT NULL,
    call_day TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_extraction_calls_guild_day
    ON extraction_calls(guild_id, call_day);

-- Phase 3a-3's spend ledger: one row per paid supersession-judgment call, per
-- guild, per UTC day. The third instance of the same shape as the two ledgers
-- above, and deliberately a third BUDGET rather than a share of extraction's:
-- two call sites drawing on one number would leave neither with a bound of its
-- own, and a burst of dedup-flagged candidates would eat the extraction budget
-- that produces them.
--
-- pending_fact_id, where extraction_calls carries message_count: this call
-- judges exactly one staged candidate, so the ledger can point at it, which
-- makes "what did this spend actually buy?" answerable by a join rather than by
-- correlating timestamps. The candidate is always staged before its slot is
-- claimed. Erasure detaches usage to preserve limits without the reference.
CREATE TABLE IF NOT EXISTS supersession_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    pending_fact_id INTEGER NOT NULL REFERENCES pending_facts(id),
    called_at TEXT NOT NULL,
    call_day TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_supersession_calls_guild_day
    ON supersession_calls(guild_id, call_day);

-- Multi-representation indexing, Part 1 (see lyvure.variants_service): extra,
-- differently-worded phrasings of an already-active fact's canonical sentence,
-- generated once per fact and never shown to a user -- the user always sees
-- the one distilled sentence CLAUDE.md's Fact component describes. This is
-- NOT a fifth knowledge-model component alongside fact/timestamp/status/link.
-- It is an internal indexing aid over `facts.content`, the same role
-- `facts.embedding` already plays, split into several rows instead of one
-- column only because there are several variants per fact rather than one.
-- CLAUDE.md's own words for embedding apply here unchanged: nothing about
-- what a variant says is new information -- every variant is required (by the
-- fidelity audit below) to mean exactly what the canonical fact already
-- means, never more and never less.
--
-- fact_id has no UNIQUE constraint of its own: one fact legitimately produces
-- several variant rows, unlike fact_links' one-row-per-pair shape.
--
-- WHY THIS TABLE HAS NO STATUS COLUMN OF ITS OWN, unlike facts and
-- pending_facts. A variant has no independent lifecycle -- it is retired
-- exactly when, and only when, the fact it paraphrases is, which is already
-- recorded once on that fact's own `status`. Duplicating that onto every
-- variant row would create N places a supersession could be applied
-- inconsistently instead of one. A plain join against `facts` where
-- `status = 'active'` is what Part 2's later similarity search is designed to
-- use, and it costs nothing extra: a superseded fact's variants simply stop
-- surfacing the moment the fact itself does, with no second write required at
-- supersession time. See lyvure.db.fact_variants.get_active_fact_variants for
-- that join in code.
CREATE TABLE IF NOT EXISTS fact_variants (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id INTEGER NOT NULL REFERENCES facts(id),
    -- The paraphrased sentence a generation model wrote and an independent,
    -- different-vendor audit model then confirmed preserves the canonical
    -- fact's meaning exactly (see lyvure.variants_service). A variant that
    -- failed that audit is discarded before it ever reaches this table --
    -- there is no "unaudited" or "rejected" row here, on the same "no grey
    -- areas" reasoning pending_facts documents for its own confirmation gate.
    content TEXT NOT NULL,
    embedding BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fact_variants_fact_id ON fact_variants(fact_id);

-- Part 1's spend ledger: one row per paid variant-generation EPISODE (one
-- fact's generation call plus its audit call, always spent together -- see
-- lyvure.variants_service), per guild, per UTC day. The fourth instance of the
-- same append-only, guarded-INSERT shape as extraction_calls and
-- supersession_calls above, for the same reason: every paid call site in this
-- project carries its own independent cost safety net, and a shared number
-- would leave none of them bounded on their own.
--
-- fact_id, mirroring supersession_calls' pending_fact_id: this episode always
-- concerns exactly one fact, so the ledger can point at it directly. A fact is
-- always already committed and active before its slot is claimed (see
-- lyvure.facts_service), so the reference is never dangling, and facts are never
-- deleted, so it stays resolvable for as long as the trail is worth having.
CREATE TABLE IF NOT EXISTS variant_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    fact_id INTEGER NOT NULL REFERENCES facts(id),
    called_at TEXT NOT NULL,
    call_day TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_variant_calls_guild_day
    ON variant_calls(guild_id, call_day);

-- /lyvure-ask's spend ledger: one row per paid answer (a synthesis call and the
-- grounding check that follows it, always spent together), per guild, per UTC
-- day. The sixth instance of the same append-only, guarded-INSERT shape as the
-- ledgers above, and until it existed /lyvure-ask was the one paid call site with
-- no daily bound at all -- only a 30-second per-user cooldown.
--
-- user_id, where the other ledgers carry what the call was ABOUT: this ledger
-- enforces two ceilings in one atomic step, the guild's and -- on the Free plan
-- -- each member's share of it (see lyvure.db.ask_state), so it has to be able to
-- count one member's rows. Nothing else about the member is stored; the row
-- records that a paid answer happened, never what was asked.
--
-- A question that matches no fact never writes a row: it gets the template
-- "no information" reply and no model call, so there is nothing to bound.
CREATE TABLE IF NOT EXISTS ask_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    call_day TEXT NOT NULL
);

-- One index for both counts the guarded INSERT runs: its (guild_id, call_day)
-- prefix serves the guild cap, and the full key serves the per-user cap.
CREATE INDEX IF NOT EXISTS idx_ask_calls_guild_day_user
    ON ask_calls(guild_id, call_day, user_id);

-- Phase 3e's periodic digest (CLAUDE.md's FOURTH trigger): where a guild's
-- digest is posted, how often, and whether it is on at all.
--
-- KEYED BY GUILD, unlike its two siblings proactive_channel_config and
-- extraction_channel_config, which are keyed by channel. That is a deliberate
-- difference rather than an inconsistency: those two answer "may Lyvure read /
-- speak in THIS channel", a property of each channel, and a guild legitimately
-- has many of them switched on at once. A digest is one summary of one guild's
-- whole knowledge model, so "which channel does it go to" is a property of the
-- GUILD with exactly one answer. Keying it by channel would make two digest
-- channels representable, and nothing downstream would know which of them is
-- meant.
--
-- Same opt-in invariant as both siblings, for the same reason: a guild with NO
-- row here is OFF, and is_digest_enabled-style reads return "off" for an
-- unconfigured guild rather than assuming a default. A bot that started posting
-- unprompted weekly summaries into a channel it picked for itself is precisely
-- the unwanted interruption CLAUDE.md's "deliberately conservative" instruction
-- rules out.
--
-- enabled_at is the BASELINE for the first digest, and it is why this column
-- exists at all rather than being derivable from updated_at: without it, a
-- guild's first digest would either have to cover all of history (which is the
-- onboarding trigger's job, not this one) or nothing. It is set when digests go
-- from off (or absent) to on, and deliberately NOT touched by a later change of
-- channel or interval while they stay on -- see set_digest_config for the
-- CASE expression that enforces that, and for why re-enabling after a pause
-- does reset it.
CREATE TABLE IF NOT EXISTS digest_config (
    guild_id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL,
    -- Seconds between digests, stored as the unit every other duration in this
    -- project uses. The slash command offers a fixed set of choices, so the
    -- values written here are always one of those; the reader validates anyway
    -- (see get_enabled_digest_configs), because a hand-edited 0 or negative
    -- value would otherwise mean "a digest every sweep, forever".
    interval_seconds INTEGER NOT NULL,
    digest_enabled INTEGER NOT NULL CHECK (digest_enabled IN (0, 1)),
    enabled_at TEXT NOT NULL,
    -- Who last changed it and when, for a moderator auditing why a digest is
    -- (or isn't) arriving. Not load-bearing; purely diagnostic, exactly as on
    -- the two channel-config tables above.
    updated_by_id INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

-- A guarded handoff consumes (covered_from, covered_until] across restarts.
-- posted + delivery_pending = 1 means delivery is uncertain. Only a definite
-- refusal becomes post_failed and releases the window. An empty evaluation
-- advances the cadence without contacting Discord.
CREATE TABLE IF NOT EXISTS digest_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    -- The half-open window (covered_from, covered_until] this run reported on.
    -- Fixed-width UTC ISO-8601 (see lyvure.db.connection.utc_iso), so SQL can
    -- compare them as text against facts.created_at and facts.superseded_at
    -- without parsing anything.
    covered_from TEXT NOT NULL,
    covered_until TEXT NOT NULL,
    -- What the window contained, recorded rather than recomputed: the facts
    -- behind these numbers keep changing after the digest is sent, so the only
    -- moment this is knowable is now.
    new_fact_count INTEGER NOT NULL,
    milestone_count INTEGER NOT NULL,
    updated_fact_count INTEGER NOT NULL,
    outcome TEXT NOT NULL CHECK (
        outcome IN ('posted', 'skipped_empty', 'post_failed')
    ),
    ran_at TEXT NOT NULL,
    delivery_pending INTEGER NOT NULL DEFAULT 0 CHECK (delivery_pending IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_digest_runs_guild_window
    ON digest_runs(guild_id, covered_until DESC);
CREATE INDEX IF NOT EXISTS idx_digest_runs_latest ON digest_runs(guild_id, id DESC);

-- Per-guild configuration for onboarding (CLAUDE.md's THIRD trigger): which
-- channel a new member's summary of the current knowledge model is posted
-- into, and whether it runs at all. Keyed by guild, not by channel, for
-- exactly the reason digest_config above is: "where does this server's
-- onboarding message go" is one question about one server with exactly one
-- answer, not a per-channel switch many channels could hold at once.
--
-- A guild with no row is OFF, the same opt-in invariant as every other
-- configuration table in this project.
CREATE TABLE IF NOT EXISTS onboarding_config (
    guild_id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL,
    onboarding_enabled INTEGER NOT NULL CHECK (onboarding_enabled IN (0, 1)),
    -- Who last changed it and when, purely diagnostic, exactly as on
    -- digest_config and both channel-config tables above.
    updated_by_id INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

-- Public automatic messages follow Discord until an admin selects an override.
CREATE TABLE IF NOT EXISTS guild_locale (
    guild_id INTEGER PRIMARY KEY,
    locale TEXT NOT NULL,
    updated_by_id INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

-- One anonymous counter per guild and UTC day. Member erasure or expiry
-- of an earlier welcome must not refund a delivery attempted today.
CREATE TABLE IF NOT EXISTS onboarding_daily (
    guild_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    attempts INTEGER NOT NULL CHECK (attempts > 0),
    updated_at TEXT NOT NULL,
    PRIMARY KEY (guild_id, day)
) WITHOUT ROWID;

-- One durable reservation per join. A new join of the same member
-- within 24 hours is coalesced even across midnight. An explicit private
-- copy uses the same row, daily cap and data removal paths. Historical
-- claims predate acknowledgement tracking and are never replayed.
CREATE TABLE IF NOT EXISTS onboarding_sends (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    joined_at TEXT NOT NULL,
    send_day TEXT NOT NULL,
    fact_count INTEGER NOT NULL,
    sent_at TEXT NOT NULL,
    delivery_state TEXT NOT NULL DEFAULT 'legacy' CHECK (
        delivery_state IN ('legacy', 'unconfirmed', 'sent', 'failed')
    ),
    dm_day TEXT,
    UNIQUE (guild_id, user_id, joined_at)
);

CREATE INDEX IF NOT EXISTS idx_onboarding_sends_guild_day
    ON onboarding_sends(guild_id, send_day);

-- Phase 3b's backfill: one row per backfill run over one channel's EXISTING
-- message history, carrying the restart-safe cursor that makes a run spanning
-- several days survive a container restart without re-reading or skipping
-- anything.
--
-- APPEND-ONLY, like every other bookkeeping table below the line at the top of
-- this file, and for the reason digest_runs gives: what a run covered, when,
-- and what it produced is a fact about that run rather than about the channel's
-- current configuration, and a finished run is evidence about whether backfill
-- earns its cost. A surrogate id plus the partial index below is what lets
-- several finished runs over one channel coexist while at most one is live.
--
-- THE PARTIAL UNIQUE INDEX IS THE CONCURRENCY GUARANTEE, not a convenience. Two
-- moderators running /lyvure-backfill start on the same channel at the same
-- moment race on it, and exactly one INSERT survives -- the same structural
-- "the database decides, not a prior read" stance try_claim_digest_run takes.
-- A plain check-then-insert would let both win and leave two runs advancing two
-- cursors over one channel, each paying for the other's messages.
--
-- WHY THERE IS NO QUEUE TABLE HERE, unlike live extraction's extraction_queue.
-- That table exists because a live batch WAITS -- five minutes of messages have
-- to be held somewhere durable while the window closes. Backfill never waits:
-- its input is already written down, in Discord, and (cursor_message_id,
-- until_message_id) is a complete description of what is left to do. Discord is
-- the durable store, so a crash mid-batch loses nothing but the work of
-- re-fetching one page.
--
-- THE THREE ID BOUNDS ARE SNOWFLAKES, compared as integers, and that is exact
-- rather than approximate: a Discord message ID embeds its creation timestamp,
-- so ordering by ID and ordering by time are the same ordering (verified
-- against discord.py: Message.created_at is derived FROM the id). Storing
-- cursor_message_at beside cursor_message_id is therefore redundant for
-- ordering and kept only so /lyvure-backfill status can show a moderator where a
-- run has got to without resolving a snowflake by hand.
CREATE TABLE IF NOT EXISTS backfill_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    -- 'running'   the worker may advance it
    -- 'paused'    a moderator stopped it; the cursor is kept and /lyvure-backfill
    --             start resumes exactly where it left off
    -- 'completed' the cursor reached until_message_id; there is nothing left
    -- 'cancelled' a moderator ended it for good; the cursor is kept as a record
    --             but never resumed
    -- 'failed'    the channel became unreadable (deleted, permission revoked).
    --             Distinct from 'cancelled' because nobody chose it, and it is
    --             the one terminal state a moderator can meaningfully act on.
    state TEXT NOT NULL CHECK (
        state IN ('running', 'paused', 'completed', 'cancelled', 'failed')
    ),
    -- THE UPPER BOUND, and the whole of the boundary against live extraction:
    -- the snowflake of the moment this run was started. A message with an id at
    -- or above this belongs to the live path (lyvure.extraction.pipeline), which
    -- was already watching this channel when the run began, and is never
    -- fetched here. See lyvure.backfill.worker for the two per-message checks
    -- that close the remaining overlap.
    until_message_id INTEGER NOT NULL,
    -- The optional `since:` lower bound as a snowflake, exclusive. NULL means
    -- the whole available history.
    after_message_id INTEGER,
    -- THE CURSOR: the newest message id this run has finished with -- scanned,
    -- filtered, and (if it survived) distilled and staged. NULL until the first
    -- page completes. Advanced only AFTER the work it covers is committed, so
    -- a crash re-does one page rather than skipping it.
    cursor_message_id INTEGER,
    cursor_message_at TEXT,
    -- Progress, for /lyvure-backfill status. Recorded rather than recomputed:
    -- "how many messages did this run look at" is unanswerable afterwards,
    -- since nothing else stores it.
    messages_scanned INTEGER NOT NULL DEFAULT 0,
    candidates_staged INTEGER NOT NULL DEFAULT 0,
    calls_spent INTEGER NOT NULL DEFAULT 0,
    requested_by_id INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_backfill_runs_active
    ON backfill_runs(channel_id) WHERE state IN ('running', 'paused');

CREATE INDEX IF NOT EXISTS idx_backfill_runs_guild
    ON backfill_runs(guild_id, id DESC);

-- Backfill's own spend ledger: one row per paid distillation call made on
-- behalf of a backfill run, per guild, per UTC day. The fifth instance of the
-- shape extraction_calls introduced, and a SEPARATE budget from it for the
-- reason the phase brief names: sharing EXTRACTION_DAILY_CAP would let one
-- moderator's backfill of a two-year channel consume the entire day's budget
-- for extracting the messages members are writing right now. A guild would
-- experience that as live extraction silently stopping, with nothing in the
-- logs to distinguish it from extraction being broken.
--
-- Carries run_id, where extraction_calls carries only a channel: this call
-- always belongs to exactly one run, so "what did this run actually spend"
-- is a join rather than a timestamp correlation -- the same choice, for the
-- same reason, supersession_calls made with pending_fact_id.
CREATE TABLE IF NOT EXISTS backfill_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    run_id INTEGER NOT NULL REFERENCES backfill_runs(id),
    message_count INTEGER NOT NULL,
    called_at TEXT NOT NULL,
    call_day TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_backfill_calls_guild_day
    ON backfill_calls(guild_id, call_day);

-- ---------------------------------------------------------------------------
-- Phase 4c: subscription state. Like everything else below the knowledge
-- model's divider, this is NOT part of the knowledge model -- a plan is a
-- fact about the business relationship with a guild, not about the guild.
-- ---------------------------------------------------------------------------

-- A server can have one live Checkout session. Repeating the same offer
-- reuses its attempt and expiry, including after a web process restart.
CREATE TABLE IF NOT EXISTS checkout_leases (
    attempt INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL UNIQUE,
    actor_user_id INTEGER NOT NULL,
    offer TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at INTEGER NOT NULL,
    warned INTEGER NOT NULL DEFAULT 0 CHECK (warned IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_checkout_leases_expiry ON checkout_leases(expires_at);

-- One row per Stripe subscription Lyvure has been told about.
--
-- WRITTEN BY EXACTLY ONE CODE PATH: lyvure.db.subscriptions.apply_subscription_
-- snapshot, reached only through the bot's internal billing API, which the web
-- backend calls with a subscription it has just fetched from Stripe. The web
-- backend never opens this file (see web/README.md): this process stays the
-- single writer of its own database, which is the property Phase 4b's audit
-- found this design depends on.
--
-- A SNAPSHOT, NOT AN EVENT LOG. Stripe delivers webhooks at least once and in
-- no guaranteed order, so a row is never built by applying an event's delta.
-- Every event instead triggers a fresh fetch of the subscription, and the row
-- is replaced by what Stripe says NOW. `version` is what keeps a slow, stale
-- fetch from overwriting a newer one: a write must name the version it read
-- before fetching (compare-and-swap), so writes land in fetch order however
-- the network delivers them.
--
-- Times from Stripe stay Unix seconds, exactly as Stripe sends them, rather
-- than being re-encoded as text: they are compared against each other and
-- against the clock, never displayed raw, and an integer cannot be mis-sorted
-- the way a timestamp string with a stray offset can.
--
-- No foreign key to anything guild-shaped, because no guild table exists --
-- the same reasoning web/README.md gives for why guild membership is asked of
-- Discord rather than inferred from rows.
CREATE TABLE IF NOT EXISTS guild_subscriptions (
    subscription_id TEXT PRIMARY KEY,
    guild_id INTEGER NOT NULL,
    customer_id TEXT NOT NULL,
    -- The Discord user who paid, from the metadata the web backend attached
    -- server-side at checkout. Nullable only because a subscription an
    -- operator creates by hand in Stripe need not carry it. Used to decide who
    -- may open Stripe's billing portal for this subscription -- another admin
    -- of the same guild must not see the payer's billing details.
    purchaser_user_id INTEGER,
    status TEXT NOT NULL CHECK (status IN (
        'active', 'trialing', 'past_due', 'unpaid', 'canceled',
        'incomplete', 'incomplete_expired', 'paused'
    )),
    cancel_at_period_end INTEGER NOT NULL CHECK (cancel_at_period_end IN (0, 1)),
    cancel_at INTEGER,
    -- Stripe's pause_collection: invoices are voided or held rather than
    -- charged while the subscription still reports `active`.
    collection_paused INTEGER NOT NULL CHECK (collection_paused IN (0, 1)),
    -- The subscription's latest invoice status. Needed because a delayed
    -- payment method (a bank debit) that fails AFTER a subscription became
    -- active leaves the subscription `active` and voids the invoice instead --
    -- the status column alone would read as paid.
    latest_invoice_status TEXT CHECK (latest_invoice_status IS NULL OR latest_invoice_status IN (
        'draft', 'open', 'paid', 'uncollectible', 'void'
    )),
    current_period_start INTEGER NOT NULL,
    current_period_end INTEGER NOT NULL,
    livemode INTEGER NOT NULL CHECK (livemode IN (0, 1)),
    version INTEGER NOT NULL CHECK (version >= 1),
    first_seen_at TEXT NOT NULL,
    confirmed_at TEXT NOT NULL,
    -- Whether every item is on the configured Pro price at a quantity of at
    -- least one, as the web backend (the only side that knows the price)
    -- checked it. 0 never grants: a plan switch or a hand-made subscription
    -- carrying Lyvure's metadata is not a Pro subscription.
    --
    -- This column and the next were added after the Phase 4c deploy, so a
    -- database that predates them gains them through
    -- lyvure.db.subscriptions.verify_subscriptions_schema, with these exact
    -- definitions and in this order.
    on_pro_price INTEGER NOT NULL DEFAULT 1 CHECK (on_pro_price IN (0, 1)),
    -- Unix seconds: the start of the oldest period still unpaid, carried from
    -- row to row by lyvure.billing.entitlement.next_unpaid_since and cleared
    -- only when a paid period is seen. The payment grace counts from here,
    -- not from the current period's start, which Stripe moves forward every
    -- cycle even while nothing is paid.
    past_due_since INTEGER,
    -- Stufe 6b: which paid plan the subscription's prices are, as the web
    -- backend (the only side that knows the prices) decided it. NULL on a row
    -- written before the column existed, or by a web backend older than
    -- Stufe 6b: such a row with on_pro_price = 1 is a Pro subscription, which
    -- is what every one of them was (lyvure.billing.entitlement.paid_tier).
    -- Added after the Stufe 6a deploy, so an older database gains it through
    -- lyvure.db.subscriptions.verify_subscriptions_schema, with this definition.
    plan_tier TEXT CHECK (plan_tier IS NULL OR plan_tier IN ('pro', 'pro_plus')),
    -- 7e. NULL means unverified, including pre-migration snapshots.
    managed_payments INTEGER CHECK (managed_payments IN (0, 1)),
    paid_period_start INTEGER,
    paid_through INTEGER,
    paid_invoice_id TEXT,
    confirmed_tier TEXT CHECK (confirmed_tier IN ('pro', 'pro_plus')),
    CHECK (current_period_end >= current_period_start)
);

CREATE INDEX IF NOT EXISTS idx_guild_subscriptions_guild ON guild_subscriptions(guild_id);

-- Every Stripe event ID whose snapshot has been applied, written in the SAME
-- transaction as the snapshot itself. That shared transaction is the whole
-- idempotency guarantee: an event is either applied and recorded, or neither,
-- so a redelivery can never find a half state -- and it is the reason the
-- record lives in the database that holds the state it protects, rather than
-- in the web backend's memory.
--
-- Kept rather than pruned: one short row per subscription event is a few
-- kilobytes a year per guild, and it is the audit trail for "why is this
-- guild on the plan it is on".
CREATE TABLE IF NOT EXISTS stripe_processed_events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    subscription_id TEXT NOT NULL,
    processed_at TEXT NOT NULL
);

-- ---------------------------------------------------------------------------
-- P7a: servers Lyvure has left, waiting for their data to be purged.
-- ---------------------------------------------------------------------------

-- One row per server Lyvure is no longer a member of while it still holds data
-- for it. Written when Discord reports the removal (on_guild_remove) or when
-- the start-up reconciliation finds a server with data that Lyvure is not in;
-- deleted when Lyvure returns within the period (nothing is lost) or by the
-- purge itself. purge_after = left_at + GUILD_PURGE_GRACE_DAYS, stored rather
-- than recomputed, so a later change of the setting never shortens a period
-- already announced to that server.
--
-- Not a knowledge-model table and not a record of anyone: a guild ID and two
-- timestamps.
CREATE TABLE IF NOT EXISTS guild_departures (
    guild_id INTEGER PRIMARY KEY,
    left_at TEXT NOT NULL,
    purge_after TEXT NOT NULL,
    CHECK (purge_after >= left_at)
);

-- ---------------------------------------------------------------------------
-- Stufe 6a: plans and quotas. Written only while PLAN_TIERS_ENABLED is on;
-- with it off these tables exist and stay empty.
-- ---------------------------------------------------------------------------

-- Reserve an answer before the last source check, confirm it on send
-- and remove it on a stand-down. Pending rows consume capacity but only
-- confirmed posts count in usage notifications. No Discord content.
CREATE TABLE IF NOT EXISTS proactive_posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    posted_at TEXT NOT NULL,
    post_day TEXT NOT NULL,
    pending INTEGER NOT NULL DEFAULT 0 CHECK (pending IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_proactive_posts_guild_day
    ON proactive_posts(guild_id, post_day);

-- One opt-in and one monotonically advancing monthly notification mark.
-- Retain the mark when switched off to avoid duplicates on reconfiguration.
CREATE TABLE IF NOT EXISTS plan_notices (
    guild_id INTEGER PRIMARY KEY,
    channel_id INTEGER,
    updated_at TEXT NOT NULL,
    month TEXT NOT NULL DEFAULT '',
    threshold INTEGER NOT NULL DEFAULT 0 CHECK (threshold IN (0, 80, 100))
);

-- One row per server that has ever had the 14-day trial (lyvure.db.guild_trials).
-- Never deleted, not even by purge_guild: it holds no personal data (a guild ID
-- and two timestamps), and deleting it would let a server earn a second trial
-- by having Lyvure removed and waiting out the purge period.
CREATE TABLE IF NOT EXISTS guild_trials (
    guild_id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL,
    ends_at TEXT NOT NULL,
    CHECK (ends_at > started_at)
);

-- How many import (backfill) batches a server has spent since plans were
-- switched on, over its whole life (lyvure.db.import_allowance). Free's import is
-- once per guild ID, so this count must outlive purge_guild for the same reason
-- as guild_trials; it holds a guild ID, a number and two timestamps.
CREATE TABLE IF NOT EXISTS guild_import_allowance (
    guild_id INTEGER PRIMARY KEY,
    batches_used INTEGER NOT NULL CHECK (batches_used >= 0),
    first_used_at TEXT NOT NULL,
    last_used_at TEXT NOT NULL
);

-- Stufe 6a: the held queue is bounded per guild, oldest first
-- (lyvure.db.extraction_queue.trim_held_queue).
CREATE INDEX IF NOT EXISTS idx_extraction_queue_guild_enqueued
    ON extraction_queue(guild_id, enqueued_at);

-- 6c: how many human messages proactive relief saw per guild, UTC day and
-- outcome BEFORE the gate, so "why does Lyvure never answer here?" can be read
-- from the database: whether messages arrive in channels nobody switched on,
-- in threads, or are stopped by the plan, and how many were classified at all.
-- Counts only -- no channel, message or member reference -- buffered in memory
-- and written at most once a minute (lyvure.proactive.intake). Not part of the
-- knowledge model; deleted with the guild's data and by retention.
CREATE TABLE IF NOT EXISTS proactive_intake (
    guild_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    reason TEXT NOT NULL CHECK (
        reason IN (
            'classified', 'channel_off', 'thread_not_followed',
            'plan_excludes', 'cost_brake', 'monthly_quota', 'check_failed'
        )
    ),
    count INTEGER NOT NULL CHECK (count >= 1),
    first_seen_at TEXT NOT NULL,
    PRIMARY KEY (guild_id, day, reason)
);

-- 6c: the cross-guild budget (lyvure.db.cross_guild_budget) counts each ledger's
-- rows for ONE day across ALL guilds, on every escalation, extraction batch
-- and /lyvure-ask answer. The (guild_id, day) indexes above cannot serve a query
-- without guild_id unless ANALYZE has run (which nothing runs), so SQLite
-- scanned every ledger in full: measured 25 ms per check after a year of 300
-- rows a day per ledger, growing without bound; 0.06 ms with these.
CREATE INDEX IF NOT EXISTS idx_proactive_escalations_day ON proactive_escalations(escalation_day);
CREATE INDEX IF NOT EXISTS idx_extraction_calls_day ON extraction_calls(call_day);
CREATE INDEX IF NOT EXISTS idx_supersession_calls_day ON supersession_calls(call_day);
CREATE INDEX IF NOT EXISTS idx_variant_calls_day ON variant_calls(call_day);
CREATE INDEX IF NOT EXISTS idx_backfill_calls_day ON backfill_calls(call_day);
CREATE INDEX IF NOT EXISTS idx_ask_calls_day ON ask_calls(call_day);

-- ---------------------------------------------------------------------------
-- Stufe 6h: knowledge care (lyvure.care, lyvure.db.care). NOT part of the
-- knowledge model: every row here is a derivation of facts' own text --
-- a suggestion to a moderator, the judge's verdict on a pair, a spend slot,
-- the state of the last scan -- and could be recomputed from the facts.
-- Nothing here holds knowledge the facts do not.
-- ---------------------------------------------------------------------------

-- One suggestion to the moderators about one fact (a date that has passed)
-- or one pair of facts (a replacement nobody recorded, a duplicate, two values
-- for one detail). `pair_digest` is a hash of the fact text(s) the suggestion
-- was made from: a decision (accepted, dismissed) is remembered for exactly
-- that text, so the same suggestion is never made twice -- unless a fact's
-- text changes. `reasoning` is the judge's one sentence (replace and conflict
-- only); it may quote the facts, so it goes with them on every deletion.
CREATE TABLE IF NOT EXISTS care_suggestions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('replace', 'conflict', 'duplicate', 'past')),
    older_fact_id INTEGER NOT NULL REFERENCES facts(id),
    newer_fact_id INTEGER REFERENCES facts(id),
    pair_digest TEXT NOT NULL,
    reasoning TEXT,
    source TEXT NOT NULL CHECK (source IN ('judge', 'candidate', 'code')),
    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'accepted', 'dismissed', 'obsolete')),
    resolution TEXT CHECK (resolution IN ('retire_older', 'retire_newer', 'keep')),
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    resolved_by_id INTEGER,
    CHECK ((kind = 'past') = (newer_fact_id IS NULL)),
    CHECK (newer_fact_id IS NULL OR older_fact_id < newer_fact_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_care_suggestions_identity
    ON care_suggestions(guild_id, kind, older_fact_id, COALESCE(newer_fact_id, 0), pair_digest);
CREATE INDEX IF NOT EXISTS idx_care_suggestions_status
    ON care_suggestions(guild_id, status);

-- What the supersession judge said about one pair of active facts, so a pair
-- is paid for once: re-judged only when either text changes (pair_digest).
CREATE TABLE IF NOT EXISTS care_pair_verdicts (
    guild_id INTEGER NOT NULL,
    older_fact_id INTEGER NOT NULL REFERENCES facts(id),
    newer_fact_id INTEGER NOT NULL REFERENCES facts(id),
    pair_digest TEXT NOT NULL,
    verdict TEXT NOT NULL
        CHECK (verdict IN ('supersession', 'complementary', 'contradiction', 'independent')),
    source TEXT NOT NULL CHECK (source IN ('judge', 'candidate')),
    judged_at TEXT NOT NULL,
    PRIMARY KEY (older_fact_id, newer_fact_id),
    CHECK (older_fact_id < newer_fact_id)
);

CREATE INDEX IF NOT EXISTS idx_care_pair_verdicts_guild ON care_pair_verdicts(guild_id);

-- The spend ledger of the scan's judge calls: one row per call, claimed before
-- it, never refunded. Its count is added to supersession_calls' for the plan's
-- daily supersession hints (one kind of call, one budget).
CREATE TABLE IF NOT EXISTS care_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    called_at TEXT NOT NULL,
    call_day TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_care_calls_guild_day ON care_calls(guild_id, call_day);
CREATE INDEX IF NOT EXISTS idx_care_calls_day ON care_calls(call_day);

-- How the last scan of a server ended, content-free: what it saw (a digest of
-- the active facts' IDs and texts, so an unchanged server is not rescanned
-- within a day) and why it stopped, so a moderator can be told.
CREATE TABLE IF NOT EXISTS care_scan_state (
    guild_id INTEGER PRIMARY KEY,
    facts_digest TEXT NOT NULL,
    scanned_day TEXT NOT NULL,
    scanned_at TEXT NOT NULL,
    max_fact_id INTEGER NOT NULL,
    outcome TEXT NOT NULL CHECK (
        outcome IN (
            'complete', 'cap_reached', 'budget_refused', 'judge_failed', 'no_model',
            'suggestion_limit', 'not_allowed'
        )
    ),
    failure_kind TEXT CHECK (
        failure_kind IN (
            'key_limit', 'key_invalid', 'transport', 'request', 'unusable_reply', 'timeout'
        )
    ),
    pairs_waiting INTEGER NOT NULL DEFAULT 0 CHECK (pairs_waiting >= 0)
);
-- An applied prefix of the separate privacy journal. No subject identifiers.
CREATE TABLE IF NOT EXISTS privacy_checkpoint (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    lineage TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK (sequence >= 0),
    fingerprint TEXT NOT NULL
);

-- A spent call survives the erasure of the FK target. Only time, kind and
-- guild are needed for the same UTC daily/monthly limits as the live rows.
CREATE TABLE IF NOT EXISTS detached_calls (
    guild_id INTEGER NOT NULL,
    purpose TEXT NOT NULL CHECK (purpose IN ('variant', 'supersession')),
    called_at TEXT NOT NULL,
    call_day TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_detached_day ON detached_calls(call_day, purpose, guild_id);
CREATE INDEX IF NOT EXISTS idx_detached_guild ON detached_calls(guild_id, purpose, call_day);

CREATE INDEX IF NOT EXISTS idx_supersession_candidate ON supersession_calls(pending_fact_id);
CREATE INDEX IF NOT EXISTS idx_variant_fact ON variant_calls(fact_id);
CREATE INDEX IF NOT EXISTS idx_onboarding_member ON onboarding_sends(user_id, guild_id);
CREATE INDEX IF NOT EXISTS idx_due_departures ON guild_departures(purge_after);
-- An erasure checks every child of a removed parent. Index both sides of
-- undirected relationships, including the side not leading a compound key.
CREATE INDEX IF NOT EXISTS idx_successor ON facts(superseded_by_id)
    WHERE superseded_by_id IS NOT NULL;
-- Also cover the reverse endpoint in ID order for bounded neighbour reads.
-- Older installations may still have the single-column index.
CREATE INDEX IF NOT EXISTS idx_links_reverse ON fact_links(fact_b_id, fact_a_id);
CREATE INDEX IF NOT EXISTS idx_pending_confirmed ON pending_facts(confirmed_fact_id)
    WHERE confirmed_fact_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_pending_similar ON pending_facts(similar_fact_id)
    WHERE similar_fact_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_backfill_run ON backfill_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_care_older ON care_suggestions(older_fact_id);
CREATE INDEX IF NOT EXISTS idx_care_newer ON care_suggestions(newer_fact_id)
    WHERE newer_fact_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_verdict_newer ON care_pair_verdicts(newer_fact_id);
-- UTC cleanup windows. Keep the two useful digest anchors on old servers.
CREATE INDEX IF NOT EXISTS idx_signals_created ON proactive_signals(created_at);
CREATE INDEX IF NOT EXISTS idx_escalations_time ON proactive_escalations(escalated_at);
CREATE INDEX IF NOT EXISTS idx_intake_day ON proactive_intake(day);
CREATE INDEX IF NOT EXISTS idx_posts_day ON proactive_posts(post_day);
CREATE INDEX IF NOT EXISTS idx_ask_link_time ON ask_calls(created_at) WHERE user_id!=0;
CREATE INDEX IF NOT EXISTS idx_onboarding_sent ON onboarding_sends(sent_at);
CREATE INDEX IF NOT EXISTS idx_digest_history ON digest_runs(ran_at);
CREATE INDEX IF NOT EXISTS idx_digest_advancing ON digest_runs(guild_id,covered_until DESC,id DESC)
    WHERE outcome IN ('posted','skipped_empty');
CREATE INDEX IF NOT EXISTS idx_backfill_closed ON backfill_runs(updated_at)
    WHERE state IN ('completed','cancelled','failed');
