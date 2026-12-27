# CLAUDE.md

Read [AGENTS.md](AGENTS.md) first for the repository-wide engineering and review rules.

This file is read automatically at the start of every session. It defines the non-negotiable principles for this project. Every implementation decision should be checked against it.

## Project Overview

Lyvure is a Discord bot with exactly one function: **it knows the server.**

"Knowing the server" does not mean archiving every message ever written — that's what RAG-over-chat tools already do. It means maintaining a small, continuously distilled knowledge model of what's actually true about the server right now, including the information that something used to be true and no longer is. This knowledge model has exactly four components, and nothing else belongs in it:

- **Fact** — one distilled sentence, not a duplicated copy of the raw message, plus a reference to its origin via Discord channel ID + message ID. Discord permalinks make this reference resolvable, so the original text never has to be stored twice.
- **Timestamp** — when the fact was created or last changed.
- **Status** — active or superseded, chained to its successor fact. Old facts are never deleted, only marked superseded, so the history of what used to be true stays intact. (The one exception is a deletion the law or Discord's terms require — see "Data Obligations (P7a)" below.)
- **Link** — thematically related facts, even ones spread across time and different channels, are pulled together into one synthesized answer with multiple source citations, instead of being returned as isolated fragments.

Everything Lyvure does is **one mechanism with four different triggers**, all operating on this same knowledge model — there is no fifth function, and no function that works any other way:

1. **Direct query** — someone asks Lyvure directly; it answers from the current knowledge state with source references.
2. **Proactive relief** — the same logic, triggered unprompted when Lyvure can answer a repeat question with high confidence. Deliberately conservative, to avoid unwanted interruptions.
3. **Onboarding** — a new member receives the current knowledge state as a summary instead of a static welcome message.
4. **Periodic digest** — what has changed since the last update, based on facts' timestamps.

If a proposed feature is not one of these four triggers acting on the four-part knowledge model above, it doesn't belong in Lyvure — see Explicit Non-Goals below.

Lyvure has **no moderation authority.** It never kicks, bans, deletes messages, or manages roles. It is advisory only. This is a deliberate boundary, not a missing feature — it keeps Lyvure cleanly separated from automod tooling.

## Explicit Non-Goals

Do not add, even if it seems like a natural extension:
- Automod / moderation actions of any kind
- Economy or leveling systems
- Music playback
- General-purpose chit-chat / generic chatbot behavior
- Any feature that doesn't derive directly from the knowledge model (fact, timestamp, status/supersession, link)

## Tech Stack

- `discord.py` — Discord API, bot framework, slash commands
- `aiosqlite` — async SQLite access (never block the event loop with sync `sqlite3` calls)
- `sqlcipher3` — SQLCipher binding for encryption at rest (P7a); imported only when `DATABASE_ENCRYPTION_KEY` is set
- `pydantic` — data models for Fact, Status, Link
- `fastembed` — local CPU embedding model for semantic similarity
- `numpy` — cosine similarity over embeddings
- `litellm` — provider-agnostic LLM API access (BYO-key principle, no single provider hardcoded)
- `asyncio` — periodic digest checks with durable SQLite handoffs
- `pytest`, `pytest-asyncio` — testing

The web interface (Phase 4b, `web/`) is a **separate service** with its own
stack, its own container and its own configuration. It imports nothing from
`src/lyvure` and opens no database — see `web/README.md` for why:

- `fastapi`, `uvicorn` — the OAuth2 and billing backend
- `httpx` — every outbound call it makes: Discord, Stripe's API, and the bot's
  internal billing API
- `stripe` — Stripe's official library, used for webhook signature
  verification only (Phase 4c); API calls go through `httpx`
- `Next.js` / `React` — the frontend shell

Phase 4c adds one thing to the bot's side: a small internal billing API
(`lyvure.billing.internal_api`, on `aiohttp`, already a dependency of
`discord.py`) through which the web backend hands the bot Stripe subscription
snapshots. The bot stays the only writer of its database; see `web/README.md`,
"Where subscription state lives, and why".

Discord and web setup use `lyvure.setup_flow` for decisions and
`lyvure.setup_store` for transactional changes. Keep the four feature
settings and optional server language in one reviewed revision.
`lyvure.setup_health` supplies both `/lyvure-health` and the web dashboard.
`lyvure.setup_api` provides overview, state and apply behind
`INTERNAL_SETUP_API_ENABLED`. Check Manage Server on both sides.
See `web/README.md`, “Setting a server up from the web”.

Stufe 5 adds reading a server's knowledge (facts, a fact's history and links,
open candidates, counts) and the third and last kind of write: confirming or
discarding a candidate, the same decision as `/lyvure-pending`. Six more routes
of the same internal API serve it (`lyvure.knowledge_api`, dark behind
`INTERNAL_KNOWLEDGE_API_ENABLED` for reads and `INTERNAL_REVIEW_API_ENABLED`
for decisions). The bot decides with `confirm_fact` / `discard_pending_fact`,
checks the acting user's permission itself (`lyvure.internal_access`, shared
with the setup routes), and sends no member ID and no original message text.
The web never supersedes, links, edits or deletes a fact, and never deletes or
exports data. See `web/README.md`, "A server's knowledge, review inbox and
data".

Its tests live in `web/backend/tests` and run in the repository's single
`pytest` invocation alongside the bot's.

## LLM Usage & Model Selection

Lyvure uses language models for fact extraction and verification, judging replacements, answer synthesis and independent answer checks. Digest and onboarding select and format stored facts locally.

Because access goes through `litellm` (with OpenRouter as the planned provider, giving access to hundreds of models across dozens of providers), **never hardcode one model as "the" model for the whole project.** For each distinct LLM-calling component, reason explicitly about what that specific task needs before picking a model, and note the reasoning briefly in a comment near the call site:

- **Reasoning depth** — judging a replacement requires comparing the meaning and scope of two facts. Select the effort for each measured task.
- **Structured output reliability** — does the task require strict, parseable JSON (fact extraction) or is free-form prose fine (synthesis)? Favor models with strong native structured-output/tool-use support for the former.
- **Latency** — direct-query synthesis happens while a user is waiting in Discord and should feel responsive; background fact-extraction from batched messages can tolerate more latency.
- **Cost at expected volume** — automatic extraction (Phase 3a) can run on every incoming message across every connected server; on-demand synthesis runs only per query. A per-call cost difference that's irrelevant at synthesis volume can matter a great deal at extraction volume.
- **Multilingual robustness** — servers may converse in any of the locales Lyvure supports (see Internationalization); the model doing extraction and synthesis needs to actually be capable in those languages, not just in English.

Each task's model choice is its own config value (e.g. `EXTRACTION_MODEL`, `SYNTHESIS_MODEL`), never hardcoded, so it can be tuned or swapped per deployment without touching code — the same "new provider → zero code changes" principle from Scalability & Extensibility, applied per task instead of globally.

## Proactive Relief: Visibly Active by Design

Phase 2b-3 recalibrated `PROACTIVE_QUESTION_THRESHOLD`, `PROACTIVE_SIMILARITY_THRESHOLD`, `PROACTIVE_CONFIDENCE_GAP`, and `PROACTIVE_DAILY_CAP` well past their original Phase 2a conservative defaults (see `src/lyvure/config.py` for the per-field evidence, drawn from the 580-message synthetic-corpus simulation in `reports/phase-2b-2.txt`). This section records the product decision behind those numbers, so a future session reading the config cold understands *why* the thresholds look loose rather than assuming they drifted or were left un-tuned.

**Phase 2b-4 then retired `PROACTIVE_CONFIDENCE_GAP` entirely** — see "Competing facts go to the model, not to a threshold" below. Everything in this section still holds; one of its four numbers simply no longer exists.

**The decision.** Lyvure is deliberately tuned to be visibly, actively helpful for standard, easy-to-moderate informational questions — the kind a fact lookup is squarely built to answer — so that server members and moderators can see it doing real, noticeable work, rather than sitting almost entirely silent. Phase 2b-2's evidence showed the bottleneck was never answer quality (Stage 3 scored 12/12 on the hardest calibration cases in the model bake-off, and zero adversarial cases fooled it even with the earlier gate stages bypassed) — it was Stage 1 and Stage 2 holding back genuine, answerable traffic before a model ever saw it. Loosening those stages means more messages now reach paid synthesis, and Timur has explicitly accepted the resulting cost increase. Two things make that an acceptable trade rather than an open-ended one: `PROACTIVE_DAILY_CAP` bounds the worst case in hard dollar terms per guild per month, and the realistic near-term server count is a handful of test and community servers, not a large multi-guild deployment. Revisit this trade — the cap value, and possibly the thresholds themselves — before any large-scale rollout; the math changes at real scale even though it doesn't yet. Lyvure still defers to humans for individual, complex questions a fact lookup was never meant to answer; the recalibration widens what counts as "easy enough to answer on its own," it does not remove the judgment call documented below.

**Partial answers may post; false or contradictory ones never do.** The bar for Trigger 2 was never "give an unambiguous answer or say nothing" — it is "never state something false or outdated." A fact that only partially covers a question is still genuinely useful, the same way a human's partial answer would be, so the shared synthesis prompt (`lyvure.synthesis`) instructs the model to post partial coverage honestly — naming what is documented and what is not — rather than staying silent or silently glossing over the gap. A numeric confidence-gap threshold was deliberately not used to gate this: the full corpus shows median confidence gaps are nearly identical across answered, partial, and contradictory cases, so a gap threshold cannot tell them apart and would silence roughly half of all three indiscriminately.

### The model is paid for judgment, never for knowledge

This is the principle that makes the paragraph above safe rather than reckless, and it is worth stating on its own: **synthesis exists so an LLM can weigh multiple retrieved facts against each other, notice when two of them genuinely conflict, and phrase a natural answer — reasoning capability plain similarity scores cannot provide. That reasoning is what Lyvure pays for. It is never permission for the model to add anything from its own trained knowledge as content.**

This is enforced structurally, not just by prompt instruction — the synthesis call's context contains only the facts retrieved from this project's own database, nothing else, so there is no channel through which the model's general knowledge could enter an answer even if it tried. The prompt-level half of this is the contradiction check: the synthesis prompt explicitly asks the model to check whether the facts it would cite genuinely conflict on the same specific detail, and to set `answers_question: false` rather than guess which one is current when they do. That is the correctness backstop for stale or contradictory facts — a job for the model's judgment, deliberately not chased with a numeric proxy (see `PROACTIVE_CONFIDENCE_GAP`'s comment in `config.py` for why a threshold can't do this).

**The structural fix.** The knowledge model has had a `status: active/superseded` field with successor chaining since Phase 1b, and the mod-facing `/lyvure-supersede` command that finally makes it usable landed after Phase 2b-3. Where a moderator has actually run it, the superseded fact drops out of retrieval and the question of "which of these two currently holds" does not arise. Where nobody has run it yet, an old fact and its replacement still both sit in the database as active, and Lyvure still has no structural way to tell them apart — only the per-call inference described above, which is approximate by nature. So the command narrows this gap rather than closing it: the model's contradiction check remains the backstop for every pair a human has not yet resolved by hand.

### Competing facts go to the model, not to a threshold

Phase 2b-4 removed `PROACTIVE_CONFIDENCE_GAP` as a gate. It required the best-matching fact to beat the runner-up by a margin before Lyvure would escalate, on the theory that a near-tie meant "one of these is probably stale." The theory does not survive measurement, and the reason generalizes past this one threshold:

**A near-tie between two facts is exactly as likely to mean they are complementary as to mean one is stale, and the geometry is identical in both cases.** Two facts about the same topic score close together because they are about the same topic — which is what "one replaced the other" and "both are true and belong in one answer" have in common. Phase 2b-2's corpus showed it (median gaps of 0.075 / 0.069 / 0.075 across answered, partial and contradictory categories — indistinguishable), and Lyvure's first live day showed the other half: two genuinely complementary maintenance facts were refused escalation three times at gaps of 0.047, 0.012 and 0.014, while `/lyvure-ask` — which never had such a gate — combined that same pair correctly in two languages, citing both.

The consequence for design, beyond this one field: **when a decision requires distinguishing two situations that produce the same number, no threshold on that number can make it. Move the decision to where the meaning is legible, or don't make it at all.** Here that means Stage 3, which is asked directly whether the facts it would cite genuinely conflict on the same specific detail. This is the same principle as "the model is paid for judgment, never for knowledge," applied one stage earlier: judgment is also what decides *whether these facts belong together*, not just how to phrase them.

Two things make this safe rather than merely louder:

- **Every qualifying fact reaches the model, bounded.** All facts clearing `PROACTIVE_SIMILARITY_THRESHOLD` go into one synthesis call, capped at `SYNTHESIS_FACT_LIMIT` (5). Sending only the winner of a complementary pair produces a worse answer, not a safer one — and sending only one of a contradictory pair is what would let Lyvure state a side confidently. The model can only notice a conflict it can see.
- **Nothing about the spend limits changed.** `PROACTIVE_DAILY_CAP` and `PROACTIVE_COOLDOWN_SECONDS` are untouched, and because the cap counts *escalations* rather than answers, removing an earlier gate cannot raise the ceiling — it only makes the cap more often the thing that binds. The measured cost delta of the wider fact context is about $0.03 per guild per month, well inside the envelope already accepted above.

One correction this also forced: through Phase 2b-3 the responder selected facts using `SIMILARITY_THRESHOLD` (0.40, the direct-query bar) while the gate escalated on `PROACTIVE_SIMILARITY_THRESHOLD` (0.30). A message whose best fact fell between the two was granted a budget slot and then found nothing to answer from — 45 of 580 corpus cases, and 111 once the gap stopped blocking. Trigger 2 now uses one bar end to end.

## How `/lyvure-ask` Finds Facts: Its Words as Well as Its Meaning

The direct-query trigger scores every active fact two ways and hands a fact to synthesis when **either** says it fits (`lyvure.retrieval.hybrid`):

- **Embedding similarity** from `score_active_facts` reaches `SIMILARITY_THRESHOLD` (0.40).
- **Lexical coverage** (`lyvure.retrieval.lexical`) at or above `ASK_LEXICAL_COVERAGE_THRESHOLD` (0.5), provided similarity still reaches `ASK_LEXICAL_SIMILARITY_FLOOR` (0.05). Coverage is the IDF-weighted share of the question's content words a fact contains, words compared by character n-grams (bigrams for spaceless scripts), so inflection, compounds and single typos in words of seven or more letters match without a stemmer per language.

Two independent question clauses share one embedding and one lexical index. Each fact uses its better coverage of the two. A single compound subject stays together. The semantic snapshot provides all scores. Only the final selections need copies. Qualifying facts are ranked by similarity + `ASK_LEXICAL_RANKING_WEIGHT` (0.5) × coverage, the first `SYNTHESIS_FACT_LIMIT` (5) are kept, and link expansion runs as before. When nothing qualifies, up to three facts with coverage ≥ 0.25 are listed verbatim as "possibly related" — no model, no ledger slot.

**Why.** The embedding model scores a bare keyword, an inflected form or a compound near its noise floor (about 0.20 against *any* fact), so "Mentoriate" never reached two facts about a "Mentoriat". On the quality diagnosis' 77 hand-written questions over a real guild's facts, hybrid retrieval found the facts for 73 instead of 47, with the same 6 of 24 unrelated questions selecting anything and precision 0.90 instead of 0.83; on an invented guild of 2,000 facts, 197 of 200 instead of 140 (`scripts/evaluate_ask_retrieval.py`; the private numbers are in the gitignored P2 report). The model is still paid only for judgment over facts it is handed — the words decide which facts it sees, never what it says.

**Invariants.**
- Proactive relief and extraction dedup are **not** hybrid: they call `find_similar_facts` / `score_facts` (the vectorized form of `best_similarity`, proven equal by `tests/test_similarity_equivalence.py`) with their own calibrated thresholds, and `tests/test_structural_boundaries.py` keeps every module except `lyvure.commands.ask` and `lyvure.main` from importing `lyvure.retrieval` -- and `lyvure.care.pairs`, which borrows only its tokenizer (`tokenize`, `is_spaceless_script`) to compare fact texts with each other, never its scoring.
- Word matching never makes `/lyvure-ask` fail: if it cannot run (stopword files missing, a scorer bug), the selection is exactly the previous similarity-only one and one WARNING is logged. Setting `ASK_LEXICAL_SIMILARITY_FLOOR` to `SIMILARITY_THRESHOLD` and `ASK_LEXICAL_RANKING_WEIGHT=0` reproduces that selection deliberately (asserted by a test).
- Indexing, scoring and ranking run in worker threads. A vector snapshot reuses its digest of the exact (fact ID, content) pairs. A new snapshot checks the digest again, including after a hand edit in the database. The lexical cache holds at most 64 MiB and 256 guilds.

**Data files.** One stopword list per supported locale in `src/lyvure/retrieval/stopword_lists/<locale>.txt`, applied as their union to every guild (a guild's facts may be in any language). IDF is the main protection against common words; the lists only catch question words that appear in no fact. Each file's header names the words left out because they are content words in another language ("son", "car", "ten", ...) and the collisions kept on purpose.

## The v2 Answer Format: Code Renders, Every Statement Is Checked

P4 added a second answer format for the two answering triggers, selected per
trigger and **dark by default** (`ANSWER_FORMAT`, `PROACTIVE_ANSWER_FORMAT`,
both `legacy`, see DEPLOYMENT.md, "The v2 answer format"). The legacy
modules (`lyvure.synthesis`, `lyvure.grounding`) keep their own contract and
import nothing from v2. Both formats share direct-query retrieval.

**The contract** (`lyvure.answer_contract`). The model fills nine fields in a fixed
order — `request_reading`, `fact_notes`, `relations` (`complementary`,
`same_detail_conflict`, `unclear_if_same`), `not_covered_topics`, `tone`,
`lead`, `points` (each citing its own facts), `used_fact_numbers` (every fact
mentioned, both sides of a conflict included), `answers_question` — under a
strict schema; anything outside it is the same safe path as an unparsable
reply. A same-detail conflict, or citing nothing, overrules `answers_question`
to false (one-directional). The model sees no channel names and no recording
dates: the card shows both, so the model has nothing to write "since August"
or a channel name from.

**v2 calendar evidence** (`lyvure.answer_dates`). Use the UTC timestamp of the
interaction or message for the question and the original source time for a
relative fact. Give the same resolved calendar to synthesis and verification.
Keep raw questions out of the checker. A time without a weekday still needs
support for the requested day. Filter the evidence before an ask reservation
and recheck each displayed statement. Preserve both sides of real conflicts.
Never apply the care scan's retirement grace to an answer.

**Language and gaps.** Use the question language when unambiguous. Fall
back to the caller or server locale for ambiguous requests. Check every
displayed claim for language as well as support. Gap labels must be short
and anchored in the question. Use the translated generic notice otherwise.
A conflict or uncertainty note follows the relation kind. Never translate
a stored fact during extraction or invent a missing topic.

**Every displayed statement is checked against the facts it rests on**
(`lyvure.answer_check`): the lead against every cited fact, each point against
only its own. Issues come from a closed list; any issue or any "unsupported"
refuses the whole answer, and every failure mode fails closed. The check never
sees the templates, and `v2` refuses to start without a checker model — the
legacy "no checker configured, send anyway" does not carry over. The checker
must be a different vendor from the v2 synthesis model, as with the legacy check.

**Proactive relief in v2 stays silent on caveats**: it posts only when the
answer answers the question, cites a fact and has neither a conflict nor an
"unclear if same" pair (`ContractAnswer.answers_unprompted`).

**Measured model choices and the flip** are in the P4 report
(`reports/p4-answer-quality-2026-10-04.md`, private). The flip of `/lyvure-ask`
is an operator step after the checker's acceptance and after the operator has
judged the look with `/lyvure-operator-preview`; `PROACTIVE_ANSWER_FORMAT` needs
its own calibration task first.

## The Background Functions and the Card Looks (P5)

P5 gave fact extraction, the supersession judge and proactive relief their own
route settings (`EXTRACTION_*`, `SUPERSESSION_*`, `PROACTIVE_*`), bounded every
background call (`*_MAX_OUTPUT_TOKENS`; a cut-off reply takes the existing
failure path), and added two dark mechanisms, both measured in the private P5
report (`reports/p5-background-functions-2026-10-04.md`):

- **The extraction verification** (`lyvure.extraction.verifier`,
  `EXTRACTION_VERIFY_MODEL`, unset = off): a second call classifies every
  candidate against its own batch from a closed list (source kind, issues,
  verdict); code keeps only an assertion with no issue. It only removes, never
  rewrites, and an unusable reply is a failed distillation. A verification
  CALL that fails (timeout, outage, refused key) holds the batch -- queued, or
  the backfill cursor unmoved -- and retries it with a doubling pause, a
  bounded number of times (`lyvure.extraction.verify_retry`,
  `EXTRACTION_VERIFY_MAX_ATTEMPTS`), then gives it up with an ERROR line. The
  verifier must not be the extraction model (no fallback). Since P5c a failed
  EXTRACTION call is held the same way, within the same attempts, and only a
  failure outside the request (`lyvure.llm_failures`) is ever retried.
- **The proactive variant of the answer contract**: the model first names what
  the message is (`message_kind`). Only a sincere request may be posted.
  Both v2 paths use `lyvure.answer_dates.AnswerTime`. Resolve the question
  in UTC at receipt and relative evidence at its own source. Filter before
  synthesis and check the rendered statements against the same dates.
  Preserve the independent verification and final active-source read.

**The digest, onboarding, `/lyvure-plan` and the command confirmations have card
looks** (`lyvure.cards`, `lyvure.card_delivery`), each behind its own switch
(`DIGEST_LOOK`, `ONBOARDING_LOOK`, `PLAN_LOOK`, `NOTICE_LOOK`, default
`classic`). Both layouts honor the same size, source and privacy rules.
They render existing structured data only. **Digest and onboarding make no
LLM call and import no model-calling
module** (asserted by `tests/test_answer_format_boundaries.py`).

**Stufe 6d** gave the legacy answers the same card (`ANSWER_LOOK`,
`PROACTIVE_LOOK`, default `classic`): the same answer text, arranged -- sources
as "`1` #channel · date" lines and up to three link buttons to the source
messages. Every card look draws only symbols from `lyvure.glyphs` (no colour
emoji) and passes every member-written text through `lyvure.display_safety`
exactly once. The design rules are in `docs/DESIGN.md`, "Stufe 6d".

## Data Obligations (P7a): Deletion Is the One Exception

See [Privacy and recovery](DEPLOYMENT.md#privacy-and-recovery-6o-6m) for
the active storage protections and separate Gate 3 switches.

**Deletion lives in one module.** `lyvure.db.deletion` is the only code that
deletes knowledge-model rows (a structural test enforces it). Its rules: a
member's data (`forget_member`: facts and candidates from their messages,
queued messages, their ID on counters and in moderator columns, welcome
records; the member chooses "delete the facts" (default) or "keep them
without the link"), a whole server (`purge_guild`, billing rows never), one
fact (`forget_fact`, its replacement chain repaired: a predecessor points at
the next surviving fact, or stays retired with no successor -- a deleted
replacement never brings an outdated fact back), and retention by age. Each
rule updates the main store in one transaction. Explicit dry runs roll back.
Age-based retention reports use counts over the same predicates. Respect the
request cutoff so only rows that existed then -- for message-derived rows, from
messages written by then -- are touched.

**Restore with the latest deletion ledger.** Record each explicit removal,
departure purge and automatic-use choice in `DELETION_LEDGER_PATH` first.
It retains identifiers, scope, timestamps and receipts for replay. Age-based
retention is evaluated separately. Bind the main checkpoint to an ordered
prefix and finish outstanding effects before serving. Never replace both
files with historical copies. See [the security boundaries](docs/SECURITY.md).

**Leaving a server** marks it (`guild_departures`); after
`GUILD_PURGE_GRACE_DAYS` (30) the purge job deletes its data -- only in
`DATA_PURGE_MODE=delete`, only while the gateway is ready, and only if Discord
confirms Lyvure is still not in that server. Returning within the period clears
the mark. **Nothing is ever deleted because of a plan change** (the purge job
is deliberately not given the plan gate).

**Encryption at rest** is SQLCipher on the database and the ledger, keyed by
`DATABASE_ENCRYPTION_KEY` (64 hex). With a key, a plaintext, wrongly keyed or
missing file is refused at start -- never replaced by an empty database. It
protects the files and their copies, not a logged-in attacker (the key is in
`.env`).

**Logs hold no content and no member IDs.** Model-failure lines go through
`lyvure.log_safety.content_free_reason`; `discord`, `LiteLLM` and `aiosqlite`
never log below INFO. A structural test sweeps every logger call.

**Members are told.** `/lyvure-privacy` (summary, policy link, contact, the
member’s counts, pause/resume and optional delete button), "Privacy: /lyvure-privacy" under answers, a line in
the welcome message, a one-time notice in a channel when capture is switched
on there, and "🤖 AI-generated" on both answer types (the card looks show it
as plain "AI-generated", Stufe 6d) -- each behind a switch, the cards byte for
byte unchanged while it is off.

## Plans and Quotas (Stufe 6a)

`PLAN_TIERS_ENABLED` (default `false`, effective only with
`BILLING_MODE=enforced`) turns the one Pro plan into three: Free, Pro and Pro
Plus. Off, every message, behaviour and row is byte for byte what it was.

**Every number is a setting.** The plan table (monthly AI answers, daily and
per-member answers, capture channels, capture batches, supersession hints,
imports, the trial's length, the cost-brake references) lives in
`PLAN_FREE_*` / `PLAN_PRO_*` / `PLAN_PRO_PLUS_*` and friends, bounded and
validated at start, and is turned into one frozen `PlanLimits` per plan
(`lyvure.plans.limits`). Logic asks the gate (`limits_for`, `allows`), never a
constant. **Pro Plus sells no better model, only bigger limits**: it has the
same capabilities and the same model routes as Pro.

**Monthly accounting.** A direct question counts at its paid slot claim.
A proactive reply reserves capacity at handoff. Confirm the reservation on
delivery and release it on known failure. An uncertain handoff stays counted
through reset. Both claims are ordered by the bot writer. Verification,
the free fact list, digest and onboarding use no additional answer slots.
Daily and member limits apply to direct questions. Proactive calls have
their own daily ledger, including paid retries.

**What the attack phase secured** (tests `tests/test_plans_*.py`): no
concurrent request passes the month, the day or a member's share, on one
connection or several; month and day turn at 00:00 UTC, naive times are
refused and a clock turned back gives nothing back; a failing plan decision
or slot claim means the Free limits or the free fact list, never Pro; the
trial starts once per server ID, only with an empty knowledge base, survives
leaving, re-inviting and a purge, and a doubled join starts one; held
extraction batches are bounded (`PLAN_HELD_QUEUE_DAYS` of the plan's fair
use, nothing older) and every deletion path reaches them; questions and
proactive messages are cut to `PLAN_MESSAGE_PROMPT_CHARS` without ever
splitting a character.

## Plans in Stripe and the web (6b and 7e)

The web sells Pro and Pro Plus, monthly or yearly, in Stripe test mode, and
lets the payer upgrade (immediate, prorated) or downgrade (at the period end,
through a subscription schedule). Four rules hold it together:

- **The browser never names a price.** It sends a plan and an interval from a
  fixed list; the web backend maps them to a configured price
  (`LYVURE_WEB_STRIPE_PRICES`, founder prices only inside their window) and
  refuses everything else before Stripe is called. Amounts are read from
  Stripe, never written in the repository.
- **The plan comes from the server.** A subscription's plan is decided from
  the prices Stripe says its items are on (`SubscriptionSnapshot.plan`); a
  mix, an unknown price or a quantity of 0 is no plan and grants nothing.
- **The bot stays the only writer.** The web sends snapshots through the
  internal API with the billing model and invoice evidence. Only a verified
  service period can start or extend access. Check every change twice with
  a fresh Manage Server check
  in the web, then the bot's own (`/internal/v1/guilds/billing/authorize`);
  only the payer named in Stripe's metadata may change a subscription.
- **One checkout at a time.** The bot's `checkout_leases` row binds the
  payer, offer and hosted expiry. Retry with the same attempt. An abandoned
  session stops blocking at that expiry. A payment still in recovery can
  outlive paid access. Resolve it before selling a second subscription.
  See DEPLOYMENT.md, "Two payers for one server".

## Knowledge Care (Stufe 6h): Suggest, Never Decide

Two active facts that describe one event differently (cancelled and moved,
the successor never recorded as one) made proactive relief stay silent and
`/lyvure-ask` hedge. Knowledge care keeps the active facts consistent with each
other. It is a **maintenance aid of the knowledge model, not a fifth trigger**:
it answers nobody, and its only output is a suggestion in `/lyvure-pending`.

**What it finds** (`lyvure.care`, one scan per server after a fact becomes
active and once per UTC day): pairs where the newer fact replaces the older
one or contradicts it on the same detail (the supersession judge, its prompt
unchanged, now also on two facts that are both active); the same sentence
stored twice with an introduction (code, `lyvure.care.pairs.is_duplicate`); and
one-off events whose date is over (code, `lyvure.care.dates`, nine languages,
relative words read against the message's own time). Complementary facts,
different events and values with a named period are left alone; the judge
is measured on them.

**Invariants.**
- The scan never changes a fact. A fact is retired only by a moderator's
  press (`lyvure.db.care.accept_suggestion`, one transaction that refuses when
  either fact changed since), and Undo restores exactly what it retired.
  `lyvure.db.deletion` stays the only module that deletes knowledge-model rows;
  it also removes the care rows of a deleted fact, member or server.
- Nothing new is stored about a fact: a past date is read from the fact's
  text at every scan, and the care tables (`care_suggestions`,
  `care_pair_verdicts`, `care_calls`, `care_scan_state`) are bookkeeping
  derived from the four components. A durable expiry field was deliberately
  not added (an operator decision, see Open Items).
- Paid calls come out of the guild's daily supersession budget (shared with
  extraction), at most `CARE_DAILY_JUDGEMENTS`, through the cross-guild
  budget as their own ledger; a pair of fact texts is judged once, ever, and
  a decided suggestion is never shown again for the same texts.
- Every stop of a scan has a cause a moderator can read (`ScanOutcome`); a
  failed call stops the scan and retries within the hour, never silently.
- The digest only counts stored open suggestions (`DIGEST_CARE_LINE`); digest
  and onboarding still make no model call. The web reads, confirms and
  discards candidates as before and does nothing with care suggestions.

Measurements and the acceptance (`scripts/knowledge_care_acceptance.py`,
`scripts/knowledge_care_judge.py`) are in the private report
`reports/p6h-knowledge-care-<date>.md`.

## Core Principles

### Performance
- The bot is async end-to-end. Never run blocking I/O or CPU-bound work (embedding inference, synchronous DB calls, slow HTTP requests) directly inside an `async def` handler — offload with `asyncio.to_thread` or use async-native libraries throughout.
- Batch operations wherever more than one item is processed at once (e.g. backfill), rather than looping one-by-one against the database or an LLM API.
- Design the knowledge model for the data volume it actually has (a few MB per server). Do not introduce infrastructure — vector databases, message queues, etc. — sized for a scale problem Lyvure doesn't have.

### Clean Code (this project is open source)
- Descriptive names over explanatory comments; comments explain **why**, not what the code already says.
- Type hints everywhere — function signatures, pydantic models.
- Single-responsibility functions and modules.
- No hardcoded strings, magic numbers, or user-facing text inside business logic (see Internationalization).
- Every public function and class gets a docstring.

#### Docstring and typing conventions

One style everywhere, so a reader moving between modules never has to re-learn
how this codebase states a contract:

- **NumPy-style docstrings.** A one-line summary in the imperative or
  declarative present ("Return the ...", "Report whether ..."), then, where
  they apply, `Parameters`, `Returns`, `Raises`, `Yields`, `Attributes`, and
  `Notes` — in that order, each underlined to the heading's own length.
- **Sections state the contract; `Notes` carries the reasoning.** What a
  function guarantees — the return value's shape, which inputs are refused,
  what is atomic, what is idempotent, what never raises — belongs in the typed
  sections. The *why* behind a decision, a rejected alternative, a calibration
  reason or a security rationale goes under `Notes`, and is never repeated in
  the section above it.
- **Module docstrings** state the module's purpose, the invariants it
  maintains, and what it may and may not import.
- **A test's name is its documentation.** Test functions and test classes carry
  a docstring only when the name cannot carry the point; test *helpers* are
  named well enough to need none.
- **Complete annotations**, including on module-level constants. `Final`,
  `ClassVar`, `Literal`, `Protocol` and `TypedDict` are used wherever they make
  a contract explicit rather than merely satisfy a checker.

`ruff` (lint and format) and `mypy` enforce what is mechanically checkable;
both are configured in `pyproject.toml` and installed from
`requirements-dev.txt`, never in the runtime image.

### Scalability & Extensibility
Code should be structured so none of the following ever require touching core logic:
- A new language → add one locale file (plus, for `/lyvure-ask`'s word matching, one stopword list in `src/lyvure/retrieval/stopword_lists/`; a test names any supported locale that lacks one).
- A new LLM provider → zero code changes (that's what `litellm` is for).
- A new fact-extraction rule → an isolated, independently testable unit.

### Internationalization (i18n)
- Development, code comments, commit messages, and the support server all operate in **English**.
- End users interact with Lyvure in their own language. Supported locales at launch:

  | Flag | Language | Code |
  |---|---|---|
  | 🇺🇸 | English (default) | `en-US` |
  | 🇪🇸 | Español | `es-ES` |
  | 🇧🇷 | Português (Brasil) | `pt-BR` |
  | 🇩🇪 | Deutsch | `de` |
  | 🇫🇷 | Français | `fr` |
  | 🇹🇷 | Türkçe | `tr` |
  | 🇵🇱 | Polski | `pl` |
  | 🇯🇵 | 日本語 | `ja` |
  | 🇰🇷 | 한국어 | `ko` |

- Architecture: a translation-key system, never hardcoded strings. Each locale is a JSON file (`locales/en-US.json`, `locales/de.json`, ...) mapping keys to translated strings. A single `t(key, locale, **kwargs)` function resolves the string, with **`en-US` as a mandatory fallback** — a missing translation key must never crash the bot or show a blank message.
- This also lowers the bar for community contributions: adding a language becomes "copy `en-US.json`, translate the values, open a PR" — no code changes, no gettext tooling required.
- Use Discord's native locale support (`interaction.locale`, and `name_localizations` / `description_localizations` on slash commands) as the default signal for a user's language, with room for a per-server or per-user override later.

## The Non-Negotiable Principle: No Grey Areas, No Bugs Found Later

The single most important rule on this project, learned the hard way on a previous bot: **implementing something "safely" and then later discovering a grey area — or worse, a critical bug — is the failure mode to design against, not to accept as normal.**

Therefore, for every implementation, without exception:
- **Slower and correct beats fast and fragile.** If a feature can be built quickly but leaves an edge case unexamined, it is not done yet.
- Before any implementation is considered complete, **put yourself in the role of a hacker and actively try to misuse and break what you just built.** Not a light review — a genuine attempt at destruction, the way someone hostile to this project would approach it. Feed it malformed input, empty input, oversized input, concurrent/simultaneous calls, unicode edge cases (this matters given multi-language support), unexpected API failures and timeouts, and race conditions.
- This adversarial pass is not optional polish — it is part of the definition of "done," the same way a passing test suite is. Write the adversarial test cases alongside the happy-path tests, not as an afterthought.
- **Only once every bug this adversarial pass turns up has actually been fixed** — not logged, not deferred, fixed — is the implementation done.
- The trade-off is explicit and accepted: **production is slower this way, but more effective.** A feature that took longer because it survived a genuine attempt to break it is worth more than one that shipped fast and left a grey area for someone to find later.

## Quality Standard

Every change to how Lyvure answers, extracts or stays silent is accepted against
the seven rules in `docs/QUALITY_STANDARD.md`: the admin's-day acceptance
scripts before and after, no silent failure, nothing false or outdated (the
attack set no worse), measured rather than guessed, Free with the same quality
as Pro, the surroundings done too, and an attack pass before one PR.

## Testing

- Every non-trivial feature ships with `pytest` / `pytest-asyncio` tests: the happy path **and** the adversarial cases above.
- Test fact-extraction and matching logic as pure functions/units, independent of Discord — a live Discord connection should never be required to verify this logic is correct.

## Open Items (deferred, tracked here so they are not lost)

- **Hybrid retrieval is `/lyvure-ask`'s alone (P2).** `find_similar_facts` and
  `best_similarity` remain the only retrieval of proactive relief and of
  extraction dedup, deliberately: both are calibrated against embedding
  similarity alone (`PROACTIVE_SIMILARITY_THRESHOLD` 0.20,
  `EXTRACTION_DEDUP_SIMILARITY_THRESHOLD` 0.53), and word matching would loosen
  them without a recalibration. Bringing words to either is a project of its
  own. Also open from P2: two facts about one recurring event at different
  times (the Mentoriat pair) now both reach synthesis, and the LEGACY prompt
  may call them contradictory — the v2 contract's `unclear_if_same` handles
  them (P4), but only once `ANSWER_FORMAT=v2` is switched on; and a question
  typed entirely in capitals scores barely above the 0.05 floor on the
  embedding (0.054–0.059 measured), so the floor is close to rejecting it.

- **Open from P4.** (1) Resolved in P5: every background call is bounded.
  (2) The proactive path's v2 switch needed its own calibration (done in P5,
  see the private P5 report): the bake-off measured that the incumbent proactive model answers manipulation
  attempts it should ignore (the numeric gates and the check remain the real
  defence), and that other models make far fewer wrong posts. (3) Resolved in P5 (dark): the
  digest, onboarding, `/lyvure-plan` and command confirmations have card looks. (4) Per-plan models (P5) hook into `resolve_model`;
  only the settings for one v2 model and one checker exist. (5) A pinned
  OpenRouter provider can slow down sharply under parallel load (measured for
  DeepSeek on DeepInfra); pin two providers if that model is chosen. (6) Only
  the two v2 calls have route settings (`ANSWER_V2_*`, `ANSWER_V2_CHECK_*`),
  and the answer route goes with `ANSWER_V2_MODEL` alone (issue #11). Every
  other call — proactive relief in either format, extraction, supersession —
  goes through OpenRouter's default routing, so switching one of them to an
  open-weights model needs route settings of its own first, or it may land on
  any of that model's providers. P5 added those route settings
  (`EXTRACTION_*`, `SUPERSESSION_*`, `PROACTIVE_*`).

- **Open from P5.** (1) Resolved in P5c: the supersession prompt has an
  exception for changes limited in time (see below). (2) A same-detail conflict
  on an unasked detail still sets `answers_question` false for the whole answer
  (P4 contract rule), which costs some proactive hits. Since Stufe 6g the
  proactive contract's prompt leaves a conflict about an unasked detail out of
  `relations` and reads values with a named period (a summer place) as
  complementary. Direct questions still show both sides of a conflict.
  (3) Native review of changed
  text remains open across all nine languages. (4) An LLM-written digest summary
  is a proposal only (P5 report). (5) Resolved in P5c: a failed extraction CALL
  is held and retried like a failed verification call.

- **What P5c established (private report `reports/p5c-cleanup-<date>.md`).**
  (a) The supersession prompt's one change is the paragraph "THE EXCEPTION TO
  RULES 1 AND 2" between Rule 2 and Rule 3; a test pins that removing it gives
  P5's prompt byte for byte. With it, Haiku stops proposing temporary changes as
  replacements but escalates a few genuine status changes as contradictions;
  Gemini 3.8 Flash made no wrong replacement at all; both DeepSeek variants
  repeatedly read a different event ("the raid" / "the dungeon run") as the same
  -- the error this judge exists to prevent. (b) **litellm's `timeout` is a
  limit per read, not on the call**: OpenRouter keeps a slow non-streaming
  request alive, so a 30-second timeout never bounded a slow answer. A deadline
  that must hold needs `asyncio.wait_for` (as both answer checks and, when
  `PROACTIVE_REQUEST_TIMEOUT_SECONDS` is set, proactive relief's answer call
  have). `/lyvure-ask`'s answer call has one too
  (`ASK_REQUEST_TIMEOUT_SECONDS`, always on). (c) Call
  failures are classified in one place, `lyvure.llm_failures` (status code plus
  OpenRouter's anchored key-limit phrase, never the exception class): only a
  failure outside the request is retried; a refused key raises a rate-limited
  operator alarm. (d) Proactive relief keeps the grace period's watch until the
  post: a different member writing, or the question edited or deleted, after
  the grace period means no post.

- **Open from P7a (all dark until Gate 3).** (1) The legal texts (privacy
  policy, terms, Impressum, Art. 13/14 information) are not written; the
  privacy summary's texts and its link/contact are placeholders from settings
  and locale files. (2) Questions for the tax advisor: how long the billing rows
  (`guild_subscriptions`, `stripe_processed_events`) must stay -- they are kept
  by every rule. (3) Treat diagnostic tags and journal references as
  personal data. Member erasure removes tags and anonymizes legacy links. (4) Resolved:
  the code is AGPL-3.0-only (`LICENSE`); name, logo and images are excluded. (5) Discord
  verification and the Message Content application are due only when Lyvure
  approaches 100 servers / 10,000 users (P6). (6) No native-speaker review of
  the updated privacy texts across all nine languages. (7) Stufe 6a: `guild_trials` and
  `guild_import_allowance` hold only a server ID and timestamps and are kept by
  every deletion rule, including `purge_guild`, so a trial or the one-time
  import cannot be had again by removing and re-inviting Lyvure (abuse
  protection). The legal texts must name them, their purpose and that they
  are not deleted.

- **Plan limits (6i).** Held batches retain references for up to
  `PLAN_HELD_QUEUE_DAYS` days. Keep message text in the bounded live window
  only. After restart or eviction, verify the original source before use.
  Reserve the combined monthly allowance inside the ask claim or before
  proactive handoff. Release known non-deliveries. The checkout and notice
  tables belong to the bot and participate in guild deletion. Match
  setup controls to the plan's capabilities and capture limit.
  Keep projected daily USD ceilings separate from estimated monthly EUR.
  Multiply one full-use reference by `PLAN_COST_BRAKE_FACTOR` exactly once.

- **Open from Stufe 6g (proactive relief answers more often).** (1) An
  escalation that ends without a post holds its channel for
  `PROACTIVE_SILENT_COOLDOWN_SECONDS` (60) instead of the whole cooldown; the
  daily cap still counts it. (2) A cut-off or transport-failed answer call is
  retried once (`PROACTIVE_ANSWER_RETRIES`), so one escalation can cost two
  answer calls; the extra call is counted in the cross-guild budget and the
  plan cost brakes (`extra_answer_calls`), the cap itself still counts
  escalations. (3) The grace period is still cancelled by ANY message from a
  different member, also chatter that does not answer the question; only
  cancelling on a real answer would post far more often in a busy channel, at
  the cost of occasional duplicates -- an operator decision, not made here.
  (4) Fact selection for proactive relief stays the top `SYNTHESIS_FACT_LIMIT`
  (5) by embedding: eight facts measured worse (more conflicts, more cut-off
  replies), so a needed fact ranked sixth is still missed.

- **Open from Stufe 6h (knowledge care).** (1) No durable expiry date on a
  fact: past dates are re-read from the text; a stored field would be a fifth
  component -- Timur's decision. (2) No automatic supersession: every
  retirement is a moderator's press. (3) The web does nothing with care
  suggestions; confirming them there would be the web's first supersede --
  Timur's decision. (4) With plans on, the judge is bound by the plan's
  supersession hints (Free 2, Pro 3, Pro Plus 8 per day, shared with
  extraction), so an existing server's backlog of about 1.5 candidate pairs
  per fact takes months to judge; new facts are judged first. (5) A duplicate
  that is reworded rather than prefixed is left to the judge, which may call
  it complementary. (6) No native-speaker review of the eight non-German care
  texts. (7) `care_calls`, like `supersession_calls`, has no retention rule;
  it holds no member data.

- **Cross-guild shared budget — RESOLVED in Phase 4a-2.** The note that used to
  stand here said the five per-guild daily caps bound one guild's worst case
  but nothing bounded the SUM across every guild sharing one operator-funded
  key. Phase 4a-2 closed that gap for the flat-subscription model Timur chose
  (Option A in `reports/phase-4a-multitenancy-audit.txt` Section 4, not
  metered billing): `lyvure.db.cross_guild_budget` sums each of the five
  ledgers' calls across ALL guilds for the current UTC day, converts the total
  to a rough estimate using the same worst-case per-call costs each cap's own
  comment in `config.py` already documents, and compares it against one
  operator-wide `CROSS_GUILD_DAILY_BUDGET_USD`. `CROSS_GUILD_BUDGET_MODE`
  (default `warn`) logs a crossed budget without refusing anything; `hard`
  refuses new calls at all five call sites until the next UTC day.
  `/lyvure-operator-budget` (bot-owner-only, gated on `OPERATOR_DISCORD_USER_ID`)
  shows the live numbers. See `reports/phase-4a-2.txt` for the verification
  run. Still explicitly deferred, and not touched by this phase: the
  cent-accurate cost/token metering Option B would need, and the payment
  integration itself.

- **`/lyvure-ask` outside every ledger — RESOLVED (P1, cost bounds).** Until
  then the direct-query trigger had no daily bound, no output ceiling and no
  bound on fact or question length; only a 30-second per-user cooldown.
  `lyvure.db.ask_state` is now the sixth ledger (same guarded INSERT, claimed
  just before synthesis and only for a question with at least one matching
  fact, never refunded), enforcing a per-guild cap by plan
  (`ASK_DAILY_CAP_FREE` 10, `ASK_DAILY_CAP_PRO` 25; the plan gate's answer at
  call time, so disabled billing and complimentary guilds are Pro) and a
  per-member share on Free (`ASK_USER_DAILY_CAP_FREE` 5) in one step. A capped
  question gets a free, ephemeral answer — a note plus up to three retrieved
  facts with source links and dates — with no model call. It is counted in
  the cross-guild budget ($0.004 per row; `hard` mode routes to the same free
  answer). Shared with proactive relief: `ASK_SYNTHESIS_MAX_OUTPUT_TOKENS`
  (700) and `GROUNDING_MAX_OUTPUT_TOKENS` (300), a response cut off at either
  treated as unparsable, facts cut to 1,000 characters in the synthesis prompt
  (prompts otherwise byte-identical), and one INFO usage line per call with
  real token counts and no content. Still open: the ephemeral free answer
  relies on deleting the public "thinking" message first (Discord makes the
  first followup after a public defer public); a welcome-week quota, an
  answer cache and a separate Free budget were deliberately left out.

- **The web container holds the bot token (Phase 4b).** Deciding which guilds
  Lyvure actually runs on is a question Lyvure's own database cannot answer —
  every `guild_id` in it is a side effect of activity, so a freshly invited
  guild has no rows and a guild Lyvure was removed from keeps its rows forever.
  Phase 4b therefore asks Discord instead of the database, which means the web
  container is configured with `LYVURE_WEB_DISCORD_BOT_TOKEN`. That token is full
  bot authority; Discord has no narrower "list my guilds" credential. Bounded
  by: one read-only call site, no published host port, no database, no volume.
  NOT bounded: an attacker holding that token can use it against Discord
  directly. Revisit if this ever runs somewhere less controlled than one VPS;
  the alternative (a membership table the bot writes and the web service reads
  read-only) is written up with its own trade-offs in `web/README.md`.

- **Web sessions are in memory only (Phase 4b) — deliberately kept for the
  public deployment.** A backend restart logs everyone out, and the store's
  size ceiling can evict the oldest live session under load. Accepted because
  no Discord token is ever written to disk and no new table exists, and
  because a restart is harmless to billing: no webhook and no reconciliation
  depends on a session (Phase 4c audit, E4). `lyvure_web.sessions` keeps both
  stores behind small interfaces so durable sessions can be added when a
  feature (4d at the latest) needs them.

- **Request-rate limiting and the client address — RESOLVED in the web
  deployment.** The stock host Caddy has no rate-limit module, so the backend
  limits per client itself (`lyvure_web.rate_limit`: auth, billing actions, the
  Stripe webhook — counting failed verifications only — and a global ceiling;
  every limit a `LYVURE_WEB_RATE_LIMIT_*` setting). The client address is read
  from `X-Forwarded-For` only when the peer is the frontend container's pinned
  address, rightmost entry first (`lyvure_web.client_address`); uvicorn's own
  proxy-header handling is off. The chain was measured, not assumed: Caddy
  replaces any client-sent `X-Forwarded-For` and passes `Forwarded`/`X-Real-IP`
  through (never read); Next.js forwards it unchanged. See `web/README.md`,
  "Behind a reverse proxy".

- **The web deployment targets the host's existing Caddy.**
  `web/deploy/Caddyfile.lyvure` defines the `lyvure.app` site and a separate
  `lyvure.com` redirect. See DEPLOYMENT.md for cutover and rollback.
  The following operational decisions remain open.
  `X-Robots-Tag: noindex` until the site is announced; page and static-file
  requests served by Next.js are not rate-limited; another Stripe account can
  point its endpoint at this URL, and its failed deliveries count against the
  webhook limit of the Stripe address they arrive from — the only way a
  genuine delivery can be refused, and then only delayed (Stripe retries for
  three days, reconciliation runs every six hours); Caddy's admin API on
  `localhost:2019` (its default, predating Lyvure) lets any local user
  reconfigure it.

- **Stage 7.** The operator completed Discord setup (7a). Keep app cutover,
  command sync, real payments and removal of `noindex` separate. 7e.1–7e.4
  cover the Stripe contract, implementation, portal and offline checks.
  7e.5 covers the targeted 6p follow-up and billing parity. Run heavy suites
  separately (see docs/REHEARSAL.md). The real sandbox run (7e.6) requires
  merge, Stripe confirmation and operator approval. See DEPLOYMENT.md.
- **Billing defaults to disabled.** Each new Checkout requires Managed
  Payments on `2026-08-26.dahlia`. Methods are dynamic. Keep
  `LYVURE_WEB_STRIPE_MANAGED_PAYMENTS_COUNTRY_BLOCK=off` until Stripe
  Support confirms native country enforcement for the account. Select
  `test` or `live` only for that mode. Live keys still require
  `LYVURE_WEB_STRIPE_ALLOW_LIVE_MODE=true`. No local Radar rule.
- **Payment evidence.** Verify the paid service invoice and zero balance
  against the subscription, mode, customer, item, price and period.
  An initial payment has no grace. Renewals use the stored paid end and
  oldest missed payment. Never grant a pending upgrade or retry it with
  different payment behavior. Standard agreements remain distinguishable.

- **Test plan changes locally** with `python scripts/billing_acceptance.py`.
  A portal visit requires both current Manage Server rights and payment
  ownership. Provide a support route for payers who lose their role.

- **Whoever holds `INTERNAL_API_SECRET` decides plans (Phase 4c).** The bot's
  internal billing API trusts the web backend's snapshots; it cannot re-verify
  them against Stripe because it deliberately holds no Stripe credential. The
  secret lives only in the bot's and the web backend's environment. The API
  publishes no host port, but the host itself can still reach the container's
  IPs, so the secret, not the network, is the control. The web container
  now holds, besides the bot token, the Stripe key and this secret.
  **Since Stufe 4 it also decides, within the four setup settings, what is
  changed on whose behalf.** Every setup request names the acting user, and
  the bot checks that user's membership and Manage Server / Administrator
  permission in the server itself, freshly, before it reads or writes -- so
  the secret alone cannot change a server for someone without the right. What
  it cannot rule out: a holder of the secret can name a real admin's Discord
  ID (Discord IDs are public) and change that server's setup as that admin.
  The bot has no way to verify that the admin is actually present; only the
  web backend saw the login. Bounded by: four settings only, the same
  per-channel checks and Pro rule as the wizard, a log line per change, and
  the switch (`INTERNAL_SETUP_API_ENABLED`) to close it.
  **Since Stufe 5 it can also read a server's knowledge and decide its
  candidates** the same way: by naming a real admin's Discord ID, a holder of
  the secret can read that server's facts, candidates and counts and confirm
  or discard its candidates as that admin. Bounded by: the bot's fresh
  permission check on every request, fixed limits on every query (pages of 50,
  bounded history and links, search of 100 characters), no member IDs and no
  original message texts in any answer, confirm and discard as the only
  writes (no supersede, link, edit or delete), a log line per decision, and
  the two switches (`INTERNAL_KNOWLEDGE_API_ENABLED`,
  `INTERNAL_REVIEW_API_ENABLED`) to close it.

- **Customer portal.** Require `LYVURE_WEB_STRIPE_PORTAL_CONFIGURATION_ID`.
  Verify the active configuration in the right mode before every session.
  Block billing address, plan and quantity editing. Require payment method
  updates and period-end cancellation. Treat missing or uncovered country
  signals as warnings only. Link may omit customer updates. Review changes
  before renewal and check proposed address changes before applying them.

# GitHub-Workflow
- Arbeite bei GitHub-Aufgaben eigenständig über gh-CLI/GitHub-MCP-Tools, wie ein Senior Developer.
- Branch → Fix → Hacker-Phase auf die neue Änderung → PR mit "Fixes #<nummer>" → Merge nur wenn Hacker-Phase bestanden. Branch-Naming: fix/<issue-nummer>-<kurzer-slug>.
- Läuft live auf dem VPS mit echten Nutzern (analog zu Epiphyte) — sicherheitsrelevante Funde mit echtem Exploit-Potenzial NICHT als öffentliches Issue, stattdessen gesondert im Bericht melden.
- Automatisierte Tests sind die einzige Abnahme, keine manuelle Testung.
