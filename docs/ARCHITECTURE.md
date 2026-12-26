# Architecture

This page describes how Lyvure is put together. The rules behind it (one
mechanism with four triggers, the four-part knowledge model, no moderation
authority) are in [CLAUDE.md](../CLAUDE.md); the deployment is in
[DEPLOYMENT.md](../DEPLOYMENT.md).

## Components

```mermaid
flowchart LR
    subgraph Discord
        G[Gateway events]
        I[Slash commands]
    end
    subgraph Bot["Bot process (src/lyvure)"]
        C[LyvureClient<br/>lyvure.main]
        CMD[lyvure.commands]
        BG[Background tasks]
        DB[(SQLite / SQLCipher<br/>data/lyvure.db)]
        L[(Deletion ledger<br/>data/deletion-ledger.db)]
        E[fastembed model<br/>in process]
        API[Internal billing API<br/>aiohttp]
    end
    LLM[OpenRouter via litellm]
    subgraph Web["Web service (web/)"]
        FE[Next.js frontend]
        BE[FastAPI backend]
    end
    S[Stripe]

    G --> C
    I --> CMD
    C --> DB
    CMD --> DB
    BG --> DB
    C --> E
    C --> LLM
    BG --> LLM
    C --> L
    FE -->|/api/*| BE
    BE -->|OAuth2, guild lists| Discord
    BE <-->|checkout, portal, webhooks| S
    BE -->|subscription snapshots| API
    API --> DB
```

| Component | Where | What it does |
|---|---|---|
| `LyvureClient` | `lyvure.main` | The discord.py client. Before it registers and syncs the commands, `setup_hook` opens the database and the deletion ledger, re-applies the ledger, builds the plan gate from the stored subscriptions, loads the embedding model, and starts the background tasks and (with a secret) the internal API. Event handlers: `on_message`, `on_message_edit`, `on_raw_message_edit`, `on_message_delete`, `on_raw_message_delete`, `on_raw_bulk_message_delete`, `on_member_join`, `on_ready`, `on_guild_join`, `on_guild_remove`. |
| Commands | `lyvure.commands` | One module per command or group; every module exposes one `register_*` function. |
| Setup | `lyvure.setup_flow`, `lyvure.setup_store`, `lyvure.setup_health`, `lyvure.commands.setup`, `lyvure.setup_api` | Shared decisions, transactional saves and diagnostics for Discord and web |
| Background tasks | created in `setup_hook` with `asyncio.create_task` | The extraction and care sweepers, digest scheduler, backfill worker and purge sweeper run until shutdown. With `DATA_DELETION_ENABLED`, a separate legacy author lookup can finish normally and resume unfinished work on a later startup. |
| Knowledge care | `lyvure.care` (`dates`, `pairs`, `scan`, `wake`), `lyvure.db.care`, `lyvure.commands.care_review`, `lyvure.commands.fact_lookup` | Finds active facts that replace, contradict or repeat each other, and one-off events that are over, and stores them as suggestions for `/lyvure-pending` (Stufe 6h). Dates and duplicates are code; only the supersession judge is a model call. Nothing changes until a moderator presses a button. |
| Knowledge model | `lyvure.db.repository`, `lyvure.db.models`, `schema.sql` | Facts, supersession and links. |
| Ledgers | `lyvure.db.*_state`, `lyvure.db.care`, `lyvure.db.cross_guild_budget` | One durable daily cap per paid call type (proactive, extraction, supersession, variants, backfill, `/lyvure-ask`, knowledge care) and the cross-guild budget over all seven. Knowledge care shares the guild's daily supersession budget with extraction. |
| Retrieval | `lyvure.embeddings`, `lyvure.retrieval`, `lyvure.links_service` | Similarity search (all triggers) and hybrid word matching (`/lyvure-ask` only). |
| Answering | `lyvure.synthesis`, `lyvure.grounding` (legacy); `lyvure.answer_contract`, `lyvure.answer_check`, `lyvure.answer_card` (v2) | The model call that writes an answer and the second model that checks it. |
| Rendering | `lyvure.rendering`, `lyvure.theme`, `lyvure.cards`, `lyvure.card_delivery`, `lyvure.display_safety`, `lyvure.glyphs` | Every fact line, embed and card. Since Stufe 6d every member-written text in a new look passes `lyvure.display_safety` exactly once (no markup, mention or clickable address survives), and every symbol Lyvure draws is on `lyvure.glyphs`' list of characters no client turns into a colour emoji. |
| i18n | `lyvure.i18n`, `src/lyvure/i18n/locales/*.json` | `t(key, locale, **kwargs)` with `en-US` as fallback; nine locales. |
| Service lifecycle | `lyvure.main.serve`, `lyvure.readiness`, `lyvure.operations` | Readiness, recurring worker and disk checks, deduplicated incidents and shutdown. |
| Recovery | `lyvure.db.maintenance`, `lyvure.db.recovery`, `lyvure.db.bootstrap` | Private online snapshots, integrity checks, initialization and offline restore with replay. |
| Billing (bot side) | `lyvure.billing` | Entitlement rules, the plan gate and the internal API. |
| Data obligations | `lyvure.privacy`, `lyvure.db.deletion`, `lyvure.db.encryption` | Deletion rules, the ledger, the purge job, export, encryption at rest. |
| Web backend | `web/backend/lyvure_web` | Discord OAuth2, the dashboard API, Stripe checkout/portal/webhook and reconciliation. Opens no database. |
| Web frontend | `web/frontend` | One Next.js page; rewrites `/api/*` to the backend. |

## Data model

The database is one SQLite file (`DATABASE_PATH`), optionally encrypted with
SQLCipher. The schema is `src/lyvure/db/schema.sql` plus the additive P7a
migration in `lyvure.db.privacy_schema`.

```mermaid
erDiagram
    facts ||--o| facts : "superseded_by_id"
    facts ||--o{ fact_links : "fact_a_id / fact_b_id"
    facts ||--o{ fact_variants : "fact_id"
    facts {
        int id PK
        int guild_id
        int channel_id
        int message_id
        text content
        blob embedding
        text status "active | superseded"
        int superseded_by_id FK
        text created_at
        text superseded_at
        int source_author_id
    }
    fact_links {
        int fact_a_id PK
        int fact_b_id PK
        text created_at
    }
```

Only `facts` and `fact_links` are the knowledge model. A link is undirected and
stored once per pair (`CHECK (fact_a_id < fact_b_id)`); a link to a superseded
fact is followed forward to its current successor at read time. The other
tables are bookkeeping:

| Tables | Purpose |
|---|---|
| `fact_variants` | Audited paraphrases of a fact, used only to score it. |
| `pending_facts`, `extraction_queue` | Distilled candidates and queued references. Raw queued text lives in `temp.volatile_sources` during the live window. |
| `proactive_channel_config`, `extraction_channel_config`, `digest_config`, `onboarding_config` | Per-channel and per-guild switches set by moderators. |
| `proactive_escalations`, `extraction_calls`, `supersession_calls`, `variant_calls`, `ask_calls`, `backfill_calls`, `care_calls` | The daily-cap ledgers. |
| `care_suggestions`, `care_pair_verdicts`, `care_scan_state` | Knowledge care: open and decided suggestions (a decided one is never shown again for the same texts), the judge's verdict per pair of fact texts (never paid for twice), and how each server's last scan ended. Derived from facts; none of it is a fifth part of the knowledge model. |
| `proactive_signals` | Content-free delivery outcomes, retry causes and reasons behind `/lyvure-debug-signals`. |
| `proactive_posts` | Pending and confirmed handoffs in the shared monthly allowance. |
| `guild_locale`, `plan_notices` | Server language, optional private notice destination and monthly threshold. |
| `checkout_leases` | One expiring reservation per guild across web workers and restarts. |
| `digest_runs` | Consumed windows, pending handoffs and known refusals. |
| `onboarding_sends`, `onboarding_daily` | Join receipts, optional copy reservations and separate per-server UTC attempt totals without member identifiers. |
| `backfill_runs` | Progress through channel history. |
| `guild_subscriptions`, `stripe_processed_events` | Stripe subscription snapshots and applied events. Never deleted by any rule. |
| `guild_departures` | Servers Lyvure has left, for the purge job. |
| `privacy_checkpoint` | Last applied prefix of the separate deletion ledger. |
| `detached_calls` | Paid slots with no remaining candidate or variant source. |

Keep `DELETION_LEDGER_PATH` current across main database recovery. The bot
writes an intent first, commits the main change, checks WAL truncation, then
records completion and advances the main prefix. Each step can be repeated.
A restore starts from its older prefix. The gate runs before event handlers
or internal API reads. The two files have separate transactions.

`db.source_guard` also applies withdrawal cutoffs to later capture and
imports. Reopening capture permits new messages only. The first legacy
author lookup applies earlier requests. For these late attributions the
journal binds only the affected server and message references to the request,
so a backup taken before the lookup cannot undo it. Sources attributed at
creation need no additional references. An unknown author still requires
review. On erasure the bot releases cached lexical and
vector indexes, volatile queue entries and summary selections. Current
delivery and export paths recheck evidence or reject a changed snapshot.

Erasure stages ID sets in memory with `INSERT … SELECT`. The driver
performs the dependent changes in one request. Before commit the bot
identifies detached jobs. It cancels them after commit and holds the
operation lock through WAL truncation. A failed checkpoint leaves the
request pending. Report-only retention uses counts in a read transaction.

During one gateway dispatch, both listeners can use the same source
decision only for the exact connection, server, message, author and
journal revision. Withdrawal and dispatch exit clear it. A changed
revision requires a fresh read. Capture and signal admission share a
writer lock with deletion. A single worker request checks capacity and
commits each append. Even transaction status checks run on the driver
thread. A cancelled transaction joins its queued start before releasing
the lock. After a definitive delivery result, the acknowledgement waits
through shutdown cancellation, including its initial lock wait. A lost
reply still leaves the handoff uncertain. Recheck the worker adapter in
`db.connection` on aiosqlite upgrades using `tests/test_capture_window.py`,
`tests/test_ops_service.py`, `tests/test_privacy_interruptions.py` and
`tests/test_ops_transport.py`.

## Data flow of the four triggers

```mermaid
flowchart TD
    Q["/lyvure-ask question"] --> R1[Hybrid retrieval:<br/>similarity OR word coverage]
    R1 --> LX1[Link expansion]
    LX1 --> CAP1{Ask cap and<br/>cross-guild budget}
    CAP1 -->|refused| FREE[Free answer: matching facts,<br/>no model call]
    CAP1 -->|slot claimed| SY1[Synthesis]
    SY1 --> GC1[Grounding check]
    GC1 --> A1[Answer with sources]

    M[Message in an enabled channel] --> S1{Question-like?}
    S1 -->|yes| S2{Fact above<br/>similarity bar?}
    S2 -->|yes| S3{Cooldown and<br/>daily cap}
    S3 -->|eligible| GR[Grace period]
    GR -->|nobody else answered| LX2[Link expansion]
    LX2 --> SY2[Synthesis]
    SY2 --> GC2[Grounding check]
    GC2 -->|answers the question| A2[Public reply]

    J[Member joins] --> OB[Current facts by category]
    OB --> JOIN{Eligible and daily<br/>slot reserved?}
    JOIN -->|yes| A3[Channel welcome<br/>no model call]
    A3 -->|Recipient requests a copy| COPY[Refresh facts and verify receipt,<br/>access and remaining capacity]
    COPY -->|reserved| DM[Private copy]

    T[Scheduler tick] --> DUE{Guild due?}
    DUE -->|yes| DG[Facts created or superseded<br/>since the last window]
    DG --> CLAIM{Nonempty and window claimed?}
    CLAIM -->|yes| A4[Digest message<br/>no model call]
    PREVIEW[Private preview] --> READ[Render saved configuration<br/>without claiming a window]
```

The knowledge model is filled by moderators ("Add as Lyvure Fact",
`/lyvure-pending`) and by automatic extraction and backfill, which only ever
stage candidates:

```mermaid
flowchart LR
    MSG[Message] --> F0{Human guild text,<br/>channel opted in}
    F0 --> F1{Fact-worthiness<br/>local score}
    F1 --> Q[(References and volatile text)]
    Q -->|batch window or size| CAP{Extraction cap}
    CAP --> D[Distillation call]
    D --> V{Verification<br/>if configured}
    V --> DD[Dedup hint against active facts]
    DD --> P[(pending_facts)]
    DD -->|similar fact found| SJ[Supersession judge:<br/>a proposal only]
    SJ --> P
    P --> MOD["/lyvure-pending: Confirm, Confirm and replace, or Discard"]
    MOD -->|Confirm| FACT[(facts)]
    FACT --> VAR[Variants, if configured]
    FACT -->|wakes| CS[Knowledge-care scan]
```

Knowledge care (Stufe 6h) keeps the active facts consistent with each other.
It runs after a fact becomes active (debounced) and once per UTC day, and it
proposes; a moderator decides:

```mermaid
flowchart LR
    A[(Active facts)] --> CH[Pair choice: top neighbours,<br/>similarity or shared subject]
    CH --> DU{Same text<br/>with an intro?}
    DU -->|yes| SG[(care_suggestions)]
    CH --> SJ2{Judge budget:<br/>cross-guild, daily}
    SJ2 --> JU[Supersession judge<br/>on two active facts]
    JU -->|replaces or conflicts| SG
    A --> PD{One-off event<br/>over?}
    PD -->|yes| SG
    SG --> PEN["/lyvure-pending: one button<br/>retires the chosen fact; Undo"]
    PEN --> A
```

## The web service and the bot

The two processes share no code, no configuration file and no database. They
use the following interfaces.

1. **The bot token.** The web backend holds `LYVURE_WEB_DISCORD_BOT_TOKEN` to ask
   Discord which guilds Lyvure is in; the bot's database cannot answer that
   question (see `web/README.md`).
2. **The internal billing API.** The bot listens on
   `INTERNAL_API_HOST:INTERNAL_API_PORT` (on the internal `lyvure-billing` Docker
   network in production). Under `/internal/v1` it accepts `POST` requests
   for `/subscriptions/sync-state`, `/subscriptions/apply`, `/guilds/plans`,
   `/guilds/plan-usage`, `/guilds/billing/authorize` and `/guilds/billing/checkout`.
   The web service reads provider state. The bot checks the internal credential,
   authorizes user actions, serializes checkout and publishes committed plan
   versions. It holds no Stripe credentials. The same credential protects
   `POST /internal/v1/ready`. The web health route uses this probe and its
   local reconciliation outcome only when the caller requests readiness.
3. **Internal setup** (`INTERNAL_SETUP_API_ENABLED`). The same API serves
   `/guilds/setup/overview`, `/state` and `/apply` under the setup prefix.
   Overview uses one bounded batch of up to twelve guilds. Detail and apply
   check the actor again and return the shared per-server health assessment
   when available.
4. **The internal knowledge and review routes** (Stufe 5, `lyvure.knowledge_api`,
   dark behind `INTERNAL_KNOWLEDGE_API_ENABLED` and
   `INTERNAL_REVIEW_API_ENABLED`): `POST /internal/v1/guilds/knowledge/facts`,
   `/fact`, `/data` read a server's facts (keyset pages by ID, at most 50),
   one fact's bounded history and links, and counts. `/digest-preview` renders
   saved settings for the dashboard when both setup and knowledge reads
   are enabled. `/guilds/review/candidates` lists open candidates.
   `/confirm` and `/discard` decide one with the
   same functions as `/lyvure-pending` (`confirm_fact`, `discard_pending_fact`)
   under the per-server lock. The permission check is shared with the setup
   routes (`lyvure.internal_access`). No member ID and no original message text
   leaves the bot; reads run on the bot's own connection, at most four at a
   time.

## Security boundaries

- **No moderation authority.** No code path kicks, bans, deletes messages or
  manages roles.
- **Permissions.** Moderator commands check "Manage Server" at run time.
  `/lyvure-ask`, `/lyvure-privacy` and `/ping` are open to every member. Operator
  commands check the invoker against `OPERATOR_DISCORD_USER_ID`.
- **Guild isolation.** Every query takes the guild ID explicitly; links are
  checked to lie within one guild when written and again when read.
- **The model never adds knowledge.** Synthesis sees only retrieved facts; a
  second model checks the answer against the cited facts; v2 additionally
  checks every statement and renders caveats from templates.
- **Spend.** Every paid call claims a slot in a durable daily ledger first;
  the cross-guild budget bounds the sum.
- **Rendering.** Fact text is escaped before it becomes a public line
  (`lyvure.rendering`).
- **Logs** hold no message content and no member IDs (swept by
  `tests/test_p7a_surface.py::TestLogsHoldNoContent`).
- **Deletion** lives in one module (`lyvure.db.deletion`) and is recorded in the
  ledger before it runs.
- **Web.** OAuth2 state cookie and server-side sessions in memory; per-client
  rate limits before a body is read; `X-Forwarded-For` believed only from the
  frontend's pinned address; Stripe webhooks verified before parsing; live
  Stripe keys refused unless explicitly allowed. Web setup changes and billing actions
  refresh permissions on both sides. A setup change also requires a
  same-site request, rate limits and the current revision. See `web/README.md`.
- **Structural tests** pin these boundaries: `test_structural_boundaries.py`,
  `test_answer_format_boundaries.py`, `test_secret_typing.py`,
  `web/backend/tests/test_no_token_leakage.py`,
  `web/backend/tests/test_no_stripe_secret_leakage.py`.

## Design decisions

- **Linear cosine search.** `lyvure.vector_index` groups each fact with its
  variants. Building the matrix and its norms costs O(VD) time and space
  for V representations of dimension D. A warm search uses one SQLite
  version read, O(VD) scoring and O(F log F) sorting of F facts in a
  worker. Different vector lengths are skipped. Same-length model
  changes still require re-embedding. Invalid scores rank last.
  `lyvure.db.vector_sources` invalidates the bounded, connection-local cache
  on changes. No index file or message history is stored.
- **Message dispatch.** Classification, proactive search and extraction
  intake reuse only identical embedding inputs within one dispatch.
  Retrieval consults the current index again after grace. A separate
  guild-scoped read validates the cited facts at the point of dispatch.
- **Hybrid retrieval for `/lyvure-ask` only.** Word matching and cosine ranking
  share an immutable set of IDs and texts. Only selected facts are copied.
  Proactive relief and extraction dedup use similarity alone.
- **Summary delivery.** The asyncio digest sweep shares a schedule read and
  uses at most four workers. Each guild consumes an empty period or claims
  one catch-up window. A join wave shares one selection per server, revision
  and UTC day. A failed channel lookup covers only existing waiters with
  the same settings. Workers clean text and fit messages before reservation.
  Discord views stay on the gateway loop. Each reservation rechecks
  eligibility. Transactions end before Discord I/O. If a delivery may have
  reached Discord, the bot records uncertainty and avoids replay. A crash
  can therefore lose one delivery.
- **Durable ledgers instead of in-memory counters**, so a restart never resets
  a cap.
- **Separate web service** with its own stack and configuration, so the public
  surface never touches the database.
- **Per-task model settings** (`SYNTHESIS_MODEL`, `EXTRACTION_MODEL`, ...) with
  explicit fallbacks in `Settings.resolve_model`.
- **Dark switches** for every finished feature that changes behaviour, each
  reversible on its own.
- **One setup decision.** `lyvure.setup_flow` computes changes and evaluates
  channel and plan rules without Discord imports. `lyvure.setup_store` reads
  the settings with one indexed query. Both surfaces compare the reviewed
  revision and recheck channels and plan inside an immediate transaction.
  Unusable channels are reported. Accepted writes, including language,
  commit or roll back together. The Discord view checks the initiating
  member and their current permission on every click.
- **The welcome button is a persistent view.** Its custom ID is fixed and the
  view (`timeout=None`) is registered in `setup_hook` with `add_view`, so the
  button keeps working after a restart. It holds no state: every click checks
  that it came from the bot's own message in that same server and that the
  member has Manage Server, then opens the same assistant as `/lyvure-setup`.
  Whether a server was already welcomed is remembered in a bounded in-process
  cache (a join after a departure mark is a return and is not welcomed), so no
  new table and no migration were needed.
