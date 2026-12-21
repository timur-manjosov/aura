# Architecture

This page describes how Aura is put together. The rules behind it (one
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
    subgraph Bot["Bot process (src/aura)"]
        C[AuraClient<br/>aura.main]
        CMD[aura.commands]
        BG[Background tasks]
        DB[(SQLite / SQLCipher<br/>data/aura.db)]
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
| `AuraClient` | `aura.main` | The discord.py client. Before it registers and syncs the commands, `setup_hook` opens the database and the deletion ledger, re-applies the ledger, builds the plan gate from the stored subscriptions, loads the embedding model, and starts the background tasks and (with a secret) the internal API. Event handlers: `on_message`, `on_message_edit`, `on_message_delete`, `on_raw_message_delete`, `on_member_join`, `on_ready`, `on_guild_join`, `on_guild_remove`. |
| Commands | `aura.commands` | One module per command or group; every module exposes one `register_*` function. |
| Setup | `aura.setup_flow` (pure), `aura.commands.setup`, `aura.commands.welcome`, `aura.commands.help` | The setup assistant's logic as a unit with no Discord import (current state, diff, channel checks, the plan decision, apply through the existing writers), the screens that drive it, the welcome message posted on a first join with its persistent "Set up Aura" button, and `/aura-help`. |
| Background tasks | created in `setup_hook` with `asyncio.create_task` | Extraction sweeper, knowledge-care sweeper, digest scheduler, backfill worker, purge sweeper, and (with `DATA_DELETION_ENABLED`) the one-time author lookup. Each loops until cancelled in `close()`. |
| Knowledge care | `aura.care` (`dates`, `pairs`, `scan`, `wake`), `aura.db.care`, `aura.commands.care_review`, `aura.commands.fact_lookup` | Finds active facts that replace, contradict or repeat each other, and one-off events that are over, and stores them as suggestions for `/aura-pending` (Stufe 6h). Dates and duplicates are code; only the supersession judge is a model call. Nothing changes until a moderator presses a button. |
| Knowledge model | `aura.db.repository`, `aura.db.models`, `schema.sql` | Facts, supersession and links. |
| Ledgers | `aura.db.*_state`, `aura.db.care`, `aura.db.cross_guild_budget` | One durable daily cap per paid call type (proactive, extraction, supersession, variants, backfill, `/aura-ask`, knowledge care) and the cross-guild budget over all seven. Knowledge care shares the guild's daily supersession budget with extraction. |
| Retrieval | `aura.embeddings`, `aura.retrieval`, `aura.links_service` | Similarity search (all triggers) and hybrid word matching (`/aura-ask` only). |
| Answering | `aura.synthesis`, `aura.grounding` (legacy); `aura.answer_contract`, `aura.answer_check`, `aura.answer_card` (v2) | The model call that writes an answer and the second model that checks it. |
| Rendering | `aura.rendering`, `aura.theme`, `aura.cards`, `aura.card_delivery`, `aura.display_safety`, `aura.glyphs` | Every fact line, embed and card. Since Stufe 6d every member-written text in a new look passes `aura.display_safety` exactly once (no markup, mention or clickable address survives), and every symbol Aura draws is on `aura.glyphs`' list of characters no client turns into a colour emoji. |
| i18n | `aura.i18n`, `src/aura/i18n/locales/*.json` | `t(key, locale, **kwargs)` with `en-US` as fallback; nine locales. |
| Billing (bot side) | `aura.billing` | Entitlement rules, the plan gate and the internal API. |
| Data obligations | `aura.privacy`, `aura.db.deletion`, `aura.db.encryption` | Deletion rules, the ledger, the purge job, export, encryption at rest. |
| Web backend | `web/backend/aura_web` | Discord OAuth2, the dashboard API, Stripe checkout/portal/webhook and reconciliation. Opens no database. |
| Web frontend | `web/frontend` | One Next.js page; rewrites `/api/*` to the backend. |

## Data model

The database is one SQLite file (`DATABASE_PATH`), optionally encrypted with
SQLCipher. The schema is `src/aura/db/schema.sql` plus the additive P7a
migration in `aura.db.privacy_schema`.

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
| `pending_facts`, `extraction_queue` | Extraction candidates awaiting review; messages waiting for their batch. |
| `proactive_channel_config`, `extraction_channel_config`, `digest_config`, `onboarding_config` | Per-channel and per-guild switches set by moderators. |
| `proactive_escalations`, `extraction_calls`, `supersession_calls`, `variant_calls`, `ask_calls`, `backfill_calls`, `care_calls` | The daily-cap ledgers. |
| `care_suggestions`, `care_pair_verdicts`, `care_scan_state` | Knowledge care: open and decided suggestions (a decided one is never shown again for the same texts), the judge's verdict per pair of fact texts (never paid for twice), and how each server's last scan ended. Derived from facts; none of it is a fifth part of the knowledge model. |
| `proactive_signals` | Diagnostic trail behind `/aura-debug-signals`. |
| `digest_runs`, `onboarding_sends`, `backfill_runs` | What has been posted or read, so a restart repeats nothing. |
| `guild_subscriptions`, `stripe_processed_events` | Stripe subscription snapshots and applied events. Never deleted by any rule. |
| `guild_departures` | Servers Aura has left, for the purge job. |

The deletion ledger is a second file (`DELETION_LEDGER_PATH`) that is never
restored with a database backup.

## Data flow of the four triggers

```mermaid
flowchart TD
    Q["/aura-ask question"] --> R1[Hybrid retrieval:<br/>similarity OR word coverage]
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

    J[Member joins] --> OB[Active facts, by category]
    OB --> A3[Onboarding message<br/>no model call]

    T[Scheduler tick] --> DUE{Guild due?}
    DUE -->|yes| DG[Facts created or superseded<br/>since the last window]
    DG --> A4[Digest message<br/>no model call]
```

The knowledge model is filled by moderators ("Add as Aura Fact",
`/aura-pending`) and by automatic extraction and backfill, which only ever
stage candidates:

```mermaid
flowchart LR
    MSG[Message] --> F0{Human guild text,<br/>channel opted in}
    F0 --> F1{Fact-worthiness<br/>local score}
    F1 --> Q[(extraction_queue)]
    Q -->|batch window or size| CAP{Extraction cap}
    CAP --> D[Distillation call]
    D --> V{Verification<br/>if configured}
    V --> DD[Dedup hint against active facts]
    DD --> P[(pending_facts)]
    DD -->|similar fact found| SJ[Supersession judge:<br/>a proposal only]
    SJ --> P
    P --> MOD["/aura-pending: Confirm, Confirm and replace, or Discard"]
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
    SG --> PEN["/aura-pending: one button<br/>retires the chosen fact; Undo"]
    PEN --> A
```

## The web service and the bot

The two processes share no code, no configuration file and no database. They
meet at two points:

1. **The bot token.** The web backend holds `AURA_WEB_DISCORD_BOT_TOKEN` to ask
   Discord which guilds Aura is in; the bot's database cannot answer that
   question (see `web/README.md`).
2. **The internal billing API.** The bot listens on
   `INTERNAL_API_HOST:INTERNAL_API_PORT` (on the internal `aura-billing` Docker
   network in production) and accepts three `POST` routes under
   `/internal/v1`: `/subscriptions/sync-state`, `/subscriptions/apply` and
   `/guilds/plans`. Every request must carry the shared secret in the
   `Authorization` header, compared in constant time. The web backend sends
   Stripe subscription snapshots; the bot stores them and moves the plan gate.
   The bot stays the only writer of its database and holds no Stripe
   credential.
3. **The internal setup routes** (Stufe 4, dark behind
   `INTERNAL_SETUP_API_ENABLED`): `POST /internal/v1/guilds/setup/state` and
   `/guilds/setup/apply` on the same server and secret (`aura.setup_api`).
   Each request names the acting user; the bot checks that user's permission
   in the server itself, then reads, or computes, checks and applies the
   change with the same functions as `/aura-setup` (`aura.setup_flow`) under a
   per-server lock and a revision check, so a change made in Discord in the
   meantime is never overwritten silently.
4. **The internal knowledge and review routes** (Stufe 5, `aura.knowledge_api`,
   dark behind `INTERNAL_KNOWLEDGE_API_ENABLED` and
   `INTERNAL_REVIEW_API_ENABLED`): `POST /internal/v1/guilds/knowledge/facts`,
   `/fact`, `/data` read a server's facts (keyset pages by ID, at most 50),
   one fact's bounded history and links, and counts; `/guilds/review/candidates`
   lists open candidates, and `/confirm` and `/discard` decide one with the
   same functions as `/aura-pending` (`confirm_fact`, `discard_pending_fact`)
   under the per-server lock. The permission check is shared with the setup
   routes (`aura.internal_access`). No member ID and no original message text
   leaves the bot; reads run on the bot's own connection, at most four at a
   time.

## Security boundaries

- **No moderation authority.** No code path kicks, bans, deletes messages or
  manages roles.
- **Permissions.** Moderator commands check "Manage Server" at run time.
  `/aura-ask`, `/aura-privacy` and `/ping` are open to every member. Operator
  commands check the invoker against `OPERATOR_DISCORD_USER_ID`.
- **Guild isolation.** Every query takes the guild ID explicitly; links are
  checked to lie within one guild when written and again when read.
- **The model never adds knowledge.** Synthesis sees only retrieved facts; a
  second model checks the answer against the cited facts; v2 additionally
  checks every statement and renders caveats from templates.
- **Spend.** Every paid call claims a slot in a durable daily ledger first;
  the cross-guild budget bounds the sum.
- **Rendering.** Fact text is escaped before it becomes a public line
  (`aura.rendering`).
- **Logs** hold no message content and no member IDs (swept by
  `tests/test_p7a_surface.py::TestLogsHoldNoContent`).
- **Deletion** lives in one module (`aura.db.deletion`) and is recorded in the
  ledger before it runs.
- **Web.** OAuth2 state cookie and server-side sessions in memory; per-client
  rate limits before a body is read; `X-Forwarded-For` believed only from the
  frontend's pinned address; Stripe webhooks verified before parsing; live
  Stripe keys refused unless explicitly allowed. A setup change is checked
  twice -- by the web (a permission read at most seconds old, a same-site
  check, limits per user and server) and by the bot (a fresh member lookup).
  Details: `web/README.md`.
- **Structural tests** pin these boundaries: `test_structural_boundaries.py`,
  `test_answer_format_boundaries.py`, `test_secret_typing.py`,
  `web/backend/tests/test_no_token_leakage.py`,
  `web/backend/tests/test_no_stripe_secret_leakage.py`.

## Design decisions

- **Linear cosine search, no vector database.** `find_similar_facts` scores
  every active fact of one guild (each against its canonical embedding and up
  to `VARIANT_COUNT` variants) and sorts. A guild holds hundreds of facts, so
  an index would be infrastructure for a scale problem Aura does not have.
  Since Stufe 6c the scoring is one float64 matrix product over every
  representation (`aura.embeddings.score_facts`), run in a worker thread like
  the query embedding; the row-to-model conversion of the fact and variant
  reads is offloaded too. Measured with `scripts/benchmark_similarity.py`: the
  event loop is held about 1 ms per search at 200 facts x 6 representations
  and about 7 ms at 2,000 x 6 (before: about 14 ms and 158 ms). A stored
  vector of another length (an `EMBEDDING_MODEL` change) is skipped with a
  WARNING instead of failing every search; a model change at the SAME length
  is not detectable this way. NaN scores rank last.
- **Hybrid retrieval for `/aura-ask` only.** Proactive relief and extraction
  dedup are calibrated on similarity alone (CLAUDE.md).
- **No APScheduler.** The digest scheduler is a plain asyncio loop; the
  difficult part (exactly one catch-up, no double posting) is solved in SQL
  (`aura.digest.scheduler`).
- **Durable ledgers instead of in-memory counters**, so a restart never resets
  a cap.
- **Separate web service** with its own stack and configuration, so the public
  surface never touches the database.
- **Per-task model settings** (`SYNTHESIS_MODEL`, `EXTRACTION_MODEL`, ...) with
  explicit fallbacks in `Settings.resolve_model`.
- **Dark switches** for every finished feature that changes behaviour, each
  reversible on its own.
- **The setup assistant is a pure unit plus a thin Discord layer.**
  `aura.setup_flow` imports nothing from discord.py: it reads the current
  settings with the existing read functions, computes the changes, checks each
  channel against facts the caller supplies (type, the bot's permissions),
  decides the plan question once for all changes, and applies them through the
  same writers `/aura-config`, `/aura-digest` and `/aura-onboarding` use, so it
  cannot write anything those commands could not. Every edge case is tested
  without Discord. `aura.commands.setup` only renders screens, keeps the draft
  in the view (nothing is written before Apply), and re-checks the permission
  and the user on every click.
- **The welcome button is a persistent view.** Its custom ID is fixed and the
  view (`timeout=None`) is registered in `setup_hook` with `add_view`, so the
  button keeps working after a restart. It holds no state: every click checks
  that it came from the bot's own message in that same server and that the
  member has Manage Server, then opens the same assistant as `/aura-setup`.
  Whether a server was already welcomed is remembered in a bounded in-process
  cache (a join after a departure mark is a return and is not welcomed), so no
  new table and no migration were needed.
