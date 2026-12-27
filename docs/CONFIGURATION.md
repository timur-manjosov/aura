# Configuration reference

Lyvure is configured entirely through environment variables. This page lists
every one of them, grouped by what it controls. The tables are generated from
the settings classes themselves (`lyvure.config.Settings` and
`lyvure_web.config.WebSettings`), so the type, default and bounds columns are what
the code enforces. The `.env.example` column shows what the example files
ship, which is not always the code default (see
[Deviations](#deviations-between-the-code-and-the-example-files)).

A **dark switch** is a setting whose default leaves a finished feature off. Dark
switches are documented here and in [DEPLOYMENT.md](../DEPLOYMENT.md); none of
them is switched on by default.

## Where the settings are read

| Process | Read by | Sources, highest priority first |
|---|---|---|
| Bot | `lyvure.config.Settings` (`load_settings()`) | process environment, then `.env` in the working directory |
| Web backend | `lyvure_web.config.WebSettings` (prefix `LYVURE_WEB_`) | process environment, then `web/.env` |
| Web frontend | `web/frontend/next.config.mjs` | `LYVURE_WEB_BACKEND_ORIGIN` at **build** time |

An invalid bot setting stops startup with one plain-text `ConfigurationError`
naming the problem. Several settings are also checked against each other:

- `PRIVACY_INFO_ENABLED=true` requires `PRIVACY_POLICY_URL` and `PRIVACY_CONTACT`.
- `DATA_DELETION_ENABLED=true` requires `PRIVACY_INFO_ENABLED=true`.
- `DELETION_LEDGER_PATH` must not resolve to `DATABASE_PATH`.
- `BILLING_MODE=enforced` requires `INTERNAL_API_SECRET`.
- `ANSWER_FORMAT=v2` or `PROACTIVE_ANSWER_FORMAT=v2` requires
  `ANSWER_V2_CHECK_MODEL` or `GROUNDING_CHECK_MODEL`.
- Optional strings and secrets left blank (`INTERNAL_API_SECRET`,
  `BILLING_DASHBOARD_URL`, `DATABASE_ENCRYPTION_KEY`, `PRIVACY_POLICY_URL`,
  `PRIVACY_CONTACT`, `OPERATOR_DISCORD_USER_ID`) count as unset.

## Bot settings (`.env`)

### Discord, storage and logging

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `DISCORD_TOKEN` | secret string | empty | — | empty | The bot token. Startup fails if it is missing or blank. |
| `DATABASE_PATH` | string | `data/lyvure.db` | — | `data/lyvure.db` | The SQLite (or SQLCipher) database file. |
| `EMBEDDING_MODEL` | string | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | — | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | The fastembed model loaded at startup. Changing it makes every stored embedding incompatible; the Docker image bakes in the default. |
| `LOG_LEVEL` | string | `INFO` | — | `INFO` | Application log level. SDK payloads and exception traces are excluded from service logs. |

### LLM access and model choice

Every model setting is a litellm model string. `Settings.resolve_model` applies the fallbacks named below; a component counts as configured only when `LLM_API_KEY` and its resolved model are both present (`Settings.is_llm_configured`). The code defaults are all unset; `.env.example` ships the measured choices.

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `LLM_PROVIDER` | string (optional) | unset | — | `anthropic` | Read and validated, but no runtime code reads it: litellm takes the provider from the model string. |
| `LLM_API_KEY` | secret string (optional) | unset | — | empty | The one API key for every model call. Unset = every LLM feature reports itself as not configured; everything else runs. |
| `SYNTHESIS_MODEL` | string (optional) | unset | — | `openrouter/anthropic/claude-haiku-4.5` | Writes `/lyvure-ask` answers in the legacy format. The fallback for `PROACTIVE_MODEL`, `EXTRACTION_MODEL`, `SUPERSESSION_MODEL`, `VARIANT_MODEL` and `ANSWER_V2_MODEL`. |
| `PROACTIVE_MODEL` | string (optional) | unset | — | `openrouter/anthropic/claude-haiku-4.5` | Writes proactive answers (either format). Unset = `SYNTHESIS_MODEL`. |
| `EXTRACTION_MODEL` | string (optional) | unset | — | `openrouter/anthropic/claude-haiku-4.5` | The distillation call of live extraction and backfill. Unset = `SYNTHESIS_MODEL`. |
| `SUPERSESSION_MODEL` | string (optional) | unset | — | `openrouter/anthropic/claude-haiku-4.5` | Judges what a dedup hit means (successor, complement, conflict, false positive). Unset = `SYNTHESIS_MODEL`. |
| `VARIANT_MODEL` | string (optional) | unset | — | `openrouter/anthropic/claude-haiku-4.5` | Writes paraphrased variants of a new fact. Unset = `SYNTHESIS_MODEL`. |
| `VARIANT_AUDIT_MODEL` | string (optional) | unset | — | `openrouter/openai/gpt-4o-mini` | Audits every variant before it is stored. No fallback: unset = no variants. |
| `GROUNDING_CHECK_MODEL` | string (optional) | unset | — | `openrouter/openai/gpt-4o-mini` | The legacy answer check before `/lyvure-ask` replies and before a proactive post. No fallback: unset = answers are sent unchecked (logged at every send). |
| `ANSWER_V2_MODEL` | string (optional) | unset | — | commented out (`openrouter/anthropic/claude-haiku-4.5`) | Writes v2 `/lyvure-ask` answers. Unset = `SYNTHESIS_MODEL`. |
| `ANSWER_V2_CHECK_MODEL` | string (optional) | unset | — | commented out (`openrouter/openai/gpt-4o-mini`) | Checks v2 answers of both triggers. Unset = `GROUNDING_CHECK_MODEL`; selecting v2 without either refuses to start. |
| `EXTRACTION_VERIFY_MODEL` | string (optional) | unset | — | commented out (`openrouter/z-ai/glm-5.3-flash`) | **Dark switch.** The extraction verification: drops candidates their batch does not support. Unset = no verification. No fallback. |

### /lyvure-ask: retrieval, caps and output ceilings

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `SIMILARITY_THRESHOLD` | float | `0.4` | — | `0.4` | Minimum cosine similarity at which a fact qualifies for `/lyvure-ask` on similarity alone. |
| `ASK_LEXICAL_COVERAGE_THRESHOLD` | float | `0.5` | > 0.0, ≤ 1.0 | `0.5` | Lexical coverage at which a fact below `SIMILARITY_THRESHOLD` still qualifies for `/lyvure-ask`. |
| `ASK_LEXICAL_SIMILARITY_FLOOR` | float | `0.05` | ≥ -1.0, ≤ 1.0 | `0.05` | The similarity a fact still needs to qualify by its words. |
| `ASK_LEXICAL_RANKING_WEIGHT` | float | `0.5` | ≥ 0.0, ≤ 10.0 | `0.5` | Weight of coverage in the ranking (similarity + weight × coverage). |
| `ASK_DAILY_CAP_FREE` | int | `10` | ≥ 0, ≤ 1000000 | `10` | Paid `/lyvure-ask` answers per guild per UTC day on Free. |
| `ASK_DAILY_CAP_PRO` | int | `25` | ≥ 0, ≤ 1000000 | `25` | The same on Pro (also with `BILLING_MODE=disabled` and for complimentary guilds). |
| `ASK_USER_DAILY_CAP_FREE` | int | `5` | ≥ 0, ≤ 1000000 | `5` | Paid answers per member per UTC day on Free. |
| `ASK_SYNTHESIS_MAX_OUTPUT_TOKENS` | int | `700` | ≥ 256, ≤ 8192 | `700` | Output ceiling of every legacy synthesis call (`/lyvure-ask` and proactive relief). A reply cut off is not sent. |
| `ASK_REQUEST_TIMEOUT_SECONDS` | float | `60` | ≥ 5, ≤ 300 | `60` | Hard deadline on `/lyvure-ask`'s answer call (both formats), enforced with `asyncio.wait_for` because litellm's `timeout` limits each read, not the call. On expiry the member gets a short ephemeral notice; the ask ledger slot already claimed stays counted. |
| `GROUNDING_MAX_OUTPUT_TOKENS` | int | `300` | ≥ 128, ≤ 4096 | `300` | Output ceiling of every legacy grounding check. A check cut off fails closed. |

### Proactive relief

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `PROACTIVE_QUESTION_THRESHOLD` | float | `-0.22` | > -2.0, ≤ 2.0 | `-0.22` | Stage 1: how question-like a message must score. |
| `PROACTIVE_SIMILARITY_THRESHOLD` | float | `0.2` | ≥ -1.0, ≤ 1.0 | `0.20` | Stage 2: the similarity a fact needs, both to escalate and to be handed to synthesis. |
| `PROACTIVE_CONFIDENCE_GAP` | float | `0.05` | ≥ 0.0, ≤ 2.0 | `0.05` | **Retired** (Phase 2b-4): read and validated, used by nothing. |
| `PROACTIVE_COOLDOWN_SECONDS` | float | `900.0` | ≥ 0.0, ≤ 2592000.0 | `900` | Per-channel cooldown after an eligible message that was posted, is still running, or never settled. |
| `PROACTIVE_SILENT_COOLDOWN_SECONDS` | float | `60.0` | ≥ 0.0, ≤ `PROACTIVE_COOLDOWN_SECONDS` | `60` | Stufe 6g: per-channel cooldown after an eligible message that ended **without** a post. Set explicitly above the cooldown it is refused at start; the default is lowered to a shorter cooldown. Equal to the cooldown = the old behaviour. The daily cap still counts every slot. |
| `PROACTIVE_DAILY_CAP` | int | `60` | ≥ 0, ≤ 1000000 | `60` | Eligible messages per guild per UTC day. `0` disables proactive relief. |
| `PROACTIVE_GRACE_PERIOD_SECONDS` | float | `13.0` | ≥ 0.0, ≤ 86400.0 | `13` | Wait between eligibility and the paid call; another member writing in the channel cancels the answer. |
| `PROACTIVE_FOLLOW_THREADS` | bool | `false` | — | `false` | A message in a public thread is governed by its parent channel's switch; answers go into the thread, the cooldown is the parent channel's (shared by all its threads), the grace period watches the thread. Private threads are never followed. Off: thread messages are ignored (counted as `thread_not_followed`). |
| `PROACTIVE_MAX_OUTPUT_TOKENS` | int (optional) | unset | ≥ 256, ≤ 16384 | commented out (`4000`) | Output ceiling of the proactive v2 answer. Unset = `ANSWER_V2_MAX_OUTPUT_TOKENS`. |
| `PROACTIVE_ANSWER_RETRIES` | int | `1` | ≥ 0, ≤ 1 | `1` | One extra answer call for truncation or transport failure on the same UTC-day escalation. Requires time, a current conversation and budget. Reserve in `proactive_escalations.extra_answer_calls` before calling. The daily and plan brakes count reservations even if a human answers during admission. `0` disables retries. |
| `PROACTIVE_RETRY_REASONING` | `""` / `off` / `low` / `medium` / `high` | empty | — | commented out (`off`) | Reasoning level of that retry. Empty = `PROACTIVE_REASONING`'s. |
| `PROACTIVE_REQUEST_TIMEOUT_SECONDS` | float (optional) | unset | ≥ 5.0, ≤ 300.0 | commented out (`60`) | **Dark switch.** Hard deadline (`asyncio.wait_for`) on the proactive answer call. Unset = a 30 s client timeout, which is a limit per read, not per call. |
| `PROACTIVE_PROVIDERS` | string | empty | — | commented out (`Google`) | OpenRouter providers to pin for the proactive answer (comma-separated, no fallback). Empty = no extra field. |
| `PROACTIVE_REASONING` | `""` / `off` / `low` / `medium` / `high` | empty | — | commented out (`low`) | OpenRouter reasoning effort for the proactive answer. Empty = model default. |
| `PROACTIVE_DENY_DATA_COLLECTION` | bool | `false` | — | `false` | Use only providers that neither retain nor train on the data. |

### Automatic extraction, its verification and the supersession judge

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `EXTRACTION_FACT_WORTHINESS_THRESHOLD` | float | `-0.04` | > -2.0, ≤ 2.0 | `-0.04` | The free local filter's score a message needs to be queued for distillation. |
| `EXTRACTION_BATCH_WINDOW_SECONDS` | float | `300.0` | ≥ 0.0, ≤ 86400.0 | `300` | How long messages collect per channel before one distillation call. |
| `EXTRACTION_BATCH_MAX_MESSAGES` | int | `20` | ≥ 1, ≤ 1000 | `20` | Most messages in one distillation call; overflow waits for the next sweep. |
| `EXTRACTION_DAILY_CAP` | int | `50` | ≥ 0, ≤ 1000000 | `50` | Distillation calls per guild per UTC day. `0` disables automatic extraction. |
| `EXTRACTION_DEDUP_SIMILARITY_THRESHOLD` | float | `0.53` | ≥ -1.0, ≤ 1.0 | `0.53` | Similarity at which a candidate is flagged as possibly restating an active fact (a hint, and the trigger for the supersession judge). |
| `EXTRACTION_MAX_OUTPUT_TOKENS` | int | `4096` | ≥ 1024, ≤ 16384 | `4096` | Output ceiling of the distillation call. |
| `EXTRACTION_PROVIDERS` | string | empty | — | commented out (`DeepInfra,Together`) | OpenRouter providers for live extraction and backfill. |
| `EXTRACTION_REASONING` | `""` / `off` / `low` / `medium` / `high` | empty | — | commented out (`off`) | OpenRouter reasoning effort for extraction. |
| `EXTRACTION_DENY_DATA_COLLECTION` | bool | `false` | — | `false` | Data policy for extraction (and the verification call). |
| `EXTRACTION_VERIFY_PROVIDERS` | string | empty | — | commented out (`Together`) | OpenRouter providers for the verification call. |
| `EXTRACTION_VERIFY_REASONING` | `""` / `off` / `low` / `medium` / `high` | empty | — | commented out (`low`) | OpenRouter reasoning effort for the verification call. |
| `EXTRACTION_VERIFY_MAX_OUTPUT_TOKENS` | int | `2048` | ≥ 512, ≤ 8192 | `2048` | Output ceiling of the verification call. |
| `EXTRACTION_VERIFY_MAX_ATTEMPTS` | int | `4` | ≥ 1, ≤ 10 | `4` | Attempts, in total, for a batch whose extraction or verification call failed outside the request. |
| `EXTRACTION_VERIFY_RETRY_DELAY_SECONDS` | float | `600.0` | ≥ 1.0, ≤ 86400.0 | `600` | First pause before such a retry; it doubles each time. |
| `SUPERSESSION_DAILY_CAP` | int | `50` | ≥ 0, ≤ 1000000 | `50` | Supersession-judge calls per guild per UTC day. |
| `SUPERSESSION_MAX_OUTPUT_TOKENS` | int | `1024` | ≥ 256, ≤ 8192 | `1024` | Output ceiling of the supersession judge. |
| `SUPERSESSION_PROVIDERS` | string | empty | — | commented out (`DeepInfra,Together`) | OpenRouter providers for the supersession judge. |
| `SUPERSESSION_REASONING` | `""` / `off` / `low` / `medium` / `high` | empty | — | commented out (`off`) | OpenRouter reasoning effort for the supersession judge. |
| `SUPERSESSION_DENY_DATA_COLLECTION` | bool | `false` | — | `false` | Data policy for the supersession judge. |

### Knowledge care (Stufe 6h)

The care scan compares a server's active facts with each other and stores suggestions for `/lyvure-pending`; it never retires a fact itself. Judge calls share the guild's supersession number (`SUPERSESSION_DAILY_CAP`, or the plan's `PLAN_*_SUPERSESSION_DAILY_HINTS`) with extraction.

| Variable | Type | Default | Bounds | `.env.example` | Meaning |
|---|---|---|---|---|---|
| `CARE_SCAN_ENABLED` | bool | `true` | — | `true` | The scan runs. Off: no new suggestion, no call; stored suggestions stay decidable. |
| `CARE_DAILY_JUDGEMENTS` | int | `20` | ≥ 0, ≤ 1000000 | `20` | The scan's share of the guild's daily supersession number. 0 = only code suggestions (duplicates, past dates) and stored judgements. |
| `CARE_DAILY_SUGGESTIONS` | int | `10` | ≥ 0, ≤ 1000 | `10` | New suggestions per guild per UTC day. |
| `CARE_MAX_OPEN_SUGGESTIONS` | int | `30` | ≥ 1, ≤ 1000 | `30` | Open suggestions a guild may have waiting; the scan makes no more at this number. |
| `CARE_PAIR_SIMILARITY` | float | `0.53` | > 0.0, ≤ 1.0 | `0.53` | Embedding similarity that makes a pair a judge candidate on its own. |
| `CARE_SUBJECT_OVERLAP` | float | `0.15` | > 0.0, ≤ 1.0 | `0.15` | IDF-weighted subject overlap that makes a pair a candidate below that similarity. |
| `CARE_SUBJECT_SIMILARITY_FLOOR` | float | `0.30` | ≥ 0.0, ≤ 1.0, below `CARE_PAIR_SIMILARITY` | `0.30` | The similarity a subject-overlap pair still needs. |
| `CARE_NEIGHBOURS_PER_FACT` | int | `3` | ≥ 1, ≤ 20 | `3` | Partners each fact may contribute; candidates are at most facts × K / 2. |
| `CARE_SCAN_INTERVAL_SECONDS` | float | `900.0` | ≥ 60.0, ≤ 86400.0 | `900` | How often the sweeper looks for servers whose facts changed. A fact becoming active wakes it sooner (30 s debounce). |
| `CARE_JUDGE_TIMEOUT_SECONDS` | float | `90.0` | ≥ 5.0, ≤ 600.0 | `90` | Hard deadline on one judge call (`asyncio.wait_for`). |
| `CARE_MAX_FACTS` | int | `5000` | ≥ 10, ≤ 50000 | `5000` | The newest this many active facts are scanned. |
| `DIGEST_CARE_LINE` | bool | `true` | — | `true` | Adds the number of open suggestions and `/lyvure-pending` to a nonempty digest. |

### Backfill

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `BACKFILL_DAILY_CAP` | int | `30` | ≥ 0, ≤ 1000000 | `30` | Backfill distillation calls per guild per UTC day, independent of `EXTRACTION_DAILY_CAP`. |
| `BACKFILL_PAGE_PAUSE_SECONDS` | float | `1.0` | ≥ 0.0, ≤ 60.0 | `1.0` | Pause between two history pages of one run. |
| `BACKFILL_CHECK_INTERVAL_SECONDS` | float | `30.0` | ≥ 1.0, ≤ 86400.0 | `30` | How often the idle worker looks for runs. |

### Fact variants

Variants are generated only when `VARIANT_MODEL` (falling back to `SYNTHESIS_MODEL`), `VARIANT_AUDIT_MODEL` and `LLM_API_KEY` are all set.

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `VARIANT_COUNT` | int | `6` | ≥ 1, ≤ 20 | `6` | Variants requested per new active fact (the audit may reject some). |
| `VARIANT_DAILY_CAP` | int | `200` | ≥ 0, ≤ 1000000 | `200` | Variant episodes (generation + audit) per guild per UTC day. |
| `VARIANT_MAX_OUTPUT_TOKENS` | int | `1024` | ≥ 256, ≤ 8192 | `1024` | Output ceiling of the variant generation call. |
| `VARIANT_AUDIT_MAX_OUTPUT_TOKENS` | int | `1024` | ≥ 256, ≤ 8192 | `1024` | Output ceiling of the variant audit call. |

### The v2 answer format

Dark by default: with both format switches on `legacy`, none of these settings changes a prompt or a message.

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `ANSWER_FORMAT` | `legacy` / `v2` | `legacy` | — | `legacy` | **Dark switch.** `/lyvure-ask`'s answer format. `v2` = structured contract, checked statement by statement, rendered as a card. |
| `PROACTIVE_ANSWER_FORMAT` | `legacy` / `v2` | `legacy` | — | `legacy` | **Dark switch.** The same for proactive relief. |
| `ANSWER_CARD_STYLE` | `embed` / `container` | `embed` | — | `embed` | How v2 cards and card looks are drawn: embed or Components V2 container. |
| `ANSWER_V2_MAX_OUTPUT_TOKENS` | int | `1000` | ≥ 256, ≤ 8192 | `1000` | Output ceiling of one v2 answer. |
| `ANSWER_V2_CHECK_MAX_OUTPUT_TOKENS` | int | `600` | ≥ 128, ≤ 4096 | `600` | Output ceiling of one v2 check. |
| `ANSWER_V2_PROVIDERS` | string | empty | — | commented out (`DeepInfra`) | OpenRouter providers for `/lyvure-ask`'s v2 answer. |
| `ANSWER_V2_REASONING` | `""` / `off` / `low` / `medium` / `high` | empty | — | commented out (`off`) | OpenRouter reasoning effort for `/lyvure-ask`'s v2 answer. |
| `ANSWER_V2_CHECK_PROVIDERS` | string | empty | — | commented out (`Together`) | OpenRouter providers for the v2 check (both triggers). |
| `ANSWER_V2_CHECK_REASONING` | `""` / `off` / `low` / `medium` / `high` | empty | — | commented out (`low`) | OpenRouter reasoning effort for the v2 check. |
| `ANSWER_V2_DENY_DATA_COLLECTION` | bool | `false` | — | `false` | Data policy for both v2 calls. |

### Card looks

Each switch selects a layout independently. Both summary layouts enforce
the same delivery, source, privacy and length rules.

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `DIGEST_LOOK` | `classic` / `card` | `classic` | — | `classic` | **Dark switch.** `card` = the digest in the card look. |
| `ONBOARDING_LOOK` | `classic` / `card` | `classic` | — | `classic` | **Dark switch.** `card` = the onboarding message in the card look. |
| `PLAN_LOOK` | `classic` / `card` | `classic` | — | `classic` | **Dark switch.** `card` = `/lyvure-plan` in the card look. |
| `NOTICE_LOOK` | `classic` / `card` | `classic` | — | `classic` | **Dark switch.** `card` = command confirmations and the Pro refusal in the card look. |
| `ANSWER_LOOK` | `classic` / `card` | `classic` | — | `classic` | **Dark switch (Stufe 6d).** `card` = a legacy-format `/lyvure-ask` reply (answer, nothing recorded, possibly related, limit, error) as an answer card with source buttons. Read only while `ANSWER_FORMAT=legacy`. |
| `PROACTIVE_LOOK` | `classic` / `card` | `classic` | — | `classic` | **Dark switch (Stufe 6d).** `card` = a legacy-format proactive answer as an answer card with source buttons. Read only while `PROACTIVE_ANSWER_FORMAT=legacy`. |

### Digest and onboarding

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `DIGEST_CHECK_INTERVAL_SECONDS` | float | `3600.0` | ≥ 1.0, ≤ 86400.0 | `3600` | How often the scheduler asks which guilds are due. Not the digest interval, which each guild sets with `/lyvure-digest`. |
| `ONBOARDING_FACT_LIMIT` | int | `15` | ≥ 1, ≤ 100 | `15` | Most facts in one onboarding message. |
| `ONBOARDING_DAILY_CAP` | int | `20` | ≥ 0, ≤ 1000000 | `20` | Maximum delivery attempts per server and UTC day, including requested private copies. Zero pauses delivery. |

Both summaries start off per server. Neither calls a language model or
spends an AI answer slot. With tiers enabled, welcomes include Free and
digests require Pro access, including trial and Pro Plus. With legacy
enforcement both require Pro. A sweep processes at most four servers at a
time. Each channel lookup or delivery can wait up to one minute. A private
copy request can also wait one minute for its turn in a join wave.

- **Digest.** The interval is 1, 7, 14 or 30 elapsed UTC days. The scheduler
  uses the first check after the interval elapses, including an exact match.
  A daylight-saving transition can move local delivery by an hour. The first
  window begins at activation. A restart combines overdue changes into one
  window. `/lyvure-digest preview:true` is private and reads saved settings.
  Dashboard preview requires both `INTERNAL_SETUP_API_ENABLED` and
  `INTERNAL_KNOWLEDGE_API_ENABLED`. It does not require web review.
- **Welcome.** Configure one channel and enable Server Members Intent.
  Lyvure skips bot and system accounts, unreadable selections and repeat joins
  less than 24 hours apart while the receipt exists. Only current rules,
  status changes and general facts qualify. The privacy line follows
  `PRIVACY_INFO_ENABLED`.
  Only the recipient of an acknowledged welcome can request a private copy
  with `/lyvure-help welcome_dm:true`. A declined DM consumes that attempt.
  Receipt availability follows `ONBOARDING_SEND_RETENTION_DAYS`. A separate
  daily count has no member ID. Retention removes counts before today.

### Languages

The supported tags are `en-US`, `es-ES`, `pt-BR`, `de`, `fr`, `tr`, `pl`, `ja`
and `ko`. An unsupported tag such as `de-AT`, `es-419` or `ja-JP` uses
`en-US`. The dashboard accepts a manual language choice for the current
page session. It does not update the server setting.

Automatic summaries and previews use the server override or the Discord
server preference. A private copy uses the caller’s locale. A fact keeps
its original wording. In v2, a clear question language takes precedence.
Ambiguous queries keep the caller or server default. A missing topic that
cannot be matched to the question uses a translated generic notice.

Calendar words use the UTC timestamp of each message. An explicit week runs
from Monday through Sunday. On a Tuesday, “Friday next week” means the
Friday in the following week. “Next Friday” means the first Friday ahead.
A week alone cannot support a specific day. A welcome omits relative
wording once the original week has changed.

### Cross-guild budget and the operator

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `CROSS_GUILD_BUDGET_MODE` | `warn` / `hard` | `warn` | — | `warn` | `warn` logs projected excess. `hard` atomically refuses a reservation that would exceed the remaining UTC-day estimate. An exact fit is allowed. |
| `CROSS_GUILD_DAILY_BUDGET_USD` | float | `15.0` | ≥ 0.0 | `15.0` | Estimated daily spend across seven ledgers and all guilds, including proactive retries. Zero in hard mode blocks the first call. These are fixed estimates, independent of provider billing. |
| `OPERATOR_DISCORD_USER_ID` | int (optional) | unset | — | empty | The one Discord user who may run the operator commands. Unset = they refuse everyone. |

### Plans and billing

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `BILLING_MODE` | `disabled` / `enforced` | `disabled` | — | `disabled` | **Dark switch.** `disabled` grants Pro access. `enforced` uses subscriptions, complimentary access and eligible trials. Enforcement requires `INTERNAL_API_SECRET`. |
| `INTERNAL_API_SECRET` | secret string (optional) | unset | — | empty | Shared secret of the internal billing API (at least 32 characters). Unset = the API does not start. |
| `INTERNAL_API_HOST` | string | `127.0.0.1` | — | commented out (`127.0.0.1`) | Listen address of the internal billing API (`docker-compose.yml` sets `0.0.0.0`). |
| `INTERNAL_API_PORT` | int | `8081` | ≥ 1, ≤ 65535 | commented out (`8081`) | Listen port of the internal billing API. |
| `INTERNAL_SETUP_API_ENABLED` | bool | `false` | — | `false` | **Dark switch.** Enables setup overview, state with health and apply. Off returns `setup_disabled` from the bot. Discord setup and `/lyvure-health` remain available. See ROLLOUT.md. |
| `INTERNAL_KNOWLEDGE_API_ENABLED` | bool | `false` | — | `false` | **Dark switch.** Lets the web dashboard read a server's facts, its open candidates and its data overview through the internal API. Off = those routes answer `knowledge_disabled`. See ROLLOUT.md. |
| `INTERNAL_REVIEW_API_ENABLED` | bool | `false` | — | `false` | **Dark switch.** Lets the web dashboard confirm or discard candidates, the same decisions as `/lyvure-pending`. Effective only together with `INTERNAL_KNOWLEDGE_API_ENABLED`. Off = `review_disabled`. See ROLLOUT.md. |
| `BILLING_RENEWAL_GRACE_HOURS` | float | `72.0` | ≥ 0.0, ≤ 720.0 | `72` | How long Pro survives past the paid-through date while a renewal is unconfirmed. |
| `BILLING_PAYMENT_GRACE_DAYS` | float | `7.0` | ≥ 0.0, ≤ 60.0 | `7` | How long Pro survives a failed renewal payment. |
| `BILLING_COMPLIMENTARY_GUILD_IDS` | string | empty | — | empty | Comma-separated guild IDs on Pro without a subscription. |
| `BILLING_DASHBOARD_URL` | string (optional) | unset | — | empty | Absolute URL shown in `/lyvure-plan` and in the Pro refusal. |

### Plans and quotas (Stufe 6a)

`/lyvure-plan notices:true` opts into private usage notices in the selected manager channel. Use `/lyvure-plan notices:false` to disable them.

With `PLAN_TIERS_ENABLED=true`, enforced billing selects the applicable plan. Disabled billing uses Pro limits and starts no trial. Every integer is bounded ≥ 0, ≤ 1,000,000 unless noted; every float rejects NaN and infinity.

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `PLAN_TIERS_ENABLED` | bool | `false` | — | `false` | **Dark switch.** Off uses the earlier Free/Pro gates without tier quotas. On = Free, Pro and Pro Plus with the limits below, the trial and the cost brakes. See ROLLOUT.md, "Plans and quotas (Stufe 6a)". |
| `BILLING_COMPLIMENTARY_PLUS_GUILD_IDS` | string | empty | guild IDs only | empty | Comma-separated guild IDs on Pro Plus without a subscription. Spaces are tolerated; anything else is refused at start. |
| `PLAN_FREE_MONTHLY_ANSWERS` / `PLAN_PRO_MONTHLY_ANSWERS` / `PLAN_PRO_PLUS_MONTHLY_ANSWERS` | int | `100` / `750` / `2500` | as above | same | AI answers per calendar month (UTC): `/lyvure-ask` answers when their paid slot is claimed, plus proactive posts. An in-flight proactive reservation holds capacity until delivery or known failure. An uncertain handoff remains charged through reset. |
| `PLAN_FREE_DAILY_ANSWERS` / `PLAN_PRO_DAILY_ANSWERS` / `PLAN_PRO_PLUS_DAILY_ANSWERS` | int | `10` / `100` / `300` | as above | same | `/lyvure-ask` answers per server per UTC day (replace `ASK_DAILY_CAP_FREE` / `_PRO` while plans are on). |
| `PLAN_FREE_MEMBER_DAILY_ANSWERS` / `PLAN_PRO_MEMBER_DAILY_ANSWERS` / `PLAN_PRO_PLUS_MEMBER_DAILY_ANSWERS` | int | `5` / `20` / `30` | as above | same | `/lyvure-ask` answers per member per UTC day, counted by Discord user ID. |
| `PLAN_FREE_CAPTURE_CHANNELS` / `PLAN_PRO_CAPTURE_CHANNELS` / `PLAN_PRO_PLUS_CAPTURE_CHANNELS` | int (optional) | `2` / unset / unset | ≥ 0, ≤ 10,000; blank = unlimited | `2` / empty / empty | Channels in which automatic fact extraction runs. More channels can stay switched on; only the first N by channel ID run. |
| `PLAN_FREE_CAPTURE_DAILY_BATCHES` / `PLAN_PRO_CAPTURE_DAILY_BATCHES` / `PLAN_PRO_PLUS_CAPTURE_DAILY_BATCHES` | int | `5` / `12` / `35` | as above | same | Extraction batches (up to 20 candidate messages each) per server per UTC day; replace `EXTRACTION_DAILY_CAP` while plans are on. Further batches wait for the next day. |
| `PLAN_FREE_SUPERSESSION_DAILY_HINTS` / `PLAN_PRO_SUPERSESSION_DAILY_HINTS` / `PLAN_PRO_PLUS_SUPERSESSION_DAILY_HINTS` | int | `2` / `3` / `8` | as above | same | Shared extraction and care judge calls per server per UTC day. Replace `SUPERSESSION_DAILY_CAP` while plans are on. |
| `PLAN_FREE_IMPORT_BATCHES_ONCE` | int | `25` | as above | `25` | Batches of older messages Free may import, once per server ID (survives leaving and re-inviting). |
| `PLAN_PRO_IMPORT_MONTHLY_BATCHES` / `PLAN_PRO_PLUS_IMPORT_MONTHLY_BATCHES` | int | `100` / `200` | as above | same | Import batches per calendar month; `BACKFILL_DAILY_CAP` still bounds each day. |
| `PLAN_FREE_FULL_USE_COST_EUR` / `PLAN_PRO_FULL_USE_COST_EUR` / `PLAN_PRO_PLUS_FULL_USE_COST_EUR` | float | one full-use reference per plan | > 0, ≤ 10,000 | commented out | Apply the factor once. Default effective monthly lines in EUR are `0.80` / `3.42` / `10.60`. Remove any copied doubled defaults before rebuilding. |
| `PLAN_COST_BRAKE_FACTOR` | float | `2.0` | ≥ 1, ≤ 100 | `2.0` | A server whose estimated month exceeds this times its plan's full-use cost gets only the fact list until the month ends; one operator alarm per server and month per process. Extraction continues. |
| `PLAN_TYPICAL_COST_ASK_EUR`, `_PROACTIVE_EUR`, `_EXTRACTION_EUR`, `_SUPERSESSION_EUR`, `_IMPORT_EUR` | float | `0.00144`, `0.00120`, `0.00105`, `0.00161`, `0.00105` | ≥ 0, ≤ 1 | same | Typical cost of one call, used only by the monthly cost brake. |
| `PLAN_TRIAL_DAYS` | int | `14` | ≥ 1, ≤ 90 | `14` | Pro limits for a new server whose knowledge base is empty; once per server ID. |
| `PLAN_MESSAGE_PROMPT_CHARS` | int | `1000` | ≥ 100, ≤ 6000 | `1000` | Questions and proactive messages are cut to this many characters, ellipsis included, never inside a character. |
| `PLAN_HELD_QUEUE_DAYS` | int | `7` | ≥ 1, ≤ 30 | `7` | Waiting extraction batches are kept at most this many days of the plan's daily allowance, and nothing older. |
| `PLAN_FREE_REVIEW_PAUSE_DAYS` | int | `14` | ≥ 1, ≤ 365 | `14` | On Free, extraction pauses once a candidate has waited this long with no confirm or discard decision in that time. |
| `FREE_GLOBAL_DAILY_BUDGET_USD` | float | `3.0` | ≥ 0, ≤ 100,000 | `3.0` | Estimated daily spend of all Free servers together (ceiling costs). A Free question that would exceed it gets the fact list until the next UTC day. Paid plans are unaffected. |

The two USD day checks cover all seven ledgers, including optional variants.
The monthly EUR estimate covers the six ledgers with configured rates. Care
shares the supersession rate. Variants have no monthly EUR rate. A proactive
retry increases both cost estimates without adding another delivered answer.
When the monthly and daily lines both apply, the later reset takes priority.
These estimates control admission. Verify actual charges with the provider.

### Data obligations and recovery (6o, 6m)

Replay, memory-only message windows and cleanup of legacy queue bodies
are active on upgrade. The member interface, encryption and scheduled
deletion have separate settings. See [the upgrade and recovery procedure](../DEPLOYMENT.md#privacy-and-recovery-6o-6m).
Keep the latest matching ledger when restoring an older main snapshot.

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `DATABASE_ENCRYPTION_KEY` | secret string (optional) | unset | — | commented out | 64 hex characters for SQLCipher. Migrate both files or use encrypted bootstrap. With a configured key the bot refuses a missing or unreadable main file. The shorter spelling `DB_ENCRYPTION_KEY` is refused. |
| `DELETION_LEDGER_PATH` | string | `data/deletion-ledger.db` | — | `data/deletion-ledger.db` | Separate journal of requests, including pause/resume. A migrated store requires its existing history. |
| `DATA_PURGE_MODE` | `report` / `delete` | `report` | — | `report` | `report` only counts scheduled cleanup. `delete` applies retention at startup and on sweeps, with gateway confirmation for departures. |
| `GUILD_PURGE_GRACE_DAYS` | int | `30` | ≥ 1, ≤ 365 | `30` | Days between leaving a server and purging its data. |
| `DATA_PURGE_CHECK_INTERVAL_SECONDS` | float | `3600.0` | ≥ 60.0, ≤ 86400.0 | `3600` | How often the purge job runs. |
| `PROACTIVE_SIGNAL_RETENTION_DAYS` | int | `90` | ≥ 1, ≤ 3650 | `90` | Age limit for diagnostics. Keep detached current-month escalation charges until the month ends. |
| `ASK_MEMBER_ID_RETENTION_DAYS` | int | `2` | ≥ 1, ≤ 3650 | `2` | Days after which the member ID on `/lyvure-ask` counters is replaced by 0. |
| `ONBOARDING_SEND_RETENTION_DAYS` | int | `30` | ≥ 1, ≤ 3650 | `30` | Retention of the welcome records. |
| `DATA_DELETION_ENABLED` | bool | `false` | — | `false` | **Dark switch.** Registers `/lyvure-forget`, `/lyvure-delete-server-data`, `/lyvure-operator-privacy` and the member's delete button. Requires `PRIVACY_INFO_ENABLED`. |
| `DATA_EXPORT_ENABLED` | bool | `false` | — | `false` | **Dark switch.** Registers `/lyvure-export`. |
| `EXPORT_COOLDOWN_SECONDS` | float | `600.0` | ≥ 60.0, ≤ 86400.0 | `600` | Cooldown between two exports. |
| `PRIVACY_INFO_ENABLED` | bool | `false` | — | `false` | **Dark switch.** Registers private counts and pause/resume in `/lyvure-privacy` and shows the privacy line under answers, the capture notice and the welcome line. Requires `PRIVACY_POLICY_URL` and `PRIVACY_CONTACT`. |
| `PRIVACY_POLICY_URL` | string (optional) | unset | — | commented out (`https://example.org/privacy`) | Absolute https URL of the privacy policy. |
| `PRIVACY_CONTACT` | string (optional) | unset | — | commented out (`privacy@example.org`) | One short line naming the privacy contact. |
| `AI_LABEL_ENABLED` | bool | `false` | — | `false` | **Dark switch.** "🤖 AI-generated" on both answer types. |

### Operational boundaries

- Plan capture trims its held references by age and allowance in both
  modes. In delete mode, also expire idle references on the sweep after
  `PLAN_HELD_QUEUE_DAYS` when tiers are on, expired checkout leases and
  previous UTC welcome-day totals.
  Age out operational call history, post counters, terminal import runs and
  older digest runs after 90 days. Preserve the latest digest state and
  covered window. Age expiry runs on a sweep, so it can lag the cutoff.
- Billing snapshots (including recorded payer IDs), processed events,
  trial and starter-import history,
  the current knowledge base and the independent deletion ledger are durable.
  Keep these under operator review. Report mode alone cannot bound disk use.
- Runtime guards are independent of plan quotas. The bot admits up to 2,048
  concurrent message dispatches and 2,048 pending welcomes (256 per guild).
  Excess arrivals do not reserve a send. The operator gets a capacity alarm.
  Each database admits up to 64 concurrent
  optional variant jobs. At capacity the bot keeps the canonical fact,
  skips enrichment and raises a deduplicated alarm. Deletion cancels
  detached jobs. Shutdown joins jobs before closing the database.
  The temporary capture window holds at most
  2,048 bodies of up to 8,192 characters for the batch window plus a 60-second
  margin. Reads reject expired bodies immediately. The worker and an
  independent local monitor prune the window. Cold reads use at most 20
  fetches per channel and 100 total per sweep. A rate limit or three
  consecutive failures pause cold reads for at least 30 seconds. A longer
  SDK retry delay wins. Warm processing continues and the next sweep rotates
  the starting point. At 65,536 queued references or 1,000,000 signals per server the
  affected table stops admitting rows and raises an alarm. Existing records
  remain. Review the worker and retention before accepting more traffic.
- The vector cache admits up to 64 servers and 128 MiB of estimated data.
  The lexical cache admits up to 256 servers and 64 MiB. These estimates do
  not cap process RSS. Monitor actual memory, storage and WAL growth.
- The monitor samples every 30 seconds. Disk pressure means less than 5%
  or 512 MiB available on either volume. Warnings have per-site cooldowns,
  with separate lifecycle tracking for operator alarms. The bot and web
  keep at most 512 warning sites each. Compose rotates logs and gives the
  bot 60 seconds to stop. HTTP readiness and scheduler alarms are described
  in [monitoring](../DEPLOYMENT.md#monitoring-and-response).

## Web backend settings (`web/.env`)

The web service shares no configuration with the bot. Only two values must
match across the two files: `LYVURE_WEB_DISCORD_BOT_TOKEN` equals the bot's
`DISCORD_TOKEN`, and `LYVURE_WEB_BOT_INTERNAL_API_SECRET` equals the bot's
`INTERNAL_API_SECRET`. Refused values are never echoed into an error
(`hide_input_in_errors`).

### Discord OAuth2 and the bot token

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `LYVURE_WEB_DISCORD_CLIENT_ID` | string | empty | — | empty | The Discord application's OAuth2 client ID. |
| `LYVURE_WEB_DISCORD_CLIENT_SECRET` | secret string | empty | — | empty | Its client secret. |
| `LYVURE_WEB_DISCORD_BOT_TOKEN` | secret string | empty | — | empty | The bot's own token, used only to list the guilds Lyvure is in. |
| `LYVURE_WEB_OAUTH_REDIRECT_URI` | string | `http://localhost:3000/api/auth/callback` | — | `http://localhost:3000/api/auth/callback` | OAuth2 redirect URI; must match the one registered on the application byte for byte. |
| `LYVURE_WEB_POST_LOGIN_REDIRECT_URL` | string | `http://localhost:3000/` | — | `http://localhost:3000/` | Where the browser goes after login. Config only, never a query parameter. |
| `LYVURE_WEB_DISCORD_API_BASE` | string | `https://discord.com/api/v10` | — | commented out (`https://discord.com/api/v10`) | Discord API base URL. |
| `LYVURE_WEB_HTTP_TIMEOUT_SECONDS` | float | `10.0` | > 0 | commented out (`10.0`) | Timeout of every outbound HTTP call. |

### Sessions and cookies

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `LYVURE_WEB_SESSION_COOKIE_SECURE` | bool | `true` | — | commented out (`true`) | `Secure` flag on the session cookie. |
| `LYVURE_WEB_SESSION_COOKIE_SAMESITE` | `lax` / `strict` / `none` | `lax` | — | commented out (`lax`) | `SameSite` of the cookies; `strict` breaks the OAuth2 state check. |
| `LYVURE_WEB_SESSION_COOKIE_NAME` | string | `lyvure_session` | — | commented out (`lyvure_session`) | Session cookie name. |
| `LYVURE_WEB_OAUTH_STATE_COOKIE_NAME` | string | `lyvure_oauth_state` | — | commented out (`lyvure_oauth_state`) | OAuth2 state cookie name. |
| `LYVURE_WEB_SESSION_TTL_SECONDS` | int | `604800` | > 0 | commented out (`604800`) | Session lifetime (sessions are in memory only). |
| `LYVURE_WEB_OAUTH_STATE_TTL_SECONDS` | int | `600` | > 0 | commented out (`600`) | Lifetime of a pending OAuth2 state. |
| `LYVURE_WEB_MAX_SESSIONS` | int | `10000` | > 0 | commented out (`10000`) | Most sessions kept; the oldest is evicted first. |
| `LYVURE_WEB_MAX_PENDING_STATES` | int | `10000` | > 0 | commented out (`10000`) | Most pending OAuth2 states kept. |

### Guild-list caches

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `LYVURE_WEB_BOT_GUILDS_CACHE_TTL_SECONDS` | float | `60.0` | > 0 | commented out (`60`) | How long Lyvure's own guild list is reused. |
| `LYVURE_WEB_BOT_GUILDS_STALE_TOLERANCE_SECONDS` | float | `300.0` | ≥ 0 | commented out (`300`) | How long past that it may be served while a refresh fails. |
| `LYVURE_WEB_USER_GUILDS_CACHE_TTL_SECONDS` | float | `30.0` | > 0 | commented out (`30`) | How long a user's guild list is reused. |
| `LYVURE_WEB_USER_GUILDS_STALE_TOLERANCE_SECONDS` | float | `60.0` | ≥ 0 | commented out (`60`) | How long past that it may be served while a refresh fails. |

### Stripe

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `LYVURE_WEB_STRIPE_SECRET_KEY` | secret string | empty | — | empty | Stripe API key (a restricted test key). A live key refuses to start unless live mode is allowed. |
| `LYVURE_WEB_STRIPE_WEBHOOK_SECRET` | secret string | empty | — | empty | Webhook signing secret; every webhook is verified against it before its body is read. |
| `LYVURE_WEB_STRIPE_PRICES` | string | empty | `plan:interval=price_…`, comma-separated, exactly the four slots `pro:month`, `pro:year`, `pro_plus:month`, `pro_plus:year` | empty | Stufe 6b: the price of every plan and interval. A subscription has a plan only while every item is on that plan's prices at quantity ≥ 1. Checked against Stripe at startup (interval, EUR base, USD option all or none, Pro Plus above Pro). |
| `LYVURE_WEB_STRIPE_PRICE_ID` | string | empty | — | commented out | Phase 4c's single Pro price; read as Pro monthly only while `LYVURE_WEB_STRIPE_PRICES` is empty. If both are set, this must match the configured Pro monthly price. |
| `LYVURE_WEB_STRIPE_FOUNDER_PRICES` | string | empty | `pro:month=…,pro:year=…` only | commented out | Stufe 6b: founder prices for Pro. Off without `LYVURE_WEB_FOUNDER_UNTIL`; both or neither. |
| `LYVURE_WEB_FOUNDER_UNTIL` | ISO 8601 instant with offset | empty | — | commented out | End of the founder window (exclusive). Founder prices are sold only before it; existing founder subscriptions keep their price. |
| `LYVURE_WEB_STRIPE_PRICE_CACHE_TTL_SECONDS` | float | `300.0` | ≥ 10, ≤ 3600 | commented out (`300`) | How long the prices read from Stripe are reused before a refresh. |
| `LYVURE_WEB_STRIPE_PRICE_MAX_AGE_SECONDS` | float | `900.0` | ≥ 10, ≤ 86400 | commented out (`900`) | Oldest price copy still shown while Stripe cannot be read; older, nothing is sold. |
| `LYVURE_WEB_CHECKOUT_SESSION_MINUTES` | int | `30` | ≥ 30, ≤ 1430 | commented out (`30`) | Hosted session and bot lease minimum. The deadline rounds up to the next ten-minute boundary. |
| `LYVURE_WEB_CHECKOUT_INTENT_MAX_ENTRIES` | int | `10000` | ≥ 1, ≤ 1000000 | commented out (`10000`) | Accepted for compatibility. Live checkout leases persist on the bot until activation or expiry. |
| `LYVURE_WEB_STRIPE_PORTAL_CONFIGURATION_ID` | required string | none | `bpc_…` | empty | Dedicated portal checked for this mode, active, no address or subscription edits, payment method management and period-end cancellation enabled. |
| `LYVURE_WEB_STRIPE_MANAGED_PAYMENTS_COUNTRY_BLOCK` | string | `off` | `off`, `test`, `live` | `off` | Operator confirmation of Stripe Support's native country restriction on this account. Only a match with the key mode opens Checkout. Reset to `off` on account change. |
| `LYVURE_WEB_STRIPE_ALLOW_LIVE_MODE` | bool | `false` | — | commented out (`false`) | **Dark switch.** Allows a live Stripe key. |
| `LYVURE_WEB_STRIPE_API_BASE` | string | `https://api.stripe.com` | — | commented out (`https://api.stripe.com`) | Stripe API base URL. |
| `LYVURE_WEB_CHECKOUT_SUCCESS_URL` | string | `http://localhost:3000/?checkout=success` | — | commented out (`http://localhost:3000/?checkout=success`) | Return URL after a completed checkout. |
| `LYVURE_WEB_CHECKOUT_CANCEL_URL` | string | `http://localhost:3000/?checkout=cancelled` | — | commented out (`http://localhost:3000/?checkout=cancelled`) | Return URL after a cancelled checkout. |
| `LYVURE_WEB_BILLING_PORTAL_RETURN_URL` | string | `http://localhost:3000/` | — | commented out (`http://localhost:3000/`) | Return URL from the billing portal. |
| `LYVURE_WEB_STRIPE_RECONCILE_INTERVAL_SECONDS` | float | `21600.0` | ≥ 60.0, ≤ 604800.0 | commented out (`21600`) | How often every subscription is re-fetched from Stripe, independent of webhooks. |

### The bot's internal billing API

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `LYVURE_WEB_BOT_INTERNAL_API_URL` | string | empty | — | `http://lyvure-bot:8081` | URL of the bot's internal billing API. |
| `LYVURE_WEB_BOT_INTERNAL_API_SECRET` | secret string | empty | — | empty | Must equal the bot's `INTERNAL_API_SECRET`. |

### Client address and rate limits

The web process uses different temporary keyed identifiers for each
allowance map. It sweeps inactive entries every minute after both a
full refill period and one quiet minute. Neither login nor logout
replenishes a limit. The configured ceilings and least-recently-used
eviction still apply. The same worker expires sessions, unfinished sign-ins
and user guild lists. Readiness reports cleanup failures and stopped jobs.

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `LYVURE_WEB_TRUSTED_PROXY_ADDRESSES` | string | empty | — | commented out | Peer addresses whose `X-Forwarded-For` is believed (single IPs). `web/docker-compose.yml` sets it. |
| `LYVURE_WEB_RATE_LIMIT_AUTH_BURST` | int | `20` | ≥ 1, ≤ 10000 | commented out (`20`) | Burst of the sign-in / callback / sign-out bucket. |
| `LYVURE_WEB_RATE_LIMIT_AUTH_PER_MINUTE` | float | `10.0` | > 0, ≤ 60000.0 | commented out (`10`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_BILLING_BURST` | int | `6` | ≥ 1, ≤ 10000 | commented out (`6`) | Burst of the checkout / portal bucket. |
| `LYVURE_WEB_RATE_LIMIT_BILLING_PER_MINUTE` | float | `2.0` | > 0, ≤ 60000.0 | commented out (`2`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_WEBHOOK_BURST` | int | `60` | ≥ 1, ≤ 10000 | commented out (`60`) | Burst of the webhook bucket (only failed verifications count). |
| `LYVURE_WEB_RATE_LIMIT_WEBHOOK_PER_MINUTE` | float | `60.0` | > 0, ≤ 60000.0 | commented out (`60`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_GLOBAL_BURST` | int | `60` | ≥ 1, ≤ 10000 | commented out (`60`) | Burst of the bucket for every other route. |
| `LYVURE_WEB_RATE_LIMIT_GLOBAL_PER_MINUTE` | float | `60.0` | > 0, ≤ 60000.0 | commented out (`60`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_MAX_TRACKED_CLIENTS` | int | `10000` | ≥ 1, ≤ 1000000 | commented out (`10000`) | Clients each bucket remembers before forgetting the least recently seen. |
| `LYVURE_WEB_RATE_LIMIT_SETUP_USER_BURST` | int | `10` | ≥ 1, ≤ 10000 | commented out (`10`) | Setup changes one signed-in user may make in a burst. |
| `LYVURE_WEB_RATE_LIMIT_SETUP_USER_PER_MINUTE` | float | `4.0` | > 0, ≤ 60000.0 | commented out (`4`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_SETUP_GUILD_BURST` | int | `10` | ≥ 1, ≤ 10000 | commented out (`10`) | Setup changes one server may receive in a burst, whoever makes them. |
| `LYVURE_WEB_RATE_LIMIT_SETUP_GUILD_PER_MINUTE` | float | `4.0` | > 0, ≤ 60000.0 | commented out (`4`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_SETUP_READ_BURST` | int | `30` | ≥ 1, ≤ 10000 | commented out (`30`) | Setup reads one signed-in user may make in a burst (each is a member lookup by the bot). |
| `LYVURE_WEB_RATE_LIMIT_SETUP_READ_PER_MINUTE` | float | `30.0` | > 0, ≤ 60000.0 | commented out (`30`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_KNOWLEDGE_READ_BURST` | int | `30` | ≥ 1, ≤ 10000 | commented out (`30`) | Knowledge, review-list and data reads one signed-in user may make in a burst (each is a member lookup by the bot). |
| `LYVURE_WEB_RATE_LIMIT_KNOWLEDGE_READ_PER_MINUTE` | float | `30.0` | > 0, ≤ 60000.0 | commented out (`30`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_REVIEW_USER_BURST` | int | `20` | ≥ 1, ≤ 10000 | commented out (`20`) | Candidate decisions one signed-in user may make in a burst. |
| `LYVURE_WEB_RATE_LIMIT_REVIEW_USER_PER_MINUTE` | float | `10.0` | > 0, ≤ 60000.0 | commented out (`10`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_REVIEW_GUILD_BURST` | int | `30` | ≥ 1, ≤ 10000 | commented out (`30`) | Candidate decisions one server may receive in a burst, whoever makes them. |
| `LYVURE_WEB_RATE_LIMIT_REVIEW_GUILD_PER_MINUTE` | float | `15.0` | > 0, ≤ 60000.0 | commented out (`15`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_PLAN_CHANGE_USER_BURST` | int | `4` | ≥ 1, ≤ 10000 | commented out (`4`) | Stufe 6b: plan changes (upgrade, downgrade, take back) one signed-in user may make in a burst. |
| `LYVURE_WEB_RATE_LIMIT_PLAN_CHANGE_USER_PER_MINUTE` | float | `1.0` | > 0, ≤ 60000.0 | commented out (`1.0`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_PLAN_CHANGE_GUILD_BURST` | int | `6` | ≥ 1, ≤ 10000 | commented out (`6`) | Plan changes one server may receive in a burst, whoever makes them. |
| `LYVURE_WEB_RATE_LIMIT_PLAN_CHANGE_GUILD_PER_MINUTE` | float | `2.0` | > 0, ≤ 60000.0 | commented out (`2.0`) | Its refill rate. |
| `LYVURE_WEB_RATE_LIMIT_PLAN_READ_BURST` | int | `20` | ≥ 1, ≤ 10000 | commented out (`20`) | Plan-page reads one signed-in user may make in a burst. |
| `LYVURE_WEB_RATE_LIMIT_PLAN_READ_PER_MINUTE` | float | `20.0` | > 0, ≤ 60000.0 | commented out (`20`) | Its refill rate. |
| `LYVURE_WEB_SETUP_WRITE_PERMISSION_MAX_AGE_SECONDS` | float | `5.0` | > 0, ≤ 30.0 | commented out (`5`) | Permission age limit for web candidate decisions. Setup and billing actions request fresh permission data independently of this setting. |

### Logging

| Variable | Type | Default | Bounds | `.env.example` | Effect |
|---|---|---|---|---|---|
| `LYVURE_WEB_LOG_LEVEL` | string | `INFO` | — | commented out (`INFO`) | Python logging level name. Access events use route categories, method, HTTP version and status without URL parameters or client addresses. |

## Variables read outside the settings classes

| Variable | Read by | Default | Effect |
|---|---|---|---|
| `LYVURE_WEB_HOST` | `lyvure_web.__main__` (`os.environ`) | `0.0.0.0` | Listen address of the web backend. |
| `LYVURE_WEB_PORT` | `lyvure_web.__main__` (`os.environ`) | `8080` | Web listen port. Use one to five decimal digits, 1–65535. |
| `LYVURE_WEB_BACKEND_ORIGIN` | `web/frontend/next.config.mjs`, at build time | `http://127.0.0.1:8080` (the frontend Dockerfile passes `http://backend:8080`) | Where the frontend proxies `/api/*`. Baked into the build. |
| `LYVURE_WEB_FRONTEND_PORT` | `web/docker-compose.yml` only | `3000` | Host port the frontend is published on (`127.0.0.1` only). |
| `DATABASE_ENCRYPTION_NEW_KEY` | `python -m lyvure.db.maintenance rekey` | — | The new key when re-encrypting a file. |
| `LITELLM_MODE` | litellm, set in the bot's `Dockerfile` | `PRODUCTION` in the image | litellm's runtime mode. |

## Deviations between the code and the example files

Checked mechanically: every `Settings` field appears in `.env.example` and every
`WebSettings` field in `web/.env.example` (active or commented out), and
neither example file names a variable the code does not read, except
`LYVURE_WEB_FRONTEND_PORT`, which is a compose variable (above). The variables in
the table above are not in either example file.

Where an **active** line in an example file differs from the code default:

| Variable | Code default | Example file | Why it differs |
|---|---|---|---|
| `LLM_PROVIDER` | unset | `anthropic` | No runtime code reads this setting. |
| `SYNTHESIS_MODEL`, `PROACTIVE_MODEL`, `EXTRACTION_MODEL`, `SUPERSESSION_MODEL`, `VARIANT_MODEL` | unset | `openrouter/anthropic/claude-haiku-4.5` | Model defaults stay unset in code on purpose (a model without a key must not look configured); the example ships the measured choice. |
| `VARIANT_AUDIT_MODEL`, `GROUNDING_CHECK_MODEL` | unset | `openrouter/openai/gpt-4o-mini` | As above. |
| `LYVURE_WEB_BOT_INTERNAL_API_URL` | empty | `http://lyvure-bot:8081` | The example points at the bot's alias on the `lyvure-billing` network. |
