# Features

Everything Aura does is one mechanism (answer from the knowledge model) with four
triggers, plus the tools moderators use to maintain that model and the
operator's tools around it. This page lists every feature with its entry point,
the modules that implement it, the tests that cover it, its status and its
switches. Status is one of:

- **active**: runs with the default configuration (given the Discord intents,
  an LLM key where a model is involved, and a moderator switching it on per
  channel or server where that applies);
- **dark**: finished and tested, but its switch defaults to off
  (see [CONFIGURATION.md](CONFIGURATION.md));
- **retired**: still in the code, used by nothing.

The plan column assumes `BILLING_MODE=enforced`. With tier limits on,
Free includes capture in two channels, onboarding and a one-time starter
import. Pro adds proactive replies and the digest. Pro Plus increases limits.
With `PLAN_TIERS_ENABLED=false`, capture, onboarding and backfill require
legacy Pro. Disabled billing grants Pro access. Tier limits still apply
if enabled. See [configuration](CONFIGURATION.md).

## The four triggers

### 1. Direct query: `/aura-ask`

| | |
|---|---|
| Entry point | `/aura-ask question:` (everyone; 30-second cooldown per member) |
| Modules | `aura.commands.ask`, `aura.retrieval` (hybrid retrieval), `aura.embeddings`, `aura.links_service`, `aura.synthesis`, `aura.grounding`; v2: `aura.answer_contract`, `aura.answer_check`, `aura.answer_card`; ledger `aura.db.ask_state` |
| Tests | `test_ask_command`, `test_ask_cost_bounds`, `test_ask_hybrid_retrieval`, `test_ask_retrieval_settings_and_scale`, `test_ask_settings_and_views`, `test_ask_state`, `test_retrieval_*`, `test_synthesis`, `test_grounding`, `test_link_retrieval`, `test_answer_*` |
| Status | active (legacy format); v2 format dark |
| Switches | `ANSWER_FORMAT`, `ANSWER_LOOK` (Stufe 6d), `ANSWER_CARD_STYLE`, `AI_LABEL_ENABLED`, `PRIVACY_INFO_ENABLED`, `ASK_REQUEST_TIMEOUT_SECONDS` |
| Plan | All tiers. With tier limits on, the UTC daily server/member allowances for `/aura-ask` are 10/5, 100/20 and 300/30. Monthly allowances include proactive posts. |

Every active fact is scored by embedding similarity and by lexical coverage of
the question's words. Qualifying facts (at most five) and their linked facts go
to one synthesis call. A second model (from another vendor, by configuration;
the code does not enforce the vendor) checks the answer against the cited facts
before it is sent. When no fact qualifies, up to three
facts that share words with the question are listed with no model call. Once a
cap is reached, the member gets a free answer listing matching facts with no
model call. At a limit, the list, source links and reset time are private.

In v2, both answer triggers resolve dates against the UTC question time.
`aura.answer_dates` filters active and linked facts before synthesis and
validates each claim against its citations, including clocks from the
requested occurrence (`aura.answer_times`). The independent checker receives
the same calendar and the target language. Unverified gap labels use
a translated notice. `test_answer_dates` and `test_answer_date_paths` cover
scope, time zones, contradictory sources and unsupported dates.

The answer call (either format) has a hard deadline,
`ASK_REQUEST_TIMEOUT_SECONDS` (60 s), enforced with `asyncio.wait_for` because
litellm's timeout is a limit per read (CLAUDE.md, P5c). When it passes, the
asker gets a short private notice; the daily slot stays spent
(`test_ask_deadline`).

### 2. Proactive relief

| | |
|---|---|
| Entry point | every message in a channel where `/aura-config proactive:on` was set |
| Modules | `aura.proactive.listener`, `.gate`, `.question_detector`, `.grace`, `.responder`; ledgers `aura.db.proactive_state`, `aura.db.proactive_signals` |
| Tests | `test_proactive_*`, `test_question_detector`, `test_multi_fact_escalation` |
| Status | active (legacy format); v2 format dark |
| Switches | `PROACTIVE_ANSWER_FORMAT`, `PROACTIVE_REQUEST_TIMEOUT_SECONDS`, `AI_LABEL_ENABLED` |
| Plan | Pro |

Three free gates run first: question-likeness, a fact above
`PROACTIVE_SIMILARITY_THRESHOLD`, and the per-channel cooldown plus per-guild
daily cap. An eligible message then waits a grace period; if another member
writes, or the message is edited or deleted, Aura stays silent. In v2,
obvious asides or attributed bot quotes can be declined locally. The
synthesis result and independent verification determine whether to post.
`/aura-debug-signals` shows the decision trail, including a bounded retry.

### 3. Onboarding

| | |
|---|---|
| Entry point | a member joins (`on_member_join`); configured with `/aura-onboarding channel: enabled:` |
| Modules | `aura.onboarding.listener`, `.builder`, `.formatter`, `.gateway`; `aura.db.onboarding_config`, `aura.db.onboarding_state` |
| Tests | `test_onboarding_*` |
| Status | active |
| Switches | `ONBOARDING_LOOK` (dark card look), `ONBOARDING_FACT_LIMIT`, `ONBOARDING_DAILY_CAP`, `PRIVACY_INFO_ENABLED` |
| Plan | Free with tier limits, otherwise Pro |

Automatic welcomes go to one configured channel. Rules come first, then
current status and other facts. Milestones, expired events and old relative
dates are omitted. The same join and rejoins less than 24 hours apart
share a welcome. A recipient who can still read the channel can request
one updated private copy via `/aura-help welcome_dm:true` while the join
receipt exists. Both attempts use the same UTC daily cap. Failed channel
delivery never sends a DM. No LLM call. Requires Server Members.

### 4. Periodic digest

| | |
|---|---|
| Entry point | background scheduler; configured with `/aura-digest channel: interval: enabled:` |
| Modules | `aura.digest.scheduler`, `.builder`, `.formatter`, `.gateway`, `.intervals`, `aura.db.digest_config`, `aura.db.digest_state`, `aura.db.digest_source` |
| Tests | `test_digest_*` |
| Status | active |
| Switches | `DIGEST_LOOK` (dark card look), `DIGEST_CHECK_INTERVAL_SECONDS`, `DIGEST_CARE_LINE` |
| Plan | Pro, Pro Plus or active trial |

Reports what changed in the knowledge model since the last finished window
(daily, weekly, every 14 days or every 30 days). One catch-up message after
downtime, never one per missed interval. A manager can preview the saved
digest privately with `/aura-digest preview:true` or in web setup. The
asyncio scheduler records handoff before sending. See [rollout](ROLLOUT.md)
for unconfirmed delivery. No LLM call.

## Maintaining the knowledge model

| Feature | Entry point | Modules | Tests | Status | Plan |
|---|---|---|---|---|---|
| Add a fact by hand | message context menu "Add as Aura Fact" (a modal prefilled with the message) | `aura.commands.facts`, `aura.facts_service`, `aura.db.repository` | `test_facts_commands`, `test_facts_service`, `test_repository` | active | Free |
| List facts | `/aura-facts [query]` | `aura.commands.facts` | `test_facts_commands` | active | Free |
| Retire a fact | `/aura-supersede old_fact_id new_fact_id` (asks for confirmation) | `aura.commands.supersede`, `aura.db.repository` | `test_supersede_command` | active | Free |
| Link two facts | `/aura-link`, `/aura-unlink` `fact_a_id fact_b_id` | `aura.commands.links`, `aura.links_service` | `test_link_command`, `test_fact_links`, `test_links_service` | active | Free |
| Automatic extraction | `/aura-config extraction:on` per channel, then every message | `aura.extraction.pipeline`, `.fact_worthiness`, `.distiller`, `.supersession`; `aura.db.extraction_queue`, `extraction_state`, `pending_facts`, `supersession_state` | `test_extraction_*`, `test_distiller`, `test_fact_worthiness`, `test_supersession_*`, `test_p5c_supersession` | active | Free with tier limits, otherwise Pro |
| Extraction verification | a second call per batch | `aura.extraction.verifier`, `.verify_retry` | `test_extraction_verifier`, `test_verify_retry`, `test_extraction_call_retry` | dark (`EXTRACTION_VERIFY_MODEL`) | Free with tier limits, otherwise Pro |
| Review candidates | `/aura-pending` (Confirm / Discard, one at a time; since Stufe 6d a "Next suggestion" button after each decision shows the next one in place, Manage Server checked on every press) | `aura.commands.pending`, `aura.db.pending_facts` | `test_pending_command`, `test_pending_facts` | active | Free |
| Backfill history | `/aura-backfill start / status / pause / cancel` | `aura.backfill.worker`, `.history`, `.gateway`; `aura.db.backfill_runs`, `backfill_state` | `test_backfill_*` | active | Free with tier limits, otherwise Pro |
| Fact variants | generated when a fact becomes active; read by `aura.embeddings` (best of canonical and variants) | `aura.variants_service`, `aura.db.fact_variants`, `aura.db.variant_state` | `test_variants_service`, `test_fact_variants`, `test_variant_state` | active when `VARIANT_AUDIT_MODEL` is set | Free |

Nothing automatic creates or retires a fact: extraction and backfill only stage
candidates, and a supersession judgement is a proposal shown to the moderator.

## Server settings and plans

| Feature | Entry point | Modules | Tests | Status |
|---|---|---|---|---|
| Guided setup | `/aura-setup` (Manage Server, private). Four feature steps and server language, one reviewed save | `aura.setup_flow`, `aura.setup_store`, `aura.commands.setup` | `test_setup_flow`, `test_setup_command`, `test_setup_consistency`, `test_setup_journey` | active, per-feature capability checks |
| Server health | `/aura-health`, setup on the web | `aura.setup_health`, `aura.commands.health`, `aura.setup_api` | `test_setup_health`, `test_setup_journey` | active in Discord, web follows `INTERNAL_SETUP_API_ENABLED` |
| Welcome on join | one message when Aura first joins a server, with a "Set up Aura" button (Manage Server on every click) | `aura.commands.welcome`, `aura.main.on_guild_join` | `test_welcome` | active |
| Help | `/aura-help` (everyone, private): "Start here" first (an admin's three steps, with a "Set up Aura" button that opens `/aura-setup` after the same checks; a member's one), then the commands this deployment registers, by audience | `aura.commands.help` | `test_help_command` | active |
| Channel switches | `/aura-config channel: [proactive:] [extraction:]` | `aura.commands.config`, `aura.db.proactive_channel_config`, `aura.db.extraction_channel_config` | `test_config_command`, `test_channel_config`, `test_extraction_channel_config` | active |
| Plan view and optional private usage notices | `/aura-plan` and its `notices` option | `aura.commands.plan`, `aura.billing` | `test_billing_*`, `test_plan_gate` | active |
| Plan restrictions | setup changes and expert commands | `aura.plans.setup_rules`, `aura.commands.plan` | `test_billing_gating`, `test_plans_plan_and_setup` | active, existing settings survive downgrades |
| Plan enforcement | `aura.billing.plan_gate`, checked by every Pro trigger at run time | `aura.billing.*`, `aura.db.subscriptions` | `test_billing_*`, `test_audit_4c_*`, `test_payment_grace_ordering` | dark (`BILLING_MODE`) |
| Internal billing API | `POST {prefix}/subscriptions/sync-state`, `/subscriptions/apply`, `/guilds/plans`, `/guilds/plan-usage`, `/guilds/billing/authorize`, `/guilds/billing/checkout` | `aura.billing.internal_api`, `aura.billing.apply` | `test_internal_api`, `test_billing_contract` | starts only with `INTERNAL_API_SECRET` |
| Card looks | digest, onboarding, `/aura-plan`, confirmations; since Stufe 6d also the legacy `/aura-ask` and proactive answers (source buttons), all in the brand's symbols and colours | `aura.cards`, `aura.card_delivery`, `aura.commands.notices`, `aura.display_safety`, `aura.glyphs` | `test_cards`, `test_card_looks_wiring`, `test_design_6d` | dark (`*_LOOK`) |

## Data obligations (P7a)

| Feature | Entry point | Modules | Tests | Status |
|---|---|---|---|---|
| Private counts, pause, resume and deletion | `/aura-privacy` (everyone, deletion requires `DATA_DELETION_ENABLED`) | `aura.commands.privacy`, `aura.privacy.requests`, `aura.db.deletion` | `test_privacy_actions`, `test_p7a_commands`, `test_p7a_surface`, `test_data_deletion` | dark (`PRIVACY_INFO_ENABLED`) |
| Delete one fact | `/aura-forget fact_id` | `aura.commands.data_admin` | `test_p7a_commands` | dark (`DATA_DELETION_ENABLED`) |
| Delete a server's data | `/aura-delete-server-data` (confirmed by typing the server name) | `aura.commands.data_admin` | `test_p7a_commands` | dark (`DATA_DELETION_ENABLED`) |
| Export | `/aura-export` (CSV and Markdown) | `aura.commands.data_admin`, `aura.privacy.export` | `test_p7a_commands` | dark (`DATA_EXPORT_ENABLED`) |
| Operator deletions | `/aura-operator-privacy forget-member / forget-server / lookup-authors / status` | `aura.commands.operator_privacy`, `aura.privacy.author_lookup` | `test_operator_privacy_command` | dark (`DATA_DELETION_ENABLED`) |
| Deletion ledger | verify at startup, apply outstanding entries before serving and on each purge tick | `aura.privacy.ledger`, `.history`, `.requests` | `test_deletion_ledger`, `test_privacy_recovery`, `test_privacy_lifecycle` | active |
| Purge job and retention | background task | `aura.privacy.sweeper`, `aura.db.guild_departures` | `test_data_deletion` | runs; deletes only with `DATA_PURGE_MODE=delete` |
| Encryption at rest | SQLCipher, `python -m aura.db.maintenance` | `aura.db.encryption`, `aura.db.maintenance` | `test_database_encryption` | dark (`DATABASE_ENCRYPTION_KEY`) |
| Capture notice, AI label, privacy line | answers, welcome message, channel notice | `aura.privacy.notices`, answer paths | `test_p7a_answer_paths`, `test_p7a_surface` | dark (`PRIVACY_INFO_ENABLED`, `AI_LABEL_ENABLED`) |

## Operator tools

| Feature | Entry point | Modules | Tests | Status |
|---|---|---|---|---|
| Cross-guild budget | every paid call site; `/aura-operator-budget` | `aura.db.cross_guild_budget`, `aura.commands.operator` | `test_cross_guild_budget`, `test_operator_command` | active in `warn` mode; `hard` is opt-in |
| Card preview | `/aura-operator-preview [style]` (invented facts, no model call) | `aura.commands.operator`, `aura.commands.preview_samples` | `test_operator_command`, `test_operator_preview_locales` | active (needs `OPERATOR_DISCORD_USER_ID`) |
| Liveness | `/ping` | `aura.main.create_client` | only its texts (`test_i18n`) | active |
| Key-refusal alarm | logged and shown in `/aura-operator-budget` | `aura.llm_failures` | `test_llm_failures` | active |

## Web interface

A separate service in `web/` (FastAPI backend, Next.js frontend). It opens no
database and imports nothing from `src/aura`.

| Feature | Route | Modules | Tests | Status |
|---|---|---|---|---|
| Discord login | `GET /api/auth/login`, `GET /api/auth/callback`, `POST /api/auth/logout` | `aura_web.routes.auth`, `aura_web.sessions` | `test_oauth_flow`, `test_sessions`, `test_session_refresh` | deployed |
| Dashboard data | `GET /api/me`, `GET /api/guilds`, `GET /api/health` | `aura_web.routes.dashboard`, `aura_web.guild_selection`, `aura_web.bot_guilds`, `aura_web.user_guilds` | `test_dashboard_routes`, `test_guild_selection`, `test_permissions` | deployed |
| Billing | `GET /api/billing/guilds`, `POST /api/billing/checkout`, `POST /api/billing/portal` | `aura_web.routes.billing`, `aura_web.stripe_api`, `aura_web.bot_billing` | `test_billing_routes`, `test_stripe_api` | built; test mode only unless `AURA_WEB_STRIPE_ALLOW_LIVE_MODE` |
| Plan page and changes | `GET /api/billing/guilds/{id}/plan`, `POST /api/billing/plan/{upgrade,downgrade,downgrade/cancel}` | `aura_web.routes.plans`, `aura_web.stripe_schedules`, `aura_web.price_book` | `test_plans_web_6b`, `test_billing_journey`, `test_frontend_plan` | bot plan rules and payment state |
| Stripe webhook and reconciliation | `POST /api/stripe/webhook`; a periodic re-fetch | `aura_web.routes.stripe_webhook`, `aura_web.stripe_events`, `aura_web.billing_sync` | `test_stripe_webhook`, `test_billing_sync` | built |
| Rate limits and client address | every route | `aura_web.rate_limit`, `aura_web.client_address` | `test_rate_limit`, `test_client_address` | deployed |
| Web setup | `GET /api/setup/guilds?summary=true`, `GET /api/setup/guilds/{id}`, `POST /api/setup/guilds/{id}/apply` | `aura_web.routes.setup`, `aura_web.bot_setup`, `aura.setup_api` (`overview`, `state`, `apply`) | `test_setup_routes`, `test_setup_units`, `test_frontend_setup`, `test_setup_api`, `test_web_setup_changes_parity` | dark until `INTERNAL_SETUP_API_ENABLED=true` |
| Knowledge, review and data in the web (Stufe 5) | `GET /api/knowledge/guilds/{id}/facts`, `.../facts/{fact_id}`, `.../candidates`, `.../data`; `POST .../candidates/{pid}/confirm`, `.../discard`; bot: `/internal/v1/guilds/knowledge/{facts,fact,data}`, `/internal/v1/guilds/review/{candidates,confirm,discard}` | `aura_web.routes.knowledge`, `aura_web.bot_knowledge`, `aura_web.guild_access`; `aura.knowledge_api`, `aura.internal_access` | `test_knowledge_routes`, `test_frontend_knowledge`; `tests/test_knowledge_api.py`, `tests/test_knowledge_contract.py` | built; reads dark until `INTERNAL_KNOWLEDGE_API_ENABLED=true`, decisions until `INTERNAL_REVIEW_API_ENABLED=true` as well |
| Frontend | `/` (dashboard), `/setup` (overview, and per server: setup, knowledge, review, data), nine locales | `web/frontend/app`, `web/frontend/components`, `web/frontend/lib` | `test_frontend_i18n`, `test_frontend_setup`, `test_frontend_knowledge`, `test_deploy_artifacts` | `/` deployed; `/setup` new |

"Deployed" is taken from DEPLOYMENT.md and CLAUDE.md; it was not checked
against the live server (unverified).

## Retired or unused

- `PROACTIVE_CONFIDENCE_GAP`: retired in Phase 2b-4, still read and validated.
- `LLM_PROVIDER`: read and validated, read by no runtime code.
- Candidates for removal are listed in [STATUS.md](STATUS.md#unused-code-candidates).
