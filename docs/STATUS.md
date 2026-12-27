# Project status

## Stage 7 · Discord foundation and Managed Payments (7e.5 based on #44, `245c9af`)

- The operator completed **7a** in the Discord Developer Portal. The new
  team owns the branded application. The test application remains in use.
  Switching credentials, inviting the bot and syncing commands belong to
  the later cutover. Public indexing stays disabled.
- **7e.1** settled the contract with Stripe. The request to activate the
  native sandbox country restriction is pending. Live requires a second
  confirmation. Checkout defaults to closed.
- **7e.2** adds Managed Payments Checkout on `2026-08-26.dahlia`, validated
  service invoices and persistent paid periods for standard and managed
  subscriptions. Open first invoices earn zero grace. An unpaid renewal
  cannot move the paid end or restart the 72-hour or seven-day clocks.
  Pending upgrades keep the paid tier. The future sandbox harness uses
  hosted Checkout and a local Discord fixture.
- **7e.3** checks the actual dedicated portal configuration on every visit.
  Billing country warnings from subscription reads and customer updates are
  diagnostic only. Address changes via Link can go unreported.
- **7e.4** covers all nine locales, offline acceptance and the
  [operator checklist](../DEPLOYMENT.md#managed-payments-verification-7e6).
  The scope excludes real payments, sandbox changes and production rollout.
- **7e.5 complete.** The [6p triage and load trace](REHEARSAL.md#7e5-triage)
  reproduce HTTP 503 under CPU contention on both drivers. Keep the existing
  timeouts and run the heavy acceptance suites separately. Repeat the
  capacity check on the target host before expanding beta.
  Discord and the dashboard now show the 72-hour deadline from the paid
  boundary even when Stripe advances the period. The seven-day failure
  window, zero initial grace and all access limits are unchanged.
  Trial or operator access can coexist with a payment notice. Only the
  payer sees upgrade and schedule details. The dashboard links to billing
  support even without a manageable server. Verify mailbox delivery before beta.
- **Next is 7e.6.** Follow the [sandbox checklist](../DEPLOYMENT.md#managed-payments-verification-7e6)
  after merge, written country-block confirmation and operator approval.
  Recheck the dedicated portal, tax codes, inclusive prices and endpoint
  migration from 13 to 17 events. Final tax classification and legal pages
  remain with the operator in **7b**.

## Run 4 · Integrated rehearsal (6p) on the branch based on `9b0bb7c` (#37)

### Reproduced locally

- [The 6p suite](ROLLOUT.md#run-4--integrated-rehearsal) runs twenty synthetic
  guilds through nine locales and four tiers on SQLite and SQLCipher.
  Discord, OAuth, Stripe and model calls are doubles. The bot writer, HTTP
  listener, signed test events, deadlines, calendars and quotas are real.
  Both v2 answer paths process member questions. The controls compare
  sources, tenant markers, deliveries, queues and durable receipts.
- Daily admission checks also compare the writer's transactional temporary
  charge totals with the authoritative ledgers. Rebuilding the totals has
  a cold cost. Live capture tracks the enabled channel generation. Durable
  references can outlast the in-memory text window. Expired, deleted or
  unreadable source messages cannot be assumed recoverable.
- The continuous run uses `DATA_PURGE_MODE=delete` on disposable stores.
  After the history boundary it checks the exact surviving direct calls
  against the simulated days. The default `report` mode does not perform
  this cleanup. Facts, review history, event receipts and the deletion
  ledger need separate capacity planning. The run does not cap total disk
  use or authorize a retention policy.
- The pressure run distinguishes refused intake from work already accepted.
  The fixed suite checks coalesced alerts, daily recovery, locked storage,
  outages and readiness. Child processes stop on SIGTERM and SIGKILL with
  work outstanding. Unknown handoffs must not be blindly repeated. This
  can withhold an uncertain delivery.
- A paused online copy overlapped capture, member erasure and departure
  cleanup. Replaying a verified newer ledger over the older main removed
  synthetic markers on both drivers. A separate local upgrade from #37
  kept the data across three opens and a subsequent restore drill. Recovery
  still needs a trusted newest ledger and reconciliation of later changes.
- The standalone bot collects and freezes preloaded dependencies before
  it constructs clients. New application cycles remain collectible. Closed
  HTTP listeners release their services. A single thread runs each local
  model computation. At most four gateway inferences share the executor,
  leaving room for direct queries and service work. The embedding model
  and plan limits stay the same.
- Vector and summary reads yield between pages. Cold readers share
  index builds. Aligned searches keep word scores in arrays. A bounded
  word index can still fit when its vector matrix does not. A write revokes
  both. Dashboard inventory counts and settings share one revision.
  Sparse links and bounded pair ranking reduce archive work. Large
  cold guilds can still delay other requests. Two care readers per bot
  connection may hold archive work until their ranking workers finish.
  See the [measurements and operating limits](REHEARSAL.md).

### Answer and release limits

- A separately authorized provider exercise on synthetic messages found
  that parallel schedules could collapse into one report. Review now
  distinguishes explicit corrections from equivalent wording at different
  hours. The check groups matching wording in one channel and UTC day within
  a capture batch. Different wording and intent still need independent
  verification and human review.
- The v2 paths distinguish event times from signup deadlines and availability,
  recognize additional informal day references and require a clear
  subject. Focused reruns improved ambiguous cases. A finite sample
  cannot guarantee zero
  errors. Some valid details never reach review, and some correct questions
  still end in abstention or a truncated model response. Do not lower
  thresholds or approve a model change on this evidence alone.
- **Still open.** Complete the [operator rollout](ROLLOUT.md), native-language
  review, controlled beta, independent recovery and billing checks, and
  [stage 7](ROADMAP.md#stage-7--fixed-decisions-and-release-gates). This branch does not
  enable payments, change plan allowances or authorize launch.

## Run 3 · Merged in #37

### End-to-end privacy (6o)

- `/lyvure-privacy` shows private per-server counts and pause/resume controls
  with privacy information enabled. Deletion is a separate switch. A pause
  keeps existing knowledge. Resuming admits only new automatic input.
  Direct requests and deliberate moderator actions remain separate.
  The private summary separates retained payer records and applicable
  recovery entries from ordinary records. It gives counts, without reading
  message bodies or exposing billing identifiers.
- Live capture uses bounded memory and durable source references. Database
  triggers keep the two legacy text fields empty on both new and upgraded
  stores. Cold reads require access to the unchanged message. The bot checks
  withdrawal before admission and staging, retires derived indexes, cancels
  affected work and rechecks snapshots before handoff. An accepted Discord post, a
  downloaded file or a request already sent to a provider cannot be recalled.
- Explicit erasures commit an intent in the separate ledger, update the main
  store, verify the WAL checkpoint and advance the applied prefix. Startup
  and subsequent sweeps replay missing effects in order, even in report mode.
  A replay error suspends ordinary database operations until a successful
  replay. The monitor retries locally.
  Tests cover interruption, an older main snapshot and repeat startups on
  SQLite and SQLCipher. Restoring an old ledger too can lose later requests.
- Automatic server purge needs delete mode, an expired departure and a
  ready gateway confirming continued absence. Returning clears the mark.
  Purges preserve billing and event records, trial/import history and the
  deletion ledger. Ledger references and diagnostic tags are sensitive.
  A later author lookup and member request replay in either order, even
  against a snapshot predating attribution. No replay can infer references
  missing from both the snapshot and pre-upgrade history. Unknown authors
  and personal information in other people's facts require review.
  Logical erasure cannot guarantee physical media sanitization.
- Both services reduce logged data to operational events. The dashboard
  explains retention and separate switches. Bot and web catalogue checks
  cover all nine locales. Updated privacy notices, controls, counts and data
  explanations still need native review, including English and German.

### Operation and recovery (6m)

- `lyvure.db.maintenance` supports encrypted bootstrap, verified paired backup
  during writes, independent ledger verification and staged restoration
  against a trusted head. The bot and recovery tool use the same schema
  sequence. Check [the first upgrade](../DEPLOYMENT.md#first-upgrade-from-36)
  before replacing an older image.
- A local upgrade drill created synthetic stores with the code at `4354515`.
  It covered a completed request, an interrupted request, legacy queued
  text, two restarts and a later erasure replayed over an older snapshot
  on both SQLite and SQLCipher. The maintenance CLI also verified encrypted
  bootstrap, conversion, key rotation and staged recovery with disposable keys.
- Bot readiness checks the gateway, long-running workers, write capacity
  and journal checkpoint. Web liveness stays local. Readiness also reflects
  web worker liveness, local cleanup and the last Stripe reconciliation pass.
  Repeated errors coalesce. Low disk space and capacity limits raise
  operator events. SIGTERM stops intake and joins tracked work before
  closing storage.
- Exercise both tracks with `python scripts/privacy_acceptance.py` and
  `python scripts/ops_acceptance.py`. Fixtures are synthetic. Database,
  process signals and caches are real. Remote services are doubles.
- **Operator checks remain open.** Verify image rollout, key escrow, backup
  retention and freshness, off-host restore, monitoring delivery, external
  settings and incident procedures. A main snapshot cannot recover ordinary
  changes or delivery receipts made after it. Review these before cutover.
- **Stage 7 remains open.** Approve the imprint, GDPR privacy information,
  processing agreements, data subject procedures, provider terms and lawful
  retention periods. No technical check is legal sign-off.

## Run 2 · Merged in #36

### Digest (6k)

- The scheduler reads due windows together. One indexed statement reads
  each period's changes and optional care count. One read inside the claim
  transaction rechecks those inputs and the settings together. The bot also
  checks plan access again before handing off to Discord. An empty interval
  advances the cursor. A care count alone never creates a message.
- `/lyvure-digest preview:true` and the saved dashboard preview use the delivery
  renderer without claiming a window. The dashboard displays the content and
  sources. The Discord client controls the final layout.
- An interrupted handoff can lose one delivery. The bot records uncertainty
  and skips automatic replay. A definite refusal keeps the window open.
  Check `/lyvure-health` or the server check in the dashboard.
- `python scripts/benchmark_summaries.py` measures SQL count, elapsed time
  and event-loop delay. It compares immediate sends with a simulated 20 ms
  delay per digest, and exercises 100 arrivals against 2,000 rules.

### Onboarding (6l)

- Automatic welcomes use the configured channel. One active selection per
  burst is refreshed on knowledge changes and UTC rollover. Each reservation
  rechecks the selected facts. Rules precede current status and other facts.
  Queued joins can share one failed channel lookup. A new arrival or a
  settings change allows a fresh lookup immediately.
- Rapid rejoins share a welcome. A recipient can request one updated DM via
  `/lyvure-help welcome_dm:true` after an acknowledged welcome while the join
  receipt exists and the channel remains readable. Both routes consume the
  same UTC daily allowance. Member erasure cannot refund it.
- Both summaries are model-free. The two looks share safe text boundaries,
  source handling and omission counts. A placeholder alone never triggers
  a post. Setup and health name missing permissions.

### Nine languages (6n)

- The word index handles unsegmented Japanese and Korean, folded Latin
  matching and multiple requests. All active facts participate in ranking.
  Only the final selections are copied. Calendar checks distinguish ages,
  dates, releases and times. A repeating schedule can have a last day.
  Welcomes and v2 answers respect recognized end dates. A weekday in a
  named week follows the original message clock, including across New Year.
  See [calendar conventions](CONFIGURATION.md#languages).
- The independent v2 check also evaluates language. Unverified gap labels
  fall back to a translated notice. Both paths check for a time or item
  request answered with an unrelated detail. Proactive v2 also filters
  recognizable expressions of disbelief and attributed bot quotes.
- Capture keeps the source language. The GLM 5.3 Flash verifier checks the
  expected structured response. The replacement judge distinguishes
  explicit absence from a proposed change.
- The [offline checks](ROADMAP.md) cover both storage engines, synthetic
  Discord and web journeys, catalogue parity and multilingual retrieval.
  Separate provider samples used invented data. Short unaccented questions,
  cross-language retrieval and fine distinctions between necessary and
  sufficient conditions remain review cases. Keep native sign-off open for
  all changed bot and web strings, including English and German.
- Native reviewers should check command descriptions, summary permissions,
  private copies, the privacy line, delivery warnings, preview states,
  language selection, mixed-language questions and the partial-answer notice.

## Run 1 · Merged in #35

### Calendar evidence (6g.1)

Both v2 answer paths supply the UTC question time to synthesis and checking.
`lyvure.answer_dates` resolves relative facts at their source message, selects
eligible evidence before a paid call and checks the dates and numeric times
of cited statements. A shared time needs a witness for each named day.
A description such as “in the evening” cannot supply a numeric start time.
Care and answers separate explicit version labels from dot dates. A different
release cannot establish a fix. An explicit family such as 2.x can cover 2.5.
Daytime and all-day availability need evidence for the requested period.
Missing evidence gives an explicit gap in `/lyvure-ask` and silence in chat.
Legacy formats keep their contract.
The grammar is bounded. Exceptions, ambiguous dates and unanchored alternating
weeks can reduce recall. A passing sample cannot prove zero future errors.

### Billing and quotas (6i)

- `python scripts/billing_acceptance.py` exercises web, bot, a synthetic
  provider clock and both SQLite and SQLCipher. Checkout reservations survive
  web restarts and expire with the hosted session. The portal requires the
  manager who paid.
- A declined upgrade leaves the current tier intact. A paid upgrade requests
  immediate sync. Proration does not replace the period payment record.
  A partially created downgrade can be resumed or cleared. Recovery uses
  the oldest open subscription period and can outlast access.
- The monthly EUR estimate applies one factor. Daily USD checks include the
  requested slot. Direct claims and proactive handoffs share one UTC monthly
  allowance. Known failed posts release their slot. An uncertain handoff
  holds capacity until reset. Private usage notices are opt-in.
- `/lyvure-plan` distinguishes queued messages from suggestions for review.
  Existing facts and settings survive a plan change. See the [limits and
  migration notes](CONFIGURATION.md).

### Setup and administration (6j)

- `python scripts/setup_acceptance.py` runs invite, Discord and dashboard
  setup, first fact, first answers, denial and recovery with local doubles.
  Both surfaces recheck access and revision before applying one transaction.
- `/lyvure-health` and the web dashboard explain missing channels, permissions,
  intents, language fallback, first steps, plan restrictions and pauses.
  Unknown health is separate from readiness. `/lyvure-debug-signals` adds
  delivery reasons. `python scripts/benchmark_setup.py` measures query counts,
  latency and event-loop delay on synthetic servers.
- Automatic summaries can use a server language override. Interactive
  controls use the caller’s locale. See the [language rules](CONFIGURATION.md)
  for v2 answers.

### Operator and release work

Follow [rollout](ROLLOUT.md) and [deployment](../DEPLOYMENT.md) before
enabling changes. Verify application intents, actual Discord delivery,
provider configuration, customer support for former managers, billing
emails and recovery in a test deployment. No live settings or launch
approval follow from these checks. Review the [integrated rehearsal](ROLLOUT.md#run-4--integrated-rehearsal)
and the [stage 7 gates](ROADMAP.md#stage-7--fixed-decisions-and-release-gates).

---

The dated checkpoints below describe their own revisions. Commands, counts,
limits and open items in this archive may have been superseded above.

## Baseline (2026-12-16, `main` at `b8b5d6b`)

Measured in a fresh Python 3.13.18 virtual environment with every requirement
file installed at the newest versions their floors allow, and Node 22.23.5 /
npm 10.9.9 for the frontend.

| Check | Result |
|---|---|
| `pytest -q` | 5724 passed, 8 skipped, 1 failed, in 213 s |
| `ruff check .` | clean |
| `ruff format --check .` | clean (371 files) |
| `mypy` | clean, 141 source files |
| `npm run typecheck` (`web/frontend`) | clean |
| `npm run build` (`web/frontend`) | succeeds (Next.js 16.3.5, Turbopack) |

The one failure is
`tests/test_database_encryption.py::TestBackupAndRotation::test_an_unreadable_location_is_not_reported_as_a_wrong_key`.
It removes read permission from a file and expects opening it to fail; the
check environment runs as root, and root ignores file permissions.

No secrets, `.env` files or databases are tracked (`git ls-files`): `data/`
holds only `.gitkeep`.

## After this pull request (2026-12-16)

Same environment as the baseline, at the end of `chore/state-cleanup-docs`.

| Check | Result |
|---|---|
| `pytest -q` | 5754 passed, 9 skipped, 0 failed, in 203 s |
| `ruff check .` / `ruff format --check .` | clean |
| `mypy` | clean, 141 source files |
| `npm run typecheck` / `npm run build` | clean / succeeds (Next.js 16.5.2) |

The 30 new tests cover blank optional settings and `/aura-operator-privacy`;
the ninth skip is the root-only skip above. Slash commands, settings and
defaults, the web backend's OpenAPI schema, the internal API constants, every
locale key set, the database schema and every prompt and classic message were
compared with the baseline after every step and are unchanged.

## Website (2026-12-16)

The web frontend has a landing page and a design system
([DESIGN.md](DESIGN.md)). `/` shows the landing page to visitors and the
dashboard (servers, plans, billing actions) once signed in; the backend's
redirect targets are unchanged. Every text is translated into the nine
locales; the seven translations other than English and German are drafts
that need a native speaker's review.

Open before a public launch:

- **TODO: bot-invite link.** The repository has no invite URL, so every call
  to action on the landing page starts the dashboard's Discord login instead.
- **TODO: legal texts.** Privacy policy, terms and imprint are not written;
  the footer links none of them yet. They are required before launch.
- **Pricing update (7e.5).** The landing page describes Free, Pro and
  Pro Plus. Signed-in users see configured amounts. Verify inclusive
  consumer prices, currency options and the hosted total before launch.
- **Licence.** AGPL-3.0-only (2026-12-16); the name, logo and images are
  excluded. Since Stufe 4b the privacy section and the footer say so.

Security ([SECURITY.md](SECURITY.md) has the model and its deliberate limits):

- GitHub private vulnerability reporting is enabled (checked through the
  GitHub API on 2026-12-16); SECURITY.md sends reporters there.

### Not yet security-tested

The web stack was tested locally against stand-ins for Discord, Stripe and
the bot. These areas were not:

- the bot process itself (gateway events, model calls, extraction, deletion,
  encryption at rest), apart from a review of its internal billing API;
- the production deployment: Caddy, TLS, the VPS, Docker at runtime (the
  Dockerfiles, compose files and Caddyfile were only read);
- real Discord and Stripe behaviour, including Stripe's own retries and
  event ordering in live mode;
- floods from many addresses at once, load above 200 concurrent clients or
  longer than two minutes, and memory over days;
- browsers other than Chromium, and the error pages under a real rendering
  failure;
- the base images and system packages (only Python and npm dependencies were
  audited).

The setup assistant, the welcome message, `/aura-help` and the `/aura-ask`
deadline were attacked locally against stand-ins for Discord, the database
and the model (permissions on every click, other members and servers,
replays, forged values, timeouts, concurrency, failures, logs, memory). Not
tested for them:

- real Discord behaviour: how clients render the screens, how Discord
  handles a stale or forged component on an ephemeral message, the
  persistent button after a real restart, and the global command sync;
- real rate limits when many members click at once, and a server with the
  full 500 channels on a real database file over time;
- two admins configuring the same feature at the same moment: each write is
  whole, and the later one wins, as with the existing commands;
- the seven translations other than English and German, which are drafts.

The Stufe 6d views were checked locally against stand-ins: every new look
and screen in all nine languages against Discord's limits, hostile member
text, and the web pages in headless Chromium at 360, 768 and 1440 px with and
without reduced motion. Not tested: how real Discord clients (desktop,
mobile, light theme) render the new cards and symbols, real screen readers,
and browsers other than Chromium.

The Stufe 6e web redesign was attacked locally against the stand-ins for
Discord, Stripe and the bot, in headless Chromium with every other host
blocked: hostile server names and facts (markup, `javascript:`, bidirectional
and zero-width characters, 120-character names), 0, 1, 6 and 220 servers and
139 facts, a broken server icon, the bot answering 500 or switched off,
billing down, slow answers cut off by navigation and the back button, double
clicks on a decision (one request), a session expiring mid-decision, path and
query tricks, all nine languages at 320 px, the keyboard order with reduced
motion, idle CPU and network with a four-times slower CPU, and the frontend
image built and started against the stand-ins. Not tested: real screen
readers, browsers other than Chromium, real Discord icons and the production
Caddy in front of the new pages.

Web setup (Stufe 4) was attacked locally against stand-ins for Discord and the
bot and against the real bot routes on a temporary database (permissions on
every request, revoked rights, forged and oversized bodies, cross-site
requests, stale revisions, concurrent changes, bot outages and timeouts,
logs). Not tested: the production deployment, real Discord permission
answers and their caching delays, real Caddy, and browsers other than
Chromium.

## Setup assistant (2026-12-16)

Aura can now be set up without knowing its commands:

- **`/aura-setup`** (Manage Server, private) walks through four steps --
  channels Aura learns from, the digest, the onboarding message, proactive
  relief -- prefilled with the current settings, and shows one summary before
  anything is written. Nothing is switched on that the summary did not list.
  Channels Aura cannot read or post in are refused with the missing permission
  named. Switching on is checked against the plan once, for all changes.
- **A welcome message** when Aura first joins a server: what Aura does, that
  it learns nothing until a moderator switches channels on, and a "Set up
  Aura" button that only members with Manage Server can use.
- **`/aura-help`** lists the commands this deployment registers, by audience.
- **`/aura-ask` has a hard deadline** on its answer call
  (`ASK_REQUEST_TIMEOUT_SECONDS`, 60 s).
- **[ROLLOUT.md](ROLLOUT.md)** is the operator's guide to switching the dark
  features on.

All new texts exist in the nine locales; the seven translations other than
English and German are drafts that need a native speaker's review.

## Setting a server up from the web (Stufe 4, 2026-12-16)

Admins can set a server up on the website with the same four settings and
rules as `/aura-setup`:

- **`/setup`** lists every server the user may manage (Manage Server or
  Administrator), whether Aura is in it, its plan and how many of the four
  features are on. A server without Aura gets a neutral hint; there is no
  invite link until the operator sets `BOT_INVITE_URL` in
  `web/frontend/lib/site.ts`.
- **`/setup?guild=<id>`** shows the four settings prefilled, the channels
  with what stops Aura in each, a review list worded like the wizard's
  summary, one Apply and the result per change. A change made elsewhere in
  the meantime is detected; the page reloads and keeps the admin's edits.
- **The bot does the work** (`aura.setup_api`): same functions as the
  wizard, its own permission check per request, a per-server lock, a revision
  check, logs without IDs or names.
- **Dark:** `INTERNAL_SETUP_API_ENABLED=false` by default; ROLLOUT.md has the
  order for switching it on.

Not in this stage: editing facts (Stufe 5), a real invite link, native-speaker
review of the seven draft translations of the new texts.

## Design polish (Stufe 4b, 2026-12-17)

- **Images load in production.** The frontend image never contained
  `public/` (Next's `standalone` output leaves it out), so every `/images/*`
  request answered 404. The Dockerfile now copies it; a test keeps it so and
  checks that every referenced image exists at its declared size. Brand
  images are cached for a day with revalidation.
- **Every brand image is used:** `hero-3d` is the wide-screen hero,
  `hero-flat` the narrow one; `trust/self-hosting` illustrates the licence
  block in the privacy section (docs/brand/IMAGE-MAPPING.md).
- **Motion** ([DESIGN.md](DESIGN.md), "Motion"): the hero's knowledge-chain
  scene, numbered sections that fade in once, gold hairlines on hover and
  focus, entrances on the 404, error, setup and dashboard views. Only
  `opacity` and `transform`; reduced motion turns all of it off.
- **Dashboard:** the servers are a card grid with a presence mark, plan badge
  and Set up as the main action, placeholder cards while loading, and a
  filter from nine servers on.
- **Unchanged:** the CSP and every other security header (pinned by a test),
  the backend, the bot, every setting and route.

Open: native-speaker review of the new texts in seven languages; the hero
scene and the dashboard were checked in headless Chromium only.

## Knowledge, review and data in the web (Stufe 5, 2026-12-17)

Inside one server the dashboard has four areas: Setup, Knowledge, Review,
Data.

- **Knowledge** (read only): facts with status, sentence, kind, dates and an
  "Open in Discord" link; filter current / replaced / all, a search, pages of
  25; per fact its replacement history and linked facts.
- **Review**: one open candidate at a time beside the most similar fact and
  the model's reason; confirm or discard with the same functions as
  `/aura-pending`. A contradiction is framed in red and needs a second step,
  and the bot refuses it otherwise (stricter than the command).
- **Data** (overview only): counts, what a fact is made of, the Discord
  commands for deleting and exporting, what happens when Aura leaves, the
  retention periods. Nothing is deleted or exported from the web.
- **The bot does the work** (`aura.knowledge_api`): its own permission check
  per request, bounded queries, no member IDs or original texts in answers,
  logs without IDs.
- **Dark:** `INTERNAL_KNOWLEDGE_API_ENABLED=false` and
  `INTERNAL_REVIEW_API_ENABLED=false` by default; ROLLOUT.md has the order.

Not in this stage: editing, superseding or linking facts on the web, deletion
or export on the web (until the legal texts exist), native-speaker review of
the seven draft translations of the new texts.

## Plans and quotas (Stufe 6a, 2026-12-17)

Three plans in the bot, dark behind `PLAN_TIERS_ENABLED` (default `false`,
effective only with `BILLING_MODE=enforced`); nothing Stripe, nothing web.

- **Plans:** Free, Pro, Pro Plus (Pro Plus = Pro's features with bigger
  limits; operator list `BILLING_COMPLIMENTARY_PLUS_GUILD_IDS`). Every limit is
  a setting (CONFIGURATION.md, "Plans and quotas (Stufe 6a)").
- **Monthly AI answers** (100 / 750 / 2,500): `/aura-ask` answers when the paid
  slot is claimed, proactive answers when posted. At the limit `/aura-ask`
  gives the free fact list with the reset date; proactive relief pauses
  silently. `/aura-plan` shows plan, basis, use and reset dates.
- **Capture:** Free runs in 2 channels (first by channel ID; more stay
  switched on), fair use per day in batches, batches over the day wait in a
  bounded queue (7 days at most), Free pauses after 14 days without a review
  decision. One import of older messages per server ID on Free, monthly on Pro
  and Pro Plus.
- **Trial:** 14 days of Pro for a new server with an empty knowledge base, once
  per server ID (`guild_trials`, kept by every deletion rule).
- **Cost brakes:** the cross-guild estimator uses ceiling costs; a Free-wide
  daily budget (`FREE_GLOBAL_DAILY_BUDGET_USD`); a monthly brake per server at
  twice its plan's full-use cost with one operator alarm.
- **Checks on this branch:** `pytest -q` 7260 passed, 9 skipped, 8 failed (the
  same order-dependent web log tests as on `main`, green alone); 208 new tests
  in `tests/test_plans_*.py`; `ruff` clean; `mypy` clean, 172 source files.

Not in this stage (6b and later): Stripe prices, the web's plan texts,
double-payment protection, Discord subscriptions, top-ups,
fact export, 80 %/100 % notices; native-speaker review of the seven draft
translations of the new texts.

## Plans in Stripe and the web (Stufe 6b, 2026-12-17)

Stripe (test mode) and the web for the three plans of Stufe 6a. Nothing is
switched on: `BILLING_MODE` stays `disabled`, live keys stay locked,
`PLAN_TIERS_ENABLED` stays `false`.

- **Prices:** `AURA_WEB_STRIPE_PRICES` names Pro and Pro Plus, monthly and
  yearly; optional founder prices for Pro inside `AURA_WEB_FOUNDER_UNTIL`.
  Checked against Stripe at startup; amounts read from Stripe only.
- **Web:** a "Plan" page per server (plan, month usage, the offers, buy,
  upgrade now with proration, downgrade at the period end, take a downgrade
  back, cancel in the portal). The browser sends plan and interval, never a
  price. The original warning was superseded by the lease in 6i.
- **Bot:** stores each subscription's plan (`plan_tier`), answers the plan
  page's usage and checks a plan change's permission itself; a double
  payment raises a rate-limited operator alarm.
- **Teil 0:** the 8 order-dependent web log test failures on `main` were a
  bot test leaving the global logging configuration changed; every bot test
  now restores it.
- **Checks on this branch:** `pytest -q` 7584 passed, 9 skipped, 0 failed, in
  302 s; `ruff` clean; `mypy` clean, 178 source files; frontend `typecheck`
  and `build` clean (the frontend has no lint or test script; its logic is
  tested from Python with Node).

Not in this stage: interval changes (cancel and buy again), Discord
subscriptions, tax, legal texts and the withdrawal button (Stufe 7), top-ups,
coupons, fact export, 80 %/100 % notices; native-speaker review of the seven
draft translations.

## Optimization and audit (Stufe 6c, 2026-12-18)

A measurement-driven pass over the proactive path, the similarity search, the
database and the grey zones, without new features and without a model change.

- **Why proactive relief can stay silent, now visible:** every paid attempt
  records where it ended (`synthesis_outcome`: posted, declined, call failed,
  check refused, moved on, ...) and, for a failed call, its kind (key limit,
  invalid key, transport, timeout, ...). Messages stopped before the gate
  (channel off, thread not followed, plan pause, quota) are counted per day in
  `proactive_intake`. `python -m aura.db.proactive_diagnosis` reads both from
  counts only.
- **Model-call failures are logged by kind, class and HTTP status**, never with
  the provider's text or a traceback (a structural test sweeps every call site).
- **Threads:** `PROACTIVE_FOLLOW_THREADS` (default `false`) lets public threads
  of a switched-on channel reach the gate under the parent's switch and
  cooldown.
- **Similarity search:** one matrix product in a worker thread, proven equal
  to the old loop on random and degenerate inputs; NaN ranks last; a vector of
  another length is skipped instead of failing every search.
- **Database:** day indexes on every spend ledger for the cross-guild budget;
  query plans pinned by tests.
- **Grey zones closed:** two cooldown tables that grew per member/server are
  pruned of expired stamps; the supersession chain's invariants are checked
  under random mixed writes; boundary tests for mutants a mutation sample left
  alive.
- **Benchmarks** (outside the suite): `scripts/benchmark_similarity.py`.
- **Checks on this branch:** `pytest -q` 7710 passed, 9 skipped, 0 failed, in
  266 s; `ruff` clean; `mypy` clean, 183 source files.

## Design update (Stufe 6d, 2026-12-18)

One handwriting for Discord and the web (docs/DESIGN.md, "Stufe 6d"); no new
capability, no schema change, no prompt change, every live default unchanged.

- **Discord, dark behind two new switches**: `ANSWER_LOOK` and
  `PROACTIVE_LOOK` (default `classic`) draw the legacy answers as cards with
  source buttons. The P5 card looks were redrawn with one symbol set
  (`aura.glyphs`, no colour emoji) and pass member-written text through
  `aura.display_safety` exactly once.
- **Discord, directly (pure UI)**: `/aura-help` starts with "Start here" and a
  setup button for admins; `/aura-setup` shows progress, a permission fix and
  what to try next; `/aura-pending` offers "Next" after a decision.
- **Preview**: `/aura-operator-preview samples:6d` shows every new look and
  screen in any language without a model.
- **Web**: an `/aura-ask` example on the landing page, a fact's history as a
  chain, the review inbox by keyboard with progress. No new package
  (docs/WEB-DEPENDENCIES.md); the Content Security Policy is unchanged.

## Web redesign (Stufe 6e, 2026-12-18)

The whole web redrawn in one handwriting (docs/DESIGN.md, "Stufe 6e, Web"):
landing page, sign-in and error pages, both server overviews and every area of
a server. Frontend only: no bot file, no backend route, no request body and no
permission changed; no new package (docs/WEB-DEPENDENCIES.md); the Content
Security Policy is unchanged; the site stays `noindex`.

- **Landing**: a story from problem to way in, a scene that turns a message
  into a fact, the supersession chain on a stage, three plans without amounts.
- **Sign-in and errors**: a sign-in panel with the scopes and the expired
  session explained; 404 and the error page redrawn.
- **Overviews**: a summary row from the loaded list, area links per server, a
  filter and pages of 24 for long lists (checked with 0, 1, 6 and 220
  servers).
- **Server areas**: one frame and sticky area tabs, "What applies now" in
  setup, the knowledge ledger with counts, skeletons, busy buttons, the
  monthly usage as a meter.
- **Removed text**: `phase_notice` ("... Managing facts from here comes
  later."), no longer true since Stufe 5 put knowledge and review in the web.
- **Translations**: every new text in all nine languages; English and German
  written with care, the other seven are drafts for native speakers.

## Proactive relief answers (Stufe 6g, 2026-12-20)

A measured pass on why proactive relief stayed silent on questions the
server's knowledge answers, under the rules of docs/QUALITY_STANDARD.md (new,
referenced from CLAUDE.md). No model default changed; no new feature.

- **Acceptance scripts** (outside the suite, invented servers in nine
  languages): `scripts/game_night_acceptance.py` (one server per language with
  game-night facts, a replaced time, a cancelled date, negatives, attacks;
  `--cases attack` replays the labelled P5 attack cases),
  `scripts/proactive_funnel.py` (a week of invented chat through the real
  gate, cooldown and grace logic), `scripts/simulate_guild_day.py` (a Pro and
  a Free server's first day), `scripts/answer_rubric.py` (a judge from a
  different vendor scores posted answers). Paid runs are metered by
  `scripts/llm_metering.py`.
- **A cut-off answer is no longer a silent dead end**: a reply cut off at the
  output limit (a reasoning model can spend the whole limit thinking) or a
  transport failure is retried once while the question is still fresh
  (`PROACTIVE_ANSWER_RETRIES`, `PROACTIVE_RETRY_REASONING`); the extra call is
  counted by the cross-guild budget and the plan cost brakes.
- **A silent escalation holds its channel briefly**
  (`PROACTIVE_SILENT_COOLDOWN_SECONDS`, 60 s): the full cooldown is kept for
  posts only; the daily cap is unchanged.
- **Why nothing was posted is visible**: `/aura-debug-signals` names the reason
  in nine languages; the diagnosis counts cut-offs and retried calls.
- **The proactive contract reads a value with a named period as complementary**
  and leaves a conflict about an unasked detail out of the answer;
  `/aura-ask`'s contract is byte for byte unchanged (fingerprints pinned).
- **Schema**: four additive columns, added at start (docs/ROLLOUT.md,
  "Proactive relief answers more often").
- **Measured and not kept**: more facts per answer (eight instead of five),
  chatter exemplars for the question detector, cancelling the grace period
  only on a real answer (left to the operator).
- **Checks on this branch:** `pytest -q` 8118 passed, 9 skipped, 0 failed, in
  395 s; `ruff` clean; `mypy` clean, 185 source files.

## Knowledge care (Stufe 6h, 2026-12-20)

A server's knowledge stays clean almost by itself: Aura finds active facts
that replace, contradict or repeat each other, and one-off events that are
over, and proposes the correction to the moderators in `/aura-pending`. One
press retires the right fact, with an Undo, and the next answer already goes
by it. Aura still decides nothing on its own.

- **Why the game-night question went unanswered**: only a new candidate's
  single best match was ever judged, a "replaces" verdict left both facts
  active after Confirm (retiring the old one took `/aura-supersede` with two
  numbers), facts added by hand were never compared, and two facts that were
  both active never were.
- **The scan** (`aura.care.scan`, on with the defaults; see
  [ROLLOUT.md](ROLLOUT.md), "Knowledge care"): pair choice by similarity or
  shared subject (`aura.care.pairs`), duplicates and past dates by code
  (`aura.care.dates`, nine languages), the unchanged supersession judge on
  the rest, inside the guild's supersession budget and the cross-guild budget
  (its own ledger). Every stop has a cause shown to moderators.
- **The moderators' side**: suggestions after the candidates in
  `/aura-pending`, one button each, Undo; "Confirm and replace #N" on a
  candidate that replaces a fact; a digest line with the number waiting; fact
  numbers found by typing their text in the moderator commands;
  `/aura-facts page:` and `fact:` (status, history, links, reactivate).
- **Schema**: four new tables, created at start; nothing altered.
- **Acceptance** (`scripts/knowledge_care_acceptance.py`, invented server,
  real judge, three runs): all 7 problem pairs found, no wrong suggestion; the
  game-night question through proactive relief on the production route
  posted 3 of 13 times before and 13 of 13 times after, each with the right
  date. Free finds the same, over more days.
- **Hardening found in the attack pass** (Class A, with regression tests): a
  judge that raises ends the scan like a failed call; fact text compared word
  by word is bounded; fact lookups match in a worker thread and stop when the
  list is full; the candidate review re-checks server and Manage Server on
  every press.
- **Checks on this branch:** `pytest -q` 8342 passed, 9 skipped, 1 failed (a structural test listing the background tasks, updated for the care sweeper and re-run green), in 273 s; `ruff` clean; `ruff format` clean (509 files); `mypy` clean, 193 source files.

## Timeline

Taken from the commit history of `main` (92 commits up to `b8b5d6b`). Phase
names are the ones the commits and CLAUDE.md use.

| Date | Phase | What landed |
|---|---|---|
| 2026-07-23 | 0, 1 | Docker skeleton, the knowledge model, manual fact entry |
| 2026-07-25 – 07-27 | 2a, 2b | Proactive relief with its grace period (2b-1), `/aura-supersede`, the confidence-gap gate retired (2b-4); DEPLOYMENT.md |
| 2026-07-31 | 3a | Automatic fact extraction |
| 2026-08-01 | — | Fact variants, generation and their use in similarity search |
| 2026-08-15 | — | The independent grounding check on every answer |
| 2026-08-16 | 3e | Periodic digest |
| 2026-08-19 | 3d | Onboarding |
| 2026-08-27 | 3b | Links activated (`/aura-link`), channel and date context for synthesis, backfill |
| 2026-09-12 | 4a-2, 4b | Cross-guild budget; Discord OAuth2 and the web skeleton |
| 2026-09-29 | 4c | Stripe billing, the plan gate, the internal billing API; one docstring standard across the codebase |
| 2026-09-30 – 10-01 | 4c audit, web deployment | Audit fixes, Stripe verification, rate limiting, deployment behind Caddy (PRs #2–#7) |
| 2026-10-02 | P1 | Cost bounds and a daily ledger for `/aura-ask` (#8) |
| 2026-10-03 | P2 | Hybrid retrieval for `/aura-ask` (#9) |
| 2026-10-04 | P4 | The v2 answer format, dark (#10, #12) |
| 2026-10-05 | P5, P5c | Background-function routes and bounds, extraction verification, card looks (#13, #14) |
| 2026-10-10 | P7a | Data obligations: deletion, ledger, purge job, encryption, privacy commands (#15, #16) |
| 2026-12-16 | — | Quality-diagnosis scripts (`scripts/quality_diagnosis_*`), commit message "." |
| 2026-12-17 | 6a | Plans and quotas in the bot, dark (`PLAN_TIERS_ENABLED`) |
| 2026-12-20 | 6h | Knowledge care: suggestions to keep the active facts consistent, decided in `/aura-pending` |

The private phase reports that CLAUDE.md and DEPLOYMENT.md cite live in
`reports/`, which is gitignored; they are not in the repository and could not
be checked here (unverified).

## What is active, dark and planned

**Active** with the default configuration: the four triggers in the legacy
answer format, manual and automatic fact maintenance, backfill, variants (when
`VARIANT_AUDIT_MODEL` is set), every daily cap, the cross-guild budget in
`warn` mode, the deletion ledger and the purge job in `report` mode, the
Stufe 6g proactive defaults (a 60-second hold after a silent escalation, one
retry of a cut-off answer call), knowledge care (Stufe 6h: suggestions only,
`CARE_SCAN_ENABLED`), and the web interface (OAuth2 login, dashboard; billing in Stripe test mode; the
setup pages, which show "not switched on yet" while the bot switch is off).

**Dark** (finished, switched off; see [CONFIGURATION.md](CONFIGURATION.md)):

| Switch | Default | Feature |
|---|---|---|
| `ANSWER_FORMAT`, `PROACTIVE_ANSWER_FORMAT` | `legacy` | The v2 answer contract and cards |
| `ANSWER_CARD_STYLE` | `embed` | Components V2 cards (`container`) |
| `DIGEST_LOOK`, `ONBOARDING_LOOK`, `PLAN_LOOK`, `NOTICE_LOOK` | `classic` | Card looks |
| `EXTRACTION_VERIFY_MODEL` | unset | Extraction verification |
| `PROACTIVE_REQUEST_TIMEOUT_SECONDS` | unset | Hard deadline on the proactive answer call |
| `BILLING_MODE` | `disabled` | Plan enforcement |
| `CROSS_GUILD_BUDGET_MODE` | `warn` | Refusing calls over the budget (`hard`) |
| `AURA_WEB_STRIPE_ALLOW_LIVE_MODE` | `false` | Live Stripe keys |
| `DATABASE_ENCRYPTION_KEY` | unset | Encryption at rest |
| `DATA_PURGE_MODE` | `report` | Deleting in the purge job |
| `PRIVACY_INFO_ENABLED`, `DATA_DELETION_ENABLED`, `DATA_EXPORT_ENABLED`, `AI_LABEL_ENABLED` | `false` | Privacy summary, deletion, export, AI label |
| `INTERNAL_SETUP_API_ENABLED` | `false` | Setting a server up from the web |
| `INTERNAL_KNOWLEDGE_API_ENABLED` | `false` | Reading a server's knowledge, candidates and data overview on the web |
| `INTERNAL_REVIEW_API_ENABLED` | `false` | Confirming and discarding candidates on the web |
| `PLAN_TIERS_ENABLED` | `false` | Free, Pro and Pro Plus with quotas, trial and cost brakes |

**Planned or open** (from CLAUDE.md, "Open Items", and DEPLOYMENT.md): the
legal texts before Gate 3 of the data obligations, the Stage 7 Managed
Payments release gates, a calibration before `PROACTIVE_ANSWER_FORMAT=v2`; hybrid retrieval for proactive relief and dedup
(needs a recalibration); native-speaker review of the non-German card, P7a and
knowledge-care texts; the Stufe 6h decisions (a durable expiry date,
automatic supersession, confirming suggestions on the web); durable web sessions when a feature needs them; Discord verification
near 100 servers.

## Dependency updates in this pull request

Every requirement floor now names the version the checks ran with; the pin
style (`>=` floors in Python, exact pins in `package.json`) is unchanged.

| Package | Floor before | Floor after | Note |
|---|---|---|---|
| discord.py | 2.4.0 | 2.7.1 | The code already used 2.6 APIs (`LayoutView`); intents unchanged |
| aiohttp | 3.9 | 3.14.5 | |
| python-dotenv | 1.0.1 | 1.2.4 | |
| pydantic | 2.7.0 | 2.14.4 | bot and web |
| pydantic-settings | 2.3.0 | 2.16.4 | bot and web |
| aiosqlite | 0.20.0 | 0.22.1 | |
| sqlcipher3 | 0.6.3 | 0.6.5 | SQLCipher 4.12 → 4.20; files written by either open in the other |
| fastembed | 0.8.0 | 0.10.0 | Embeddings of 12 multilingual texts bit-identical |
| numpy | 2.0.0 | 2.5.5 | |
| litellm | 1.93.0 | 1.113.5 | Model names and parameters unchanged |
| pytest | 8.2.0 | 9.2.0 | Major |
| pytest-asyncio | 0.23.0 | 1.5.0 | Major (the removed `event_loop` fixture is not used) |
| ruff | 0.16 | 0.17.7 | dev |
| mypy | 1.11 | 2.4.1 | dev, major |
| fastapi | 0.115.0 | 0.168.1 | web; OpenAPI of the backend unchanged |
| uvicorn | 0.32.0 | 0.57.0 | web |
| httpx | 0.28.0 | 0.29.0 | web |
| stripe | 15.6.0,<16 | 15.6.2,<16 | web; `STRIPE_API_VERSION` unchanged |
| next | 16.3.5 | 16.5.2 | frontend, exact pin |
| react, react-dom | 19.3.0 | 19.3.1 | frontend, exact pin |

The lockfile also moved `@types/node` to 22.20.8, `@types/react` to 19.3.4 and,
through `npm audit fix`, `source-map-js` to 1.3.0. There are no GitHub Actions
workflows in the repository.

## Deferred dependency updates

| Update | Why it was not made |
|---|---|
| stripe 17.x (and 16.x) | Major; each major pins a newer Stripe API version, and the API version must stay as it is |
| TypeScript 7 | Major; its release notes could not be read from this environment, and Next.js 16 support was not verified |
| `@types/node` 23+ | Would describe a newer Node than the images run (Node 22) |
| tokenizers 1.0, importlib_metadata 10 | Transitive; held by their dependents' own bounds |
| Docker base images | `python:3.12-slim` and `node:22-alpine` stay. Recommended: Python 3.13 (this branch was tested on 3.13), and Node 24 LTS later |

## Findings

Reported, not changed, unless a commit is named.

- **`/aura-ask`'s answer call has no hard deadline.** litellm's `timeout` is a
  limit per read; proactive relief has `PROACTIVE_REQUEST_TIMEOUT_SECONDS`,
  `/aura-ask` has nothing equivalent (already open in CLAUDE.md).
- **Similarity scoring runs on the event loop.** `find_similar_facts` offloads
  the query embedding but scores every fact in Python on the loop. Measured:
  22.6 ms for 200 facts, 88.8 ms for 2,000 facts (including one embedding).
  Harmless at today's volume.
- **`load_settings()` is called per model call** in `aura.synthesis`,
  `aura.extraction.distiller`, `aura.extraction.supersession` and
  `aura.variants_service` (median 2.8 ms each). It re-reads the environment and
  `.env`, so a `.env` edited while the bot runs changes those calls but not the
  rest of the process. The Docker image has no `.env`, so production reads the
  environment only.
- **`LLM_PROVIDER`** is read and validated but no runtime code uses it.
- **`PROACTIVE_CONFIDENCE_GAP`** is retired but still a setting.
- **pytest and pytest-asyncio are in `requirements.txt`**, so they are installed
  in the runtime image.
- **pytest-asyncio warns** that `asyncio_default_fixture_loop_scope` is unset.
- **Environment variables outside the example files:** `AURA_WEB_HOST`,
  `AURA_WEB_PORT`, `AURA_WEB_BACKEND_ORIGIN`, `DATABASE_ENCRYPTION_NEW_KEY`,
  `LITELLM_MODE` (see CONFIGURATION.md).
- The stale operator deletion example was corrected in 6q.5.
- **CLAUDE.md lists APScheduler** in the tech stack; it is not a dependency
  (the digest scheduler explains why).
- **`/ping`** is tested only through its locale keys.
- **No TODO or FIXME** comments in the code.
- **Coverage** (measured once, not part of the checks): 96 % of 10,728
  statements. Lowest: `aura.backfill.gateway` 57 %, `aura_web.__main__` 68 %,
  `aura.commands.operator_privacy` 65 % (99 % with the tests added in this pull
  request), `aura.privacy.gateway` 77 %, `aura.commands.data_admin` 78 %,
  `aura.commands.privacy` 81 %, `aura.main` 82 %.

## Unused-code candidates

Public functions that no production module calls. Each is used by tests or
scripts; removing any of them is a decision for the maintainer.

| Function | Module | Used by |
|---|---|---|
| `plain_answer_text` | `aura.answer_card` | tests |
| `count_ask_calls_on` | `aura.db.ask_state` | tests |
| `count_extraction_calls_on` | `aura.db.extraction_state` | tests |
| `count_supersession_calls_on` | `aura.db.supersession_state` | tests |
| `count_variant_calls_on` | `aura.db.variant_state` | tests |
| `count_onboarding_sends_on` | `aura.db.onboarding_state` | tests |
| `get_pending_fact` | `aura.db.pending_facts` | tests |
| `count_processed_events` | `aura.db.subscriptions` | tests |

`aura.db.maintenance` is an operator command-line module
(`python -m aura.db.maintenance`), imported by no other module; it is used.
`aura.commands.proactive` (`/aura-debug-signals`) describes itself as a module
that "goes away with the scaffolding it reads" (the Phase 2 diagnostics).

## The 15 largest source files

Production code only (`src/`, `web/backend/aura_web/`, `web/frontend/app`,
`web/frontend/lib`), in lines, after this pull request.

| Lines | File | Responsibility |
|---|---|---|
| 1948 | `src/aura/config.py` | Every bot setting, its bounds and the reasoning behind each default |
| 1230 | `src/aura/db/repository.py` | Facts, supersession and links |
| 1071 | `src/aura/extraction/pipeline.py` | Automatic extraction, message to staged candidate |
| 996 | `src/aura/answer_contract.py` | The v2 answer contract and its call |
| 945 | `src/aura/backfill/worker.py` | The backfill worker |
| 907 | `src/aura/answer_card.py` | Rendering v2 answer cards |
| 901 | `src/aura/db/pending_facts.py` | The candidate staging table |
| 900 | `src/aura/main.py` | The client, its startup and event handlers |
| 873 | `web/backend/aura_web/stripe_api.py` | Every Stripe API call and the validation of its answer |
| 830 | `src/aura/commands/ask.py` | `/aura-ask` |
| 709 | `src/aura/db/deletion.py` | Every deletion rule |
| 668 | `src/aura/proactive/responder.py` | When an eligible message becomes a post |
| 644 | `src/aura/commands/backfill.py` | `/aura-backfill` |
| 624 | `src/aura/db/backfill_runs.py` | Backfill's run state machine |
| 623 | `src/aura/grounding.py` | The legacy answer check |

None of them was split. Each already has one responsibility, and their size is
mostly documentation: code is 19 % of `config.py`'s lines (1,158 are comments),
36 % of `repository.py`, 45 % of `pipeline.py` and about half of the others.
Splitting them would move reasoning away from the code it explains without
separating responsibilities.
