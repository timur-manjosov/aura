# Lyvure roadmap

## Merged baseline at `9b0bb7c`

These milestones describe merged code. Live flags, deployments, vendor
settings and launch approval require separate operator verification.

| Stage | Evidence | Scope |
| --- | --- | --- |
| 1–2 | README, LICENSE, docs, web/frontend | Repository foundations, AGPL-3.0-only code, separate brand and artwork terms, public site and design system |
| 3–4b | #22–24 | Discord setup and help, web setup through the bot, dashboard polish |
| 5 | #25 | Web knowledge view, candidate review and data overview. Erasure stays in the bot. |
| 6a–6b | #26–27 | Plan rules, quotas and trial, Stripe integration and plan UI. |
| 6c–6d | #28–29 | Proactive diagnostics, retrieval, Discord cards and web review improvements |
| 6e | #30–31 | Web redesign followed by a separate display correction for classic answers and pending facts |
| 6g | #32 | Bounded answer retry, cooldown and diagnosis improvements, synthetic acceptance and quality standard |
| 6h | #33 | Knowledge care, moderator review and undo in Discord, daily scans and digest counts. Web review covers candidates only. |
| 6h.1 | #34 | Shared daily judge budget, atomic confirmation and replacement, exclusive suggestions, date grace and mixed vector dimensions |
| 6g.1 | #34 | Evidence rechecks, continuous conversation tracking, retry accounting, diagnostics and cached retrieval. Run 1 closes the calendar work below. |

## Run 1 · Merged in #35

| Stage | What changed | Repeat the check |
| --- | --- | --- |
| 6g.1 · Dates | Both v2 paths resolve targets against the question’s UTC timestamp. Evidence uses its own source date. Check each cited statement before delivery. | `tests/test_answer_dates.py`, `tests/test_answer_date_paths.py` |
| 6i · Billing and Free/Pro | One checkout per server, paid upgrades, recovery, renewal, scheduled changes, trial, exact quotas, fallback and optional private notices. | `python scripts/billing_acceptance.py` |
| 6j · Setup and administration | Discord and web share one revision, plan rules, language choice and server health. Both journeys reach sourced answers. | `python scripts/setup_acceptance.py` and `python scripts/benchmark_setup.py` |

See [status](STATUS.md) for limits and [rollout](ROLLOUT.md) for operator
checks. Local tests establish behavior on synthetic data. Live settings,
provider behavior and approval to deploy remain operator decisions.

## Run 2 · Merged in #36

| Stage | What changed | Repeat the check |
| --- | --- | --- |
| 6k · Digest | UTC windows, durable delivery decisions, visible uncertainty, bounded cards and private previews in Discord and the dashboard | `python scripts/digest_acceptance.py` |
| 6l · Onboarding | Ranked current facts, a shared daily cap, rejoin protection and one private copy on request | `python scripts/onboarding_acceptance.py` |
| 6n · Languages | Nine-language retrieval and calendar checks, localized v2 gaps, source-language verification and catalogue parity | `python scripts/multilingual_acceptance.py`, `tests/test_multilingual_catalogues.py` |

The commands above run offline. For a separately authorized provider
comparison use `scripts/multilingual_cases.py` with the game-night harness.
Each language has 24 questions and six capture batches. For each question
check the cited sources and conditions, the target language and the expected
answer or refusal in both modes. Keep repetitions of a question together.
For capture, count supported sources retained with their conditions. Report
extra claims separately. Use the same cases and independent checkers on both
revisions, then repeat on unseen cases.

Native review of changed strings remains open in all nine languages.
Cross-language recall and model behavior need continued monitoring.
A passing sample cannot prove zero future errors.

## Run 3 · Merged in #37

| Stage | What changed | Repeat the check |
| --- | --- | --- |
| 6o · Privacy | Private member controls, short-lived source text, withdrawal and cache invalidation, departure checks and ordered erasure replay | `python scripts/privacy_acceptance.py` |
| 6m · Operations | Encrypted paired backup, verified recovery, empty bootstrap, migration, shutdown, readiness and bounded alerts | `python scripts/ops_acceptance.py` |

An approved retention policy, custody of the newest deletion ledger, actual
off-host backup and alert delivery remain operator responsibilities.
Read [deployment](../DEPLOYMENT.md#privacy-and-recovery-6o-6m) before an
upgrade. The [status page](STATUS.md) distinguishes local evidence from
external checks and legal obligations.

## Run 4 · Integrated rehearsal (6p)

Twenty synthetic guilds share a bot writer, four plans and nine locales.
The [offline rehearsal](ROLLOUT.md#run-4--integrated-rehearsal) covers
concurrent delivery, administration, accounting, erasure, overload, service
failures, process interruption and restore on SQLite and SQLCipher.
[Measurements](REHEARSAL.md) separate queue capacity, service rates and
model observations. Review the [remaining gates](STATUS.md) and repeat
the affected scenarios after fixes.

## Stage 6q · Lyvure identity and transition ✅ Complete

- [x] 6q.1 Choose Lyvure (LYVURE) and complete the preliminary brand
  and trademark screen brought forward from 7b. Legal clearance remains open.
- [x] 6q.2 Acquire both domains. The operator confirms that `lyvure.app`
  (primary) and `lyvure.com` (redirect domain) are active at Cloudflare.
- [x] 6q.3 Reserve the GitHub organization [@lyvure](https://github.com/lyvure).
- [x] **6q.4 ✅ Complete** — The operator approved the cut Y and the revised
  LYVURE wordmark. The [SVG masters](brand/lyvure/) and
  [brand guidelines](brand/BRAND.md) cover dark, light and both monochrome
  variants. The export includes icons at 16, 24, 32 and 1024 px.
- [x] **6q.5 ✅ Complete** — Renamed the Python packages, web configuration,
  deployment templates, storage defaults, 22 slash commands and internal
  API identifiers. See [compatibility and rollback](../DEPLOYMENT.md#6q5-cutover-and-rollback).
  Public rollout still requires the stage 7 checks.
- [x] **6q.6 ✅ Complete** — Applied [Concept A](DESIGN.md) to the public
  site, both server directories and the dashboard. Added a source demo,
  an optional per-server overview, light and dark themes, new icons and
  social metadata. Updated all nine web catalogues. Verified the production
  build in Chromium against local fixtures. Search indexing stays off.
- [x] **6q.7 ✅ Complete** — Prepared the [Discord avatar and banners](brand/IMAGE-MAPPING.md#discord)
  and applied the [shared palette](brand/BRAND.md#discord) to embeds and
  Components V2. Updated all nine bot catalogues and matched the localized
  **Add as Lyvure Fact** menu to the dashboard guidance. Verified offline.
  Discord uploads and command sync remain separate rollout actions.
- [x] **6q.8 ✅ Complete** — Verified the repository, artwork, command
  references and all nine pairs of catalogues. Restored working links
  in the active docs and aligned mobile typography with the translated
  text. The [Caddy template](../web/deploy/Caddyfile.lyvure) now redirects
  `lyvure.com` to `lyvure.app` with the original path and query.
  Checked both Compose projects, the proxy rules statically and the
  production web build in Chromium with local fixtures. The full offline
  suite, ten acceptance scripts, OAuth round trip and integrated rehearsal
  passed. The repository transition is complete. DNS, TLS, redirects on
  the target host and application uploads still require operator checks.

## Stage 7 · Fixed decisions and release gates

Deployment, live payments and public indexing require separate approvals.

- [x] **7a · Discord foundation.** The operator created the team and its
  Lyvure application with 2FA, branding, bot settings and Guild Install
  (84992, Install Link set to None). The OAuth redirect is
  `https://lyvure.app/api/auth/callback`. Credentials are held privately.
  Keep the existing test app running until the controlled credential
  change, invite and command sync at cutover.
- [x] **7e.1 · Contract and sandbox inventory.** Stripe Support received the
  request to restrict Managed Payments Checkout to covered tax countries.
  Confirmation remains outstanding. Request it separately for live.
- [x] **7e.2 · Checkout and payment lifecycle.** Use Dahlia Managed Payments,
  dynamic methods, a mode-specific operator confirmation and verified paid
  service periods. Preserve renewal grace and the previous paid tier during
  a pending upgrade. Test delayed payments and recovery locally.
- [x] **7e.3 · Portal.** Require and check a dedicated configuration before
  opening each session. Keep payment methods and period-end cancellation.
  Block address, plan and quantity changes. Review country warnings.
- [x] **7e.4 · Offline review.** Cover bot and dashboard messages in nine
  locales. Maintain the [deployment checklist](../DEPLOYMENT.md#managed-payments-verification-7e6)
  and synthetic acceptance suites. No account change or launch approval.
- [x] **7e.5 · Targeted 6p follow-up.** [Triage and load trace](REHEARSAL.md#7e5-triage)
  isolate loopback read timeouts under CPU pressure. Correct renewal dates,
  overlapping access and payment notices, upgrade wording and billing help.
  Cover both storage engines and nine Discord and web catalogues.
- [ ] **7e.6 · Real sandbox verification.** After merge, written Stripe
  confirmation and operator approval, [verify the sandbox](../DEPLOYMENT.md#managed-payments-verification-7e6).
  Check country enforcement, tax codes, inclusive prices, the dedicated
  portal and the four added webhook types (13 to 17). Demonstrate a
  blocked and a successful hosted purchase, signed events, upgrades, schedule
  and release. Keep sandbox evidence private.

1. **Operator review.** Verify translations, previews and rollout readiness.
2. **7b · Legal and business readiness.** The operator settles business
   registration, taxes, the Managed Payments invoicing model, terms, imprint,
   privacy, processor obligations, retention and access or export duties. Publish approved legal pages and
   connect their links. Confirm private reporting and support channels.
3. **Stage 7 — beta and launch gates.** Validate OAuth redirects, application
   permissions, intents and the approved flags in a limited beta. Have the
   operator verify live Stripe products, currencies, portal restrictions,
   webhook delivery and reconciliation before enabling payments. Confirm
   backup recovery, monitoring and rollback. For an approved clean start
   use a separate [new encrypted installation](../DEPLOYMENT.md#new-encrypted-installation)
   with its own ledger and key. Resolve earlier retention, erasure and
   subscription obligations before cutover. Publish the minimal-permission
   invite on the site and in the README. Remove `noindex` from Next.js and
   the proxy only at public launch.

After launch, review measured usefulness, retention and sustainable cost before
expanding scope. Revisit Discord verification and intent requirements as usage grows.
