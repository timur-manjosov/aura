# Aura roadmap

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

## Return to the main roadmap

1. **Targeted fixes.** Close reproducible frontend and backend issues from the
   rehearsal. Repeat the affected acceptance journeys. Verify dashboard and
   Discord parity, translation review, operator previews and the rollout
   checklist. Keep unrelated features out of the release.
2. **Stage 7 — legal and business readiness.** The operator settles business
   registration, taxes, the payment and invoicing model (including whether
   to use Managed Payments), terms, imprint, privacy, processor obligations,
   retention and access or export duties. Publish approved legal pages and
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
