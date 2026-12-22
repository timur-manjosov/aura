# Aura roadmap

## Main at c43bd70

These milestones describe merged code. Live flags, deployments, vendor
settings and launch approval require separate operator verification.

| Stage | Evidence | Scope |
| --- | --- | --- |
| 1–2 | README, LICENSE, docs, web/frontend | Repository foundations, AGPL-3.0-only code, separate brand and artwork terms, public site and design system |
| 3–4b | #22–24 | Discord setup and help, web setup through the bot, dashboard polish |
| 5 | #25 | Web knowledge view, candidate review and data overview. Erasure stays in the bot. |
| 6a–6b | #26–27 | Plan rules, quotas and trial, Stripe integration and plan UI. A duplicate checkout warning still leaves work for 6i. |
| 6c–6d | #28–29 | Proactive diagnostics, retrieval, Discord cards and web review improvements |
| 6e | #30–31 | Web redesign followed by a separate display correction for classic answers and pending facts |
| 6g | #32 | Bounded answer retry, cooldown and diagnosis improvements, synthetic acceptance and quality standard |
| 6h | #33 | Knowledge care, moderator review and undo in Discord, daily scans and digest counts. Web review covers candidates only. |

## Function quality sequence

This change set covers 6h.1 and 6g.1. The next review is **6i**. No live
model, pricing or deployment decision follows from a code milestone.

Follow the [quality standard](QUALITY_STANDARD.md) for every row. The former
6f cleanup belongs to the relevant stages. Each exit check includes limits,
failure visibility, localization, erasure and regression tests where applicable.

| Order | Focus | Exit check |
| --- | --- | --- |
| 6h.1 | Knowledge consistency and cost | Care and extraction share atomic daily capacity. Confirmation and replacement commit together. Proposals are exclusive. Verify dates, mixed vector dimensions and all plans. |
| 6g.1 | Reliable answers and latency | Check live evidence at dispatch, observe human replies continuously, budget and explain retries. Measure cached retrieval and queue intake. Preserve silence on uncertain answers. |
| 6i | Billing and Free/Pro | Exercise purchase through bot entitlement, failed upgrade, renewal, scheduled downgrade, cancellation, trial and exact quota boundaries. Check webhook replay, two payers, portal access, founder terms, Free actions, setup plan flags, monthly brake units and billing docs. |
| 6j | Setup and administration | A new admin reaches the first correct answer through Discord or web. Explain missing channels, permissions, intents and locale choices. Verify per-server health and debug output. |
| 6k | Digest | Select changes by timestamp. Verify schedules, time zones, empty periods, restart deduplication, source links, cards, preview and plan limits. |
| 6l | Onboarding | A synthetic member learns the most important current facts. Cover join bursts, bots, exclusions, locale, delivery channel, length and privacy notice. |
| 6n | Languages | Measure answer, extraction and word matching across nine locales including unsegmented text. Verify fallbacks and locale parity. Track native review separately. |
| 6o | End-to-end privacy | Exercise privacy information, retention, forgetting, departure, guild purge and restoration with deletion replay. Record outstanding legal decisions for stage 7. |
| 6m | Operations and observability | Prove alerts, resource bounds, backups and restoration, migrations, upgrades, restarts, rate limits and gateway recovery. Reconcile deployment guidance with operator-approved settings. |
| 6p | Integrated rehearsal | Run twenty synthetic servers through all flows under load, outages and restarts. Verify isolation, correct deliveries, plan budgets and recovery. Resolve release findings privately where required. |

## Return to the main roadmap

1. **Targeted fixes.** Close reproducible frontend and backend issues from the
   rehearsal. Repeat the affected acceptance journeys. Verify dashboard and
   Discord parity, translation review, operator previews and the rollout
   checklist. Keep unrelated features out of the release.
2. **Stage 7 — legal and business readiness.** The operator settles business
   registration, tax handling, terms, imprint, privacy, processor obligations,
   retention and any access or export duties. Publish approved legal pages and
   connect their links. Confirm private reporting and support channels.
3. **Stage 7 — launch gates.** Validate OAuth redirects, bot permissions and
   intents, test billing end to end, then have the operator enable live Stripe
   with verified products, portal, webhooks and recovery. Check monitoring,
   backups and rollback. Validate a limited beta and the selected feature flags.
   Publish the minimal-permission invite in the site and README. Remove
   `noindex` from both Next.js and the proxy only at public launch.

After launch, review measured usefulness, retention and sustainable cost before
expanding scope. Revisit Discord verification and intent requirements as usage grows.
