# Rolling Out the Dark Switches

These eight settings control optional layouts and answer formats. The
delivery, privacy and language fixes below also apply to existing summary
layouts. The operator chooses which features to enable.

| Setting | Default | Valid values | What it changes |
|---|---|---|---|
| `DIGEST_LOOK` | `classic` | `classic`, `card` | the periodic digest is drawn as a card |
| `ONBOARDING_LOOK` | `classic` | `classic`, `card` | the onboarding welcome for new members is drawn as a card |
| `PLAN_LOOK` | `classic` | `classic`, `card` | `/lyvure-plan` is drawn as a card |
| `NOTICE_LOOK` | `classic` | `classic`, `card` | command confirmations, the fact confirmations and the Pro-only refusal are drawn as cards |
| `ANSWER_FORMAT` | `legacy` | `legacy`, `v2` | `/lyvure-ask` answers in the structured, point-by-point checked v2 format |
| `PROACTIVE_ANSWER_FORMAT` | `legacy` | `legacy`, `v2` | proactive relief answers in the v2 format |
| `ANSWER_LOOK` | `classic` | `classic`, `card` | a legacy `/lyvure-ask` reply is drawn as an answer card with source buttons (Stufe 6d) |
| `PROACTIVE_LOOK` | `classic` | `classic`, `card` | a legacy proactive answer is drawn as an answer card with source buttons (Stufe 6d) |

The values are case-sensitive enums in `src/lyvure/config.py` (`MessageLook`,
`AnswerFormat`). Any other value stops the bot at startup with a validation
error naming the setting, so a typo never silently selects something.

A card is drawn in `ANSWER_CARD_STYLE` (`embed`, the default, or `container`
for a Components V2 container). That setting is shared by every card, the v2
answer cards included.

DEPLOYMENT.md has the background of each feature ("The v2 answer format (P4)"
and "Background functions and message looks (P5)"). This page is the order and
the checks.

## Run 4 · Integrated rehearsal

### Repeat locally

Use an idle development host with the bot, web test dependencies, SQLCipher,
Node and a populated FastEmbed cache. Run from the repository root.
Leave real-provider tests disabled. The rehearsal uses only generated data,
throwaway keys, temporary databases, loopback HTTP and service doubles.
Do not point any step at a deployed instance.

```bash
export HF_HUB_OFFLINE=1
python scripts/rehearsal_acceptance.py
python scripts/rehearsal_acceptance.py --pressure
python scripts/rehearsal_acceptance.py --inference
python scripts/rehearsal_acceptance.py --saturation --archive-rows 5000
python scripts/rehearsal_acceptance.py --saturation --archive-rows 50000
python scripts/rehearsal_acceptance.py --profile --days 120 --archive-rows 5000
python scripts/rehearsal_acceptance.py --profile --days 2 --archive-rows 50000 --spread
```

- **Fixed suite.** Both database drivers must pass. Check tenant markers,
  surviving links, billing and privacy transitions, source freshness,
  limits, recovery, loss of a service and recovery of readiness. The signal
  cases stop only the isolated test child at a barrier. The restore uses
  a fresh target and the newest independently verified erasure history.
- **Pressure.** Hold the writer while filling admission slots. Above the
  bound expect explicit shedding and a coalesced alert. Check for recovery
  when half the gateway slots are free, even without new traffic. All admitted
  messages must be accounted for. With the writer free, a separate clock
  offers 100, 200, 400, 800 and 100 messages per second for eight seconds
  each. Compare completions per period, dispatch lag, peak occupancy,
  refusals and time to drain. This isolates capture intake and excludes
  model time. Each of three fresh stores also holds 150, 200 or 250 per
  second for five ten-second periods and then receives 100 per
  second for ten seconds. Check each `steady_*` block for growing queue
  occupancy or rising time from scheduled arrival to completion. The
  [measurements](REHEARSAL.md) separate admission, service and recovery.
  A separate cold queue crosses the memory window and daily
  cap. Rehydrate eligible references, verify the retry delay and drain
  the rest after UTC rollover. Exercise daily member requests, proactive
  handoffs and a monthly ceiling independently.
  A three-day exercise checks exact, warning and mixed load against the
  global and Free budgets. Verify delivered versus charged counts. The
  winner of the last available slot can vary.
- **Inference.** Use the cached model. Check one embedding per message
  and compare both classifiers with scalar scores in all nine locales.
  Then offer 40, 100, 200, 400 and 40 messages per second for eight
  seconds each on each engine. Both policies watch the same channels.
  Reconcile the accepted sources with capture scores, the plan-eligible
  subset with question scores and both with the actual inference count.
  A cancelled caller must leave a running computation in its slot until
  the worker completes. Compare time to drain and the share admitted.
  The other fleet exercises use deterministic vectors and fake completions.
  A paid quality study requires a separate private budget and authorization.
- **Saturation.** Twenty guilds reach their direct-answer limits together
  over eighteen consecutive days by default. Attempt two extra requests per
  guild each day. Compare direct claims plus proactive deliveries against
  monthly receipts before and after the February 1 UTC reset. Either path
  can take the final slot. Keep refused requests private and verify that
  unsolicited help pauses when the allowance runs out. Pass `--days` to
  repeat a shorter or longer interval.
  The larger run puts the extra archive in one Pro Plus guild and exceeds
  the vector cache budget. Report request timeouts and the tail latency of
  each workflow. Check dashboard reads and saves during the same burst.
- **Continuous profile.** Keep processes and connections alive across
  consecutive simulated days. The default puts the extra archive in one
  guild. Use `--spread` with `--profile` or `--saturation` to interleave it
  across the fleet. Distribution matters even at the same row count.
  Compare like workloads with and without `--reference-gc`, under the
  same Python build. Use `--engine sqlite` or `--engine sqlcipher` for one
  engine. Read individual member latency separately from the time to drain
  a whole guild. `lag_ms` measures late 5 ms callbacks. `scheduled_lag_ms`
  also counts missed intervals. The active clock pauses at quiet boundaries
  for heap and table counts. `sampling` reports those pauses separately.
  `total_seconds` includes both clocks. Compare generation 2 in `gc_ms`
  with the lag, since a long heartbeat gap alone does not identify a GC
  pause. Linux resident memory includes native allocations. Distinguish
  the peak from retained objects after cleanup.
  The workload opts into retention on disposable data. Verify the approved
  retention mode separately and monitor disk usage including snapshots,
  in-progress backups and the ledger.

### Before a wider rollout

1. Follow [the upgrade steps](../DEPLOYMENT.md#upgrade-from-37-for-the-integrated-rehearsal)
   after review and merge. Keep payments in test mode. Verify paired recovery,
   off-host copies, liveness and readiness, alerts and a rollback drill.
2. On the test server, verify a private dashboard session, plan transitions,
   review and a first answer in two distinct test guilds. Check evidence,
   conflicting schedules, signup deadlines, silent proactive gaps, private
   fallbacks, summaries and erasure. Compare the bot and web
   views. Confirm operator-approved flags and native-language review.
3. Stop expansion on a stale or wrong answer, crossed ownership, unexplained
   charge, duplicate dispatch, failed replay, unbounded retention or sustained
   overload. Inspect content-free counters. Repeat the affected scenarios.
   A responsive health endpoint alone cannot establish delivery capacity.
4. Repeat before a material runtime, model, quota or storage change and at
   least quarterly during beta. Repeat on reaching 20 active guilds,
   50,000 facts in one guild or twice the last measured peak traffic or
   database size. Keep live payments, the public invite and any clean cutover
   behind the [stage 7 gates](ROADMAP.md#stage-7--fixed-decisions-and-release-gates).

## Run 3 · Privacy and operations

1. **Verify locally.** Run `python scripts/privacy_acceptance.py` and
   `python scripts/ops_acceptance.py` with the development dependencies.
   They use synthetic accounts, local databases and service doubles.
   `python scripts/benchmark_operations.py` times both drivers, including
   the maximum delay of a 1 ms event-loop timer per sample. Compare runs
   on an idle host with the same dependencies and workload. Separate the
   idle sweep from processing 20 expired departures. Compare 100 distinct
   log sites with 100 reports of a single incident. These are local timings.
2. **Preserve both files.** Follow [the runbook](../DEPLOYMENT.md#privacy-and-recovery-6o-6m).
   The first #36 upgrade needs a stopped, matching cold set. Later backups
   use `backup-pair`. Keep a separately verified newest ledger and trusted
   head. Rehearse restore into a new directory before cutover.
3. **Upgrade the bot first.** Review the journal conversion, added columns,
   diagnostic indexes, detached counters and applied checkpoint. Check
   both `author_looked_up` flags, diagnostic `actor_tag` columns and the
   ledger's late attribution references. Confirm the legacy capture bodies
   were retired. A fresh encrypted installation uses
   `bootstrap` only. Avoid old images and mixed key generations.
4. **Rebuild both web services.** Check the local liveness route and
   `/api/health?ready=1`. Reauthenticate after backend restart. Test private
   member actions and the dashboard wording in a synthetic server.
5. **Authorize each policy separately.** Review scheduled retention in
   report mode first. A switch rollback cannot undo approved erasures.
   Keep the deletion log current during application rollback. Do not edit
   its rows. Confirm restricted monitoring and off-host backup delivery.
6. **Integrated check.** Repeat the [fleet rehearsal](#run-4--integrated-rehearsal) after changes.
   Native review and stage 7 legal approval are separate requirements.

## Run 2 · Digest, onboarding and languages

1. **Verify offline.** Use Python 3.13 and the local embedding model.
   Run `python scripts/digest_acceptance.py`,
   `python scripts/onboarding_acceptance.py` and
   `HF_HUB_OFFLINE=1 python scripts/multilingual_acceptance.py`.
   No provider key is needed. The bot image already contains the production
   embedding cache. This release requires no new environment setting.
2. **Back up and rebuild.** Follow [deployment](../DEPLOYMENT.md). Keep a
   consistent backup of the bot database and deletion ledger. Rebuild the
   bot first, then the web backend and frontend from the same revision.
   Run a single bot writer. Startup adds indexes, `digest_runs.delivery_pending`,
   `onboarding_sends.delivery_state`, `onboarding_sends.dm_day` and
   `onboarding_daily`. It preserves old windows and join records and seeds
   the current UTC count when upgrading. Existing welcomes remain historical.
3. **Check a test server.** Verify command sync, View Channel, Send Messages,
   Embed Links and the Server Members intent. On Pro or trial, save a digest
   channel and confirm a new fact. Compare `/lyvure-digest preview:true` with
   the saved dashboard preview. The dashboard needs both setup and knowledge
   reads. A preview never sends the digest or changes the period.
4. **Inspect delivery.** With welcoming enabled, check the selected rules,
   source links and privacy text as a new member. Request a copy only from
   that account. Compare `/lyvure-health` and the dashboard. Repair a missing
   permission before the next join or digest check. Record no member text.
5. **Review languages.** Compare UI, summaries, dates, source labels, gap
   notes and a question in a different language from its facts. Confirm the
   independent checkers on the operator's approved routes. Request native
   review in all nine locales before public release.

**Recovery.** The bot commits a delivery claim before calling Discord.
An empty period advances without posting. A definite refusal such as
Forbidden or an explicit rate-limit refusal leaves the digest window open.
A channel lookup timeout happens before a claim. A send timeout happens
after it. An interruption at that point or a missing acknowledgement can
leave a delivery unconfirmed.
Inspect the destination. Do not clear the claim or replay the window.
This trades possible missed delivery for protection against duplicates.
A welcome attempt also spends its daily slot on failure.

**Rollback.** Pause the affected summary from setup. Keep the bot and both
web services on a compatible revision. Preserve the migrated database and
delivery history. Restoring an older snapshot alone can replay older sends.
Follow the existing deletion replay procedure before resuming a restore.

## The order

Switch one thing at a time, each with its own backup, restart and check, so a
problem always has exactly one cause.

1. **The card looks first**, one family per step: `NOTICE_LOOK`, then
   `PLAN_LOOK`, then `ONBOARDING_LOOK`, then `DIGEST_LOOK`. They make no model
   call. Verify both the presentation and delivery status. Start with
   messages visible only to moderators, then check those seen by members.
   Then the two answer looks of Stufe 6d, `ANSWER_LOOK` before
   `PROACTIVE_LOOK`. They change only how a legacy answer is arranged -- the
   same text, the sources as "`1` #channel · date" lines and up to three
   buttons that open the source messages -- never what it says, and they make
   no model call of their own. `/lyvure-ask` goes first because only the asker's
   channel sees it; a proactive answer appears unasked.
2. **Then `ANSWER_FORMAT=v2`** for `/lyvure-ask`. It needs a checker model:
   `ANSWER_V2_CHECK_MODEL` (or, unset, `GROUNDING_CHECK_MODEL`). Without one the
   bot refuses to start rather than send unchecked answers. **The checker must
   come from a different vendor than the model that writes the answer**
   (`ANSWER_V2_MODEL`, or `SYNTHESIS_MODEL` when that is unset): a model does
   not reliably catch its own mistakes. The code cannot tell vendors apart, so
   this is the operator's check, not the bot's. The measured model choices are
   in the private P4 report.
3. **Last, `PROACTIVE_ANSWER_FORMAT=v2`.** Proactive relief posts without being
   asked, so it goes only after `/lyvure-ask` has run on v2 without surprises.
   The same checker requirement applies, and the checker must be a different
   vendor from `PROACTIVE_MODEL` (or `SYNTHESIS_MODEL` when that is unset). The
   proactive calibration and its model choices are in the private P5 report.

## Before each step: look at it

Run `/lyvure-operator-preview` in a test server. It is only available to the user
set in `OPERATOR_DISCORD_USER_ID`, its replies are visible only to that user,
and it makes no model call, writes no ledger row and reads no database. It
shows thirteen samples from invented facts, whatever the switches say:

* seven answer cards of the v2 format (an answer with three points, a
  conflict, an "unclear whether both apply" answer with the "Not recorded"
  line, the possibly-related reply, the daily-limit reply, an error, a
  proactive answer);
* six card looks (digest, onboarding, `/lyvure-plan` on Free and on Pro, the
  Pro-only refusal, a confirmation).

With its option `samples:6d` it shows the Stufe 6d samples instead: four
answer looks (a legacy `/lyvure-ask` answer with its source buttons, a legacy
proactive answer, the possibly-related reply, an error), then five screens that
are not cards and have no switch (`/lyvure-help` for an admin and for a member,
the first setup screen, the setup summary, a setup result with a skipped
channel). Channels in the setup samples are invented IDs and show as Discord's
placeholder for an unknown channel.

Its option `style` shows `both` (the default), `embed` or `container`, so both
values of `ANSWER_CARD_STYLE` can be judged before choosing one.

The labels follow the Discord client's language, so switch the client language
to check another locale. The invented facts themselves exist only in English
and German: in the other seven locales the labels are translated and the fact
texts stay English. An automated test renders every sample in all nine locales
and both styles and holds each message to Discord's limits
(`tests/test_operator_preview_locales.py`).

## Switching one setting on

The examples use the fresh checkout path. For an existing installation use
its actual directory and env file throughout.

1. Take a backup as in DEPLOYMENT.md, "Redeploying after a code change"
   (verified pair, separate secret escrow and the previous image).
2. Append only this step's line to `~/projects/lyvure/.env`, for example
   `NOTICE_LOOK=card`, or, for the answer format, `ANSWER_FORMAT=v2` together
   with `ANSWER_V2_CHECK_MODEL=<checker>` and, where the P4 report says so, the
   provider and reasoning lines. Keep only key names in any note or log.
3. Restart the bot only: `docker compose up -d --force-recreate --no-deps lyvure`.
   Settings are read once at startup; nothing changes until this restart.

## Checks after each step

* The log shows `Lyvure is ready` and no `Traceback` or `CRITICAL`. A refused
  value (a typo, `v2` without a checker) shows up here as a validation error
  and the bot does not start; roll back as below.
* `grep -E '^(DIGEST_LOOK|ONBOARDING_LOOK|PLAN_LOOK|NOTICE_LOOK|ANSWER_FORMAT|PROACTIVE_ANSWER_FORMAT|ANSWER_CARD_STYLE)=' ~/projects/lyvure/.env`
  shows exactly the lines you meant to set.
* Trigger the changed message once in the test server and compare it with the
  preview: a setting confirmation (`/lyvure-config`) for `NOTICE_LOOK`,
  `/lyvure-plan` for `PLAN_LOOK`, a new member joining a server with onboarding
  on for `ONBOARDING_LOOK`, the next digest for `DIGEST_LOOK`.
* For `ANSWER_FORMAT=v2`: ask a few questions with `/lyvure-ask`. Each answer
  writes one log line with counts only, for example
  `/lyvure-ask v2 answer in guild 1000…: grounded (2 point(s), 3 source(s), answers_question=True)`.
  `ungrounded` or `check_failed` means the asker got the honest "couldn't
  verify" notice instead of the answer; many of them mean the checker and the
  answer model do not fit together.
* For `PROACTIVE_ANSWER_FORMAT=v2`: watch the proactive log lines for a day in
  a server with proactive relief on in at least one channel. The daily caps and
  the cooldown are unchanged by the format.

## Rollback

Remove the line you appended (or set it back to its default: `classic` for the
looks, `legacy` for the formats) and restart the bot with the same command as
in step 3. None of these settings touches the database, so switching back
needs no migration and loses nothing: a v2 answer writes the same single
`ask_calls` row as a legacy one.

## Web setup (Stufe 4): `INTERNAL_SETUP_API_ENABLED`

The dashboard and `/lyvure-setup` share four feature choices and the
language of automatic posts. The bot serves `overview`, `state` and `apply`
on its internal API. The web switch defaults to `false` and depends on
`INTERNAL_API_SECRET`. It does not disable Discord setup or `/lyvure-health`.

**6j verification**

1. Run `python scripts/setup_acceptance.py` and `python scripts/benchmark_setup.py`
   locally with the bot and web test dependencies. Neither needs live services.
2. Back up the database. Start the new bot first. It adds `guild_locale`
   and a nullable `proactive_signals.withheld_reason`. Wait for command sync,
   then rebuild the web backend and frontend together.
3. On a new deployment, first check the disabled notice. When the operator
   enables `INTERNAL_SETUP_API_ENABLED`, verify a fresh server through the
   welcome button and a second through the dashboard. Review a channel and
   language, confirm the first fact and ask a question with a known source.
   Proactive answers also need access, sufficient evidence and a quiet chat.
4. Compare `/lyvure-health` with the web server check. Inspect channel permissions,
   Message Content, Server Members, any paused feature and the effective
   language. The check sees the bot’s current Discord state. Verify settings
   in the Developer Portal separately.
5. Edit the same server on both surfaces. A stale save requires another review.
   A deleted channel must be named as skipped. Simulate a storage failure
   locally and verify that no accepted edit persists.

**Rollback.** Turning the web switch off leaves saved settings intact. If
reverting images, keep web and bot contracts together. Older images ignore
the new diagnostic and language fields. Keep the backup for recovery.

## Web knowledge and review (Stufe 5): `INTERNAL_KNOWLEDGE_API_ENABLED`, `INTERNAL_REVIEW_API_ENABLED`

Inside a server, the web dashboard can show the server's knowledge, its open
candidates and a data overview, and confirm or discard candidates -- the same
decisions as `/lyvure-pending`. Two bot settings, both `false` by default:

- `INTERNAL_KNOWLEDGE_API_ENABLED` -- the reads (facts, a fact's history and
  links, the candidate list, the data overview). Off: every area shows a calm
  "not switched on yet" notice.
- `INTERNAL_REVIEW_API_ENABLED` -- confirm and discard. Effective only while
  the read switch is on as well. Off: the inbox can be read, and a decision
  attempt says deciding is not switched on yet.

Both need `INTERNAL_API_SECRET`. Switch them on in this order, each step
checked before the next:

1. **Deploy the bot with both switches off.** The new routes exist and answer
   `knowledge_disabled` / `review_disabled`. `/lyvure-pending`, `/lyvure-facts`
   and every other command behave as before. The log line reads `Internal
   billing API listening on ... (web dashboard setup ..., knowledge off,
   review off)`.
2. **Deploy the web stack.** Each server's setup page now has the row Setup |
   Knowledge | Review | Data; the three new areas show the notice. A web
   stack deployed before the bot shows "this version can't show its knowledge
   on the web yet" instead (the bot answers 404) -- harmless, but deploy the
   bot first.
3. **Check on the test server**, switches still off: sign in as an admin, open
   each of the three areas, confirm the notice.
4. **Switch the reads on**: append `INTERNAL_KNOWLEDGE_API_ENABLED=true` to
   the bot's `.env` and restart the bot only, as in "Switching one setting
   on". The log line now ends `knowledge on, review off)`. Run the read part
   of the pull request's click checklist: compare the Knowledge list with
   `/lyvure-facts list`, open a fact's history, read the Data page, try as a
   non-admin.
5. **Switch decisions on**: append `INTERNAL_REVIEW_API_ENABLED=true` and
   restart the bot only. The log line ends `knowledge on, review on)`. Run the
   rest of the checklist: confirm one candidate and find it in `/lyvure-facts
   list`, discard one, decide the same candidate in two tabs, and confirm a
   contradiction candidate through its second step.

**Rollback:** remove the review line to stop decisions while keeping the
reads, or both lines to close everything; restart the bot. The web needs no
change. Nothing in the database depends on either switch; candidates already
decided stay decided, as they would after `/lyvure-pending`.

## Plans and quotas (Stufe 6a): `PLAN_TIERS_ENABLED`

One bot setting, `false` by default, turns the single Pro plan into three --
Free, Pro and Pro Plus -- with a monthly AI-answer quota, the limits in
CONFIGURATION.md ("Plans and quotas (Stufe 6a)"), a 14-day trial for new
servers and two cost brakes. With tier limits off, the existing Free/Pro
feature gates still follow billing enforcement. With tiers on and
`BILLING_MODE=disabled`, all servers use Pro limits without a trial or sale.

**6i rollout.** Run `python scripts/billing_acceptance.py` offline.
Review any explicit `PLAN_*_FULL_USE_COST_EUR` overrides. Remove copied
pre-6i defaults to let the compiled reference and the single factor apply.
Keep intentional overrides in units of one full-use month. No price,
tier switch or provider setting changes automatically.
Rebuild the bot, backend and frontend together. Start the bot first to
add `checkout_leases`, `plan_notices` and `proactive_posts.pending` before
the web can use the new contract. Avoid running older web writers in
parallel. Verify cancellation at period end and disable plan switching in
the hosted portal. Check the support path for former managers.

Exercise a declined card and a successful upgrade in test mode. On a
payment confirmation with delayed sync, wait for the bot to catch up.
Do not start a second payment. Verify the billed interval and the regular
target price, including the loss of any founder rate. A partially prepared
downgrade can be completed or cleared. While checkout is open, a different
payer waits for activation or expiry. A checkout return alone proves neither.

If rolling back 6i, first stop new sales and reconcile outstanding sessions,
including any still held by the lease. The older writer does not enforce
leases or pending answer reservations. Keep the new tables and columns.

Switch it on in this order, each step checked before the next:

1. **On a new deployment, start with the switch off.** Confirm the bot
   reports ready and both web services speak the current internal API.
2. **On the test server, set `BILLING_MODE=enforced`** (with
   `INTERNAL_API_SECRET`, as in DEPLOYMENT.md) if it is not enforced yet, and
   restart the bot only. This is still the two-plan behaviour.
3. **Append `PLAN_TIERS_ENABLED=true`** and restart the bot only, as in
   "Switching one setting on". At start the bot offers every server it is in a
   trial -- only servers whose knowledge base is empty and that never had one
   get it; each start logs `Started a 14-day trial for a new server`.
4. **Run the test matrix** on test servers:
   - **Free:** a server in neither list. `/lyvure-plan` shows Free, this month's
     and today's AI answers with their reset dates; `/lyvure-config` refuses
     proactive relief and a third capture channel; the digest cannot be
     switched on; `/lyvure-ask` still answers.
   - **Pro:** put the server ID in `BILLING_COMPLIMENTARY_GUILD_IDS`, restart.
     `/lyvure-plan` shows Pro and 750 answers a month.
   - **Pro Plus:** put the server ID in `BILLING_COMPLIMENTARY_PLUS_GUILD_IDS`,
     restart. `/lyvure-plan` shows Pro Plus and 2,500 answers a month.
   - **Trial:** invite the bot to a fresh, empty server. `/lyvure-plan` shows Pro
     with the trial's end date. Kick and re-invite it: no second trial.
   - **Limits:** set deliberately low values on the test server for one
     restart, for example `PLAN_FREE_MONTHLY_ANSWERS=2`,
     `PLAN_FREE_MEMBER_DAILY_ANSWERS=1` and `PLAN_FREE_CAPTURE_DAILY_BATCHES=1`.
     The third `/lyvure-ask` answers privately with the stored facts and the
     date answers come back; a second question by the same member that day
     the same with "tomorrow"; extraction holds further batches and
     `/lyvure-plan` names the messages waiting. Remove the low values afterwards
     and restart.
   - **Optional notices:** in a manager-only text channel, deny View
     Channel to everyone by default and allow only managers and Lyvure.
     Use `/lyvure-plan notices:true` there. At most one 80% and one 100%
     notice per UTC month can be sent. A failed send is never retried.
   Each `/lyvure-ask` writes one count-only log line naming the plan, for
   example `/lyvure-ask in guild 1000…: granted (free plan; month 1 of 100, ...)`.

**Rollback:** remove the `PLAN_TIERS_ENABLED` line and recreate the bot
(`docker compose up -d --force-recreate --no-deps lyvure`). Nothing is lost and
nothing needs a migration: the new tables stay and are read again the next
time the switch is on, so a trial already given is never given twice and the
once-per-server import stays used.

**Daily admission.** In `warn` mode, review the projected
`Cross-guild operator budget exceeded` warnings against real invoices.
The operator can set `CROSS_GUILD_BUDGET_MODE=hard` and restart the bot.
Each reservation, including a retry, must then fit the remaining
`CROSS_GUILD_DAILY_BUDGET_USD` across seven ledgers in one transaction.
Exact fits pass. A smaller call may still fit after a larger one is refused.
The UTC day resets at midnight. Fixed estimates cannot cap a vendor invoice.

## Proactive diagnosis and threads (Stufe 6c): `PROACTIVE_FOLLOW_THREADS`

Deploying Stufe 6c changes no behaviour with the defaults. At start the bot
adds, empty or by `ALTER TABLE`, two columns to `proactive_signals`
(`synthesis_outcome`, `call_failure_kind`), the table `proactive_intake`
(counts per server, UTC day and reason of messages stopped before the gate)
and six day indexes on the spend ledgers. Only the bot is redeployed.

**Reading why Lyvure stays silent.** On the host, with the bot running:

```
docker compose exec lyvure python -m lyvure.db.proactive_diagnosis data/lyvure.db --days 14
```

It reads `DATABASE_ENCRYPTION_KEY` from the container's environment (never
from the command line), prints counts only -- no message text, no member ID,
no key -- and ends with plain-language hints (no channel switched on, thread
messages ignored, plan pauses, the daily cap spent on chat, model calls
failing because of the key). `--guild <id>` limits it to one server, `--json`
prints the numbers for a script. Rows from before 6c show as "not recorded".

**Following threads.** `PROACTIVE_FOLLOW_THREADS=true` lets a message in a
public thread of a switched-on channel reach the gate under its parent's
switch and its parent's cooldown; private threads are never followed. Switch
it on only after the diagnosis shows `thread_not_followed` counts, then
watch `/lyvure-debug-signals` and the diagnosis for a day. Rollback: set it back
to `false` and restart the bot; nothing is stored differently.

## Proactive relief answers more often (Stufe 6g)

Unlike the earlier stages, Stufe 6g changes live behaviour with its defaults,
because each change was measured better on the invented acceptance cases
(docs/QUALITY_STANDARD.md) and none of them can post anything the answer check
would not pass. Only the bot is redeployed. At start it adds, by
`ALTER TABLE`, two columns to `proactive_escalations` (`stood_down_at`,
`extra_answer_calls`) and two to `proactive_signals` (`call_cut_off`,
`answer_retried`); existing rows read as "not stood down", "no extra call",
"not recorded". Nothing is rewritten and the encrypted database is altered the
same way.

What changes with the defaults:

- **A silent escalation holds its channel for `PROACTIVE_SILENT_COOLDOWN_SECONDS`
  (60), not for the whole `PROACTIVE_COOLDOWN_SECONDS`.** An escalation that
  ended without a post (declined, refused by the check, a failed call, the
  conversation moved on) used to block the channel as if Lyvure had answered.
  A post still holds it for the full cooldown, and the daily cap still counts
  every escalation. The setting may not exceed the cooldown; the bot refuses
  to start otherwise.
- **A cut-off or transport-failed answer call is retried once**
  (`PROACTIVE_ANSWER_RETRIES`, 0 or 1), only while the question is still
  fresh, and the extra call is counted in the cross-guild budget and the cost
  brakes. `PROACTIVE_RETRY_REASONING` (empty = the route's own setting) sets
  the retry's reasoning effort; `off` is recommended for a reasoning model
  whose first reply ran out of output tokens.
- **The proactive v2 prompt reads values with a named period as
  complementary** (a summer place next to the usual place) and leaves a
  conflict about an unasked detail out of the answer. `/lyvure-ask`'s contract
  is byte for byte unchanged.

**Checking it.** `/lyvure-debug-signals` now ends every paid attempt that did not
post with its reason, in the server's language (for example "reason: answer
cut off", "reason: check refused (after a retry)"). The
diagnosis counts cut-offs and retried calls:

```
docker compose exec lyvure python -m lyvure.db.proactive_diagnosis data/lyvure.db --days 14
```

**Rollback**, each on its own, then restart the bot:
`PROACTIVE_SILENT_COOLDOWN_SECONDS` = the value of `PROACTIVE_COOLDOWN_SECONDS`
restores the old cooldown; `PROACTIVE_ANSWER_RETRIES=0` turns the retry off.
The prompt change is rolled back only with the code. The added columns stay
and are harmless to older code.

## Dispatch and retrieval (6g.1)

The retry history added in #34 survives this upgrade. Check
`first_failure_kind` even on successful retries. The new `withheld_reason`
records additional delivery stops such as a plan change or a date gap.
Older rows fall back to `delivery_stop`. No new switch.
The bot watches conversations from receipt, checks every cited source at
dispatch and keeps ordinary chat silent on conflicting evidence.

The vector index is local to each open database. Temporary SQLite triggers
invalidate guilds on changes. Other connections' commits invalidate all
entries. At most 64 guilds and an estimated 128 MiB of completed indexes
stay cached per connection. Allow extra space for two concurrent builds
and active readers. Restarting clears the cache. Use
`python scripts/benchmark_similarity.py --hot-path` on synthetic data.

### Dates in v2

Both triggers use the message or interaction creation time in UTC.
A bare weekday includes today and “next”
means the first subsequent occurrence. A source's relative day uses the
original Discord timestamp, with creation time as a fallback. Only resolved
calendar information from the question reaches the checker. A missing day
costs no direct answer slot. Expect a localized gap on `/lyvure-ask` and silence
in chat. Check this with different weekdays, midnight UTC, overlapping dates,
seasonal windows and dated exceptions. An unanchored alternating schedule
can describe a routine but cannot confirm a specific occurrence. Test two
distinct hours on one timetable. An answer must name the hour for the
requested day. Keep future, seasonal and alternating qualifications intact.

This is a bounded calendar grammar for the nine locales. Ambiguous dates,
exceptions and unsupported combinations may cost recall. Keep the independent
checker and the final active-source check enabled. No change to legacy prompts,
model selection, defaults or schema.

## Knowledge care (Stufe 6h)

Knowledge care is on with the defaults (`CARE_SCAN_ENABLED=true`), because it
only proposes: nothing about a server's knowledge changes until a moderator
presses a button in `/lyvure-pending`. Only the bot is redeployed; the web is
unchanged. At start the bot creates four tables (`care_suggestions`,
`care_pair_verdicts`, `care_calls`, `care_scan_state`) with
`CREATE TABLE IF NOT EXISTS`; nothing existing is altered or rewritten, and an
encrypted database gets them the same way (tested on a pre-6h file, plain and
SQLCipher).

What changes with the defaults:

- **A scan per server**, after a fact becomes active (30 s debounce) and once
  per UTC day: duplicates (the same sentence with an introduction) and
  one-off events that are over are found by code, free; pairs that may
  replace or contradict each other go to the supersession judge
  (`SUPERSESSION_MODEL`). The judge's calls come out of the guild's daily
  supersession budget (`SUPERSESSION_DAILY_CAP` with plans off, the plan's
  `PLAN_*_SUPERSESSION_DAILY_HINTS` with plans on), at most
  `CARE_DAILY_JUDGEMENTS` (20) of them, and are counted in the cross-guild
  budget as their own ledger. Care and extraction claim the shared limit
  atomically. A recorded verdict avoids judging the same pair again.
  The event date and the next day are protected. A dated one-off event
  can first be suggested for retirement two days after the event.
- **A server with existing facts has a backlog.** The newest facts are judged
  first, so new problems are found the day they arrive; older pairs follow at
  the daily number. On an invented server, about 1.5 candidate pairs per fact.
- **`/lyvure-pending` shows the suggestions after the candidates**, one at a
  time, each with one button that retires the right fact and an Undo. A
  candidate that looks like a replacement gets "Confirm and replace #N".
  When the last scan paused (today's number used up, the budget, a failed
  call, no model, the plan), it says so in one sentence with the number of
  pairs waiting.
- **The digest names how many suggestions wait** (`DIGEST_CARE_LINE`), never a
  fact, and makes no model call.
- **The moderator commands take facts by text**: `/lyvure-supersede`,
  `/lyvure-link`, `/lyvure-unlink`, `/lyvure-forget` and `/lyvure-facts fact:` offer
  the matching facts as you type (Manage Server only); `/lyvure-facts page:`
  pages the list; `/lyvure-facts fact:` shows a fact's status, history and links
  and can reactivate a retired one.

**Checking it.** After the restart the log shows one line
`Care sweeper started: on, every 900s, up to 20 judge call(s) and 10
suggestion(s) per guild per UTC day`, and per scanned server one content-free
line `Care scan of guild <id>: <n> facts, <n> new suggestion(s), <n> judge
call(s), <n> pair(s) waiting, outcome <outcome>`. In Discord, `/lyvure-pending`
lists the suggestions after the candidates, or names why the check paused.
Review the private pending queue on that server. Use the paired backup and
inspection procedure in [DEPLOYMENT.md](../DEPLOYMENT.md) for storage drills.
Keep guild and suggestion details out of service logs and support tickets.

**Rollback**, each on its own, then restart the bot: `CARE_SCAN_ENABLED=false`
stops new scans and calls (open suggestions stay decidable);
`CARE_DAILY_JUDGEMENTS=0` keeps only the free code checks;
`DIGEST_CARE_LINE=false` removes the digest line. The tables stay and are
harmless to older code; a decision a moderator made stays made (its Undo button
works while the review message is open; afterwards `/lyvure-facts fact:`
reactivates a retired fact).
