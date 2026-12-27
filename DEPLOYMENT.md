# Deployment Runbook: Netcup VPS

This runbook describes the target deployment after the rename. A merge
does not switch the host, domains, Discord application or payment settings.

## 6q.5 cutover and rollback

**Before a separately approved rollout**, check the [stage 7 gates](docs/ROADMAP.md#stage-7--fixed-decisions-and-release-gates).
The offline checks cover the templates. Starting the real bot syncs commands.
Keep the previous commit, image IDs, both private env files, Compose project
names, mounts, proxy configuration and backup jobs available for rollback.

1. In a private copy of `web/.env`, migrate the 72 supported key names from
   `AURA_WEB_*` to `LYVURE_WEB_*`. Check shell, overrides and build arguments.
   From the repo root, before Compose can drop or merge host variables, run
   `PYTHONPATH=web/backend python -c 'from lyvure_web.config import load_web_settings; load_web_settings()'`.
   The backend rejects old, mixed, unknown and duplicate web keys within a
   source. A valid process value can override the same file key. Check cookie
   overrides and URLs separately. Keep the bot env names and existing secrets.
2. Pause checkout and writes. Drain requests, stop the old web project first
   and then the bot using their **original** Compose files and project names.
   Preserve sidecars and the mount. Never run two writers or overlap the web
   subnets. Check ownership for bot UID 1000 and web UID 1001.
3. For an existing installation set `DATABASE_PATH` explicitly to the actual
   file, including `data/aura.db` where applicable. A fresh install defaults to
   `data/lyvure.db`. Keep `DELETION_LEDGER_PATH`, the key and the schema intact.
   Leave plaintext development files in place. For SQLCipher follow the
   [backup](#online-backup-and-ledger-custody) and [restore](#restore-drill-and-cutover)
   procedures. Substitute the actual input filenames throughout. Both versions
   read either snapshot via explicit paths. New pairs contain `lyvure.db` and
   `deletion-ledger.db`. Verify the pair before starting.
4. Rebuild all images including the frontend rewrite. Start project `lyvure`
   first, check health and `http://lyvure-bot:8081` on `lyvure-billing`, then
   bring up `lyvure-web` and check the proxy. The browser sends
   `X-Lyvure-Request`. Reload and sign in again with `lyvure_session` and
   `lyvure_oauth_state`. Restart pending OAuth flows. API, callback and
   webhook paths stay unchanged. Check host-specific provider URLs separately.

The bot registers 22 `/lyvure-*` commands, `/ping` and the localized
`Add as Lyvure Fact` message menu. Existing `aura:welcome:setup` buttons
still work for the same application. New messages use `lyvure:welcome:setup`.
Quote detection accepts both `> Aura:` and `> Lyvure:`. The prompt regression
check normalizes the product name for comparison with the measured version.
Keep the ledger seed `aura-privacy-v2` and
Stripe contracts `aura_guild_id`, `aura_discord_user_id`, `aura-checkout:v3`,
`aura-plan-change:v1` and `aura_guild_pro_checkout_qxmvrtlk` unchanged.

**Rollback.** Block writes and stop the new stack in the same order. Restore
the previous images, env files, networks, mount and proxy together. Reuse
the cold pair only if no writes occurred, including at startup. Otherwise
preserve the latest state and prefer the verified current pair with explicit
paths on the old version. If recovery is required, restore into a fresh
directory with the latest independent ledger and trusted `--expect-head`.
Verify deletion replay and pair integrity, reconcile later writes, payment
events and subscriptions, then check bot health, command sync, login and web
permissions before reopening. Stay offline if the latest history is uncertain.
The old release cannot handle new button IDs. Keep the new messages for
replacement after the next approved switch.

## Topology

The examples use `~/projects/lyvure` for a fresh checkout. For an existing
installation use the actual path throughout, including `~/projects/aura`
where applicable. Keep mounts, env files and scheduled jobs in place.

- Host: `netcup-vps` (SSH alias; see `~/.ssh/config` on the deploying machine)
- Directory: `~/projects/lyvure` — sibling to `~/projects/epiphyte`, not nested
  inside it and not sharing any files with it
- Container: `lyvure-lyvure-1`, built from this repo's `Dockerfile`, brought up
  via this repo's `docker-compose.yml`
- `./data` is mounted at `/app/data` for the bot (UID 1000). Keep
  `lyvure.db` and the independent `deletion-ledger.db` together during normal
  operation. Recovery requires the newest ledger.
- No bot ports are published. Setting `INTERNAL_API_SECRET` enables the
  authenticated bot API on the private billing network. Discord and the
  configured model provider use outbound connections.
- Both Lyvure and Epiphyte run under Docker Compose's `restart: unless-stopped`
  policy, independently. Neither shares a network, volume, or process with
  the other.
- The web interface (`web/`) is a third, separate compose project
  (`lyvure-web`), reached at `https://lyvure.app` through the host's
  existing Caddy. See "The web interface on the server" below.

## First-time setup

These steps assume key-based SSH access from the deploying machine to
`netcup-vps` is already configured (the same access used for Epiphyte and
the portfolio site).

1. **Create the directory** (sibling to Epiphyte's, same ownership):
   ```
   ssh netcup-vps "mkdir -p ~/projects/lyvure"
   ```

2. **Clone the repo** (public repo, plain HTTPS — matches Epiphyte's
   git-based deployment convention, no credentials needed):
   ```
   ssh netcup-vps "cd ~/projects/lyvure && git clone https://github.com/timur-manjosov/aura.git ."
   ```
   Confirm `Dockerfile` and `docker-compose.yml` are present and match this
   repo's committed versions (`diff` them against the local copies — they
   should be byte-identical).

3. **Update the local `.env` first, manually, outside of any AI tooling** —
   this is where the real Discord bot token and the funded OpenRouter key
   live. Never commit this file or pass it through git.

4. **Transfer `.env` to the VPS via `scp`** (encrypted, direct copy — never
   via git, never through a logged channel):
   ```
   scp .env netcup-vps:~/projects/lyvure/.env
   ssh netcup-vps "chmod 600 ~/projects/lyvure/.env"
   ```
   Verify the transfer with a checksum comparison (`sha256sum` on both
   sides) and confirm `git check-ignore -v .env` reports it ignored on the
   VPS checkout, not just locally.

5. **Confirm the volume mount** in `docker-compose.yml` includes
   `./data:/app/data` — this is what makes the database durable across
   restarts/rebuilds. It's already in this repo's compose file; nothing to
   configure here beyond checking it wasn't accidentally dropped in transit.

6. **Stop any local (ThinkPad) instance completely** before bringing the VPS
   one up — two processes must never hold the same Discord token at once.
   Confirm with:
   ```
   docker ps --filter name=lyvure
   pgrep -af "python.*lyvure.main"
   ```
   Both should return nothing.

7. Build the image and follow [New encrypted installation](#new-encrypted-installation)
   before connecting a new bot. Confirm both files exist, then start with
   `docker compose up -d --no-deps lyvure` on the host.

8. **Verify:**
   ```
   ssh netcup-vps "docker ps --filter name=lyvure"
   ssh netcup-vps "docker logs lyvure-lyvure-1 --tail 40"
   ```
   Look for `Lyvure is ready, serving … guild(s)` with no errors/tracebacks
   above it. Then, in Discord: right-click a message → **Apps** → **"Add as
   Lyvure Fact"**, submit a test fact, and run `/lyvure-ask` to confirm it's
   retrieved and cited correctly from the live VPS instance.

9. **Confirm Epiphyte is unaffected** — check its container status, recent
   logs, and `data/` directory before and after the Lyvure deploy. It should
   show no restarts, no errors, and an unchanged data directory.

## Redeploying after a code change

For the **first** upgrade from #36, follow
[the migration procedure](#first-upgrade-from-36). For an installation already
on #37, follow [the rehearsal upgrade](#upgrade-from-37-for-the-integrated-rehearsal).
For later redeployments
verify the current revision, retain the previous image and follow
[online backup and ledger custody](#online-backup-and-ledger-custody).
Keep secrets in the operator vault, separate from database backups. Check
the intents below and review schema compatibility before rebuilding.

```bash
git pull --ff-only
docker compose up -d --no-deps --build lyvure
docker compose logs --tail 60 lyvure
```

Wait for successful startup and verify the live pair. When the web project
also changes, run the following after the bot is ready.

```bash
docker compose -f web/docker-compose.yml up -d --build
curl --fail --silent --show-error --max-time 5 http://127.0.0.1:3000/api/health
curl --fail --silent --show-error --max-time 5 'http://127.0.0.1:3000/api/health?ready=1'
```

Use the configured frontend port if different. Check the [monitoring
guide](#monitoring-and-response). One healthy liveness response cannot
confirm a deployment.

**Pre-deploy intent check.** Before deploying any change that adds a new
gateway intent, confirm the matching setting is already enabled under Bot >
Privileged Gateway Intents in the Discord Developer Portal — *before*
running the deploy, not after it crash-loops. `build_intents()` in
`src/lyvure/main.py` currently requests:

| Intent (code) | Portal setting | Required by |
|---|---|---|
| `intents.message_content` | Message Content Intent | reading message text (fact capture, extraction, backfill) |
| `intents.members` | Server Members Intent | `on_member_join` (Phase 3d onboarding) |

Both are privileged: requesting either in code while its portal setting is
off makes Discord refuse the entire gateway connection
(`discord.errors.PrivilegedIntentsRequired`), taking down the whole bot in a
crash-loop under `restart: unless-stopped` — not just the feature that
needed it. This is not a hypothetical; it happened on 2026-08-27 (see
`reports/deployment-2026-08-27.txt`).

## Automatic fact extraction (Phase 3a)

Extraction runs as a sibling to Trigger 2 (proactive relief), not on top of
it — enabling one per channel via `/lyvure-config` does not enable the other.
It has its own five `.env` values, all documented in full in
`.env.example`; the operational summary an operator needs at deploy time:

- `EXTRACTION_MODEL` — the distillation model. Falls back to
  `SYNTHESIS_MODEL` when unset, same seam as `PROACTIVE_MODEL`.
- `EXTRACTION_BATCH_WINDOW_SECONDS` / `EXTRACTION_BATCH_MAX_MESSAGES` — how
  long candidate messages accumulate per channel, and the hard cap per
  distillation call, before one batch is distilled.
- `EXTRACTION_DAILY_CAP` — the per-guild ceiling on distillation calls per
  UTC day (0 disables automatic extraction entirely), the same kind of spend
  bound `PROACTIVE_DAILY_CAP` is for Trigger 2.
- `EXTRACTION_DEDUP_SIMILARITY_THRESHOLD` — similarity at or above which a
  new candidate is flagged in `/lyvure-pending` as possibly restating an
  existing active fact. Advisory only — it never blocks, stages, or
  supersedes anything on its own.
- `SUPERSESSION_MODEL` / `SUPERSESSION_DAILY_CAP` (Phase 3a-3) — the second
  paid call in this path and its own independent spend bound. It runs only
  for candidates that cleared the dedup threshold above, and judges what the
  similarity means: replacement, complement, conflict, or coincidence. The
  model falls back to `SYNTHESIS_MODEL` when unset; the cap is per guild per
  UTC day and, when it binds, costs nothing but the judgement — the candidate
  is still staged and still reviewed with the plain similarity hint. `0`
  turns the judgement off entirely and leaves the rest of extraction working.

The durable queue holds references. Raw bodies stay in a bounded memory
window. After restart Lyvure must be able to read message history again.
Withdrawn or edited inputs are excluded. Investigate missing channel
permissions and high-water alarms before increasing capture volume.

None of these are new required values — a `.env` that predates Phase 3a
still starts cleanly, with extraction simply never enqueuing anything until
a moderator opts a channel in with `/lyvure-config`. A database that predates
Phase 3a-3 is migrated in place at startup (two nullable columns added to
`pending_facts`); there is nothing to run by hand and no data to move.

**`/lyvure-pending`** is the human gate in front of this path: mod-gated on
`manage_guild` (the same permission every other Lyvure configuration and fact
command uses), it shows the oldest unreviewed extracted candidate one at a
time — the distilled sentence, a permalink to its source message, and an
advisory dedup hint if it may restate an existing fact — with confirm/discard
buttons. Nothing extraction produces becomes a real, citable fact until a
moderator confirms it here; running the command again after resolving one
candidate shows the next. Worth exercising once after a first-time setup, the
same way step 8 above exercises `/lyvure-ask`: opt a channel in, post a
factual message, wait out `EXTRACTION_BATCH_WINDOW_SECONDS`, then run
`/lyvure-pending` and confirm the candidate appears.

Where a candidate may restate an existing fact, the review also shows the
Phase 3a-3 judgement and the model's reasoning. **A conflict looks
different on purpose:** the embed turns red, the relationship field carries a
⚠️ marker, and — unlike every other case — it offers no next command to run,
because the two facts disagree on the same detail and nothing in either says
which is current. That is the case to open both source messages before
deciding. The other three judgements are ordinary information: a replacement
offers confirmation with replacement when the referenced fact is still current, a complement says no
supersession is needed, and an unrelated verdict means the similarity was a
false positive. **Lyvure never acts on any of them by itself.**

## Backfilling a channel's existing history (Phase 3b)

Extraction only ever sees messages written *after* a channel was opted in.
Backfill applies the same chain — first filter, distillation, dedup hint,
supersession proposal — to what was written before that, on a moderator's
explicit request.

```
/lyvure-backfill start channel:#announcements
/lyvure-backfill start channel:#announcements since:2025-03-14
/lyvure-backfill status
/lyvure-backfill pause  channel:#announcements
/lyvure-backfill cancel channel:#announcements
```

Mod-gated on `manage_guild`, like every other Lyvure configuration command, and
it **refuses a channel extraction is not already enabled for** — reading a
channel's whole history is a separate decision from reading its new messages,
and one command must not carry both. `since:` is a UTC date written
`YYYY-MM-DD`; leaving it off reads the whole available history. There is no
`resume` subcommand: `start` on a paused run resumes it exactly where it
stopped, and the reply says which of the two happened.

**Three `.env` values, all documented in full in `.env.example`:**

- `BACKFILL_DAILY_CAP` (default 30) — the per-guild ceiling on backfill
  distillation calls per UTC day, and deliberately **not** a share of
  `EXTRACTION_DAILY_CAP`. Sharing one number would let a backfill of a
  two-year channel consume the whole day's budget for extracting the messages
  members are writing right now, which from the outside is indistinguishable
  from extraction having broken. `0` stops every backfill without touching
  live extraction and without losing anyone's place.
- `BACKFILL_PAGE_PAUSE_SECONDS` (default 1.0) — the wait between two history
  page requests. discord.py already honours Discord's rate limits underneath
  this; the pause is what keeps Lyvure from having to be told.
- `BACKFILL_CHECK_INTERVAL_SECONDS` (default 30) — how often the worker looks
  for runs when idle. **Not** how fast a run progresses: an active run
  advances batch after batch.

**What to expect operationally.** A run over a large channel takes days, on
purpose. When the daily cap binds, the run keeps its position and resumes
after midnight UTC — `/lyvure-backfill status` shows today's budget alongside
each run's progress precisely so that "waiting on the cap" and "stalled" are
never the same picture. Progress is reported as a **position**, not a
percentage: Lyvure cannot know how many messages a channel holds without reading
all of them, so it names the date it has read up to and links the message it
stopped at.

**How long a run takes, and the lever if that is too long.** Measured against a
2,127-message corpus (`reports/phase-3b.txt` Section 7), scaled linearly:

| history | distillation calls | days at cap 30 | total spend |
|---|---|---|---|
| 10,000 messages | ~75 | 3 | ~$0.50 |
| 50,000 messages | ~376 | 13 | ~$2.49 |
| 200,000 messages | ~1,500 | 51 | ~$9.95 |

**The days column is the one to look at, not the spend column.** A backfill's
total cost is fixed by how much history there is; `BACKFILL_DAILY_CAP` only
decides how many days it takes to spend it. For a one-off backfill of a large
channel, raise the cap for the duration and put it back afterwards — the cap's
job is to stop a backfill dominating a day's API usage, not to stop it costing
$10 once. Spend figures are estimates from a token model at live OpenRouter
pricing, not billed figures.

**A restart mid-run costs nothing.** The position is written to the database
after every batch, never held in memory, so a `docker compose up -d --build`
in the middle of a multi-day backfill continues from exactly where it stopped.
No message is skipped, and no message is proposed twice.

**Nothing overlaps with live extraction.** A run's upper bound is the moment
it was started, and messages the live path is already holding — or has already
produced a candidate from — are skipped individually. A candidate a moderator
already confirmed or discarded is never put back in front of them.

**Everything it finds goes to `/lyvure-pending`**, exactly like live extraction,
and becomes a fact only when a moderator confirms it there. Expect
substantially more candidates than live traffic produces — a year of
announcements at once rather than a trickle — which is worth knowing before
starting a run on a busy channel.

Two states worth recognising in `/lyvure-backfill status`:

- **Stopped** — the channel could not be read (deleted, or Lyvure lost *Read
  Message History* there). Fix the permission and start a new run; the old
  one's position is kept as a record but is never resumed.
- **Paused** — a moderator stopped it. Anything it had already found stays in
  `/lyvure-pending`; pausing means "read no more", never "undo".

A `.env` that predates Phase 3b starts cleanly with all three values
defaulted, and the two new tables are created at startup like every other one.
Nothing runs until a moderator starts a run.

## Periodic digest (6k)

Enable a server with `/lyvure-digest channel:#announcements interval:Weekly`
or the dashboard. The manager needs Manage Server. Lyvure needs View Channel,
Send Messages and Embed Links. On enforced tiers this requires Pro, Pro Plus
or an active trial. Neither summaries nor their previews call a model.

- Choose 1, 7, 14 or 30 elapsed UTC days. Local time can shift at DST.
  `DIGEST_CHECK_INTERVAL_SECONDS` (default `3600`) controls the sweep.
  The scheduler also checks for overdue windows once the gateway is ready.
- The period starts at activation or the last covered instant, exclusive,
  and includes the sweep timestamp. After downtime one digest covers the
  outstanding period. Empty periods advance without a post. A pending
  review count alone does not trigger a message.
- `/lyvure-digest preview:true` privately shows changes through the current
  instant using saved settings. The dashboard reads the same presentation
  with both setup and knowledge reads enabled. Preview preserves the cursor.
- A claim commits before sending. A definite refusal leaves a retryable
  period. A timeout, restart or missing confirmation after the claim can
  mean one missed post. The bot does not automatically resend that window.
- `/lyvure-digest enabled:False` keeps the channel and cadence. Re-enabling
  starts a fresh window.

## Onboarding for new members (6l)

Enable **Server Members Intent** in the Discord Developer Portal before
starting the bot. If Discord refuses a requested privileged intent, the
entire gateway connection fails. Confirm the intent before restarting.

Use `/lyvure-onboarding channel:#welcome` or the dashboard. Check View
Channel, Send Messages and Embed Links for Lyvure and channel visibility
for incoming members. Under tiered plans this feature includes Free.
`/lyvure-onboarding enabled:False` pauses it while retaining the channel.

- Lyvure skips bots, system accounts and empty selections. It selects active
  rules first, then current status and other facts. It excludes milestones
  and expired events. `ONBOARDING_FACT_LIMIT` defaults to 15. Space limits
  can reduce the visible count. `PRIVACY_INFO_ENABLED` controls the notice.
- Automatic welcomes use the configured channel. One member's joins less
  than 24 hours apart share a welcome while the receipt exists. After a
  confirmed welcome the recipient can request one current private copy via
  `/lyvure-help welcome_dm:true` if they can still read the channel history.
- `ONBOARDING_DAILY_CAP` defaults to 20 delivery attempts per server and UTC
  day. Both routes consume it. A failed send spends its slot and is never
  retried automatically. The request returns a private status for closed DMs.

Both features use additive startup migrations. No new environment variable
is required. See [rollout](docs/ROLLOUT.md) for storage, checks and recovery.

## Linked facts (`/lyvure-link`)

The fourth knowledge-model component, and the last one to reach production.
**Nothing about deployment changes**: no new `.env` value, no new table, no
migration. A database that predates this already has the `fact_links` table —
it has existed since Phase 1b and simply had no way for a human to write to it.

Two mod-gated commands (`manage_guild`, same as every other moderator tool),
both replying ephemerally:

    /lyvure-link   fact_a_id:12 fact_b_id:19   # these two belong in one answer
    /lyvure-unlink fact_a_id:12 fact_b_id:19   # take that back

The IDs are the `#N` values `/lyvure-facts` shows. Order does not matter — a link
is undirected, and linking the same pair twice tells you nothing changed rather
than creating a second one. There is no confirmation step, deliberately:
unlike `/lyvure-supersede`, this command has an inverse.

**What it changes at answer time.** When `/lyvure-ask` or proactive relief finds
a fact by similarity, the facts linked to it are handed to the synthesis model
as *additional candidates*. They are not automatically cited — the model still
decides on relevance, and the grounding check still verifies whatever it did
cite. This is for the case similarity structurally cannot reach: "the
tournament starts Saturday" and "the winner gets a month of Nitro" are one
topic to a member and two unrelated sentences to an embedding model.

**What it deliberately does not change:**

- **Eligibility.** A link never makes proactive relief speak up where it
  otherwise would not. A message that matches no fact still gets silence, and
  the escalation budget is untouched — links widen an answer Lyvure was already
  going to give, never authorize a new one.
- **Superseded facts.** `/lyvure-link` refuses a retired fact and names its
  replacement instead. Existing links are never rewritten when a fact is
  superseded: retrieval follows the supersession chain forward, so a link
  drawn months ago delivers whatever is current today, however many times it
  has been replaced since. `/lyvure-unlink` still works on a retired fact, which
  is the case worth cleaning up.
- **Prompt size, unboundedly.** At most five linked facts join one call, on
  top of the five similarity hits. A hub fact linked to fifty is capped, not
  obeyed, and expansion is one hop only — a chain A–B–C–D contributes B, never
  C and D.

## Daily limits for `/lyvure-ask`

`/lyvure-ask` has its own daily ledger (`ask_calls`, created automatically at
startup like every other table — additive, no migration step, existing rows
untouched). One row is one **paid** answer: a synthesis call plus its
grounding check. A question that matches no fact gets the usual "no
information" reply and writes no row.

| Setting | Default | Meaning |
|---|---|---|
| `ASK_DAILY_CAP_FREE` | 10 | paid answers per guild per UTC day, Free plan |
| `ASK_DAILY_CAP_PRO` | 25 | paid answers per guild per UTC day, Pro plan |
| `ASK_USER_DAILY_CAP_FREE` | 5 | paid answers per member per guild per UTC day, Free plan only |
| `ASK_SYNTHESIS_MAX_OUTPUT_TOKENS` | 700 | output ceiling on every synthesis call (`/lyvure-ask` **and** proactive relief) |
| `GROUNDING_MAX_OUTPUT_TOKENS` | 300 | output ceiling on every grounding check (both paths) |

All five are optional; a server `.env` without them gets the defaults.

- **Which cap applies** is the plan gate's answer at the moment of the
  question. `BILLING_MODE=disabled` and every complimentary guild count as
  Pro. A plan change mid-day applies to the next question; answers already
  spent today keep counting.
- **When a cap is reached** the member is not refused: they get, visible only
  to them, a note that today's AI answers are used up (and when they come
  back), plus up to three of the facts retrieval found, each linked to its
  source message with its date. No model call, no row, no cost. A cap of `0`
  means every matched question gets this free answer.
- **The operator budget** counts these rows too (estimated at $0.004 each).
  In `hard` mode an over-budget day routes `/lyvure-ask` to the same free answer
  instead of refusing. `/lyvure-operator-budget` shows an "Ask" line.
- **Every question is cut to 1,000 characters**, and every fact to 1,000
  characters inside the synthesis prompt. A model response stopped at the
  output ceiling is treated like an unreadable one: `/lyvure-ask` shows its
  usual error, proactive relief stays silent, a cut-off grounding check fails
  closed.

**Reading real usage.** Every synthesis and grounding call writes one INFO
line with the model and the provider's token counts, never any content:

    docker logs lyvure-lyvure-1 2>&1 | grep "LLM usage:"
    # LLM usage: purpose=synthesis model=… prompt_tokens=1156 completion_tokens=98 finish_reason=stop

Use `/lyvure-plan` for the current server and `/lyvure-operator-budget` for
aggregate spend. Keep encrypted copies encrypted. The host SQLite CLI cannot
inspect SQLCipher files.

## How `/lyvure-ask` finds facts (hybrid retrieval)

`/lyvure-ask` scores every active fact two ways and hands a fact to the model
when **either** says it fits:

- its embedding similarity reaches `SIMILARITY_THRESHOLD` (unchanged), or
- the question's own words cover it -- inflected forms, compounds and typos in
  long words included ("Mentoriate", "Matheklausuren") -- by at least
  `ASK_LEXICAL_COVERAGE_THRESHOLD`, while its similarity is at least
  `ASK_LEXICAL_SIMILARITY_FLOOR`.

The facts that qualify are ranked by similarity plus
`ASK_LEXICAL_RANKING_WEIGHT` × coverage; the best five go to the model, then
linked facts as before. When nothing qualifies but some facts contain part of
the question, up to three of them are listed verbatim under "possibly related"
-- no model call, no `ask_calls` row, as visible as the plain "no information"
reply it replaces.

| Setting | Default | Meaning |
|---|---|---|
| `ASK_LEXICAL_COVERAGE_THRESHOLD` | 0.5 | share of the question's (rarity-weighted) words a fact must contain; above 0, at most 1 |
| `ASK_LEXICAL_SIMILARITY_FLOOR` | 0.05 | similarity a fact found by its words must still reach (-1 … 1) |
| `ASK_LEXICAL_RANKING_WEIGHT` | 0.5 | how much word coverage adds when facts are ranked (0 … 10) |

All three are optional; a server `.env` without them gets the defaults. They
apply to `/lyvure-ask` only -- proactive relief and the extraction duplicate
check still use embedding similarity alone, with their own thresholds.

**Data files.** The word matcher ignores function words listed in
`src/lyvure/retrieval/stopword_lists/<locale>.txt`, one file per supported
locale. They are part of `src/` and so of the image; nothing to configure.

**What to look for in the log.** At startup, once:

    /lyvure-ask retrieval ready: similarity>=0.40, or word coverage>=0.50 with similarity>=0.05; ranked by similarity + 0.50 x coverage; stopwords for 9 locale(s)

A WARNING `/lyvure-ask word matching unavailable` instead means the stopword
files could not be read: questions are then answered from similarity alone,
exactly as before hybrid retrieval, and nothing else is affected. Per question,
counts only (no question or fact text, first four guild digits):

    /lyvure-ask retrieval in guild 1000…: 2 of 11 active fact(s) selected, 2 by words alone, 0 possibly related

**Switching word matching off without a rollback.** Set
`ASK_LEXICAL_SIMILARITY_FLOOR` to the value of `SIMILARITY_THRESHOLD` (0.4)
and `ASK_LEXICAL_RANKING_WEIGHT=0`, then restart the bot
(`docker compose up -d --no-deps lyvure`): the selection is then exactly the
previous similarity-only one, and the "possibly related" list never appears
(asserted by a test).

**Memory and CPU.** Each guild's word index is built in a worker thread when
its facts change and kept in memory (at most 64 MB and 256 guilds in total,
least recently used dropped first); a question then costs well under a
millisecond of matching. Measured: index build about 50 ms for 2,000 facts,
about 0.4 MB of memory for 2,000 ordinary facts.

## The setup assistant, `/lyvure-help` and the welcome message

The welcome button and `/lyvure-help` lead to `/lyvure-setup`. The wizard and
dashboard save four features and a server language. `/lyvure-health` reports
readiness privately. This build adds `guild_locale` and a nullable
`proactive_signals.withheld_reason` on startup. See
[rollout](docs/ROLLOUT.md) for the other additive billing changes. No
new required setting or intent is introduced.

**How the commands reach Discord.** `setup_hook` registers every command and
then calls `self.tree.sync()` once, with no guild argument: a **global** sync of
the whole command tree, on every start. Discord replaces the application's
global commands with that list. New global commands can take a while to show
in every client (a client restart, Ctrl+R, usually makes them appear); there
is no per-guild sync in the code.

**Rolling it out:**

1. Backup and deploy as in "Redeploying after a code change".
2. Check the log: `Lyvure is ready`, no `Traceback` or `CRITICAL`.
3. On a test server, check `/lyvure-help` and `/lyvure-health`. Run
   `/lyvure-setup` and cancel it, then run it again, apply one change and
   confirm with `/lyvure-config` that the change is the one the summary listed.
   The welcome message is posted only on a new join, so check it by inviting
   Lyvure to a test server it has never been in, and press its button once with an account that lacks
   Manage Server (it must refuse) and once with one that has it.

**Rolling it back.** Restore matching service images after reconciling
checkout and in-flight reservations. Older bots ignore the new language
and delivery reason fields. Check command sync and health after startup.

## The v2 answer format (P4) -- ships dark

The order in which to switch this and the card looks below, the checks after
each step and the rollback are in [docs/ROLLOUT.md](docs/ROLLOUT.md).

`/lyvure-ask` can answer in a structured format instead of free text: the model
fills fixed fields (a lead, up to four points that each cite their own facts,
the relation between facts, what was asked but is not recorded), code renders
the "Not recorded: ..." line and the conflict or "unclear" caveat from
templates, a second model checks every displayed statement against exactly the
facts it cites, and the answer is sent as a card (question on top, lead, cited
points, sources with channel and recording date). Every other `/lyvure-ask`
reply in this format -- no information, possibly related, the daily limit, the
errors -- is a card of the same design.

**Both v2 formats are off by default.** Direct questions use `ANSWER_FORMAT`.
Proactive replies use `PROACTIVE_ANSWER_FORMAT`. Select each independently.
The two direct answer formats share the same retrieval code. In v2, review
the target language, source links, dates and missing topics together.

| Setting | Default | Meaning |
|---|---|---|
| `ANSWER_FORMAT` | `legacy` | `/lyvure-ask`: `legacy` or `v2` |
| `PROACTIVE_ANSWER_FORMAT` | `legacy` | proactive relief: `legacy` or `v2` (not switched by P4) |
| `ANSWER_CARD_STYLE` | `embed` | `embed` (classic embed) or `container` (Components V2) |
| `ANSWER_V2_MODEL` | `SYNTHESIS_MODEL` | the model writing v2 answers |
| `ANSWER_V2_CHECK_MODEL` | `GROUNDING_CHECK_MODEL` | the model checking v2 answers -- never a synthesis model |
| `ANSWER_V2_MAX_OUTPUT_TOKENS` | 1000 | output ceiling of one v2 answer |
| `ANSWER_V2_CHECK_MAX_OUTPUT_TOKENS` | 600 | output ceiling of one v2 check |
| `ANSWER_V2_PROVIDERS` / `ANSWER_V2_CHECK_PROVIDERS` | empty | OpenRouter providers to pin (comma-separated, no fallback) |
| `ANSWER_V2_REASONING` / `ANSWER_V2_CHECK_REASONING` | empty | reasoning level: empty (model default), `off`, `low`, `medium`, `high` |
| `ANSWER_V2_DENY_DATA_COLLECTION` | `false` | use only providers that neither retain nor train on the data |

The route lines describe one model each. `ANSWER_V2_PROVIDERS`,
`ANSWER_V2_REASONING` and the data policy go with `/lyvure-ask`'s v2 answer only:
proactive relief's v2 path writes with `PROACTIVE_MODEL`, which the providers
pinned for `ANSWER_V2_MODEL` may not serve, so it is sent without them. The
`*_CHECK_*` lines and the data policy go with every v2 check, whichever trigger
asked for it.

`v2` on either switch **requires a checker model** (`ANSWER_V2_CHECK_MODEL` or
`GROUNDING_CHECK_MODEL`): without one the bot refuses to start, rather than send
unchecked answers. The legacy format's "no checker configured, send anyway"
behaviour does not carry over.

**Looking at it before anyone else does.** `/lyvure-operator-preview` (only for
`OPERATOR_DISCORD_USER_ID`, visible only to the operator) shows seven
hand-written sample cards from invented facts -- a normal answer with three
points, a conflict, an "unclear whether both apply" answer with the "not
recorded" line, the possibly-related reply, the daily-limit reply, an error, a
proactive answer -- once as a classic embed and once as a Components V2
container (option `style`: `both`, `embed`, `container`). No model, no ledger,
no database. It works whatever `ANSWER_FORMAT` says.

**Switching it on** (only after the checker has passed its acceptance; see the
P4 report for the measured model choices):

1. Take a backup as in "Redeploying after a code change".
2. Add the chosen lines to `~/projects/lyvure/.env`, for example
   `ANSWER_FORMAT=v2`, `ANSWER_V2_CHECK_MODEL=<checker>` and, where the
   report says so, the provider and reasoning lines. Key names only in any
   note or log you keep.
3. Restart the bot only: `docker compose up -d --force-recreate --no-deps lyvure`.
4. Check the log: `Lyvure is ready`, no Traceback or CRITICAL; after the first
   questions, one line per answer, counts only:

       /lyvure-ask v2 answer in guild 1000…: grounded (2 point(s), 3 source(s), answers_question=True)

   `ungrounded` or `check_failed` there means the asker got the honest
   "couldn't verify" notice instead of the answer.

**Switching it off in one step:** remove the added lines (or set
`ANSWER_FORMAT=legacy`) and run step 3 again. No database change is involved
either way; the v2 format writes the same single `ask_calls` row per paid answer
as the legacy one.

## Background functions and message looks (P5) -- ship dark

P5 measured fact extraction, the supersession judge and proactive relief on
new models (private report `reports/p5-background-functions-<date>.md`) and gave
the digest, onboarding, `/lyvure-plan` and the command confirmations a card look.
The layout settings still default to classic. Both summary layouts now use
the same delivery, source and length checks.

**Output ceilings (active by default).** Fact extraction (live and backfill),
the supersession judge and the two variant calls send `max_tokens` from
`EXTRACTION_MAX_OUTPUT_TOKENS` (4096), `SUPERSESSION_MAX_OUTPUT_TOKENS` (1024),
`VARIANT_MAX_OUTPUT_TOKENS` and `VARIANT_AUDIT_MAX_OUTPUT_TOKENS` (1024 each).
The largest reply measured was a fifth of these; a reply cut off at a ceiling
takes the existing failure path (the batch is skipped, the candidate keeps its
plain hint, no variants), never a half-stored result. Each call also writes one
`LLM usage:` line (purpose `extraction`, `supersession`, `extraction-verify`).

| Setting | Default | Meaning |
|---|---|---|
| `EXTRACTION_PROVIDERS` / `_REASONING` / `_DENY_DATA_COLLECTION` | empty / empty / false | route of `EXTRACTION_MODEL` (live, backfill; the data policy also covers the verification) |
| `SUPERSESSION_PROVIDERS` / `_REASONING` / `_DENY_DATA_COLLECTION` | empty | route of `SUPERSESSION_MODEL` |
| `PROACTIVE_PROVIDERS` / `_REASONING` / `_DENY_DATA_COLLECTION` | empty | route of `PROACTIVE_MODEL`, both answer formats |
| `PROACTIVE_MAX_OUTPUT_TOKENS` | unset (= `ANSWER_V2_MAX_OUTPUT_TOKENS`) | ceiling of proactive relief's v2 answer; a reasoning model needs ~4000 |
| `EXTRACTION_VERIFY_MODEL` | unset (= no verification) | second call that drops candidates the batch does not support; no fallback |
| `EXTRACTION_VERIFY_PROVIDERS` / `_REASONING` / `_MAX_OUTPUT_TOKENS` | empty / empty / 2048 | its route and ceiling |
| `EXTRACTION_VERIFY_MAX_ATTEMPTS` / `_RETRY_DELAY_SECONDS` | 4 / 600 | how often a batch whose extraction or verification CALL failed is tried, and the first pause (doubling); since P5c both calls share the attempts |
| `DIGEST_LOOK`, `ONBOARDING_LOOK`, `PLAN_LOOK`, `NOTICE_LOOK` | `classic` | `card` switches that family to its card look, drawn in `ANSWER_CARD_STYLE` |

**Proactive relief in v2** (`PROACTIVE_ANSWER_FORMAT=v2`) now uses the proactive
variant of the answer contract: the model first says what the message is
(`message_kind`), and only a sincere request may be answered; it is told the
posting date. The v2 check (`ANSWER_V2_CHECK_MODEL`) stays in the loop, and the
checker must be a different vendor from `PROACTIVE_MODEL`.

**A verification call that fails is retried; an unusable reply is not.** When
the call itself does not complete (a timeout, a provider or network error, a
refused key), the batch stays queued -- for backfill, the cursor stays -- and
is tried again after 10, 20 and 40 minutes (defaults), each attempt one
extraction slot. After the last attempt it is given up with an ERROR line
`Giving up a N-message ... batch ...: its verification failed on all 4
attempt(s)`. A reply that arrives but cannot be used (malformed, cut off, a
check missing) skips the batch at once, exactly like a failed extraction: at
temperature 0 a retry would most likely repeat it, and a batch crafted to break
the reply must not cost more than one slot. The counts live in memory; a
restart simply tries a held batch again. Since P5c a failed EXTRACTION call is
held the same way (see the P5c section below). Watch the `Extraction
verification kept N of M candidate(s)` and `The verification call failed ...
(attempt N of 4)` lines after switching it on.

**Looking first.** `/lyvure-operator-preview` now also shows the six card looks
(digest, onboarding, `/lyvure-plan` on Free and on Pro, the Pro-only refusal, a
confirmation), whatever the `*_LOOK` settings say.

**Switching one function** (each is its own step, with its own backup):

1. Backup as in "Redeploying after a code change" (online backup API, integrity
   check, separate secret escrow and a retained image).
2. Append only that function's lines to `~/projects/lyvure/.env` (key names only
   in any note).
3. `docker compose up -d --force-recreate --no-deps lyvure`; check `Lyvure is
   ready`, no Traceback/CRITICAL, and the running settings.

**Switching it off in one step:** remove the appended lines and run step 3
again. No database change is involved for any of these settings.

## P5 open items closed (P5c)

P5c changed four things; the private report is `reports/p5c-cleanup-<date>.md`.

**1. The supersession judge's exception for changes limited in time (active
on deploy).** The judge's prompt gains one paragraph between Rule 2 and Rule
3: a change that Fact B's own wording limits to a time that ends ("tonight",
"only this weekend", "until Friday", "temporarily", "during the maintenance")
does not replace the standing fact -- the answer is `complementary` -- unless
the wording makes it lasting, a time word only says when a lasting change
starts, or Fact A is itself about that one occurrence; a hinted limit with no
end ("for now", "until further notice") keeps both facts. Nothing else in that
prompt and no other prompt changed (`scripts/p5c_byte_identity.py`). It takes
effect for whatever `SUPERSESSION_MODEL` is configured the moment the new image
starts. Measured with Haiku it removes every wrong replacement of a temporary
change but escalates a few genuine status changes as `contradiction` (a
moderator then decides); with Gemini 3.8 Flash it made no wrong replacement in
615 judgements. Switching the judge to Gemini, if chosen:

| Key | Value |
|---|---|
| `SUPERSESSION_MODEL` | `openrouter/google/gemini-3.8-flash` |
| `SUPERSESSION_PROVIDERS` | `Google` |
| `SUPERSESSION_REASONING` | `low` |
| `SUPERSESSION_DENY_DATA_COLLECTION` | `true` |
| `SUPERSESSION_MAX_OUTPUT_TOKENS` | `2000` |

Watch the `LLM usage: purpose=supersession` lines (the model named) and the
judgements in `/lyvure-pending`.

**2. A failed extraction call is held, not dropped (active on deploy).** A
distillation call that does not complete for a reason outside the batch -- a
timeout, a provider or network error, a refused or exhausted key -- now holds
the batch exactly like a failed verification call: the live batch stays
queued, the backfill cursor stays, and it is tried again after 10, 20 and 40
minutes (`EXTRACTION_VERIFY_RETRY_DELAY_SECONDS`, doubling), at most
`EXTRACTION_VERIFY_MAX_ATTEMPTS` attempts for both calls together, each one
extraction slot, then given up with one ERROR line `... its distillation call
failed and the batch failed on all 4 attempt(s) ...`. An unusable reply, and a
request the provider refuses because of its content (HTTP 400, a moderation
refusal, an unknown model), are never retried. The same narrowing now applies
to the verification call (an HTTP 400 there used to be retried).

**3. Proactive relief: a deadline, and no post into a conversation that moved
on.** Measured in P5c: the 30 seconds the answer calls pass to the HTTP client
are a limit per read, and OpenRouter keeps a slow request alive, so the
timeout never bounded a slow DeepSeek answer (one with an 8-second timeout
returned after 22 s). Two guards are active on deploy, in both answer formats:
an answer is not posted when, after the grace period ended, a different member
wrote in the channel or the question was edited or deleted; and it is not
posted later than the answer call's limit + 30 s (the check's deadline) + 15 s
after the grace period (75 s by default). Each withheld answer writes one INFO
line `Proactive answer withheld in channel <id>: the conversation moved on` /
`too late`. One setting, unset by default (= exactly the call of before):

| Key | Default | Meaning |
|---|---|---|
| `PROACTIVE_REQUEST_TIMEOUT_SECONDS` | unset | when set (5-300), the proactive answer call's client timeout AND a hard deadline; an answer not ready in time is silence with a WARNING. `/lyvure-ask` never reads it. P5c measured DeepSeek with reasoning at p99 36.5 s, max 43.4 s: `60` covers them; the posting limit becomes 105 s. |

**4. An alarm when the LLM key is refused (active on deploy).** When a model
call is refused because the key's spending limit or the account's credits are
exhausted (HTTP 402, or 403 "Key limit exceeded") or the key is invalid (401),
the bot logs one ERROR line `LLM key refused: ...` -- at most once an hour, with
the refused call's purpose and model, never the key or the provider's text --
and `/lyvure-operator-budget` shows an `LLM key` field: the latest refusal as a
Discord timestamp ("vor 12 Minuten" in your client's language), how many calls
were refused since the bot started, and whether a model call has succeeded
since. That field is English and untranslated, like the rest of the operator
view. State lives in memory; a restart clears it.

**Rolling P5c back:** retag the previous image as described in "Redeploying
after a code change" and recreate the bot; to undo only the supersession model
switch, remove its five lines from `.env` and recreate. No database change is
involved.

## Privacy and recovery (6o, 6m)

Run these steps from the repository root on the operator's host. Use the
reviewed image and an exclusive maintenance window for upgrades, key changes
and restores. Use online backup commands and inspection for a live writer.
The bot is the only service with the database mount. The web services need
neither this mount nor the encryption key.

### Before touching storage

- Keep the data and recovery directories on the same local filesystem, private
  to the bot UID (1000), mode 0700. Use regular files, mode 0600. Keep recovery
  material outside the checkout, web roots and Docker build context.
- Escrow the 64-hex-character `DATABASE_ENCRYPTION_KEY` in the operator's secret
  manager. Supply it to the container through the protected service environment.
  Never put it in a command argument, terminal transcript, backup or ticket.
  `DB_ENCRYPTION_KEY` is a configuration error. Missing, invalid or mismatched
  encrypted files stop startup. The software default without a key is plaintext.
- Check free space for both live files, their WALs, a full copy and a staged
  restore. Use an operator account matching the container UID. Set up this
  shell helper in each maintenance shell. Adjust paths if the service uses
  nondefault locations.

```bash
umask 077
vault="$HOME/lyvure-recovery"
install -d -m 700 "$vault"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
lyvure_maintenance() {
    docker compose run --rm --no-deps -T -v "$vault:/vault" \
      --entrypoint python lyvure -m lyvure.db.maintenance "$@"
}
```

Check every exit code. Stop on any refusal. A failed command emits a category
on stderr and exits nonzero. A hard kill may leave a private `.lyvure-stage-*`
directory (previously `.aura-stage-*`). Quarantine it until all jobs are stopped and a complete copy is
verified. Never promote it. Never separate live database files from their
`-wal`, `-shm` or `-journal` files.

### Upgrade from #37 for the integrated rehearsal

1. Verify the current pair, take a fresh paired backup and secure the
   latest ledger and its independently verified head as described in
   [online backup and ledger custody](#online-backup-and-ledger-custody).
   Stop the web backend before stopping the bot for the image change.
   Keep the existing data mount and key. Do not bootstrap over this pair.
2. Rebuild the bot and start one instance. Leave space and startup time for
   four additive indexes on facts, links and candidate review. An older
   reverse-link index may remain. No table rewrite, manual SQL, price,
   model, quota or environment change is required. Capture generations and
   daily charge summaries are derived in memory on the bot connection.
3. Recheck the pair and ledger after startup. Rebuild the backend and
   frontend from the same revision. Check the browser origin, sign in
   again, check liveness and readiness, then follow the
   [staged checks](docs/ROLLOUT.md#run-4--integrated-rehearsal).
   Keep the current files together if rolling back the application.
   Restoring an old pair has separate recovery risks.

### First upgrade from #36

1. Stop web writes and stop the bot cleanly. Record the current revision,
   image and the secret manager versions. Build the new bot without starting
   it. Keep a complete cold rollback point under restricted access. The single-file
   backup command requires encryption and works before journal migration.
   If still on plaintext, skip these backup commands and follow Gate 3a
   while stopped. Preserve the originals under restricted access.

```bash
docker compose -f web/docker-compose.yml stop
docker compose stop lyvure
docker compose build lyvure
lyvure_maintenance backup data/lyvure.db "/vault/main-$stamp.db"
lyvure_maintenance backup data/deletion-ledger.db "/vault/ledger-$stamp.db"
lyvure_maintenance verify "/vault/main-$stamp.db"
lyvure_maintenance verify "/vault/ledger-$stamp.db"
```

2. Require `integrity=ok cipher=ok` for both. If the deployment is still
   plaintext, use Gate 3a first. A pre-ledger installation needs a separate
   operator review. Never manufacture an empty history for a previously
   initialized server. A single main file is insufficient for recovery.
3. Verify the provenance of the ledger before the first start. The initial
   checkpoint binds the supplied history. Run
   `docker compose up -d --force-recreate --no-deps lyvure` with the reviewed
   image. The bot upgrades the old journal in a transaction, installs the
   schema and indexes, clears legacy queued bodies and enforces reference-only
   queue writes with two triggers. It replays pending requests and records a
   matching checkpoint. Confirm a clean gateway start.
   Early incompatible diagnostic layouts require manual review. Preserve
   the source and use the supported migration path, never drop the table.
4. Verify the live pair and take a new paired backup as described below.
   Rebuild both web containers and check liveness and readiness with the
   [redeployment commands](#redeploying-after-a-code-change).
   A backend restart invalidates sessions.
   Do not run a pre-6o image against the upgraded files. If writes or privacy
   actions occurred after upgrade, keep the current ledger and recover forward.
   A pre-upgrade rollback is only safe with the matching image and cold set,
   before accepting any new events. Keep the service stopped if uncertain.

### Online backup and ledger custody

```bash
lyvure_maintenance verify-pair data/lyvure.db data/deletion-ledger.db
lyvure_maintenance backup-pair data/lyvure.db data/deletion-ledger.db "/vault/backup-$stamp"
lyvure_maintenance verify-pair "/vault/backup-$stamp/lyvure.db" "/vault/backup-$stamp/deletion-ledger.db"
lyvure_maintenance verify-ledger data/deletion-ledger.db
```

The online backup pins one SQLite read snapshot of the main file, then
copies the journal. Both use the same key. Publication is a directory rename
after integrity, reference, encrypted-page and journal-prefix checks and
file/directory sync. The journal may be newer than the main snapshot. A busy
reader can defer an erasure checkpoint. End the offending read, check
readiness and allow the pending request to replay.

Transfer verified encrypted copies off-host. Keep the **latest** journal
independently of historical main backups. Use the single-file `backup`
command for a more recent encrypted ledger snapshot, followed by
`verify-ledger` on that snapshot. Preserve the resulting sequence and
head in separate trusted, versioned storage. Advance the trusted record
only after validating and durably copying the corresponding ledger. Keep
the key separately. Test retrieval, not just upload.

The operator must define and monitor the backup schedule, deletion-journal
replication lag, recovery objectives, off-host integrity and expiry. Set the
backup job to alert on nonzero exit, missing runs and missing off-host proof.
Expire historical backups within the approved window (target at most 30
days), including snapshots and quarantined copies. Do not age out the only
current ledger. Lyvure does not run an off-host backup service or establish
whether a recovered pair is the newest one. An older valid pair can pass a
local consistency check. If newer requests may be missing, keep the service
offline until the latest history is recovered and reconciled.

### Restore drill and cutover

1. Stop the web and bot. Preserve the current directory and sidecars. Obtain
   an intact **main** backup and the most recent independent **ledger**,
   including later deletions. Require the current trusted head from separate
   storage. Do not derive the expected value from the file being tested.
2. Stage the restore in a fresh directory. In this example the vault holds
   a chosen `source/lyvure.db` and a standalone `latest/deletion-ledger.db`.
   Set `verified_head` to the independently recorded fingerprint. Use
   `verify-ledger` to compare the sequence too.

```bash
lyvure_maintenance verify-ledger /vault/latest/deletion-ledger.db
lyvure_maintenance restore-pair /vault/source/lyvure.db /vault/latest/deletion-ledger.db \
  "/vault/restored-$stamp" --expect-head "${verified_head:?missing independent proof}"
lyvure_maintenance verify-pair "/vault/restored-$stamp/lyvure.db" "/vault/restored-$stamp/deletion-ledger.db"
```

3. The tool migrates the copy, applies missing requests and closes the
   WALs. Require the expected sequence and head, two owner-only images and
   no sidecars. Refusal means stop and investigate. A drill ends here.
   Automatic checks run in `python scripts/ops_acceptance.py`, including
   concurrent writes, subsequent erasures, damage and repeat startup.
4. For a real recovery, check for lost delivery receipts, active leases,
   import cursors, counters, billing changes and departures since the
   snapshot. Reconcile with trusted records before enabling writes or
   automatic sends. The deletion log cannot reconstruct later ordinary
   events. If unsure, isolate the deployment and keep it stopped.
5. For an approved cutover, stop both projects, confirm the new target and
   quarantine paths and perform the following on the **same filesystem**.
   If a move fails, keep both projects stopped. Never start against a
   partial or accidentally empty directory.

```bash
test ! -e "$vault/previous-$stamp" &&
  mv -T data "$vault/previous-$stamp" &&
  mv -T "$vault/restored-$stamp" data
```

Recreate the bot, verify the live pair and check for a clean gateway start.
Then recreate web and check both health modes. Confirm erasure, retained
facts, plans and delivery history using authorized private views. Retire
the quarantined set under the approved retention policy.

### New encrypted installation

Use a fresh identity and directory for an approved new installation only.
A live reset requires operator decisions about ongoing obligations, exclusions,
billing and trial history. Genesis is never a substitute for disaster recovery.
Build the image, provide the new escrowed key and keep both services stopped.
Create an empty private `data/` mount if it does not exist.

```bash
lyvure_maintenance bootstrap "/vault/genesis-$stamp"
lyvure_maintenance verify-pair "/vault/genesis-$stamp/lyvure.db" "/vault/genesis-$stamp/deletion-ledger.db"
```

Require sequence zero. Record the initial head and keep the first paired
backup. Only for a verified **empty** mount, use
`rmdir data && mv -T "$vault/genesis-$stamp" data`. A nonempty mount must
stop this procedure. Start the bot once, verify the same lineage, restart
and check again. Start web after the bot.

### Gate 3a · Encryption and rotation

For an existing plaintext service, stop all writers and work directly from
the two original files on protected storage. Inject the escrowed key into
the one-off container. Prepare a new private directory. Stop if it already
exists. The two destination files must be new.

```bash
mkdir -m 700 "$vault/encrypted-$stamp" &&
  lyvure_maintenance encrypt data/lyvure.db "/vault/encrypted-$stamp/lyvure.db" &&
  lyvure_maintenance encrypt data/deletion-ledger.db "/vault/encrypted-$stamp/deletion-ledger.db"
```

For each, compare source and destination schema hashes and counts and
require `cipher=ok`. Verify the pair after migration. Cut over the whole
directory while stopped. Protect or retire the original plaintext storage
and any host snapshots. No plaintext scratch copy is needed. The explicit
`decrypt` command creates a plaintext **output** and is outside this routine.

For rotation, stop both projects, make and verify a paired backup and rotate
**a copy** of each file with `rekey`. Supply the old key through
`DATABASE_ENCRYPTION_KEY` and the new one through
`DATABASE_ENCRYPTION_NEW_KEY` in the isolated maintenance environment.
Validate both images using the new key and the same trusted head before
cutover. Never mix key generations. For a restore across rotation, rekey a
protected copy of the older main image to the current key first. Retain old
keys separately until the final corresponding backup expires. With a lost
key, stop, quarantine the complete set and recover the escrowed key.
No command can restore encrypted data without it.

### Gate 3b · Purge and retention

Review `DATA_PURGE_MODE=report` for a full cycle. It reports scheduled
cleanup without applying it. Direct privacy actions, replay and removal of
legacy capture bodies operate in either mode. Only after approval, switch to
`delete` and recreate the bot. Retention runs before serving a restored
database. Departures need a ready gateway and a final absence check after
`GUILD_PURGE_GRACE_DAYS` (default 30). Rejoining clears the pending mark.
Returning to report mode prevents future scheduled purges. It cannot undo
one. Never remove individual journal entries.

### Gate 3c · Information and member rights

With approved `PRIVACY_POLICY_URL` and `PRIVACY_CONTACT`, enable
`PRIVACY_INFO_ENABLED` for the private summary, counts, pause/resume and
notices. `DATA_DELETION_ENABLED` adds member, moderator and operator actions
and legacy author lookup. Use `/lyvure-operator-privacy status` and
`lookup-authors` to track unresolved sources. `DATA_EXPORT_ENABLED`
controls the admin knowledge export. `AI_LABEL_ENABLED` is independent.
Keep unapproved switches off. See [configuration](docs/CONFIGURATION.md)
for retention and exceptions.

At permanent shutdown, stop collection and access, process outstanding
requests, reconcile billing and legally required records, and retire all
data, journals, snapshots and keys under the approved policy.

### Monitoring and response

| Signal | Operator action |
| --- | --- |
| `GET /api/health` | Check local web liveness. Docker uses this route. It does not depend on Discord, the bot, the database or Stripe. |
| `GET /api/health?ready=1` | Require 200 through the frontend. A 503 can indicate a failed bot probe, stopped web worker, incomplete cleanup or failed reconciliation. Inspect both services. The first probe does not contact Stripe. |
| Private `POST /internal/v1/ready` | Authenticated bot probe with an empty JSON object. Checks the gateway, workers, both writer reservations and the applied ledger head. Use the web check instead of handling credentials in a shell. |
| `OPERATOR ALARM`, budget warnings, `Monthly cost brake` | Route restricted logs to a monitored destination. Check the named dependency, quotas, metadata or storage. Look for an explicit recovery or repeat the failed check. |
| Storage pressure | Check both volumes, WAL readers, retained diagnostics, the current verified ledger and off-host copies. Never reclaim space by deleting live WALs, billing history or the ledger. |
| Shutdown or crash | Compose grants the bot 60 seconds after SIGTERM. Confirm workers and the API stopped. On a forced termination, preserve sidecars, verify the pair and let startup replay before reopening access. |

Probe both modes externally with a timeout above two seconds. Treat a missing
process, a missing scheduled backup or consecutive failures as an incident.
The bot samples every 30 seconds. Failed journal replay suspends ordinary
access to the shared store. The local monitor retries on its next sample,
even with the gateway offline. Health requests do not trigger recovery.
Resolve storage contention and verify the current pair if the failure
persists. Most repeated warnings coalesce for five
minutes per process. The production frontend groups server warnings and
errors by severity and the upstream, storage or runtime category. Check web
readiness and the corresponding service log for the next diagnostic step.
Daily budgets, duplicate payments and monthly brakes
have separate windows. Brief probe failures can be transient writer contention.
Docker restart policy does not restart a merely unhealthy process.
Neither the monitors nor the local drills contact the operator directly.
Configure and test external notification and off-host recovery before launch.

## Plans and billing (Phase 4c)

Billing ships switched off (`BILLING_MODE=disabled`): a redeploy with this code
changes nothing for any guild until the steps below are taken on purpose.

**Deploy the bot and both web services at the same revision.** The web
backend requires Stripe test credentials, a price catalog, the dedicated
portal configuration ID, the bot API URL
and its shared secret even when plan enforcement is disabled. Use
`LYVURE_WEB_STRIPE_PRICES` (see the test setup below) or the legacy single
price alone. Check the protected configuration against
[the settings reference](docs/CONFIGURATION.md) after a startup refusal.
Never paste settings or webhook events into logs or issue reports.

Follow the [upgrade procedure for your revision](#redeploying-after-a-code-change). The bot installs
the billing columns automatically. Do not run ad hoc SQL to reset grace
dates or use a legacy image to write to the migrated store. After recovery,
verify the oldest unpaid period, active checkout leases and plan state
against the provider before resuming sales.

1. **Provision the shared secret** in the secret manager using 48 random
   bytes encoded as URL-safe base64. Set the same value privately as
   `INTERNAL_API_SECRET` on the bot and `LYVURE_WEB_BOT_INTERNAL_API_SECRET`
   on the backend. Do not print it.
2. **Bring the bot up first.** Its compose project creates the internal
   `lyvure-billing` network the web backend joins:
   `docker compose up -d --build`, then look for
   `Internal billing API listening on 0.0.0.0:8081` in `docker compose logs lyvure`.
   No host port is published; `ss -tlnp | grep 8081` on the host shows nothing.
   That does not make it unreachable from the host: any process on the VPS can
   still connect to the container's own IP on either network. The shared
   secret is what keeps it closed.
3. **Configure Stripe (test mode)** in `web/.env`: a restricted test key, the
   Price IDs (since Stufe 6b `LYVURE_WEB_STRIPE_PRICES`, see "Stripe test setup
   (Stufe 6b)" below) and the webhook signing secret. Create the restricted key
   **from zero permissions** ("Create restricted key", every resource left at
   *None*) and grant exactly these:

   | Resource | Access | Why |
   |---|---|---|
   | Checkout Sessions | Write | creates the subscription checkout |
   | Subscriptions | Write | Read subscriptions, update prices and create, change or release schedules. Stripe includes schedules under this permission. |
   | Invoices | Read | each of those fetches expands `latest_invoice`; without this Stripe refuses it (403), every webhook answers `503` and no paying guild ever reaches Pro |
   | Customer portal | Write | Read the dedicated configuration and open the payer’s portal. |
   | Prices | Read | Stufe 6b: the configured prices are read and checked at startup and shown on the plan page |


   Nothing else — in particular no Customers, Refunds or Webhook endpoints:
   the web container holds this key. Subscriptions (write) is the one
   permission Stufe 6b widens; the code only ever changes the price of a
   subscription whose Stripe metadata names the signed-in payer and the
   server, after the bot confirmed that payer's permission.
   The backend probes the key once at startup (`GET /v1/invoices?limit=1`) and
   logs one `ERROR` naming the missing permission if Invoices (read) is
   absent; an unreachable Stripe at that moment is only a warning. Check the full permission set during
   [7e.6](#managed-payments-verification-7e6). Register the 17 events in
   `web/.env.example` at `https://<your-domain>/api/stripe/webhook` with
   the same API version as the service (`2026-08-26.dahlia`). Set
   `LYVURE_WEB_STRIPE_PORTAL_CONFIGURATION_ID` before starting the backend.
   Leave `LYVURE_WEB_STRIPE_MANAGED_PAYMENTS_COUNTRY_BLOCK=off` pending
   confirmation from Stripe Support. See the [account settings](web/README.md#stripe-account-settings-this-code-relies-on).
   Under **Billing → Revenue recovery → Retries**, choose **Cancel the
   subscription** after the last failed retry.
4. **Bring the web interface up:** `docker compose -f web/docker-compose.yml up -d --build`.
   Check for `Stripe billing configured: test mode` and `Stripe billing ready` separately.
5. **Enforce, with your own servers complimentary.** Put your own servers into
   `BILLING_COMPLIMENTARY_GUILD_IDS` first, then set `BILLING_MODE=enforced`
   and restart the bot (the full deploy discipline: online backup, integrity
   check, row counts, a tagged rollback image). Guilds without a subscription
   or a complimentary entry move to Free: their Pro settings are kept and pick
   up again with Pro. Enforcement comes first because the checkout refuses
   every guild whose plan no subscription decides (`409 nothing_to_buy`):
   with billing disabled, nothing can be bought.
6. **Only after the 7e.6 checks**, subscribe a test server that is not complimentary, from the dashboard
   with a Stripe test card, and check `/lyvure-plan` in that server: Free
   before, Pro paid through a date after.

Live keys are refused by the web backend unless
`LYVURE_WEB_STRIPE_ALLOW_LIVE_MODE=true` — a separate decision from everything
above. Repeat the account checks for live, including tax review, Stripe
approval, separate native country restriction confirmation and the live
endpoint’s own signing secret. Never copy a sandbox confirmation to live.

**The retry setting.** Stripe's "If all retries for a payment fail" has three
possible final actions, and Lyvure's entitlement is correct under each:

- **Cancel the subscription** (recommended, and the sandbox default: Smart
  Retries, 8 retries within 2 weeks, then cancel) — Stripe sends
  `customer.subscription.deleted`, the subscription is `canceled`, Pro has
  already ended with the 7-day payment grace and stays off.
- **Mark the subscription as unpaid** — status `unpaid`, which grants nothing
  from that moment.
- **Leave the subscription past-due** — Stripe keeps charging each new period.
  The payment grace is anchored at the oldest unpaid period and survives the
  rollover and any write-off, so no period earns a new grace; a written-off
  subscription that Stripe reports `active` again grants nothing until a
  payment is actually seen.

Cancel is recommended because it ends the subscription in Stripe too: nobody
keeps being invoiced for a service they no longer have, and the admin can
subscribe again cleanly.

**Troubleshooting.** `Stripe key self-check: the key lacks the Invoices (read)
permission` in the web log means exactly that: add the permission (step 3); no
restart is needed for syncs to recover, but the check itself only runs at
startup. `Stripe refused a checkout … (HTTP 400: …, param <name>)` names the
parameter Stripe objected to, when Stripe names one; some refusals
carry only their type, and Stripe’s
Dashboard request log (Developers → Logs) shows the full message the
backend deliberately never writes. `The bot's billing API refused this service's shared secret`
in the web log means the two secrets differ. Webhooks answered `503` are safe:
Stripe redelivers them, and every redelivery is idempotent. If the web
interface was down for longer than Stripe's retry window, the reconciliation
that runs a minute after startup and every six hours re-syncs every
subscription.

## Stripe test setup (Stufe 6b)

Stufe 6b sells Pro and Pro Plus, each monthly or yearly, and lets the payer
move between them. Everything here is **test mode**: `BILLING_MODE` stays as
it is and the live-key lock stays on. New Checkout Sessions require
Managed Payments. Stripe selects the payment methods. No amount is written in this repository; the amounts live
in Stripe only, and the public page says prices are announced at launch.

**Deploy order.** Stop new checkouts while upgrading. Dry-run the bot
against a copy of the database backup first. Upgrade the bot before both
web services. The web needs the new bot routes, including
`/internal/v1/guilds/billing/checkout`. Follow the [6i and 6j rollout
checks](docs/ROLLOUT.md) for migrations, existing cost overrides, active
sessions and rollback.

1. **Products and prices** (Stripe Dashboard, test mode, Product catalogue).
   Two products, "Lyvure Pro" and "Lyvure Pro Plus", each with two recurring
   prices: monthly and yearly, **base currency EUR**, licensed (not metered),
   interval count 1, tax behaviour as decided for launch. Pro Plus must cost
   more than Pro at each interval; the web refuses to start otherwise.
2. **USD (optional, but all or none).** On each price add a USD amount under
   "Add more currencies" (a currency option). Checkout then shows US
   customers USD on its own: Lyvure never sets a currency on the session, and
   Stripe localises the currency only when the session names none. Either
   every configured price has the USD option or none does; a mix refuses to
   start. To see it in test mode, check out with a card and billing address in
   the US (Stripe localises by the customer's location).
3. **Founder prices (optional).** Two more prices on the **Pro** product
   (monthly, yearly; never Pro Plus), same currencies. They are sold only
   while `LYVURE_WEB_FOUNDER_UNTIL` lies in the future, and a subscription keeps
   its founder price for its whole life. An upgrade to Pro Plus leaves the
   founder price behind, and a later downgrade returns to the normal Pro
   price. Check the warning on both the offer and the confirmation.
4. **IDs into `web/.env`:**

       LYVURE_WEB_STRIPE_PRICES=pro:month=price_…,pro:year=price_…,pro_plus:month=price_…,pro_plus:year=price_…
       # optional:
       LYVURE_WEB_STRIPE_FOUNDER_PRICES=pro:month=price_…,pro:year=price_…
       LYVURE_WEB_FOUNDER_UNTIL=2027-03-31T23:59:59Z

   `LYVURE_WEB_STRIPE_PRICE_ID` (Phase 4c) is still read when
   `LYVURE_WEB_STRIPE_PRICES` is empty, as Pro monthly alone. If both are set, the
   legacy ID must match the configured Pro monthly ID. Subscriptions on the old price stay Pro as long as that
   price is one of the configured Pro prices and payment is verified.
5. **Dedicated portal.** In Settings → Billing → Customer portal, disable
   billing address, plan and quantity changes. Allow payment method updates
   and cancellation at period end. Supply the active configuration ID in
   `LYVURE_WEB_STRIPE_PORTAL_CONFIGURATION_ID`. A missing ID prevents
   startup. An unsafe or unreadable configuration prevents portal access.
   Offer verified support for cancellation even after loss of Discord roles.
6. **Restricted key.** Use the five permissions in step 3 of “Plans and
   billing (Phase 4c)”. No Invoice Payments or Customers permission is needed.
7. **Start the web.** The log shows `Stripe billing ready: pro/month price_…
   (… eur, … usd minor units); …` once every configured price was read and
   checked. A missing, archived or inconsistent price blocks startup.
   If Stripe times out at startup, the backend warns and waits for a
   successful read before selling.

**Upgrades, downgrades and cancellation.** An upgrade invoices the
prorated difference immediately (`proration_behavior=always_invoice`,
`payment_behavior=pending_if_incomplete`). Preserve the paid plan until the
proration is verified. For a pending payment, wait for the next sync. For
an unsupported method or a definitive failure, update the payment method in
the portal. Never retry with looser payment rules. Schedule Pro Plus → Pro at
the period boundary with `from_subscription`, `proration_behavior=none` and
`end_behavior=release`. Release to withdraw the downgrade. The portal
cancels at period end. Keep the interval until cancellation.

**Refunds are manual.** Lyvure issues no refund. To refund a payment, open the
invoice in the Stripe Dashboard and refund it there; cancel the subscription
there too if it should end now. The next webhook brings the result to the
bot.

### Managed Payments verification (7e.6)

The operator completed **7a**. The final team-owned Discord application
has its branding, Guild Install and `https://lyvure.app/api/auth/callback`.
Credential changes, invite and controlled command sync wait for the separate
cutover. Keep `noindex` active until public launch. **7e.1–7e.4** cover the
contract and offline implementation. **7e.5** covers [6p triage and parity](docs/REHEARSAL.md#7e5-triage).
**7e.6 requires the merged PR, Stripe confirmation and explicit operator approval.**

1. Keep Checkout closed while migrating. Drain open sessions, back up and
   rehearse restore. Upgrade the bot first, then the backend and frontend
   together. The additive columns on `guild_subscriptions` hold
   `managed_payments`, `paid_period_start`, `paid_through`, `paid_invoice_id`
   and `confirmed_tier`. Older rows begin with unknown evidence and grant
   no paid rights until verified. A standard subscription remains standard.
   Reconcile and compare existing agreements before reopening. Check any
   missing proof manually. Recovery can inspect up to ten paid invoices
   when a renewal or proration obscures the service invoice. If rollback
   is needed, keep sales closed and restore matching service versions.
   Reconcile later payments and replay newer erasures before serving again.
2. Verify Managed Payments eligibility in this sandbox. The operator has
   requested the native country restriction from Stripe Support. An open
   ticket is insufficient. Only after written confirmation for this account,
   set `LYVURE_WEB_STRIPE_MANAGED_PAYMENTS_COUNTRY_BLOCK=test`. This is an
   operator assertion. Stripe enforces the block in hosted Checkout.
   Changing the account requires resetting it to `off`. For live, request
   activation separately and set `live` only after approval. No custom Radar
   rule, shipping-country list or client-supplied country participates.
3. In the Dashboard assign both products the same eligible personal-use
   tax code. Review Cloud AIaaS (`txcd_10105001`) versus SaaS
   (`txcd_10103000`) with the tax adviser in 7b. Existing `exclusive`
   test prices remain readable. Create new `inclusive` prices for consumer
   totals and check all four slots, any founder offers, currency options
   and Adaptive Pricing where enabled. Verify the final total and invoice.
   A fixed tax behavior requires a replacement Price. Plan the transition
   of existing subscriptions before removing any referenced ID from the
   catalog. Never silently remap a price. Live launch requires inclusive prices.
4. Set `LYVURE_WEB_STRIPE_PORTAL_CONFIGURATION_ID` to the dedicated active
   test-mode `bpc_…`. Disable billing address, price and quantity edits. Verify
   payment method management and cancellation (`at_period_end`) in the
   hosted UI. Check the five restricted permissions. On the existing sandbox
   endpoint retain all 13 events and add these four to reach the 17 in
   `web/.env.example`.

   - `customer.updated` for country diagnostics. Link changes can go unreported.
   - `customer.subscription.pending_update_applied` for a completed pending change.
   - `customer.subscription.pending_update_expired` for an expired change.
   - `invoice.payment_succeeded` for payment reconciliation.

   Compare the entire endpoint selection, API version and mode. Confirm
   signatures and retry handling with that endpoint's secret. A local
   listener uses its own secret and does not verify the Dashboard selection.
   Check the portal refusal and the support path after losing the last
   server role. Verify delivery to `support@lyvure.app` before inviting payers.
5. On a private local desktop with Python dependencies, installed frontend,
   Stripe CLI authenticated to this sandbox and free ports 3000, 3001, 8080,
   18081 and 18090, use isolated local env files. Match both internal secrets.
   Supply the restricted test key, four-price map without a legacy override,
   dedicated portal ID, confirmed `test` gate and listener signing secret.
   Use only synthetic identities and test payment data. Keep credentials,
   account IDs, receipts and the transcript out of Git and chat.

       stripe listen --forward-to http://127.0.0.1:3000/api/stripe/webhook
       # In a second terminal, with the expected sandbox ID and a new private file
       python scripts/verify_stripe_sandbox.py --run-sandbox --account acct_… --out /private/path/check.txt

   The guided run uses local Discord fixtures, Next.js, the backend and
   a disposable bot database. It makes real sandbox requests. Confirm
   Stripe explicitly refuses an uncovered country before completing the
   same hosted Checkout with a supported test address. Abandonment alone
   is insufficient. Stop if Stripe accepts the uncovered country. Check
   the signed event, confirmed invoice, portal, upgrade, scheduled change
   and release. By default the harness expires its open session or cancels
   its own subscription. Review any interrupted cleanup in the Dashboard.
   A test customer and historical billing records can remain.
6. Separately exercise delayed success and failure where available,
   authentication, rejected upgrade, renewal, cancellation and reconciliation.
   Verify no first-payment grace, one renewal clock, and agreement between
   dashboard and Discord. Record unavailable methods as unverified. Keep
   checkout closed on any unresolved tax or payment discrepancy.

The country restriction only covers purchase. Check proposed Dashboard or
API address changes before applying them. Review missing or uncovered
country warnings in Stripe before renewal. The latest invoice may show an
older address and Link can change addresses without `customer.updated`.
Stripe may continue renewal with tax obligations falling back to the
merchant. Review exposure with the tax adviser. Warnings never change access
or cancel a subscription. Recheck the diagnostic country list against
[Stripe tax coverage](https://docs.stripe.com/payments/managed-payments/tax-compliance)
before rollout and whenever coverage changes.

### Two payers for one server

The bot reserves one checkout per guild before the web requests a hosted
session. With the default window, the attempt expires after 30–40 minutes.
The same payer can reopen the same offer. Other attempts receive the time
remaining. A second payer produces one warning per lease. A timeout does
not prove the hosted session was never created, so the lease still expires
at its original deadline. Do not clear it by hand.

A late confirmation beyond expiry or a subscription created outside Lyvure
can still overlap. The bot raises a count-only `OPERATOR ALARM` at most
once per server every six hours per process. The higher plan applies. Use
the authorized Stripe Dashboard to group active subscriptions by metadata
`aura_guild_id`, then confirm the current server and billing period. Keep
subscription and payer identifiers out of support channels and logs. Agree
with the admins on the subscription to keep before the operator cancels
and refunds any confirmed duplicate.

### Click-test matrix (test mode)

Test cards: `4242 4242 4242 4242` (succeeds), `4000 0000 0000 0341`
(attaches, then every charge is declined), `4000 0025 0000 3155` (asks for
3-D Secure). Use a **test clock** for anything that needs time to pass:
create the customer **on that clock first**, then create the test
subscription for that customer with the test server and payer metadata.
Lyvure's normal Checkout creates a customer without a clock. A clock cannot
be attached to that customer later. Test the normal purchase separately.
The offline lifecycle check is `python scripts/billing_acceptance.py`.

| # | Step | Expected |
|---|---|---|
| 1 | Buy Pro monthly (`4242…`) | `/lyvure-plan` and the plan page show Pro; Stripe shows the monthly Pro price |
| 2 | Buy Pro Plus yearly on another server, `PLAN_TIERS_ENABLED=true` | Pro Plus, yearly; usage card shows the Pro Plus month limit |
| 3 | Upgrade the server from 1 | Pro Plus at once; an invoice for the prorated difference is paid |
| 4 | Downgrade the server from 2, then advance the test clock past the period end | Plan page shows the planned change and its date; after the clock, Pro yearly |
| 5 | Downgrade, then "Keep Pro Plus" | Schedule released, nothing changes |
| 6 | Cancel in the portal | "Ends on …"; after the clock, Free; facts stay |
| 7 | Two admins open checkout together | One session opens. The other admin sees the remaining wait. Abandon the session and try again at expiry. |
| 8 | Upgrade with `4000 0000 0000 0341` as the default card | Refused with the payment message; plan stays Pro; page says the change waits for its payment; after switching to `4242…` in the portal, a new upgrade succeeds |
| 9 | Founder window open (`LYVURE_WEB_FOUNDER_UNTIL` in the future) | Pro offers show the founder line and the founder amount; checkout uses the founder price |
| 10 | Founder window closed (date in the past, restart) | Standard Pro offers. Existing founder prices continue until an upgrade, which warns that the price is lost. |
| 11 | `PLAN_TIERS_ENABLED=false` | Pro Plus is not offered and no upgrade button is shown; a downgrade of an existing Pro Plus still works |

## The web interface on the server

The web stack runs as its own compose project next to the bot and behind the
**Caddy that is already installed on the host** (a systemd service, not a
container) and already serves the portfolio site on ports 80 and 443. Add
two site blocks to that Caddy and reload it gracefully. Only `lyvure.app`
serves the application, OAuth callback and Stripe webhook. On HTTPS,
`lyvure.com` returns a permanent 308 redirect to `https://lyvure.app` with
the original path and query. Both hosts keep `X-Robots-Tag: noindex` until
public launch.

### What is reachable from where

| Component | Listens on | Reachable from |
|---|---|---|
| Caddy, site `lyvure.app` | host ports 80, 443 | the internet. Port 80 only redirects to HTTPS |
| Caddy, site `lyvure.com` | host ports 80, 443 | HTTPS redirect to the primary site. No upstream |
| Frontend (Next.js) | `127.0.0.1:3000` on the host | the host only. Caddy proxies to it |
| Backend (FastAPI) | port 8080 on the `lyvure-web` network | the frontend container. No host port |
| Bot's internal billing API | port 8081 on `lyvure-billing` (internal) | the web backend. No host port |

"No host port" is not "unreachable from the host": any process on the VPS can
connect to a container's own address. The backend trusts nothing on that basis
(see the client address below), and the bot's internal API is closed by its
shared secret, not by the network. Caddy's own admin API listens on
`localhost:2019` (its default, predating Lyvure); any local user can reconfigure
Caddy through it.

`web/docker-compose.yml` publishes the frontend on `127.0.0.1` on purpose:
Docker's published ports bypass the host firewall, so binding every interface
would put plain HTTP on the internet next to Caddy.

### Prerequisites

1. **DNS.** Before rollout, verify that both `lyvure.app` and `lyvure.com`
   resolve to the intended service and that Caddy can complete certificate
   validation for both. Check any edge redirects for loops.
2. **Ports 80 and 443 open** on the host firewall and in Netcup's panel. They
   already are for the portfolio; the certificate challenge needs them.
3. **The bot is up** (it creates the `lyvure-billing` network the web backend
   joins).
4. **Discord:** under the application's OAuth2 → Redirects, add exactly
   `https://lyvure.app/api/auth/callback`.
5. **Stripe (test mode):** a webhook endpoint (below) and its signing secret.
6. **The `lyvure-web` subnet is free.** The compose file pins `172.16.86.0/28`.
   List every subnet already in use:
   `for n in $(docker network ls -q); do docker network inspect -f '{{.Name}} {{range .IPAM.Config}}{{.Subnet}} {{end}}' "$n"; done; ip -4 route`.
   Nothing may lie inside `172.16.86.0/28` or contain it. Docker's automatic
   pools start at `172.17.0.0/16`, so it never hands out this range by itself;
   only a hand-made network or a host route can collide. (Checked 2026-10-01:
   the host uses `172.17`–`172.20.0.0/16` and the public `/22`, nothing else.)

### `web/.env` on the server

Copy the laptop's `web/.env` with `scp` (never through git, never printed),
`chmod 600` it, then change exactly these lines (they are not secrets):

    LYVURE_WEB_OAUTH_REDIRECT_URI=https://lyvure.app/api/auth/callback
    LYVURE_WEB_POST_LOGIN_REDIRECT_URL=https://lyvure.app/
    LYVURE_WEB_CHECKOUT_SUCCESS_URL=https://lyvure.app/?checkout=success
    LYVURE_WEB_CHECKOUT_CANCEL_URL=https://lyvure.app/?checkout=cancelled
    LYVURE_WEB_BILLING_PORTAL_RETURN_URL=https://lyvure.app/

- `LYVURE_WEB_POST_LOGIN_REDIRECT_URL` is also what the billing routes compare a
  request's `Origin` against (`WebSettings.frontend_origin`): it must be
  exactly the public origin, `https`, no port.
- `LYVURE_WEB_SESSION_COOKIE_SECURE` stays unset (on).
- `LYVURE_WEB_STRIPE_WEBHOOK_SECRET` must be the signing secret of the **server's
  own endpoint**, not the `stripe listen` one from local testing.
- `LYVURE_WEB_DISCORD_BOT_TOKEN` must equal the bot's `DISCORD_TOKEN` (compare by
  hash, not by eye).
- `LYVURE_WEB_BOT_INTERNAL_API_URL` stays `http://lyvure-bot:8081`.
- Do not set `LYVURE_WEB_TRUSTED_PROXY_ADDRESSES`; the compose file sets it.

### Bringing it up

    cd ~/projects/lyvure && git pull --ff-only
    docker compose -f web/docker-compose.yml up -d --build

Only the `lyvure-web` project is touched. Check: both containers healthy with
`RestartCount` 0; the backend log shows `Stripe billing configured: test mode`,
`Stripe key self-check passed` and the `Request limits per client` line;
`ss -ltnp` shows `127.0.0.1:3000` and nothing new on a public address.

### Adding the site to Caddy

`/etc/caddy/Caddyfile` belongs to root, so the steps that change it need
`sudo`. The template `web/deploy/Caddyfile.lyvure` defines both Lyvure sites
without global options. The append command below assumes neither host is
configured yet. If either is present, replace its block in the staged copy
and add only the missing block. Each hostname must appear exactly once.

1. **Back up** (as the normal user):

       TS=$(date -u +%Y%m%d-%H%M%S); B=~/backups/caddy-$TS-pre-lyvure-web
       mkdir -m 700 -p "$B" && cp -p /etc/caddy/Caddyfile "$B/Caddyfile.before"
       ls -la /etc/caddy > "$B/etc-caddy-listing.txt"

2. **Stage** the combined file, and confirm the existing sites are untouched:

       mkdir -p /tmp/lyvure-caddy
       { cat /etc/caddy/Caddyfile; printf '\n'; cat ~/projects/lyvure/web/deploy/Caddyfile.lyvure; } > /tmp/lyvure-caddy/Caddyfile.new
       chmod 644 /tmp/lyvure-caddy/Caddyfile.new

   `caddy adapt` both files and compare the JSON routes of every unrelated
   hostname: they must be identical except for the path of the configuration
   file itself, which `file_server` hides (and which is the same once the file
   is installed).

3. **Validate as the `caddy` user, install, reload gracefully** (with sudo):

       sudo -u caddy -H caddy validate --config /tmp/lyvure-caddy/Caddyfile.new --adapter caddyfile \
         && sudo cp -a /etc/caddy/Caddyfile /etc/caddy/Caddyfile.bak-$TS \
         && sudo install -m 644 -o root -g root /tmp/lyvure-caddy/Caddyfile.new /etc/caddy/Caddyfile \
         && sudo systemctl reload caddy

   Validate as `caddy`, not as root: validation opens the new access log, and
   a log file created by root is one the running Caddy cannot open. A reload
   that fails leaves the previous configuration running.

4. **Verify immediately:** the portfolio answers with exactly the status codes
   and headers it had before (compare against a snapshot taken in step 1);
   then `https://lyvure.app` serves the sign-in page with a valid
   certificate, `http://` redirects to `https://`, the response carries
   `X-Robots-Tag: noindex` and an HSTS header **without** `includeSubDomains`,
   and an unsigned `POST /api/stripe/webhook` is answered `400`.
   Check the redirect without following it. A request to
   `https://lyvure.com/setup?check=1` must return `308` with
   `Location: https://lyvure.app/setup?check=1`, HSTS and `noindex`.

**Rolling the Caddy change back** (portfolio not exactly as before, or anything
unexpected):

    sudo install -m 644 -o root -g root ~/backups/caddy-<TS>-pre-lyvure-web/Caddyfile.before /etc/caddy/Caddyfile && sudo systemctl reload caddy

The access log for this site is `/var/log/caddy/lyvure.app.access.log`
(rotated at 10 MiB, ten files, 30 days). It never contains bodies; Caddy redacts
cookies and `Authorization`, and the block additionally drops `Stripe-Signature`
and the OAuth callback's `code` and `state`.

### Registering the Stripe webhook

In the Stripe Dashboard, **in the sandbox** (the sandbox banner is visible):
Developers → Webhooks → add an endpoint at
`https://lyvure.app/api/stripe/webhook` with the 17 events listed in
`web/.env.example`. Reveal its signing secret, type it into the server's
`web/.env` as `LYVURE_WEB_STRIPE_WEBHOOK_SECRET` (with an editor on the server, so
it never passes through a chat or a terminal history on another machine), then
restart only the backend:

    docker compose -f web/docker-compose.yml up -d --force-recreate backend

### Connecting the bot

The web backend reaches the bot's internal billing API only once the bot has
`INTERNAL_API_SECRET` set, with the same value as
`LYVURE_WEB_BOT_INTERNAL_API_SECRET`. Adding it is a bot restart: take the full
deploy discipline (online backup of the database, integrity check, row counts,
a tagged rollback image), add the line, `docker compose up -d lyvure`, and look
for `Internal billing API listening on 0.0.0.0:8081 (web dashboard setup off)`.
`BILLING_MODE` is a separate decision (see "Plans and billing").

### Setting servers up from the web (Stufe 4) -- ships dark

The internal API serves setup overview, state and apply behind
`INTERNAL_SETUP_API_ENABLED`. Deploy the bot first, then the backend and
frontend. Follow [rollout](docs/ROLLOUT.md). No new required web setting.
Setup uses fresh permission checks. `LYVURE_WEB_RATE_LIMIT_SETUP_*` still
bounds reads and writes. `LYVURE_WEB_SETUP_WRITE_PERMISSION_MAX_AGE_SECONDS`
applies only to web candidate decisions.

### Knowledge, review and data in the web (Stufe 5) -- ships dark

The same internal API carries six more routes, switched off until
`INTERNAL_KNOWLEDGE_API_ENABLED=true` (reads) and
`INTERNAL_REVIEW_API_ENABLED=true` (confirm and discard; needs the read switch
too) are in the bot's `.env`. Order: deploy the bot with both off, then the
web stack, check the notice on the test server, switch the reads on, check,
then switch decisions on: docs/ROLLOUT.md, "Web knowledge and review
(Stufe 5)", has the steps and the rollback. No migration and no new table.
The web backend needs no new required setting; its limits
(`LYVURE_WEB_RATE_LIMIT_KNOWLEDGE_READ_*`, `LYVURE_WEB_RATE_LIMIT_REVIEW_USER_*`,
`LYVURE_WEB_RATE_LIMIT_REVIEW_GUILD_*`) have defaults. Each decision logs one
line in the bot, `Candidate confirmed through the web dashboard (<judgement>)`
or `Candidate discarded through the web dashboard`, with no server, candidate,
fact or member named.

### The client address and rate limiting

The backend limits requests per client in four buckets (sign-in, billing
actions, the Stripe webhook, everything else); the limits and the reasoning
behind each default are in `web/.env.example`, and every one is an
`LYVURE_WEB_RATE_LIMIT_*` setting. A client over its limit gets `429` with
`Retry-After`, before any request body is read. Only webhook deliveries that
fail signature verification count against the webhook's limit, so Stripe's own
deliveries are never refused by it.

The limit is keyed by the real client address, which the backend takes from
`X-Forwarded-For` **only** when the request comes from the frontend container's
pinned address, and then from the right-hand end. Caddy (with no
`trusted_proxies`) replaces whatever `X-Forwarded-For` a client sends with the
client's real address, and Next.js passes it on unchanged, so a client cannot
choose its own identity. `Forwarded` and `X-Real-IP` are never read. To raise a
limit, set the variable in `web/.env` and recreate the backend.

An IPv4 client is one address. An IPv6 client is its whole `/64`, the block a
single subscriber is normally given, because a client could otherwise rotate
through 2^64 addresses of its own. The domain has an `AAAA` record, so phones
on mobile data often arrive over IPv6. The other side of this choice: many
visitors behind one carrier-grade NAT IPv4 address share one budget.

Page and static-file requests are served by Next.js and are not rate-limited
(the stock Caddy build has no rate-limit module, and rebuilding the host's
Caddy with a plugin would put the other site at risk).

### Sessions stay in memory (decision)

Restarting the backend logs every user out. That is accepted: it costs a
re-login, it has no effect on billing (a webhook or a reconciliation never
depends on a session; verified in the Phase 4c audit, E4), and it means no
Discord token is ever written to disk. Durable sessions are deferred until a
feature needs them.

### Rolling the web stack back

- **Take the site off Caddy:** restore the backed-up Caddyfile and reload (above).
- **Stop the web stack:** `docker compose -f web/docker-compose.yml down`
  (removes only the `lyvure-web` containers and its own network; the external
  `lyvure-billing` network and the bot are untouched).
- **Disconnect the bot:** remove the `INTERNAL_API_SECRET` line from `.env` and
  `docker compose up -d lyvure`; the log then says the internal billing API is
  not started.

## Restart policy: what `unless-stopped` actually guarantees

Both Lyvure and Epiphyte use `restart: unless-stopped`. This **does**
auto-recover, unattended, from:
- The containerized process crashing on its own (unhandled exception, OOM)
- A Docker daemon restart or VPS reboot

This **does not** auto-recover from an operator-issued `docker kill` or
`docker stop` — Docker treats that as explicit intent and will not restart
the container again until a manual `docker start` (or
`docker compose up -d`). In the pre-6q.5 drill, running `docker kill` on
`aura-aura-1` left it in `Exited (137)` with `RestartCount=0` until manually
restarted. The data in `data/aura.db` was confirmed intact throughout.
If you deliberately stop the container, you must deliberately start it
again.

## Troubleshooting checklist

- **Container won't start / exits immediately:** `docker logs lyvure-lyvure-1`
  first. Most likely cause is a missing or malformed `.env` value. If the log
  instead shows `discord.errors.PrivilegedIntentsRequired`, this deploy added
  or already contains a request for a privileged intent (Message Content,
  Server Members) that isn't enabled yet under Bot > Privileged Gateway
  Intents in the Discord Developer Portal — see the pre-deploy intent check
  below. This takes down the **whole bot** in a crash-loop, not just the one
  feature that needed the intent; enable the portal setting and redeploy,
  it is not a code bug.
- **`/lyvure-ask` returns nothing / errors:** check `LLM_API_KEY` and
  `LLM_PROVIDER` in `.env`, and confirm the OpenRouter key is funded.
- **`/lyvure-ask` says today's AI answers are used up:** a daily cap was reached
  (see "Daily limits for `/lyvure-ask`"), or the operator budget is in `hard`
  mode and exceeded. `docker logs lyvure-lyvure-1 | grep "/lyvure-ask in guild"`
  shows which cap and the counts.
- **`/lyvure-pending` always reports nothing to review:** confirm the channel
  was actually opted into extraction via `/lyvure-config` — a channel enabled
  only for proactive relief never feeds the extraction queue. Also check
  `EXTRACTION_DAILY_CAP` hasn't hit 0 for the day and that `EXTRACTION_MODEL`
  (or its `SYNTHESIS_MODEL` fallback) is configured.
- **`/lyvure-pending` shows a dedup hint but no judgement:** expected whenever
  `SUPERSESSION_DAILY_CAP` is spent for the day, no supersession model
  resolves, or the call failed — all three degrade to the plain hint by
  design. `docker logs lyvure-lyvure-1 | grep -i "judge"` distinguishes them.
- **Missing digest.** Check `/lyvure-health`, plan access and the target
  permissions. Use the private preview to distinguish no changes from a
  disabled schedule. The first interval starts at activation. For an
  unconfirmed handoff, check the destination before taking any action.
- **Missing welcome.** Check startup, the Server Members intent, channel
  permissions, eligible facts, join history and daily attempts. A member
  must see the channel. A private copy requires a confirmed channel welcome
  for that join and access to its message history.
- **Repeated summaries.** Check the configured target, delivery records and
  whether another bot instance uses a different database or an older
  snapshot. Do not remove pending claims or roll back the send history.
- **A linked fact never shows up in an answer:** expected in two cases and a
  problem in a third. Expected: the synthesis model judged it irrelevant to
  that particular question (it is offered, never forced), or more than five
  linked facts were available and it fell outside the cap. A problem: check
  the link actually exists by running `/lyvure-link` on the same pair again — it
  reports "already linked" if it does. Note that expansion is one hop, so a
  fact linked to a fact linked to the match is not a candidate, by design.
- **`/lyvure-link` says a fact is superseded:** that is the command working. The
  message names the replacement; link that ID instead. Lyvure resolves existing
  links forward automatically, so this only affects links you are creating now.
- **Suspect two instances are live on the same token:** check
  `docker logs lyvure-lyvure-1 | grep -i identify` for gateway resume/identify
  conflicts, and confirm no local ThinkPad process is running (see step 6).
- **Resource pressure:** `ssh netcup-vps "docker stats --no-stream"` and
  `free -h` — Lyvure's CPU-based embedding model adds a few hundred MB of RAM;
  confirm headroom before adding further services to the same box.
