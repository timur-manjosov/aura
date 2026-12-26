# Lyvure Web Interface (Phases 4b and 4c, Stufen 4 to 6b)

Discord OAuth2 login, the list of servers a signed-in user may configure, and
— since Phase 4c — each server's plan: a Stripe-hosted checkout for Pro, the
Stripe billing portal for the person who paid, and the webhook that keeps the
bot's view of every subscription current. Since Stufe 4, admins can also set
a server up here with the same controls as `/lyvure-setup` (see "Setting a
server up from the web"). Since Stufe 5 they can read the server's knowledge,
confirm or discard extraction candidates, and see what Lyvure keeps (see "A
server's knowledge, review inbox and data"). Facts are not edited here.

```
web/
  backend/    FastAPI: the OAuth2 flow, sessions, the guild filter
  frontend/   Next.js: public site, server selection and dashboard
  docker-compose.yml   its own compose project, isolated from the bot
```

## Running it

For an upgrade follow [the coordinated cutover](../DEPLOYMENT.md#6q5-cutover-and-rollback)
first. Use the old files and project names to stop the old stack.

1. Create a Discord application at <https://discord.com/developers/applications>.
   Under **OAuth2 → Redirects**, add `http://localhost:3000/api/auth/callback`
   exactly as written — Discord compares it byte for byte on both legs of the
   flow.
2. `cp web/.env.example web/.env` and fill in the three credentials.
3. `docker compose -f web/docker-compose.yml up -d --build`
4. Open <http://localhost:3000>. The frontend is published on `127.0.0.1`
   only; nothing else on the network can reach it.

The `lyvure-web` network has a fixed subnet (`172.16.86.0/28`, outside Docker's
automatic pools) because the backend trusts exactly one pinned address -- the
frontend's -- to report the client address (see "Behind a reverse proxy"). A
checkout that already ran an older version of this project needs one
`docker compose -f web/docker-compose.yml down` first, so the network is
recreated with that subnet. If the subnet collides with something on a
particular machine, `up` says so ("Pool overlaps"); change it and both pinned
addresses together.

The [deployment template](deploy/Caddyfile.lyvure) proxies `lyvure.app` and
redirects `lyvure.com` to the same path and query on `https://lyvure.app`
with status 308. Register callbacks only on the primary domain. See
[the deployment runbook](../DEPLOYMENT.md#the-web-interface-on-the-server).

For development without Docker:

```bash
# backend
PYTHONPATH=web/backend python -m lyvure_web            # reads web/.env
# frontend (next dev reads this at start-up; a production build bakes it in)
cd web/frontend && LYVURE_WEB_BACKEND_ORIGIN=http://127.0.0.1:8080 npm run dev
```

Tests are part of the repository's single suite: `pytest` from the root runs
the bot's tests and this service's together. The live OAuth2 round trip is
`python scripts/verify_oauth_flow.py`.

## Why the bot token, and not the database

The brief for this sub-phase asked whether the web backend needs to read
`data/lyvure.db` at all to know which guilds Lyvure is running on, and named two
candidate answers: a read-only connection against the same file, or asking
Discord with the bot's own token. **This service asks Discord, and never opens
the database.**

The deciding argument is not convenience, it is correctness: **Lyvure's database
has no record of which guilds it is in.** Every `guild_id` in `schema.sql` is a
side effect of activity — a fact was extracted, a channel was configured, a
digest ran. So deriving membership from it would be wrong in both directions
at once:

- a guild that invited Lyvure five minutes ago has no rows anywhere, and would
  be reported as "Lyvure is not here" while Lyvure sits in it;
- a guild that removed Lyvure last month keeps all of its rows forever (facts
  are never deleted, only superseded — that is the knowledge model's whole
  point), and would be reported as a live installation.

Adding a membership table would fix that, but it would mean the bot writing
one more thing and the web service reading it — a second source of truth for
something Discord already answers authoritatively, kept in sync by code that
can drift. Discord *is* the register of who is in which guild.

Choosing this also sidesteps, rather than solves, the SQLite question
`reports/phase-4a-multitenancy-audit.txt` Section 5 raises. That audit found
the load-bearing constraint is not row count but **write concurrency**: every
writer in the bot funnels through one connection-level lock, and a second
process against the same file adds WAL reader/writer interplay to a design
that has never needed it. A read-only connection would probably have been
fine. "Probably fine" is exactly the shape of thing CLAUDE.md's No Grey Areas
principle says not to ship, and here it was avoidable for free.

### What this costs, stated plainly

**The web container holds the bot token.** That is a real expansion of blast
radius and the honest downside of this choice: the token is full bot
authority, not a read-only scope, and Discord has no narrower credential for
"list my guilds". Compromise of the web container is therefore compromise of
the bot's Discord identity.

What bounds it:

- the token is used at exactly one call site
  (`DiscordClient.fetch_bot_guild_ids`), for one read-only endpoint, and is
  never accepted from or echoed to a request;
- the backend publishes no host port at all — it is reachable only from the
  frontend container over an internal network;
- the container holds no database, no volume and no filesystem state; a
  compromise of it cannot reach Lyvure's facts.

What does **not** bound it, and should be said rather than implied: nothing
here stops an attacker who obtains that token from using it against Discord
directly. If that trade stops being acceptable — most plausibly when this runs
somewhere less controlled than one VPS — the alternative is the membership
table above, accepting its staleness and its second writer. That decision is
recorded here so 4c/4d inherit the reasoning rather than the conclusion.

When **4d** needs real database access (it will — editing facts is the point),
the read-only-connection option comes back on the table on its own merits.
This sub-phase not needing it is not an argument that it never will.

## Why one origin, and what it buys

The frontend proxies `/api/*` to the backend (`next.config.mjs` → `rewrites`).
The browser therefore only ever talks to one origin, which is what lets the
session cookie stay `SameSite=Lax`.

The alternative — frontend and backend on separate origins — forces
`SameSite=None` on the session cookie so that cross-origin `fetch` carries it,
and `SameSite=None` is precisely the setting that lets any third-party page
make authenticated requests on the user's behalf. It would then need CORS with
`allow-credentials` and an exact origin allow-list to claw the protection
back. The proxy avoids needing the protection in the first place. There is
also no CORS middleware anywhere in this service, and that is deliberate: no
cross-origin request is made, so none has to be allowed.

One consequence, found by running it rather than by reading the docs: Next
serialises `rewrites()` into the build output, so `LYVURE_WEB_BACKEND_ORIGIN`
must be set at **build** time for a production build. The Dockerfile takes it
as a build `ARG` and `web/docker-compose.yml` passes the internal service
address. `next dev` reads it at start-up as you would expect.

## What the frontend image contains

Next's `standalone` output is a minimal server, `server.js`, plus only the
`node_modules` it needs. It deliberately leaves out `public/` and
`.next/static`, expecting a CDN to serve them; this deployment has none, so
the Dockerfile copies both next to `server.js`, which then serves them. Until
Stufe 4b only `.next/static` was copied, and every image under `/images`
answered 404 in production while working in `next dev`.

`public/` holds the brand images and nothing else; a test
(`web/backend/tests/test_frontend_assets.py`) fails if a non-image or hidden
file appears there, if the runtime stage copies anything beyond those three
folders, or if a referenced image is missing. The build context excludes
`.env` files (`.dockerignore`), because Next would copy one into the bundle.

Images are answered with `Cache-Control: public, max-age=86400,
must-revalidate`: their names carry no content hash, so a long or `immutable`
lifetime would keep a replaced image stale.

## Security decisions in one place

| Decision | Where | Why |
|---|---|---|
| `state` stored server-side, single-use, TTL | `sessions.OAuthStateStore` | Proves this service issued it and it has not been replayed |
| `state` **also** mirrored in an httpOnly cookie | `routes/auth.py` | The store alone cannot tell whose login it was — an attacker's own valid state would otherwise bind a victim's browser to the attacker's account |
| Tokens never leave the process | `sessions.Session` | The browser gets an opaque identifier; there is no token in any response, verified on the wire |
| Session cookie: httpOnly, Secure, SameSite=Lax, Path=/ | `routes/auth.py::_set_cookie` | One place sets every cookie, so the flags cannot diverge per route |
| Store keys are SHA-256 digests | `sessions._digest` | A dump of the store is not a set of replayable credentials |
| Both in-memory stores are bounded | `WebSettings.max_*` | `/api/auth/login` is unauthenticated; an unbounded store is a memory lever |
| Post-login destination is config-only | `WebSettings.post_login_redirect_url` | A caller-chosen redirect target is the textbook open redirect in an OAuth callback |
| Logout is POST-only | `routes/auth.py::logout` | A GET logout is CSRF-able from any page with an `<img>` tag |
| `X-Forwarded-For` believed only from the frontend's pinned address, rightmost entry | `client_address.py` | A client-chosen address would choose its own rate-limit identity |
| Per-client limits before any body is read | `rate_limit.py` | Unauthenticated routes are memory and upstream-call levers; a flood must cost almost nothing |
| `Cache-Control: no-store` on every response | `app.SecurityHeadersMiddleware` | `/api/guilds` is a per-session answer behind a cookie; a shared cache would hand it to the next person |
| Redirects are not followed | `app.create_app` | Following one would forward a bearer token to wherever it pointed |
| Guild list fails closed on a Discord outage | `routes/dashboard.py`, `bot_guilds.py` | Without a trustworthy membership list the filter cannot be applied; answering anyway would list servers Lyvure is not in |
| Backend returns error **codes**, never prose | `errors.ErrorCode` | CLAUDE.md forbids user-facing text in logic; the frontend translates through the same key mechanism the bot uses |

## Known limits of this sub-phase

- **Sessions live in memory.** Restarting the backend logs everyone out. In
  exchange, no Discord token is ever written to disk and this sub-phase adds
  no table. Kept that way for the public deployment, on purpose: a restart
  costs a re-login and nothing else -- no webhook and no reconciliation
  depends on a session (Phase 4c audit, E4). The two stores stay behind small
  interfaces so durable sessions can be added when a feature needs them.
- **The session store's ceiling can evict a live session.** With `max_sessions`
  reached, the oldest login is dropped. That is recoverable (log in again);
  refusing all new logins would not be.
- ~~No rate limiting of its own~~ -- resolved for the web deployment: see
  "Behind a reverse proxy" below.

## Behind a reverse proxy (web deployment)

Deployed, the chain is

    browser --TLS--> host Caddy --> frontend (Next.js) --> backend

and the backend is reachable only from the frontend container (plus, as any
container is, from processes on the host itself).

### Service health

`GET /api/health` is local liveness. `GET /api/health?ready=1` checks the
authenticated bot readiness endpoint and last reconciliation outcome.
It returns only aggregate availability, with HTTP 503 on failure. It
does not call Stripe or Discord. See [monitoring](../DEPLOYMENT.md#monitoring-and-response)
for deadlines and failure handling. Session rotation, logout and idle
cleanup retire associated guild snapshots.

### Which address a request came from

Per-client rate limits need a reliable address. The backend sees the frontend
as its connection peer. What each hop does was
measured against the deployed versions, not assumed:

- **Caddy**, with no `trusted_proxies` configured, discards any
  `X-Forwarded-For` the client sent (one header or several) and writes exactly
  one entry: the client's real address. It passes `Forwarded` and `X-Real-IP`
  through untouched.
- **Next.js**'s rewrite proxy forwards `X-Forwarded-For` unchanged and adds
  nothing.

So the backend (`lyvure_web.client_address`) reads `X-Forwarded-For` only when
the peer is the frontend's pinned address (`LYVURE_WEB_TRUSTED_PROXY_ADDRESSES`,
set by the compose file), takes the rightmost entry that is not itself a
trusted proxy, and falls back to the peer for anything malformed. It never
reads `Forwarded` or `X-Real-IP`. uvicorn's own proxy-header handling is
switched off, so this is the only rule. The resolved address replaces the
connection's client address for rate limiting. Service and access logs omit
client addresses, raw paths and query strings. A request from anywhere but the frontend (a process on the host,
reaching the container's address directly) is attributed to its own address,
whatever header it carries.

### Request-rate limits

`lyvure_web.rate_limit`: per-client token buckets, applied before any route reads
a byte of the body, in a pure ASGI middleware.

| Bucket | Routes | Default (burst, then per minute) | Why |
|---|---|---|---|
| `auth` | `/api/auth/*` | 20, then 10 | a callback is a Discord token exchange and a user fetch |
| `billing` | `POST /api/billing/checkout`, `/portal` | 6, then 2 | each is a Discord, a bot and a Stripe call |
| `webhook` | `/api/stripe/*` | 60, then 60 | **failed verifications only**: a verified delivery hands its token back |
| `global` | everything else | 60, then 60 | a page view is three requests |

A refused request gets `429`, `Retry-After` (whole seconds until one token is
back) and `{"error": "rate_limited"}` with the usual security headers.
The limiter summarizes refusals by bucket and reports recovery. Service
logging also suppresses repeated warnings at the same site for five minutes.
No address, credential or request target is needed in those summaries.
IPv6 clients are keyed by their /64; clients behind one shared
address (a carrier-grade NAT) share its limits, which the defaults leave room
for at Lyvure's scale. Memory is bounded per bucket
(`LYVURE_WEB_RATE_LIMIT_MAX_TRACKED_CLIENTS`, least recently seen forgotten
first): about 11 MB with all four buckets full at the default.

The webhook bucket's refund is what keeps "a legitimate Stripe delivery is
never refused" true without exempting any address: Stripe's deliveries all
verify, so they never hold a token past their own verification, while a
client sending forgeries drains its bucket and is then refused without its
body being read. One residual, by construction: another Stripe account could
point its own endpoint at this URL, and Stripe would then deliver events
signed with *that* account's secret from the same addresses that deliver
Lyvure's. Those fail verification and count. Draining a Stripe address's bucket
that way takes over 60 failed deliveries a minute through that one address,
and a refused delivery is not lost -- Stripe retries it for up to three days,
and the six-hourly reconciliation re-syncs every subscription regardless.

## Plans and billing (Phase 4c)

With billing enforced, the legacy gate distinguishes Free and Pro.
With `PLAN_TIERS_ENABLED`, Free includes limited learning, a starter import
and onboarding. Pro adds proactive replies and digests. Pro Plus increases
limits. A downgrade preserves the server's knowledge and settings.

### Where subscription state lives, and why

Unlike guild membership, a subscription is a fact Discord cannot answer, so it
has to be stored somewhere, and the bot has to read it on every message. Two
designs were considered:

- **(a)** this service writes a dedicated table in `data/lyvure.db` directly;
- **(b)** the bot stays the only writer of its database and exposes a small,
  internal, shared-secret API that this service calls with what Stripe says.

**This project uses (b).** The deciding arguments:

1. **The internet-facing container stays away from the data.** The web backend
   is the process that receives unauthenticated webhook requests from the
   internet. Under (a) it would need `../data` mounted — the whole knowledge
   base of every guild — to write one table. Under (b) it still has no volume
   and no database handle: compromising it does not reach a single fact.
2. **One writer, one lock.** Every writer in the bot goes through one
   connection and one lock (`reports/phase-4a-multitenancy-audit.txt`,
   Section 5). A second process writing the same SQLite file brings WAL
   locking across containers, a second user ID owning `-wal`/`-shm` files, and
   `database is locked` errors surfacing in bot code that has never had to
   expect them — "very likely fine" in exactly the way Phase 4b chose not to
   ship.
3. **One owner for the schema.** Under (a) this service would have to know a
   table layout owned by `src/lyvure/db/schema.sql` without importing it.
4. **Idempotency where the state is.** The bot records each Stripe event ID in
   the same transaction as the snapshot it caused. (a) could do that too, but
   (b) keeps it in the process that also decides the plan.

What (b) costs, stated plainly: the bot process gains a listening socket (bound
only on the internal `lyvure-billing` network, no host port, authenticated
before anything is read), and a second network hop exists that can fail. A
failed hop answers Stripe with a 503, and Stripe redelivers — for up to three
days in live mode. Beyond that horizon the periodic reconciliation below heals
it.

### How a plan changes

Every handled webhook — and every reconciliation — runs the same three steps
(`lyvure_web.billing_sync.sync_subscription`):

1. ask the bot whether this event was already applied, and which **version**
   of the subscription it holds;
2. fetch the subscription from Stripe **now** — the event's own copy is never
   used, because Stripe does not guarantee event order and its timestamps are
   whole seconds that distinct events share;
3. ask the bot to store that snapshot **only if the version is still the one
   read in step 1** (compare-and-swap).

A stored snapshot therefore always comes from the most recent fetch, however
events are ordered or interleaved, and a delayed write that lands late carries
a stale version and is refused. No clock is compared anywhere.

Every six hours (`LYVURE_WEB_STRIPE_RECONCILE_INTERVAL_SECONDS`) every Lyvure
subscription is re-synced through the same path, which recovers events Stripe
stopped retrying while something was down.

### When the bot decides a guild is Pro

In `lyvure.billing.entitlement`, tested to the microsecond. Every boundary
leans towards the paying guild by a fixed amount and no further.

| Stripe state | Pro until |
|---|---|
| `active` / `trialing` | period end **+ 72 h** (`BILLING_RENEWAL_GRACE_HOURS`) — the delay a renewal confirmation can have while Stripe is still retrying it. Shown as "paid through" only while the period's invoice is `paid`; before that (a renewal between draft and charge, a payment still processing) it is shown as **payment pending**, with the same access |
| … but with an unpaid period still recorded against it (see `past_due` below) and this period's invoice not `paid` | Free immediately, until a payment is seen. Stripe answers a written-off invoice with `active`, and the next renewal's invoice then sits as a draft for an hour or more before it is charged; that window used to read as payment pending (V-05) |
| … set to cancel at period end, or with a cancel date | exactly that date, no grace |
| `past_due` (a renewal payment failed) | start of the **oldest period still unpaid** **+ 7 days** (`BILLING_PAYMENT_GRACE_DAYS`), and never past a cancel date. The start is recorded the first time the bot stores the subscription `past_due` and kept until a **paid** period is seen: later failed retries, a late webhook, Stripe rolling the still-unpaid subscription into its next period, and a written-off invoice (which Stripe answers with `active`) all leave it where it is. One grace per lapsed payment, not one per period |
| `unpaid`, `canceled`, `incomplete`, `incomplete_expired`, `paused` | Free immediately |
| collection paused, or the invoice billing the current period (its first or a renewal invoice) `void` / `uncollectible` | Free immediately (a failed bank debit voids the invoice while the subscription still reads `active`); a voided proration or one-off invoice does not count |
| any item not on `LYVURE_WEB_STRIPE_PRICE_ID`, or at quantity 0 | Free immediately, whatever the status: the subscription is pushed to the bot as granting nothing (`on_pro_price=false`) and a warning is logged |

For a `past_due` subscription, sync also reads open invoices and anchors
grace to the earliest recurring service period and the existing unpaid
history. An incomplete list or missing service period stops that sync.
A recovery payment missed entirely between failures cannot reset the
stored history. The effective plan may already be Free while an existing
agreement can still collect. Resolve it in the portal or through support
before starting another subscription.

When the status cannot be established — the web backend or the bot down, events
undelivered — the last stored snapshot keeps applying, and its own bound above
still ends it. The bot never reads subscription state from anywhere but its
own process memory, which is updated in the same step as each commit, so "the
subscription store was unreachable" is not a state a Pro trigger can observe.

### Security decisions

| Decision | Where | Why |
|---|---|---|
| Stripe-hosted Checkout and billing portal only | `stripe_api.py` | No card data ever touches this infrastructure; out of PCI-DSS scope |
| Guild checked server-side against a fresh Discord answer before any Stripe call | `routes/billing.py` | A guild ID in a request body is a request, not a fact |
| Guild and payer written into the **subscription's** metadata server-side | `StripeClient.create_checkout_session` | Every later event is resolved through data the customer cannot change |
| Webhook signature verified before the body is parsed, over the exact bytes, any failure refused | `routes/stripe_webhook.py` | The one control that stands between the internet and a plan change |
| Exactly one `Stripe-Signature` header, 1 MiB body ceiling, 5-minute timestamp tolerance | `routes/stripe_webhook.py` | Header pollution, memory levers and replay |
| Event ID recorded in the same transaction as the state | `lyvure.db.subscriptions` | Redelivery can neither grant nor revoke twice |
| Compare-and-swap on a per-subscription version | `lyvure.db.subscriptions`, `billing_sync.py` | Out-of-order and concurrent events converge to Stripe's current state |
| POST billing routes require `application/json`, a matching `Origin` and no `Sec-Fetch-Site: cross-site` | `routes/billing.py` | A third-party page cannot start a checkout or open a portal with the user's cookie |
| Billing portal only for a current manager who paid | `routes/billing.py` | Another admin of the same server must not see the payer's billing details |
| The browser sees a plan's standing, never customer or subscription IDs | `routes/billing.browser_plan` | Nothing a page can leak |
| Every Stripe URL handed to a browser checked against Stripe's hosts, in the backend and again in the page | `stripe_api.py`, `lib/api.ts` | A misconfigured API base cannot become an open redirect |
| Live keys refused unless `LYVURE_WEB_STRIPE_ALLOW_LIVE_MODE=true`; live events refused in test mode | `config.py`, `routes/stripe_webhook.py` | Going live is a separate, deliberate step |
| `hide_input_in_errors` on both settings classes | `config.py`, `lyvure.config` | A refused setting never echoes a secret into a log |
| Every credential typed `SecretStr`, unwrapped only where a request is authenticated | `config.py`, `lyvure.config`, the three clients | `repr()`/`str()` of the settings (or anything holding them) prints `**********`, never a secret |
| Every subscription item checked against a single configured plan, quantity ≥ 1 | `stripe_api.parse_subscription` | Unknown or mixed plans grant no paid access |
| Checkout offers cards only, with Managed Payments switched off per session | `StripeClient.create_checkout_session` | No delayed payment method can grant Pro before money arrives, and no account default can break or widen checkout |
| Stripe refusals logged by type, code and parameter name only, never Stripe's message | `stripe_api._error_summary` | Stripe's messages quote request values and a key's last four characters |
| Internal API: shared secret checked before routing, strict schemas, duplicate JSON keys refused; no listener can be built around a secret shorter than 32 characters | `lyvure.billing.internal_api` | It is the only way a plan changes |

### Stripe account settings this code relies on

- **Customer portal:** create a portal configuration that allows cancellation
  and payment-method updates and does **not** allow switching products or
  prices or changing the quantity, and set its `bpc_…` ID as
  `LYVURE_WEB_STRIPE_PORTAL_CONFIGURATION_ID`. Every portal session is then
  opened with it. When omitted, the account default applies. Verify that
  configuration before selling. Plan changes must go through Lyvure and
  cancellation should take effect at the period boundary.
- **Payment methods:** nothing to configure. Checkout sends
  `payment_method_types[]=card` itself, so a bank debit enabled in the
  dashboard is never offered: it would make a subscription `active` days
  before its first payment settles.
- **Managed Payments:** nothing to configure either, and the account default
  does not matter. Checkout sends `managed_payments[enabled]=false` beside the
  card-only list, so Lyvure stays merchant of record. The reason is
  operational, found against the real sandbox (V-01): on an account whose
  default is Managed Payments, Stripe refuses `payment_method_types`
  outright, so every checkout failed; and dropping the list instead would
  hand the choice of payment methods to Stripe, undoing the card-only rule
  above. Adopting Managed Payments (Stripe as merchant of record, handling
  VAT, at higher fees and with Link-branded receipts) is a tax and business
  decision that is still open; it would replace both parameters, and the
  set of methods it allows would need its own check for anything that
  confirms late.
- **Restricted key:** created from zero permissions with exactly Checkout
  Sessions (write), Subscriptions (write, including schedules), Prices
  (read), Invoices (read) and Customer portal
  (write) — `web/.env.example` gives the reason for each. Invoices (read) is
  the one that is easy to miss: every sync expands `latest_invoice`, and
  without it every webhook answers `503`. The backend probes for it once at
  startup and logs one `ERROR` if it is missing.
- **Revenue recovery:** enable failed-payment emails to customers (the payer's
  half of the grace-period communication; `/lyvure-plan` and this dashboard are
  the admins' half) and choose what happens after the last retry. Stripe
  offers three final actions: **cancel the subscription** (the sandbox
  default, after Smart Retries' 8 retries within 2 weeks), **mark it unpaid**,
  or **leave it past-due**. The entitlement rules are correct under all three
  — canceled and unpaid grant nothing, and under past-due the payment grace
  stays anchored at the oldest unpaid period across rollovers and write-offs
  — and the recommended production setting is **cancel the subscription**,
  so a lapsed customer stops being invoiced (DEPLOYMENT.md).
- **Webhook endpoint:** the event list in `web/.env.example`, pointed at
  `/api/stripe/webhook`. A reverse proxy in front must forward that path with
  the body byte-for-byte unchanged, or every signature fails.
- **Tax:** not configured by this code. Before charging real customers in the
  US or EU, set up Stripe Tax and a tax registration; enabling `automatic_tax`
  without a registration silently collects nothing.

### Known limits of Phase 4c

- **A payer who loses Manage Server** needs an independent way to manage
  payment, for example through Stripe's customer emails or support. The
  dashboard requires both the role and ownership for a portal visit.
- **`BILLING_MODE` defaults to `disabled`** in the bot. Turning it on is the
  operator's step (see DEPLOYMENT.md), as is switching to live Stripe keys.
- **"Upgrade to Pro" is offered only where it changes something**: a guild
  whose plan is decided by subscription and that has none granting yet. With
  `BILLING_MODE=disabled`, or on a complimentary guild, the button is not shown,
  and the checkout route refuses a hand-made request for such a guild with
  `409 nothing_to_buy` before Stripe is contacted. Nobody can subscribe ahead
  of enforcement: switch enforcement on (with the operator's own guilds
  complimentary) before the first checkout. The route asks the bot on every
  request; when the bot cannot answer it refuses with `503`, never assuming
  enforcement. A Checkout Session handed out under enforcement and paid only
  after enforcement was switched off still completes: Stripe's hosted page is
  not this service's to withdraw.

## Three plans in Stripe and the web (Stufe 6b)

Stufe 6b sells the plans of Stufe 6a: Pro and Pro Plus, each monthly or
yearly, in Stripe test mode. A server without paid, trial or
complimentary access has Free when billing is enforced. DEPLOYMENT.md, "Stripe test setup (Stufe 6b)", has the
operator's steps and the click-test matrix.

### The browser never names a price

The checkout body is `{"guild_id", "plan", "interval"}`
with `plan` in `pro`/`pro_plus` and `interval` in `month`/`year`; the Phase
4c body `{"guild_id"}` alone still buys Pro monthly. Anything else, a price
ID included, is refused before Stripe is called. The backend maps plan and
interval to a configured price (`LYVURE_WEB_STRIPE_PRICES`, or the founder
price while `LYVURE_WEB_FOUNDER_UNTIL` lies ahead), reads the amounts from
Stripe (`lyvure_web.price_book`, checked at startup and cached), and shows
them on the plan page; no amount is stored in this repository. Pro Plus is
sold only while the bot says three plans are on (`PLAN_TIERS_ENABLED`).

### Who writes what

The plan comes from the server, never from the browser: a webhook or the
reconciliation re-fetches the subscription, decides its plan from the prices
every item is on (`SubscriptionSnapshot.plan`; a mix, an unknown price or a
quantity of 0 is no plan) and sends the snapshot to the bot, which is still
the only writer of its database (`guild_subscriptions.plan_tier`). A Pro
snapshot omits `plan`. A past-due snapshot can include
`oldest_open_period_start`. `latest_is_plan_change` separates a proration
from the invoice for the underlying period. Only matching period and
subscription records can supply prior payment evidence.

### Plan changes

`POST /api/billing/plan/upgrade`, `/plan/downgrade` and
`/plan/downgrade/cancel`, each with the body `{"guild_id"}` only. Each
request checks, in this order: the cross-site header (`X-Lyvure-Request`), the
session, a per-user and a per-server rate limit, a fresh Manage Server or
Administrator check with Discord, Lyvure in the server, then the bot's own
permission check (`/internal/v1/guilds/billing/authorize`), then Stripe's own
copy: only the payer named in the subscription's metadata may change it, and
only an active, paid, uncancelled single-item subscription of that server.
An upgrade is immediate and prorated, charged at once; a declined card
leaves the plan unchanged (`402 upgrade_payment_failed`). A confirmed paid
upgrade syncs immediately. `202 upgrade_sync_pending` means wait for sync,
without another payment. The offer uses the current subscription’s interval
and the regular target price, even during a founder window.

A downgrade requires a matching Pro phase at the paid period boundary.
If the schedule was created but the switch was not confirmed, read the
plan again. The payer can retry or choose “Keep Pro Plus” to discard the
unfinished request. A release must be confirmed. Other schedules are
left alone. No Stripe error text reaches the browser.

**Changing the interval is not part of Stufe 6b.** A payer who wants yearly
instead of monthly cancels in the portal and buys again after the period
ends. The legal wording of cancellation (withdrawal button, confirmation
texts) is Stufe 7.

### One hosted checkout per server

Before requesting a session, the backend asks the bot to reserve the server
through `POST /internal/v1/guilds/billing/checkout`. The bot takes an immediate
write transaction. The same payer and offer reuse the same Stripe operation
and deadline, even after a web restart. Another attempt receives
`409 checkout_in_progress` with the remaining minutes. The legacy
`confirm_concurrent` field cannot change this result. The lease ends on
activation or at the hosted expiry. A timeout does not extend it.

### Operational limits

- A payment reported after expiry or an outside purchase can overlap.
  Investigate the operator alarm in DEPLOYMENT.md.
- An upgrade gives up the founder price. Both the offer and the
  confirmation warn before purchase.
- With two subscriptions in force for one server, every plan change is
  refused until one is cancelled.
- Refunds are manual, in the Stripe Dashboard.

## Setting a server up from the web (Stufe 4)

`/setup` lists servers the caller can manage. On `/setup?guild=<id>` the
admin reviews extraction, digest, onboarding, proactive answers and server
language. `INTERNAL_SETUP_API_ENABLED` is off by default.

The header language changes the current page session only. It never writes
to browser storage or changes the server language. An unsupported browser
tag falls back to `en-US`. A manager can preview a saved digest in its
delivery language. This requires both setup and knowledge reads. A draft
edit hides the preview until the saved settings are shown again.

### Who writes what

The bot is the only database writer. The backend calls `overview`, `state`
and `apply` under `/internal/v1/guilds/setup/`. The browser requests
`GET /api/setup/guilds?summary=true` to include up to twelve badges. Detail
and save include `health`, with the same causes as `/lyvure-health`. A missing
assessment cannot establish readiness. The server language is optional.
Omitting it preserves the setting. Explicit `null` follows Discord.

### Two permission checks

1. The web service checks the session and requests current Discord guild
   permissions for setup reads and changes. Simultaneous reads can share
   the same outstanding request. A failed refresh refuses the operation.
2. The bot checks the actor and server. An overview can use its current
   Discord member cache or a bounded lookup. Opening or saving an individual
   setup requires a fresh member lookup. The backend never writes directly.

### Writes

- **Same-site only** (`lyvure_web.cross_site`): JSON content type, an
  `X-Lyvure-Request: setup` header a form cannot send, an `Origin` equal to the
  frontend's, and `Sec-Fetch-Site` same-origin where the browser sends it.
- **Limits** (`lyvure_web.setup_limits`) on top of the per-address limits, with
  bounded memory: changes per signed-in user (taken before Discord is asked)
  and per server (taken only once the caller is known to manage it, so nobody
  else can spend it); reads per signed-in user, since each read is a member
  lookup by the bot.
- **Strict bodies and answers**: the request is validated before any Discord
  or bot call; the bot's answer is validated field by field, names are
  cleaned of control and direction characters and cut to 100, unknown fields
  are dropped, codes come from closed sets. The browser gets only what the
  page shows.
- **Concurrent editors.** The bot compares the reviewed revision with
  the stored state in the same transaction that writes accepted changes.
  On `setup_stale`, the dashboard reloads and reapplies the draft for
  another review. The Discord wizard asks the admin to reopen.
- **Plan and channel checks.** Selected features use the same capability
  and capture limits as Discord. A plan refusal makes no change. Unusable
  channels are listed as skipped. All accepted edits and the language
  commit together or roll back together.

### Errors the page shows

`setup_disabled` (switch off), `setup_unsupported` (a bot without the routes),
`setup_unavailable` (bot unreachable, timed out, not ready, or its permission
check failed), `setup_busy`, `setup_stale`, `pro_required`, `capture_channel_limit`,
`guild_not_manageable`, `lyvure_not_in_guild`, `rate_limited`. Each is a
translated sentence in all nine locales.

### Known limits

- The bot cannot tell "unknown server" from "Lyvure is not in that server"; both
  are `lyvure_not_in_guild`.
- The overview uses one batch for up to twelve servers. Open a server to see its complete health check.
- There is no invite link until `BOT_INVITE_URL` in `frontend/lib/site.ts` is
  set; only an https link on discord.com is used.

## A server's knowledge, review inbox and data (Stufe 5)

Inside one server the sections are Setup, Knowledge, Review, Data and Plan
(`/setup?guild=<id>&section=knowledge|review|data|plan`).

- **Knowledge** (read only): the server's facts, newest first, filtered by
  current / replaced / all, searchable (a literal substring, at most 100
  characters), 25 at a time. Each fact shows its status mark, sentence,
  number, kind, dates and an "Open in Discord" link to its source message.
  Opening a fact reads its replacement history (bounded each way) and its
  linked facts.
- **Review**: the number of open candidates and one candidate at a time,
  compared side by side with the most similar fact and the model's stated
  reason, if extraction judged one. Confirm and discard are the same
  decisions as `/lyvure-pending`: confirming creates a new fact
  (`lyvure.facts_service.confirm_fact`) and changes no existing one; discarding
  creates nothing. A candidate judged to contradict an existing fact needs a
  second explicit step on the page, and the bot refuses its confirmation
  without `acknowledge_contradiction: true` -- stricter than the Discord
  command, which shows a hint but confirms on one click.
- **Data** (overview only): counts of facts, links and candidates, how many
  channels Lyvure learns and answers in, what a fact is made of, the Discord
  commands for deleting and exporting (each marked available only when its
  bot switch is on), what happens when Lyvure leaves the server, and the
  retention periods -- all read from the bot's configuration. The web deletes
  and exports nothing.

### Who writes what

The bot is the only writer. Seven routes of its internal API
(`lyvure.knowledge_api`) serve these areas through POST requests to
`/internal/v1/guilds/knowledge/{facts,fact,data,digest-preview}` (reads) and
`/internal/v1/guilds/review/{candidates,confirm,discard}`. Each names the
acting user, and the bot checks that user's membership and Manage Server /
Administrator permission itself, freshly, with the same function as the setup
routes (`lyvure.internal_access.authorize_manager`). The bot answers with no
member ID, no original message text and nothing of another server: a fact or
candidate of another server is "not found" / "already decided", the same as
one that does not exist.

### Two switches, both off

- `INTERNAL_KNOWLEDGE_API_ENABLED` (bot, default `false`): the read routes,
  including the candidate list. Off: `knowledge_disabled`, and every area
  shows a calm "not switched on yet" notice.
- `INTERNAL_REVIEW_API_ENABLED` (bot, default `false`): confirm and discard.
  Effective only together with the read switch. Off: `review_disabled`; the
  inbox can be read but not decided.

docs/ROLLOUT.md, "Web knowledge and review (Stufe 5)", has the order.

### Requests

- **Reads** (`GET /api/knowledge/guilds/{id}/facts|facts/{fact_id}|candidates|data`):
  session, Discord's answer that the user manages the server and Lyvure is in
  it (the short-lived cache is allowed), then the per-user read limit
  (`LYVURE_WEB_RATE_LIMIT_KNOWLEDGE_READ_*`). The list views accept `status`,
  `q` or `cursor` where applicable, each at most once. A cursor is a
  positive integer below 2^53.
- **Digest preview** (`GET /api/knowledge/guilds/{id}/digest-preview`)
  uses the same read checks and accepts no query arguments. The bot chooses
  the saved target, current window and format. The web renders the summary
  blocks without advancing delivery state.
- **Decisions** (`POST .../candidates/{pid}/confirm|discard`): the same
  same-site checks as setup changes (JSON, `X-Lyvure-Request: setup`, exact
  `Origin`, `Sec-Fetch-Site`), a body of at most 1 KiB (`{}` for a discard,
  `{"acknowledge_contradiction": <bool>}` for a confirmation, nothing else),
  the per-user limit (`LYVURE_WEB_RATE_LIMIT_REVIEW_USER_*`) before Discord is
  asked, a permission answer at most
  `LYVURE_WEB_SETUP_WRITE_PERMISSION_MAX_AGE_SECONDS` old, then the per-server
  limit (`LYVURE_WEB_RATE_LIMIT_REVIEW_GUILD_*`) once the caller is known to
  manage the server. The bot decides under its per-server lock; a candidate
  decided by someone else first is `candidate_resolved`, and nothing is
  written twice.
- **Answers** are validated field by field (`lyvure_web.bot_knowledge`): texts
  lose control and direction characters and are cut to their bounds, a source
  link survives only as `https://discord.com/channels/<this server>/<id>/<id>`
  and is otherwise dropped, lists and counts are bounded, and every response
  carries `Cache-Control: no-store`.

### Errors the pages show

`knowledge_disabled`, `review_disabled`, `knowledge_unsupported` (a bot
without the routes), `knowledge_unavailable` (unreachable, timed out, not
ready, a failed permission check or a malformed answer), `knowledge_busy`,
`fact_not_found`, `candidate_resolved`, `contradiction_unconfirmed`,
`guild_not_manageable`, `lyvure_not_in_guild`, `rate_limited` -- each a
translated sentence in all nine locales.

### Known limits

- The candidate list is a read (read switch), so with only the read switch on
  an admin sees the inbox and learns that deciding is off when trying.
- Search is a substring match over the stored sentence, not `/lyvure-ask`'s
  word matching.
- A fact's history is cut after 20 steps each way, its links after 50.

### Stufe 6d: reading and deciding faster, nothing new sent

- **History as a chain**: each step of a fact's history says its place
  ("Version 2 of 3") and which fact it replaced on which day; the day is the
  one the bot sent as `superseded_at` and is left out when there is none.
- **Review by keyboard**: with focus inside the candidate, C confirms, D
  discards, S skips, Escape leaves a contradiction's second step. They call
  exactly the button handlers: the same request, the same once-only guard,
  and a contradiction still needs its second, explicit step. Skipping only
  reorders the candidates already on the page; it sends nothing and stores
  nothing. After a decision, focus moves to the next candidate's heading.
- **Landing page example**: a `/lyvure-ask` example on an invented server,
  built from translation keys only; it fetches nothing.

### Stufe 6e: a new look, nothing new sent

The redesign (docs/DESIGN.md, "Stufe 6e, Web") changes no backend route, no
request body and no permission. What the pages do with data they already had:

- **Overview summary**: the counts above the server list (servers, with Pro
  features, on Free, billing to check) are computed in the browser from the
  dashboard list already fetched; nothing extra is asked.
- **Long lists**: from 9 servers a filter appears and the list shows 24 at a
  time with "Show more"; both work on the loaded list only.
- **Knowledge summary**: the knowledge area reads the data overview the data
  area already uses, once per visit, under the same switch and permission
  check; when it fails, the summary is simply not shown.
- **Sign-in panel**: states the scopes the login asks for (`identify`,
  `guilds`) as they are in `lyvure_web.discord_api.REQUIRED_SCOPES`.
