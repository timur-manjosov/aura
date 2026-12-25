# Security

How Lyvure is meant to resist misuse, where it deliberately stops, and how to
report a problem. This is the overview; the reasoning behind each decision
lives next to the code and in [CLAUDE.md](../CLAUDE.md).

## Reporting a vulnerability

Please report it **privately through GitHub Security Advisories**: on the
repository page, open the "Security" tab and choose "Report a vulnerability".
Do not open a public issue, pull request or discussion for it.

Include what you found, how to reproduce it, and what an attacker gains. Test
only against your own installation. Never test against the public site, other
people's servers or real Discord or Stripe accounts.

In scope: the bot, its internal API (billing and setup routes), the web
backend and frontend in this repository, and the deployment files under
`web/deploy` and the compose files. Out of scope: Discord, Stripe and the
model providers themselves, and denial of service by volume.

## What runs, and who can reach it

| Part | Reachable from | Holds |
|---|---|---|
| The bot (`src/lyvure`) | Discord's gateway only; no public port | The knowledge-model database, the model and Discord keys |
| The bot's internal billing API | Containers on the internal `lyvure-billing` Docker network (the web backend), and the host itself; no published port | Nothing beyond the bot's database; access needs the shared secret |
| The web backend (`web/backend`) | The frontend container and the `lyvure-billing` network; no published port | Sessions in memory, the bot token, the Stripe key, the internal API secret |
| The web frontend (`web/frontend`) | The host's reverse proxy (Caddy) | No secrets |

## The model in brief

**The bot is advisory.** It has no moderation authority: it never kicks,
bans, deletes messages or manages roles, so a compromised answer cannot turn
into a moderation action. Its logs hold no message content and no member IDs.
The bot and web backend also replace long numeric identifiers at the output
boundary with local correlation tags. The tags change when the process restarts.
Treat logs as restricted operational records even with these controls.
Encryption is **optional and at rest only**: with `DATABASE_ENCRYPTION_KEY`
set, the database and the deletion ledger are SQLCipher files. That protects
the files and their copies. It does not protect against someone logged in on
the server, where the key also lives.

**Erasure and recovery (6o).** Member actions operate on attributed sources.
Unlink keeps the fact text. A pause here covers future automatic processing
on this server. It leaves reviewed knowledge, existing candidates and direct
questions available. A server purge preserves the billing records, trial
and starter-import safeguards and the separate recovery journal.

Protect the latest journal independently. Its identifiers and timestamps
remain personal data. The ordered checksums and main checkpoint detect
missing, reordered, changed or mismatched records. SQLCipher provides keyed
page authentication when enabled. Checksums alone cannot authenticate a
plaintext file. A consistent rollback of both files requires an independent
record of the latest accepted history to detect.

The application can withdraw its own live references. It cannot revoke
delivered Discord messages, exports or requests already sent to a provider.
A moderator's fact can itself contain personal text. Backups have their own
retention. WAL truncation and SQLite secure deletion do not promise physical
overwriting of SSD blocks, process memory, swap or filesystem snapshots.

**Setup permissions.** Each step checks the invoking member, server, current
Manage Server permission and wizard lifetime.

- It writes nothing before Apply, and only through the same functions the
  existing settings commands use. Apply runs at most once.
- The plan is checked again at Apply, for all changes at once: on a plan that
  does not allow switching on, nothing is switched on.
- A channel Lyvure cannot read, or post in where it must post, is skipped with
  the missing permission named, never switched on silently. A channel ID from
  outside the server, a thread or a voice channel is never switched on.
- Its replies are private and mention nobody. Channel and server names never
  appear in its texts; channels are shown as Discord mentions.
- The welcome button answers only on Lyvure's own message in that server, and is
  refused in DMs.
- Opening is bounded per server and across servers, and every in-process
  record (the assistant's state, the welcomed servers, the opening cooldown)
  has a size ceiling or an expiry.

**Knowledge care proposes; a moderator decides** (Stufe 6h). The scan never
changes a fact. Every button on a suggestion checks again, on every press,
that it is the member who opened the review, in the same server, still with
Manage Server; the decision is one transaction that refuses when either fact
changed since the suggestion was made, and Undo puts back exactly what the
decision retired. Fact texts and the judge's reason are shown through
`lyvure.display_safety`, so a fact cannot ping, link or format. The fact-number
autocomplete of the moderator commands answers only a member with Manage
Server (Discord runs autocomplete without the command's own checks), and
matching runs in a worker thread with bounded work per keystroke. An
instruction written into a fact reaches the judge only as quoted data, and
at worst produces a suggestion a moderator can decline.

**`/lyvure-ask` has a hard deadline** on its answer call
(`ASK_REQUEST_TIMEOUT_SECONDS`), so a hanging model call cannot hold the
member's request open.

**The web interface has one origin.** The frontend proxies `/api/*` to the
backend, so the browser sees one site:

- The session cookie is `HttpOnly` and `SameSite=Lax`.
- The browser never receives a Discord token.
- There is no CORS configuration, so there is none to get wrong.

**Every request is checked on its own.**

- *Login state.* The OAuth `state` is single-use and bound to the browser by a
  cookie.
- *Guild access.* Which servers a user may act for is asked of Discord again,
  not remembered from an earlier page.
- *Cross-site requests.* A state-changing request must be JSON and must come
  from this origin (`Origin` / `Sec-Fetch-Site`).
- *Webhooks.* A Stripe event counts only with a valid signature inside the
  tolerance window. Each event is applied once.

**Everything is bounded.**

- *Request bodies.* Each route has a size ceiling, enforced again by Caddy.
- *Rate limits.* They apply per client, with the client address taken from
  the trusted proxy only.
- *In-memory stores.* Sessions, pending logins, caches and the rate limiter
  each have a size ceiling and an expiry.
- *Outbound calls.* They go to configured hosts only, with per-operation
  timeouts, one deadline for the whole response, and a ceiling on its size.
  An upstream that is down, slow or answers nonsense makes the request fail
  closed with a JSON error.

**The frontend trusts nothing it is sent.**

- Every answer from the backend is checked against its expected shape before
  use. A malformed answer is treated like an outage.
- A billing redirect is followed only to Stripe's hosted pages.
- Text is rendered as text, never as HTML.
- A Content-Security-Policy limits scripts, connections and images to the
  site itself, plus Discord's image CDN for server icons.
- Rendering failures show a translated error page, never the error itself.

## Deliberate limits

These are known and accepted for the current deployment of one server. Each
is documented with its reasoning in CLAUDE.md or `web/README.md`.

- **The web container holds the bot token.** Discord has no narrower
  credential for "which servers is the bot in". Whoever controls that
  container can use the token against Discord directly.
- **Whoever holds `INTERNAL_API_SECRET` decides plans,** and, once web setup
  is switched on, can change a server's four setup settings in the name of any
  of its real admins (Discord IDs are public). The bot trusts the web
  backend's billing snapshots and holds no Stripe credential to re-check them;
  for setup it does check that the named user is an admin of that server, but
  it cannot check that the admin is the one asking.
- **Sessions live in memory.** A restart signs everyone out. At their size
  ceiling the stores drop their oldest entries, so a flood can end a session
  or a pending login; the user signs in again and nothing is bypassed.
- **The Content-Security-Policy allows inline scripts.** This is a Next.js
  requirement for its hydration bootstrap. The policy still pins every origin.
- **Two admins paying for one server within minutes** can both be charged.
  This is detected and shown, not prevented.
- **Page and static-file requests are not rate-limited.** The API is.
- **Caddy's admin API** on `localhost:2019` lets any local user on the host
  reconfigure it.

## How this is checked

The backend's and the bot's test suites include the adversarial cases next to
the ordinary ones, for example:

- `web/backend/tests/test_adversarial_inputs.py`
- `web/backend/tests/test_audit_4c_webhook_and_csrf.py`
- `web/backend/tests/test_upstream_bounds.py`
- `web/backend/tests/test_frontend_api_client.py`
- `web/backend/tests/test_setup_routes.py`, `web/backend/tests/test_setup_units.py`,
  `web/backend/tests/test_frontend_setup.py`, `tests/test_setup_api.py`,
  `tests/test_setup_contract.py`
- `tests/test_setup_command.py`, `tests/test_setup_flow.py`, `tests/test_welcome.py`,
  `tests/test_ask_deadline.py`

What has not been security-tested yet is listed in
[STATUS.md](STATUS.md#not-yet-security-tested).
