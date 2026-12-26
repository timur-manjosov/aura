# Lyvure

**A Discord bot that knows your server.**

Lyvure keeps a small, distilled model of what is true on a Discord server right
now, and what used to be true and no longer is. It answers questions from that
model with links to the messages each answer rests on. It is not an archive of
every message, and it has no moderation authority: it never kicks, bans,
deletes messages or manages roles.

## What it does

One mechanism with four triggers, all reading the same knowledge model of
facts (one distilled sentence with a link to its source message), timestamps,
status (active, or superseded by a successor) and links between related facts:

1. **Direct query.** A member asks `/lyvure-ask`; Lyvure answers from the current
   facts and cites its sources.
2. **Proactive relief.** In channels a moderator enabled, Lyvure answers a
   repeated question unprompted when it is confident, after giving humans a few
   seconds to answer first.
3. **Onboarding.** A new member gets a summary of the current facts instead of
   a static welcome message.
4. **Periodic digest.** A post of what changed since the last one.

Facts come from moderators ("Add as Lyvure Fact") and from automatic extraction
of channel messages, which only proposes candidates for a moderator to
confirm.

Highlights (full list with modules, tests and switches in
[docs/FEATURES.md](docs/FEATURES.md)):

- Hybrid retrieval for `/lyvure-ask`: meaning and the question's own words
- A second model checks every answer against the facts it cites
- Supersession and links maintained by moderators, with proposals from a model
- Backfill of a channel's existing history
- Durable daily caps on every paid model call, plus a cross-guild budget
- Free, Pro and Pro Plus plans with Stripe billing through a separate web service
- Guided setup with `/lyvure-setup`, a welcome message with a setup button when
  Lyvure joins a server, `/lyvure-help` and a private `/lyvure-health` check
- Nine languages (en-US, es-ES, pt-BR, de, fr, tr, pl, ja, ko)
- Data obligations: deletion on request, export, retention, encryption at rest
  (all switched off by default)

## Slash commands

“Manage Server” is the Discord permission. The table shows access with
`PLAN_TIERS_ENABLED=true` and `BILLING_MODE=enforced`. Pro Plus raises
limits. A fresh eligible server starts with a 14-day Pro trial.

With tiering off, legacy Free covers manual knowledge and direct questions.
Learning, imports and onboarding then require Pro. Billing is disabled by
default, which grants Pro access. See the [limits](docs/CONFIGURATION.md)
for both modes.

| Command | Purpose | Permission | Plan |
|---|---|---|---|
| `/lyvure-ask question` | Ask about this server, with sources and a private fact list at the limit | everyone (30 s cooldown) | Free |
| `/lyvure-help [welcome_dm]` | List commands or request one private copy of a recent welcome | everyone | Free |
| `/lyvure-facts [query]` | List active facts, or the ones closest to a text | Manage Server | Free |
| "Add as Lyvure Fact" (message menu) | Turn a message into a fact | Manage Server | Free |
| `/lyvure-supersede old_fact_id new_fact_id` | Retire a fact in favour of another | Manage Server | Free |
| `/lyvure-link`, `/lyvure-unlink` | Mark or unmark two facts as related | Manage Server | Free |
| `/lyvure-pending` | Review candidate facts and care suggestions | Manage Server | Free |
| `/lyvure-setup` | Review channels, digest, onboarding, proactive answers and server language before saving | Manage Server | Free, subject to feature limits |
| `/lyvure-health` | See readiness, channel issues and next steps for this server | Manage Server | Free |
| `/lyvure-config channel [proactive] [extraction]` | Per-channel switches | Manage Server | Free learning in two channels, Pro for proactive answers |
| `/lyvure-digest [channel] [interval] [enabled] [preview]` | Configure the digest or use `preview:true` alone to see the saved summary privately | Manage Server | Pro to leave on |
| `/lyvure-onboarding [channel] [enabled]` | Configure onboarding | Manage Server | Free |
| `/lyvure-backfill start / status / pause / cancel` | Read a channel’s history for facts | Manage Server | Free starter import, monthly on paid tiers |
| `/lyvure-plan [notices]` | Plan, usage, reset dates and optional private admin notices | Manage Server | Free |
| `/lyvure-debug-signals [limit]` | Proactive relief's decision trail | Manage Server | Free |
| `/lyvure-privacy` | What Lyvure stores, and deleting one's own data | everyone | Free (only with `PRIVACY_INFO_ENABLED`) |
| `/lyvure-forget fact_id` | Delete one fact for good | Manage Server | Free (only with `DATA_DELETION_ENABLED`) |
| `/lyvure-delete-server-data` | Delete everything for this server | Manage Server | Free (only with `DATA_DELETION_ENABLED`) |
| `/lyvure-export` | Export the facts as CSV and Markdown | Manage Server | Free (only with `DATA_EXPORT_ENABLED`) |
| `/lyvure-operator-budget` | Today's estimated spend across servers | operator | — |
| `/lyvure-operator-preview [style]` | Sample answer cards, no model call | operator | — |
| `/lyvure-operator-privacy forget-member / forget-server / lookup-authors / status` | Deletions that arrived by contact | operator | — (only with `DATA_DELETION_ENABLED`) |
| `/ping` | Liveness check | everyone | Free |

"Operator" is the one Discord user named in `OPERATOR_DISCORD_USER_ID`.

## How it works

```mermaid
flowchart LR
    MSG[Channel messages] -->|extraction, backfill| CAND[Candidates]
    CAND -->|moderator confirms| KM[(Knowledge model:<br/>facts, status, links)]
    MOD[Moderator commands] --> KM
    KM --> ASK["/lyvure-ask"]
    KM --> PRO[Proactive relief]
    KM --> ONB[Onboarding]
    KM --> DIG[Digest]
    ASK --> LLM[Synthesis + check]
    PRO --> LLM
    LLM --> OUT[Answer with source links]
    ONB --> OUT2[Summary, no model call]
    DIG --> OUT2
```

Facts are embedded locally with fastembed. A question is matched against a
server's active facts, the matching facts and their linked facts go to one
model call through litellm, and a second model checks the answer against the
facts it cites before Lyvure sends it. Onboarding and the digest render stored
facts and call no model. More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

- **Bot:** Python 3.12+, discord.py, aiosqlite (SQLite, optionally SQLCipher
  through sqlcipher3), pydantic and pydantic-settings, fastembed and numpy,
  litellm (OpenRouter), aiohttp for the internal billing API
- **Web backend:** FastAPI, uvicorn, httpx, stripe (webhook verification only)
- **Web frontend:** Next.js 16, React 19, TypeScript
- **Quality:** pytest, pytest-asyncio, ruff, mypy

## Quick start

### Local

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements-dev.txt
```

```bash
cp .env.example .env
```

Set `DISCORD_TOKEN` in `.env`. In the Discord Developer Portal, enable the
**Message Content** and **Server Members** intents first: Lyvure requests both,
and Discord refuses the whole connection if either is off. For the answering
features, set `LLM_API_KEY` as well. Then start the bot:

```bash
PYTHONPATH=src .venv/bin/python -m lyvure.main
```

The first start downloads the embedding model.

### Docker

```bash
docker compose up --build
```

The database lives in `./data`, bind-mounted into the container. The web
interface is a separate compose project: see [web/README.md](web/README.md).
The production setup is in [DEPLOYMENT.md](DEPLOYMENT.md).

## Configuration

Every setting is an environment variable read from `.env`;
[.env.example](.env.example) lists them all with explanations.
[docs/CONFIGURATION.md](docs/CONFIGURATION.md) is the reference: type, default,
bounds and effect of every variable, and which switches ship dark.
[docs/ROLLOUT.md](docs/ROLLOUT.md) is the operator's guide to switching the
dark features on: the order, the preview, the checks and the rollback.

## Testing and quality checks

```bash
.venv/bin/pytest
```

```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy
```

```bash
cd web/frontend && npm ci && npm run typecheck && npm run build
```

`pytest` runs the bot's and the web backend's tests together (`pytest.ini`).
They need no Discord connection, no LLM key and no Stripe account; the first
run downloads the embedding model from Hugging Face. For a populated local
cache, use `HF_HUB_OFFLINE=1` and `FASTEMBED_CACHE_PATH`. The bot image
already contains its own cache.

`python scripts/billing_acceptance.py` and `python scripts/setup_acceptance.py`
replay synthetic journeys with local service doubles. See the
[roadmap](docs/ROADMAP.md) for the next checks.

## Project layout

```text
src/lyvure/           the bot
  commands/         slash commands, one module per command
  db/               schema, repository, daily-cap ledgers, deletion, encryption
  extraction/       automatic fact extraction and the supersession judge
  backfill/         reading a channel's history
  proactive/        proactive relief
  onboarding/       onboarding
  digest/           periodic digest
  retrieval/        /lyvure-ask's word matching
  billing/          plans, entitlement, internal billing API
  privacy/          deletion ledger, purge job, export, notices
  i18n/locales/     the nine locale files
tests/              the bot's tests
web/backend/        FastAPI backend (lyvure_web) and its tests
web/frontend/       Next.js frontend
web/deploy/         the Caddy site block
scripts/            evaluation, calibration and verification harnesses
docs/               features, architecture, configuration, status
```

## Privacy and security

Lyvure stores distilled facts with a link to their source message, not copies of
messages. Model calls receive only the facts retrieved from the server's own
database. Logs hold no message content and no member IDs. Deletion on request,
export, retention and encryption at rest are implemented and switched off by
default ([DEPLOYMENT.md](DEPLOYMENT.md), "Data obligations (P7a)"). Please
report security issues privately to the maintainer rather than in a public
issue.

## Status

See [docs/STATUS.md](docs/STATUS.md) for what is active, what ships dark, what
is open, and the history of the project.

## License

The source code in this repository is licensed under the
[GNU Affero General Public License v3.0](LICENSE) (`AGPL-3.0-only`). You may
use, modify and self-host it; if you offer a modified version to others over
a network, you must make your modified source available under the same
licence.

The name "Lyvure", the Lyvure logo and the images in `assets/` and
`web/frontend/public/` are not covered by that licence; all rights reserved.
