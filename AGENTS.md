# Working on Lyvure

Read [the quality standard](docs/QUALITY_STANDARD.md) before changing any flow.
Check the code, migrations, tests and current Git history against the docs.
Treat old reports, example settings and deployment claims as hypotheses.

## Product contract

- Ask which of **direct query, proactive relief, onboarding, digest** uses
  which **fact, timestamp, status, link**. Capture, review and care maintain
  that model. Reject unrelated functionality, chat archives and moderation
  powers. Lyvure cannot kick, ban, assign roles or delete members' messages.
- No bullshit. Give a clear answer promptly when current server evidence
  supports it. Cite the sources. Never guess, embellish or present retired
  facts as current. On a gap, tell the asker what is missing and stay silent
  in ordinary chat. On an actual conflict, show both sources to the asker.
  Keep unsolicited replies silent on conflicts or ambiguity. A human answer
  takes priority. Never treat model confidence as proof.
- Protect usefulness as well as precision. Measure correctly delivered help
  per opportunity and cost per correct delivery. Reject regressions in truth
  even if averages improve. Zero observed mistakes has sampling uncertainty.
- Give Free the same quality within the plan's quantities and features. Show
  limits honestly and keep the free fallback. Pro Plus increases quantities
  only. Respect the paying member as well as the server administrator.

## Engineering contract

1. State the invariant and the point at which each change takes effect.
   Validate and mutate related rows in one transaction. Account for concurrent
   requests, cancellation, rollback, replay, restarts and UTC day boundaries.
   Reserve scarce capacity before use. Bound and account for every retry.
   Keep external calls outside database locks. Revalidate evidence immediately
   before handing an answer to Discord.
2. Keep the bot the sole writer of its SQLite database. Route web mutations
   through the bot's internal APIs with permission checks on both sides.
   Use `lyvure.facts_service` and the existing `lyvure.db` transactions for knowledge,
   `lyvure.billing.plan_gate` and `lyvure.plans` for entitlements and limits, and
   `lyvure.db.deletion` for erasure. Include derived data, caches and restore
   paths. Care suggests changes. A moderator decides.
3. State time, space and I/O costs for hot paths. Batch reads, bound work and
   caches, invalidate on every relevant change. Use async I/O and move CPU
   work off the event loop. Measure cold and warm behaviour with the same
   workload. Keep server state isolated.
4. Type public and internal interfaces and constants. Use small functions,
   NumPy-style docstrings and brief notes on invariants, limits and rationale.
   Keep member text in all nine locales. Update commands, web, diagnostics,
   quotas, deletion and docs together when a contract changes.
5. Reproduce the failure first. Use real local storage, synthetic data and
   fake external services. Control order with events, barriers or fake clocks.
   Exercise races in both orders, duplicate actions, malformed, empty, long
   and multilingual input, timeouts, truncated results and injected failures.
   Check the resulting state and content-free diagnostics.
6. Compare the same cases before and after. Separate tuning from held-out
   evaluation. Report denominators, paired wins/losses, 95% Wilson intervals,
   an exact paired test where appropriate, latency and metered costs including
   retries, reasoning and refusals. Repeat stochastic runs. State what remains
   uncertain. Never count silence alone as success.

## Checks

Use the repository environment and the Python 3.12 floor in `pyproject.toml`.
Point `FASTEMBED_CACHE_PATH` at a populated local cache and set
`HF_HUB_OFFLINE=1` for offline verification. Leave `LYVURE_RUN_REAL_LLM` unset.
Run the relevant acceptance scripts with synthetic fixtures and the full checks.

```sh
ruff check
ruff format --check
mypy
pytest -q
(cd web/frontend && node_modules/.bin/tsc --noEmit --incremental false)
```

## Public repository and review

- Keep secrets, environment values, private business figures, real member
  data, raw evaluations, ledgers and private reports out of Git, logs and PRs.
  Use an external private ledger with a hard cap for explicitly authorized
  paid measurements. Use synthetic inputs only.
- Class A robustness improvements ship with neutral wording and regression
  tests. Report Class B findings with concrete abuse potential privately to
  the operator only. Keep details out of issues, tests, commits and PRs.
- The operator controls model selection, live settings, prices, cost limits,
  rollouts and deployment. Propose measured changes for review. Never act on
  production, push to main or merge your own PR.
- One branch and one reviewable PR per assigned work package. For an explicitly
  bundled assignment use one PR with atomic, verified commits. Write code,
  docs, commits and PRs in English. Report results and limits in German.

## Where to look

[Roadmap](docs/ROADMAP.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Features](docs/FEATURES.md) · [Configuration](docs/CONFIGURATION.md) ·
[Security](docs/SECURITY.md) · [Rollout](docs/ROLLOUT.md) ·
[Deployment](DEPLOYMENT.md) · [Detailed conventions](CLAUDE.md)
