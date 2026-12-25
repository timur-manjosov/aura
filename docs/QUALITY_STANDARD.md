# Quality standard

Every change to how Lyvure answers, extracts or stays silent is measured against
these seven rules before it is called done. They extend CLAUDE.md's
"No Grey Areas" principle from correctness to usefulness: a bot that is never
wrong because it never speaks has failed too.

## 1. Accept from the admin's chair

The question is not "do the tests pass" but "would a paying Pro admin, watching
their server for a day, see Lyvure do its job?" Every change to an answering or
extracting path is accepted with a repeatable script on invented data that
plays that admin's day, measured before and after:

- `scripts/game_night_acceptance.py` -- an invented game-night server in all
  nine locales (informal questions, partial knowledge, outdated facts,
  negatives, injections), sent through the shipped pipeline with Discord fakes.
- `scripts/proactive_funnel.py` -- invented multi-speaker traffic through the
  real listener, showing at which stage answerable questions are lost.
- `scripts/simulate_guild_day.py` -- a Pro and a Free server's first day, end
  to end, counting every paid function that silently did nothing.

## 2. No silent failure

Every silent path needs a content-free reason visible in diagnostics. For
proactive answers, keep the first retry cause (`first_failure_kind`), extra
attempt count (`answer_retried`, zero or one), terminal call failure
(`call_failure_kind`, `call_cut_off`) and decision (`delivery_stop` or
`synthesis_outcome`) separate. Check both `/lyvure-debug-signals` and the
diagnosis tool. A success that has no effect is a failure.

## 3. Nothing false, invented or outdated

More answers must come from fewer losses and better hits, never from a looser
bar on truth. Every answer rests only on the server's facts, every statement is
checked, and a known-outdated fact is never offered as current. Re-read all
cited sources together immediately before dispatch, including fallback sends.
Do not hold a database lock across a Discord call. The attack set
(`--cases attack`: injections, sarcasm, outdated and conflicting facts, banter)
must post no more wrong answers after a change than before.

## 4. Measure, don't guess

- Before and after on the same cases, with uncertainty
  (`scripts/bakeoff_stats.py`, Wilson intervals), several runs where the model
  is stochastic, and a dev/test split -- tune on dev, report test.
- Grids, not single guesses, for thresholds and limits. When two situations
  produce the same number, no threshold on it can separate them (CLAUDE.md).
- Real costs from the provider's counters (reasoning tokens included) through
  `scripts/llm_metering.py`, prices read at run time, a ledger with a ceiling.
- A model change is a proposal with ready `.env` lines and its evidence; the
  defaults in code and docs change only with the operator's approval.

## 5. Free tastes like Pro

Free gets the same quality, less of it: plans differ only in quantity and in the
Pro features named in the plan table. At a limit the member gets an honest note
and the free result (the fact list), never a degraded answer. Pro and Pro Plus
get full quality; Pro Plus differs from Pro only in bigger limits.

## 6. The surroundings are part of the function

A change is not done until its commands, web view, texts in all nine languages
(native-speaker review may follow; say so), diagnosis, docs, plan behaviour and
deletion paths are done too.

## 7. Attack, then ship one PR

Each change gets the adversarial pass CLAUDE.md requires: malformed, empty,
huge and multilingual input, injections, races and duplicate delivery, failing,
slow and truncated model replies, restarts mid-step, retries (bounded, counted,
no loop) and floods (caps and cooldowns hold). Hardening without an exploit
path ships in the PR with a test; a finding with real exploit potential is
reported privately, never in the PR. The work ends in one pull request that the
operator reviews and merges; nothing touches production directly.
