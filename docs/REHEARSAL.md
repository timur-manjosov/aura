# 6p rehearsal results

See the [local commands](ROLLOUT.md#repeat-locally). Measurements used a
Linux sandbox with a four-CPU quota, Python 3.13.5, SQLite 3.46.1 and
SQLCipher 4.22.0. The final workload runs used `5d52ec7`, one engine at a
time. Twenty synthetic guilds shared one bot writer. The service doubles used nine locales, all four plans
and simulated UTC dates. These are local observations, with no live
Discord or payment traffic. The model study below was separate.

## Where the queue forms

Each two-day SQLCipher run put 50,000 extra 384-dimensional facts in one
Pro Plus guild. Each handled 5,290 direct requests, 2,100 joins and
40 dashboard edits alongside capture, review, backfill, proactive help,
previews and two concurrent digest ticks per day. Each row below is one
run. Times are seconds. The p99 uses nearest rank, so for 40 waves or
four ticks it equals the maximum. A wave ends after the whole guild
finishes, including skipped arrivals.

| SQLCipher | Active time | Ask p99 | Wave p99 | Dashboard p99 | Preview p99 | Digest p99 | HTTP 503 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bounded care | 176.82 | 14.09 | 26.62 | 1.83 | 3.67 | 2.41 | 0 |
| Plus welcome reuse (kept) | 177.50 | 14.42 | 21.41 | 2.40 | 5.16 | 3.48 | 0 |
| Plus variant probe (discarded) | 185.72 | 15.21 | 23.56 | 3.37 | 5.60 | 2.58 | 0 |

Reusing the preflight saves one turn on the shared writer for each following
public arrival with a reusable selection. The ten-join regression case uses at most
22 turns, down from 32. The reservation still rechecks the channel, settings,
permissions, current facts, revision and UTC day. When those inputs
change, a stale selection cannot authorize a delivery. A separate
variant probe added work under contention. It improved the slowest
individual request while increasing total processing time.

The wave tail improved by 19.6% in this pair. Total service time changed
by less than 0.4%. Dashboard and digest tails varied upwards, so these
runs do not demonstrate a speedup for every workflow. In an earlier
counterbalanced comparison (two runs per version, order A/B/B/A), paging
large reads and sharing compact word indexes cut median elapsed time from
267.79 to 177.82 seconds and Ask p99 from 17.28 to 14.69 seconds.
The median dashboard maximum fell from 4.56 to 2.10 seconds and the
preview maximum from 7.57 to 4.41 seconds. Paging
also pushed whole waves from 22.22 to 28.09 seconds as the reader
rejoined the queue for each page. The new preflight targets that wait.

A separate two-day check with 50,000 facts **spread** across all twenty
guilds took 43.27 seconds on SQLite and 59.24 on SQLCipher. That profile
uses one question per guild per day. Bounding care before reading an
archive limits the number of simultaneous materializations to two per
connection, including workers finishing after a cancelled await.

## Saturation through month rollover

The final run covered January 15 through February 1 UTC on the simulated
clock. Each engine used the concentrated 50,000-row archive for all 360
guild-days. Each day, every guild attempted its current daily cap plus two
direct requests. The harness independently reconciled the combined
direct and proactive allowance for each guild after each day.

- Both engines saw 47,210 direct requests. There were 24,424 direct AI
  claims, 22,786 private fallbacks and 136 proactive deliveries. Direct
  claims stayed at 22,124 on January 31 and rose by 2,300 on February 1.
- Each handled 7,020 join events including repeats and bots, 1,498 public
  welcomes, 298 requested copies, 105 classic and 119 card digests,
  360 capture batches, 360 backfills and 358 event deliveries for 179
  distinct billing events.
- All **1,440** dashboard reads, updates, fact pages and preview requests
  per engine returned HTTP 200. No HTTP 503 occurred. Four previews
  differed between empty and changed while the scheduler ran. Both
  outcomes withhold a stale preview. Actual delivery counts matched.
- Peak resident memory was 861 MiB on SQLite and 856 MiB on SQLCipher.
  Active work took 1,216 and 1,565 seconds respectively. The comparison
  excludes startup, seed data, observation pauses and teardown.

| Flow | Samples per engine | SQLite p99 / max, s | SQLCipher p50 / p95 / p99 / max, s |
| --- | ---: | ---: | ---: |
| Direct request | 47,210 | 11.86 / 33.36 | 1.95 / 8.18 / 13.50 / 41.06 |
| Proactive decision | 360 | 35.74 / 42.03 | 1.65 / 23.17 / 41.82 / 50.28 |
| Dashboard read and apply | 360 | 3.04 / 3.07 | 2.21 / 2.75 / 2.87 / 2.90 |
| Fact page | 360 | 4.15 / 4.42 | 2.19 / 3.81 / 4.22 / 4.39 |
| Preview | 360 | 4.09 / 4.37 | 2.17 / 3.75 / 4.20 / 4.38 |
| Fleet digest tick | 36 | 4.13 / 4.13 | 3.12 / 4.37 / 4.38 / 4.38 |
| Entire guild join wave | 360 | 15.70 / 30.49 | 3.83 / 18.47 / 18.89 / 38.85 |
| Capture | 360 | 22.98 / 34.13 | 10.50 / 17.76 / 27.28 / 41.89 |
| Fleet backfill | 18 | 49.47 / 49.47 | 51.49 / 58.41 / 58.41 / 58.41 |

The join distribution mixes 60 large waves with 300 smaller ones. Compare
like-for-like two-day runs above when judging the optimization. A slow
guild can still take tens of seconds to drain. The proactive distribution
includes plan and quota silences. Neither metric predicts a particular
member's wait on Discord. Keep a limited beta and observe request tails
before increasing the concentration of large archives.

## Capacity and shedding

The open-loop test feeds capture intake through the gateway with local
fixtures. It excludes inference, provider time and downstream extraction.
Each fresh store receives a constant rate for **50 seconds** followed
by 100/s for ten seconds. Compare completed work at the 50-second mark
with new arrivals. Peak occupancy counts pending dispatches. Recovery
time is measured after the full minute.

| Driver | Offered/s | In first 50 s | Done by 50 s | Rejected in 60 s | Peak pending | Extra drain, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQLite | 150 | 7,500 | 7,500 | 0 | 37 | 0.00 |
| SQLite | 200 | 10,000 | 9,999 | 0 | 215 | 0.00 |
| SQLite | 250 | 12,500 | 11,750 | 0 | 1,010 | 0.00 |
| SQLCipher | 150 | 7,500 | 7,495 | 0 | 35 | 0.00 |
| SQLCipher | 200 | 10,000 | 7,924 | 35 | 2,048 | 4.73 |
| SQLCipher | 250 | 12,500 | 9,702 | 938 | 2,048 | 1.53 |

**SQLCipher sustained 150/s in this window.** All 8,500 arrivals including
recovery completed. At 200/s the queue filled, and per-period p99 rose
from 75 ms to 11.63 s. At 250/s some periods completed more work as
backlog drained. A transient throughput peak does not establish a safe
rate. Use 100/s across the fleet as a conservative intake-only retest
trigger on comparable hardware. Measure actual service times with the
configured classifiers before sizing a deployment.

- A separate 40-second ramp up to 800/s admitted 7,176 of 12,800 sources
  on SQLCipher. All accepted references reconciled after a 6.18 s drain.
  Refused work needs an explicit operational response. The dispatch
  limit is 2,048. A simultaneous 4,096-join burst admitted 2,048 and
  sent 400 public welcomes under the per-guild caps.
- The cold queue exercise accounted for 6,800 sources in 340 batches.
  The daily limit held 400 references for the following UTC day.
- With real cached local embeddings in a separate paired 40-second ramp,
  SQLCipher median admissions rose from 2,280.5 to 3,106.5 of 6,240 and
  median loop p99 fell from 41.3 to 11.3 ms across two runs per version.
  SQLite rose from 2,548.5 to 3,344.5 and p99 fell from 40.0 to 12.8 ms.
  This workload includes overload and recovery. Both classifiers matched the
  scalar reference on all 473 inputs (946 scores). The bot limits gateway
  inference to four concurrent workers with one native thread each.

## GC and resident memory

An early run reproduced the long stop attributed to the collector in #37.
Generation 2 walked about 480,000 tracked objects and reclaimed only 30
during a 708 ms collection. Importing the model client and SDKs accounted
for most of the graph. The standalone entry point now collects and freezes
that graph once before constructing clients or opening data. Objects built
after startup still participate in cycle collection.

In the same short operations probe the largest generation 2 collection
under load fell from 708 to 9.2 ms on Python 3.13 and from 549 to 8.5 ms
on 3.12. Startup now absorbs the initial collection. The longer runs below
still encounter expensive collections. A heartbeat gap can also come from
worker contention and scheduling, so it cannot identify GC on its own.

The continuous profile kept a connection open across **120 simulated
days**, with 5,000 initial archive rows and 2,400 guild-days per engine.
Each handled 42,840 join events, 9,238 public welcomes, 2,038 copies,
2,400 direct requests, 1,261 proactive posts, 3,850 capture and backfill
batches, and 1,244 digests. Wall time including observations was 942 s
on SQLite and 1,002 s on SQLCipher. This exercises calendar transitions
in a short process lifetime.

| Engine and workload | RSS on day 1 / final / after close / peak, MiB | Loop delay p50 / p95 / p99 / max, ms | Adjusted p99, ms | Gen 2 p99 / max, ms |
| --- | ---: | ---: | ---: | ---: |
| SQLite, 120 days | 400 / 571 / 525 / 578 | 0.55 / 5.53 / 14.03 / 330.92 | 80.97 | 205.13 / 205.13 |
| SQLCipher, 120 days | 439 / 512 / 495 / 558 | 0.53 / 5.33 / 11.99 / 274.91 | 64.12 | 63.85 / 63.85 |
| SQLite, 18 days | 541 / 605 / 520 / 861 | 0.56 / 6.11 / 17.59 / 357.18 | 48.11 | 118.93 / 166.99 |
| SQLCipher, 18 days | 566 / 610 / 527 / 856 | 0.45 / 5.36 / 15.12 / 320.31 | 41.16 | 143.72 / 197.53 |

Adjusted delay counts missed 5 ms callbacks. Sampling pauses are separate.
Across the long runs, facts grew from 5,160 to 9,920, estimated resident
vector indexes from 33.7 to 49.4 MiB, and the logical main database from
11.4 to about 32.4 MiB. Tracked objects outside the frozen startup graph
went from 21,107 to 23,866 to 5,276 after close on SQLite and from
21,388 to 25,306 to 5,489 on SQLCipher. Resident memory stayed above the
day-one reading. In a separate 42-day SQLCipher diagnostic, free space
inside the native allocator rose from about 16 to 107 MiB. Do not equate
retained pages with live request objects or assume a fixed memory ceiling.

The fixture enabled deletion of expired history. From day 91 the direct,
extraction and supersession call tables held 1,820 rows each at every
sample. Queued references and volatile sources were zero at all 19
sample boundaries. Counts for one derived care checkpoint differed by one
on days 21 and 28 and matched again from day 35. The writer intentionally
skips publication after a revision change. Review and delivery totals
matched. The default report-only mode leaves expired history in place.
Monitor long-term growth of facts, receipts, backups and the ledger.

## Previous OpenRouter sample

The earlier synthetic study recorded **19,104 completion
requests and $14.63 USD** in reported usage across the initial and
follow-up runs. This counts attempts, including interrupted requests.
Six attempts lack final usage, so the rounded sum is not a reconciled
invoice. No further model calls were made for performance validation.

| Stage | Requests | p50 / p95 / p99, seconds |
| --- | ---: | ---: |
| DeepSeek V4.1 Flash extraction | 864 | 1.33 / 2.20 / 5.42 |
| GLM 5.3 Flash verification | 1,379 | 1.19 / 2.68 / 4.72 |
| Gemini 3.8 Flash supersession | 631 | 1.95 / 2.81 / 3.32 |
| Gemini 3.8 Flash care | 889 | 1.94 / 3.07 / 4.28 |
| DeepSeek V4.1 Flash synthesis | 8,794 | 2.66 / 12.78 / 20.45 |
| Gemini 3.8 Flash answer check | 6,547 | 1.62 / 2.94 / 5.03 |

Latencies use timed attempts. They exclude five interrupted calls.
A user request can make several calls or none. Among the synthesis
attempts, 305 returned partial output. Follow-up cases reduced guesses
on ambiguous requests from 12/54 to 0/54 while preserving 34/36 clear
answers. In the broader game controls, correct answers went from 160/181
to 155/181. Abstentions and incomplete answers still need review.
This sample cannot establish an error rate of zero.

## 7e.5 triage

Review after #44 (`245c9af`). The measurements above are the original 6p
baseline. Only the focused load checks below were repeated for diagnosis.

| Finding | Decision and evidence |
| --- | --- |
| Open renewal after Stripe advances the period | **Fixed.** Both drivers reproduced a missing deadline. Show renewal grace from the paid boundary at hours 0 and 60. At hour 72 access stops without payment. A failed renewal keeps its separate seven-day deadline. |
| Trial or complimentary access hiding a charge or predicting the next tier | **Fixed.** Show the independent access reason and outstanding payment or cancellation together. Distinguish pending first payment, pending upgrade and method refusal. Preserve the paid plan and quotas until confirmation. |
| Purchase language, portal refusal and payer role loss | **Fixed.** Link to plan review even when purchase is blocked. Explain the hosted total and taxes. Keep payment controls and scheduled changes private to the payer. Show a support address outside the guild list. No permission bypass. |
| Facts and digest preview HTTP 503 under parallel test load | **Reproduced under CPU pressure.** See trace below. Separate heavy checks. Keep the existing failure response, timeouts and strict 200 assertions. Investigate recurrence in isolation or at ordinary beta load. |
| Cold concentrated archive, care readers, slow join waves and variable preview tails | **Defer tuning.** A 50,000-fact guild can delay others (SQLCipher direct maximum 41.06 s). The extra variant probe increased work. Cap beta exposure and measure before expansion. |
| Four empty versus changed previews and one missing derived checkpoint on days 21 and 28 | **Retain revision checks.** Both preview outcomes withheld stale content. Checkpoints converged by day 35 and deliveries matched. |
| Intake, join and classifier saturation, daily backlog | **Retain bounded admission.** SQLCipher refused 35 and 938 at 200/s and 250/s. Accepted references reconciled. The 2,048 dispatch limit and deferral of 400 references to the next UTC day worked as designed. Retest intake at 100/s fleet-wide, measure with classifiers and stop growth on sustained overload. |
| GC stalls, retained RSS, durable storage growth | **Defer allocator changes.** Tracked objects fell after close. Peak RSS reached 861/856 MiB. Monitor pauses, disk, receipts, backups and ledger growth. Agree retention before rollout. Default report mode leaves expired history intact. |
| Volatile sources, uncertain handoffs, restore and erasure replay | **Retain conservative behavior.** Missing text can prevent recovery. Repeating an unknown delivery risks duplicates. Before rollout prove off-host recovery with the newest trusted ledger, reconcile later changes and test real alert delivery. |
| Schedule wording, missing details, partial answers, abstentions and provider accounting | **Defer model changes.** Different wording still needs review. The previous sample had 305 partial synthesis attempts, six missing usage records and correct game controls fell from 160/181 to 155/181. Preserve verification thresholds. Review language and quality in beta. |
| Earlier website tasks and external checks | **Separate launch gates.** Three tiers are already described. Verify prices, mailbox delivery, native-language review, legal pages, final app cutover, invite, controlled beta and real billing separately. Keep indexing off. |

### Loopback timeout trace

On Linux with a four-CPU quota and Python 3.12, pin the joint rehearsal
and any competing CPU workers to the same available logical CPU. Use an
isolated test host. Run the node once without competitors and repeat with
five and eight independent CPU-bound processes on that CPU. Stop competitors
after each case. Each parameter uses a fresh store and the normal 10 s
HTTPX timeout. No lock, response delay or timeout was injected.

```sh
HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 taskset -c 1 \
  python scripts/_local_acceptance.py -s \
  tests/test_rehearsal.py::test_joint_traffic_uses_only_current_local_evidence
```

The command above runs the uninstrumented control. For diagnosis,
temporary local probes wrapped `httpx.AsyncClient.send` and
`aiosqlite.Connection._execute` for the duration of each case. They counted
response codes and exception types without recording payloads and
sampled excess delay of a 50 ms asyncio heartbeat with a monotonic clock.
Times are seconds. The HTTP column is the maximum whole internal request
time, including scheduling. The read timeout applies to an individual
wait. Counts are observed outer 503s before test exit. Failed waves can
cancel other requests, so these counts are not comparable error rates.

| Competitors | Driver | Max loop delay | Max HTTP | DB calls | HTTP 503 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | SQLite | 0.737 | 2.025 | 79,884 | 0 |
| 0 | SQLCipher | 0.671 | 2.343 | 79,893 | 0 |
| 5 | SQLite | 3.983 | 12.522 | 37,791 | 1 |
| 5 | SQLCipher | 3.791 | 10.758 | 79,971 | 0 |
| 8 | SQLite | 7.156 | 19.817 | 3,096 | 4 |
| 8 | SQLCipher | 14.189 | 13.994 | 2,890 | 3 |

The five-worker SQLite preview read timed out after 10.935 s. With eight
competitors both fact pages and previews hit `httpx.ReadTimeout` on
loopback. `BotKnowledgeClient._post` maps HTTP errors to `UNREACHABLE`.
The knowledge route returns `503 knowledge_unavailable`. There was no
`knowledge_busy`, HTTP 429, failed readiness probe or database exception.

A second eight-worker run timed the callable inside the database thread
separately from awaiting it. SQLite executed 3,171 calls with a maximum
worker duration of 1.047 s and a maximum await of 5.880 s. SQLCipher
executed 2,634 calls with maxima of 0.954 s and 12.555 s respectively.
These are independent maxima. The loop ran up to 5.942 and 12.878 s late.
All 31 internal exceptions were read timeouts. Fourteen outer responses
completed with 503 before cancellation (six facts, eight previews).
Neither driver raised a database error. Removing the competitors with
those same probes in place gave two passing cases and zero 503s again.
Peak internal times were 5.423 s on SQLite and 3.130 s on SQLCipher.
Each test has its own files. The readiness probe temporarily changes
`busy_timeout` to 50 ms under the connection lock and restores it.
These knowledge reads do not call the readiness probe.

CPU competition alone reproduced the symptom. In this fixture, the web
app and the bot listener share the delayed event loop. The original #44
failures had no internal timing trace, so their precise cause cannot be
proven retrospectively. Keep the 10 s bound and run heavy suites in
sequence. On a deployed host the services run separately but can still
compete for CPU. Check loop lag, HTTP deadlines and storage wait again
before expanding beta. A green readiness check cannot exclude overload.
