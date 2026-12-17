# R33?R36 development proposal ? evidence for useful specialists

See [R33 and R34 results](R33.md) for the shared trial protocol, observer replay and strategy comparison.

**Decision requested** Prioritize R33 measurement consistency and one opt-in diagnostic trial. Start R34 offline work while the trial runs. Defer a general runtime until repeated use and measurable benefit justify it.

This is a proposal against commit `ad68863`. It extends the [2026 roadmap](ROADMAP_2026.md) and [architecture gap analysis](architecture_gap_analysis.md). It changes no defaults. The review used repository code and published fixtures. No private workspace ledger was inspected.

## What should improve for users?

A developer reviewing a failed tool call should be able to tell whether a local specialist adds useful information beyond the existing classifier, how often it abstains, what it costs and how much evidence supports it. A maintainer should be able to reproduce the comparison after changing the model, classifier or host adapter.

Keep three responsibilities distinct.

| Responsibility | Existing implementation | Next change |
|---|---|---|
| Decide whether an action may proceed | Layered decision engine, policy IR, host adapters | Extend the existing conformance suite across the recent analyzer split |
| Suggest a diagnosis after failure | OutcomeClassifier, R30 rankers, SDK council | Compare candidate strategies on the same failures under the same budget |
| Determine what evidence supports a suggestion | Shadow observations, reviews, R31 statistics, fleet scorecard | Bind comparisons to a common protocol and account for missing observations |

The deterministic policy path retains exclusive authority. The advisory path may abstain or fail without changing a host response. Evidence collection remains local and opt-in. Robotics retains its own timing, fault and hardware acceptance criteria.

## R33 ? make benchmark and field evidence comparable

### R33.1 ? resolve a confirmed mismatch first

[The R32 harness](../aetheris_microbrains/r32_bench.py) constructs and checks trials using a digest of the mapping alone. [The current shadow observer](../aetheris_microbrains/r30_shadow.py) also binds the classifier implementation, inference version, window and protocol version. At the reviewed commit the two references differ. A synthetic trial can therefore pass the benchmark's own check and fail the observer's eligibility check. This affects the interpretation of validation latency. The historical codec round trips remain useful.

* Put trial construction and baseline matching behind shared functions in r30_shadow. Keep structural decoding separate from current eligibility so historical snapshots remain inspectable. Use the same functions in start, observe, field review and the benchmark.
* In temporary state, generate one real trial, round-trip it through every experimental format and check baseline eligibility. Change the mapping, classifier signature and protocol version independently. Assert that an obsolete trial cannot contribute current evidence. Test the fallback when source inspection is unavailable.
* Preserve [the existing pilot](R32_PILOT.json). Give the new report a schema version, protocol reference, implementation revision when available and a fixture digest covering labels, language and group IDs. Time baseline reference calculation separately. Keep it inside the same timed boundary for each candidate.

**Exit** The observer and benchmark agree on all current and obsolete fixtures. A fresh report clearly distinguishes protocol versions. Do not silently pool old and new timings or restart an active trial.

### R33.2 ? measure the actual observer

Retain the R32 microbenchmark for attribution. Add a separate temporary-workspace replay through observe with synthetic failure events. Exercise actual baseline classification, duplicate suppression, database initialization, commit and cleanup. Measure total caller time externally, including skipped calls. Keep the existing latency column's meaning stable.

Compare disabled, enabled JSON, and a test-only indexed decoder injected at the snapshot boundary. Use identical input order, model revision, synthetic session IDs and fresh ledgers. Compare normalized persisted rows and hook responses. Run the disabled case in a clean process to detect unexpected model imports. Verify the selected temporary state directory before writing.

**Exit** Every synthetic event has a known disposition. All eligible unchanged inputs produce identical normalized rows across equivalent formats. Hook output, decision and exit code match the disabled control. Report startup separately from repeated calls. Include sample counts and uncertainty beside p95.

### R33.3 ? expose missing evidence

Extend the existing fleet scorecard with a diagnostic funnel for each trial. Count eligible failures, successful inserts, duplicates, skips by bounded reason, reviewed rows, linked sessions and in-window paired observations. Keep unrelated successful tool calls outside the denominator. Record aggregate counters only after opt-in. Never retain error text, raw paths or identifiers in the new counters.

For example, 100 eligible attempts with 90 recorded, six duplicates and four storage failures have 90 recorded observations. If 45 are reviewed, review coverage is 50% of recorded observations. Those 45 reviews could come from just three independent sessions. The existing session gate must still apply.

Accounting itself can fail when storage is unavailable. Report unknown completeness explicitly. Avoid adding a second synchronous database write to every hook. Pilot exact accounting in replay first. For live evaluation, use caller-owned counters where available and mark unobservable losses unknown. Compare review fractions across predicted, abstained and disagreement cases to expose selection bias.

**Exit** Synthetic totals reconcile exactly. Missing counters never appear as zero loss. No raw inputs appear in reports. Duplicate and late reviews cannot inflate eligibility. Preserve the existing [30-day review rules](R31.md).

## R34 ? find out which specialist strategy earns its cost

The R31 authored stress comparison found equal utility despite different coverage and risk. It cannot select a field winner. The [SDK council](../aetheris_microbrains/sdk.py) already implements weighted voting, early stopping and a latency budget. Its shadow mode reports a proposed order while retaining the original execution order. A ranked list alone cannot tell us what the alternative would have predicted.

| Candidate | Question |
|---|---|
| A. Existing heuristic | What do users get without a learned model? |
| B. Frozen single specialist | Does it improve paired utility at acceptable risk? |
| C. Heuristic followed by a specialist only on abstention | Can we save model calls without losing useful corrections? |
| D. Two same-label-space specialists with disagreement abstention | Is any reduction in wrong answers worth the lost coverage and extra work? |

1. Freeze revisions and thresholds on training, tuning and selection splits. Predeclare B versus A as the primary comparison. Treat C and D as exploratory until evaluated on independent data.
2. Run each strategy on the same authored rows. Keep model identity distinct from display name. The council currently deduplicates members by name, so verify that both intended candidates actually execute. Record consulted revisions, abstention reason and elapsed time.
3. Publish a paired breakdown of corrected errors, newly introduced errors, useful answers lost and extra abstentions. Report utility per 100, answer risk, coverage, calls per event, p95 and disagreement. Resample whole existing groups. Mark undefined risk and inconclusive intervals explicitly.
4. For a new prospective field trial, choose one challenger before opening the window. Existing stored labels cannot reconstruct predictions for unobserved candidates. Do not retain raw failure text to enable retrospective replay. Use blinded review where the reviewer can establish truth independently, with an explicit unreviewable option.

**Exit** Require the existing R31 gates, including a closed window, at least 30 linked sessions, quality thresholds and a positive lower bound for paired utility gain. A passing result permits a separate review of an opt-in advisory feature. If results are inconclusive, retain the heuristic and publish the failure analysis. No automatic promotion.

## R35 ? optimize the winning path conditionally

[The R32 pilot](R32.md) measured a 35% lower median Linear pipeline time with indexed vectors in 12 warm samples. Validation still dominated. The sample did not measure complete hooks or demonstrate a residency benefit.

| Evidence from R33?R34 | Decision |
|---|---|
| No verified benefit | Keep the heuristic and spend effort on failure categories and independent labels |
| Useful specialist, mostly one-shot traffic | Compare bounded indexed decoding against JSON on complete cold calls |
| Useful specialist, repeated calls in one process | Compare a single immutable validated entry against the fastest equivalent uncached path |
| Material pressure from several simultaneous specialists | Revisit the [deferred runtime proposal](R32_PROPOSAL.md) only after measuring contention |

Keep format work separate from caching. Before any new production reader, specify a versioned envelope, allocation bounds, exact float and feature order, legacy compatibility, corruption handling and rollback. Preserve semantic revision checks. Do not treat a checksum supplied by the same file as independent provenance.

Use the proposed 20% p95 improvement and 5% maximum cold regression as initial budgets. Freeze them before the comparison. Require zero prediction drift, no new observation loss and bounded memory. Under contention prefer the existing uncached path when capacity permits. Count any unsuccessful fallback. Disable the experiment independently of stopping the trial.

## R36 ? expand only after demonstrating transfer

Candidate second domain: tool routing. Evaluate recommendations offline against a frozen tool catalog with a no-match option, ambiguous descriptions and unavailable tools. Compare top-one correctness, unsupported suggestions, abstention and cost against deterministic lookup. Treat a suggested tool as a candidate only. Apply normal policy to every actual call. Never interpret a reviewer-confirmed diagnosis as permission to execute a repair.

Proceed only if the second domain can reuse the same evaluation report and revision tracking without inheriting diagnosis-specific thresholds. Keep the task decomposer and broader multi-agent coordination deferred until this transfer is demonstrated.

## Parallel maintenance track ? start with R33

* Extend [architecture conformance tests](../aetheris_microbrains/tests/test_architecture_conformance.py) with a versioned corpus spanning path, code and shell analyzers. Compare normalized decision, reason and host action across supported adapters. Explicitly document intended host differences such as escalation handling.
* Run existing policy IR parity, cross-runtime parity and experimental-boundary checks on changes to the decision engine, adapters or packaging. Add a minimal-install smoke test showing that disabled diagnostics require neither NumPy nor experimental codecs at hook startup.
* Keep robotics verification separate. Add a regression trace from the hardened stack through the pipeline step to the emitted action, checking call count, ordering and recorded outcomes on deterministic simulated inputs. Inspect existing coverage first and add only missing cases.

## First three pull requests

| Order | Scope | Review artifact |
|---|---|---|
| 1 | Shared trial protocol and regression fixtures | Before/after reference matrix and versioned R32 rerun |
| 2 | Temporary observer replay and measurement boundaries | Normalized row comparison, timing report and injected-failure accounting |
| 3 | Scorecard completeness and prospective trial design | Synthetic funnel tests, privacy checks and frozen evaluation plan |

Start the field window only with explicit workspace opt-in. While evidence accumulates, run the R34 offline comparisons and conformance work. Treat a negative result as a valid outcome. The near-term deliverable is a reproducible decision about whether one specialist helps users.
