# R32 proposal — resident diagnostic specialists

**Status** Historical design for a deferred runtime. The [revised roadmap and pilot results](R32.md) supersede the milestone numbering and command examples below. Residency remains on hold.

## Decision

Start with a small experiment. Measure how much time repeated diagnostic requests spend rebuilding the same model. If the savings justify the memory cost, offer a process-local cache to long-lived Python callers. Keep one-shot hooks on the existing path. Require a separate review before connecting the cache to live shadow observations.

The primary question is whether a caller can reuse a validated model while still respecting workspace changes, retirement and trial boundaries on every request. Prediction quality remains subject to [R31 field review](R31.md). An improvement in throughput grants no authority to promote a model.

## Evidence and scope

The local diagnosis split contains 108 regression rows. The stress set contains 440 rows across 110 families. Each architecture needs its own vocabulary, weights, threshold and abstention decision. Both can consume the same raw feature counts.

| Work during evaluation of fitted models | Before sharing | Current working tree |
|---|---:|---:|
| Stress feature extractions | 1,760 | 440 |
| Stress model rankings | 1,760 | 880 |
| Regression feature extractions | 216 | 108 |
| Regression model rankings | 216 | 216 |

These are call counts derived from the loops in [r31.py](../aetheris_microbrains/r31.py). Training, tuning and bootstrap calculations are excluded. The complete report digest matched before and after the change. The 75% reduction applies to stress feature calls alone. Timing remains unmeasured.

Local fits serialized with Python's default JSON encoder occupied 1,324,278 bytes for Centroid and 5,304,723 for Linear, excluding trial metadata. Python dictionaries can occupy considerably more memory. Measure both before setting a deployment budget.

Today [observe](../aetheris_microbrains/r30_shadow.py) filters post-tool failures, limits diagnostic text to 4,096 characters, obtains a baseline, loads a workspace snapshot, runs inference and writes an observation. Each eligible call reads, parses and verifies the snapshot. The existing latency field starts after baseline classification and ends before SQLite access. It cannot measure end-to-end hook latency.

| Workload | First experiment | Reason |
|---|---|---|
| Offline paired evaluation | Share raw features per case and reuse rankings | Known duplicate work |
| Repeated shadow failures in one Python process | Reuse immutable decoded models | Parsing and revision verification recur |
| Fresh process per event | Measure startup and leave unchanged | No surviving cache |
| Policy checks and secret scanning | Keep outside the runtime | Diagnostics must never delay admission to mandatory checks |

## Execution model

```text
Caller
  ├─ existing policy and output checks, unchanged
  └─ eligible advisory measurement
       ├─ resolve workspace and check current eligibility
       ├─ read snapshot bytes and compute content digest
       ├─ acquire validated model or decode and validate once
       ├─ extract features once per compatible input
       ├─ rank independently and apply each model's threshold
       └─ verify current state before recording the observation
```

The diagram shows ownership. Preserve existing hook ordering. Start with synchronous calls, no listener, worker pool, background queue, network service or GPU dependency. The host owns the runtime and closes it explicitly. A disabled runtime creates no threads, files or model objects.

### 1. Snapshot identity and lifetime

1. Reuse the workspace resolution in `r30_shadow.marker`. Check the marker and registry retirement on each eligible call, including hits. Never use a remembered model when state is missing or unreadable.
2. Read at most the proposed snapshot limit plus one byte. Hash the exact bytes read. Use the workspace marker identity, specialist, feature schema version and full SHA-256 as the key. File size and modification time alone cannot identify a snapshot. Byte changes to the trial alone must invalidate a hit.
3. Extract a shared byte decoder from `load_snapshot` and keep its path-based wrapper. Validate the same bytes used for the key. Preserve revision, trial checksum, duration and baseline checks. A checksum detects inconsistency and cannot authenticate the writer. Keep existing workspace trust boundaries.
4. Publish only validated, read-only model data. Keep nested mappings and sequences private and immutable. Never expose a mutable cache entry to callers. Verify that freezing leaves score iteration order intact. Keep revision calculation on the original JSON representation.
5. Before writing, recheck retirement, marker presence and byte identity. Discard a result if the snapshot changed. Compare the trial reference against the current baseline. Keep existing trial-window reporting semantics, including snapshots without trial metadata. Never extend a trial on a hit.
6. Release references in a finally block. Invalidation removes entries from lookup immediately. In-flight readers retain their generation until release. Closing rejects new acquisitions and drops idle entries. A child process starts empty.

The final check narrows a race with external writers. Replacement or stop can still occur between the check and database commit. A byte-identical A → B → A transition can also escape detection. Do not promise linearizable stop or multi-writer rollback. If those guarantees become necessary, introduce a durable generation counter and coordinated writer protocol in a separate change.

### 2. Bounded residency

| Proposed pilot limit | Initial value | Behavior at the limit |
|---|---:|---|
| Entries per runtime | 2 | Evict the least recently used idle entry |
| Serialized bytes per snapshot | 8 MiB | Skip experimental admission and count the reason |
| Total serialized bytes retained as model equivalents | 12 MiB | Evict idle entries before admission |
| Concurrent decodes per runtime | 1 | Skip competing advisory work during the pilot and count it |
| Queued live requests | 0 | Never wait for another event to form a batch |

Count pinned entries against both limits, including invalidated ones. Store the digest and decoded model without retaining the original bytes. Reserve capacity under a short lock. Decode, rank and access SQLite outside the lock. Clear reservations on every failure. Cache hits for other entries continue during a decode. Keep request text, raw features, output, session identifiers and decisions out of the cache.

Serialized size is an admission heuristic. Separately measure peak resident memory during decoding, steady state and repeated replacement. The 8 MiB limit is experimental. Existing hooks must continue to accept their current supported inputs. A skipped observation can bias field evidence, so any capacity loss on representative eligible traffic blocks live adoption until addressed.

### 3. Shared computation and offline experiments

Use [r30.features and rank_features](../aetheris_microbrains/r30.py) as the boundary. Share only when normalization, truncation and feature schema match. Pass the original character count for diagnostics. Keep IDF weighting, matched fractions, example similarities and rejection thresholds model-specific. Release raw features after each row. Never memoize diagnostic text across requests.

For comparison experiments, pin one immutable base and represent each threshold variant as a small record containing the base revision, candidate threshold and experiment ID. Compute a ranking once and apply each threshold independently. Changing weights or vocabulary requires a new model and revision. Restrict threshold selection to tuning data. Never write experimental variants to the active marker or mix their observations with field evidence.

For offline batches, preserve input order and bound outstanding rows. Compare chunk sizes 1, 8 and 32. Adopt larger chunks only if measured throughput improves at equal decisions and acceptable memory. Defer adaptive scheduling until fixed chunks show a benefit. For live traffic, mandatory policy work always runs independently. No priority queue is needed for a single advisory specialist.

## Implementation plan

| Milestone | Files and deliverables | Exit condition |
|---|---|---|
| P0 — establish costs | New `r32_bench.py`, temporary workspaces and tests. Add a lab command in `fleet_cli.py` and check `core/packaging_manifest.py` | Reproducible cold and warm baseline with stage timings and parity |
| P1 — isolate snapshot handling | Refactor `r30_shadow.py` byte decoding. Add private `specialist_runtime.py` with acquire, release, invalidate and close | Existing loader tests pass. Mutation, eviction and lifecycle tests pass |
| P2 — compare execution paths | Run cached and uncached observers against separate temporary databases with the same fixtures | All correctness, performance and memory gates pass |
| P3 — optional integration | Review explicit runtime injection through `core/runtime_paths.py` and long-lived SDK callers. Keep CLI defaults and existing shadow opt-in | Separate approval of field measurement design and rollback rehearsal |
| P4 — optional experiments | Add offline threshold variants and chunk comparisons independently | Keep only changes with reproducible incremental benefit |

Stop after P0 if parsing and validation are too small a fraction of warm time to meet the target even if eliminated. If hashing or rereading dominates P2, retain the uncached path and publish the measurements. Do not weaken freshness checks to reach a latency target.

## Benchmark contract

Proposed command, unavailable until P0 lands

```sh
aetheris lab runtime --mode compare --repeats 30 --seed 32 --json
```

Run on temporary state only. Use authored fixtures and synthetic event IDs. Never read field observations or modify the user's registry. Train models outside timed sections. Measure both architectures separately. Keep the existing benchmark JSON stable by emitting a separate runtime report.

1. Compare the current loader, a verified uncached path with the same final state check, and the resident path. This separates the cost of the new check from the benefit of reuse.
2. Run 30 fresh processes per architecture for cold timing. For warm timing use 30 paired blocks, each replaying all 108 regression cases after five untimed warm-ups. Alternate path order and use identical seeded row order within each pair. Use distinct event IDs to include actual writes.
3. Run a second workload alternating two workspaces. Add a third to force eviction. Exercise same-revision trial changes, A → B → A replacement, stop, retirement and contention with 2 and 8 callers. Report skips by cause and count every eligible input in the denominator.
4. Record Python version, OS, CPU, fixture digest, model revision, serialized size, seed and limits. Measure process startup, read and hash, decode and validate, feature extraction, ranking, final check, SQLite write and complete observer time with a monotonic clock. Report p50, p95, throughput, hits, misses, evictions, skips and peak RSS. Measure memory separately from timed runs. Mark unavailable counters explicitly.
5. Compare complete prediction records and persisted rows, excluding elapsed times and controlled timestamps. Compare labels, scores, abstention reasons, baseline, revision, architecture and deduplication. Use the existing R31 report digest as a separate regression check.

### Proposed release gates

| Gate | Required result |
|---|---|
| Correctness | Zero prediction or normalized observation mismatches on unchanged valid inputs. Exact R31 report parity |
| Isolation | Zero cross-workspace hits, stale fallback decisions or changes to hook verdicts, exit codes and output |
| Coverage | Zero additional skips on representative eligible replay. Report overload and fault cases separately |
| Warm benefit | For each architecture, at least 20% lower end-to-end observer p95 versus today's loader. Paired 95% bootstrap interval for improvement excludes zero |
| Cold cost | Median cold time increases by at most 5%. Disabled path performs no additional snapshot I/O |
| Memory | At most 64 MiB incremental steady-state RSS and 96 MiB incremental peak against an empty initialized worker. After 100 replacement cycles, final ten-cycle median within 5 MiB of the first ten after warm-up |
| Privacy | Sentinel strings from input and workspace paths absent from runtime reports, logs and retained cache metadata |

For warm inference, resample paired blocks 2,000 times with the recorded seed. Recompute pooled p95 for each path per replicate and use `1 - resident_p95 / current_p95`. Report the 2.5th and 97.5th percentiles. Keep cold, warm, contention and failure samples separate. These budgets are initial engineering choices and have no measured pass result yet.

## Failure tests and rollback

| Fault injected in a temporary workspace | Expected outcome |
|---|---|
| Same-size replacement with restored timestamp | New byte digest forces validation |
| Truncated JSON, invalid revision, altered trial or mismatched baseline | Skip measurement, never serve the old model |
| Marker removed or specialist retired between rank and final check | Discard pending observation |
| Same model in two workspaces, different trials | Independent cache entries and evidence |
| Pinned capacity, decode exception or close during load | No deadlock, leaked reservation or publication after close |
| SQLite busy or duplicate event | Preserve existing timeout and deduplication behavior. No effect on tool outcome |
| Unknown vocabulary, bilingual negatives and threshold ties | Identical abstention reasons and scores |

Roll back by removing runtime injection, closing the runtime and restarting long-lived workers if necessary. Replay the uncached fixtures and verify marker bytes, trial start and end, registry state and prior observations are unchanged. No database migration or model rewrite is planned. Keep disabling residency independent from stopping the user's shadow trial.

**Recommendation** Approve P0 as the first deliverable. Use the results to decide whether P1 and P2 justify the extra state. Keep model promotion, a persistent daemon, live batching and cross-process shared memory outside R32.
