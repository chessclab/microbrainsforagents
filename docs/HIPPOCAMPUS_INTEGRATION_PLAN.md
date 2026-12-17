# Hippocampus integration proposal

Historical design snapshot. See the [implemented CLI, pilot and limitations](RECALL.md).

**Decision recommended**  Bring local retrieval and its evaluation into Microbrains in stages. Start with one question. When a new run fails, can an operator find a relevant earlier failure and its supporting evidence more reliably than with existing search? Keep the evidence in Black Box. Make the recall index disposable and scoped to one workspace.

This document proposes work only. Reviewed Microbrains at `981ea9e` and the local Hippocampus 0.1.0 source on 2026-12-17. The source declares Python 3.10+, NumPy 1.24+, Pydantic 2.6+ and MIT, copyright 2026 Dmitry. Before porting, snapshot the source and test hashes and ship the original LICENSE with the adapted code. Exclude artifacts, databases and caches.

## Findings from direct checks

I ran the source tests on temporary copies of src and tests. **105 passed** across 17 test files. The four HTTP, authentication, TLS and MCP test files were excluded. The following separate probes used the in-tree Microbrains Recorder and disposable runs.

| Probe | Observed | Design consequence |
|---|---|---|
| Train a small toy world candidate with two episodes per split, 12 steps and one epoch, then evaluate it | Four events verified. The failed candidate produced one unverified semantic memory tagged world.insufficient_evidence | Real interoperability already exists. Use this as a regression fixture. Ineligibility alone says nothing about why a model failed. |
| Record a failure and a synthetic accept decision, with the recorder-created failures table still empty | Four events verified. The importer produced zero records | Reconcile events and index rows. An empty table cannot prove the absence of failures. |
| Add a different summary only to that index | The importer returned the index-only summary as gated | Require an event-backed join for every assertion. A decision about a run cannot grant trust to arbitrary summaries. |
| Alter the failure text in the event file without resealing | Microbrains raised ChainError. Hippocampus still returned the indexed summary as gated | Verify the exact data consumed before writing any recall entry. |

The synthetic decision exercised the parser. It was never a genuine quality gate. In `src/hippocampus/consolidation.py`, lines 43-83 skip malformed input and take the last recognized decision. Lines 225-303 prefer the failures table and put a failure signature in event_hashes. A signature groups occurrences. It cannot identify the exact event supporting a claim. This is the main reason to replace the importer.

During review the branch advanced to `e126dd3`. Its consolidation code now honors explicit taxonomy, key_fields and detail. Reuse that mapping for occurrence reconciliation and preserve the updated per-report regression checks. The probes above ran at `981ea9e`.

## Architecture and reuse

| Source | Proposed use | Microbrains owner |
|---|---|---|
| schemas, store, tokens | Adapt typed evidence references, FTS5 indexing and budget estimates. Keep only rebuildable projections | New optional `aetheris_microbrains/recall/` package |
| retrieval, embeddings | Benchmark lexical search first, then local character n-gram hashing and diversity reranking | Recall query layer |
| budgets, retention, forgetting | Per-source limits, expiry and reversible supersession. Keep distinct evidence links on duplicates | Recall maintenance command |
| eval, ab_eval | Paired comparisons, regression counts and token costs. Disable all writes during evaluation | Offline lab, sharing statistical helpers where practical |
| consolidation, verification | Replace run-wide trust inference and use-count promotion with evidence validation and explicit review | [Black Box verdicts](../aetheris_microbrains/blackbox/verdicts.py), [consolidation](../aetheris_microbrains/blackbox/consolidate.py) and [FailureDB](../aetheris_microbrains/blackbox/failuredb/db.py) |
| HTTP, remote embeddings, standalone MCP, scheduled maintenance | Defer. A local CLI covers the initial experiment | Existing Microbrains interfaces only if later justified |

[FailureDB.search](../aetheris_microbrains/blackbox/failuredb/db.py) already searches summary, taxonomy and detail by case-insensitive substring in newest-first order. [Workspace sync](../aetheris_microbrains/blackbox/workspace.py) already merges failure history and checks fixes. Preserve those APIs and exact signature lookup. [Skill lifecycle](../aetheris_microbrains/core/skill_lifecycle_manager.py) continues to own skills. A recalled procedure is evidence for review and cannot register a skill, change policy, approve a tool, promote a model or admit a robot action.

## Delivery order

### HP0. Establish the baseline before building another store

Build a temporary replay harness with the four probes above. Add historical queries with exact signatures, renamed identifiers, paraphrased errors, misleading near matches and queries with no answer. Label relevance using earlier event references and independently checked fixes. Hide later outcomes from retrieval. Split chronologically within each workspace and keep related variants together for scoring. Never copy a future fix into a query or index its future outcome.

Compare existing substring search, exact signature lookup and SQLite FTS5 over the same allowed fields. Keep source scope, time cutoff, result count and rendered budget identical. Record hit@5, reciprocal rank, false recalls on unanswerable cases, bytes on disk, p50/p95 latency and estimated tokens. Separate cold index construction from warm lookup. If exact search already solves the target workload, stop after the benchmark. If FTS alone solves it, ship just that improvement.

### HP1. Build verified projections

1. Require an explicit workspace and run selection. Resolve paths under the allowed root. Never scan other drives or import an agent ledger implicitly. Use a separate database per workspace with an identity check on open.
2. Snapshot the log once. Verify sequence, hashes, run identity, lifecycle and referenced blobs against that snapshot. Handle legitimate post-run verdict events from `record_decision`. Reject unexpected post-run content, conflicting identities and partial runs. Reuse the [world evidence](../aetheris_microbrains/world/evidence.py) snapshot pattern while respecting the separate Black Box lifecycle.
3. Derive occurrences from verified failure events. Cross-check index rows by signature and occurrence evidence. Preserve separate event hashes, run IDs and signatures. Quarantine unmatched rows. Recompute skill candidates from verified inputs. Never trust a loose consolidated.json file.
4. Store workspace ID, source run, event hash, event sequence, subject, signature, artifact digests, code revision, extraction version, redacted summary, kind, expiry and review status. Use a unique occurrence key of workspace, run, event hash and extraction version. Keep many occurrences per summary. Reimport must be idempotent.
5. Apply redaction and field allowlists before indexing or embedding. Exclude credentials, raw tool output, prompts, vectors, weights and arbitrary payloads. Treat retrieved text as untrusted data. Apply [context provenance](../aetheris_microbrains/core/context_provenance.py) framing before any future model-facing use.
6. Commit one verified run transactionally. On rejection retain only bounded reason codes and counts. Invalidate previous projections when evidence changes or disappears. Exclude stale rows from answers until verified again. A local hash chain proves consistency relative to a trusted head. It cannot authenticate an unknown writer.

**Exit tests** cover the four probes, missing blobs, duplicate events, cross-workspace IDs, malformed lines, legitimate post-run decisions, interrupted writes, replay, revoked sources and archived runs. No index change may modify Black Box evidence. Report requested, verified, quarantined, deduplicated and indexed counts.

### HP2. Budgeted local retrieval

Add a lazy `aetheris recall` dispatcher and classify new modules as lab code. Keep lexical operation independent of NumPy. Reuse the optional Black Box dependency for evidence access. Load NumPy only for the optional local vector experiment. Detect missing FTS5 explicitly and offer the existing substring baseline with a visible backend label.

Use a bounded candidate pool, workspace and trust filters before ranking, positive relevance thresholds, deterministic tie-breaking and a final rendered budget including citations. Hippocampus retrieval currently enumerates store.all() and breaks on the first oversized hit. Skip oversized hits and consider smaller relevant ones. Compare lexical-only against hybrid retrieval on the same corpus. Include a bounded vector-only candidate path so paraphrases can enter the pool. Measure candidate recall against an exhaustive offline reference. Version vector dimensions, hash parameters and normalization.

Return a short redacted summary, evidence reference, review status, reason for the match and token estimate. Allow an empty answer. Search must never increment trust or write to a hook. Test budget exhaustion, zero relevance, repeated summaries, conflicting sources, prompt-like content, read-only access and absent optional dependencies.

### HP3. Review, retention and contradiction handling

Separate verified occurrence, supported claim and operator-approved procedure. A verified failure proves an event occurred. A fix needs matching subject, revision and outcome evidence. For applicable evolution verdicts require verified bound evidence using the current verdict evaluator. An accepted unrelated verdict, repeated reads or high similarity cannot promote an entry. Preserve explicit reviewer decisions and revocations separately so rebuilding the search index does not erase them.

Use exact subject and revision scope for supersession. Similar text alone cannot establish contradiction. Show conflicting evidence side by side. Expiry hides projections only. Keep source evidence and operator decisions under existing retention rules. Start with dry-run maintenance, explicit operator application and deterministic time in tests. No background worker.

### HP4. Demonstrate value before exposing recall to agents

Compare three arms on held-out tasks using identical budgets and policies. Use existing lookup, lexical recall and the best local hybrid. Measure independently verified task completion, harmful regressions, false recalls, token delta and latency. Group paired bootstrap resampling by independent task family. Multiple memories retrieved together do not establish which memory caused an improvement.

Proposed screening criteria, to freeze before collecting results, are at least 30 independent families, a positive lower endpoint of the paired 95% interval for improvement over the strongest simpler baseline, zero scope or evidence violations and no new critical regressions. Treat an underpowered result as inconclusive. Keep a simpler winning arm. Only consider read-only integration after the offline results justify it. No automatic promotion or preflight recall.

## First consumers

- **Coding failures**. Find an earlier regression and its verified fix across renamed files. Measure against existing FailureDB lookup first.
- **World models**. Link [candidate failures](../aetheris_microbrains/world/registry.py) to the exact split, revision and comparison report. Distinguish insufficient samples from a measured loss. The [world pilot](WORLD_PILOT.json) is a useful negative example. Never generalize the analytical linear-model result to hardware.
- **Robotics**. Retrieve comparable Panda stalls or Go2 disagreements only when robot, backend, units, controller revision and scenario are identified. Label simulation evidence explicitly. Keep alternative commands separate from observed outcomes.

## Proposed CLI, unavailable today

```sh
aetheris recall benchmark --workspace . --cases cases.jsonl
aetheris recall index --workspace . --run runs/example --dry-run
aetheris recall index --workspace . --run runs/example
aetheris recall search --workspace . --query "candidate failed eligibility" --tokens 400
aetheris recall explain --workspace . --id RECORD_ID
aetheris recall maintain --workspace . --dry-run
```

**Recommended first PR** covers HP0 and the HP1 verification fixtures. The first useful deliverable is a reproducible comparison with an audit trail showing exactly which records were excluded and why. Keep the existing default hook path, minimal wheel smoke test and strict core isolation unchanged.
