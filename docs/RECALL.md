# Verified workspace recall

Use this optional CLI to find previous failures and repeated tool sequences in selected local Black Box runs. There is no hook, HTTP service, automatic workspace scan, skill registration, agent prompt injection or background maintenance. An operator review changes only recall visibility. Policy decisions, robot actuation and model activation remain independent.

## Quick start

Install `pip install -e ".[recall]"` in the repository for Black Box verification. It requires Pydantic 2.6 or newer. The lexical benchmark and outcome analyzer use the standard library. All paths after --run and --cases are relative to the explicit workspace unless absolute and contained within it.

```sh
aetheris recall benchmark --workspace . --cases docs/RECALL_CASES.jsonl
aetheris recall index --workspace . --run runs/example --dry-run
aetheris recall index --workspace . --run runs/example
aetheris recall search --workspace . --query "candidate eligibility failed" --tokens 400
aetheris recall explain --workspace . --id RECORD_ID
aetheris recall maintain --workspace . --dry-run
```

Replace runs/example with a completed or failed Recorder directory containing events.jsonl and manifest.json. For a world evaluation use the registry's runs/RUN directory. Use the record ID from hits for explain and review. Repeat index for each run. A dry run verifies and counts the source without opening the recall database. Duplicate workspace identities and capacity are checked on actual import. A workspace must have an index before search.

## Evidence and trust

The disposable SQLite database is in `.aetheris/recall/recall.db`. Writers use core.runtime_paths.file_lock and transactionally replace one run. The database is bound to the canonical workspace path. The current caps are 2,000 projections per run and 50,000 per workspace. Keep this directory private. It contains summaries, event references and local review history.

Import verifies a snapshot of the event chain, run boundaries and referenced SHA-256 blobs. Closed resumed runs (`run.start ... run.end -> run.start ... run.end`) and a judge decision following `run.end` are allowed; unclosed resumed segments and unexpected post-`run.end` events are rejected. Recomputed evolution verdicts require bound evidence. Failure signatures group occurrences. Event hashes identify evidence. Unmatched index entries are counted as quarantined and never projected. A malformed run yields a bounded reason. The source log, blob store and failure index are never updated by recall.

The CLI only projects selected fields. Known credentials are scrubbed. Avoid sensitive source summaries since pattern-based redaction is imperfect. Repeated successful tool sequences are recomputed from events and stay procedure candidates. A run-level decision cannot approve them. A supported_fix link requires an accepted evolution evaluation and a later artifact-backed judge report with passed true, fix_outcome succeeded and matching failure_event_hash, subject, revision and split, and records `evidence_level` (`"local_test"` when `split` is absent, `"declared_split"` when a 64-hex `split` digest is declared without an attached split blob, or `"dataset_split"` when a verified `split` blob is attached). Without these fields there is no supported fix claim. A world failure indicates ineligibility only. Inspect the cited report to distinguish sparse data from poor performance.

Search revalidates the source and recomputes each returned projection once per source per query. Changes to the log, missing blobs and archived sources hide stale answers and are excluded before applying the 128-candidate cap. This conservative implementation can be expensive on large logs. The benchmark measures ranking and packing only. A hash chain alone cannot authenticate an untrusted author or detect replacement of all inputs before first import. Use trusted local workspaces and retain trusted evidence heads independently.

Search accepts a full signature or a text query. It normalizes identifiers and uses SQLite FTS5 with Porter stemming and BM25 when available. Without FTS5 it reports the substring backend. Up to 128 ranked candidates are considered after scope and visibility filtering. Use --robot, --backend, --scenario, --units and --controller-revision for exact matches on recorded scalar metadata. Missing metadata fails a requested filter. Unfiltered search is for discovery. Do not compare unlike robot configurations.

The context field contains untrusted data in a nonce frame. Budget estimates round UTF-8 bytes up to four bytes per token, including framing and record IDs. They are estimates, not tokenizer guarantees. Oversized hits are skipped. The JSON diagnostics and provenance in hits are outside that budget. Keep them out of model prompts. Repeated identical signature and summary pairs occupy one result. Explain lists related occurrence IDs.

## Human review and retention

```sh
aetheris recall review --workspace . --id RECORD_ID --action approved
aetheris recall search --workspace . --query "lock" --approved
aetheris recall review --workspace . --id RECORD_ID --action expire --until UNIX_SECONDS
aetheris recall review --workspace . --id RECORD_ID --action superseded --successor NEW_ID
aetheris recall review --workspace . --id RECORD_ID --action revoked
aetheris recall review --workspace . --id RECORD_ID --action verified
aetheris recall maintain --workspace . --apply
```

Verified means the occurrence was checked. Approved means the operator selected it for reviewed recall. The verified action clears local approval, expiry, revocation or supersession. Reviews are tied to the source head and kept separately in reviews.json across database rebuilds. They assume a trusted local operator. Changed evidence requires fresh review. Supersession requires an approved, newer record with matching kind, subject, explicit revision, split and scope. Conflicting records otherwise remain visible. Expiry hides projections. Maintenance defaults to a preview. Applying it removes stale source projections only. No source deletion occurs.

## Measurement

[Cases](RECALL_CASES.jsonl) are deliberately synthetic, including world, robotics and FailureDB vocabulary. Each document line has id, signature and body. Each query line has query, family, optional known signature and expected earlier IDs. An empty expected list means no answer. Use independent labels and chronological ordering within one workspace when preparing a real replay. The comparison implements the FailureDB substring rule on the same restricted display text and uses insertion order for recency. It does not expose raw detail.

[Local pilot](RECALL_PILOT.json) used 15 documents, 23 answerable queries and six negative queries. Only five queries supplied known signatures.

| Method | Relevant result in top five | False recalls on negatives |
|---|---:|---:|
| Supplied signature only | 5/23 | 0/6 |
| Whole-query substring | 2/23 | 0/6 |
| Normalized FTS5 | 17/23 | 2/6 |
| Signature when supplied, otherwise FTS5 | 17/23 | 2/6 |
| Source n-gram vectors at 0.20 | 17/23 | 2/6 |
| Source n-gram vectors at 0.35 | 16/23 | 1/6 |
| Source n-gram vectors at 0.50 | 12/23 | 0/6 |

The separate vector probe used the original NgramHashingEmbedder defaults, full corpus dot products, top five at or above the specified threshold, and no budget truncation. No vector runtime was added. This small pilot cannot establish field utility, latency on real logs or the benefit of hybrid ranking. Revisit only if real replay identifies missed cases and held-out comparisons improve the tradeoff.

## Descriptive and registered trials

`aetheris recall trial --workspace . --cases outcomes.jsonl` is descriptive. Each row has unique id, family, booleans baseline and recall for success, critical and scope_violation flags, and nonnegative integer baseline_tokens and recall_tokens. The result always includes `verified=false`, `review_candidate=false` and `verdict=DESCRIPTIVE`. This also applies to direct calls to `recall.benchmark.paired(rows)`. Caller-provided family names cannot establish independent evidence.

For formal screening, register a fixed plan before running the experiment. Then use `aetheris recall trial --workspace . --plan-id PLAN_ID --cases evidence.jsonl`. Each evidence row points to one closed Black Box judge run by run, run_id and head. Reserve before judging. This command previews the supplied set against all reservations. Only lab trial finalize closes the plan. See the [experiment guide](TRIALS.md) for task identity, budgets, outcome collection and review rules. No result activates a model or changes recall settings.

The [original design](HIPPOCAMPUS_INTEGRATION_PLAN.md), [source hashes](HIPPOCAMPUS_SOURCE.json) and [original MIT license](../aetheris_microbrains/recall/NOTICE.md) document provenance. The integration adapts the retrieval, budget and evaluation concepts to Microbrains' existing evidence model.
