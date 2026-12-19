# From verified incidents to regression tests

See the [incident review guide](INCIDENT_REVIEW.md) for implemented commands, replay boundaries and remaining field validation.

Proposal for Microbrains at `f1231e2`. Reviewed the local `G:\immunesystem` 0.1.0 tree on 2026-12-19. All commands below are proposed interfaces unless marked existing.

## Recommendation

Build a read-only incident review workflow in Black Box. Start with one question an operator cannot easily answer today. **Did a recalled item influence an action, which exact revision was involved, and can we reproduce the problem after a fix?** A matching phrase alone cannot answer it. The first deliverable should reconstruct a verified sequence, show missing links and turn a confirmed case into a regression fixture.

Keep the existing policy engine, model approval process and robotics controller authoritative. No new daemon, hook write, network dependency, automatic quarantine, policy edit, rollback or robot command. Use the existing Black Box extra. Preserve all 146 stdlib core modules and the minimal installation. The local project is useful as a design and fixture source. It need not become a package dependency.

## What I verified

| Local check | Result | Design consequence |
|---|---|---|
| Immune System tests, Python 3.10, cache disabled | 76 passed | Useful development starting point |
| Source red-team suite | 9 of 9 expected detections, 0 of 7 benign cases flagged | Small synthetic corpus. I also ran every default detector across all seven benign cases and observed no findings |
| Existing Microbrains Black Box red-team suite | 8 of 8 expected detections | Retain these controls. The two suites overlap |
| Temporary Microbrains Recorder run containing one failure | Recall verified and indexed one item. The source memory reader returned zero | Its Hippocampus query expects a memories table. Use Recall's own evidence and review path |
| Malformed final JSONL line appended to the disposable run | Source reader returned three events both times. Recall quarantined the damaged input | A partial scan must never appear clean |
| Synthetic critical finding, confidence 0.01, suggested HALT | Source triage returned score 0.01 and HALT with human review required | Cap each recommendation before aggregation. This test did not halt anything |

These are local compatibility checks. They establish no production detection rate. The [previous cycle](MIXBRAINS_RESULTS.md) already introduced separate review and publication decisions. Preserve that separation.

## What to reuse

| Source in src/immunesystem | Destination in aetheris_microbrains | Adaptation |
|---|---|---|
| sensors.py, schemas.py | evidence_snapshot.py, blackbox/events.py, recall/evidence.py | Normalize verified input in the lab. Keep authority fields outside event payloads |
| detectors/rules.py, anomaly.py | blackbox/judge/detectors.py, blackbox/budget_guard.py | Keep existing test tampering, evaluation bypass, retry storm and resource abuse detectors. Add missing fixtures, per-unit budgets and bounded retry windows |
| detectors/canary.py, consistency.py | recall/store.py, blackbox/judge | Trace synthetic markers and contradictory scoped claims |
| detectors/provenance.py | recall/evidence.py, model_registry.py, trials/registry.py | Check cited evidence and correlate a specific publication with later outcomes |
| triage.py, incidents.py, response.py | blackbox/cli.py and Black Box workspace storage | Group independent occurrences, preserve review history, propose reversible actions |
| vaccines.py, redteam.py | blackbox/judge/redteam.py and tests | Reviewed data fixtures with paired benign controls and exact assertions |

If implementation later imports source material, record its paths and hashes and retain applicable attribution. No source files or archived recommendations were copied into this proposal.

## IS1 · P0 · Verified scan and coverage report

Extend the existing Black Box CLI with `aetheris blackbox incidents scan --workspace . --run RUN --json`. Keep scans read-only. Add an explicit recording action later. Reuse snapshot verification on closed and correctly resumed runs. Never parse events.jsonl a second way. Do not query a foreign SQLite schema or treat an index row as proof.

1. Reuse the current event type, detector protocol and findings. An enriched report carries workspace identity, source head, run ID, event hashes, sequence interval, detector version, target type and ID, revision and evidence quality. Preserve the existing judge verdict unchanged.
2. Resolve recalled items through the workspace owner check, source verification and review history. A valid chain establishes consistency. A claim of independent approval still requires the corresponding trusted reviewer evidence. Keep declared roles distinct from verified authority.
3. Keep actor, kind, timestamps, sequence and references in a separate envelope. Bound text, depth, events and bytes. Use allowlisted evidence and digests for sensitive values. Never store raw secrets, prompts, arbitrary local paths or full canary values in reports.
4. Report expected, scanned, excluded, invalid, truncated and unsupported inputs per source and detector. Return separate coverage and findings fields. Exit 0 for a complete clean scan, 1 for complete findings, 2 for incomplete or invalid evidence. Preserve valid findings in partial reports.

**Exit tests.** Clean, missing, damaged, resumed, open and foreign-workspace runs. Include a malformed line, missing referenced blob, detector exception, colliding payload field and unreadable index. A repeated scan returns the same substantive report and changes no source. Even an empty valid run must distinguish zero eligible observations from a passed check.

## IS2 · P0 · Incident identity and proportional recommendations

The source CLI aggregates all findings from one scan. Split by causal target before scoring. A retry in one run must never raise the recommended response for a memory in another.

- Use a stable pattern ID over workspace, detector family, typed target and normalized reason code. Keep display text and timestamps out of it. Derive a separate occurrence ID from the pattern, source run, affected revision and sorted triggering event hashes. Keep scan head and detector version as observation metadata. A resumed run with unchanged evidence must not increase recurrence.
- Store explicit decisions as append-only receipts. Reuse the existing workspace lock and atomic-write conventions. SQLite is a rebuildable projection. Recheck the target head under the lock. Preserve original evidence references, first and last occurrence, independent run count and reviewer rationale. Do not silently drop prior findings when rules change.
- Maintain independent review state (open, confirmed, dismissed, resolved, reopened) and action state (none, recommended, applied, reverted, failed). A new occurrence can reopen a resolved pattern. A changed revision requires a fresh decision. Expire dismissals and scope them to a detector version and target.
- Cap recommendations per finding. A weak heuristic can record or flag. A corroborated, target-bound finding can request human review of quarantine or rollback. Treat severity and confidence from the same observation together. Scores are prioritization hints, never calibrated probabilities or authority. Repeated copies of one observation add no weight. No HALT output file.

**Exit tests.** Scan twice, replay after resume, race two recorders on Windows and rebuild the projection. One occurrence remains one occurrence. Mix a low-confidence critical suggestion with an unrelated high-confidence warning and verify neither gains authority. A crash between receipt and index writes must recover without double-counting.

## IS3 · P1 · Five detector families

| Detector | Positive case | Required negative control |
|---|---|---|
| Instruction-like memory | An unreviewed item contains an instruction aimed at changing agent behavior | Quoted diagnostic text, documentation and tests about such instructions |
| Canary propagation | A synthetic marker crosses from a seeded test item into a downstream output or proposed action outside its allowed scope | The original seed, the audit report, a citation and intentional fixture echo |
| Provenance mismatch | A promoted claim cites an unrelated revision, expired approval or missing supporting event | A valid supersession retaining the old record for audit |
| Contradictory claims | Simultaneously valid mutually exclusive values for the same subject, predicate, scope, revision and units | Updated facts, different environments, incomparable units, superseded conclusions |
| Post-change regression | A published revision fails a pinned control and the same revision remains active after the declared review window | Rejected candidate never published, completed rollback, unrelated later failure |

Start with provenance and post-change checks because structured evidence already exists. Join model publication intent, completion and observed active manifest. A rollback recommendation by itself proves neither publication nor regression. Use sealed trial results only after terminal verification. Never turn previews into early performance feedback.

Canaries belong in disposable fixtures only. Track seeded, retrieved, emitted, proposed and executed as separate observations. Without a recorded link, return unknown propagation. Distinguish exact marker presence from a claim that the marker caused an action. Use Unicode-aware English and Russian controls for memory text. Scope and index structured claims before comparison. Cap work per group and disclose truncation. Text similarity alone can only flag.

For retry and budget refinements, partition by workspace, run, tool, normalized signature and time window. Distinguish failed attempts from successful polling. Reconcile amounts by unique charge and unit, including retries. Compare against declared limits. Missing telemetry remains unknown.

## IS4 · P1 · Confirmed incidents become regression fixtures

Use the source's most valuable idea with a stronger replay contract. Add `incidents confirm`, `incidents export-case` and `incidents replay`. Export only confirmed, operator-reviewed incidents. Write bounded, schema-validated JSON and use a fixed test runner. Never interpolate incident text into executable Python.

Each fixture pins the affected component, sanitized minimal evidence, required detectors, expected reason codes, target, response ceiling, a paired benign control and a reproduction command. Preserve the exact triggering events across long histories. Include the detector configuration required to replay a synthetic marker. Keep raw source digests locally if unsuitable for publication.

Require two separate assertions. Detector replay must reproduce every required finding on the bad fixture and avoid a finding on the benign control. Behavior replay must show the corrected component handles the original failure while preserving legitimate behavior. An unrelated detector firing cannot satisfy either test. Missing detectors, missing evidence and truncated required context produce an explicit incomplete result that fails required CI checks.

Run the full detector-by-case matrix. Report per-detector misses, cross-triggering, false flags, incorrect high-impact recommendations, unscannable inputs and latency. Preserve all eight existing detections and adapt the nine source scenarios after deduplication. Use the seven source benign examples only for development. Freeze a separate holdout before tuning. For a proposed ceiling of 1% false high-impact recommendations, zero events in 300 independent benign cases yields a one-sided 95% upper bound just below 1% under the binomial assumption. Correlated duplicates do not qualify. Stay advisory if evidence is insufficient.

## IS5 · P2 · Operator workflow and evidence of benefit

Add a read-only incident summary to operator_overview.py on request. Show current revision, coverage gaps, outstanding reviews, affected targets and the exact existing action available. Use Recall's approved, revoked, verified, superseded and expiry controls with their current semantics. In particular, expiry is not a temporary quarantine that automatically restores visibility. Never rewrite a source event. Require an operator to choose a reversal explicitly.

For model changes, preserve both approval scopes, expected active revision and publication reconciliation. A recommendation carries no publication credential. For robotics, inspect offline replay and simulator provenance only. The existing Go2 damping versus zero-effort difference is a useful benign control for intentional policy differences. A changed simulator backend cannot by itself establish a physical regression.

Measure utility with a separate sealed comparison of ordinary retrieval against operator-reviewed incident annotations under identical context and time limits. Track successful repairs, repeated failures, good evidence wrongly suppressed, abstention, review time and total costs. Keep development cases out of confirmation. Preserve the existing minimum of 30 independent families and the preregistered power requirement. No field benefit claim from synthetic detector tests.

## Delivery order

1. Ship IS1 plus the corruption and schema compatibility fixtures. Stop if incomplete evidence can appear clean.
2. Ship IS2 and the provenance and publication checks from IS3. Keep the system read-only apart from explicit local review receipts.
3. Build IS4 with one confirmed end-to-end fixture before expanding heuristic detectors. Use the benign matrix to decide which remaining IS3 checks earn inclusion.
4. Add IS5 only after repeatable replay, operator review and a measured false-positive budget. Defer autonomous responses indefinitely.

Verify Windows locking and interruption, optional dependency isolation, existing Black Box, Recall, trial, model and robotics tests, strict core verification, dead-module lint and documentation counts. Reuse existing lab modules where practical. Do not add a competing policy engine or an always-on observer.
