# Microbrains development proposal after 779f7e1

See [implementation results and migration instructions](MIXBRAINS_RESULTS.md).

Reviewed 2026-12-19 against the local Mixbrains 0.1.0 tree. All 93 source tests passed locally on Python 3.10. This is a design proposal. No runtime code, package dependency or release permission is imported.

## Decision

Start with metric direction and a read-only review of one specialist revision. The operator should be able to answer three questions from one report. What improved against which baseline? Which safety checks still block this revision? Which exact change has a human approved? Run the historical repair study and Go2 experiments independently while building that report.

Mixbrains already synthesizes several Microbrains subsystems. Its main contribution is the way it connects them. Keep the existing stores authoritative.

| Source under src/mixbrains | Microbrains destination | Decision |
|---|---|---|
| evaluate/gates.py, calibration.py | blackbox/judge/gates.py, world/registry.py | Explicit metric semantics and calibration diagnostics |
| evaluate/ledger.py, govern/promote.py, registry.py | model_registry.py, trials/registry.py, operator_overview.py | Separate maturity, safety and exact-purpose evidence |
| govern/gauntlet.py, constitution.py, council.py, loop.py | core/policy_governance.py, runtime_probe.py, fleet_cli.py | Replay a candidate in isolation and record each failed stage |
| evaluate/prereg.py, stats.py, sequential.py | trials/study.py, trials/registry.py | Account for repeated hypotheses while retaining sealed finalization |
| memory/failures.py, budget.py | blackbox/failuredb, blackbox/budget_guard.py, recall, trials | Test whether previous unsuccessful repairs help under equal budgets |
| model/lifecycle.py, sim2real.py, planning.py | world/registry.py, world/sim2real.py, world/replay.py | Measure transfer and abstention on held-out episodes |
| contract, evidence, gate, runtime | Black Box, evidence_snapshot.py, existing host adapters and doctor | Reuse existing implementations and add conformance tests |

## PR 1. Make comparisons unambiguous

I ran both GateGraph implementations with max_regression=0 and no floor. Each implements one convention. This is a generic evaluator test. It does not show that the world registry currently accepts a worse model.

| Baseline to candidate | Black Box | Mixbrains | Required in new profile |
|---|---|---|---|
| RMSE 1 to 2 | accept | reject | reject |
| Accuracy 0.8 to 0.9 | accept | reject | accept |

Add a versioned strict profile to the existing Black Box evaluator. Each rule declares a unique ID, metric, unit, direction, baseline requirement, absolute tolerance in that unit and optional floor or ceiling. Define deterioration as baseline minus candidate for higher-is-better and candidate minus baseline for lower-is-better. Equality at the limit passes. Require at least one effective check. Reject unknown versions, duplicate IDs, missing required baselines, booleans, nonfinite numbers, negative tolerances and unit mismatches. Distinguish invalid inputs from a measured regression. Both block review.

Keep v1 behavior for existing specs and receipts. Show the legacy convention when replaying them. Never silently reinterpret a score or infer direction from a name. Start in report-only mode alongside world/registry.eligible and model_registry.shadow. Preserve their sample, independence, confidence interval, coverage and calibration requirements. General metric checks alone cannot replace these.

**Exit test.** Both examples above, exact equality, absent metrics, NaN, infinity, empty rules and historical fixtures pass their expected outcomes. Compare the new report against the existing conditioned pilot. Investigate every disagreement before using a new check in an approval path.

## PR 2. Review one exact revision

Extend the existing models CLI with a proposed read-only review action. Show the same summary in doctor --overview on explicit request. Start with one local specialist and its champion. Keep per-model maturity names and display safety independently as unreviewed, clear, review required or blocked. Missing evidence starts unreviewed. A better score cannot clear a block.

1. Resolve the candidate, parent, weights, feature encoder, calibration, policy, environment, test corpus and gate profile to full digests. Include the protocol version and workspace identity. Bind any sealed trial by plan ID and terminal receipt digest. Show missing inputs by name.
2. Derive a deterministic report from existing verified sources. Include sample counts, paired deltas, per-rule outcomes, reviewer identity, outstanding checks and rollback revision. Store only references and digests for sensitive evidence. A digest identifies content. Operator approval needs a separately authenticated action.
3. Separate evaluation, promotion review and release approval. A trial lane identifies how data was collected. It grants no permission. A confirmation result may support a review. Release needs a distinct operator decision bound to the exact artifact and target. Mixbrains authorize(subject, scope) is too broad for revision changes.
4. Recompute the decision when inputs change. Reject expired, revoked, superseded or mismatched approval. Preserve negative results and superseding records. A safety block before reservation costs no attempt. Once reserved, existing retry, cost and terminal rules continue to apply.

**Exit test.** An approval for revision A cannot approve B under the same name. Changing one calibration byte, switching workspace, rotating the champion, revoking approval or replaying a development receipt blocks eligibility. Repeated reads produce identical decisions without writes. Legacy artifacts remain inspectable.

## PR 3. Verify changes before publication

Use the Mixbrains staged review pattern on the existing explicit models promote path first. Keep policy review separate. The policy evaluator already has built-in probes and regression replay.

- Freeze the current manifest and a candidate snapshot. Validate artifact identity and calibration. Run holdout comparison and replay known failures plus benign controls. Require zero new critical misses. Predeclare acceptable false positives, abstentions, latency and resource cost.
- Run relevant host fixtures through runtime_probe with the candidate explicitly loaded. Record the observed revision in each worker. A worker that loads the incumbent cannot attest to the candidate. Treat absent required adapters as incomplete. Optional adapters remain visibly skipped.
- Emit ordered results with pass, fail, unavailable or skipped and a reason. Keep council feedback advisory. Malformed, duplicate, unavailable or abstaining reviews cannot count as affirmative votes. No model vote overrides deterministic checks.
- On explicit publication, reuse model_registry.promote and core/runtime_paths.file_lock. Recheck the champion, candidate and approval under the publication lock. Stage immutable artifacts and atomically replace the active manifest last. Record intent and completion so interruption can be reconciled against the actual manifest. Protect rollback against concurrent replacement by another operator.

**Exit test.** Inject failure after each stage, race two publishers on Windows and Linux, interrupt before and after the manifest switch, and retry. Readers must see one complete revision. A rejected candidate leaves the active bytes unchanged. Rollback restores the intended version without overwriting an intervening change. No automatic deployment or live policy mutation.

## PR 4. Measure learning from failed repairs

Start collecting cases immediately. FailureDB already records attempted fixes. Test the incremental value of that history. Preserve the existing M2 substring versus FTS5 comparison as a distinct hypothesis.

**Development experiment.** Compare normalized FTS5 context with the same retriever plus a bounded summary of previously failed approaches. Include the attempted change category, observed test outcome and verified citation. Never suppress a repair solely because it failed elsewhere. Frame retrieved text as untrusted. Record which evidence displaced other context under the same cap.

Use only verified closed runs predating each cutoff. Exclude current-family material, future fixes, held-out tests and unverified outcomes. Fit any normalization and grouping rules before confirmation. Freeze solver, prompts, tool access, retry limits, seeds, token cap and wall time. Isolate arms and randomize order. Count every attempt including failures. Reuse Black Box budget checks and reconcile actual model, tool and retrieval usage by unique event ID. Missing model or tool charges invalidate efficiency claims.

**Primary outcome.** Paired repair success per independent family. Report wins, losses, ties, total families, absolute lift over all families, exact paired test, uncertainty, repeated failed attempts, regressions, time and cost. The source computes effect over discordant pairs. That answers a different question from population lift. For example, 4 wins and 1 loss in 100 families imply a 3 percentage point overall gain.

**Confirmation.** Use a fresh sealed plan only after at least 30 independent eligible families and the preregistered power requirement are met. Development cases receive no confirmation credit. Keep previews blind to lift. Freeze the hypothesis family and error budget before the first confirmation. For multiple planned comparisons use a fixed allocation whose sum is at most the family budget. Do not copy the source's repeated comparison of ordinary p-values with cumulative spending. Defer interim efficacy decisions pending a validated sequential protocol. Preserve v1 and v2 receipts without in-place migration.

**Stop.** If the history variant reduces repetition but fails the declared repair or cost criteria, report that narrower result and keep it optional. An underpowered or contaminated sample stays inconclusive.

## PR 5. Separate robotics admission, fallback and prediction

**Go2.** Extend the [existing replay](VERIFICATION_CYCLE.md) with a paired offline experiment. The seed-0 fixture has 16 damping versus zero-effort differences and 13 admission differences, including eight where two checks independently block admission. Preserve that fixture as a regression reference. Cross obstacle context and recovery dwell first, then compare fallback trajectories from identical initial states in closed-loop simulation. Open-loop replay only establishes command differences. Record minimum clearance, joint violations, peak torque change, stopping distance, recovery time and task progress. Report unavailable measurements explicitly. Zero command is not evidence of physical stopping.

**Forecasts.** Keep persistence, velocity, timer, conditioned linear and ensemble baselines. Test one residual predictor over the strongest simple predictor selected on development data. Use disjoint training, calibration and held-out trajectory families. Mixbrains train_and_register evaluates on its fitting dataset. Keep the stricter Microbrains split. Freeze horizons, disturbance regimes and abstention thresholds before evaluation.

Extend world/sim2real.py with actual horizon, units, sample counts, support overlap and provenance. The existing report uses h10 field names even with a configurable horizon. Retain the old reader. Reject empty, mismatched or unsupported comparisons. Report signed absolute error change per coordinate and relative change only above a declared denominator floor. Label analytical versus MuJoCo as cross-simulator. Reserve physical transfer claims for measured hardware traces.

**Exit test.** Compare warning lead against timer and velocity at equal coverage. Report false alarms, missed stalls, Brier score, calibration and interval coverage by regime. Include abstentions in end-to-end results with the fallback applied. Require strictly better median lead with no extra misses or false alarms and preserve existing registry checks. Drop the candidate if benefit disappears on held-out regimes. No model or planner receives actuator authority.

## Delivery and boundaries

| Order | Deliverable | Stop condition |
|---|---|---|
| 1 | Strict metric fixtures and legacy replay | Any silent change to existing decisions |
| 2 | One read-only specialist review | Cannot bind results to exact evaluated bytes |
| 3 | Operator-controlled publication tests | Stale approval, partial activation or rollback race |
| Parallel | Repair corpus audit and development comparison | Insufficient independent data for confirmation |
| Parallel | Go2 simulation and forecast report | Missing measurements or no incremental benefit |

Keep new analysis outside core. Preserve the stdlib-only installation, Windows locking and existing CLI contracts. Add import-boundary tests for optional ML and lab modules. Run minimal and Windows tests, verify-core --strict, dead-module lint including experimental modules and documentation count checks. No extra hook writes, second event store, new daemon, vector service, replacement policy engine or autonomous self-editing loop. If code is later ported, inventory source hashes and obtain the complete attribution notice. The inspected package metadata declares MIT and the folder has no standalone license file.
