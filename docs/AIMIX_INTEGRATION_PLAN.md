# Aimix integration proposal for Microbrains

Historical proposal. See the [implemented trial and coverage guide](TRIALS.md) and [pilot data](AIMIX_PILOT.json).



**Recommendation** Adopt the experiment safeguards from Aimix and adapt its diversity archive for robotics. Start with a concrete weakness in recall trials. Today a caller can supply 30 family names without evidence of 30 independent tasks. Fix that before expanding the optimizer.

Reviewed the local GRS Stack 0.1.0 at G:/aimix against Microbrains `4d26262`. Aimix lists Microbrains among its source projects. Keep one implementation of the policy gate, evidence log, budget system and rollback mechanism. The source declares Python 3.10+, no third-party runtime dependencies and MIT, copyright 2026 GRS Stack contributors. Before porting code, hash the selected sources and tests, preserve the original license and check any inherited module notices.

## Direct checks

Ran 112 tests successfully in a temporary copy with Python 3.10. Selection comprised grs_eval, grs_harness, grs_kernel and terrarium/tests/test_archive.py. The gate, remaining demo tests and servers were outside this run. The following separate probes used synthetic inputs and temporary files.

| Probe | Observed behavior | Required change |
|---|---|---|
| Aimix HarnessOptimizer.compare with a deterministic winner and the same seed repeated 100 times | Counted 100 wins, p about 1.58e-30 and promoted | Count unique experimental units. Repeated execution measures variability within a unit. |
| Microbrains recall.benchmark.paired with 30 different IDs and family names, the same extra seed field and identical successful outcomes | Returned 30 families, interval [1, 1] and review_candidate true | The current descriptive analyzer trusts caller labels and ignores seed. It cannot certify independence. Preserve summary use and distinguish verified review evidence. |
| Aimix PreregRegistry.decide on an empty registry with 100 successes out of 100 | Registered at decision time and returned promote | Require a sealed plan before collecting review evidence. |
| Two PreregRegistry instances opened before either wrote, then each registered a distinct plan | Only the second entry remained on disk | Use a locked transaction and an append-only decision history. |
| AlphaSpendingPlan with min_trials 100, final look 5 and ten observations | Returned continue after the last scheduled look | Close as inconclusive. Keep fixed-horizon evaluation first. |

Reusing a seed across genuinely distinct tasks can be legitimate. The Microbrains probe demonstrates missing provenance checks. It does not show that previous real trials contained duplicate tasks or that any model was activated.

## What to absorb

| Aimix source | Microbrains destination | Decision |
|---|---|---|
| grs_eval/prereg.py, lanes.py, persistence.py, ledger.py | Shared offline trial records under the existing lab CLI | Adopt frozen plans, explicit evidence scope and one terminal result. Replace persistence. |
| grs_eval/baselines.py, funnel.py, stats.py | [Recall evaluation](../aetheris_microbrains/recall/benchmark.py), [shadow trials](../aetheris_microbrains/r30_shadow.py), [world comparisons](../aetheris_microbrains/world/experiment.py) | Match budgets and account for every attempted unit. Keep task-specific scoring. |
| terrarium/archive.py | [Robotics simulation](../aetheris_microbrains/world/simulation.py) | Adapt the cell archive into a coverage report for distinct scenarios and reproducible failures. |
| grs_harness/ledger.py, surface.py, optimize.py | Read-only prioritization and bounded offline tuning | Conditional on observed demand. Freeze the model and change one allowlisted configuration at a time. |
| grs_kernel/gauntlet.py, promote.py, deploy.py | [Black Box verdicts](../aetheris_microbrains/blackbox/verdicts.py), [world registry](../aetheris_microbrains/world/registry.py) | Borrow regression replay and separate capability from safety. Keep operator-controlled activation and rollback. |
| grs_gate, kernel loop, daemon, HTTP servers, demo UI | Existing policy, CLI and simulation infrastructure | Exclude. A second gate would create conflicting decisions and duplicate maintenance. |

## AM1. Bind recall trials to real experimental units

**First PR.** Extend the existing recall trial command and add a small stdlib lab module. The current [recall pilot](RECALL_PILOT.json) stays exploratory. Its synthetic retrieval labels cannot supply field outcomes.

1. Freeze a plan before running either arm. Include workspace identity, task manifest digest, hypothesis, candidate and baseline revisions, scorer version, direction, minimum effect, unit and family definitions, evidence cutoff, token and time caps, stopping rule and critical regressions. Use a canonical digest with finite JSON numbers only.
2. Build the sampling frame from reviewed task inputs. Bind each unit to the task artifact digest, environment revision and scenario identity. Derive family membership from the frozen manifest. Reject one task assigned to two families. Pair the same reset seed across arms. Group repeated executions of a task within its family. Exclude answer labels and future fixes from the retrieval snapshot.
3. Accept outcomes only for expected units and matching arms. Bind every outcome to the plan digest, run ID, event hash and result artifact digest. Verify the same immutable log snapshot and blobs before scoring. Reuse Black Box verification and the snapshot pattern in [recall evidence](../aetheris_microbrains/recall/evidence.py). Avoid importing the recall index into the general trial layer.
4. Retain the current JSONL command for exploratory comparisons. Return an explicit unverified status for unbound inputs and prevent those results from qualifying for formal review. Document the compatibility change to review_candidate and update its tests. A registered plan alone does not establish a trusted timestamp or independence.
5. Freeze one terminal result per plan. Require at least the existing 30 independent families for recall, a paired family interval above the predeclared minimum gain and zero critical or scope violations. Missing pairs or uncertain eligibility produce INCONCLUSIVE. Record harmful regressions individually even when average lift is positive.

**Exit tests** Reproduce both repeated-input probes, swapped arms, changed family labels, legitimate paired seeds, multiple runs of one task, changed scorer, missing evidence and a future label. An unregistered result can produce a descriptive report only. Existing search, review and hook behavior must stay unchanged.

## AM2. Share experiment accounting across labs

Use a workspace-scoped SQLite trial index with [file_lock](../aetheris_microbrains/core/runtime_paths.py), BEGIN IMMEDIATE and unique constraints on plan identity, arm attempts and terminal decisions. Keep original input and report artifacts in Black Box. Rebuild the index from verified events and detect incomplete commits after interruption. Never let a cached index confer authority.

- **Development** permits exploratory sweeps and records every attempt and cost.
- **Confirmation** freezes one candidate and a disjoint held-out manifest before outcomes. A fixed seed by itself does not create a holdout.
- **Release review** requires explicit operator selection and a fresh evidence scope. A favorable evaluation never writes an active pointer.
- **Accounting** reconciles expected, attempted, complete, failed, timed out, stale, unsupported and missing units by identity. Require mutually exclusive dispositions at each stage. A decreasing sequence of totals can still hide swapped IDs. Reuse [Black Box budgets](../aetheris_microbrains/blackbox/budget.py) for cost accounting. No extra synchronous hook writes.

Attach the plan digest to existing [R30 trial identities](../aetheris_microbrains/r30_shadow.py) for new trials only. Preserve [R31 cluster scoring](../aetheris_microbrains/r31_stats.py) and [world episode comparisons](../aetheris_microbrains/world/experiment.py). For binary paired outcomes, an exact discordant-pair test is useful when units are independent. Retain paired magnitude estimates for continuous errors. Do not copy the optimizer's practice of testing many challengers on the same confirmation cases and selecting the best passing result.

Defer sequential decisions. Aimix sequential.py computes both cumulative and incremental spending and uses the cumulative value for each pointwise bound. Require a separately validated repeated-look procedure, immutable look schedule and null simulations before enabling early success. Until then interim reports are descriptive.

**Exit tests** Two Windows processes registering separate plans preserve both. Simultaneous conflicting decisions yield one terminal record. Replay is idempotent. Test exhausted budgets, interrupted writes, invalid numeric values and equal totals with different unit IDs.

## AM3. Robotics scenario coverage

This can run alongside AM2 once AM1 defines unit identity. Use the MAP-Elites idea of retaining representatives in a grid. Start with recorded simulations. No genome, evolutionary controller or hardware adapter is needed.

| Robot | Predeclared scenario axes | Outcomes retained separately |
|---|---|---|
| Panda | Initial joint offset band, disturbance schedule, backend | Waypoint completion, stalls, warning lead, false alarms, interventions and clearance |
| Go2 | Disturbance schedule, packet delay band, backend | First disagreement tick, torque differences, stale observations, falls and matched-input errors |

Only populate axes actually captured by the fixture. Add a versioned scenario descriptor before using new delay or disturbance bands. Reject invalid or out-of-range values instead of silently clamping them into edge cells as the source archive does. Define feasible cells in the manifest and report unknown and unsupported cells separately. Cell coverage is not a safety certificate.

Store references to a representative passing trace and the most severe failure per occupied cell, with deterministic tie-breaking by trace digest. Preserve all original runs and counts. Use independent simulator branches from the same initial conditions for alternative actions. A difference between stack and harness is diagnostic until a matched-input comparison explains it.

**Exit tests** Replay the 120-step Go2 fixture with the first difference at tick 21, 29 action differences and 23 intervention disagreements. Preserve the Panda stationary control and healthy/disturbed traces. Duplicate runs cannot increase coverage. Compare equal simulation budgets against random scenario selection and report unique reproducible failures on held-out families. Stop at a coverage report if adaptive sampling provides no measurable benefit.

## AM4. Prioritize improvements and rehearse regressions

Use observed task volume times measured error rate as a transparent starting point for prioritization. Display sample count, uncertainty, missing demand and estimated cost alongside it. Keep rare critical failures in a separate mandatory review queue. Reject dependency cycles and double-counted prerequisites. Never treat missing data as zero competence.

Pilot one editable surface in recall, such as token budget or lexical normalization. Use typed allowlists, range validation and a fixed training corpus. Exclude policy code, trust flags, gate thresholds, evaluation labels and hardware controls. Compare with the strongest simpler baseline. Use the existing [world registry](../aetheris_microbrains/world/registry.py) only for world models. Recall settings remain operator-selected.

Before recommending a change, replay known failures, workspace boundaries, redaction, stale evidence and rollback fixtures. Report capability gain and safety status separately. Any safety regression or missing mandatory check blocks the recommendation. Do not add a self-editing loop, automatic deployment or an LLM veto.

## Proposed commands and delivery checks

These commands illustrate the proposed interface. They are not implemented by this review.

```sh
aetheris lab trial register --workspace . --plan plan.json
aetheris recall trial --workspace . --plan-id PLAN_ID --cases outcomes.jsonl
aetheris lab trial explain --workspace . --plan-id PLAN_ID
aetheris world coverage --manifest split.json --scenario go2
```

Register new modules in core/packaging_manifest.py. Keep the trial layer independent of NumPy and defer optional robotics imports. Run minimal-install and Windows process tests, scripts/dead_modules_lint.py --include-experimental, verify-core --strict and scripts/sync_docs_counts.py --write. Verify wheel contents and original MIT notice for copied code.

**Delivery recommendation** Land AM1 first. Run AM2 and the read-only AM3 coverage report next. Proceed to AM4 only after measured failures justify a specific experiment. No change to R35/R36 evidence requirements or live admission is proposed.
