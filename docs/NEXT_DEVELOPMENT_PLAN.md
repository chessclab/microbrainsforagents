# Microbrains next development cycle

Proposal against main at `e4a566d`. The milestones below are proposed work. They do not change current commands or authorize deployment.

## Decision

Fund three deliverables first. Make trial completion auditable, run one real coding-assistance study, and isolate the cause of the Go2 tick-21 disagreement. The first protects the conclusions of the second. The robotics work can proceed independently. Defer new runtime services, additional model families and new domain registrations until these experiments identify a specific unmet need.

## Findings behind the priorities

| Current evidence | Implication |
|---|---|
| In a temporary workspace I registered 30 synthetic families and recorded two complete judge runs for the same plan, one unfavorable and one favorable. Submitting only the favorable run returned REVIEW. | [Trial collection](../aetheris_microbrains/trials/registry.py) checks duplicates among submitted runs. It cannot detect an omitted run it was never told to expect. This is the first issue to address. |
| After a synthetic REVIEW, removing the event data left the historical decision visible in explain. Replaying the same submission failed with missing start. | This matches the [documented historical behavior](TRIALS.md). Show historical and currently verifiable status separately so an operator can tell the difference without resubmitting a decision. |
| The [recall pilot](RECALL_PILOT.json) found a relevant result for 17 of 23 answerable queries and returned hits on two of six negative queries. | Test whether the retrieved evidence actually helps a developer finish a task. Retrieval rank alone cannot answer this. |
| The [world pilot](WORLD_PILOT.json) favored linear forecasts in all three analytical settings. In the [coverage pilot](AIMIX_PILOT.json), balanced selection increased Go2 cell coverage without finding additional repeated failures. | Prioritize matched replay and task outcomes. Wider coverage and larger models have separate costs and benefits. |
| The development inventory has 35 routes. Strict static and generated conformance checks passed for 15. The other 20 routes report unsupported checks. | Extend validation of existing routes before expanding the catalog. |

## M1. Account for every experimental attempt

**Owner** [trials/registry.py](../aetheris_microbrains/trials/registry.py), [Black Box Recorder](../aetheris_microbrains/blackbox/recorder.py), [recall CLI](../aetheris_microbrains/recall/cli.py).

1. Add a versioned plan protocol. Before outcomes exist, reserve an attempt for each plan, task and arm, recording a unique attempt ID and expected judge run ID. Permit a run to cover many reservations. Serialize reservation and closure with the existing file_lock and append-only receipts. Refuse late registration of an already scored run.
2. Emit the reservation ID in result artifacts and budget event metadata. Join evidence to reservations by identity, not just totals. Reconcile all expected run heads and attempts on close. A crashed worker leaves a visible pending attempt. An omitted expected run makes the result incomplete.
3. Default confirmation to one attempt per arm. Permit retries only under a rule frozen in the plan, preserving failed attempts and charging all of them. A completed unfavorable result cannot be replaced. Disallow parallel plans that reuse confirmation tasks under another name in the same workspace.
4. Add a read-only preview showing missing pairs, unexpected evidence, duplicate arms, failed checks and remaining budget. Require explicit finalization in the new protocol. Preserve the existing one-terminal-decision rule. A preview must not reveal interim lift on a confirmation plan.
5. Keep historical receipts readable. Report historical verdict, live evidence status and protocol version separately. Never silently upgrade old results. Rehearsal must require current evidence under the new protocol. Provide a dry-run migration report without rewriting earlier decisions.

**Boundary** This addresses accidental omission and selective reporting within the managed workflow. A local operator can still run an experiment elsewhere or replace all local files. For cross-team release claims, optionally export the sealed plan and terminal receipt heads to an independently controlled store. Do not require a network service for local experiments.

**Exit tests** Reproduce the two-run probe in both orders. Exercise identical replay, interrupted reservation, two Windows processes claiming the same arm, stale artifacts, resumed runs, malformed costs and retries over budget. Historical explain must remain available when evidence has been archived. A missing or invalid source cannot produce a current review recommendation. No hook changes.

## M2. One usable workflow for coding failures

**Question** Does a developer resolve more previously unseen failures at the same time and token caps when given a cited prior example?

Build a narrow runner around [FailureDB](../aetheris_microbrains/blackbox/failuredb/db.py), [recall search](../aetheris_microbrains/recall/store.py) and the existing paired scorer. Use a disposable checkout of historical failures with independently runnable tests. Start with a handful of cases to debug the runner. Exclude them from confirmation.

- Freeze separate task input, withheld outcome and retrieval corpus manifests. Include only source runs available before each task. Enforce the cutoff in the runner. The current cutoff field alone does not filter retrieved documents. Reject a query's own result, future fixes, cross-workspace records and near-identical family leakage.
- Compare exact signature plus substring fallback with exact signature plus normalized FTS5. Keep the model revision, tool privileges, reset state, scoring tests, time and token caps equal. Randomize arm order and isolate caches. Retain blank answers and failed attempts.
- Primary endpoint is verified completion by the independent tests. Track regressions, irrelevant citations on negative cases, stale hits, added tokens, elapsed time and the cost of full source verification. Instrument the deployed search path because the existing in-memory benchmark omits verification.
- Use the existing minimum of 30 independent families as a floor. Estimate required sample size from development data, freeze the effect threshold before confirmation and report uncertainty. If insufficient independent cases exist, publish an inconclusive report. Keep manual lookup available.
- Optimize only after profiling. If source verification dominates, profile repeated projection work within each verified source and test a batch-query mode that pins one immutable snapshot for the batch. Require identical ordering, citations, invalidations and source checks. Consider an index-level redesign only if that comparison identifies avoidable work.

**Decision** Continue to read-only agent suggestions only after a positive registered result, no critical or scope violations and a clear regression rehearsal. Do not put recall in PreToolUse. Keep vector search deferred until error analysis identifies specific missed families.

## M3. Explain robot behavior with matched replay

**Owner** [HIL benchmark](../aetheris_microbrains/core/hil_robotics_bench.py), [simulation](../aetheris_microbrains/world/simulation.py), [coverage](../aetheris_microbrains/world/coverage.py) and the existing robo-replay CLI.

**Go2 first.** Preserve the 120-step seed-zero fixture. It currently shows the first difference at tick 21, 29 torque differences and 23 intervention disagreements. Export one trace per tick containing observation age, target, measured position and velocity, nominal torque, filtered torque, actual input, controller revision and reason codes. Where the two controllers require different inputs, show the difference explicitly and mark the comparison unmatched.

Replay identical inputs through both paths with fresh controller state. Vary one factor at a time in simulation, starting with timestamp policy, target versus measured state and control mode. Report the first stage where values diverge and retain a reproducible fixture. A differing action alone is a diagnostic observation. Physical outcome comparisons require independent simulator branches from the same initial conditions.

**Panda next.** Add a paired task scorecard comparing the existing controller and one candidate on the same initial offsets and disturbance schedules. Measure completion, time to waypoint, total stall duration, interventions, minimum clearance and violations. Include stationary and healthy controls. Compare early warnings with the timer and velocity baseline. Keep collision and joint-limit checks independently blocking even if progress improves.

**Forecast follow-up.** Repeat the fixed analytical pilot on MuJoCo using disjoint trajectory families. Report per-joint errors in physical units, warning lead, missed stalls, false alarms, interval coverage and CPU cost. Keep a linear baseline and the no-progress timer. Require an improvement in the predeclared task metric before trying more complex models. All work remains offline.

**Exit tests** Replaying a captured trace is deterministic. Every tick has a disposition. Duplicate traces do not inflate coverage. Disabled and recording-only runs have identical controller outputs. If the discrepancy remains unexplained, retain its trace and stop short of changing controller authority.

## M4. Make domain readiness actionable

Extend [domain_inventory](../aetheris_microbrains/core/domain_conformance.py) and the existing domains doctor command. Start with **mobility** for its connection to fleet replay and **browser** for its relevance to agent tooling. Both are currently routed with unsupported declarative checks. Confirm the adapter actually exercises the intended route before accepting evidence.

For each, define a bounded tool surface, required inputs, freshness and missing-data behavior, positive examples and boundary cases. Test the actual registered validator against independently authored cases as well as generated cases. Fail a deliberately weakened test double to demonstrate sensitivity. Never mark a domain simulated solely because a related robotics fixture passed.

Attach evidence by domain, adapter revision, policy digest, environment and test version. Show passed, failed, stale and unsupported separately. The target is 17 validated routes out of 35 **only if both suites pass**. Preserve separate simulation, integration and field statuses. If a domain does not fit the declarative model, document its unsupported checks instead of weakening the definition.

## M5. Consolidate operator diagnostics

Extend existing doctor and CLI reports with a local, read-only summary. Show available extras, open trials, missing arms, historical versus live verification, expired recall sources, domain evidence gaps and the next command to inspect each issue. Require explicit workspace selection. Default to counts and bounded reason codes. Avoid raw prompts, credentials, vectors and automatic ledger scans. Expensive verification should be explicit.

Keep [R35/R36](R33.md) gated on real field review. Keep [world model activation](WORLD.md) and rollback operator-controlled. Avoid a daemon, another model registry or a second evidence database.

## Delivery sequence

| PR | Deliverable | Stop condition |
|---|---|---|
| 1 | M1 regression fixtures, reservations and compatibility reader | Stop formal claims if unresolved attempts cannot be identified. |
| 2 | M1 preview, finalization and live verification | No historical decision rewrite or premature confirmation scores. |
| 3 | M2 development runner and frozen corpus builder | Stop before confirmation if task independence or cutoff isolation fails. |
| 4, parallel | M3 Go2 trace and matched-input explanation | No controller change without reproducible attribution. |
| 5 | M3 Panda and MuJoCo scorecards | Keep simpler predictors if they win. |
| 6 | M4 mobility and browser validation | Count only independently checked routes. |
| 7 | M5 doctor summary and packaged examples | No default-path imports or background work. |

For every PR, run affected suites, Windows concurrency tests where relevant, strict core isolation, dead-module lint including experimental code, documentation count synchronization and a minimal wheel smoke test. Keep new analytics in the optional lab layer. Run wheel construction separately from repository-wide source scans to avoid transient build paths.
