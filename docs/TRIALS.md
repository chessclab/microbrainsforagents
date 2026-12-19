# Offline trials and robotics coverage

The [review cycle guide](MIXBRAINS_RESULTS.md) describes the optional failed-repair context comparison and fixed family error allocation.

The [design](AIMIX_INTEGRATION_PLAN.md) led to four local tools. No hook or controller consults them. The registry, shared wire verifier, statistical calculations, priority report and sweep use Python's standard library. Creating new evidence with the existing Black Box Recorder requires the blackbox extra. Simulations require the world extra.

## AM1 and AM2. Register before collecting outcomes

Use an explicit workspace. Paths are relative to that workspace. Keep task input files free of answer labels, fixes and future observations. Review the grouping of related cases before registration. A minimal plan.json for a disposable smoke test looks like this.

```json
{
  "name": "recall-smoke-1",
  "lane": "development",
  "hypothesis": "Recall improves task completion at equal caps",
  "baseline": "substring-v1",
  "recall": "fts-v1",
  "environment": "fixture-v1",
  "scorer": "paired-family-v1",
  "min_effect": 0.02,
  "tokens": 400,
  "time_ms": 2000,
  "cutoff": 1700000000,
  "tasks": [
    {"id":"case1","family":"windows-lock","path":"input.txt","seed":42}
  ]
}
```

Create input.txt with a task description, then register.

```sh
aetheris lab trial register --workspace . --plan plan.json
aetheris lab trial explain --workspace . --plan-id PLAN_ID
```

The cutoff is Unix time in seconds. Use immutable revision identifiers for baseline, candidate and environment. The registry seals the plan, scorer implementation digest, workspace, task-file hashes, reset seeds, family assignments and stopping rule. One artifact and seed combination can appear only once. Multiple seeds of one input must belong to the same family. Different tasks can share a seed. Use independent family labels for independent scenarios. The local tool checks byte identity and declared bindings. It cannot infer semantic duplicates, enforce the producer's evidence cutoff or authenticate the local clock.

Development plans can reuse development inputs. Confirmation requires fresh inputs. Release also requires fresh inputs and explicit --release. No input previously assigned to confirmation or release can be reused. Changed plan content under an existing name is rejected. Trial names and holdout exclusions apply within one workspace.

### Recording and closing with protocol v2

The operator cycle is register, reserve, preview, finalize. Use the ID returned by register. The judge runs between reserve and preview.

```sh
aetheris lab trial reserve --workspace . --plan-id PLAN_ID
```

A reservation assigns every pair a run and unique attempt IDs. Repeating reserve returns the existing assignment. Use this synthetic judge only for the development example above.

```python
from pathlib import Path
from aetheris_microbrains.trials import registry as lab

rec, registration = lab.judge(Path.cwd(), "PLAN_ID")
with rec:
    for arm in lab.ARMS:
        lab.record_arm(rec, registration, "case1", arm, status="complete",
                       success=True, critical=False, scope_violation=False,
                       tokens=10, ms=1)
```

```sh
aetheris lab trial preview --workspace . --plan-id PLAN_ID
aetheris lab trial finalize --workspace . --plan-id PLAN_ID
aetheris lab trial explain --workspace . --plan-id PLAN_ID --verify
aetheris lab trial migration-report --workspace .
```

Preview checks the reserved runs, artifacts and budgets without showing interim lift. Missing attempts remain pending. A corrupt or unclosed run needs investigation before closure. Finalization is terminal even when the result is inconclusive. The optional plan field max_retries defaults to zero and accepts up to three. Use reserve --retry before closure only for failed or timed out attempts. The registry pins the previous head, preserves all outcomes and charges all attempts. A complete unsuccessful repair stands. A critical regression, scope violation or cap overrun blocks review.

Registration and closure use a workspace file lock. The SQLite projection can be regenerated with lab trial rebuild --workspace . from the receipt chain. Keep a separate copy of receipts and evidence. A person controlling the filesystem can replace the chain or run other experiments. Historical v1 plans remain readable without migration. Their live status is legacy and they cannot authorize a new review. A v2 review needs all tasks, at least 30 independent families and a lower 95% confidence bound strictly above min_effect. Rehearsal rechecks the supporting evidence.

### Optional paired repair study

For [incident review](INCIDENT_REVIEW.md), compare `signature+fts` with
`signature+fts+incidents` under the same budgets. The candidate annotates matching
Recall hits using confirmed pre-cutoff evidence tied to the verified run head.
Freeze the evidence before evaluation and verify it again at close. Inspect
incident context, displaced context and repeated approaches alongside successful
repairs, time and cost. Displacement alone cannot establish loss of useful evidence.
Exclude development fixtures from confirmation. Require at least 30 independent
families and the preregistered power threshold before claiming benefit.

Use a development plan first. Set baseline to signature+substring, recall to signature+fts and time_ms high enough for cold verification. Add a study object like the following.

```json
{
  "solver": "solver.py",
  "corpus": ["runs/older"],
  "cases": {
    "case1": {"files": {"example.py": "broken.py"}, "test": "heldout.py",
              "observed": 1700000010, "signature": null, "negative": false}
  }
}
```

Provide reviewed local Python fixtures, SQLite FTS5 and the recall extra. Each task path holds a short query. Each source is a closed local Black Box run. All events must predate or equal the shared cutoff and every task must be observed later. Each failure needs a family and summary. The runner excludes matching families and similar normalized summaries. Review source provenance and semantic independence separately. Local paths and timestamps cannot establish authorship. Keep all development families out of confirmation.

After registration and reservation, run the dry check. Only execute code that you trust, including any code produced by the solver. Temporary directories separate inputs but provide no security sandbox.

```sh
aetheris lab trial study --workspace . --plan-id PLAN_ID
aetheris lab trial study --workspace . --plan-id PLAN_ID --execute-reviewed-tests
```

The test must first reproduce the original failure with exit 1. The solver reads request.json containing query, context and seed and edits only the supplied Python files. The withheld script runs in a fresh directory with those files. Exit 0 means success, 1 means unsolved, 2 signals a critical regression and 3 a scope violation. Other codes are execution failures. Both arms share the same pinned scripts, Python revision and caps. The token counter estimates retrieved context only. Use this runner for local deterministic scripts without additional model calls. The timer includes source verification, indexing, search and tests.

Finalize to see paired outcomes, cold preparation and search costs, stale rows, citations and negative hits. A negative hit means an arm returned any citation on a designated negative case. Development estimated_families uses the sample deviation of paired family gains and the observed margin above min_effect, with an approximate 95% interval and 80% power. It is null for insufficient variation or no positive margin. Freeze a new plan before confirmation. See the [candidate queue](STUDY_CANDIDATES.md).

### Read-only diagnostics

Run `aetheris doctor --overview --workspace . --json` for installed package discovery, receipt counts and recall source counts. Add --verify for live trial checks, stale sources, expired items and route checks. Unknown counts are null. No workspace search or background service runs.

## AM3. Robotics coverage

```sh
aetheris world fixtures --scenario go2 --size 4 --steps 120 --out go2
aetheris world coverage --manifest go2/split.json --scenario go2 --budget 2
```

Repeat with panda and a new directory. Newly generated manifests declare a versioned grid, backend and step count. The first transition records the initial offset, disturbance configuration and simulator outcome summary. Earlier training manifests remain usable for existing commands. Coverage needs a new descriptor and design. Unknown records, unsupported profiles and duplicate traces are counted separately.

For Panda, six cells combine the two disturbance settings with three initial offset bands in radians, separated at -0.01 and 0.01 within [-0.04, 0.04]. The two feasible Go2 cells reflect the current simulator's linked packet-drop and disturbance schedule. Reported torque differences are diagnostic. Only falls, collisions, joint violations and Panda task outcomes determine failure representatives. Each cell retains passing and worst failure references with trace-digest tie breaking. All classified traces remain listed. No proposal is applied to a robot.

Use --model MODEL_DIR instead of --budget for evaluation-only matched forecasts and Panda warning metrics. The model-free inventory covers all splits. The optional sampling comparison selects equal numbers of fixed-length train traces, then counts matching failure categories in held-out evaluation cells. This retrospective probe does not establish physical safety or increased real-world discovery.

[Analytical pilot](AIMIX_PILOT.json) used four episodes per split, 120 ticks and a two-trace selection budget. All six Panda cells and both Go2 cells were occupied. Go2 seed zero reproduced tick 21, 29 action differences and 23 intervention disagreements. Balanced selection covered two Go2 cells versus one at random, with zero repeated Go2 failure categories for either. Both Panda selections repeated two categories. No automatic sampler was enabled.

## AM4. Priorities, tuning and regression evidence

```sh
aetheris lab trial prioritize --workspace . --cases demand.json
aetheris lab trial sweep --workspace . --cases docs/RECALL_CASES.jsonl --tokens 128 256 400
aetheris lab trial rehearse --workspace . --plan-id PLAN_ID --run regression-run
```

Demand input is a JSON object with prerequisites and tasks. A sample is shown below.

```json
{"prerequisites":{"retrieve":["index"],"index":[]},"tasks":[
  {"id":"t1","capability":"retrieve","failed":true,"critical":false,"tokens":90}
]}
```

Rank observed error rate times unique downstream demand. Each task contributes once per prerequisite, even through a diamond. The report shows observed counts, Wilson intervals, token costs, missing capabilities and a separate critical queue. Do not equate missing observations with zero skill. Cycles are rejected.

The development sweep accepts only two to eight distinct token caps between 32 and 2,048. It replays one fixed corpus and shows the stronger exact or substring baseline at each budget. It never edits configuration. The included synthetic pilot does not establish field improvement.

Rehearse revalidates the sealed outcome and checks an independently recorded, closed Black Box judge run. Each eval.result has suite regression-v1, a check name and one verified JSON artifact containing plan_id, revision matching the recall arm, check, positive integer cases and boolean passed. Required checks are known_failures, workspace, redaction, stale_evidence and rollback. Missing or failing checks block recommendation. This command verifies supplied replay evidence. It does not execute arbitrary test commands. Safety and capability remain separate, and activated is always false.

## Provenance

The [original design](AIMIX_INTEGRATION_PLAN.md), [source snapshot hashes](AIMIX_SOURCE.json) and [MIT notice](../aetheris_microbrains/trials/NOTICE.md) identify Aimix/GRS Stack 0.1.0. The implementation uses Microbrains' existing gate, Recorder, budget event format, snapshot lifecycle and evaluation methods. The source self-editing kernel, daemon, automatic deployer and sequential promotion logic are excluded.
