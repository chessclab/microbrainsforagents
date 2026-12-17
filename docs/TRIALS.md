# Offline trials and robotics coverage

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

### Recording and closing

For each registered task, evaluate both arms against the same input and seed under the two caps. The judge must observe actual success, the full token and elapsed-time costs, critical regressions and scope violations. A dedicated judge run can contain multiple arms and can be resumed and closed. Use the same Black Box budget events as the existing BudgetLedger. The following Python smoke example uses synthetic outcomes solely to exercise the protocol. Replace PLAN_ID and use a fresh judge directory.

```python
import json
from pathlib import Path
from aetheris_microbrains.blackbox import Recorder
from aetheris_microbrains.trials import registry as lab

root = Path.cwd()
registration = lab.explain(root, "PLAN_ID")["registration"]
run = root / "judge"
with Recorder.open(run, agent="smoke-judge") as recorder:
    for arm in lab.ARMS:
        lab.record_arm(recorder, registration, "case1", arm,
                       status="complete", success=True, critical=False,
                       scope_violation=False, tokens=50, ms=10)
locator = dict(run="judge", run_id=recorder.run_id,
               head=lab.digest((run / "events.jsonl").read_bytes()))
(root / "evidence.jsonl").write_text(json.dumps(locator), encoding="utf8")
```

```sh
aetheris recall trial --workspace . --plan-id PLAN_ID --cases evidence.jsonl
aetheris lab trial explain --workspace . --plan-id PLAN_ID
aetheris lab trial rebuild --workspace .
```

Here head is the SHA-256 of the entire event file. Each JSONL row names a different run. The shared snapshot verifier checks event links, run lifecycle, identity and every referenced blob before scoring. Each arm has two judge budget events and one judge evaluation with a bound artifact. Trial events must come after registration. Dedicated judge logs exclude model responses to avoid double accounting. Black Box may import the same costs separately for reporting. No extra hook writes occur.

**Submitting a valid evidence list closes the trial.** Include all evidence together. The first valid submission produces the only terminal result, even if some units are missing. Identical replay revalidates the evidence. Conflicts and malformed evidence are rejected. The funnel reports expected, attempted, complete, failed, timeout, stale, unsupported and missing units. A wrong answer is a completed attempt with success false. An execution failure is a failed attempt and cannot be scored as a completed pair.

- Without --plan-id, [recall trial](RECALL.md) accepts descriptive JSONL only. It never grants review eligibility.
- Registered verification checks bindings, not the truthfulness of a local judge. Critical issues, scope violations or exceeding either cap block review. Incomplete pairs, development runs and insufficient evidence remain inconclusive.
- Confirmation and release require at least 30 families and a lower 95% paired family bootstrap endpoint strictly above min_effect. Each family has equal weight. The seed is fixed and there are 2,000 draws. Regressions are listed. No sequential promotion or automatic deployment occurs.
- The smoke example has one development family and must remain INCONCLUSIVE. A REVIEW result only merits human assessment.

The local .aetheris/trials directory contains hash-linked registration and decision receipts plus a rebuildable SQLite index. The shared cross-process file_lock and BEGIN IMMEDIATE serialize changes. Receipts are atomically published before the index commits. Reopening reconstructs the projection, including after an interrupted commit. Keep backups. Losing receipts loses history. An attacker controlling all files can replace a local history. Explain displays the historical decision. Replay the original evidence to check current availability and integrity.

New R30 shadow trials also carry a digest of their own revision, reference, window and scoring protocol. Their historical checksums and R31 cluster scoring remain independent. World evaluation retains its split digest and rolling episode comparisons. Neither protocol can be substituted for a registered recall trial.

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
