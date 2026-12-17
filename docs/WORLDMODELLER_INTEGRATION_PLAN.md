# Worldmodeller integration plan

This is the original design snapshot. See the [implemented CLI and evidence limits](WORLD.md) and [pilot results](WORLD_PILOT.json).

**Proposed decision** absorb the dynamics model and evaluation code into an optional Microbrains package. Start with offline experiments and verified episode interchange. Preserve the existing policy engine, robotics admission decision, flight recorder and Black Box as the authorities for their respective functions. No implementation or deployment is included in this proposal.

Reviewed Worldmodeller 0.1.0 from the local source folder against Microbrains `4747333`. The source folder has no visible Git revision. Before copying, record a file manifest with SHA-256 digests and preserve the original project for comparison. Its pyproject declares MIT. No top-level LICENSE file was present. Include the owner's copyright and permission notice in distribution metadata and document the provenance of any separately distributed datasets or weights.

## Why this is useful

Microbrains can already record what happened, check constraints and compare traces. A learned model can add a forecast of the next measured state and an estimate of uncertainty. The first useful question is whether a forecast identifies loss of task progress earlier than a simple tracking baseline. The first deliverable should work even if the answer is no.

| Existing component | Reuse from Worldmodeller | Boundary |
|---|---|---|
| [R39 trajectory reader](../aetheris_microbrains/trajectory_lab.py) | Episode schema, environment adapters and split logic | Stream normalized rows through the existing reader. Keep inspection usable without ML dependencies. |
| [Predictive reviewer](../aetheris_microbrains/core/predictive_ril.py) | Ensemble dynamics, batch prediction, reward and termination heads | Compare with LinearLatentModel. Add a dedicated adapter for trajectories and uncertainty. |
| [Robotics factory](../aetheris_microbrains/core/robotics_runtime_factory.py) | Forecast evaluation on recorded states | Start with a separate offline observer. Do not silently activate a veto path. |
| [Black Box](../aetheris_microbrains/blackbox/recorder.py) | Prediction/outcome pairing, episode import | Use the in-tree recorder, verified event chain, artifact references, run lineage and failure index. Remove the parallel event writer. |
| [Code-world model](../aetheris_microbrains/core/causal_world_model.py) | No replacement | This model describes software changes and interventions. Robot dynamics are a different task. |
| [Packaging manifest](../aetheris_microbrains/core/packaging_manifest.py) | NumPy ensemble and Pydantic contracts | New optional world extra. Never import from the default hook path. |

## Direct checks on the two projects

All 137 Worldmodeller tests passed locally in two runs, including 23 server tests. The original bridge test looks for a separate Black Box checkout, so additional probes used the actual in-tree Microbrains package. Synthetic runs and altered copies were confined to temporary directories.

| Probe | Result | Implementation consequence |
|---|---|---|
| Three toy episodes, 15 transitions | In-tree EventLog verified 17 events and the prediction scorer found 15 pairs | Preserve event vocabulary for compatible exports. Pair count alone does not establish dynamics accuracy. |
| Change one exported reward without recomputing the chain | In-tree verification raised ChainError. Worldmodeller imported the altered reward | Verify and consume the same immutable bytes before training. Reject incomplete or altered input. |
| Five synthetic Go2 frames through the current Microbrains Black Box adapter | 12 imported events, 14 verified including run lifecycle, zero reconstructed Worldmodeller episodes | Keep a verified source artifact or record explicit numeric training transitions. State hashes and action summaries cannot reconstruct a trajectory. |
| Five Go2 calls with a reviewer installed and its review method instrumented | Zero calls | Trace the actual state and action path before claiming predictive coverage. |
| Promotion with NaN NLL, NaN ECE and a positive baseline flag | Accepted by the source policy | Require finite metrics, valid counts and recomputed comparisons. Deny missing or malformed evidence. |

### Reproduced model evaluation

Loaded the two existing weights and ran the source evaluator against the supplied evaluation files. Training and evaluation files shared no seed or episode ID within either environment. Training was not repeated. The provenance of the weights relative to those files was not independently established.

| Environment | Train / evaluation episodes | Evaluation transitions | Learned error | Persistence error | Termination positives |
|---|---:|---:|---:|---:|---:|
| InvertedPendulum | 60 / 15 | 2,784 | 0.00326 | 0.08948 | 7 |
| Reacher | 40 / 10 | 1,000 | 0.07334 | 2.20776 | 0 |

The source metric averages per-step state RMSE over at most the first ten transitions of each episode. It does not cover every ten-step window. ECE measures termination probability. With zero positive Reacher terminations it cannot establish positive-event detection. The persistence model returns zero uncertainty, making its NLL a poor probabilistic comparator. Keep the legacy result for reproduction and add stronger baselines before making promotion decisions.

## Proposed data flow

```text
Verified flight artifact or typed offline episode
  -> transition validation and source manifest
  -> disjoint train / calibration / evaluation episodes
  -> persistence, linear and ensemble models
  -> frozen forecasts joined to subsequent outcomes
  -> Black Box evidence, failure analysis and advisory comparison
  -> operator review
```

The existing control loop remains independent. No network request, model training, event database write or HTTP dependency belongs on its critical path.

## Delivery plan

### WM1 - verified evidence bridge and package boundary

* Create `aetheris_microbrains/world/` behind an optional `world` extra with NumPy >=1.24 and Pydantic >=2.6. Keep PyArrow, Gymnasium, MuJoCo and server dependencies separately optional. Reuse the existing CLI dispatcher and register the modules as lab code.
* Port schemas and toy fixtures first. Introduce a versioned episode manifest covering environment and version, robot and joint order, units, clock, time step, state layout, action semantics, policy revision, seed, episode ID and source digest. Reject non-finite values, mixed layouts, missing steps, nonmonotone time and action/state dimension changes.
* Accept explicit transitions or adjacent states from the same complete episode with an identified applied action. Never turn a requested command, denied command, unconfirmed physical actuation or unknown action into an applied action. Treat unknown reward, termination and truncation as missing labels. Mask their losses. Never substitute zero or a successful outcome.
* Replace `_HashChainWriter` with the in-tree Recorder. The source writer truncates an existing event file. Require a fresh run or verified explicit resume. Preserve original seeds, episode IDs, step indexes, truncation and environment rather than reconstructing them from enumeration. Verify chain, run boundaries, subject identity and artifact digests before indexing or fitting. Record a bounded rejection reason on failure.
* Keep raw state vectors in explicit opt-in local artifacts. Store hashes and references in ordinary event summaries. Do not ingest a user's workspace ledger by default.

**Exit tests:** parity on the 15-transition fixture, a nonzero seed round trip, two episodes sharing a local ID across distinct runs, tampering, truncation, duplicate steps, missing actions and invalid numeric values. Existing logs remain byte-identical. Minimal-install tests and strict core isolation pass. Stop here if the bridge cannot distinguish actual transitions from proposals.

### WM2 - offline dynamics and uncertainty evaluation

* Port the persistence baseline, probabilistic ensemble, training, evaluation and paired statistics. Preserve source tests, replace machine-specific paths and keep toy training deterministic. Retain the source evaluation method as a labeled compatibility metric.
* Add a constant-velocity baseline where applicable and the existing linear model fitted on identical training episodes. Calibrate nonzero residual variances on a separate split for probabilistic comparisons.
* Evaluate horizons 1, 5 and 10 across all eligible windows. Group bootstrap resampling by independent episode or scenario seed, never by overlapping window. Report sample counts, per-coordinate errors with units, interval coverage, uncertainty versus error, abstention coverage and prediction cost. Score reward and termination only where observed. Report unsupported metrics explicitly.
* Store model files under an immutable digest and attach evaluation manifest, code revision and parent to a Black Box run. Reject train/evaluation overlap and incompatible parent comparisons. Use a single artifact owner for world-model tensors. The existing fleet registry should reference these artifacts without treating them as label classifiers.

**Exit tests:** reproduce both source results within recorded tolerances on the local fixtures, show episode isolation and report all baseline comparisons. The supplied examples remain exploratory. Require a predeclared primary metric, sufficient independent episodes and a paired improvement interval excluding zero before proposing use beyond the lab.

### WM3 - Panda and Go2 shadow experiments

Start with the [existing simulation evidence](R38_SIMULATION.json). The current flight recorder exposes observations, command data and digests. It does not reconstruct all joint dynamics. Add an opt-in simulation collector at the integration step in [the benchmark](../aetheris_microbrains/core/hil_robotics_bench.py). Capture pre-step state, actual simulator input after limits, post-step state, timing and outcome. Keep shadow proposals in a separate channel. Never train on an alternative action paired with the original action's observed outcome.

1. **Panda first.** Forecast distance to the next waypoint and likelihood of a stall. Compare to current error, constant velocity and a simple no-progress timer. Measure warning lead time, false alarms, missed stalls and coverage. Include stationary, healthy and disturbed episodes. Split by trajectory family and seed. The original 120-step trace is a regression fixture.
2. **Go2 second.** Reproduce the first reported difference at tick 21. Record target position, nominal torque, filtered torque, actual simulator input and measured state separately. The benchmark and assembled stack have different inputs. Compare predictions on matched inputs first. To compare outcomes for alternative commands, use independent simulator branches from the same initial conditions.
3. **Reviewer compatibility.** The current reviewer expects mean and standard deviation arrays including the initial state. Worldmodeller returns a list of predictions, and its batch API returns mean and variance. Validate axes and units, convert variance to standard deviation and propagate uncertainty over the horizon. Preserve temporal correlations in sampled rollouts. Do not broadcast a scalar uncertainty into a joint covariance.
4. **Coverage.** The RIL skips predictive review without predictive_state. The whole-body call path currently omits that argument. Introduce explicit shadow dispatch with counters for requested, evaluated, unsupported, stale and failed predictions. Keep it separate from the existing admission reviewer, which can reject plans.

**Exit tests:** every eligible fixture has a disposition, forecasts are frozen before scoring, and disabled versus shadow runs produce identical command and admission sequences. The observer may abstain. A timeout, model error or unavailable dependency cannot change controller output. Any proposal for authoritative use requires a separate review.

### WM4 - model lifecycle and shift monitoring

Reuse paired evaluation, gap analysis and lineage. Separate candidate registration, eligibility and activation. Compare on matching manifests and reject NaN, infinity, missing required metrics, invalid ranges, unsupported comparisons and inconclusive primary intervals. Recompute the baseline result from verified metrics. Do not trust a submitted Boolean.

A failed candidate leaves the current pointer unchanged. Separately rehearse an explicit A -> B -> A rollback, including corrupt artifacts, stale writers and interrupted updates. A simulation-to-real report requires matching measured data and units. Otherwise report unavailable. Keep automatic retraining, activation and rollback disabled initially.

### WM5 - optional research after WM1 through WM4

Evaluate CEM and MPPI in simulation with fixed compute budgets, uncertainty penalties, out-of-distribution probes and matched seeds. Compare against simple controllers and report failed episodes. Keep the source SafeController experimental. No imported controller is authorized to drive hardware. Defer the standalone HTTP service until an actual consumer requires it. Prefer the existing API and MCP surfaces with explicit opt-in and read-only reports.

## Proposed CLI, not available yet

```sh
aetheris world inspect --episodes examples/world/toy.jsonl
aetheris world train --manifest split.json --out candidate
aetheris world evaluate --model candidate --manifest split.json
aetheris world compare --baseline linear --candidate candidate --manifest split.json
aetheris world shadow --scenario panda --manifest split.json
```

## Recommendation

Approve WM1 and WM2 as the first integration cycle. Start collecting only synthetic WM3 fixtures in parallel. Keep the original folder, generated registries, build caches and existing model weights outside the distribution. A passing result means the forecast is useful for a measured task. It does not authorize control or change the independent R35/R36 evidence gates.
