# Offline dynamics lab

The optional world package learns numeric state transitions. Everything runs on demand. No hook, admission reviewer, fleet classifier, hardware driver or automatic training service reads the research pointer. The code-change world model is independent. See the [design snapshot](WORLDMODELLER_INTEGRATION_PLAN.md), [source hashes](WORLD_SOURCE.json), [MIT notice](../aetheris_microbrains/world/NOTICE.md) and [pilot](WORLD_PILOT.json). Source weights and datasets are excluded.

## Reproduce a small experiment

Run in a disposable local directory after installing `pip install -e ".[world]"` in the repository. These commands use PowerShell. Use a fresh output directory for each fixture set.

```powershell
aetheris world fixtures --scenario panda --size 2 --steps 120 --out panda
aetheris world inspect --episodes panda/evaluation.jsonl
$split = "panda/split.json"
$c = aetheris world train --manifest $split --out models --epochs 10 | ConvertFrom-Json
aetheris world compare --manifest $split --baseline linear --candidate $c.model
aetheris world shadow --manifest $split --scenario panda --model $c.model
aetheris world export --manifest $split --model $c.model --run local-evidence --raw
aetheris world restore --run local-evidence --out recovered.jsonl
aetheris models world models
```

Use `go2` for the quadruped. Use `toy` with `world plan --model ... --manifest ...` instead of shadow. The optional MuJoCo backend requires `.[world,mujoco]` and `fixtures --backend mujoco`. Gymnasium adapters are independently optional. The analytical backend uses the existing stdlib benchmark. The CLI writes raw fixture data locally. Keep those directories private and outside version control.

## Scenario coverage

For new Panda or Go2 fixture manifests use `aetheris world coverage --manifest panda/split.json --scenario panda`. Optional `--budget 2` compares two equal-size retrospective selections. Optional `--model PATH` adds forecasts on evaluation episodes only. See [coverage and limitations](TRIALS.md#am3-robotics-coverage).

## Evidence contract

Each JSONL line contains one complete Record. Use a generated row as the schema example. The contract binds environment and revision, robot, ordered joint names, state and action axes, units, clock, time step, policy revision and action semantics. The envelope contains the source SHA-256, trajectory family, count and episode with original ID and seed. Each transition has pre/post observations, an action and info with zero-based step, time and applied semantics. Null reward, termination and truncation remain unknown. Unknown reward and termination have no gradient. The low-level legacy predictor still returns numeric heads, so use the report's label counts before interpreting them.

For adjacent states use `world import --source frames.jsonl --contract contract.json --family familyA --seed 10 --out episode.jsonl`. Supply the contract object alone. The R39 reader also accepts Parquet with `.[trajectory]`. Use a single complete episode with episode_index, consecutive frame_index starting at zero, timestamp, observation.state and the applied action for each outgoing transition. Mark every outgoing row's applied field as simulator_input or confirmed_applied and the final observation with episode_end true. The latter has no outgoing action. Raw LeRobot requests without confirmation are insufficient. Inputs must come from a trusted producer. Hashes detect changes relative to a trusted manifest and cannot authenticate a producer or prove actuation.

Use `world.evidence.save_split(path, groups)` with Record lists keyed by train, calibration and evaluation to pin custom datasets. The CLI checks split file digests, rejects duplicate IDs, seeds and identical state/action sequences, and keeps each declared family in one split. A family in the synthetic fixtures identifies the disturbance setting and initial offset. Declare related recordings together. Independence remains an experimental assumption. The original source digest describes the producer artifact. The training snapshot is pinned separately.

Black Box export creates a new run. Omit `--raw` for hashes only. Restore requires explicit raw blobs and verifies a single snapshot of the event chain, complete run boundaries, IDs, step summaries, blob digests and dataset digest. The hash pairs support exact-match accounting only. Use world evaluation for numeric accuracy. Restore returns the original local IDs, so keep run IDs with separate restored datasets. The CLI never scans workspace logs. Each evaluation saves a separate Black Box report and split manifest under the registry's runs directory. An ineligible run also records a failure index entry.

## Evaluation and research lifecycle

The primary score is mean episode RMSE at horizon ten over every eligible rolling origin. Forecasts condition on the recorded action sequence. They do not predict the response to an alternative controller. Horizon one and five, per-axis errors, calibrated Gaussian NLL, marginal intervals, native uncertainty/error correlation, label support and timing accompany the score. The aggregate combines unscaled axes and can mix units. Compare only within a fixed contract. Residual scales use the calibration split. Legacy prefix RMSE uses up to the first ten transitions. Termination calibration cannot demonstrate positive-event detection when positives are absent.

`world evaluate --model ... --manifest ...` recomputes all comparisons. Training returns a content-addressed directory and a digest. Supply the previous digest via `train --parent` to register a child on the identical split. The lab requires at least ten eligible evaluation episodes and a strictly negative upper endpoint of the 95% paired episode bootstrap interval against persistence, linear, applicable velocity and any parent. This screening threshold is a design choice, not a power calculation. No candidate becomes active automatically.

`world current --registry models` shows the generation (initially zero). Explicit `world activate --model ... --manifest ... --generation N` recomputes evidence before replacing the local research pointer under lock. `world rollback` with the same options selects the immediate parent only. Corrupt artifacts, stale writers and incompatible parents fail closed. Keep backups. This local registry assumes a trusted filesystem. It does not sign models.

`world gap --model ... --manifest ... --real measured.jsonl` compares the evaluation split with confirmed measured records matching the axes, units, policy and time step. Without compatible data the gap is unavailable. An optional `--max-real-gap` sets a reporting threshold only.

## Simulation findings and limits

The pilot used two episodes per split, 120 steps, ten epochs, default seed zero and the analytical backend. Mean episode RMSE at horizon ten was as follows.

| Scenario | Persistence | Linear | Ensemble |
|---|---:|---:|---:|
| Toy | 0.82664 | 0.01546 | 0.32886 |
| Panda | 0.10862 | 0.00000753 | 0.10724 |
| Go2 | 0.03896 | 0.000000000603 | 0.05604 |

Linear won all three. No model qualified. The analytical joint dynamics are especially favorable to linear regression. For each robot, 234 of 240 one-step requests were evaluated and six were stale. The Panda ensemble missed one of four stall onsets. The timer missed none. The controller received no model output.

Panda warning forecasts hold the current input and carry each sampled ensemble member forward across the horizon. Distances use the current target. False alarms count warning windows. Coverage uses all full windows including periods already stalled. The stationary trace is a synthetic warning control excluded from training. Go2 compares the assembled stack with recorded benchmark torque on the same captured states. Seed zero at 120 steps reproduced the first difference at tick 21, 29 action differences and 23 intervention disagreements. Only the simulator input labels a transition. Use separate calls to `world.simulation.collect` with the same offset and seed and different guarded settings for independent simulator branches. Joint-only observations omit floating-base dynamics and external forces.

Shadow dispatch runs after simulation. The time budget marks late predictions as abstentions after return. It does not preempt a hung process. The adapter exposes initial-state-inclusive means and standard deviations and full sampled paths. It is intentionally disconnected from the admission reviewer.

CEM and MPPI use identical seeds, five-step horizons, 32 samples, two iterations and uncertainty penalty 20. The toy trial reports each return or failure against zero and random actions under nominal noise and a higher-noise shift. The imported SafeController remains experimental. No HTTP service, hardware execution, live prediction gate or autonomous promotion is included.

Local compatibility checks loaded the original Pendulum and Reacher checkpoints without retraining. Prefix RMSE reproduced 0.00325721 and 0.07333571 respectively. Their training provenance remains unverified. These checkpoints are outside the registry.
