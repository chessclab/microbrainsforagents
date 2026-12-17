# Offline development results

## Historical repair queue

Four development leads reproduced on Windows with Python 3.10. For each row I extracted the Python package from the parent and fixed Git revisions to separate temporary directories. Both ran the test file from the fixed revision with pytest -k and the selector below. Each parent failed one test and each fix passed one. No fixes or withheld tests belong in the retrieval input.

| Parent | Fix | Test file | Selector | Parent observation |
| --- | --- | --- | --- | --- |
| 4d26262 | 23ff8e3 | test_recall.py | resumed_runs_stale | 0 where 1 expected |
| 2bced8e | 981ea9e | test_blackbox_integration.py | archived_legacy_migration | accepted where rejection expected |
| b245ee8 | 2ba5703 | test_blackbox_integration.py | direct_failuredb_resync | 1 where 2 expected |
| 40052a2 | b245ee8 | test_blackbox_integration.py | idempotent_failure_counts | count increased to 3 |

**M2 remains inconclusive.** These tests overlap in failure storage and resumed-run handling. They do not establish four independent families. No eligible confirmation set with dated pre-task source runs was available. The next step is to isolate minimal Python fixtures and obtain reviewed, dated local history. Keep these development examples out of confirmation. The synthetic study in test_trials.py exercises the runner. It measures no developer benefit.

## Simulation

```sh
aetheris robo-replay --simulation go2 --explain-tick 21
aetheris robo-replay --simulation panda --backend mujoco
```

The [pilot results](NEXT_PILOT.json) preserve tick 21, the full trace digest, paired task scores and forecast statistics. Omit --explain-tick for all 120 Go2 ticks. On each backend, seed zero first diverged at tick 21 with 29 action differences and 23 intervention disagreements. The benchmark reviewed the proposed target while the original stack reviewed measured state. Substituting the target changed admission at tick 21. Position and velocity context and packet handling differ, so this is not a matched physical comparison. No controller was modified to resolve the disagreement.

The 120-step Panda window was too short for task completion. For the exploratory task comparison only, extend to 1,500 steps, with joint offsets 0 and +/-0.025 radians and paired healthy and disturbed schedules. Both arms completed all six tasks on each backend. Median last-waypoint times in seconds were 7.165 baseline and 7.210 guarded on analytical, 3.702 baseline and 5.844 guarded on MuJoCo. No guarded safety block occurred in these simulations. The stationary control did not finish.

For each backend and robot, use world.simulation.fixtures with two episodes per split and 120 steps, train with EnsembleConfig(epochs=10), evaluate_candidate and run shadow on the evaluation split. Horizon 10 includes per-coordinate RMSE in the listed units, calibration, coverage and batch microseconds per window. Linear won on the analytical fixtures but had extreme errors in MuJoCo. Investigate that instability before interpreting ensemble gains. Each forecast evaluation contains only two episodes. The analytical Panda ensemble missed a stall the timer caught.

For the next independent evaluation, require strictly greater median warning lead on shared detected stalls than the timer and velocity baselines, with no additional misses or false alarms. Require equal or higher completion, no slower median final waypoint time and no collision or joint-limit regression. These prospective criteria are exploratory here. Retain the existing baselines. No model was activated.
