# Verification cycle after eb40113

## Controller contract

Use the [canonical Humble package](../ros2_ws/src/aetheris_safety_controller/README.md) and its migration instructions. The two older controller copies are deprecated. Effort-only producers must adopt the new sequence, steady-clock sample time and separation interfaces to enable tracking. Standalone mode clears outputs.

The local Windows C++17 tests exercised pure C++ and the Rust ABI on shared watchdog, separation and crossfade inputs. Both 2,000-tick unit-inertia simulations recorded zero tracked C++ allocations and zero misses of the 1 ms test budget. The observed p99 was 1 microsecond and the median was below clock resolution. The test requested zero effort on the stop tick. Peak simulated speed was 7.993 rad/s and the plant coasted after the stop request. These numbers characterize a synthetic loop. They establish neither physical braking nor a hardware deadline.

## Replay and forecasts

On the 120-tick seed-0 Go2 fixture, both analytical and MuJoCo replay yield the following breakdown. Three isolated stacks replay the entire sequence with the benchmark obstacle tube, its two-step recovery dwell, or both. These probes change no live settings.

| Ticks | Observed command difference |
|---:|---|
| 16 | Both rejected the proposal. The benchmark returned damping toward nominal posture and the stack returned zero effort. |
| 2 | Adding the tube check blocked the nominal command. Changing dwell alone admitted it. |
| 8 | Either change independently blocked admission, with different reasons. |
| 3 | Adding dwell to the tube probe reproduced the benchmark recovery rejection. |

All 29 benchmark actions matched the pre-CBF damping candidate within tolerance. The stack returned nominal effort on the 13 admission differences. Blocking a command does not establish equivalent fallback effort. The report retains unresolved cases when the observed signatures fail to match.

Run `aetheris robo-replay --simulation go2 --backend mujoco` and repeat with panda or analytical. A matched comparison means that the recorded values agree for that stage. Action comparisons use 1e-6 absolute tolerance. The controller's measured input and the benchmark's target differed on 119 ticks. The shared target review agreed on 117 ticks and all 120 after matching recovery dwell. The final effort comparison still shows 29 differences, 26 without a simultaneous target-review difference. The two command pipelines expose different chunk and CBF intermediates, so those comparisons are explicitly unavailable. Time alignment alone cannot establish cause.

Panda's median guarded minus baseline segment times were +0.044, +1.404 and +0.696 seconds on MuJoCo. The largest observed delay occurred on the second segment. Segment records include intervention duration, intervention runs and recovery dwell. These associations need controlled ablations before changing the controller.

Run `python -m scripts.conditioned_pilot --regimes --out results.json`. Training and calibration use healthy runs with distinct initial offset bands and damping multipliers 1.0 and 0.95. Evaluation uses the disturbance schedule, a positive offset band and 1.25 damping. Each arm uses the same held-out inputs. See [compact results](REGIME_RESULTS.json) for paired error intervals and warning outcomes. The full report includes per-coordinate error, coverage, calibration and timing. Interval resampling is over offsets within one held-out regime per robot and backend. Additional regimes are needed for population-level conclusions.

The warning criterion failed. On analytical Panda the ensemble produced 14 false alarms versus six for velocity. On MuJoCo Panda its median lead was 14 ms versus 40 ms for velocity. The unconditioned MuJoCo linear predictor diverged severely. Keep the existing baselines and leave model activation under operator control.

## Installed runtime

```sh
aetheris doctor --overview --workspace . --probe-runtime --json > runtime.json
aetheris doctor --overview --workspace . --probe-runtime --previous-runtime runtime.json --json
```

Use --require-native and --require-mcp to make missing dependencies release failures. The probe runs synthetic, temporary-state subprocesses with user policy overrides removed. It compares SDK, hook, process exit and MCP tool behavior, checks invalid library rejection and records the native library digest. The four Black Box adapters process missing, malformed and resumed fixtures under ordinary Python and Python -O. Previous reports are compared by interpreter, platform, source digest and results. The output excludes raw payloads and local paths. The separate npm job tests the installed WASM tarball.

## Reviewed historical repairs

```sh
aetheris lab trial review-cases --workspace . --cases docs/REPAIR_DEVELOPMENT.jsonl
python scripts/reproduce_repairs.py --cases docs/REPAIR_DEVELOPMENT.jsonl --image "$IMAGE_ID" --out development-review
```

Use a reviewed local Linux Docker image identified by sha256 digest with Python, pytest, sh, tar and all required dependencies. The second command validates the five development selectors and test digests. Only add --execute-reviewed-tests after reviewing the historical input and the image. Each run gets Python sources and the same withheld test through standard input. The runner requests a read-only container filesystem, a temporary working directory, no network, no host mounts, no capabilities and explicit resource limits. Use a disposable worker. A container does not establish a trusted execution boundary against arbitrary hostile programs.

Inspect `development-review/review.jsonl` with the same review-cases command. The reviewer checks digests, lock identity, duplicate cases, repeated parent failures and fixed successes, failure signatures and execution attestations. The digest of the local image serves as the environment lock. The reviewer trusts the producer of these records. Development cases are permanently excluded. Other review manifests also need dated, verified corpus heads, observation times and family review. A successful review only supports manual selection for a new sealed trial.

No confirmation credit was awarded. The existing preregistration, power, cutoff and independent-family requirements still apply. The local script runner measures retrieved context cost. A developer-efficiency claim also needs complete model and external tool accounting.
