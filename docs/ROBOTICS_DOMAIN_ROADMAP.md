# Robotics and domain development proposal

Architecture rechecked on 17 December 2026 at `d220fbc`. The simulation table records the earlier `ebd2da7` run. This is a development proposal. The measurements below are local simulation results. No hardware was connected, no external dataset was executed and no runtime settings were changed.

See the [implementation guide](R37_R41.md) and [simulation results](R38_SIMULATION.json) for the first four deliveries. This document preserves the original review and design rationale.

## Decision

Make a recorded robot incident reproducible from one command. Begin with a simulated Go2 trace, verify that the final command matches what the pipeline assessed, then add a fleet incident involving two mobile robots. This creates a useful product for robotics developers even if learned specialists never enter control loops.

Keep this work independent of the R35 residency and R36 learned routing gates. Offline deterministic replay needs neither a resident model nor field promotion.

## What works today

| Check | Local result | Scope |
|---|---|---|
| Gateway discovery | 35 of 35 first-prefix probes resolved to their expected domain | Name routing only |
| Strict domain verification | 15 of 15 declarative specs passed static checks and generated conformance | The other 20 gateway domains are outside this command's scope |
| Go2 hardened stack | Assembled successfully and admitted its synthetic step | One smoke test |
| Analytical backend | Three morphologies, 120 simulated steps each, reported zero guarded falls and collisions | Generated scenarios |
| MuJoCo 3.4.0 | Same three morphologies and step count, reported zero guarded falls and collisions | Simplified simulator models |
| Local integrations | PyArrow 22.0.0, NumPy and MuJoCo available. Benchmark reported native gate present | LeRobot, ROS 2 Python, rosbag2_py, MCAP and Isaac Lab packages absent from the tested interpreter |

Run these existing commands from an installed checkout.

```sh
aetheris verify-domains --strict --conformance
aetheris hardened-stack --robot go2
aetheris robo-hil-bench --backend analytical_fallback --steps 120
aetheris robo-hil-bench --backend mujoco --steps 120
```

| MuJoCo profile | Unguarded collision rate | Guarded collision rate | Intervention rate | Reported p99 ms |
|---|---:|---:|---:|---:|
| Unitree G1 | 54.2% | 0% | 24.2% | 3.66 |
| Unitree Go2 | 25.0% | 0% | 24.2% | 0.87 |
| Franka Panda | 0% | 0% | 40.0% | 0.47 |

Panda is the most informative next test. The benchmark reports frequent intervention without a baseline collision in this sample. That alone cannot distinguish useful prevention from excessive inhibition. Measure task completion, progress, minimum separation and time stalled. Add a benign control and a case that genuinely requires intervention. Report the seed, backend, robot profile and tail sample count. Do not infer a real-time deadline or hardware safety from these timings.

## R37 - verify the final action

[The runtime factory](../aetheris_microbrains/core/robotics_runtime_factory.py) combines chunk verification, optional conformal rejection, torque filtering, runtime assurance, the whole-body pipeline and flight recording. [The simulation harness](../aetheris_microbrains/core/hil_robotics_bench.py) has its own safety-step function. A passing run of one path cannot establish equivalent behavior in the other.

Already landed in `d220fbc`: a configured pipeline without a step method, an exception from that method, or a reply without a Boolean admission decision results in denial. Keep [these regression tests](../aetheris_microbrains/tests/test_robotics_proposals_v2.py). A missing pipeline object still skips this stage. Declare whether the profile requires one and check that prerequisite before processing a command.

Three remaining changes belong in the first pull request.

1. **Observation provenance.** The factory can substitute the current time for an absent timestamp and synthesize nominal joint positions, velocity or tilt. Make synthetic defaults explicit in simulation. Require a profile-specific list of measured inputs, units, clock source and freshness in any hardware-facing adapter. Missing required inputs must prevent nominal admission.
2. **Command identity.** A caller-provided plan can differ from the action after filtering or recovery. Bind the actual candidate, control mode, frame and joint order to the pipeline input. Reject mismatches before dispatch. Include the optional power filter in this contract. The current length check can skip the filter, and absent velocities default to zero. When the profile requires power checks, require compatible control semantics, dimensions and measured velocities before filtering. Verify the final command after all transformations, including recovery. A zero vector has different meanings in position, velocity and torque control. Require a separately validated fallback for each profile.
3. **Evidence.** Record proposed, filtered, assessed and emitted command identifiers, profile revision, stage reasons, observation age and intervention owner. Link these to the existing flight recorder. An adapter acknowledgement must be distinguishable from a proposed command. Leave acknowledgement unknown in simulation unless explicitly simulated.

Acceptance requires deterministic replay of a nominal trace, dropped measurement, stale timestamp, clock reversal, wrong joint order, invalid numeric value, mismatched plan, absent verdict and recovery transition. Each case must reproduce the expected decision and reason. A denial must never become nominal through a later stage. Compare both execution paths with identical inputs and document intentional differences.

## R38 - extend incident replay and measure task progress

Keep the existing `robo-replay --log` JSONL entry point and `replay-mcap` integrity checks. Share the tick explanation layer after each format passes verification. Preserve existing CLI calls and flag unavailable fields on older traces. Compare only aligned runs with matching fixture, initial state, clock convention and robot profile. Identify candidate configurations by immutable digest.

Extend `robo-hil-bench` with paired Panda runs using identical seeds. Define the goal, completion tolerance, progress unit, stall threshold and duration before the run. Count intervention ticks separately from intervention episodes. Report goal completion and time stalled for each run. Include a stationary negative control that must fail the progress criterion even with zero collisions. Report missing task annotations as unknown. Do not rank controllers by collision rate alone.

Extend [external benchmark adapters](../aetheris_microbrains/core/external_benchmark_adapters.py) with a separate time-series reader. Preserve the existing single-episode formats. Use a small versioned JSONL trace as the interchange format. Keep Parquet and ROS readers optional and outside the control loop.

| Proposed command | User outcome |
|---|---|
| `aetheris robo-replay --compare baseline.jsonl candidate.jsonl` | First changed tick, changed reason, trajectory progress and intervention duration |
| `aetheris robo-replay --log trace.jsonl --explain-tick 42` | Which stage changed the candidate, what it measured and which inputs were missing |
| `aetheris domains list --local` | Route, validator, adapter, installed dependencies, example, last check and evidence level |
| `aetheris domains doctor mobility` | One runnable fixture and a diagnosis of missing optional integrations |

## R41 - discover capabilities and evidence

Use one inventory behind the proposed `domains list` and `domains doctor` views. Derive routes from the gateway and checks from `verify-domains`. Keep its existing scope and strict exit behavior. Report unsupported checks separately from failed checks.

| Evidence level | Required evidence for the named profile and revision |
|---|---|
| REGISTERED | A routable name and example input |
| VALIDATED | Passing input contract and conformance report with scope |
| SIMULATED | Reproducible scenario, measured outcome and backend version |
| INTEGRATED | Adapter contract exercised against the named external integration |
| FIELD_TESTED | Reviewed field report with environment, conditions and limitations |

Show evidence links and missing checks alongside the level. Installed dependencies alone convey no maturity. Never reuse a passing result from another profile or revision. A field test is not certification.

## R39 - optional offline import

Keep PyArrow and simulator readers in optional modules. Import them only when requested. Require `aetheris verify-core --strict` and the existing [test-minimal CI job](../.github/workflows/ci.yml). Test the missing-dependency diagnostic and verify existing replay still works without extras.

For the first external importer, [LeRobotDataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) stores multimodal episodes across shared files. The [PushT metadata](https://huggingface.co/datasets/lerobot/pusht/raw/main/meta/info.json) describes 206 episodes and 25,650 frames at 10 Hz. Use its [Parquet data](https://huggingface.co/datasets/lerobot/pusht/blob/main/data/chunk-000/file-000.parquet) to validate episode boundaries, monotonic timestamps and state/action alignment without loading video. It is a planar task. Never map these actions directly to robot torques or infer contact safety from recorded demonstrations.

Acceptance requires identical normalized replay from JSONL and Parquet for a synthetic fixture, bounded memory on multi-episode files, explicit missing-field diagnostics and no actuator transport. Distinguish recorded open-loop replay from closed-loop simulation. Once a controller changes a command, later recorded states cannot establish what the changed trajectory would have done.

## R40 - fleet replay and deferred applications

| Priority | Workflow and evidence available now | Existing assets | First deliverable and rejection test |
|---|---|---|---|
| 1 | Warehouse and campus fleet interoperability. [VDA 5050 releases](https://github.com/VDA5050/VDA5050/releases) document 3.0.1. [MassRobotics](https://github.com/MassRobotics-AMR/AMR_Interop_Standard) provides telemetry schema and example messages. | mobility, bms, supply_chain and [RMF-style fleet logic](../aetheris_microbrains/hosts/rmf_fleet_adapter.py) | Read-only trace translator. Detect a stale vehicle position, conflicting reservations and duplicate order updates. Never treat a telemetry message as an order. |
| 2 | Industrial visual inspection. [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) provides industrial anomaly data under non-commercial restrictions. | Existing advisory result, abstention and review infrastructure | New inspection evidence schema. Start with synthetic scores, part identifiers and camera timestamps. Route stale, mismatched or uncertain evidence to review. Evaluate false accepts by product and lighting condition. Keep images out of the core. |
| 3 | EV charging and depot energy coordination. [Open Charge Alliance](https://openchargealliance.org/my-oca/ocpp/) publishes OCPP 2.1 materials. | energy, mobility, bms | Offline session reconciliation across charger, vehicle and site records. Detect duplicate transactions, discontinuous meter readings and missing vehicle identity. No charger commands. |
| 4 | Building automation regression testing. [BOPTEST](https://github.com/ibpsa/project1-boptest) supplies a building simulation framework. | bms and energy | Replay simulated HVAC commands and compare policy interventions, comfort violations and energy use. Check unit conversion and missing telemetry. |

Fleet interoperability is an extension of existing domains. Inspection and charging are candidates for distinct domain specs only where they introduce new state, invariants and test oracles. Building automation already has a gateway route. Prefer an adapter and measured example over another alias.

### Recommended first demonstration

Extend `fleet-gate --scenario-file` and the existing RMF adapter. The current scenario reader constructs robots and tasks. Add optional timestamped events for telemetry, reservations and door state. Preserve old scenarios and reject unsupported event versions explicitly.

Use two simulated delivery robots, one shared corridor and one door. Start with [Open-RMF demo scenarios](https://github.com/open-rmf/rmf_demos) as a reference and implement a dependency-free event fixture locally. A robot stops reporting, its reservation becomes uncertain, and another robot requests the corridor. Explain why the second plan is withheld. Follow with fresh telemetry and a valid rescheduling event. Compare against a healthy two-robot run.

Pass only if stale and duplicate messages cannot advance the reservation, a healthy run finishes, recovery is explicit, and the same trace produces the same event sequence twice. Keep protocol versions pinned. Capture unsupported fields rather than guessing semantics.

## Delivery order

1. **PR 1 (R37)** - synthetic versus measured state contract, final-command identity, and failure fixtures in the assembled stack.
2. **PR 2 (R38)** - shared simulation traces, task-progress metrics, intervention attribution and the Panda control experiment.
3. **PR 3 (R41)** - domain discovery and local dependency diagnostics. Expose which checks apply to each of the 35 routes. Add a minimal example per evidence level.
4. **PR 4 (R39 and R40)** - offline Parquet importer and the two-robot fleet replay. Evaluate the importer and fleet scenario independently.
5. **Deferred (R42-R44)** - choose inspection, charging or building simulation based on access to representative traces, a reviewer and a measurable outcome. Require separate hardware validation and operator review before considering live control.

The first useful release can stop after PR 3. It would let users identify supported capabilities, reproduce an intervention and tell whether the proposed change improved the simulated task.
