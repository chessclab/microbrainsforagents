# Next Microbrains cycle after eb40113

See the [implementation results and verification limits](VERIFICATION_CYCLE.md) for the outcome of this proposal.

Proposal for six independently reviewable changes. Start PR 1 and PR 4 in parallel. The first release decision is whether the ROS 2 controller can demonstrate command freshness and accurately describe its output limits. The second is whether evidence collected by different hosts and backends supports the same claims.

## Baseline and boundaries

Since 1ff49ee, 61e5278 addressed command aliases, stale signature fallback and evidence levels. 9d8c720 consolidated the Rust CBF solver and changed the C++ watchdog fallback. eb40113 replaced adapter assertions with explicit checks. Exercise those changes through their consumers. The [previous results](ARCHITECTURE_RESULTS.md) are historical measurements until reproduced on this revision.

Keep the stdlib policy core independent of offline experiments. Preserve existing CLI entry points, legacy receipts and manual rollback. Black Box recording stays optional. No database access, logging allocation, model evaluation or Python callback belongs in the real-time update loop. Use a fixed-size trace buffer with a dropped-sample counter and an offline exporter if instrumentation is needed.

## PR 1 / P0. Verify freshness from producer to actuator interface

[The ROS 2 controller](../ros2_ws/src/aetheris_safety_controller/src/aetheris_safety_controller.cpp) exports effort references. update_reference_from_subscribers resets watchdog_age_ms_ without testing whether a sample arrived. The write phase adds the period. These are source observations. Actual behavior depends on which callbacks execute in each controller mode.

- First build a controller-manager test with mock hardware. Record callback order in chained and standalone modes. Drive identical values with advancing sequence numbers, a frozen producer with a running controller, duplicates, out-of-order samples, skipped cycles, clock reversal and activation without a first sample. Test just below, at and above TTL and ramp boundaries.
- Define where freshness originates for each supported mode. Require a coherent validated reference vector and a producer generation or timestamp in a documented clock domain. Equal command values can be fresh. A callback alone cannot establish freshness. For effort-only producers, define a versioned compatibility contract and report unavailable freshness explicitly.
- Invalidate old generations on activation and mode changes. Reuse the existing watchdog math. Specify the fallback and recovery transition per command mode before changing behavior. Include sequence wrap, dropped samples and invalid configuration.

**Exit:** reproduce or dismiss each suspected failure with a trace. Demonstrate fresh steady streams, expiration during silence and deterministic recovery in every advertised mode. Block deployment claims for modes lacking a freshness signal. Keep the tests in simulation.

## PR 2 / P0. Check the command actually written

The same controller computes speed_cap as zero or one from v_max. Every positive value above the threshold has the same effect. Blending can retain previous effort even with a zero cap. This expression alone does not demonstrate a continuous speed bound.

1. Establish whether the supported contract is a stop request or speed limiting. Document units, joint versus Cartesian meaning, sensor age, limits and actuator assumptions. A Cartesian speed bound requires an appropriate state and kinematic model. Avoid converting speed into torque by a scalar clamp.
2. Sweep two distinct positive limits, a sudden zero limit after nonzero effort, stale separation, invalid gains, nonfinite intermediate results and failed interface writes. Compare the final written vector with the declared contract. Measure residual effort, time to fallback, peak speed and deadline misses on a fixed simulated plant.
3. Run identical fixture vectors through native and fallback builds. Define tolerances in physical units before comparing. If a valid bound cannot be established, expose the narrower supported capability and reject requests requiring the stronger one.

**Exit:** a deliberately weakened binary-gate implementation must fail any claimed continuous-limit test. Confirm zero hot-loop allocations and report timing distributions separately for each test environment. Physical braking and hardware timing remain independent release gates.

## PR 3 / P1. Attribute the remaining Go2 and Panda differences

[Replay](../aetheris_microbrains/world/replay.py) marks target review matched and always appends position_velocity_context to the original comparison. The previous pilot removed three review disagreements by matching recovery dwell. It retained 29 action differences and 23 intervention disagreements.

- Extend robo-replay with a stage comparison. Capture actual inputs and outputs for state validation, target review, chunk filtering, CBF, recovery, command binding and simulator input. Compare joint order, units, clock, packet age, configuration and controller history. Compute matched, mismatched and unavailable from the evidence at each stage.
- Preserve the original 120-tick fixture. Report first divergence, downstream effects and unexplained ticks. Change one factor per replay. Require exact categorical parity and predeclared numeric tolerances. Treat backend-specific stages as unavailable where appropriate.
- For Panda, use independent branches from common initial states. Attribute the earlier MuJoCo median completion gap of 5.844 versus 3.702 seconds to individual waypoints, intervention duration and recovery. Keep the stationary control and all collision, clearance and joint checks.

**Exit:** every tick has a reason and a reproducible trace. Only consider a controller change if it improves the predeclared task endpoint without safety regressions. Use the existing [temporal model](../spec/ArbiterRecovery.tla) to generate regression sequences and check observed transitions against the model's assumptions.

## PR 4 / P1. Make installed behavior verifiable

Extend existing CI and doctor with opt-in local probes. Use a shared fixture table for SDK preflight, process hooks, MCP and CLI with identical profiles, workspace, credentials and policy. Keep low-level decide results in a separate column. Compare authorization, reason, host action, exit status, scrub backend and fallback stage.

- Run from clean installed packages outside the checkout. Verify Python-only, native-required, native unavailable, incompatible library and packed WASM cases. Record package digest and actual loaded artifact. A native-required test must fail on fallback.
- Exercise the four [Black Box adapters](../aetheris_microbrains/blackbox/adapters) under normal and optimized Python using malformed, missing and resumed evidence. Compare rejection reasons and receipt completeness. Preserve split-level versus local-test evidence.
- Show passed, failed, unavailable and stale independently in doctor. Require explicit verification for expensive probes. Keep reports free of payloads and secrets.

**Exit:** one CI artifact per platform and revision. Missing mandatory backends or skipped required probes block that platform's release claim. Add no new policy evaluator.

## PR 5 / P1. Turn the candidate list into reviewed repair evidence

The earlier 126 mined commits and 99 selector leads are discovery counts. [The study runner](../aetheris_microbrains/trials/study.py) scores local Python fixtures and counts retrieved context tokens. Git candidates need a reproducible conversion step.

- Extend lab trial with a review manifest linking parent, fix, held-out test digest, dependency lock, failure signature, family and dated source heads. Record exclusions at each stage. Never automatically execute mined code. Use explicitly reviewed disposable environments with bounded resources, no credentials and disabled network for reproduction.
- Start with five development families. Require the same test to fail for the intended reason on the parent and pass on the fix, repeatably. Separate flaky, build failure, missing evidence and leakage. Keep reviewed development families out of confirmation.
- Keep v2 registration simple. Freeze the larger of 30 independent families and the justified power target. Keep the shared cutoff unless a separately versioned protocol binds each task to its own eligible corpus. Measure total model and tool costs before making developer-efficiency claims.

**Exit:** publish the funnel even if zero cases qualify. Continue PRs 1-4 independently. A positive offline comparison permits manual review only.

## PR 6 / P2. Test generalization before adding models

[The conditioned pilot](CONDITIONED_PILOT.json) showed robot-dependent rankings. Go2 persistence beat conditioned linear on MuJoCo. Panda favored conditioning. The ensemble missed an analytical stall and produced an extra MuJoCo alarm.

Freeze splits by disturbance schedule, initial-state region and dynamics regime before allocating seeds. Hold out entire regimes. Report paired family uncertainty, per-joint errors, calibration, abstentions, false alarms and shared-stall lead. Compare existing predictors under equal compute budgets. Keep a predictor only where it beats the simple baseline on the declared task endpoint with no additional misses or false alarms. Otherwise retain the simpler method and publish the failure cases.

## Release discipline

For each change run affected tests, strict core isolation and domain conformance, dead-module lint including experimental modules, documentation count checks and clean-install smoke tests. Keep simulation, integration and field evidence distinct. Defer additional domains, vector search, a universal policy compiler and automatic promotion until a specific measured gap warrants them.
