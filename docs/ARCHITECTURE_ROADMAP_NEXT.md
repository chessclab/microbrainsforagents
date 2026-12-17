# Architecture roadmap after c65515b

Baseline reviewed at c65515b. See [implementation and verification](ARCHITECTURE_RESULTS.md) for completed work, measured results and remaining gates. The baseline counts below describe the starting revision.

## Decision

Start with two independent changes. Reproduce authority differences at host boundaries and make robot inputs comparable in offline replay. Start historical case collection alongside both. Keep the existing evaluator authoritative while gathering counterexamples. A new policy language, a storage optimization and an expanded validation count each need their own evidence.

## Corrections to the baseline

| Claim to check | Finding and consequence |
| --- | --- |
| Malformed tokens inherit ambient access | [Enforcement](../aetheris_microbrains/core/capability_enforcer.py) tracks presence separately and denies failed parsing. The convenience extractor returns None for both states. Audit its consumers and test the actual [hook](../aetheris_microbrains/hook.py), including missing root configuration. Preserve existing denials. |
| ZCode defaults open | [The adapter](../.zcode-plugin/hooks/zcode_gate.py) already defaults closed. Correct [SECURITY.md](../SECURITY.md), test process exit codes and retain the existing FAIL_OPEN opt-in and FAIL_CLOSED override. |
| Four Kani jobs are missing | [Nightly assurance](../.github/workflows/nightly-assurance.yml) already requests four harnesses. Verify four distinct completed results, tool version, revision and timeouts. A scheduled job alone establishes no proof result. |
| Native CI is absent | [Release CI](../.github/workflows/release-wheels.yml) stages binaries and tests a separate install step. [The build script](../scripts/build_native_dist.py) writes WASM into dist. [The npm allowlist](../wasm-sdk/package.json) omits it. Test what an ordinary package consumer receives. |
| A new linear baseline needs ridge | [The experiment](../aetheris_microbrains/world/experiment.py) calls [LinearLatentModel.fit](../aetheris_microbrains/core/predictive_ril.py) with default ridge 1e-6. Diagnose conditioning and rollout error before changing it. |
| 17 declarative domains | [Inventory](../aetheris_microbrains/core/domain_conformance.py) has 15 declarative suites plus two bounded strict routes, browser_click and amr_move. The remaining 18 have unsupported checks. |
| 39 dead modules | Lint reported four known dead, 15 transitively dead and 20 test-only. Review public imports, plugins, scripts and optional extras before retiring anything. |

## Boundaries

```mermaid
flowchart LR
  H[Hook / SDK / MCP / CLI] --> I[Validated intent and host context]
  I --> P[Existing policy and capability checks]
  P --> D[Decision and enforcement receipt]
  R[Robot state and command] --> S[State and command checks]
  S --> G[Final action gate]
  D -. optional evidence .-> B[Black Box]
  G -. offline capture .-> B
  B --> L[Recall / Trials / World]
  L --> O[Operator review]
```

Arrows describe responsibilities. Keep the 146-module stdlib core independent of the 133 lab modules. Keep lab imports off the default hook path. Each trial also needs its sealed plan and terminal receipt chain. A valid local hash chain proves internal consistency, with provenance and completeness dependent on the producer. Keep activation and rollback explicit.

## Delivery order and release gates

### PR 1. A1 host contract and audit fidelity

1. Capture the original Bash and Read examples through the actual public operations. Freeze cwd, workspace, profile, principal, capability sources, policy digest, clock, platform and backend. Specify which calls execute policy, wrap an existing operation or only provide advice. Record unsupported operations explicitly.
2. Build fixtures for nested and flat arguments, aliases, conflicting fields, empty payloads, paths, shell commands, missing secrets and malformed, expired or revoked tokens. Test payload and environment precedence. Assert the canonical action, resource, reason class, effective permissions and final host response separately. Compare the same policy stage. Interactive confirmation must never silently become headless permission.
3. Introduce a small typed intent only where fixtures show duplicated parsing. Preserve argument boundaries and resource semantics. Reject ambiguous aliases. Add adapters incrementally with differential tests against the previous decision. Require review of every newly allowed case.
4. Record requested and actual backend, failure stage and bounded fallback reason at execution time. Check startup failure, mid-request failure and native-required policy. Keep sensitive input out of receipts. For malformed PostToolUse, test the host response and diagnostics separately from pre-execution authorization.
5. Exercise the ZCode wrapper with missing imports under default, opt-in and conflicting environment flags. Update the stale documentation in the same change.

**Gate:** every supported equivalent case agrees or has a reviewed, tested host-specific rule. Block any unauthorized widening. Keep CLI and MCP transport behavior compatible. Measure cold and warm cost against the same revision and fixture set.

### PR 2. A2 matched robotics replay

Preserve the [original pilot](NEXT_PILOT.json) and legacy replay. Both backends showed 29 action differences and 23 intervention disagreements, first at tick 21. Substituting the target changed one admission. [Replay](../aetheris_microbrains/world/replay.py) also flags position and velocity context unconditionally. A label change cannot establish equivalence.

- Introduce an immutable, versioned step record in core. Bind robot, joint order, units, frame, mode, timestep, clock, observed time, decision time, measured q and dq, proposed q and torque, pose, velocity, tilt, confidence, packet freshness and provenance. Reject missing required fields, mismatched dimensions, invalid timestamps and nonfinite values. Mark synthetic data explicitly.
- Feed that record to both simulation paths. Compare the actual projected inputs consumed at each stage. Check measured state independently from proposed command feasibility. Record the post-filter action and the exact simulator input. Keep unsupported modes explicit. Trace scheduling and controller state from a common reset.
- Replay the original 120 ticks on analytical and MuJoCo. Test measured-invalid/target-valid and the reverse, stale packets with recent timestamps, missing context, reordered joints and recording enabled/disabled. Preserve separate counts for input mismatches, algorithm differences, interventions and final action differences.

**Gate:** every tick accounted for, all 120 comparable for the supported matched fixture on each backend, and every remaining difference attributed to a stage with a regression case. Preserve unmatched rows where a feature has no equivalent. Keep controller changes in a separate review requiring independent closed-loop branches. Never adjust thresholds to force agreement.

### PR 3. A2 forecast diagnosis and task evaluation

Reproduce the two-episode result first. Inspect units, action alignment, solver conditioning, training support, one-step residuals, recursive growth and first unstable horizon. Preserve raw failures. Compare persistence, velocity, current ridge, standardized ridge and ensemble on identical splits. Fit transforms on training only, handle constant channels, persist transforms and intercept, inverse-transform predictions before scoring and choose regularization on validation only. Keep the experiment in the lab until justified.

Freeze at least ten independent evaluation families per robot/backend for the next pilot. Count families separately from [the registry episode minimum](../aetheris_microbrains/world/registry.py). Group related seeds, offsets and disturbance variants before splitting. Record disjoint manifests, package versions, backend configuration and CPU timing. Report per-joint errors in rad and rad/s, interval coverage, invalid predictions, abstentions and family-level paired uncertainty. A finite but extreme error still counts. Freeze acceptable error bounds on development data before evaluation.

Use the 120-step forecast window and a separate 1,500-step Panda task. Compare alerts on the same stalls with a fixed false-alarm window. Require higher median lead than both timer and velocity on shared detections, zero extra misses or false alarms and nonempty support. For controller changes require no completion or median final-waypoint regression and independently block violations. The [previous guarded MuJoCo median](STUDY_CANDIDATES.md) was 5.844 s versus 3.702 s baseline. Treat unresolved instability or insufficient support as inconclusive.

### PR 4. A3 distribution and dependency boundaries

- Extend existing CI. Choose an explicit platform wheel or separately versioned native package contract. Preserve minimal Python installation. Check platform tags, executable permissions, binary hashes, ABI match, discovery and actual native decisions from clean environments outside the checkout on Linux x86_64, macOS arm64 and Windows x86_64. Disable fallback during native verification.
- Stage WASM before npm pack, include the exact asset and load it with the public API from the installed tarball. Test missing and mismatched artifacts. Record artifact identities and verify the same bytes intended for publication.
- Add a combined extras job using declared extras and existing native parity tests. Keep minimal, Windows and simulator jobs distinct. Fail on missing mandatory tests or accidental skips. Track installation time before expanding the matrix.

**Gate:** clean consumer installations pass without manual copying for each advertised installation method. Publish only through the existing release process.

### PR 5. A3 maintenance, independently reversible

Move shared session and accounting helpers out of test_skill_gain_ab into lab code used by both tests and benchmark_dsh_mcp_ab. Block production imports from tests. Inventory OpenHands and world adapters as public helpers, runtime integrations or retirement candidates. Require usage checks and compatibility paths before moves. Remove stale lint exceptions only after confirming reachability changes.

Review microbrain_server separately. If a console entry point is warranted, validate arguments, preserve existing bind and authentication protections, add /microbrain/lint and keep /microbrain/validate and /microbrain/validate_code compatible. Test that responses describe syntax checking accurately.

### PR 6. A4 recall performance with identical verification

Profile [search](../aetheris_microbrains/recall/store.py) on 1, 10 and 50 runs with varied blob sizes and repeated queries. Separate SQLite ranking, chain and blob checks, projection, review visibility and framing. Report cold and warm p50/p95, bytes read, peak memory and number of unique sources checked. The current cache already shares work inside one query.

If verification dominates, add explicit offline batch scope with one immutable verified snapshot per source. Bound memory, handle concurrent appends and review changes, and revalidate on the next batch. Keep live per-query freshness. Preserve full-run blob verification, including unrelated corrupt blobs. Candidate-only hashing changes the trust guarantee. Test archived, resumed, tampered, expired, reordered and revoked sources. Compare ordered identifiers, citations, visibility and normalized framed content while preserving fresh nonces.

**Gate:** exact semantic parity and bounded memory first. Report measured speedup with identical workloads. Treat 5x as a hypothesis. Stop if the extra mechanism has little benefit.

### PR 7. A4 historical repairs, start collection alongside PR 1

Extend the existing lab trial namespace with a metadata-only mine command. Pin repository revision, parent and fix tree IDs, test digest, selectors, affected subsystem, family, timestamps, provenance and exclusion reason. Exclude merges and ambiguous histories initially. Mining must never execute repository code. Reproduce reviewed tests separately against disposable parent and fixed trees. Require the same test to fail for the intended reason and pass on the fix. Record flaky cases and environment failures separately.

The [four development leads](STUDY_CANDIDATES.md) overlap. Reserve them for development. Git history alone cannot supply dated Black Box evidence. [The runner](../aetheris_microbrains/trials/study.py) currently takes local Python files, reviewed scripts and one shared cutoff. Add a reviewed fixture conversion step or a separately versioned checkout runner before accepting repository-scale cases. Keep tests and fixes withheld. Require source availability before cutoff and observations after cutoff. Review near duplicates, shared tests, family overlap, and negative controls across splits.

**Gate:** freeze the larger of 30 independent families and the justified power target, the minimum effect, solver revision, budgets and paired analysis. Keep register, reserve, preview and finalize simple. Preserve v1 read-only history. Report all attempts and regressions. Historical replay estimates offline performance. A field claim needs a separate prospective study. Keep confirmation inconclusive when eligibility fails.

### PR 8. A1 capability lifecycle and policy representation

Map existing [revocation modes](../aetheris_microbrains/core/capability_tokens.py), lease nonces, issuer keys, delegation, caches and offline behavior. Demonstrate a concrete uncovered revocation case before adding persistence. Test parent revocation, key rotation, concurrent updates, stale state, restart and clock rollback. Specify the check immediately before use and which operations require fresh state.

Only after host parity, prototype a versioned decision explanation for a small shared policy subset in shadow mode. Preserve source location, precedence, abstention, missing data and errors. Reject unrepresentable constructs explicitly. Require differential fixtures, deterministic serialization and rollback before any authority change. Keep stateful leases, external evaluators and physical command projection in their existing enforcement paths.

### PR 9. A5 route validation and formal evidence

Start with the actual registry keys sre and netops, then consider gpu, finops, energy, plc, aerial and coldchain according to demand. For each, identify a bounded tool, required data, freshness, independent allow and reject cases, generated boundaries and a weakened validator that must fail. Bind evidence to adapter, policy, environment and suite revision. Track declarative and bounded checks separately. Report verified counts even if below 25. Preserve distinct simulation, integration and field evidence.

Retain the [static arbiter model](../spec/SafetyArbiter.tla), whose Next currently stutters. Add a separate bounded temporal model with explicit ticks, lease expiry, telemetry loss, watchdog trip and dwell recovery. Test reachability and non-vacuity, run a deliberately weakened transition that must produce a counterexample and translate a trace into a runtime regression. State fairness assumptions and bounds. Archive TLC and nightly Kani outcomes per revision, including timeouts and missing results.

## Common checks

Run affected suites, verify-core --strict, verify-domains --strict --conformance, dead_modules_lint.py --include-experimental and documentation count checks. Run wheel construction separately from source scans. Keep evidence collection optional and local. Defer autonomous promotion, new daemons, vector search and physical safety claims.
