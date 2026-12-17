# Architecture changes after c65515b

## Operator interfaces

- Call `aetheris_microbrains.sdk.preflight(payload, profile="strict", host="generic")` for the same host processing used by the hook. The lower-level `decide` API evaluates policy inputs directly. Match host, profile, credentials, clock and state before comparing. Conflicting shell aliases and path/file_path pairs are rejected under enforcement. Post-tool receipts report scrub_backend and scrub_failure independently of authorization.
- Install the server extra and use `aetheris-serve --help`. The /microbrain/lint endpoint checks syntax. The older /microbrain/validate and /microbrain/validate_code routes remain available.
- Run `aetheris recall batch --workspace . --query "windows lock" --query "migration"` for up to 64 offline lookups. A transaction pins review status and time at batch start. Each source undergoes full chain and blob checks on first use. Later queries reuse that projection, so changes during a batch can appear on the next invocation. For current state use a fresh search. Framing nonces vary between calls.
- Run `aetheris lab trial mine --workspace . --out candidates.jsonl` at a Microbrains Git root with a new output path. Mining reads commit metadata and Python diffs. The selector heuristic recognizes added top-level tests. Every row starts ineligible. Review candidates in isolation following the [trial protocol](TRIALS.md). A commit timestamp cannot establish availability of earlier source evidence.

## Offline evidence

The c65515b history yielded 126 non-merge fix candidates with source and test changes. Of these, 99 had an added test selector. Zero received confirmation credit. Independent reproduction, dated retrieval sources and family review remain outstanding.

In one Windows run, four repeated queries across 50 synthetic single-failure runs took 0.882 s separately and 0.223 s batched. Full projections fell from 200 to 50. Ordered hits agreed. This measurement is specific to the fixture and has no confidence interval.

Run `aetheris robo-replay --simulation go2 --backend mujoco` or select analytical. The shared target review projects identical state, proposal, time, confidence and packet data into both reviewers. Their responses differed on ticks 31, 47 and 71. Setting the replay stack's recovery delay to the benchmark's two steps instead of one removed all three discrepancies. The independent measured-state review and full-stack trace are separate fields. Combined admission is diagnostic only. The original controller comparison retains 29 action and 23 intervention differences. Position control remains unsupported.

Run `python -m scripts.conditioned_pilot --out report.json` with the world and MuJoCo extras to regenerate the full transform, error vectors and timings. The [compact results](CONDITIONED_PILOT.json) give median episode RMSE across mixed state coordinates. Inspect individual coordinates in physical units in the full report. Each run uses 120 steps, ten epochs, a fixed ridge penalty of 1 and independent train, calibration and evaluation identifiers. Offset variants share two schedule types. They give limited evidence of generalization to different tasks.

| MuJoCo, ten evaluation families, horizon 10 | Persistence | Original linear | Conditioned linear | Ensemble |
| --- | ---: | ---: | ---: | ---: |
| Go2 | 0.218 | 3.495 | 0.421 | 0.064 |
| Panda | 0.405 | 71.450 | 0.067 | 0.309 |

The analytical linear baseline retained lower error. The ensemble missed one analytical Panda stall that velocity caught and raised one extra MuJoCo false alarm. The warning criterion failed. Keep the candidate offline.

## Verification and release

- 15 declarative and four bounded route suites pass. SRE and netops cover only strict sre_scale and netops_adjust. Sixteen routes still lack validation suites.
- The [temporal model](../spec/ArbiterRecovery.tla) abstracts renewal as trusted and advances one tick per transition. TLC found 19 distinct states. Removing the dwell requirement violated Safe. Checking NeverReady produced a counterexample, demonstrating reachable admission. This bounded model covers the stated transition rules only.
- Platform wheels include the native executables and cdylib. The pure wheel remains available separately. Package tests covered a local Windows wheel and npm tarball using staged build outputs. Linux and macOS release jobs, combined extras and per-harness nightly Kani runs require CI verification.
- Existing capability revocation and policy evaluators remain authoritative. Further policy compilation, revocation storage, physical controller changes and additional domain validation are gated by the [roadmap](ARCHITECTURE_ROADMAP_NEXT.md).
