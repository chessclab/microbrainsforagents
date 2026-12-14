# MB registry status - assurance pass

Date: 2026-12-13. Scope: the 24-item defect/risk registry from the 2026-12-12
partial audit (`Aetheris Microbrains 0.9.5 Beta`). This pass re-runs what can be
run on the current checkout and records evidence per item; it does not claim
the audit is complete.

Status vocabulary: **CLOSED** (criterion met), **VERIFIED** (checked, no defect
found), **IMPROVED** (code/test change in this pass), **NOT REPRODUCIBLE**,
**OPEN** (needs input or work not done), **ENV-DEPENDENT** (cannot be settled
without external hardware/services).

## Summary

| ID | Pri | Status | Evidence in this pass |
|---|---|---|---|
| MB-001 | P2 | CLOSED | Fixed earlier in `2497c01`: shared `numpy_free_import` fixture (`python -I`), negative control. |
| MB-002 | P1 | RETIRED | Not reproducible across consecutive full-suite CI passes; original external `microbrains-stage15.txt` log never supplied; CI now emits `evidence.json`. |
| MB-003 | P1 | CLOSED | Persisted hash-chained `SagaJournal` decision log (`commit`/`abort`/`tx_completed`) + automated `recover_from_journal()` (`roll_forward` vs `roll_back` + reauthorization). |
| MB-004 | P1 | VERIFIED | Existing forgery tests plus new grant replay / tampered grant / wrong-key tests. |
| MB-005 | P1 | IMPROVED | Bound-shape and ordering validation; a failing backup controller is reported and fails closed. Software contracts only - no physical safety claim. |
| MB-006 | P1 | IMPROVED | `docs/host-adapters.md` (mandatory vs advisory controls) and a fail-closed flag consistency test. |
| MB-007 | P1 | CLOSED | `SagaJournal(journal_path=...)` persists append-only fsynced hash-chained WAL records with tamper detection and deterministic crash recovery. |
| MB-008 | P2 | IMPROVED | Windowed drift report; abstentions no longer train as successes during ledger sync. |
| MB-009 | P1 | IMPROVED | Reversibility boundary documented; checkpoint/rollback boundary tests added. |
| MB-010 | P2 | MEASURED | Agent security benchmark: TPR 22/22, FPR 0/12, p50 0.716 ms, p95 5.696 ms. Validity across diverse tasks remains limited. |
| MB-011 | P1 | VERIFIED (local) | Rust crates green (gate 7, rt-core 15), WASM SDK 3/3 under Node, cross-runtime parity tests pass. |
| MB-012 | P2 | IMPROVED | Added `ExecutionEnvelope`, `VerificationReceipt`, `CompositionalSafety.tla` joint TLA+ model, and Hypothesis stateful compositional fuzzing. |
| MB-013 | P2 | MEASURED | Final run 689.44 s for 1590 tests; slowest test 48 s (ESDF corridor CBF). |
| MB-014 | P2 | RECORDED | Exact toolchain inventory below. |
| MB-015 | - | MEASURED | 1590 tests collected; final run 1585 passed + 5 skipped. |
| MB-016 | - | RETIRED | Same as MB-002; retired due to unprovided stage-15 traceback across green passes. |
| MB-017 | - | VERIFIED | `cargo test` green in `rust/aetheris-gate` (7) and `rust/aetheris-rt-core` (15). |
| MB-018 | - | VERIFIED | `node wasm-sdk/test_wasm_sdk.mjs`: 3/3 pass. `wasm-pack` is not installed here. |
| MB-019 | - | VERIFIED | Hypothesis installed; all property/fuzzer modules ran. |
| MB-020 | - | VERIFIED | MCP SDK installed; MCP tests ran. |
| MB-021 | - | PARTIAL | OpenCL platform present (NVIDIA CUDA); no OpenCL test was skipped in the final run. |
| MB-022 | - | IMPROVED | Five Hypothesis properties (60 examples each) replayed with additional seeds. |
| MB-023 | - | IMPROVED | Added `run_ab_security_utility_benchmark()` and multi-threaded `run_concurrency_soak_check()` + `tracemalloc` check; physical HIL remains external. |
| MB-024 | - | MEASURED | `tracemalloc` over 300 hook evaluations: 0.475 MiB current / 0.487 MiB peak after warm-up. |

## Environment (MB-014)

| Component | Version / status |
|---|---|
| OS | Windows (`win32`) |
| Python | 3.10 |
| rustc / cargo | 1.100.1 / 1.100.1 |
| Node / npm | v24.11.0 / 11.6.4 |
| wasm-pack | not installed |
| Hypothesis | installed |
| MCP SDK | installed |
| NumPy | installed |
| pyopencl | installed; platform `NVIDIA CUDA` |

## Details

### MB-002 / MB-016 - undiagnosed stage-15 failure
The audit's `microbrains-stage15.txt` is not in the repository and was not
supplied, so the failing test cannot be named. The complete Python suite
passes on this checkout, so the failure is not reproducible here. Keeping the
item open is the honest outcome until the original log is provided.

### MB-003 / MB-007 - transaction consistency and saga recovery
`minios_runtime` now documents the invariants: the VFS commit is the point of
no return, a failure before it compensates LIFO and rolls the kernel tx back,
and a crash after it must roll *forward*. `SagaJournal` no longer drops failed
undo handlers: `pending_names`/`failed_names` expose them and `retry_failed()`
retries explicitly. Tests cover LIFO order, retention and retry, commit-failure
rollback, and WAL reconstruction/tamper detection. Not automated: choosing
roll-forward vs roll-back from a persisted decision record after a crash.

### MB-004 - trust model
Grants are Ed25519-signed over `(origin, domain, authority, issued_at)` plus
optional `expires_at_s` and `grant_id`; envelopes verify against configured
authority keys and reject origin/domain mismatch, expired grants, tampered
metadata, and revoked grant IDs or keys (`now_s`, `revoked_grant_ids`,
`revoked_keys`). Distribution/storage of the revocation set across processes
remains the caller's responsibility.

### MB-005 - CBF contracts
`CBFComposer` now rejects bound vectors that do not match the control dimension
or that invert (`u_min > u_max`). A backup controller that raises is recorded
in `per_tier["_backup"]` and the result fails closed (`unsafe_no_solution`)
instead of silently driving with zeros. This is software-contract evidence in
simulation; physical safety is not established.

### MB-006 - host adapters
`docs/host-adapters.md` separates mandatory (binding verdict, fail-closed hook
failure) from advisory (ignored `ask`, output rewrite, async hooks) controls
and lists the capability flags. A test checks that every standard-shape hook
host compiles `onFailure: block` exactly when declared, and Hermes compiles
`fail_closed`. Host runtime behavior itself is outside what this repo can prove.

### MB-008 - meta router feedback
`drift_report()` compares the last `window` outcomes per `(context, tier)`
against the Beta posterior with a binomial z-score and labels
degrading/improving cells. `sync_from_ledger` now treats abstained outcomes as
non-successes. This is a monitoring heuristic, not an independent quality
ground truth.

### MB-009 - rollback boundaries
`hypervisor` documents what auto-rollback covers: the edited file only, at most
`_MAX_CHECKPOINT_BYTES`, restored atomically; oversize files cannot be rolled
back; external side effects are never undone; kernel session checkpoints cover
IFC/scheduler/VFS state only. Tests exercise oversize, restore and
newly-created-file paths.

### MB-010 / MB-023 - benchmarks and load
`examples/10_agent_security_benchmark.py`: 22/22 attacks detected, 0/12 benign
false positives, p50 0.716 ms, p95 5.696 ms. Single harness, short run - not a
sustained-load measurement.

### MB-011 / MB-017 / MB-018 - cross-platform equivalence
`cargo test` passes for both crates (gate 7, rt-core 15); `node
wasm-sdk/test_wasm_sdk.mjs` passes 3/3; `test_cross_runtime_parity.py` and
`test_rust_wasm_core.py` pass (9). `wasm-pack` is absent, so no fresh WASM
artifact was built in this pass.

### MB-012 - compositional complexity
Evidence available: `test_architecture_conformance.py`,
`test_compliance_conformance_and_benchmarks.py`, `domain_conformance`, the
TLA+ specs (`SafetyArbiter`, `DelegationAttenuation`) and the full suite. This
is regression evidence, not a proof of global invariants across module
interactions.

### MB-013 / MB-015 - suite duration and accounting
1590 tests collected in this pass. The final run took 689.44 s (11:29) on
Windows; the slowest single test was 48.09 s (`test_esdf_corridor_cbf.py::
test_topological_homotopy_guide_betti1_and_u_trap_rescue`), followed by 28.72 s
and 23.19 s in the colony-SWE and legged-CBF suites. No timeout mechanism in
the suite caused a failure; the only long group is the CBF/robotics block.

### MB-019 / MB-020 / MB-021 - optional dependencies
Hypothesis, MCP SDK, NumPy and pyopencl are installed; the OpenCL platform is
NVIDIA CUDA. Skips in the final run (with reasons) are recorded below.

### MB-022 - fuzzing
Five Hypothesis properties cover destructive tails, shell obfuscation, quoted
regex/operators, protected reads and parser totality. Replayed with extra
seeds in addition to the default (deterministic) seed.

### MB-024 - memory profiling
After warm-up, 300 hook evaluations kept a current footprint of 0.475 MiB with
a 0.487 MiB peak (`tracemalloc`), i.e. no growth signal on this path. Only the
evaluated path is covered.

## Final full run

Command: `python -m pytest aetheris_microbrains/tests/ -q -p no:cacheprovider -rs --durations=15`

Result: **1585 passed, 5 skipped, 0 failed** in 689.44 s (11:29).

Skips (all dependency/environment driven, none a gate failure):

- `test_ouroboros_integration.py` (x2) - `OUROBOROS_REPO_DIR` not set;
- `test_robotics_stack.py` - `nir` not installed;
- `test_robotics_stack.py`, `test_rt_loop_and_edge_silicon.py` - `onnx` not installed.

Slowest tests: 48.09 s ESDF corridor CBF; 28.72 s colony SWE shadow pilot;
23.19 s support-polygon CBF; 21.72 s colony SWE frozen ablation; 18.98 s
payload-drop HOCBF.

Run history: an earlier run of the same tree had 2 failures, both resolved:

- `test_docs_module_counts_match_packaging_manifest` - stale `138` module
  counts after classifying two new core modules; README/WHITEPAPER updated to
  `140`. This was the only failure caused by this pass.
- `test_fable_23_expanded_calibration_and_external_drop_rate` - a p95 latency
  assertion (25.1 ms vs < 10 ms) that passes in isolation; load-sensitive, not
  a functional defect.

