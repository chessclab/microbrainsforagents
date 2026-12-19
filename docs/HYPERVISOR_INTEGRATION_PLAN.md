# Multi-agent evidence and budget coordination

The [implementation guide](HYPERVISOR.md) covers the staged importer, forensic reports, durable admission API and opt-in worker pilot. Field comparison and deployment remain open.

Proposal against Microbrains `d733c51`, based on a local review of `G:\Hypervisor`.
Start with an offline adapter and a per-agent report. Decide whether to build live coordination only after measuring concurrent demand. Neither step requires deploying Hypervisor.

## What actually transfers

Hypervisor's `supervisor.py` combines process lifecycle, per-agent call mediation, budget accounting and termination in one run. Its SDK correlates replies by request ID. Its supervisor tests cover denied calls followed by continued work, malformed messages, priority, parallelism and deadlines. These scenarios are useful acceptance criteria for Microbrains.

I copied each demo audit log to a temporary directory, ran Microbrains `blackbox.log.EventLog.verify()` and compared every reference with its event's agent ID.

| Hypervisor artifact | Events | Chain check | References equal to payload agent ID |
|---|---:|---|---:|
| demo-run/audit.jsonl | 24 | First event rejected by Actor enum | 22 |
| demo-run2/audit.jsonl | 24 | 24 verified | 22 |
| demo-run3/audit.jsonl | 24 | 24 verified | 22 |

All 66 references fail the blob digest format required by `evidence_snapshot.py`. Chain verification alone therefore cannot qualify either newer log as a native evidence snapshot. The upstream compatibility tests in `tests/test_store.py` optionally import standalone `blackbox`. Test directly against this package. The demos are development examples from related runs, unsuitable as independent field evidence.

## HV1 · P0 · Import foreign audit evidence

Extend `blackbox/adapters/base.py` through a new registered adapter and the existing import command in `blackbox/cli.py`. Add a read-only preflight before opening a destination Recorder so an invalid source cannot leave a clean-looking run.

1. Read a bounded, immutable byte snapshot. Validate the original chain, actor schema, single run ID, sequence, terminal event and supported payload shapes before transforming anything. Reject ambiguous references and legacy actor values with line-level diagnostics. Never repair a source hash.
2. Keep the source file digest, chain head, schema, sequence and event hash in a provenance mapping. Pseudonymize agent identity consistently within each run. Move recognized agent references into payload identity. Reserve native refs for actual verified blobs. Drop raw text, paths and arguments by default. Allowlist fields before applying the existing sanitizer.
3. Emit a distinct derived run with Recorder-owned start and end events. Stage and verify the complete native snapshot before publishing under the workspace lock. Deduplicate by source digest and adapter revision. Mark the result as external observation throughout. Exclude it from approvals, trial confirmation and trusted judge evidence.

**Acceptance** — Both newer shapes round-trip through native snapshot verification and incident scanning with explicit coverage. Reject the first legacy shape, unknown references, changed bytes, missing end, duplicate sequence and mixed runs. Concurrent repeated imports yield one derived run. Generate synthetic fixtures locally so CI needs no G drive.

## HV2 · P0 · Explain one agent within a shared run

Extend the existing Black Box report and replay paths with an agent filter. Verify the whole run before filtering. Show each agent's start, calls, denials, execution errors, terminal reason, measured usage and missing coverage. Preserve a jump from each row to the source sequence. Keep shared costs separate and report unknown costs explicitly.

Hypervisor's `_mediate` and `_audit_result` omit the SDK request ID from the audit pair. For new producers, require a supervisor-issued process generation and a request ID unique within that generation. For old logs, show counts and label possible pairings as inferred. Suppress exact per-call latency and causal incident findings when matching is ambiguous.

**Acceptance** — Interleave two agents with identical local IDs, restart one, omit a reply, duplicate another and deny a call followed by success. Reconcile totals with the full run including unattributed events. Preserve the existing incident distinction between provenance failures and heuristic findings. A denial by itself is expected behavior.

**First release boundary** — Ship HV1 and HV2 together. Ask an operator to locate a failed agent, explain the stop and trace its evidence using the current report and the new view on the same held-out runs. Measure correct attribution, unresolved cases and time to answer. Stop here if shared budgets have no real concurrent consumers.

## HV3 · P1 · Reserve shared budgets before dispatch

Use `blackbox/budget_guard.py` for policy projection and existing budget events for actual usage. Keep the new coordinator optional. The rate limiter in `core/minios_supervisor.py` covers throughput. A durable reservation covers outstanding work across processes.

* Under `core/runtime_paths.file_lock`, reconcile the run, check both agent and parent limits against spent plus outstanding plus proposed usage, and persist one reservation covering both. Release the lock before execution. Bind retries to the request identity and intent digest.
* Settle once using host measurements. Hypervisor accepts a caller-provided USD value. Treat self-reported cost as telemetry only. Use bounded integer units for hard monetary limits. If no trustworthy upper bound exists, declare that limit unsupported before dispatch.
* Keep interrupted reservations outstanding until reconciled. A restarted agent cannot reset its parent budget. Distinguish wall-clock deadlines from accumulated worker seconds. Count rejected traffic separately from executed work.

**Acceptance** — Race two Windows processes for the final unit. Admit exactly one. Exercise duplicate settlement, crash between dispatch and receipt, overrun, invalid units and restart. Benchmark lock wait and p95 admission overhead against the existing guard. Keep ordinary single-agent hooks unchanged.

## HV4 · P2 · Optional cooperative worker experiment

Proceed only if a real integration needs live mediation beyond existing MCP and hook paths. Build a foreground lab runner with a versioned, size-limited request protocol. Start with budget status and read-only Recall under existing workspace rules. Bind identity to the parent channel, check current capabilities on each request and record the HV2 correlation fields. Bound queues, enforce monotonic deadlines and test cancellation, malformed input, child cleanup and sibling progress. Disable unsupported execution profiles.

Hypervisor's `_spawn` uses ordinary subprocesses and copies the parent environment. A pipe does not establish process isolation. Limit the experiment to trusted cooperative workers. Require a separately verified isolation backend before any untrusted workloads. Exclude arbitrary shell, filesystem writes, cross-agent memory writes and physical robot control from this pilot.

Reuse signed checkpoint metadata from `core/minios_supervisor.py` and existing workspace transactions if recovery becomes necessary. Bind the run head, policy revision, agent generation and outstanding reservations. Resume only after fresh authorization and reconciliation. Never replay a side effect solely because its reply is missing. Defer whole-workspace ZIP restoration, a new policy engine, a second event store and a resident scheduler.

## Delivery checks

Implement from the protocol observations with new fixtures. Keep optional Pydantic imports inside Black Box, register new lab modules in the packaging manifest and preserve minimal startup. Run adapter, snapshot, incident, budget and Windows concurrency tests alongside strict core verification, dead-module lint and documentation counts. No new daemon or automatic authority changes are needed.
