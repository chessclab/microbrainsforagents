# Cooperative worker evidence and budgets

Install the Black Box extra. The importer and reports work offline. Neither requires Hypervisor to be installed. The pilot runs only on explicit invocation.

## Import and inspect

```sh
aetheris blackbox import --adapter hypervisor --source audit.jsonl --run-dir runs/demo
aetheris blackbox report runs --json
aetheris blackbox report runs/demo --agents
aetheris blackbox timeline runs/demo --agent AGENT_ID
aetheris blackbox incidents scan --workspace . --run runs/demo
```

Use the returned path for subsequent commands. Identical source bytes and adapter revision within one runs directory reuse a verified derived run. A conflicting destination is never overwritten. Read the pseudonymous agent IDs from the per-agent report. The shared bucket includes run boundaries. Filtering retains totals across all agents.

Preflight reads at most 8 MiB plus one overflow byte. It checks at most 4,998 records and 64 KiB per line before parsing JSON. Two additional native events open and close the capture. A malformed record, legacy actor, unsupported event, ambiguous reference, broken chain or incomplete run prevents publication. The importer verifies source bytes before conversion and verifies the staged native snapshot before rename. Keep the original file separately for provenance checks.

The derived run contains source digests, sequence numbers, timestamps and a restricted set of event fields. Agent references become run-specific pseudonyms. Raw commands, messages and argument values stay out of the projection. Pseudonyms may still be guessable. Protect both source and derived files.

**Trust boundary.** The sealed start event carries `external_observation`. A valid chain only establishes internal consistency. Reports display the marker. Forensic incident scans can report findings, but cannot use this run for judge corroboration, incident confirmation, model approval or trial confirmation. The marker survives resumed segments and changes to manifest metadata. Default evidence readers reject these runs. Use `snapshot(path, forensic=True)` only for explicit forensic inspection.

Old hypercall records lack a reliable join key. The report counts their calls and results separately under uncorrelated events. It reports missing usage as a coverage gap. For live calls only a unique ordered pair with the same agent, generation and request ID qualifies for matching. A missing or duplicate reply is ambiguous. A denial is separate from an execution error.

## Shared admission

Use a dedicated local ledger for one run and all its workers. The host owns the policy, request identity, intent, trusted upper bound and measurement. The supported integer units are calls, tokens, microusd and worker_ms. Each request must supply every configured unit. Reject hard monetary limits when a reliable bound is unavailable.

```python
from aetheris_microbrains.blackbox.coordination import Coordinator

budget = Coordinator("run/reservations.db", "run-1", {"calls": 8},
                     {"worker-0": {"calls": 6}, "worker-1": {"calls": 6}})
key = ("worker-0", "generation-1", "request-1")
if budget.reserve(*key, {"op": "budget.status"}, {"calls": 1}):
    status = budget.status("worker-0")
    receipt = budget.settle(*key, {"calls": 1})
```

Only a fresh reservation permits dispatch. A retry returns false or raises on conflicting intent. Exhaustion raises PermissionError. A crash leaves the reservation outstanding. Reopen with identical policy and reconcile the same identity using independently measured usage. Never guess zero or reissue the operation on timeout. Settlement records overruns in full. Keep the ledger with the run and preserve its integrity. Recreating a lost ledger would lose the holds.

The advisory file lock and SQLite transaction serialize parent and worker admission across processes. The coordinator scans prior reservations on admission. Keep it outside latency-sensitive hooks. A local Windows sample of 100 sequential one-call reservations measured roughly 12.6 ms p95 against 0.27 ms for a read-only guard check. These measurements exclude execution and settlement. They are machine-specific and do not establish throughput under contention.

## Foreground pilot

**Run only trusted Python scripts that do not spawn descendants.** Workers have the operator's OS permissions. The request protocol cannot prevent direct filesystem or network access. The supervisor manages direct children only. Do not use this pilot to isolate unknown code or control physical devices.

```sh
aetheris blackbox workers --workspace . --run-dir runs/pilot --trusted-script worker.py --calls 16 --per-agent 8 --seconds 10
```

Repeat the script flag for up to eight workers. Use a fresh run directory. Each script sends one UTF-8 JSON request per stdout line and reads one JSON reply from stdin. Keep diagnostics off stdout. Frames are capped at 16 KiB and 256 lines per worker. Request IDs are unique nonnegative integers within a generation. A minimal worker follows.

```python
import json
print(json.dumps(dict(v=1, id=1, op="budget.status", args={})), flush=True)
reply = json.loads(input())
assert reply["id"] == 1 and reply["ok"]
```

The status call counts against the shared budget. The optional `--allow-approved-recall` flag permits `memory.recall` with a single `query` string of up to 256 characters. Only approved Recall hits are requested. The Python pilot accepts a live authorization callback evaluated per operation. The pilot meters calls and enforces a separate worker deadline. It does not derive dollar costs or token counts. A pending local read may take time to drain after cancellation.

Pilot captures are also marked external. Pass `--limits '{"calls":16}'` to an incident scan of the example run. Review individual outcomes even if the script exited successfully. No automated restore, policy changes or promotion follow a report.
