"""Isolated observer replay. The child sees only synthetic failures and temporary state."""
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from time import perf_counter_ns


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _worker():
    started = perf_counter_ns()
    from .core.lifecycle_engine import evaluate_post_tool_failure
    from .core.runtime_paths import get_state_dir

    request = json.load(sys.stdin)
    root = Path(request["state"]).parent
    if get_state_dir().resolve() != Path(request["state"]).resolve():
        raise ValueError("Unexpected replay state")
    workspace = root / "workspace"
    workspace.mkdir()
    mode = request["mode"]
    counts = Counter()
    inner = []
    if mode != "disabled":
        from . import r30_shadow as shadow, experience
        from .r32_bench import _decode

        path = shadow.marker(workspace)
        path.parent.mkdir(parents=True)
        path.write_bytes((root / "snapshot").read_bytes())
        if mode == "indexed":
            shadow.load_snapshot = lambda p: shadow.validate_snapshot(_decode(p.read_bytes(), mode))
        original = shadow.observe

        def measured(*args, **kwargs):
            start = perf_counter_ns()
            original(*args, counts=counts, **kwargs)
            inner.append((perf_counter_ns() - start) / 1e6)

        # Only the disposable replay process changes its observer bindings.
        shadow.observe = measured
    ready = perf_counter_ns()
    times = []
    responses = []
    for i, text in enumerate(request["texts"]):
        payload = dict(cwd=str(workspace), tool_name="Bash", stderr=text,
                       session_id=f"synthetic-{i // 2}", tool_use_id=str(i))
        start = perf_counter_ns()
        out = evaluate_post_tool_failure(payload, state_dir=get_state_dir())
        times.append((perf_counter_ns() - start) / 1e6)
        responses.append({k: out[k] for k in ("decision", "exit_code", "hookSpecificOutput",
                                             "additionalContext", "classification")})
    disabled_imports = [k for k in ("numpy", "aetheris_microbrains.r32_bench",
                                    "aetheris_microbrains.r30_shadow") if k in sys.modules]
    records = []
    faults = Counter()
    if mode != "disabled":
        # The duplicate and injected errors are outside performance samples.
        original(payload, failure=True, counts=counts)
        with experience.database(workspace) as db:
            records = db.execute(
                "SELECT event,session,revision,architecture,prediction,reason,baseline "
                "FROM shadow_observations ORDER BY event"
            ).fetchall()
        from unittest.mock import patch
        import sqlite3

        with patch.object(experience, "database", side_effect=sqlite3.OperationalError()):
            original(dict(payload, tool_use_id="busy"), failure=True, counts=faults)
        path.write_bytes(b"invalid")
        original(payload, failure=True, counts=faults)
    print(json.dumps(dict(
        startup_ms=(started - request["start_ns"]) / 1e6,
        setup_ms=(ready - started) / 1e6, times=times, inner=inner,
        counts=counts, faults=faults, recorded=len(records), rows_digest=_digest(records),
        response_digest=_digest(responses), imports=disabled_imports,
    )))


def _latency(samples, seed):
    from .r32_bench import _summary

    out = dict(n=len(samples), first_ms=samples[0], **_summary(samples))
    rng = random.Random(seed)
    draws = sorted(_summary(rng.choices(samples, k=len(samples)))["p95"] for _ in range(1000))
    out["p95_bootstrap_ci95_ms"] = [draws[24], draws[974]] if len(samples) >= 20 else None
    return out


def replay(rows=12, seed=33):
    from . import r30, r30_shadow as shadow
    from .r32_bench import _encode

    data = r30.dataset()
    pool = data[shadow.DOMAIN]["test"]
    if not 1 <= rows <= len(pool):
        raise ValueError("Invalid replay size")
    fixtures = random.Random(seed).sample(pool, rows)
    _, model = r30.tournament(shadow.DOMAIN, data, with_test=False)
    model["trial"] = shadow.make_trial(model["revision"], time.time())
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("disabled", "json", "indexed"):
            root = Path(tmp) / mode
            root.mkdir()
            state = str((root / "state").resolve())
            if mode != "disabled":
                (root / "snapshot").write_bytes(_encode(model, mode))
            env = dict(os.environ, AETHERIS_STATE_DIR=state)
            command = [sys.executable, "-S"]
            command += ["-c", "import sys; sys.path.insert(0,sys.argv[1]); "
                        "from aetheris_microbrains.r33 import _worker; _worker()",
                        str(Path(__file__).resolve().parents[1])]
            start = perf_counter_ns()
            proc = subprocess.run(
                command, input=json.dumps(dict(mode=mode, state=state, start_ns=start,
                                               texts=[row[0] for row in fixtures])),
                env=env, text=True, capture_output=True, check=True, timeout=300,
            )
            elapsed = (perf_counter_ns() - start) / 1e6
            result = json.loads(proc.stdout)
            result["process_total_ms"] = elapsed
            result["caller_ms"] = _latency(result.pop("times"), seed)
            inner = result.pop("inner")
            result["observer_ms"] = _latency(inner, seed) if inner else None
            if mode == "disabled":
                if result["imports"] or list(root.rglob("performance.sqlite")):
                    raise ValueError("Disabled observer imported models or opened ledger")
            else:
                if (result["counts"] != {"inserted": rows, "duplicate": 1}
                        or result["recorded"] != rows or result["faults"] != {"snapshot_error": 1, "storage_error": 1}
                        or len(inner) != rows):
                    raise ValueError("Replay counts do not reconcile")
                result.pop("imports")
            results[mode] = result
    if len({r["response_digest"] for r in results.values()}) != 1:
        raise ValueError("Hook response mismatch")
    if results["json"]["rows_digest"] != results["indexed"]["rows_digest"]:
        raise ValueError("Observer row mismatch")
    return dict(schema_version=1, seed=seed, fixtures=r30.digest(fixtures),
                baseline_reference=model["trial"]["reference"], revision=model["revision"],
                promotion_allowed=False, modes=results)
