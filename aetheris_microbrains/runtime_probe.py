"""Explicit installed-runtime checks. All probes use synthetic input in temporary state."""

import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def identity(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def adapters():
    from .blackbox.adapters import ADAPTERS
    from .blackbox.recorder import Recorder
    from .evidence_snapshot import snapshot

    paths = dict(
        aura="flight/ledger.jsonl",
        microbrains="frames.jsonl",
        ouroboros="logs/events.jsonl",
        rsi="evidence.jsonl",
    )
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, relative in paths.items():
            src = Path(tmp) / name
            src.mkdir()
            dest = Path(tmp) / (name + "-run")
            rows = []
            for phase in ("missing", "malformed", "resumed"):
                if phase != "missing":
                    file = src / relative
                    file.parent.mkdir(exist_ok=True)
                    file.write_text(
                        "invalid json\n" if phase == "malformed" else "{}\n"
                    )
                with Recorder.open(dest) as rec:
                    report = ADAPTERS[name]().import_run(src, rec)
                events, _, _ = snapshot(dest)
                rows.append(
                    dict(
                        phase=phase,
                        events=report.events,
                        skipped=report.skipped,
                        errors=len(report.errors),
                        chain_length=len(events),
                    )
                )
            if not rows[1]["skipped"] and not rows[1]["errors"]:
                raise ValueError("unreported malformed evidence")
            if not all(
                a["chain_length"] < b["chain_length"] for a, b in zip(rows, rows[1:])
            ):
                raise ValueError("resumed chain did not grow")
            result[name] = rows
    return result


async def host_matrix():
    from .sdk import preflight
    from .hook import evaluate_hook_payload, evaluate_post_tool_use_payload

    server = None
    if importlib.util.find_spec("mcp"):
        from .mcp_server import build_mcp_server

        server = build_mcp_server()
    rows = []
    for tool, arguments in (
        ("Bash", dict(command="ls -la")),
        ("Read", dict(file_path=".env")),
    ):
        payload = dict(tool_name=tool, tool_input=arguments)
        sdk = preflight(payload)
        hook = evaluate_hook_payload(payload, profile="strict", host="generic")
        proc = subprocess.run(
            [
                sys.executable,
                *(["-S"] if sys.flags.no_site else []),
                "-m",
                "aetheris_microbrains.hook",
                "--host",
                "generic",
                "--profile",
                "strict",
            ],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=30,
        )
        cli = json.loads(proc.stdout)
        responses = [sdk, hook, cli]
        if server:
            call = await server.call_tool(
                "microbrain_preflight_check",
                dict(tool_name=tool, profile="strict", **arguments),
            )
            content = call[0] if isinstance(call, tuple) else call
            responses.append(json.loads(content[0].text))
        keys = ("decision", "reason_code", "exit_code")
        if (
            any(
                tuple(r[k] for k in keys) != tuple(sdk[k] for k in keys)
                for r in responses
            )
            or proc.returncode != sdk["exit_code"]
        ):
            raise ValueError("preflight disagreement")
        if (sdk["decision"] == "allow") != (tool == "Bash"):
            raise ValueError("unexpected fixture verdict")
        rows.append(
            dict(
                decision=sdk["decision"],
                reason=sdk["reason_code"],
                exit_code=proc.returncode,
                action=hook["host_action"],
                authorizes_execution=cli["authorizes_execution"],
            )
        )
    scrub = evaluate_post_tool_use_payload(
        dict(tool_name="Read", tool_response="fixture"), host="generic"
    )
    return dict(
        status="passed",
        fixtures=rows,
        scrub_backend=scrub["scrub_backend"],
        mcp="passed" if server else "unavailable",
    )


def native():
    from .core.rust_shim import NativeRTGateLib, find_aetheris_gate_cdylib

    with tempfile.TemporaryDirectory() as work:
        candidate = Path(work) / "incompatible.bin"
        for path in (candidate, candidate.with_name("missing.bin")):
            candidate.write_bytes(b"fixture")
            try:
                NativeRTGateLib(path)
            except (OSError, ValueError, RuntimeError, AttributeError):
                continue
            raise ValueError("invalid native artifact accepted")
    path = find_aetheris_gate_cdylib()
    if not path:
        return dict(status="unavailable")
    lib = NativeRTGateLib(path)
    if lib.watchdog_scale(60.0, 50.0, 20.0) != 0.5:
        raise ValueError("wrong runtime")
    return dict(status="passed", sha256=identity(path))


def worker(target):
    try:
        if target == "candidate":
            from .core.analytical_micro_transformer import (
                AnalyticalMicroTransformer as Model,
            )
            from .tools.microbrain import _load_brain
            from .model_registry import store, artifacts, check_name
            import shutil

            name, folder = json.loads(os.environ["MB_PROBE_MODEL"])
            check_name(name)
            store().mkdir(parents=True, exist_ok=True)
            meta, weights = artifacts(Path(folder), name)
            for path in (meta, weights):
                shutil.copyfile(path, store() / path.name)
            model = _load_brain(name)
            if not isinstance(model, Model) or model.weights_sha256 != identity(
                weights
            ):
                raise ValueError("worker did not load candidate")
            data = asyncio.run(host_matrix())
            data.update(revision=model.revision_id, weights=identity(weights))
            return data
        if target == "hosts":
            return asyncio.run(host_matrix())
        if target == "native":
            return native()
        if not importlib.util.find_spec("pydantic"):
            return dict(status="unavailable")
        return dict(status="passed", adapters=adapters())
    except Exception as exc:
        return dict(status="failed", reason=type(exc).__name__)


def probe(candidate=None):
    package = Path(__file__).resolve().parent
    revision = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        if "tests" not in path.relative_to(package).parts:
            revision.update(path.relative_to(package).as_posix().encode())
            revision.update(bytes.fromhex(identity(path)))
    results = {}
    for target in (
        ("candidate",) if candidate else ("hosts", "native", "adapters", "optimized")
    ):
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.upper().startswith(("AETHERIS_", "PYTHON"))
            }
            env.update(
                PYTHONPATH=str(package.parent),
                PYTHONDONTWRITEBYTECODE="1",
                AETHERIS_STATE_DIR=tmp,
            )
            if candidate:
                env["MB_PROBE_MODEL"] = json.dumps(candidate)
            flags = ["-O"] if target == "optimized" else []
            if sys.flags.no_site:
                flags.append("-S")
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        *flags,
                        "-m",
                        "aetheris_microbrains.runtime_probe",
                        target,
                    ],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    timeout=90,
                    check=True,
                )
                results[target] = json.loads(proc.stdout)
            except (ValueError, OSError, subprocess.SubprocessError):
                results[target] = dict(status="failed", reason="worker_failure")
    if not candidate and results["adapters"] != results["optimized"]:
        results["optimized"] = dict(status="failed", reason="optimization_mismatch")
    return dict(
        python=sys.version.split()[0],
        platform=sys.platform,
        package_sha256=revision.hexdigest(),
        checks=results,
    )


if __name__ == "__main__":
    print(json.dumps(worker(sys.argv[1])))
