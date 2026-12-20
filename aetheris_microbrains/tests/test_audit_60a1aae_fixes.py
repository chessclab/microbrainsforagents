"""Remediation tests for independent audit findings at 60a1aae (P1–P3)."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import threading
from pathlib import Path

import pytest

from aetheris_microbrains import runtime_probe
from aetheris_microbrains.core import microkernel_client as mk_mod
from aetheris_microbrains.core import rust_shim
from aetheris_microbrains.core.microkernel_client import (
    MicrokernelClient,
    MicrokernelRPCError,
    MicrokernelUnavailableError,
)


# ---------------------------------------------------------------------------
# P1: runtime_probe.py contract tests (pass / degraded / fail)
# ---------------------------------------------------------------------------


def test_runtime_probe_native_unavailable_and_wrong_result(monkeypatch):
    monkeypatch.setattr(rust_shim, "find_aetheris_gate_cdylib", lambda: None)
    assert runtime_probe.native() == {"status": "unavailable"}

    class _BadLib:
        def __init__(self, path):
            if Path(path).name in ("incompatible.bin", "missing.bin"):
                raise OSError("bad artifact")

        def watchdog_scale(self, *_args):
            return 0.99

    monkeypatch.setattr(rust_shim, "find_aetheris_gate_cdylib", lambda: "fake.so")
    monkeypatch.setattr(rust_shim, "NativeRTGateLib", _BadLib)
    with pytest.raises(ValueError, match="wrong runtime"):
        runtime_probe.native()

    class _GoodLib(_BadLib):
        def watchdog_scale(self, *_args):
            return 0.5

    monkeypatch.setattr(rust_shim, "NativeRTGateLib", _GoodLib)
    monkeypatch.setattr(runtime_probe, "identity", lambda _p: "a" * 64)
    assert runtime_probe.native() == {"status": "passed", "sha256": "a" * 64}


def test_runtime_probe_worker_and_probe_fail_closed(monkeypatch):
    monkeypatch.setattr(runtime_probe, "native", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    res = runtime_probe.worker("native")
    assert res == {"status": "failed", "reason": "RuntimeError"}

    calls = []

    def _fake_run(argv, **_kw):
        target = argv[-1]
        calls.append(target)
        if target == "hosts":
            raise subprocess.TimeoutExpired(argv, 90)
        if target == "adapters":
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"status": "passed", "n": 1}))
        if target == "optimized":
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"status": "passed", "n": 2}))
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"status": "unavailable"}))

    monkeypatch.setattr(subprocess, "run", _fake_run)
    report = runtime_probe.probe()
    assert set(calls) == {"hosts", "native", "adapters", "optimized"}
    assert report["checks"]["hosts"] == {"status": "failed", "reason": "worker_failure"}
    assert report["checks"]["native"] == {"status": "unavailable"}
    assert report["checks"]["optimized"] == {"status": "failed", "reason": "optimization_mismatch"}


def test_runtime_probe_host_matrix_runs(monkeypatch):
    monkeypatch.setattr(runtime_probe.importlib.util, "find_spec", lambda _name: None)
    data = asyncio.run(runtime_probe.host_matrix())
    assert data["status"] == "passed"
    assert data["mcp"] == "unavailable"
    assert len(data["fixtures"]) == 2
    assert data["fixtures"][0]["decision"] == "allow"
    assert data["fixtures"][1]["decision"] != "allow"


# ---------------------------------------------------------------------------
# P2: rust_shim.py fault-injection tests
# ---------------------------------------------------------------------------


def test_rust_shim_missing_and_invalid_artifacts(monkeypatch, tmp_path):
    monkeypatch.setenv("AETHERIS_GATE_BIN", str(tmp_path / "does-not-exist"))
    monkeypatch.setattr(rust_shim.shutil, "which", lambda _name: None)
    # Force non-packaged lookup path to confirm fallback to Python hook.
    monkeypatch.setattr(rust_shim, "find_aetheris_gate", lambda repo_root=None: None)
    exe, argv = rust_shim.build_hook_command(
        "claude", event_args=["pre-tool-use"], extra_args=[], use_rust_shim=True, repo_root=tmp_path
    )
    assert Path(exe) == Path(rust_shim.sys.executable)
    assert "-I" in argv

    bad_lib = tmp_path / "corrupt.dll"
    bad_lib.write_bytes(b"not a shared library")
    with pytest.raises((OSError, ValueError, RuntimeError)):
        rust_shim.NativeRTGateLib(bad_lib)


def test_rust_shim_packaged_check_and_env_override(monkeypatch, tmp_path):
    fake_bin = tmp_path / "aetheris-gate"
    fake_bin.write_bytes(b"stub")
    monkeypatch.setenv("AETHERIS_GATE_BIN", str(fake_bin))
    assert rust_shim.find_aetheris_gate() == str(fake_bin)

    monkeypatch.setenv("AETHERIS_GATE_CDYLIB", str(fake_bin))
    assert rust_shim.find_aetheris_gate_cdylib() == str(fake_bin)


# ---------------------------------------------------------------------------
# P2: microkernel_client.py fault-injection tests
# ---------------------------------------------------------------------------


def test_microkernel_client_state_file_and_version_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(mk_mod, "find_aetheris_kernel_binary", lambda: None)
    client = MicrokernelClient(state_dir=tmp_path, fallback_on_unavailable=False, auto_spawn=False)
    with pytest.raises(MicrokernelUnavailableError, match="not found"):
        client._load_endpoint_info()

    state = tmp_path / mk_mod.KERNEL_STATE_FILENAME
    state.write_text("{not-json", encoding="utf-8")
    with pytest.raises(MicrokernelUnavailableError, match="invalid kernel state"):
        client._load_endpoint_info()

    state.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(MicrokernelUnavailableError, match="JSON object"):
        client._load_endpoint_info()

    state.write_text(json.dumps({"port": 12345, "version": 99}), encoding="utf-8")
    with pytest.raises(MicrokernelUnavailableError, match="unsupported kernel protocol"):
        client._load_endpoint_info()

    state.write_text(json.dumps({"version": 1}), encoding="utf-8")
    with pytest.raises(MicrokernelUnavailableError, match="no usable"):
        client._connect_socket(client._load_endpoint_info())

    state.write_text(json.dumps({"port": -1, "version": 1}), encoding="utf-8")
    with pytest.raises(MicrokernelUnavailableError, match="invalid kernel port"):
        client._connect_socket(client._load_endpoint_info())


def _serve_one_shot(reply: bytes) -> tuple[int, threading.Thread]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(5.0)
    port = srv.getsockname()[1]

    def _run() -> None:
        try:
            conn, _ = srv.accept()
            with conn:
                conn.settimeout(2.0)
                conn.recv(4096)
                if reply:
                    conn.sendall(reply)
        except OSError:
            return
        finally:
            srv.close()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return port, t


def test_microkernel_client_rpc_faults_and_fallback(tmp_path):
    # Empty response (connection closed immediately)
    port, t = _serve_one_shot(b"")
    cl = MicrokernelClient(state_dir=tmp_path, port=port, timeout_s=1.0, fallback_on_unavailable=False)
    with pytest.raises(MicrokernelUnavailableError, match="without response"):
        cl._rpc_call("ping", {})
    t.join(timeout=2)

    # Malformed JSON response
    port, t = _serve_one_shot(b"not-json\n")
    cl = MicrokernelClient(state_dir=tmp_path, port=port, timeout_s=1.0, fallback_on_unavailable=False)
    with pytest.raises(MicrokernelUnavailableError, match="invalid JSON-RPC"):
        cl._rpc_call("ping", {})
    t.join(timeout=2)

    # Non-dict JSON response
    port, t = _serve_one_shot(b"[1,2]\n")
    cl = MicrokernelClient(state_dir=tmp_path, port=port, timeout_s=1.0, fallback_on_unavailable=False)
    with pytest.raises(MicrokernelUnavailableError, match="must be an object"):
        cl._rpc_call("ping", {})
    t.join(timeout=2)

    # Explicit JSON-RPC error
    err_resp = json.dumps({"jsonrpc": "2.0", "id": "1", "error": {"code": -32001, "message": "denied"}}) + "\n"
    port, t = _serve_one_shot(err_resp.encode("utf-8"))
    cl = MicrokernelClient(state_dir=tmp_path, port=port, timeout_s=1.0, fallback_on_unavailable=False)
    with pytest.raises(MicrokernelRPCError, match="denied"):
        cl._rpc_call("ping", {})
    t.join(timeout=2)

    # Fallback mode returns python_fallback on unreachable server
    fb = MicrokernelClient(state_dir=tmp_path, fallback_on_unavailable=True, auto_spawn=False)
    ping_res = fb.ping()
    assert ping_res["backend"] == "python_fallback"


# ---------------------------------------------------------------------------
# P2: Registry-wired tools & brain_merger smoke tests (optional numpy)
# ---------------------------------------------------------------------------


def test_microbrain_lab_and_incubator_and_merger_smoke(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from aetheris_microbrains.core.brain_merger import NeuroBrainMerger
    from aetheris_microbrains.core.brain_nursery import AutonomousBrainNursery
    from aetheris_microbrains.tools import microbrain_lab, neuro_brain_incubator

    d_res = microbrain_lab.main(action="dendritic_forward", input_vector=[0.1, -0.2, 0.3, 0.4])
    assert d_res["success"] is True
    assert d_res["action"] == "dendritic_forward"
    assert "wrapper_latency_ms" in d_res

    missing_vec = microbrain_lab.main(action="dendritic_forward")
    assert missing_vec["success"] is False

    ssm_res = microbrain_lab.main(action="ssm_step", input_vector=[0.2, 0.1, -0.1, 0.0], reset_state=True)
    assert ssm_res["success"] is True

    # Isolate nursery writes to tmp_path so tests never touch package store.
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    nursery = AutonomousBrainNursery.get_instance()
    listed = neuro_brain_incubator.run(action="list_brains")
    assert listed["success"] is True
    assert listed["action"] == "list_brains"

    bad_compile = neuro_brain_incubator.run(action="compile_rule", domain_name="audit_smoke")
    assert bad_compile["success"] is False

    name_a = "audit_smoke_a"
    name_b = "audit_smoke_b"
    name_fused_slerp = "audit_smoke_fused_slerp"
    name_fused_ties = "audit_smoke_fused_ties"
    try:
        a = nursery.grow_brain_for_domain(name_a, rules={"alpha": "run"}, d_model=16, n_heads=2)
        b = nursery.grow_brain_for_domain(name_b, rules={"beta": "stop"}, d_model=16, n_heads=2)
        merger = NeuroBrainMerger.get_instance()
        assert merger.merge_brains_ties(["nonexistent_only"], name_fused_ties) is None
        fused_slerp = merger.merge_two_brains_slerp(a.name, b.name, name_fused_slerp, interpolation_weight=0.5)
        assert fused_slerp is not None
        fused_ties = merger.merge_brains_ties([a.name, b.name], name_fused_ties)
        assert fused_ties is not None
    finally:
        for nm in (name_a, name_b, name_fused_slerp, name_fused_ties):
            nursery.active_brains.pop(f"neuro_{nm}", None)
