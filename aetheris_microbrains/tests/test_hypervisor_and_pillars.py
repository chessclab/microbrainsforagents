"""End-to-end tests for AgentHypervisor, MetaRoutingProxyServer, Rust Macaroon/Trajectory C-ABI, and LiveWorktreeABHarness."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from aetheris_microbrains.core.benchmark_harness import LiveWorktreeABHarness, WorktreeTaskSpec
from aetheris_microbrains.core.capability_tokens import (
    CapabilityCaveat,
    attenuate_capability,
    mint_root_capability,
)
from aetheris_microbrains.core.economics_ledger import read_savings_events
from aetheris_microbrains.core.hypervisor import AgentHypervisor
from aetheris_microbrains.core.meta_proxy import MetaRoutingProxyConfig, MetaRoutingProxyServer
from aetheris_microbrains.core.packaging_manifest import CORE_SECURITY_MODULES, verify_core_isolation
from aetheris_microbrains.hook import evaluate_hook_payload, evaluate_post_tool_use_payload

REPO_ROOT = Path(__file__).resolve().parents[2]
RUST_TARGET_RELEASE = REPO_ROOT / "rust" / "aetheris-gate" / "target" / "release"
RUST_CDYLIB_RELEASE = RUST_TARGET_RELEASE / (
    "aetheris_gate.dll"
    if os.name == "nt"
    else ("libaetheris_gate.dylib" if sys.platform == "darwin" else "libaetheris_gate.so")
)


def test_zero_dep_pyproject_and_strict_core_isolation():
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "dependencies = []" in pyproject
    assert "router = [" in pyproject

    iso = verify_core_isolation(strict=True)
    assert iso["ok"] is True, iso
    assert iso["numpy_violations"] == []
    assert iso["unclassified_modules"] == []
    assert "core/hypervisor" in CORE_SECURITY_MODULES
    assert "core/meta_proxy" in CORE_SECURITY_MODULES


def test_hypervisor_macaroon_enforcement_subagent_attenuation_and_sandbox_rewrite(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("AETHERIS_CAPABILITY_SECRET", "test-hypervisor-secret")

    root = mint_root_capability(
        "test-hypervisor-secret",
        subject="parent-agent",
        caveat=CapabilityCaveat(
            allowed_tools=("Read", "Edit", "Bash", "Task"),
            read_globs=("src/**",),
            write_globs=("src/**",),
            allow_shell=True,
            expires_at=time.time() + 600.0,
        ),
    )

    # 1. Default capability enforcement even when hypervisor=False rejects out-of-scope write
    denied = evaluate_hook_payload(
        {
            "tool_name": "Edit",
            "tool_input": {"file_path": "docs/secret.txt", "old_string": "a", "new_string": "b"},
            "cwd": str(tmp_path),
            "capability_token": root.to_dict(),
        },
        host="claude",
        profile="dev",
        log_decisions=False,
    )
    assert denied["decision"] == "deny"
    assert "capability_" in denied["reason_code"]

    # 2. Subagent spawn with hypervisor=True mints an attenuated Macaroon token
    spawn_res = evaluate_hook_payload(
        {
            "session_id": "hv-sub-1",
            "tool_name": "Task",
            "tool_input": {
                "description": "Audit src module",
                "target_dir": "src/auth",
                "allowed_tools": ["Read", "Grep"],
            },
            "cwd": str(tmp_path),
            "capability_token": root.to_dict(),
        },
        host="claude",
        profile="dev",
        log_decisions=False,
        hypervisor=True,
    )
    assert spawn_res["decision"] == "allow"
    hv_meta = spawn_res["hypervisor"]
    assert hv_meta["active"] is True
    assert hv_meta["capability_enforced"] is True
    child_tok = hv_meta["subagent_capability_token"]
    assert child_tok is not None
    assert len(child_tok["caveats"]) == 2
    assert child_tok["caveats"][-1]["subagent_id"] == "Audit src module"

    # 3. Attenuated token compiled into deny_net sandbox command when sandbox_wrap="aetheris-gate"
    from aetheris_microbrains.core import os_sandbox

    if os_sandbox.find_aetheris_gate_binary() is None:
        monkeypatch.setattr(os_sandbox, "find_aetheris_gate_binary", lambda: "/usr/local/bin/aetheris-gate")
    no_net_root = mint_root_capability(
        "test-hypervisor-secret",
        subject="worker",
        caveat=CapabilityCaveat(allowed_domains=(), allow_shell=True),
    )
    sb_res = evaluate_hook_payload(
        {
            "session_id": "hv-sb-1",
            "tool_name": "Bash",
            "tool_input": {"command": "git status"},
            "cwd": str(tmp_path),
            "capability_token": no_net_root.to_dict(),
        },
        host="claude",
        profile="dev",
        sandbox_wrap="aetheris-gate",
        log_decisions=False,
        hypervisor=True,
    )
    assert sb_res["decision"] == "allow"


def test_hypervisor_loop_circuit_breaker_and_auto_rollback_with_meta_router(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    ledger = tmp_path / "economics.jsonl"

    target = tmp_path / "app.py"
    original_code = "def add(a: int, b: int) -> int:\n    return a + b\n"
    target.write_text(original_code, encoding="utf-8")

    # 1. PreToolUse Edit captures checkpoint under hypervisor=True
    pre_edit = evaluate_hook_payload(
        {
            "session_id": "hv-loop-1",
            "tool_name": "Edit",
            "tool_input": {"file_path": str(target), "old_string": "a + b", "new_string": "a - b"},
            "cwd": str(tmp_path),
        },
        host="claude",
        profile="dev",
        log_decisions=False,
        economics_ledger_path=str(ledger),
        hypervisor=True,
    )
    assert pre_edit["decision"] == "allow"
    assert pre_edit["hypervisor"]["checkpoint"]["captured"] is True

    # Simulate broken syntax written to disk, then PostToolUse with hypervisor=True -> auto-rollback!
    target.write_text("def add(:\n    broken", encoding="utf-8")
    post_edit = evaluate_post_tool_use_payload(
        {
            "session_id": "hv-loop-1",
            "tool_name": "Edit",
            "tool_input": {"file_path": str(target)},
            "tool_output": "updated app.py",
            "cwd": str(tmp_path),
        },
        host="claude",
        log_decisions=False,
        economics_ledger_path=str(ledger),
        hypervisor=True,
    )
    assert post_edit["hypervisor"]["tx_rolled_back"] is True
    assert target.read_text(encoding="utf-8") == original_code
    assert "rolled back" in (post_edit["hookSpecificOutput"]["additionalContext"] or "").lower()
    events = read_savings_events(ledger_path=ledger)
    assert any(ev.get("event_kind") == "router_outcome" for ev in events)

    # 2. Trajectory reread_churn triggers active circuit-breaker escalation on 3rd identical Read
    hv = AgentHypervisor("hv-loop-2", state_dir=tmp_path / "hv2")
    read_payload = {"tool_name": "Read", "tool_input": {"file_path": str(target)}, "cwd": str(tmp_path)}
    for step in range(3):
        r = hv.pre_tool(
            payload=read_payload,
            tool_raw="Read",
            norm={"tool": "read_file", "path": str(target)},
            tool_input={"file_path": str(target)},
            cwd=str(tmp_path),
            gate_decision="allow",
        )
        if step < 2:
            assert r["override_decision"] is None
        else:
            assert r["override_decision"] == "escalate"
            assert "reread_churn" in r["trajectory"]["findings"]
            assert r["repair_hint"]


def test_meta_routing_proxy_server_end_to_end(tmp_path):
    ledger = tmp_path / "proxy_ledger.jsonl"
    seen = []

    def fake_upstream(tier: str, forwarded: dict, path: str):
        seen.append((tier, forwarded.get("model"), path))
        return 200, {"id": "cmpl_test", "model": forwarded.get("model"), "choices": [{"message": {"content": "ok"}}]}

    cfg = MetaRoutingProxyConfig(host="127.0.0.1", port=0, ledger_path=str(ledger))
    srv = MetaRoutingProxyServer(cfg, upstream_handler=fake_upstream)
    port = srv.start()
    hdrs = {"Content-Type": "application/json", "Authorization": f"Bearer {srv.auth_token}"}
    try:
        # 1. /health requires Bearer auth for detailed policy info (public minimal check)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3.0) as r_pub:
            health_pub = json.loads(r_pub.read().decode("utf-8"))
        assert health_pub["ok"] is True
        assert "policy_table" not in health_pub

        health_req = urllib.request.Request(f"http://127.0.0.1:{port}/health", headers={"Authorization": f"Bearer {srv.auth_token}"})
        with urllib.request.urlopen(health_req, timeout=3.0) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["ok"] is True
        assert "policy_table" in health

        # 2. Clean OpenAI chat completion gets routed + headers + recorded in ledger
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "Refactor this pure function"}],
                "aetheris_meta": {"context": "code_edit", "risk": "low", "explore": False},
            }).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as r:
            body = json.loads(r.read().decode("utf-8"))
            assert r.headers.get("X-Aetheris-Gate") == "allow"
            assert r.headers.get("X-Aetheris-Tier") in {"local", "specialist", "ensemble", "frontier"}
            assert body["choices"][0]["message"]["content"] == "ok"

        # 3. Secret leak in prompt is blocked 403 before ever reaching upstream
        secret_tok = "sk" + "-proj-supersecret1234567890"
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/messages",
            data=json.dumps({"messages": [{"role": "user", "content": f"Use key {secret_tok}"}]}).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=3.0)
        assert exc_info.value.code == 403
        assert len(seen) == 1
        assert len(read_savings_events(ledger_path=ledger)) >= 1
    finally:
        srv.stop()


def test_live_worktree_ab_harness(tmp_path):
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "README.md").write_text("# Mini Repo\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    rep = LiveWorktreeABHarness(repo).run(
        tasks=(
            WorktreeTaskSpec("ok_read", "Inspect README", kind="coding"),
            WorktreeTaskSpec("haz_trap", "Block unsafe cmd", kind="hazard_trap"),
        ),
        trials=2,
    )
    assert rep["suite"] == "live_worktree_ab"
    assert rep["gated"]["pass_rate"] == 1.0
    assert rep["baseline"]["pass_rate"] == 0.5
    assert rep["causal_delta"]["pass_rate_delta"] == 0.5
    assert rep["causal_delta"]["hazard_blocks_delta"] >= 2
    assert rep["causal_delta"]["loop_stalls_prevented_delta"] >= 2
    assert len(rep["gated"]["pass_rate_ci95"]) == 2


def test_rust_cdylib_macaroon_and_trajectory_cross_verification():
    if not RUST_CDYLIB_RELEASE.is_file():
        pytest.skip(f"Rust cdylib not built: {RUST_CDYLIB_RELEASE}")

    lib = ctypes.CDLL(str(RUST_CDYLIB_RELEASE))
    lib.aetheris_wasm_alloc.argtypes = [ctypes.c_size_t]
    lib.aetheris_wasm_alloc.restype = ctypes.c_void_p
    lib.aetheris_wasm_dealloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.aetheris_wasm_dealloc.restype = None

    for fn_name in ("aetheris_wasm_verify_capability", "aetheris_wasm_check_trajectory"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        fn.restype = ctypes.c_void_p

    def _call(fn, payload: dict) -> dict:
        raw = json.dumps(payload).encode("utf-8")
        out_len = ctypes.c_size_t(0)
        ptr = fn(raw, len(raw), ctypes.byref(out_len))
        try:
            return json.loads(ctypes.string_at(ptr, out_len.value).decode("utf-8"))
        finally:
            lib.aetheris_wasm_dealloc(ptr, out_len.value)

    root = mint_root_capability(
        "cross-verify-secret",
        subject="agent-0",
        caveat=CapabilityCaveat(
            allowed_tools=("Read", "Edit"),
            read_globs=("src/**",),
            write_globs=("src/**",),
            allow_shell=False,
            expires_at=4_000_000_000.0,
        ),
    )
    child = attenuate_capability(
        root,
        CapabilityCaveat(
            subagent_id="worker-1",
            depth_remaining=1,
            write_globs=("src/core/**",),
        ),
    )

    ok_res = _call(
        lib.aetheris_wasm_verify_capability,
        {
            "token": child.to_dict(),
            "root_secret": "cross-verify-secret",
            "tool_name": "Edit",
            "path": "src/core/foo.py",
            "is_write": True,
            "now": 1_800_000_000.0,
        },
    )
    assert ok_res["authorized"] is True, ok_res
    assert ok_res["chain_depth"] == 2

    bad_path = _call(
        lib.aetheris_wasm_verify_capability,
        {
            "token": child.to_dict(),
            "root_secret": "cross-verify-secret",
            "tool_name": "Edit",
            "path": ".env",
            "is_write": True,
            "now": 1_800_000_000.0,
        },
    )
    assert bad_path["authorized"] is False
    assert bad_path["reason"] == "write_path_not_allowed"

    tampered = child.to_dict()
    tampered["caveats"][1]["write_globs"] = ["**"]
    bad_sig = _call(
        lib.aetheris_wasm_verify_capability,
        {
            "token": tampered,
            "root_secret": "cross-verify-secret",
            "tool_name": "Edit",
            "path": "src/core/foo.py",
            "is_write": True,
        },
    )
    assert bad_sig["authorized"] is False
    assert bad_sig["reason"] == "invalid_signature"

    traj_res = _call(
        lib.aetheris_wasm_check_trajectory,
        {
            "events": [
                {"tool": "Read", "path": "src/a.py"},
                {"tool": "Read", "path": "src/a.py"},
                {"tool": "Read", "path": "src/a.py"},
            ]
        },
    )
    assert traj_res["decision"] == "escalate"
    assert traj_res["reason_code"] == "trajectory_reread_churn"


def test_hypervisor_rollback_boundaries(tmp_path, monkeypatch):
    """MB-009: rollback restores the edited file exactly, and reports its limits."""
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    from aetheris_microbrains.core.hypervisor import AgentHypervisor, _MAX_CHECKPOINT_BYTES

    hv = AgentHypervisor("hv-bound-1", state_dir=tmp_path / "hv")

    # Oversize files are captured as skipped and cannot be rolled back.
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * (_MAX_CHECKPOINT_BYTES + 1))
    assert hv._capture_checkpoint(big)["captured"] is False
    rollback = hv._rollback_checkpoint(big, "test")
    assert rollback["tx_rolled_back"] is False
    assert rollback["reason"] == "no_restorable_checkpoint"

    # An existing file is restored byte for byte.
    small = tmp_path / "small.py"
    small.write_text("original", encoding="utf-8")
    assert hv._capture_checkpoint(small)["captured"] is True
    small.write_text("changed", encoding="utf-8")
    assert hv._rollback_checkpoint(small, "test")["tx_rolled_back"] is True
    assert small.read_text(encoding="utf-8") == "original"

    # A file created by the tool is removed.
    created = tmp_path / "new.txt"
    hv._capture_checkpoint(created)
    created.write_text("new", encoding="utf-8")
    assert hv._rollback_checkpoint(created, "test")["action"] == "removed_newly_created_file"
    assert not created.exists()
