"""End-to-end resilience, RIL ordering, TCB assurance-level, and doc-sync tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_rust_binary(stem: str) -> Path:
    exe = f"{stem}.exe" if sys.platform == "win32" else stem
    for cand in (
        REPO_ROOT / "rust" / "aetheris-gate" / "target" / "release" / exe,
        REPO_ROOT / "aetheris_microbrains" / "_bin" / exe,
    ):
        if cand.is_file():
            return cand
    pytest.skip(f"Rust binary {stem!r} not built in this environment")


def _wait_for_state(path: Path) -> None:
    for _ in range(60):
        if path.is_file():
            return
        time.sleep(0.05)
    raise AssertionError(f"Kernel state file did not appear: {path}")


def test_minios_full_lifecycle_multi_fault_recovery(tmp_path):
    """Verify full Mini-OS cycle under concurrent VFS conflict + WAL crash/truncation."""
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient
    from aetheris_microbrains.core.workspace_vfs import TransactionalWorkspaceVFS

    kbin = _find_rust_binary("aetheris-kernel")
    k_state = tmp_path / "e2e_kernel"
    wal_file = k_state / "e2e_wal.jsonl"
    secret_val = "sk_live_e2e_chacha20_secret_999"

    # --- Phase 1: Live Mini-OS lifecycle (session_fork, quota, RFC 8439 secret, devfs, revocation) ---
    p1 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "e2e-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c1 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)

        fork_res = c1.session_fork("parent-e2e", "child-e2e", budget={"max_tokens": 100})
        assert fork_res.get("ok") is True

        c1.quota_set("child-e2e", {"max_tokens": 100})
        q1 = c1.quota_charge("child-e2e", tokens=65)
        assert q1.get("preempted") is False

        sec_res = c1.secret_register("E2E_STRIPE_KEY", secret_val, allowed_domains=["api.stripe.com"])
        assert sec_res.get("ok") is True

        dev_path = "/dev/actuator/e2e_arm"
        assert c1.dev_register(dev_path).get("ok") is True
        lease_res = c1.dev_lease(dev_path, "child-e2e", role="vla_policy", now_ms=1000, ttl_ms=500)
        assert lease_res.get("granted") is True or lease_res.get("outcome") in {"granted", "renewed"}
        write_ok = c1.dev_write(dev_path, "child-e2e", now_ms=1050)
        assert write_ok.get("allowed") is True

        # Cascading capability revocation must also revoke the child's devfs lease -> safe harbor
        rev_res = c1._rpc_call(
            "revoke_capability",
            {"token_id": "tok-child-e2e", "session_id": "child-e2e"},
        )
        assert rev_res.get("revoked") is True
        assert int(rev_res.get("dev_leases_revoked", 0)) == 1
        dstat = c1.dev_status(dev_path)
        assert dstat.get("safe_harbor_engaged") is True
        write_denied = c1.dev_write(dev_path, "child-e2e", now_ms=1060)
        assert write_denied.get("allowed") is False

        w1 = c1.wal_status()
        assert w1["enabled"] is True
        pre_crash_entries = int(w1["entries"])
        assert pre_crash_entries >= 4

        wal_text = wal_file.read_text(encoding="utf-8")
        assert "secret_register_enc" in wal_text
        assert "chacha20-poly1305" in wal_text
        assert secret_val not in wal_text
    finally:
        p1.terminate()
        p1.wait(timeout=5)
    (k_state / "aetheris_kernel.json").unlink(missing_ok=True)

    # --- Phase 2: Concurrent faults (VFS OCC conflict + torn WAL tail line) ---
    base_dir = tmp_path / "workspace"
    base_dir.mkdir()
    (base_dir / "app.py").write_text("x = 1\n", encoding="utf-8")

    vfs = TransactionalWorkspaceVFS(mount_root=tmp_path / "vfs")
    m_a = vfs.mount("s-a", base_dir, strategy="overlay")
    m_b = vfs.mount("s-b", base_dir, strategy="overlay")
    (m_a.mount_dir / "app.py").write_text("x = 10\n", encoding="utf-8")
    (m_b.mount_dir / "app.py").write_text("x = 20\n", encoding="utf-8")

    res_a = vfs.commit("s-a")
    assert res_a["committed"] is True
    assert (base_dir / "app.py").read_text(encoding="utf-8") == "x = 10\n"

    res_b = vfs.commit("s-b", allow_three_way_merge=True)
    assert res_b["committed"] is False
    assert res_b["reason"] == "base_conflict"
    assert "app.py" in res_b["conflicts"]
    assert (base_dir / "app.py").read_text(encoding="utf-8") == "x = 10\n"

    # Corrupt WAL tail simulating abrupt power-loss / partial JSON frame
    with wal_file.open("a", encoding="utf-8") as fh:
        fh.write('{"seq":99,"op":"revoke\n')

    # --- Phase 3: Restart kernel #2 -> fail-closed replay, ChaCha20-Poly1305 secret recovery, state consistency ---
    p2 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "e2e-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c2 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        w2 = c2.wal_status()
        assert w2["integrity_ok"] is False
        assert int(w2["entries"]) == pre_crash_entries

        # ChaCha20-Poly1305 encrypted secret replayed cleanly and still scrubs output
        scrubbed = c2.secret_scrub(f"leaked={secret_val}")
        assert secret_val not in scrubbed["text"]
        assert scrubbed["redacted_count"] == 1

        # Revoked token survived crash
        ver = c2.verify_capability({"token_id": "tok-child-e2e", "caveats": []}, "read_file", root_secret="s")
        assert ver["authorized"] is False
        assert ver["reason"] == "token_revoked"

        # Persisted quota spend (65 + 50 = 115 > 100) triggers preemption
        q2 = c2.quota_charge("child-e2e", tokens=50)
        assert q2["preempted"] is True

        # New WAL append after crash recovery heals chain
        c2.revoke_capability("tok-post-recovery")
    finally:
        p2.terminate()
        p2.wait(timeout=5)
    (k_state / "aetheris_kernel.json").unlink(missing_ok=True)

    # --- Phase 4: Restart kernel #3 -> WAL integrity restored and both revocations persisted ---
    p3 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "e2e-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c3 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        w3 = c3.wal_status()
        assert w3["integrity_ok"] is True
        assert c3.verify_capability({"token_id": "tok-child-e2e", "caveats": []}, "read_file", root_secret="s")["reason"] == "token_revoked"
        assert c3.verify_capability({"token_id": "tok-post-recovery", "caveats": []}, "read_file", root_secret="s")["reason"] == "token_revoked"
    finally:
        p3.terminate()
        p3.wait(timeout=5)


def test_ril_safety_core_runs_before_meta_router():
    """Verify Safety Core freshness and constraints run before MetaComputeRouter.route()."""
    from aetheris_microbrains.core.robotics_intelligence_layer import RoboticsIntelligenceLayer

    class RecordingRouter:
        def __init__(self) -> None:
            self.gate_decisions: list[str] = []

        def route(self, context: str, *, risk: str, gate_decision: str, **kwargs):
            self.gate_decisions.append(gate_decision)
            return SimpleNamespace(tier="local")

    now = time.time()

    # 1. Violated constraint -> Safety Core denies before router is called
    router_deny = RecordingRouter()
    ril_deny = RoboticsIntelligenceLayer(
        constraints={"c": lambda _s: -1.0},
        meta_router=router_deny,
    )
    v_deny = ril_deny.review([{"q": [0.0]}], state_observed_at_s=now, confidence=0.9, now_s=now)
    assert v_deny.action == "reject"
    assert v_deny.admitted is False
    assert router_deny.gate_decisions == ["deny"]

    # 2. Stale state -> Safety Core escalates before router is called
    router_stale = RecordingRouter()
    ril_stale = RoboticsIntelligenceLayer(
        constraints={"c": lambda _s: 1.0},
        meta_router=router_stale,
    )
    v_stale = ril_stale.review([{"q": [0.0]}], state_observed_at_s=now - 10.0, confidence=0.9, now_s=now)
    assert v_stale.action == "escalate"
    assert v_stale.admitted is False
    assert router_stale.gate_decisions == ["escalate"]

    # 3. Fresh + passing constraint -> Safety Core allows, router gets "allow"
    router_allow = RecordingRouter()
    ril_allow = RoboticsIntelligenceLayer(
        constraints={"c": lambda _s: 1.0},
        meta_router=router_allow,
    )
    v_allow = ril_allow.review([{"q": [0.0]}], state_observed_at_s=now, confidence=0.9, now_s=now)
    assert v_allow.action == "admit"
    assert v_allow.admitted is True
    assert router_allow.gate_decisions == ["allow"]


def test_verify_tcb_formal_assurance_levels(monkeypatch):
    """Verify verify_tcb_formal separates harness presence from Kani proof execution."""
    script_path = REPO_ROOT / "scripts" / "verify_tcb_formal.py"
    spec = importlib.util.spec_from_file_location("verify_tcb_formal_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(mod, "_is_kani_installed", lambda: (False, "absent"))
    monkeypatch.setattr(
        mod,
        "run_cargo_test",
        lambda manifest_path, *, require_cargo=False: {
            "executed": True,
            "status": "passed",
            "passed": True,
        },
    )

    res = mod.verify_tcb()
    assert res["ok"] is True
    assert res["assurance_level"] == "property_tested_harnesses_present"
    assert res["kani_executed"] is False
    assert res["harnesses_verified_present"] is True
    evidence = res["proof_evidence"]
    assert len(evidence) == 13
    assert all(item["catalogued"] is True for item in evidence)
    assert all(item["execution_status"] == "not_run_kani_absent" for item in evidence)
    assert set(mod.HARNESS_PROOF_CATALOG) == {
        h.split("::", 1)[-1] for h in res["src_audit"]["kani_harnesses"]
    }

    res_strict = mod.verify_tcb(require_kani=True)
    assert res_strict["ok"] is False
    assert res_strict["assurance_level"] == "failed"

    assert mod.main(["--require-kani"]) == 1


def test_docs_module_counts_match_packaging_manifest():
    """Verify README.md and WHITEPAPER.md core/lab module counts match packaging_manifest.py."""
    from aetheris_microbrains.core.packaging_manifest import (
        CORE_SECURITY_MODULES,
        LAB_RESEARCH_MODULES,
    )

    expected_core = len(CORE_SECURITY_MODULES)
    expected_lab = len(LAB_RESEARCH_MODULES)

    core_patterns = (
        re.compile(r"core_modules=(\d+)"),
        re.compile(r"\b(\d+)\s+(?:core\s+)?security\s+(?:core\s+)?modules\b", re.IGNORECASE),
        re.compile(r"\b(\d+)[- ]mod(?:ule)?s?\s+(?:pure-)?stdlib\s+core\b", re.IGNORECASE),
        re.compile(r"\b(\d+)\s+Stdlib Core Modules\b"),
        re.compile(r"\b(\d+)\s+Core Security Modules\b"),
    )
    lab_patterns = (
        re.compile(r"lab_modules=(\d+)"),
        re.compile(r"\b(\d+)\s+Lab/Research Modules\b"),
    )

    for doc_name in ("README.md", "WHITEPAPER.md"):
        text = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        core_hits = [int(m.group(1)) for pat in core_patterns for m in pat.finditer(text)]
        lab_hits = [int(m.group(1)) for pat in lab_patterns for m in pat.finditer(text)]
        assert core_hits, f"Expected core module count references in {doc_name}"
        assert all(n == expected_core for n in core_hits), (
            f"{doc_name} has stale core module count(s): {core_hits} (expected {expected_core})"
        )
        assert lab_hits, f"Expected lab module count references in {doc_name}"
        assert all(n == expected_lab for n in lab_hits), (
            f"{doc_name} has stale lab module count(s): {lab_hits} (expected {expected_lab})"
        )


def test_docs_domain_counts_and_whitepaper_sync():
    """Verify README.md and WHITEPAPER.md stay synced on domain count, Beta status, and honest claims."""
    from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway

    expected_domains = len(DomainEnvelopeGateway().list_domains())
    assert expected_domains == 35

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    whitepaper = (REPO_ROOT / "WHITEPAPER.md").read_text(encoding="utf-8")

    # Cross-Domain headline and gateway summaries must report exact active domain count
    assert f"Cross-Domain Safety Envelopes ({expected_domains} Domains:" in readme
    assert "Cross-Domain Safety Envelopes (20" not in readme
    assert "Worktree A/B Harness (`v0.9.5`)" in readme
    assert "certified `nir` export" not in readme
    assert "NIR-dialect JSON graph export (*not NIR-certified*)" in readme
    assert "integer `MatMulInteger` ONNX is future work" in readme

    # WHITEPAPER date/version & Beta readiness posture must reflect December 6, 2026 updates
    assert "**Technical White Paper — Version 1.3 (`v0.9.5`, Beta)**" in whitepaper
    assert "**Date:** December 6, 2026" in whitepaper
    assert "Production hypervisor" not in whitepaper
    assert f"{expected_domains} cross-domain" in whitepaper
    assert f"{expected_domains}-Domain Envelope Gateway" in whitepaper
    assert "not_run_kani_absent" in whitepaper


def test_merge_three_way_disjoint_and_boundary_insertions():
    """Verify disjoint insertions merge cleanly while boundary-touching ones fail closed."""
    from aetheris_microbrains.core.workspace_vfs import merge_three_way

    base = "a\nb\nc\nd\n"
    # Head modifies line 1 ("a" -> "A"), mount inserts a line far below (after "c") -> clean merge
    ok, merged, conflicts = merge_three_way(base, "A\nb\nc\nd\n", "a\nb\nc\nINS\nd\n")
    assert ok is True
    assert conflicts == []
    assert merged == "A\nb\nc\nINS\nd\n"

    # Boundary-touching insertion right next to head's modified line -> fail-closed conflict
    ok_b, _, conflicts_b = merge_three_way(base, "A\nb\nc\nd\n", "a\nINS\nb\nc\nd\n")
    assert ok_b is False
    assert conflicts_b == ["L2"]


def test_vfs_snapshot_and_containment_rejects_escape(tmp_path):
    """Verify _is_within_root blocks external paths and _snapshot_tree skips escapes/symlinks."""
    from aetheris_microbrains.core.workspace_vfs import _is_within_root, _snapshot_tree

    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    (root / "ok.txt").write_text("OK\n", encoding="utf-8")

    resolved_root = root.resolve()
    assert _is_within_root(root / "ok.txt", resolved_root) is True
    assert _is_within_root(root / ".." / "secret.txt", resolved_root) is False

    # Also test symlink if OS permits unprivileged symlink creation
    link = root / "leak.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pass
    snap = _snapshot_tree(root)
    assert "ok.txt" in snap
    assert "leak.txt" not in snap


def test_vfs_concurrent_commit_lock_and_symlink_parent_block(tmp_path, monkeypatch):
    """Verify serialized VFS commit lock prevents OCC races and blocks symlinked parent components."""
    from concurrent.futures import ThreadPoolExecutor
    import hashlib
    import threading
    from pathlib import Path
    from aetheris_microbrains.core.workspace_vfs import (
        TransactionalWorkspaceVFS,
        _has_symlink_component,
    )

    base = tmp_path / "repo"
    base.mkdir()
    (base / "shared.py").write_text("val = 0\n", encoding="utf-8")
    vfs_root = tmp_path / "vfs_locks"

    vfs1 = TransactionalWorkspaceVFS(mount_root=vfs_root)
    vfs2 = TransactionalWorkspaceVFS(mount_root=vfs_root)
    m1 = vfs1.mount("race-1", base, strategy="overlay")
    m2 = vfs2.mount("race-2", base, strategy="overlay")
    (m1.mount_dir / "shared.py").write_text("val = 1\n", encoding="utf-8")
    (m2.mount_dir / "shared.py").write_text("val = 2\n", encoding="utf-8")

    barrier = threading.Barrier(2)

    def _run_commit(vfs_inst, sid):
        barrier.wait(timeout=5.0)
        return vfs_inst.commit(sid)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_commit, vfs1, "race-1")
        f2 = pool.submit(_run_commit, vfs2, "race-2")
        r1 = f1.result(timeout=10.0)
        r2 = f2.result(timeout=10.0)

    committed = [r for r in (r1, r2) if r["committed"]]
    rejected = [r for r in (r1, r2) if not r["committed"]]
    assert len(committed) == 1
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "base_conflict"
    assert "shared.py" in rejected[0]["conflicts"]

    base_hash = hashlib.sha256(str(base.resolve()).encode("utf-8")).hexdigest()[:16]
    assert (vfs_root / f".commit_{base_hash}.lock").exists()

    # Symlink parent segment inside base_dir must be detected and rejected on commit
    vfs_sym = TransactionalWorkspaceVFS(mount_root=tmp_path / "vfs_sym")
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    m_sym = vfs_sym.mount("sym-sess", base, strategy="overlay")
    (m_sym.mount_dir / "sub").mkdir()
    (m_sym.mount_dir / "sub" / "evil.py").write_text("ok = True\n", encoding="utf-8")

    symlink_sub = base / "sub"
    try:
        symlink_sub.symlink_to(outside, target_is_directory=True)
        real_symlink = True
    except (OSError, NotImplementedError):
        symlink_sub.mkdir()
        real_symlink = False

    if not real_symlink:
        orig_is_symlink = Path.is_symlink

        def _fake_is_symlink(self_p: Path) -> bool:
            if self_p == symlink_sub:
                return True
            return orig_is_symlink(self_p)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)

    assert _has_symlink_component(base / "sub" / "evil.py", base) is True
    sym_res = vfs_sym.commit("sym-sess")
    assert sym_res["committed"] is False
    assert sym_res["reason"] == "symlink_or_path_escape:sub/evil.py"
    assert not (outside / "evil.py").exists()
