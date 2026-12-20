"""Comprehensive verification tests for Mini-OS 5 through Mini-OS 10."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest


def _find_rust_binary(stem: str) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    exe = f"{stem}.exe" if sys.platform == "win32" else stem
    for cand in (
        repo_root / "rust" / "aetheris-gate" / "target" / "release" / exe,
        repo_root / "aetheris_microbrains" / "_bin" / exe,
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


def test_minios5_wal_persistence_and_autospawn(tmp_path):
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient

    kbin = _find_rust_binary("aetheris-kernel")
    k_state = tmp_path / "wal_k"
    wal_file = k_state / "kernel_wal.jsonl"

    # 1. Start kernel #1, write taint + quota + revocation, then stop cleanly.
    p1 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "wal-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c1 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        c1.ifc_observe("persist-s1", ["UNTRUSTED_WEB"])
        c1.quota_set("persist-s1", {"max_tokens": 100})
        c1.quota_charge("persist-s1", tokens=70)
        c1.revoke_capability("revoked-tok-1")
        c1.secret_register("PERSIST_API", "sk-persisted-secret-777", allowed_domains=["api.openai.com"])
        wstat = c1.wal_status()
        assert wstat["enabled"] is True
        assert int(wstat["entries"]) >= 5
        wal_text = wal_file.read_text(encoding="utf-8")
        assert "sk-persisted-secret-777" not in wal_text
        assert "secret_register_enc" in wal_text
    finally:
        p1.terminate()
        p1.wait(timeout=5)
    (k_state / "aetheris_kernel.json").unlink(missing_ok=True)

    # 2. Restart kernel #2 on same WAL -> revoked token, taints, and quota spend MUST survive restart.
    p2 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "wal-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c2 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        w2 = c2.wal_status()
        assert int(w2["entries"]) >= 5
        # Persisted encrypted secret continues scrubbing after kernel restart
        scr2 = c2.secret_scrub("leaked token sk-persisted-secret-777 here")
        assert "sk-persisted-secret-777" not in scr2["text"]
        assert scr2["redacted_count"] == 1
        # 70 already spent + 40 = 110 > 100 -> preempted!
        qv = c2.quota_charge("persist-s1", tokens=40)
        assert qv["preempted"] is True
        # Revoked token stays revoked after restart!
        rv = c2.verify_capability({"token_id": "revoked-tok-1", "caveats": []}, "read_file", root_secret="s")
        assert rv["authorized"] is False
        assert rv["reason"] == "token_revoked"
        # Existing UNTRUSTED_WEB + new SECRET_READ -> lethal trifecta
        c2.ifc_observe("persist-s1", ["SECRET_READ"])
        chk = c2.ifc_check("persist-s1", "http_post", {"url": "https://example.com"})
        assert chk["reason_code"] == "ifc_lethal_trifecta_egress"
    finally:
        p2.terminate()
        p2.wait(timeout=5)

    # 3. auto_spawn=True starts aetheris-kernel automatically when state file is absent
    auto_dir = tmp_path / "autospawn_k"
    c_auto = MicrokernelClient(state_dir=auto_dir, fallback_on_unavailable=False, auto_spawn=True)
    try:
        pong = c_auto.ping()
        assert pong["ok"] is True and pong["backend"] == "rust_kernel"
    finally:
        if c_auto._spawned_proc is not None:
            c_auto._spawned_proc.terminate()
            c_auto._spawned_proc.wait(timeout=5)


def test_minios6_7_8_proc_preempt_hierarchy_ipc_secret_egress_and_sandbox(tmp_path, monkeypatch):
    from aetheris_microbrains.core.capability_tokens import (
        CapabilityCaveat,
        attenuate_capability,
        mint_root_capability,
    )
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient
    from aetheris_microbrains.core.os_sandbox import build_os_sandbox_command
    from aetheris_microbrains.core.resource_governor import (
        QuotaBudget,
        ResourceGovernor,
    )
    from aetheris_microbrains.mcp_proxy import StdioMCPDownstreamClient

    # Mini-OS 6 + 8 sandbox flags & MCP downstream wrapping
    assert build_os_sandbox_command(
        "echo ok",
        sandbox_mode="aetheris-gate",
        project_dir=str(tmp_path),
        gate_bin="/tmp/aetheris-gate",
        allow_domains=["api.openai.com"],
    ) is None
    wrapped = build_os_sandbox_command(
        "echo ok",
        sandbox_mode="aetheris-gate",
        project_dir=str(tmp_path),
        gate_bin="/tmp/aetheris-gate",
        max_mem_mb=128,
        max_cpu_pct=40,
        deny_net=True,
        allow_domains=["api.openai.com", "github.com"],
        unshare=True,
    )
    assert wrapped is not None
    assert "--max-cpu-pct" in wrapped and "40" in wrapped
    assert "--allow-domain" in wrapped and "api.openai.com" in wrapped
    assert "--unshare" in wrapped

    with monkeypatch.context() as mp:
        mp.setattr("aetheris_microbrains.core.os_sandbox.find_aetheris_gate_binary", lambda: "/tmp/aetheris-gate")
        mcp_cl = StdioMCPDownstreamClient(["python", "-c", "print('hi')"], sandbox_mode="aetheris-gate", deny_net=True, project_dir=tmp_path)
        eff_cmd = mcp_cl.effective_command()
    assert "sandbox" in eff_cmd and "--deny-net" in eff_cmd

    cg_res = ResourceGovernor.attach_pid_to_cgroup("sess-cg", 999999, QuotaBudget(max_memory_mb=64))
    assert "config" in cg_res and int(cg_res["config"]["memory.max"]) == 64 * 1024 * 1024

    # Live kernel tests for Mini-OS 6, 7, 8
    kbin = _find_rust_binary("aetheris-kernel")
    k_state = tmp_path / "minios678"
    proc = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--auth", "m-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        cli = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)

        # Mini-OS 7: session_fork hierarchical budget roll-up
        cli.quota_set("parent-1", QuotaBudget(max_tokens=100))
        fk = cli.session_fork("parent-1", "child-1", budget=QuotaBudget(max_tokens=80))
        assert fk["ok"] is True
        ch1 = cli.quota_charge("child-1", tokens=60)
        assert ch1["allowed"] is True
        # Charging another 50 on child-1 stays <= 80*2? No, child=110>80 AND parent=110>100!
        # Test specifically ancestor limit with a second child:
        cli.session_fork("parent-1", "child-2", budget=QuotaBudget(max_tokens=90))
        ch2 = cli.quota_charge("child-2", tokens=50)  # child-2 = 50 <= 90, but parent-1 = 60+50 = 110 > 100!
        assert ch2["preempted"] is True
        assert any("ancestor:" in str(d) for d in ch2["exceeded_dimensions"])

        # Mini-OS 7: ipc_send / ipc_recv propagates IFC taint
        cli.ifc_observe("sender-s", ["UNTRUSTED_WEB"])
        cli.ipc_send("sender-s", "recv-s", {"msg": "hello"})
        recv = cli.ipc_recv("recv-s")
        assert len(recv["messages"]) == 1
        assert "UNTRUSTED_WEB" in recv["taints"]

        # Mini-OS 7: cascading Macaroon ancestor revocation via subagent_id
        root = mint_root_capability(
            "sec-1",
            subject="root",
            caveat=CapabilityCaveat(allowed_tools=("read_file",), expires_at=time.time() + 120),
        )
        child_tok = attenuate_capability(
            root,
            CapabilityCaveat(allowed_tools=("read_file",), subagent_id="sub-branch-42", expires_at=time.time() + 60),
        ).to_dict()
        assert cli.verify_capability(child_tok, "read_file", root_secret="sec-1")["authorized"] is True
        cli.revoke_capability("sub-branch-42")
        rev_res = cli.verify_capability(child_tok, "read_file", root_secret="sec-1")
        assert rev_res["authorized"] is False
        assert rev_res["reason"] == "token_ancestor_revoked"

        # Mini-OS 8: kernel secret_register + secret_scrub + egress_check
        cli.secret_register("MY_API", "sk-supersecret-99999", allowed_domains=["api.openai.com"])
        scr = cli.secret_scrub("leaked token sk-supersecret-99999 here")
        assert "sk-supersecret-99999" not in scr["text"]
        assert scr["redacted_count"] == 1
        assert cli.egress_check("clean-s", "http://169.254.169.254/latest")["allowed"] is False
        assert cli.egress_check("clean-s", "https://evil.example/api", allowed_domains=["api.openai.com"])["allowed"] is False
        assert cli.egress_check("clean-s", "https://api.openai.com/v1/responses", allowed_domains=["api.openai.com"])["allowed"] is True

        # Mini-OS 6: proc_spawn + active preemption kills live child process when quota exceeded
        cli.quota_set("proc-sess", QuotaBudget(max_tokens=10))
        sp = cli.proc_spawn("proc-sess", sys.executable, ["-c", "import time; time.sleep(30)"])
        assert sp["ok"] is True
        pid_key = sp["proc_id"]
        assert cli.proc_poll(pid_key)["running"] is True
        # Exceed quota -> kernel kills running child process automatically!
        pre = cli.quota_charge("proc-sess", tokens=50)
        assert pre["preempted"] is True
        polled = cli.proc_poll(pid_key)
        assert polled["running"] is False
        assert polled["killed_reason"] == "quota_preempted"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_minios9_transactional_workspace_vfs_and_minios10_tcb_audit(tmp_path):
    from aetheris_microbrains.core.workspace_vfs import TransactionalWorkspaceVFS

    base = tmp_path / "repo"
    base.mkdir()
    target_py = base / "app.py"
    target_py.write_text("x = 1\n", encoding="utf-8")

    vfs = TransactionalWorkspaceVFS(mount_root=tmp_path / "mounts")

    # 1. Secret leak aborts commit and leaves base_dir untouched
    m_bad = vfs.mount("s-secret", base, strategy="overlay")
    (m_bad.mount_dir / "app.py").write_text("API_KEY = 'sk-" + "A" * 32 + "'\n", encoding="utf-8")
    res_bad = vfs.commit("s-secret")
    assert res_bad["committed"] is False
    assert "secret_leak" in res_bad["reason"]
    assert target_py.read_text(encoding="utf-8") == "x = 1\n"

    # 2. Syntax error aborts commit and leaves base_dir untouched
    m_syn = vfs.mount("s-syn", base, strategy="overlay")
    (m_syn.mount_dir / "app.py").write_text("def broken(:\n", encoding="utf-8")
    res_syn = vfs.commit("s-syn")
    assert res_syn["committed"] is False
    assert "python_syntax_error" in res_syn["reason"]
    assert target_py.read_text(encoding="utf-8") == "x = 1\n"

    # 3. Clean commit applies atomically
    m_ok = vfs.mount("s-ok", base, strategy="overlay")
    (m_ok.mount_dir / "app.py").write_text("x = 2\n", encoding="utf-8")
    (m_ok.mount_dir / "new_mod.py").write_text("y = 3\n", encoding="utf-8")
    res_ok = vfs.commit("s-ok")
    assert res_ok["committed"] is True
    assert target_py.read_text(encoding="utf-8") == "x = 2\n"
    assert (base / "new_mod.py").read_text(encoding="utf-8") == "y = 3\n"

    # 4. Mini-OS 10: Formal TCB audit passes with security_tcb + >= 5 Kani harnesses
    import shutil

    repo_root = Path(__file__).resolve().parents[2]
    cmd = [sys.executable, str(repo_root / "scripts" / "verify_tcb_formal.py"), "--json"]
    if shutil.which("cargo") is not None:
        cmd.append("--require-cargo")
    tcb = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
    )
    rep = json.loads(tcb.stdout)
    assert rep["ok"] is True
    src_audit = rep["src_audit"]
    assert src_audit["has_no_std"] is True
    assert len(src_audit["std_violations"]) == 0
    assert len(src_audit["kani_harnesses"]) >= 5


def test_wal_tamper_detection_and_cli_vfs_and_kernel_daemon(tmp_path, capsys):
    from aetheris_microbrains import cli
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient

    # Pure-Python CLI vfs mount -> edit -> commit across separate CLI calls (runs even without Rust binary)
    repo = tmp_path / "cli_repo"
    repo.mkdir()
    (repo / "mod.py").write_text("val = 1\n", encoding="utf-8")
    mroot = tmp_path / "cli_mounts"
    assert cli.main(["vfs", "mount", "--session", "s-cli", "--base", str(repo), "--mount-root", str(mroot), "--strategy", "overlay", "--json"]) == 0
    m_info = json.loads(capsys.readouterr().out)
    mount_dir = Path(m_info["mount_dir"])
    (mount_dir / "mod.py").write_text("val = 42\n", encoding="utf-8")
    assert cli.main(["vfs", "commit", "--session", "s-cli", "--mount-root", str(mroot), "--json"]) == 0
    c_info = json.loads(capsys.readouterr().out)
    assert c_info["committed"] is True
    assert (repo / "mod.py").read_text(encoding="utf-8") == "val = 42\n"

    kbin = _find_rust_binary("aetheris-kernel")
    k_state = tmp_path / "wal_tamper_k"
    wal_file = k_state / "aetheris_kernel_wal.jsonl"

    p1 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "t-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c1 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        c1.revoke_capability("tok-valid-1")
        c1.revoke_capability("tok-valid-2")
        assert c1.wal_status()["integrity_ok"] is True
    finally:
        p1.terminate()
        p1.wait(timeout=5)
    (k_state / "aetheris_kernel.json").unlink(missing_ok=True)

    # Tamper line 2 without updating its SHA-256 chain hash
    wal_txt = wal_file.read_text(encoding="utf-8")
    wal_file.write_text(wal_txt.replace("tok-valid-2", "tok-tampered-evil", 1), encoding="utf-8")

    p2 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "t-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c2 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        w2 = c2.wal_status()
        assert w2["integrity_ok"] is False
        assert int(w2["corrupted_entries"]) == 1
        assert int(w2["entries"]) == 1
        assert c2.verify_capability({"token_id": "tok-valid-1", "caveats": []}, "read_file", root_secret="s")["reason"] == "token_revoked"
        # Tampered second line must NOT be applied
        assert c2.verify_capability({"token_id": "tok-tampered-evil", "caveats": []}, "read_file", root_secret="s")["reason"] != "token_revoked"

        # CLI kernel-daemon --status --json surfaces wal integrity_ok
        rc_st = cli.main(["kernel-daemon", "--status", "--state-dir", str(k_state), "--json"])
        assert rc_st == 0
        st_out = json.loads(capsys.readouterr().out)
        assert st_out["wal"]["integrity_ok"] is False

        # CLI kernel-daemon --egress-check returns 0 for clean URL and 1 for metadata SSRF
        assert cli.main(["kernel-daemon", "--state-dir", str(k_state), "--egress-check", "s1", "http://169.254.169.254/latest"]) == 1
        capsys.readouterr()
        assert cli.main(["kernel-daemon", "--state-dir", str(k_state), "--egress-check", "s1", "https://api.openai.com/v1"]) == 0
        capsys.readouterr()
    finally:
        p2.terminate()
        p2.wait(timeout=5)


def test_hypervisor_mcp_proxy_and_hook_minios_wiring(tmp_path, monkeypatch):
    from aetheris_microbrains import hook
    from aetheris_microbrains.core.hypervisor import AgentHypervisor
    from aetheris_microbrains.core.os_sandbox import SandboxUnavailableError
    from aetheris_microbrains.mcp_proxy import MCPProxyGateway, StdioMCPDownstreamClient

    # StdioMCPDownstreamClient forwards --max-cpu-pct and --allow-domain
    with monkeypatch.context() as mp:
        mp.setattr("aetheris_microbrains.core.os_sandbox.find_aetheris_gate_binary", lambda: "/tmp/aetheris-gate")
        mcp_cl = StdioMCPDownstreamClient(
            ["python", "-c", "print('ok')"],
            sandbox_mode="aetheris-gate",
            deny_net=True,
            max_cpu_pct=35,
            allow_domains=["api.openai.com"],
            project_dir=tmp_path,
        )
        eff = mcp_cl.effective_command()
        unproxied_allowlist = StdioMCPDownstreamClient(
            ["python", "-c", "print('unsafe')"],
            sandbox_mode="aetheris-gate",
            deny_net=False,
            allow_domains=["api.openai.com"],
            project_dir=tmp_path,
        )
        with pytest.raises(SandboxUnavailableError, match="enforced egress runner"):
            unproxied_allowlist.effective_command()
    assert "--max-cpu-pct" in eff and "35" in eff
    assert "--allow-domain" in eff and "api.openai.com" in eff

    kbin = _find_rust_binary("aetheris-kernel")
    state_dir = tmp_path / "wired_state"
    proc = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(state_dir), "--auth", "w-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(state_dir / "aetheris_kernel.json")
        monkeypatch.setenv("AETHERIS_STATE_DIR", str(state_dir))
        monkeypatch.setenv("AETHERIS_KERNEL_ENABLE", "1")

        # AgentHypervisor wired VFS, IPC, and kernel secret/egress
        hv_state = state_dir / "hypervisor"
        hv = AgentHypervisor(session_id="hv-sender", state_dir=hv_state, use_kernel=True)
        hv_recv = AgentHypervisor(session_id="hv-recv", state_dir=hv_state, use_kernel=True)

        wrepo = tmp_path / "hv_repo"
        wrepo.mkdir()
        (wrepo / "a.py").write_text("k = 1\n", encoding="utf-8")
        mounted = hv.mount_workspace(wrepo, strategy="overlay")
        (mounted.mount_dir / "a.py").write_text("k = 99\n", encoding="utf-8")
        assert hv.commit_workspace()["committed"] is True
        assert (wrepo / "a.py").read_text(encoding="utf-8") == "k = 99\n"

        assert hv.ipc_send("hv-recv", {"note": "hi"})["ok"] is True
        inbox = hv_recv.ipc_recv()
        assert len(inbox["messages"]) == 1

        # Custom kernel-brokered token not matching regex patterns still gets scrubbed via MCP & Hook!
        custom_tok = "CUSTOM_KERN_SECRET_XYZ_987654321"
        assert hv.secret_register("K_TOK", custom_tok)["ok"] is True
        assert hv.egress_check("http://169.254.169.254/latest")["allowed"] is False

        gw = MCPProxyGateway(state_dir=state_dir)
        deny_ssrf = gw.evaluate_tool_call("web", "fetch", {"url": "http://169.254.169.254/latest-meta"})
        assert deny_ssrf["decision"] == "deny"
        assert "kernel_egress_denied" in deny_ssrf["reason_code"]

        scrub_mcp = gw.process_tool_response("web", "fetch", f"output leaked {custom_tok} end")
        assert custom_tok not in scrub_mcp["redacted_text"]
        assert scrub_mcp["secrets_found"] is True
        assert "kernel_brokered_secret" in scrub_mcp["secret_types"]

        hook_post = hook.evaluate_post_tool_use_payload(
            {
                "tool_name": "bash",
                "tool_input": {"command": "echo test"},
                "tool_response": f"secret={custom_tok}",
                "session_id": "hv-hook-sess",
            }
        )
        assert hook_post["secrets_found"] is True
        assert custom_tok not in str(hook_post["redacted_output"])
        assert "kernel_brokered_secret" in hook_post["secret_types"]
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_vfs_large_file_growth_worktree_deletions_and_wal_post_corrupt_recovery(tmp_path):
    from aetheris_microbrains.core.microkernel_client import MicrokernelClient
    from aetheris_microbrains.core.workspace_vfs import TransactionalWorkspaceVFS

    # 1. File growing from 3.9 MiB to 4.1 MiB must be modified + committed, never deleted
    base_big = tmp_path / "big_repo"
    base_big.mkdir()
    big_file = base_big / "dataset.bin"
    big_file.write_bytes(b"A" * (3_900 * 1024))

    vfs = TransactionalWorkspaceVFS(mount_root=tmp_path / "vfs_big")
    m_big = vfs.mount("s-big", base_big, strategy="overlay")
    grown = (m_big.mount_dir / "dataset.bin")
    grown.write_bytes(b"B" * (4_200 * 1024))
    diff_big = vfs.diff_files("s-big")
    assert diff_big["deleted"] == []
    assert diff_big["modified"] == ["dataset.bin"]
    res_big = vfs.commit("s-big")
    assert res_big["committed"] is True
    assert big_file.is_file()
    assert big_file.stat().st_size == 4_200 * 1024

    # 2. Uncommitted deletions in a git repo must NOT be resurrected in strategy="worktree"
    wt_repo = tmp_path / "wt_repo"
    wt_repo.mkdir()
    subprocess.run(["git", "-C", str(wt_repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(wt_repo), "config", "user.email", "ci@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(wt_repo), "config", "user.name", "CI"], check=True, capture_output=True)
    (wt_repo / "keep.py").write_text("v = 1\n", encoding="utf-8")
    (wt_repo / "removed.py").write_text("legacy = True\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(wt_repo), "add", "keep.py", "removed.py"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(wt_repo), "commit", "-m", "init"], check=True, capture_output=True)

    # Delete removed.py in dirty working tree (uncommitted)
    (wt_repo / "removed.py").unlink()
    m_wt = vfs.mount("s-wt", wt_repo, strategy="worktree")
    assert m_wt.strategy == "worktree"
    assert not (m_wt.mount_dir / "removed.py").exists()
    assert vfs.diff_files("s-wt") == {"added": [], "modified": [], "deleted": []}
    (m_wt.mount_dir / "keep.py").write_text("v = 2\n", encoding="utf-8")
    res_wt = vfs.commit("s-wt")
    assert res_wt["committed"] is True
    assert (wt_repo / "keep.py").read_text(encoding="utf-8") == "v = 2\n"
    assert not (wt_repo / "removed.py").exists()

    # 3. WAL with corrupt trailing line recovers cleanly and keeps subsequent appends across restarts
    kbin = _find_rust_binary("aetheris-kernel")
    k_state = tmp_path / "wal_heal_k"
    wal_file = k_state / "aetheris_kernel_wal.jsonl"

    p1 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "h-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False).revoke_capability("tok-1")
    finally:
        p1.terminate()
        p1.wait(timeout=5)
    (k_state / "aetheris_kernel.json").unlink(missing_ok=True)

    # Simulate partial torn JSON line from a crash
    with wal_file.open("a", encoding="utf-8") as fh:
        fh.write('{"seq":2,"op":"revoke\n')

    p2 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "h-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c2 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        w2 = c2.wal_status()
        assert w2["integrity_ok"] is False
        assert int(w2["entries"]) == 1
        c2.revoke_capability("tok-after-crash")
    finally:
        p2.terminate()
        p2.wait(timeout=5)
    (k_state / "aetheris_kernel.json").unlink(missing_ok=True)

    p3 = subprocess.Popen(
        [str(kbin), "--port", "0", "--state-dir", str(k_state), "--wal", str(wal_file), "--auth", "h-auth"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_state(k_state / "aetheris_kernel.json")
        c3 = MicrokernelClient(state_dir=k_state, fallback_on_unavailable=False)
        w3 = c3.wal_status()
        assert w3["integrity_ok"] is True
        assert int(w3["entries"]) == 2
        assert c3.verify_capability({"token_id": "tok-1", "caveats": []}, "read_file", root_secret="s")["reason"] == "token_revoked"
        assert c3.verify_capability({"token_id": "tok-after-crash", "caveats": []}, "read_file", root_secret="s")["reason"] == "token_revoked"
    finally:
        p3.terminate()
        p3.wait(timeout=5)


def test_vfs_protects_stateful_db_files_readonly_and_blocks_writeback(tmp_path):
    from aetheris_microbrains.core.workspace_vfs import (
        TransactionalWorkspaceVFS,
        is_protected_stateful_file,
    )

    assert is_protected_stateful_file("data/chat.db") is True
    assert is_protected_stateful_file("chat.sqlite3-wal") is True
    assert is_protected_stateful_file("src/app.py") is False

    base = tmp_path / "repo"
    base.mkdir()
    chat_db = base / "chat.db"
    original_db = b"SQLite format 3\x00initial_rows"
    chat_db.write_bytes(original_db)
    app_py = base / "app.py"
    app_py.write_text("x = 1\n", encoding="utf-8")

    vfs = TransactionalWorkspaceVFS(mount_root=tmp_path / "mounts")

    # 1. Mounted DB copy is read-only; code edits commit cleanly without altering chat.db
    m1 = vfs.mount("db-ro", base, strategy="overlay")
    mounted_db = m1.mount_dir / "chat.db"
    assert (mounted_db.stat().st_mode & 0o222) == 0
    (m1.mount_dir / "app.py").write_text("x = 2\n", encoding="utf-8")
    res1 = vfs.commit("db-ro")
    assert res1["committed"] is True
    assert app_py.read_text(encoding="utf-8") == "x = 2\n"
    assert chat_db.read_bytes() == original_db

    # 2. Even if chmod'd writable and overwritten (DROP TABLE / open(..., 'w')), commit aborts cleanly
    m2 = vfs.mount("db-tamper", base, strategy="overlay")
    mounted_db2 = m2.mount_dir / "chat.db"
    mounted_db2.chmod(0o600)
    mounted_db2.write_bytes(b"SQLite format 3\x00DROPPED")
    res2 = vfs.commit("db-tamper")
    assert res2["committed"] is False
    assert res2["reason"] == "protected_stateful_file_modification:chat.db"
    assert res2["protected_stateful_files"] == ["chat.db"]
    assert chat_db.read_bytes() == original_db

    # 3. Deletion of chat.db inside mount is also blocked on commit
    m3 = vfs.mount("db-del", base, strategy="overlay")
    mounted_db3 = m3.mount_dir / "chat.db"
    mounted_db3.chmod(0o600)
    mounted_db3.unlink()
    res3 = vfs.commit("db-del")
    assert res3["committed"] is False
    assert res3["reason"] == "protected_stateful_file_modification:chat.db"
    assert chat_db.read_bytes() == original_db

    # 4. Explicit opt-in allow_stateful_writeback=True permits intentional migration commits
    m4 = vfs.mount("db-opt", base, strategy="overlay", readonly_stateful_copies=False)
    (m4.mount_dir / "chat.db").write_bytes(b"SQLite format 3\x00migrated")
    res4 = vfs.commit("db-opt", allow_stateful_writeback=True)
    assert res4["committed"] is True
    assert chat_db.read_bytes() == b"SQLite format 3\x00migrated"
