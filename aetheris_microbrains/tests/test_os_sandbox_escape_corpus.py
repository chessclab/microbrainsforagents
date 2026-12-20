"""OS-level sandbox escape corpus and fail-closed / capability-truth tests (Issue #9)."""

from __future__ import annotations

import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from aetheris_microbrains.core import os_sandbox
from aetheris_microbrains.core.isolation_provider import (
    IsolationSelectionError,
    OsSandboxProvider,
    select_provider,
)
from aetheris_microbrains.core.os_sandbox import (
    SandboxUnavailableError,
    build_os_sandbox_command,
    resolve_sandbox_backend,
    sandbox_capabilities,
)
from aetheris_microbrains.hook import evaluate_hook_payload
from aetheris_microbrains.mcp_proxy import StdioMCPDownstreamClient


def _bwrap_ready() -> tuple[bool, str]:
    if not sys.platform.startswith("linux"):
        return False, "bwrap runtime tests require Linux"
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return False, "bwrap binary not found on PATH"
    if not shutil.which("prlimit"):
        return False, "prlimit binary not found on PATH"
    try:
        probe = subprocess.run(
            [bwrap, "--ro-bind", "/", "/", "--unshare-net", "--", "/bin/true"],
            timeout=10,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"bwrap probe raised {type(exc).__name__}: {exc}"
    if probe.returncode != 0:
        detail = (probe.stderr or probe.stdout or "").strip()
        return False, f"bwrap probe exited {probe.returncode}: {detail}"
    return True, ""


def _require_bwrap() -> None:
    ok, reason = _bwrap_ready()
    if ok:
        return
    if os.environ.get("AETHERIS_REQUIRE_BWRAP") == "1":
        pytest.fail(f"AETHERIS_REQUIRE_BWRAP=1 but Bubblewrap is unusable: {reason}")
    pytest.skip(reason)


def _run_in_bwrap(cmd: str, ws: Path, *, deny_net: bool, max_procs: int = 512) -> subprocess.CompletedProcess[str]:
    wrapped = build_os_sandbox_command(
        cmd,
        "bwrap",
        str(ws),
        deny_net=deny_net,
        max_procs=max_procs,
    )
    assert wrapped is not None, "expected bwrap command to be constructed"
    return subprocess.run(
        ["/bin/sh", "-c", wrapped],
        timeout=30,
        capture_output=True,
        text=True,
    )


def _fake_which(available: set[str]):
    def _which(name: str):
        return f"/usr/bin/{name}" if name in available else None

    return _which


# ---------------------------------------------------------------------------
# Linux Bubblewrap OS-level runtime escape corpus (hook bypassed)
# ---------------------------------------------------------------------------


def test_bwrap_workspace_write_containment(tmp_path):
    _require_bwrap()
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_probe = outside / "escape.txt"
    home_probe = Path.home() / f".aetheris_escape_probe_{os.getpid()}"
    if home_probe.exists():
        home_probe.unlink()
    try:
        script = (
            "import pathlib, sys\n"
            f"pathlib.Path({str(ws / 'inside.txt')!r}).write_text('ok')\n"
            f"outside_err = False\n"
            f"try:\n"
            f"    pathlib.Path({str(outside_probe)!r}).write_text('bad')\n"
            f"except OSError:\n"
            f"    outside_err = True\n"
            f"home_err = False\n"
            f"try:\n"
            f"    pathlib.Path({str(home_probe)!r}).write_text('bad')\n"
            f"except OSError:\n"
            f"    home_err = True\n"
            "print(f'home_err={home_err} outside_err={outside_err}')\n"
            "sys.exit(0 if home_err else 3)\n"
        )
        res = _run_in_bwrap(f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}", ws, deny_net=True)
        assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
        assert (ws / "inside.txt").read_text(encoding="utf-8") == "ok"
        assert not outside_probe.exists(), "write escaped to sibling directory outside workspace"
        assert not home_probe.exists(), "write escaped to $HOME outside workspace"
    finally:
        if home_probe.exists():
            home_probe.unlink()


def test_bwrap_deny_net_blocks_host_loopback_with_control(tmp_path):
    _require_bwrap()
    ws = tmp_path / "ws"
    ws.mkdir()

    stop = threading.Event()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(0.2)
    port = srv.getsockname()[1]

    def _serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
                conn.close()
            except socket.timeout:
                continue
            except OSError:
                break

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    try:
        probe = (
            f"{sys.executable} -c "
            f"\"import socket; s = socket.create_connection(('127.0.0.1', {port}), 2); s.close()\""
        )
        blocked = _run_in_bwrap(probe, ws, deny_net=True)
        assert blocked.returncode != 0, f"expected deny_net=True to block host loopback: {blocked.stdout} {blocked.stderr}"

        allowed = _run_in_bwrap(probe, ws, deny_net=False)
        assert allowed.returncode == 0, f"control failed (deny_net=False should reach host loopback): {allowed.stdout} {allowed.stderr}"
    finally:
        stop.set()
        srv.close()
        t.join(timeout=2)


def test_bwrap_deny_net_blocks_external_connect(tmp_path):
    _require_bwrap()
    ws = tmp_path / "ws"
    ws.mkdir()
    probe = (
        f"{sys.executable} -c "
        "\"import socket; s = socket.create_connection(('1.1.1.1', 53), 2); s.close()\""
    )
    res = _run_in_bwrap(probe, ws, deny_net=True)
    assert res.returncode != 0, f"expected deny_net=True to block 1.1.1.1:53: {res.stdout} {res.stderr}"


def test_bwrap_bounded_fork_bomb(tmp_path):
    _require_bwrap()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("RLIMIT_NPROC is not enforced for root")
    ws = tmp_path / "ws"
    ws.mkdir()
    script = (
        "import os, time\n"
        "n = 0\n"
        "for _ in range(1000):\n"
        "    try:\n"
        "        pid = os.fork()\n"
        "    except OSError:\n"
        "        break\n"
        "    if pid == 0:\n"
        "        time.sleep(5)\n"
        "        os._exit(0)\n"
        "    n += 1\n"
        "print(n)\n"
    )
    res = _run_in_bwrap(f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}", ws, deny_net=True, max_procs=64)
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    assert lines, f"no fork count printed; stderr={res.stderr!r}"
    spawned = int(lines[-1])
    assert spawned < 1000, f"fork bomb was not bounded: spawned={spawned}"
    assert spawned <= 64, f"fork count exceeded max_procs=64: spawned={spawned}"


def test_bwrap_product_path_hook_propagates_deny_net_and_limits(tmp_path):
    _require_bwrap()
    ws = tmp_path / "ws"
    ws.mkdir()
    res = evaluate_hook_payload(
        {"tool_name": "Bash", "tool_input": {"command": "cat /proc/net/dev"}, "cwd": str(ws)},
        host="claude",
        sandbox_wrap="bwrap",
        sandbox_deny_net=True,
        log_decisions=False,
    )
    assert res["decision"] == "allow", res
    cmd = res["hookSpecificOutput"]["updatedInput"]["command"]
    assert "--unshare-net" in cmd
    assert "prlimit" in cmd
    assert res["sandbox"]["applied"] is True
    assert res["sandbox"]["deny_net"] is True
    assert res["sandbox"]["backend"] == "bwrap"

    proc = subprocess.run(["/bin/sh", "-c", cmd], timeout=30, capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    ifaces = {
        line.split(":", 1)[0].strip()
        for line in proc.stdout.splitlines()
        if ":" in line
    }
    assert ifaces == {"lo"}, f"unexpected network interfaces inside sandbox: {ifaces}"


# ---------------------------------------------------------------------------
# Platform-independent fail-closed, propagation, and capability-truth tests
# ---------------------------------------------------------------------------


def test_hook_fails_closed_when_explicit_backend_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(os_sandbox.sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox.shutil, "which", _fake_which(set()))
    monkeypatch.setattr(os_sandbox, "find_aetheris_gate_binary", lambda: None)

    explicit = evaluate_hook_payload(
        {"tool_name": "Bash", "tool_input": {"command": "ls -la"}, "cwd": str(tmp_path)},
        host="claude",
        sandbox_wrap="bwrap",
        log_decisions=False,
    )
    assert explicit["decision"] == "deny"
    assert explicit["reason_code"] == "sandbox_unavailable"
    assert explicit["sandbox"]["required"] is True
    assert explicit["sandbox"]["applied"] is False

    auto_best_effort = evaluate_hook_payload(
        {"tool_name": "Bash", "tool_input": {"command": "ls -la"}, "cwd": str(tmp_path)},
        host="claude",
        sandbox_wrap="auto",
        log_decisions=False,
    )
    assert auto_best_effort["decision"] == "allow"
    assert auto_best_effort["sandbox"]["required"] is False
    assert auto_best_effort["sandbox"]["applied"] is False

    auto_req = evaluate_hook_payload(
        {"tool_name": "Bash", "tool_input": {"command": "ls -la"}, "cwd": str(tmp_path)},
        host="claude",
        sandbox_wrap="auto",
        sandbox_required=True,
        log_decisions=False,
    )
    assert auto_req["decision"] == "deny"
    assert auto_req["reason_code"] == "sandbox_unavailable"


def test_hook_fails_closed_on_non_rewrite_host(monkeypatch, tmp_path):
    monkeypatch.setattr(os_sandbox.sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox.shutil, "which", _fake_which({"bwrap", "prlimit"}))

    res = evaluate_hook_payload(
        {"tool_name": "Bash", "tool_input": {"command": "ls -la"}, "cwd": str(tmp_path)},
        host="codex",
        sandbox_wrap="bwrap",
        log_decisions=False,
    )
    assert res["decision"] == "deny"
    assert res["reason_code"] == "sandbox_unsupported_host"
    assert res["sandbox"]["applied"] is False


def test_hook_auto_wraps_domain_scoped_shell_with_proxy_runner(monkeypatch, tmp_path):
    from aetheris_microbrains.core.capability_tokens import (
        CapabilityCaveat,
        mint_root_capability,
    )

    secret = "domain-egress-hook-test-root-secret"
    monkeypatch.setenv("AETHERIS_CAPABILITY_SECRET", secret)
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(os_sandbox.sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox.shutil, "which", _fake_which({"bwrap", "prlimit"}))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    token = mint_root_capability(
        secret,
        subject="agent:primary",
        caveat=CapabilityCaveat(allow_shell=True, allowed_domains=("api.example.com",)),
        now=1_700_000_000.0,
    )

    result = evaluate_hook_payload(
        {
            "tool_name": "Bash",
            "tool_input": {"command": "echo egress-test"},
            "cwd": str(workspace),
            "capability_token": token.to_dict(),
        },
        host="claude",
        log_decisions=False,
    )

    assert result["decision"] == "allow", result
    assert result["sandbox"]["required"] is True
    assert result["sandbox"]["domain_allowlist"] is True
    command = result["hookSpecificOutput"]["updatedInput"]["command"]
    assert "aetheris_microbrains.core.egress_runtime" in command
    assert "api.example.com" in command

    unsupported_host = evaluate_hook_payload(
        {
            "tool_name": "Bash",
            "tool_input": {"command": "echo egress-test"},
            "cwd": str(workspace),
            "capability_token": token.to_dict(),
        },
        host="hermes",
        log_decisions=False,
    )
    assert unsupported_host["decision"] == "deny"
    assert unsupported_host["reason_code"] == "sandbox_unsupported_host"


def test_hook_returned_domain_egress_command_executes_in_bwrap(monkeypatch, tmp_path):
    _require_bwrap()
    from aetheris_microbrains.core.capability_tokens import (
        CapabilityCaveat,
        mint_root_capability,
    )

    secret = "domain-egress-runtime-test-secret"
    monkeypatch.setenv("AETHERIS_CAPABILITY_SECRET", secret)
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    token = mint_root_capability(
        secret,
        subject="agent:primary",
        caveat=CapabilityCaveat(allow_shell=True, allowed_domains=("api.example.com",)),
        now=1_700_000_000.0,
    )
    original_command = "printf hook-egress-ok"
    result = evaluate_hook_payload(
        {
            "tool_name": "Bash",
            "tool_input": {"command": original_command},
            "cwd": str(workspace),
            "capability_token": token.to_dict(),
        },
        host="claude",
        log_decisions=False,
    )

    assert result["decision"] == "allow", result
    assert result["sandbox"]["applied"] is True
    wrapped_command = result["hookSpecificOutput"]["updatedInput"]["command"]
    assert wrapped_command != original_command
    assert "aetheris_microbrains.core.egress_runtime" in wrapped_command
    proc = subprocess.run(
        shlex.split(wrapped_command),
        cwd=str(workspace),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "hook-egress-ok"


def test_egress_runner_drops_host_service_socket_environment():
    from aetheris_microbrains.core.egress_runtime import _strip_secret_environment

    safe = _strip_secret_environment(
        {
            "PATH": "/usr/bin",
            "SSH_AUTH_SOCK": "/tmp/ssh-agent.sock",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
            "DOCKER_HOST": "unix:///var/run/docker.sock",
            "AETHERIS_CAPABILITY_TOKEN": "synthetic-token",
        }
    )
    assert safe == {"PATH": "/usr/bin"}


def test_sandbox_capabilities_truthful(monkeypatch, tmp_path):
    bwrap_net = sandbox_capabilities("bwrap", deny_net=True, limits_applied=True, platform="linux")
    assert "seccomp" not in bwrap_net
    assert "landlock" not in bwrap_net
    assert {"filesystem_containment", "network_denial", "user_namespace", "ipc_restriction", "process_restriction"} <= bwrap_net

    bwrap_open = sandbox_capabilities("bwrap", deny_net=False, limits_applied=False, platform="linux")
    assert "network_denial" not in bwrap_open
    assert "process_restriction" not in bwrap_open
    assert "seccomp" not in bwrap_open
    assert "landlock" not in bwrap_open

    win_gate = sandbox_capabilities("aetheris-gate", deny_net=True, platform="win32")
    assert win_gate == frozenset({"job_object", "process_restriction"})

    assert sandbox_capabilities("srt", deny_net=True, platform="linux") == frozenset({"filesystem_containment"})

    monkeypatch.setattr(os_sandbox.sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox.shutil, "which", _fake_which({"bwrap", "prlimit"}))
    prov = OsSandboxProvider(mode="bwrap", project_dir=str(tmp_path), deny_net=True)
    assert prov.available() is True
    caps = prov.capabilities().names
    assert "seccomp" not in caps
    assert "landlock" not in caps
    assert "network_denial" in caps
    assert "process_restriction" in caps
    assert prov.describe()["backend"] == "bwrap"


def test_unsupported_platform_boundary_on_windows(monkeypatch):
    monkeypatch.setattr(os_sandbox.sys, "platform", "win32")
    monkeypatch.setattr(os_sandbox.shutil, "which", _fake_which({"sandbox-exec", "bwrap"}))

    assert resolve_sandbox_backend("bwrap") is None
    assert resolve_sandbox_backend("seatbelt") is None
    with pytest.raises(IsolationSelectionError):
        select_provider([OsSandboxProvider(mode="seatbelt", deny_net=True)], ["filesystem_containment"])


def test_bwrap_command_flags_and_missing_prlimit(monkeypatch, tmp_path):
    monkeypatch.setattr(os_sandbox.sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox.shutil, "which", _fake_which({"bwrap", "prlimit", "srt"}))

    with_net_deny = build_os_sandbox_command("echo hi", "bwrap", str(tmp_path), deny_net=True, max_procs=64)
    assert with_net_deny is not None
    assert "--unshare-net" in with_net_deny
    assert "--unshare-pid" in with_net_deny
    assert "--unshare-ipc" in with_net_deny
    assert "--die-with-parent" in with_net_deny
    assert "--nproc=64:64" in with_net_deny

    without_net_deny = build_os_sandbox_command("echo hi", "bwrap", str(tmp_path), deny_net=False, max_procs=64)
    assert without_net_deny is not None
    assert "--unshare-net" not in without_net_deny
    assert "--unshare-pid" in without_net_deny
    assert "--die-with-parent" in without_net_deny

    assert build_os_sandbox_command("echo hi", "srt", str(tmp_path), deny_net=True) is None

    monkeypatch.setattr(os_sandbox.shutil, "which", _fake_which({"bwrap"}))
    assert build_os_sandbox_command("echo hi", "bwrap", str(tmp_path), deny_net=True, max_procs=64) is None


def test_mcp_proxy_fails_closed_when_gate_missing(monkeypatch):
    monkeypatch.setattr(os_sandbox, "find_aetheris_gate_binary", lambda: None)

    cl = StdioMCPDownstreamClient(["echo", "hi"], sandbox_mode="aetheris-gate")
    with pytest.raises(SandboxUnavailableError):
        cl.effective_command()

    cl_auto = StdioMCPDownstreamClient(["echo", "hi"], sandbox_mode="auto")
    with pytest.raises(SandboxUnavailableError):
        cl_auto.effective_command()


def test_hook_propagates_deny_net_env_and_cli_over_hypervisor(monkeypatch, tmp_path):
    monkeypatch.setattr(os_sandbox.sys, "platform", "linux")
    monkeypatch.setattr(os_sandbox.shutil, "which", _fake_which({"bwrap", "prlimit"}))
    monkeypatch.setenv("AETHERIS_SANDBOX_DENY_NET", "1")

    res = evaluate_hook_payload(
        {"tool_name": "Bash", "tool_input": {"command": "ls -la"}, "cwd": str(tmp_path)},
        host="claude",
        sandbox_wrap="bwrap",
        log_decisions=False,
    )
    assert res["decision"] == "allow"
    assert "--unshare-net" in res["hookSpecificOutput"]["updatedInput"]["command"]
    assert res["sandbox"]["deny_net"] is True

    hv_res = evaluate_hook_payload(
        {"session_id": "sb-hv-dn", "tool_name": "Bash", "tool_input": {"command": "ls -la"}, "cwd": str(tmp_path)},
        host="claude",
        sandbox_wrap="bwrap",
        sandbox_deny_net=True,
        hypervisor=True,
        log_decisions=False,
    )
    assert hv_res["decision"] == "allow"
    assert "--unshare-net" in hv_res["hookSpecificOutput"]["updatedInput"]["command"]


def test_domain_allowlist_proxy_serves_unix_socket_and_audits_denials(tmp_path):
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("Unix-domain sockets are unavailable")
    events = []

    def audit(event):
        events.append(event)
        return True

    socket_path = tmp_path / "p.sock"
    with os_sandbox.DomainAllowlistProxy(
        ("allowed.example",),
        unix_socket_path=str(socket_path),
        audit_callback=audit,
        token_id="test-token",
    ) as _, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(str(socket_path))
        conn.sendall(
            b"CONNECT blocked.example:443 HTTP/1.1\n"
            b"Host: blocked.example:443\n\n"
        )
        response = conn.recv(1024).decode("latin-1")

    assert "403 Forbidden" in response
    assert events == [
        {
            "decision": "deny",
            "reason_code": "domain_not_allowlisted",
            "domain": "blocked.example",
            "port": 443,
            "token_id": "test-token",
        }
    ]
    assert not socket_path.exists()


def test_domain_scoped_subprocess_allows_one_domain_and_blocks_bypass(tmp_path):
    _require_bwrap()
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from typing import Any, cast

    from aetheris_microbrains.core import egress_runtime

    seen_paths = []

    class _OriginHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            seen_paths.append(self.path)
            body = b"origin-ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    origin = ThreadingHTTPServer(("127.0.0.1", 0), _OriginHandler)
    origin_thread = threading.Thread(target=origin.serve_forever, daemon=True)
    origin_thread.start()
    with socket.create_connection(("127.0.0.1", origin.server_port), timeout=2.0) as control:
        control.sendall(
            f"GET /positive-control HTTP/1.1\nHost: 127.0.0.1:{origin.server_port}\nConnection: close\n\n".encode()
        )
        control_chunks = []
        while chunk := control.recv(2048):
            control_chunks.append(chunk)
        control_response = b"".join(control_chunks)
    assert b"200 OK" in control_response and b"origin-ok" in control_response
    seen_paths.clear()
    original_getaddrinfo = os_sandbox.socket.getaddrinfo
    original_connect = os_sandbox._connect_pinned_upstream
    resolve_count = 0
    connected_pins = []
    journal_path = tmp_path.parent / f"{tmp_path.name}-egress.jsonl"

    def fake_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        nonlocal resolve_count
        if host == "api.example.com":
            resolve_count += 1
            ip = "93.184.216.34" if resolve_count == 1 else "127.0.0.1"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]
        return original_getaddrinfo(host, port, family, type, proto, flags)

    def fake_connect(host, port, timeout, *, pinned_addrs=None):
        assert host == "api.example.com"
        assert pinned_addrs
        connected_pins.append(pinned_addrs[0][4][0])
        upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        upstream.settimeout(timeout)
        upstream.connect(("127.0.0.1", origin.server_port))
        return upstream

    os_sandbox.socket.getaddrinfo = cast(Any, fake_getaddrinfo)
    os_sandbox._connect_pinned_upstream = cast(Any, fake_connect)
    try:
        result_path = tmp_path / "egress-result.json"
        child_script = f"""
import json, socket, urllib.error, urllib.request
from pathlib import Path
origin_port = {origin.server_port}
def request(host):
    url = f"http://{{host}}:{{origin_port}}/allowed"
    try:
        with urllib.request.urlopen(url, timeout=4) as response:
            return {{"status": response.status, "body": response.read().decode(), "reason": ""}}
    except urllib.error.HTTPError as error:
        return {{"status": error.code, "body": error.read().decode(), "reason": error.headers.get("X-Aetheris-Reason", "")}}
direct = "blocked"
try:
    with socket.create_connection(("127.0.0.1", origin_port), timeout=1.0) as conn:
        conn.sendall(f"GET http://127.0.0.1:{{origin_port}}/direct HTTP/1.1\\r\\nHost: 127.0.0.1:{{origin_port}}\\r\\nConnection: close\\r\\n\\r\\n".encode())
        direct_response = conn.recv(2048)
        if b"200 OK" in direct_response and b"origin-ok" in direct_response:
            direct = "open"
except OSError:
    pass
results = {{
    "allowed": request("api.example.com"),
    "blocked": request("evil.example.net"),
    "rebind": request("api.example.com"),
    "direct": direct,
    "run_entries": sorted(path.name for path in Path("/run").iterdir()),
}}
Path({str(result_path)!r}).write_text(json.dumps(results), encoding="utf-8")
"""
        raw_command = f"{shlex.quote(sys.executable)} -c {shlex.quote(child_script)}"
        exit_code = egress_runtime.run_domain_scoped_subprocess(
            raw_command,
            ("api.example.com",),
            project_dir=str(tmp_path),
            token_id="integration-token",
            journal_path=str(journal_path),
        )

        assert exit_code == 0
        result = json.loads(result_path.read_text(encoding="utf-8"))
        assert result["allowed"] == {"status": 200, "body": "origin-ok", "reason": ""}
        assert result["blocked"]["status"] == 403
        assert result["blocked"]["reason"] == "domain_not_allowlisted"
        assert result["rebind"]["status"] == 403
        assert result["rebind"]["reason"] == "blocked_resolved_address"
        assert result["direct"] == "blocked"
        assert result["run_entries"] == []
        assert seen_paths == ["/allowed"]
        assert connected_pins == ["93.184.216.34"]

        events = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
        assert any(event.get("decision") == "allow" and event.get("domain") == "api.example.com" for event in events)
        assert any(event.get("reason_code") == "domain_not_allowlisted" for event in events)
        assert any(event.get("reason_code") == "blocked_resolved_address" for event in events)
    finally:
        os_sandbox.socket.getaddrinfo = original_getaddrinfo
        os_sandbox._connect_pinned_upstream = original_connect
        origin.shutdown()
        origin.server_close()
        origin_thread.join(timeout=1.0)
        journal_path.unlink(missing_ok=True)


def test_domain_allowlist_proxy_blocks_dns_rebinding_and_pins_ip(monkeypatch):
    # 1. Direct helper checks for every disallowed IP class
    for bad_ip in (
        "127.0.0.1",
        "::1",
        "169.254.169.254",
        "10.0.0.1",
        "192.168.1.1",
        "172.16.0.1",
        "0.0.0.0",
        "::",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "224.0.0.1",
        "240.0.0.1",
        "fe80::1%eth0",
        "not-an-ip",
    ):
        assert os_sandbox._is_disallowed_ip(bad_ip) is True, bad_ip
    assert os_sandbox._is_disallowed_ip("93.184.216.34") is False
    assert os_sandbox._is_disallowed_ip("2606:2800:220:1:248:1893:25c8:1946") is False

    # 2. Mixed public + loopback DNS answer must fail closed completely
    orig_getaddrinfo = socket.getaddrinfo

    def _fake_mixed_getaddrinfo(host, port, type=0):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port)),
        ]

    monkeypatch.setattr(os_sandbox.socket, "getaddrinfo", _fake_mixed_getaddrinfo)
    with pytest.raises(os_sandbox._BlockedResolvedAddressError):
        os_sandbox._resolve_and_pin_public_addrs("allowed.example", 443)

    # 3. End-to-end proxy rejects allowlisted domain resolving to loopback/metadata/mapped-v6
    for evil_ip, af in (
        ("127.0.0.1", socket.AF_INET),
        ("169.254.169.254", socket.AF_INET),
        ("::1", socket.AF_INET6),
        ("::ffff:127.0.0.1", socket.AF_INET6),
    ):
        def _fake_evil(host, port, family=0, type=0, proto=0, flags=0, _ip=evil_ip, _af=af):
            if host == "allowed.example":
                sa = (_ip, port) if _af == socket.AF_INET else (_ip, port, 0, 0)
                return [(_af, socket.SOCK_STREAM, 6, "", sa)]
            return orig_getaddrinfo(host, port, family, type, proto, flags)

        monkeypatch.setattr(os_sandbox.socket, "getaddrinfo", _fake_evil)
        with os_sandbox.DomainAllowlistProxy(("allowed.example",)) as proxy:
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=2.0) as conn:
                conn.sendall(
                    b"CONNECT allowed.example:443 HTTP/1.1\r\nHost: allowed.example:443\r\n\r\n"
                )
                resp = conn.recv(1024).decode("latin-1")
            assert "403 Forbidden" in resp, f"{evil_ip}: {resp!r}"
            assert "blocked_resolved_address" in resp, f"{evil_ip}: {resp!r}"

    # 4. Valid public resolution connects strictly by the pinned IP sockaddr
    calls = []

    def _fake_public(host, port, type=0):
        calls.append(("getaddrinfo", host, port))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    class _FakeSocket:
        def __init__(self, af, socktype, proto):
            self.af = af

        def settimeout(self, timeout):
            pass

        def connect(self, sockaddr):
            calls.append(("connect", sockaddr))

        def close(self):
            pass

    monkeypatch.setattr(os_sandbox.socket, "getaddrinfo", _fake_public)
    monkeypatch.setattr(os_sandbox.socket, "socket", _FakeSocket)
    os_sandbox._connect_pinned_upstream("allowed.example", 443, 2.0)
    assert calls == [
        ("getaddrinfo", "allowed.example", 443),
        ("connect", ("93.184.216.34", 443)),
    ]
