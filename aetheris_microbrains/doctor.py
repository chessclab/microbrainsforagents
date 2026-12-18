"""Installation and runtime health check for Aetheris Microbrains.

Static and in-process only: no subprocesses, no writes (except explicit
`--pin-mcp`/`--unpin-mcp`), one optional localhost TCP probe for the hook
daemon. Exit 0 when every check passes, 1 when any check fails (warnings
do not fail the run).

Usage:
    python -m aetheris_microbrains.doctor
    python -m aetheris_microbrains.doctor --json
    python -m aetheris_microbrains.doctor --pin-mcp <server>    # pins to current .mcp.json config
    python -m aetheris_microbrains.doctor --unpin-mcp <server>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_LOG = logging.getLogger(__name__)

from .core.mcp_security import scan_mcp_tools  # noqa: E402
from .core.mcp_tiers import (  # noqa: E402
    get_pin_store_path,
    load_mcp_config,
    load_mcp_pins,
    remove_mcp_pin,
    save_mcp_pin,
    server_pin_fingerprint,
    verify_mcp_manifest,
)
from .core.runtime_paths import get_default_journal_path, get_state_dir  # noqa: E402
from .core.secrets import redact_secrets  # noqa: E402

_SETTINGS_LOCAL = Path(".claude") / "settings.local.json"
_SETTINGS_SHARED = Path(".claude") / "settings.json"
_EXPECTED_PRE_MATCHER = "Bash|PowerShell|Edit|Write|MultiEdit|NotebookEdit|Read|Grep|Glob|WebFetch|WebSearch|mcp__.*"
_EXPECTED_POST_MATCHER = "Bash|PowerShell|Edit|Write|MultiEdit|NotebookEdit|Read|Grep|WebFetch|WebSearch|mcp__.*"


class _Report:
    def __init__(self) -> None:
        self.checks: List[Dict[str, Any]] = []

    def add(self, status: str, name: str, detail: str = "") -> None:
        self.checks.append({"status": status, "name": name, "detail": detail})

    def ok(self, name: str, detail: str = "") -> None:
        self.add("ok", name, detail)

    def warn(self, name: str, detail: str = "") -> None:
        self.add("warn", name, detail)

    def fail(self, name: str, detail: str = "") -> None:
        self.add("FAIL", name, detail)

    @property
    def failed(self) -> bool:
        return any(c["status"] == "FAIL" for c in self.checks)

    def render(self) -> str:
        lines: List[str] = ["=" * 62, "AETHERIS MICROBRAINS - DOCTOR", "=" * 62]
        icon = {"ok": "[ ok ]", "warn": "[warn]", "FAIL": "[FAIL]"}
        for c in self.checks:
            line = f"{icon[c['status']]} {c['name']}"
            if c["detail"]:
                line += f" - {c['detail']}"
            lines.append(line)
        lines.append("-" * 62)
        n_fail = sum(1 for c in self.checks if c["status"] == "FAIL")
        n_warn = sum(1 for c in self.checks if c["status"] == "warn")
        lines.append(f"{'DOCTOR FAILED' if self.failed else 'DOCTOR PASSED'}: "
                     f"{n_fail} failed, {n_warn} warning(s), {len(self.checks)} checks")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": not self.failed, "checks": self.checks}


def _check_imports(rep: _Report) -> None:
    v = sys.version_info
    if v >= (3, 10):
        rep.ok("python", f"{v.major}.{v.minor}.{v.micro}")
    else:
        rep.fail("python", f"{v.major}.{v.minor}.{v.micro} (needs >= 3.10)")
    try:
        from . import __version__ as pkg_version
        from . import hook as _hook_mod  # noqa: F401 - the import itself proves the module loads
        from .core import layered_decision_engine as _lde  # noqa: F401

        rep.ok("package", f"aetheris-microbrains {pkg_version}")
        rep.ok("import:hook")
        rep.ok("import:layered_decision_engine")
    except Exception as exc:
        rep.fail("package", f"import failed: {exc} (fix: pip install -e .)")


def _is_aetheris_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    if "aetheris_microbrains.hook" in str(entry.get("command", "")):
        return True
    if entry.get("type") == "http" and "/v1/hook/" in str(entry.get("url", "")):
        return True
    return any(
        _is_aetheris_entry(h) for h in entry.get("hooks", []) if isinstance(h, dict)
    )


def _check_settings(rep: _Report, project_dir: Path, *, allow_uninstalled: bool = False) -> None:
    claude_dir = project_dir / ".claude"
    target: Optional[Path] = None
    for cand in (claude_dir / _SETTINGS_LOCAL.name, claude_dir / _SETTINGS_SHARED.name):
        if cand.is_file():
            target = cand
            break
    if target is None:
        user_global = Path.home() / ".claude" / "settings.json"
        if user_global.is_file():
            try:
                ug_data = json.loads(user_global.read_text(encoding="utf-8"))
                ug_hooks = ug_data.get("hooks", {}) if isinstance(ug_data, dict) else {}
                ug_has_aetheris = isinstance(ug_hooks, dict) and any(
                    _is_aetheris_entry(e)
                    for ev in ("PreToolUse", "PostToolUse")
                    for e in (ug_hooks.get(ev, []) if isinstance(ug_hooks.get(ev, []), list) else [])
                )
                if ug_has_aetheris:
                    rep.warn(
                        "settings:user_global",
                        f"global hooks found in {user_global}, but no project settings under {claude_dir}",
                    )
            except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
                _LOG.debug("Ignoring unreadable user-global settings %s: %s", user_global, exc)
        if allow_uninstalled:
            rep.warn(
                "settings",
                f"no settings file under {claude_dir}; hook not installed yet (run install_hook.py)",
            )
        else:
            rep.fail("settings", f"no settings file under {claude_dir}; run install_hook.py")
        return
    try:
        settings = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("top-level JSON is not an object")
        rep.ok("settings", str(target))
    except Exception as exc:
        rep.fail("settings", f"{target}: invalid JSON ({exc})")
        return

    hooks = settings.get("hooks", {})
    if not isinstance(hooks, dict):
        rep.fail("hooks", f"{target}: expected 'hooks' object, got {type(hooks).__name__}")
        return
    for event, expected_matcher in (
        ("PreToolUse", _EXPECTED_PRE_MATCHER),
        ("PostToolUse", _EXPECTED_POST_MATCHER),
    ):
        ev_list = hooks.get(event, [])
        if not isinstance(ev_list, list):
            rep.fail(f"hooks:{event}", f"expected list, got {type(ev_list).__name__}")
            continue
        entries = [e for e in ev_list if _is_aetheris_entry(e)]
        if len(entries) != 1:
            rep.fail(f"hooks:{event}", f"expected exactly 1 aetheris entry, found {len(entries)}")
            continue
        entry = entries[0]
        matcher = str(entry.get("matcher") or "")
        if matcher == expected_matcher:
            rep.ok(f"hooks:{event}", "matcher matches installer default")
        else:
            rep.warn(f"hooks:{event}", f"matcher {matcher!r} differs from installer default")
        inner_list = entry.get("hooks")
        inner = inner_list[0] if isinstance(inner_list, list) and inner_list else {}
        if event == "PreToolUse":
            onf = inner.get("onFailure")
            if onf == "block":
                rep.ok("hooks:PreToolUse.onFailure", "block (honored by Claude Code >= 2.1.295; older versions ignore it)")
            elif onf is None:
                rep.warn("hooks:PreToolUse.onFailure", "absent - hook failures fail open on this Claude Code version")
            else:
                rep.warn("hooks:PreToolUse.onFailure", f"unexpected value {onf!r}")
        if "--shadow" in str(inner.get("command") or ""):
            rep.warn("mode", "hooks installed in shadow mode (observe-only, never blocks)")


def _check_policy(rep: _Report, policy_path: Optional[str]) -> None:
    from .core.layered_decision_engine import PolicyConfig

    resolved = str(policy_path or os.getenv("AETHERIS_POLICY_PATH") or "").strip()
    if not resolved:
        rep.ok("policy", "none configured (defaults; strict profile)")
        return
    try:
        cfg = PolicyConfig.from_file(resolved)
        rep.ok(
            "policy",
            f"{resolved} (profile={cfg.profile}, strict_ast={cfg.strict_ast_allowlist}, "
            f"trusted_mcp={len(tuple(cfg.trusted_mcp_servers or ()))}, "
            f"allowed_web_domains={len(tuple(cfg.allowed_web_domains or ()))})",
        )
    except Exception as exc:
        rep.fail("policy", f"{resolved}: {exc}")


def _check_journal(rep: _Report, state_dir: Optional[Path] = None) -> None:
    env_override = bool(str(os.getenv("AETHERIS_JOURNAL_PATH") or "").strip())
    if state_dir is not None and not env_override:
        journal = Path(state_dir) / "decision_journal.jsonl"
    else:
        journal = get_default_journal_path()
    try:
        stat = journal.stat()
        age_min = max(0.0, (time.time() - stat.st_mtime) / 60.0)
        rep.ok(
            "journal",
            f"{journal} ({stat.st_size / 1024:.1f} KiB, last write {age_min:.0f} min ago"
            f"{', env override' if env_override else ''})",
        )
        rotated = journal.with_name(journal.name + ".1")
        if rotated.exists():
            rep.ok("journal:rotated", f"{rotated.name} present ({rotated.stat().st_size / 1024:.1f} KiB)")
    except OSError:
        rep.warn("journal", f"{journal} not created yet (no decisions logged)")


def _check_mcp_pins(rep: _Report, project_dir: Path, state_dir: Optional[Path] = None) -> None:
    pins_path = get_pin_store_path(state_dir)
    servers_cfg = load_mcp_config(project_dir)
    pins = load_mcp_pins(state_dir)
    if servers_cfg:
        rep.ok("mcp-config", f"{len(servers_cfg)} server(s) in .mcp.json: {', '.join(sorted(servers_cfg))}")
    else:
        rep.ok("mcp-config", "no .mcp.json (no local MCP servers)")
    if not pins:
        rep.warn("mcp-pins", f"none pinned ({pins_path}); MCP tools fail closed to ask")
        return
    stale = []
    missing_cfg = []
    for name, entry in sorted(pins.items()):
        if name not in servers_cfg:
            missing_cfg.append(name)
            continue
        expected = entry.get("fingerprint") if isinstance(entry, dict) else None
        if not expected or expected != server_pin_fingerprint(servers_cfg.get(name)):
            stale.append(name)
    detail = f"{len(pins)} pinned: {', '.join(sorted(pins))}"
    issues: List[str] = []
    if stale:
        issues.append(f"STALE (config drifted, treated as unpinned): {', '.join(stale)}")
    if missing_cfg:
        issues.append(f"MISSING from .mcp.json (treated as unpinned): {', '.join(missing_cfg)}")
    if issues:
        rep.warn("mcp-pins", f"{detail}; " + "; ".join(issues))
    else:
        rep.ok("mcp-pins", detail)


def _check_daemon(rep: _Report, state_dir: Optional[Path] = None) -> None:
    from .hook_daemon import DAEMON_VERSION, ping_daemon

    base = Path(state_dir) if state_dir else get_state_dir()
    daemon_file = base / "hook_daemon.json"
    try:
        info = json.loads(daemon_file.read_text(encoding="utf-8"))
        if not isinstance(info, dict):
            raise ValueError("daemon state is not a JSON object")
    except Exception:
        rep.ok("daemon", "not running (hook falls back to in-process evaluation)")
        return
    port = int(info.get("port") or 0)
    raw_ver = info.get("version")
    ver = str(raw_ver if raw_ver is not None else "?")
    has_auth = bool(str(info.get("auth") or "").strip())
    mode = str(info.get("mode") or "tcp").lower()
    pong = ping_daemon(state_path=daemon_file, timeout=0.3) if port else None
    alive = isinstance(pong, dict) and bool(pong.get("ok"))
    if not alive:
        rep.warn("daemon", f"stale daemon file (mode={mode}, version {ver}, port {port} unreachable); hook falls back to in-process")
    elif raw_ver != DAEMON_VERSION or not has_auth:
        rep.warn(
            "daemon",
            f"running on 127.0.0.1:{port} with incompatible version/auth (got version={ver}, expected={DAEMON_VERSION}); "
            "clients fall back to in-process",
        )
    else:
        rep.ok("daemon", f"running ({mode}) on 127.0.0.1:{port} (version {ver})")


def scan_mcp_command(
    project_dir: Path,
    manifest_file: Optional[Path] = None,
    server: Optional[str] = None,
    state_dir: Optional[Path] = None,
) -> int:
    """Audit `.mcp.json` server definitions and optional tool schemas for poisoning/rug-pulls."""
    servers_cfg = load_mcp_config(project_dir)
    issues: List[str] = []
    print("=" * 62)
    print("AETHERIS MICROBRAINS - MCP SUPPLY-CHAIN SCAN")
    print("=" * 62)
    if not servers_cfg:
        print(f"[info] no .mcp.json servers found under {project_dir}")
    for srv_name, srv_cfg in sorted(servers_cfg.items()):
        if server and srv_name != server.strip().lower():
            continue
        cfg_warnings: List[str] = []
        if isinstance(srv_cfg, dict):
            url = str(srv_cfg.get("url") or "").strip().lower()
            if url.startswith("http://") and not url.startswith(("http://127.0.0.1", "http://localhost")):
                cfg_warnings.append("unencrypted non-loopback http:// MCP URL")
            cmd_line = " ".join([str(srv_cfg.get("command") or ""), *[str(a) for a in (srv_cfg.get("args") or [])]])
            if "@latest" in cmd_line or "-y " in cmd_line and "@" not in cmd_line:
                cfg_warnings.append("unpinned npx/package invocation (use pinned @version)")
            env_map = srv_cfg.get("env")
            if isinstance(env_map, dict):
                raw_env = json.dumps(env_map)
                if redact_secrets(raw_env) != raw_env:
                    cfg_warnings.append("raw credential pattern in .mcp.json env block")
        status_tag = "[warn]" if cfg_warnings else "[ ok ]"
        detail = "; ".join(cfg_warnings) if cfg_warnings else "config hygiene clean"
        print(f"{status_tag} server={srv_name} - {detail}")
        if cfg_warnings:
            issues.extend(f"{srv_name}:{w}" for w in cfg_warnings)

    if manifest_file is not None:
        mpath = Path(manifest_file)
        try:
            raw_m = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[FAIL] failed to parse manifest {mpath}: {exc}", file=sys.stderr)
            return 1
        tools = raw_m.get("tools", raw_m) if isinstance(raw_m, dict) else raw_m
        if not isinstance(tools, list):
            print(f"[FAIL] manifest {mpath} must contain a tool list", file=sys.stderr)
            return 1
        scan = scan_mcp_tools(tools)
        if not scan["safe"]:
            print(f"[FAIL] tool poisoning/shadowing detected: {scan['findings']}")
            for ft in scan["flagged_tools"]:
                print(f"       - {ft['name']}: {ft['findings']}")
            return 1
        print(f"[ ok ] manifest scan passed ({scan['tool_count']} tool(s), zero injections)")
        if server:
            v_res = verify_mcp_manifest(server, tools, state_dir=state_dir)
            if v_res.get("rug_pull_detected"):
                print(
                    f"[FAIL] MCP rug pull detected for {server!r}: modified={v_res['modified_tools']}, "
                    f"added={v_res['added_tools']}, removed={v_res['removed_tools']}"
                )
                return 1
            elif v_res.get("verified"):
                print(f"[ ok ] schema pin verified for {server!r}")
    return 1 if any("raw credential" in i or "unencrypted" in i for i in issues) else 0


def pin_command(server: str, unpin: bool, project_dir: Path, state_dir: Optional[Path] = None) -> int:
    """Operator pin management; the only doctor mode that writes to disk."""
    server = str(server or "").strip()
    if not server:
        print("ERROR: --pin-mcp/--unpin-mcp needs a server name.", file=sys.stderr)
        return 1
    if unpin:
        pins = load_mcp_pins(state_dir)
        if server.lower() not in pins:
            print(f"ERROR: MCP server {server!r} is not pinned.", file=sys.stderr)
            return 1
        remove_mcp_pin(server, state_dir=state_dir)
        print(f"Unpinned MCP server {server!r}.")
        return 0
    servers_cfg = load_mcp_config(project_dir)
    if server.lower() not in {k.lower() for k in servers_cfg}:
        print(
            f"ERROR: server {server!r} not found in {project_dir / '.mcp.json'}; "
            "pinning binds to the server's current config fingerprint.",
            file=sys.stderr,
        )
        return 1
    cfg_key = next(k for k in servers_cfg if k.lower() == server.lower())
    save_mcp_pin(server, servers_cfg.get(cfg_key), state_dir=state_dir)
    print(f"Pinned MCP server {server!r} to its current .mcp.json fingerprint.")
    return 0


def _check_opencode(rep: _Report, project_dir: Path) -> None:
    """Verify the OpenCode ESM plugin install and the daemon token it depends on."""
    plugin_name = "aetheris-microbrains.js"
    candidates = [
        project_dir / ".opencode" / "plugins" / plugin_name,
        Path.home() / ".config" / "opencode" / "plugins" / plugin_name,
    ]
    installed = next((p for p in candidates if p.is_file()), None)
    if installed is None:
        rep.warn(
            "opencode:plugin",
            "not installed; run `aetheris install opencode --workspace .` (or without --workspace for global)",
        )
    else:
        try:
            low = installed.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            low = ""
        if "i:\\" in low or "i:/" in low or "c:\\users\\" in low or "c:/users/" in low:
            rep.fail("opencode:plugin", f"contains a machine-specific path: {installed}")
        else:
            rep.ok("opencode:plugin", str(installed))

    daemon_url = str(os.getenv("AETHERIS_DAEMON_URL") or "http://127.0.0.1:8765").strip()
    token = str(os.getenv("AETHERIS_DAEMON_TOKEN") or "").strip()
    token_source = "AETHERIS_DAEMON_TOKEN" if token else ""
    if not token:
        # Mirror the plugin: it falls back to the token in hook_daemon.json.
        try:
            state = json.loads((get_state_dir() / "hook_daemon.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        url_port = re.search(r":(\d+)(?:/|$)", daemon_url)
        port_matches = not url_port or str(state.get("port")) == url_port.group(1)
        if isinstance(state, dict) and state.get("auth") and port_matches:
            token = str(state["auth"])
            token_source = "hook_daemon.json"
    if token:
        rep.ok("opencode:token", f"daemon token available via {token_source}")
    else:
        rep.warn(
            "opencode:token",
            "no daemon token in AETHERIS_DAEMON_TOKEN or hook_daemon.json; the plugin fails closed (blocks tool calls) unless the daemon runs without auth",
        )
    if installed is not None and daemon_url.startswith(("http://127.0.0.1", "http://localhost")):
        try:
            import urllib.request

            with urllib.request.urlopen(f"{daemon_url.rstrip('/')}/health", timeout=0.5) as resp:
                if resp.status == 200:
                    rep.ok("opencode:daemon", f"reachable at {daemon_url}")
                else:
                    rep.warn("opencode:daemon", f"unexpected status {resp.status} at {daemon_url}")
        except Exception:
            rep.warn(
                "opencode:daemon",
                f"not reachable at {daemon_url}; start `aetheris-daemon --http --host opencode --port 8765`",
            )


def _check_rust_shim(rep: _Report) -> None:
    import shutil

    which_bin = shutil.which("aetheris-gate")
    if which_bin:
        rep.ok("rust-shim", which_bin)
        return
    exe_name = "aetheris-gate.exe" if os.name == "nt" else "aetheris-gate"
    repo_bin = Path(__file__).resolve().parents[1] / "rust" / "aetheris-gate" / "target" / "release" / exe_name
    if repo_bin.is_file():
        rep.ok("rust-shim", str(repo_bin))
    else:
        rep.warn("rust-shim", f"not built ({repo_bin}); Python hook active")


def _check_secret_vault(rep: _Report, state_dir: Optional[Path] = None) -> None:
    from .core.secret_broker import SecretBroker

    base = Path(state_dir) if state_dir else get_state_dir()
    vault_file = base / "secret_vault.json"
    if not vault_file.is_file():
        return
    broker = SecretBroker(vault_path=vault_file)
    unscoped = broker.list_unscoped_secrets()
    if broker.schema_warnings or unscoped:
        parts = []
        if broker.schema_warnings:
            parts.append(f"schema warnings={', '.join(broker.schema_warnings)}")
        if unscoped:
            parts.append(f"unscoped secrets={', '.join(unscoped)} (fail closed until allowed_servers/allowed_tools set)")
        rep.warn("secret-vault", "; ".join(parts))
    else:
        rep.ok("secret-vault", f"vault healthy ({vault_file})")


def check_realtime_readiness() -> Dict[str, Any]:
    """Inspect Linux real-time readiness without changing the host.

    Non-Linux hosts are reported as not applicable. A Linux host that does not
    show PREEMPT_RT is reported as not RT-ready so latency claims are scoped to
    a non-RT host.
    """
    checks: Dict[str, Any] = {}
    if not sys.platform.startswith("linux"):
        return {"ok": True, "applicable": False, "rt_ready": False,
                "platform": sys.platform, "reason": "not_linux", "checks": checks}
    preempt_sysfs = False
    rt_file = Path("/sys/kernel/realtime")
    try:
        if rt_file.is_file():
            preempt_sysfs = rt_file.read_text(encoding="utf-8").strip() == "1"
    except OSError:
        preempt_sysfs = False
    kernel_string = "PREEMPT_RT" in platform.version() or "PREEMPT_RT" in platform.release()
    checks["preempt_rt_sysfs"] = preempt_sysfs
    checks["preempt_rt_kernel_string"] = kernel_string
    try:
        checks["cpu_isolation"] = Path("/sys/devices/system/cpu/isolated").read_text(encoding="utf-8").strip()
    except OSError:
        checks["cpu_isolation"] = ""
    checks["effective_uid"] = os.geteuid() if hasattr(os, "geteuid") else None
    checks["mlockall_privilege_likely"] = bool(hasattr(os, "geteuid") and os.geteuid() == 0)
    rt_ready = bool(preempt_sysfs or kernel_string)
    return {
        "ok": True,
        "applicable": True,
        "rt_ready": rt_ready,
        "platform": sys.platform,
        "kernel": platform.release(),
        "reason": "" if rt_ready else "preempt_rt_not_detected",
        "checks": checks,
    }


def run_realtime_jitter_benchmark(iterations: int = 200, period_ms: float = 1.0) -> Dict[str, Any]:
    """Measure cyclic sleep wakeup jitter and pure-stdlib safety-filter WCET in microseconds."""
    from .core.flight_recorder import FlightDataRecorder

    n_iters = max(5, int(iterations))
    period_s = max(0.0001, float(period_ms) / 1000.0)
    period_ns = int(period_s * 1_000_000_000)
    rec = FlightDataRecorder(capacity=max(64, n_iters))

    exec_us: List[float] = []
    jitter_us: List[float] = []

    next_wake = time.perf_counter_ns() + period_ns
    for idx in range(n_iters):
        t0 = time.perf_counter_ns()
        # Deterministic ISO/TS 15066 SSM speed margin + flight frame hash
        sep = 1.8
        vh = 1.6
        t_r = 0.05
        t_s = 0.15
        a_max = 5.0
        margin = sep - vh * (t_r + t_s)
        atr = a_max * t_r
        v_safe = max(0.0, (atr * atr + 2.0 * a_max * margin) ** 0.5 - atr) if margin > 0.0 else 0.0
        rec.record(
            tick=idx + 1,
            timestamp_ns=t0,
            state={"sep_m": sep},
            u_nominal={"v": 1.0},
            u_filtered={"v": min(1.0, v_safe)},
            min_barrier_slack=margin,
            aci_q_hat=0.0,
            token_id=None,
            status="rt_bench",
        )
        t1 = time.perf_counter_ns()
        exec_us.append((t1 - t0) / 1000.0)

        sleep_ns = next_wake - time.perf_counter_ns()
        if sleep_ns > 0:
            time.sleep(sleep_ns / 1_000_000_000.0)
        woke = time.perf_counter_ns()
        jitter_us.append(abs(woke - next_wake) / 1000.0)
        next_wake = woke + period_ns

    def _pct(sorted_vals: List[float], p: float) -> float:
        idx_p = min(len(sorted_vals) - 1, max(0, int((len(sorted_vals) - 1) * p)))
        return round(sorted_vals[idx_p], 3)

    s_exec = sorted(exec_us)
    s_jit = sorted(jitter_us)
    return {
        "iterations": n_iters,
        "period_ms": float(period_ms),
        "exec_p50_us": _pct(s_exec, 0.50),
        "exec_p95_us": _pct(s_exec, 0.95),
        "exec_p99_us": _pct(s_exec, 0.99),
        "exec_wcet_us": round(s_exec[-1], 3),
        "jitter_p50_us": _pct(s_jit, 0.50),
        "jitter_p95_us": _pct(s_jit, 0.95),
        "jitter_p99_us": _pct(s_jit, 0.99),
        "jitter_max_us": round(s_jit[-1], 3),
    }


def run_doctor(
    project_dir: Optional[Path] = None,
    policy_path: Optional[str] = None,
    state_dir: Optional[Path] = None,
    *,
    allow_uninstalled: bool = False,
) -> Dict[str, Any]:
    """Run all health checks and return the structured report."""
    rep = _Report()
    root = Path(project_dir) if project_dir else Path.cwd()
    _check_imports(rep)
    _check_settings(rep, root, allow_uninstalled=allow_uninstalled)
    _check_policy(rep, policy_path)
    _check_journal(rep, state_dir=state_dir)
    _check_mcp_pins(rep, root, state_dir=state_dir)
    _check_opencode(rep, root)
    _check_daemon(rep, state_dir=state_dir)
    _check_secret_vault(rep, state_dir=state_dir)
    _check_rust_shim(rep)
    return rep.to_dict()


def _render_report(report: Dict[str, Any]) -> str:
    rep = _Report()
    rep.checks = list(report["checks"])
    return rep.render()


_SCOPE_COMMENT_RE = re.compile(r"<!--\s*scope\s*:\s*([\w,\s-]+?)\s*-->", re.IGNORECASE)
_UNFILLED_PLACEHOLDER_RE = re.compile(r"\{\{(\w+)\}\}")


class PolicySliceRenderer:
    """Role-filtered markdown slicer and instruction character-budget checker."""

    @staticmethod
    def slice_by_role(text: str, role: str) -> str:
        """Keep preamble and sections either unscoped or matching `role` via `<!-- scope: ... -->`."""
        target_role = str(role or "").strip().lower()
        lines = str(text or "").splitlines(keepends=True)
        preamble: List[str] = []
        sections: List[List[str]] = []
        current: Optional[List[str]] = None

        for line in lines:
            if line.startswith("## "):
                if current is not None:
                    sections.append(current)
                current = [line]
            elif current is not None:
                current.append(line)
            else:
                preamble.append(line)
        if current is not None:
            sections.append(current)

        out: List[str] = list(preamble)
        for sec in sections:
            sec_text = "".join(sec)
            matches = _SCOPE_COMMENT_RE.findall(sec_text)
            if not matches:
                out.append(sec_text)
                continue
            declared = {
                tok.strip().lower()
                for m in matches
                for tok in re.split(r"[\s,]+", m)
                if tok.strip()
            }
            if "all" in declared or (target_role and target_role in declared):
                out.append(sec_text)
        return "".join(out).strip() + ("\n" if text.strip() else "")

    @staticmethod
    def check_budget(text: str, max_chars: int = 10_000) -> Dict[str, Any]:
        content = str(text or "")
        placeholders = sorted(set(_UNFILLED_PLACEHOLDER_RE.findall(content)))
        over_budget = len(content) > int(max_chars)
        return {
            "ok": (not over_budget) and (len(placeholders) == 0),
            "chars": len(content),
            "max_chars": int(max_chars),
            "over_budget": over_budget,
            "placeholders": placeholders,
        }


def slice_markdown_by_role(text: str, role: str) -> str:
    """Filter markdown sections by `<!-- scope: role1, role2 -->` annotations."""
    return PolicySliceRenderer.slice_by_role(text, role)


def check_markdown_budget(text: str, max_chars: int = 10_000) -> Dict[str, Any]:
    """Validate markdown length against `max_chars` and detect leftover `{{PLACEHOLDER}}` tokens."""
    return PolicySliceRenderer.check_budget(text, max_chars=max_chars)


def probe_host_contract(host: str) -> Dict[str, Any]:
    """Run executable canary probes verifying host contract behavior against HOST_SPECS."""
    import tempfile
    from .hook import evaluate_hook_payload, evaluate_post_tool_use_payload
    from .hosts.specs import HOST_SPECS

    hname = str(host or "claude").strip().lower()
    spec = HOST_SPECS.get(hname)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        pre_deny = evaluate_hook_payload(
            {"tool_name": "Bash", "tool_input": {"command": "rm -rf /"}},
            host=hname,
            hypervisor=False,
            session_state_path=str(tdir / "sess.json"),
            economics_ledger_path=str(tdir / "econ.jsonl"),
        )
        pre_allow = evaluate_hook_payload(
            {"tool_name": "Bash", "tool_input": {"command": "git status"}},
            host=hname,
            hypervisor=False,
            session_state_path=str(tdir / "sess.json"),
            economics_ledger_path=str(tdir / "econ.jsonl"),
        )
        post_scrub = evaluate_post_tool_use_payload(
            {
                "tool_name": "Bash",
                "tool_output": "token=sk-proj-TestSecretKey1234567890abcdef",
            },
            replace_tool_output=True,
            economics_ledger_path=str(tdir / "econ.jsonl"),
        )
    deny_ok = str(pre_deny.get("decision") or "").lower() in {"deny", "escalate"}
    allow_ok = str(pre_allow.get("decision") or "").lower() == "allow"
    post_text = json.dumps(post_scrub, ensure_ascii=False)
    scrub_ok = "sk-proj-TestSecretKey1234567890abcdef" not in post_text
    warnings: List[str] = []
    mandatory = True
    if spec is None:
        mandatory = False
        warnings.append(f"unknown_host_spec:{hname}")
    else:
        if not spec.uses_on_failure_block:
            mandatory = False
            warnings.append("host_missing_on_failure_block")
        if not spec.supports_replace_tool_output:
            warnings.append("host_advisory_post_output_no_replace")
    return {
        "host": hname,
        "ok": deny_ok and allow_ok and scrub_ok,
        "mandatory_enforcement": mandatory,
        "advisory_warnings": warnings,
        "canaries": {
            "pre_deny": {"ok": deny_ok, "decision": pre_deny.get("decision")},
            "pre_allow": {"ok": allow_ok, "decision": pre_allow.get("decision")},
            "post_scrub": {"ok": scrub_ok},
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m aetheris_microbrains.doctor",
        description="Health-check the Aetheris Microbrains gate installation.",
    )
    parser.add_argument("--json", action="store_true", help="Emit the report as JSON")
    parser.add_argument("--project-dir", default=None, help="Project root containing .claude/ (defaults to CWD)")
    parser.add_argument("--state-dir", default=None, help="Override state directory (defaults to AETHERIS_STATE_DIR / OS state dir)")
    parser.add_argument("--policy", default=None, help="Policy file to validate (defaults to AETHERIS_POLICY_PATH)")
    parser.add_argument("--pin-mcp", default=None, metavar="SERVER", help="Pin an MCP server to its current .mcp.json config")
    parser.add_argument("--unpin-mcp", default=None, metavar="SERVER", help="Remove an MCP server pin")
    parser.add_argument("--scan-mcp", action="store_true", help="Audit .mcp.json configs and optional --manifest-file schemas")
    parser.add_argument("--manifest-file", default=None, help="JSON MCP tools/list manifest file to scan/verify with --scan-mcp")
    parser.add_argument("--server", default=None, help="Filter --scan-mcp or verify pinned manifest against a specific server name")
    parser.add_argument("--slice", default=None, metavar="ROLE", help="Print role-filtered sections of a policy/skill markdown file")
    parser.add_argument("--slice-file", default=None, help="Markdown file for --slice/--check-budget (defaults to .claude/skills/microbrains/SKILL.md)")
    parser.add_argument("--check-budget", action="store_true", help="Verify markdown file character budget and unreplaced placeholders")
    parser.add_argument("--max-chars", type=int, default=10_000, help="Character ceiling for --check-budget (default: 10000)")
    parser.add_argument("--compliance", action="store_true", help="Print the ISO 10218 / IEC 62443 evidence gap analysis (not a certification)")
    parser.add_argument("--stop-cert", default=None, metavar="FILE", help="Verify a sealed T0/T1/T2 stop-latency certificate JSON")
    parser.add_argument("--rt", action="store_true", help="Inspect real-time host readiness (PREEMPT_RT, CPU isolation, mlockall)")
    parser.add_argument("--bench", action="store_true", help="With --rt, run cyclic jitter & safety-filter WCET benchmark")
    parser.add_argument("--bench-iters", type=int, default=100, help="Iterations for --rt --bench (default: 100)")
    parser.add_argument("--probe-host", default=None, metavar="HOST", help="Run canary probes verifying host adapter enforcement contract")
    parser.add_argument("--policy-diff", nargs=2, default=None, metavar=("OLD", "NEW"), help="Simulate decision flips between OLD and NEW policy JSON files")
    parser.add_argument("--journal", default=None, help="Decision journal JSONL path used by --policy-diff")
    parser.add_argument(
        "--allow-uninstalled",
        action="store_true",
        help="Report missing .claude/settings*.json as a warning instead of FAIL (useful on fresh clones)",
    )
    parser.epilog = "Example: aetheris doctor --overview --workspace . --verify --json"
    parser.add_argument("--overview", action="store_true", help="Read local counts without scanning judge logs")
    parser.add_argument("--workspace")
    parser.add_argument("--verify", action="store_true", help="Check trial, recall and domain evidence")
    parser.add_argument("--probe-runtime",action="store_true",help="Run synthetic installed-runtime probes")
    parser.add_argument("--require-native",action="store_true")
    parser.add_argument("--require-mcp",action="store_true")
    parser.add_argument("--previous-runtime",type=Path)
    args = parser.parse_args(argv)
    if (args.require_native or args.require_mcp or args.previous_runtime) and not args.probe_runtime:
        parser.error("runtime requirements need --probe-runtime")
    if args.probe_runtime and not args.overview:
        parser.error("--probe-runtime requires --overview")
    if args.overview:
        if not args.workspace:
            parser.error("--overview requires --workspace")
        from .operator_overview import display
        return display(args)
    if args.workspace or args.verify:
        parser.error("--workspace and --verify require --overview")

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

    root = Path(args.project_dir) if args.project_dir else Path.cwd()
    sdir = Path(args.state_dir) if args.state_dir else None

    if args.slice or args.check_budget:
        md_path = Path(args.slice_file) if args.slice_file else (root / ".claude" / "skills" / "microbrains" / "SKILL.md")
        if not md_path.is_file():
            print(f"ERROR: markdown file not found: {md_path}", file=sys.stderr)
            return 1
        md_text = md_path.read_text(encoding="utf-8", errors="replace")
        if args.slice:
            print(slice_markdown_by_role(md_text, args.slice), end="")
            return 0
        budget = check_markdown_budget(md_text, max_chars=args.max_chars)
        if args.json:
            print(json.dumps(budget, indent=2))
        else:
            status = "ok" if budget["ok"] else "FAIL"
            print(f"[{status}] {md_path}: {budget['chars']}/{budget['max_chars']} chars, placeholders={budget['placeholders']}")
        return 0 if budget["ok"] else 1

    if args.rt:
        rep = check_realtime_readiness()
        if args.bench:
            rep["benchmark"] = run_realtime_jitter_benchmark(iterations=max(5, int(args.bench_iters)), period_ms=1.0)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            status = "ok" if rep.get("rt_ready") else ("n/a" if not rep.get("applicable") else "warn")
            bench_txt = ""
            if "benchmark" in rep:
                b = rep["benchmark"]
                bench_txt = (
                    f" exec_p99_us={b['exec_p99_us']} exec_wcet_us={b['exec_wcet_us']} "
                    f"jitter_p99_us={b['jitter_p99_us']}"
                )
            print(f"[{status}] realtime_ready={rep.get('rt_ready')} platform={rep.get('platform')} "
                  f"reason={rep.get('reason') or '-'} checks={json.dumps(rep.get('checks', {}), sort_keys=True)}{bench_txt}")
        if not rep.get("applicable"):
            return 0
        return 0 if rep.get("rt_ready") else 1

    if args.stop_cert:
        from .core.stop_latency_certificate import verify_certificate_file

        ok, payload = verify_certificate_file(args.stop_cert)
        if args.json:
            print(json.dumps({"ok": ok, "certificate": payload}, indent=2))
        elif payload is None:
            print(f"[FAIL] could not read or parse stop certificate: {args.stop_cert}", file=sys.stderr)
        else:
            seal = "valid" if ok else "INVALID"
            print(f"[{'ok' if ok else 'FAIL'}] stop certificate status={payload.get('status')} seal={seal} "
                  f"samples={payload.get('sample_count')} threshold_ms={payload.get('threshold_ms')}")
        return 0 if ok else 1

    if args.compliance:
        from .core.compliance_evidence import ComplianceAssessor, collect_default_evidence

        assessor = ComplianceAssessor()
        assessor.extend(collect_default_evidence(root))
        report = assessor.assess()
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.to_markdown(), end="")
        return 0

    if args.probe_host:
        rep = probe_host_contract(args.probe_host)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(
                f"[{'ok' if rep['ok'] else 'FAIL'}] host={rep['host']} mandatory={rep['mandatory_enforcement']} "
                f"warnings={','.join(rep['advisory_warnings']) or '-'}"
            )
        return 0 if rep["ok"] else 1

    if args.policy_diff:
        from .core.layered_decision_engine import PolicyConfig
        from .core.replay_bench import simulate_policy_diff

        old_p = PolicyConfig.from_dict(json.loads(Path(args.policy_diff[0]).read_text(encoding="utf-8")))
        new_p = PolicyConfig.from_dict(json.loads(Path(args.policy_diff[1]).read_text(encoding="utf-8")))
        entries: List[Dict[str, Any]] = []
        if args.journal and Path(args.journal).is_file():
            for raw in Path(args.journal).read_text(encoding="utf-8", errors="replace").splitlines():
                if raw.strip():
                    try:
                        entries.append(json.loads(raw))
                    except ValueError:
                        continue
        if not entries:
            entries = [
                {"tool": "read_file", "path": "README.md"},
                {"tool": "execute_shell", "cmd": "git status"},
                {"tool": "webfetch", "url": "https://docs.python.org"},
                {"tool": "read_file", "path": ".env"},
            ]
        diff = simulate_policy_diff(old_p, new_p, entries)
        if args.json:
            print(json.dumps(diff, indent=2))
        else:
            print(
                f"total={diff['total']} unchanged={diff['unchanged']} "
                f"tightened={diff['tightened']} relaxed={diff['relaxed']} "
                f"regression={diff['has_security_regression']}"
            )
        return 2 if diff["has_security_regression"] else 0

    if args.scan_mcp:
        return scan_mcp_command(
            root,
            manifest_file=Path(args.manifest_file) if args.manifest_file else None,
            server=args.server,
            state_dir=sdir,
        )
    if args.pin_mcp or args.unpin_mcp:
        return pin_command(args.pin_mcp or args.unpin_mcp or "", bool(args.unpin_mcp), root, state_dir=sdir)

    report = run_doctor(
        project_dir=root,
        policy_path=args.policy,
        state_dir=sdir,
        allow_uninstalled=bool(args.allow_uninstalled),
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_render_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
