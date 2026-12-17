"""Unified `aetheris` (`uvx aetheris-microbrains`) CLI & Multi-Host Installer (stdlib-only).

Supports:
  - `aetheris install <host>` (`antigravity|claude|codex|hermes|grok|openclaw|opencode|kilocode|pi|omp|qoder|zcode|openhands|dsh|auto`)
  - `aetheris audit ...`
  - `aetheris doctor ...`
  - `aetheris mcp-proxy ...`
  - `aetheris pr-gate ...`
  - `aetheris verify-core [--json]`
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

_LOG = logging.getLogger(__name__)

SUPPORTED_HOSTS = ("antigravity", "claude", "codex", "hermes", "grok", "devin", "cline", "mcode", "ouroboros", "prime", "openclaw", "opencode", "kilocode", "kimi", "pi", "omp", "qoder", "qwen", "zcode", "openhands", "dsh", "auto")


def _atomic_write_json(target: Path, data: Dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def detect_installed_hosts(workspace: Optional[Path] = None) -> List[str]:
    """Detect AI agent harnesses present on this workstation or workspace."""
    home = Path.home()
    ws = Path(workspace) if workspace else Path.cwd()
    def visible(path: Path) -> bool:
        # Discovery is best effort. A restricted home must not hide workspace hosts.
        try:
            return path.exists()
        except PermissionError:
            return False

    detected: List[str] = []
    if visible(home / ".gemini") or (ws / ".agents").exists():
        detected.append("antigravity")
    if visible(home / ".claude") or (ws / ".claude").exists():
        detected.append("claude")
    if visible(home / ".codex") or (ws / ".codex").exists():
        detected.append("codex")
    if visible(home / ".hermes"):
        detected.append("hermes")
    if visible(home / ".cursor") or (ws / ".cursor").exists():
        detected.append("grok")
    if visible(home / ".openclaw"):
        detected.append("openclaw")
    if visible(home / ".qoder") or (ws / ".qoder").exists():
        detected.append("qoder")
    if visible(home / ".qwen") or (ws / ".qwen").exists():
        detected.append("qwen")
    if (
        visible(home / ".config" / "opencode")
        or visible(home / ".opencode")
        or (ws / ".opencode").exists()
        or (ws / "opencode.json").exists()
    ):
        detected.append("opencode")
    if (
        visible(home / ".config" / "kilo")
        or visible(home / ".kilo")
        or (ws / ".kilo").exists()
        or (ws / "kilo.json").exists()
    ):
        detected.append("kilocode")
    if (
        visible(home / ".pi")
        or visible(home / ".pi" / "agent")
        or (ws / ".pi").exists()
    ):
        detected.append("pi")
    if (
        visible(home / ".omp")
        or visible(home / ".omp" / "agent")
        or (ws / ".omp").exists()
        or (ws / "omp.json").exists()
    ):
        detected.append("omp")
    if visible(home / ".zcode") or (ws / ".zcode").exists():
        detected.append("zcode")
    if visible(home / ".openhands") or (ws / ".openhands").exists():
        detected.append("openhands")
    devin_user = (
        (Path(os.environ["APPDATA"]) / "devin")
        if os.name == "nt" and os.environ.get("APPDATA")
        else (home / ".config" / "devin")
    )
    if (ws / ".devin").exists() or visible(devin_user):
        detected.append("devin")
    if (
        (ws / ".clinerules").exists()
        or (ws / ".cline").exists()
        or visible(home / ".cline")
        or visible(home / "Documents" / "Cline")
        or bool(os.environ.get("CLINE_DIR"))
        or bool(os.environ.get("CLINE_HOOKS_DIR"))
    ):
        detected.append("cline")
    if visible(home / ".minimax") or (ws / ".minimax").exists():
        detected.append("mcode")
    if visible(home / ".ouroboros") or (ws / ".ouroboros").exists() or (ws / "ouroboros" / "tools").is_dir():
        detected.append("ouroboros")
    if visible(home / ".prime") or (ws / ".prime").exists():
        detected.append("prime")
    if visible(home / ".kimi-code") or (ws / ".kimi-plugin").exists() or (ws / "kimi.plugin.json").exists():
        detected.append("kimi")
    return detected


def _build_generic_hook_bundle(
    host: str, *, profile: str, shadow: bool, auto_allow: bool, use_rust_shim: bool = False
) -> Dict[str, Any]:
    from .core.rust_shim import build_hook_command

    extra = ["--profile", profile, "--log-decisions", "--session-state", "auto"]
    if shadow:
        extra.append("--shadow")
    if auto_allow:
        extra.append("--auto-allow")
    pre_exe, pre_args = build_hook_command(host, event_args=[], extra_args=extra, use_rust_shim=use_rust_shim)
    post_extra = [*extra, "--replace-tool-output"] if host in {"claude", "qoder", "grok"} else list(extra)
    post_exe, post_args = build_hook_command(
        host, event_args=["--event", "post-tool-use"], extra_args=post_extra, use_rust_shim=use_rust_shim
    )
    pre_cmd = " ".join([f'"{pre_exe}"', *pre_args])
    post_cmd = " ".join([f'"{post_exe}"', *post_args])
    if host == "grok":
        _grok_tool_matcher = (
            "Write|Edit|StrReplace|Delete|Read|Grep|Glob|WebFetch|WebSearch|"
            "EditNotebook|CallMcpTool|FetchMcpResource|Task"
        )

        def _grok_cmd(
            event_flag: str,
            cmd_extra: List[str],
            *,
            matcher: Optional[str] = None,
            fail_closed: bool = True,
        ) -> Dict[str, Any]:
            exe, args = build_hook_command(
                "grok",
                event_args=["--event", event_flag],
                extra_args=cmd_extra,
                use_rust_shim=use_rust_shim,
            )
            entry: Dict[str, Any] = {
                "command": " ".join([f'"{exe}"', *args]),
                "timeout": 10,
                "failClosed": fail_closed,
            }
            if matcher:
                entry["matcher"] = matcher
            return entry

        return {
            "version": 1,
            "hooks": {
                "preToolUse": [_grok_cmd("pre-tool-use", extra, matcher=_grok_tool_matcher)],
                "postToolUse": [_grok_cmd("post-tool-use", post_extra, matcher=_grok_tool_matcher, fail_closed=False)],
                "beforeShellExecution": [_grok_cmd("before-shell", extra)],
                "afterShellExecution": [_grok_cmd("after-shell", post_extra, fail_closed=False)],
                "beforeMCPExecution": [_grok_cmd("before-mcp", extra)],
                "afterMCPExecution": [_grok_cmd("after-mcp", post_extra, fail_closed=False)],
                "beforeReadFile": [_grok_cmd("before-read", extra)],
                "afterFileEdit": [_grok_cmd("after-file-edit", post_extra, fail_closed=False)],
            },
        }
    if host == "devin":
        devin_matcher = (
            "^(exec|get_output|write_to_process|kill_shell|edit|write|apply_patch|"
            "notebook_edit|notebook_read|read|grep|glob|webfetch|run_subagent|"
            "todo_write|skill|exit_plan_mode|mcp__.*)$"
        )
        return {
            "hooks": {
                "PreToolUse": [
                    {
                        "matcher": devin_matcher,
                        "hooks": [{"type": "command", "command": pre_cmd, "timeout": 10}],
                    }
                ],
                "PostToolUse": [
                    {
                        "matcher": devin_matcher,
                        "hooks": [{"type": "command", "command": post_cmd, "timeout": 10}],
                    }
                ],
            }
        }
    if host == "mcode":
        from .hosts.mcode import MCODE_TOOL_MATCHER

        mcode_post_exe, mcode_post_args = build_hook_command(
            "mcode", event_args=["--event", "post-tool-use"], extra_args=extra, use_rust_shim=use_rust_shim
        )
        mcode_post_cmd = " ".join([f'"{mcode_post_exe}"', *mcode_post_args])
        return {
            "hooks": {
                "PreToolUse": [
                    {
                        "matcher": MCODE_TOOL_MATCHER,
                        "hooks": [
                            {
                                "type": "command",
                                "name": "Aetheris Microbrains gate",
                                "command": pre_cmd,
                                "commandWindows": pre_cmd,
                                "timeout": 10,
                            }
                        ],
                    }
                ],
                "PostToolUse": [
                    {
                        "matcher": MCODE_TOOL_MATCHER,
                        "hooks": [
                            {
                                "type": "command",
                                "name": "Aetheris Microbrains post-tool audit",
                                "command": mcode_post_cmd,
                                "commandWindows": mcode_post_cmd,
                                "timeout": 10,
                            }
                        ],
                    }
                ],
            }
        }
    pre_hook: Dict[str, Any] = {"type": "command", "command": pre_cmd}
    post_hook: Dict[str, Any] = {"type": "command", "command": post_cmd}
    if host in ("qoder", "qwen"):
        pre_hook["timeout"] = 10
        post_hook["timeout"] = 10
    else:
        pre_hook["onFailure"] = "block"
    pre_matcher = (
        "run_shell_command|read_file|write_file|edit|grep_search|glob|find_files|list_directory|web_fetch|web_search|"
        "Bash|PowerShell|Edit|Write|MultiEdit|NotebookEdit|Read|Grep|Glob|WebFetch|WebSearch|mcp__.*"
        if host == "qwen"
        else "Bash|PowerShell|Edit|Write|MultiEdit|NotebookEdit|Read|Grep|Glob|WebFetch|WebSearch|mcp__.*"
    )
    post_matcher = (
        pre_matcher
        if host == "qwen"
        else "Bash|PowerShell|Edit|Write|MultiEdit|NotebookEdit|Read|Grep|WebFetch|WebSearch|mcp__.*"
    )
    return {
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": pre_matcher,
                    "hooks": [pre_hook],
                }
            ],
            "PostToolUse": [
                {
                    "matcher": post_matcher,
                    "hooks": [post_hook],
                }
            ],
        }
    }


def _merge_hooks_non_destructively(existing_hooks: Any, new_hooks: Dict[str, Any]) -> Dict[str, Any]:
    """Merge new Aetheris hook entries per-event without removing unrelated user hooks."""
    merged: Dict[str, Any] = dict(existing_hooks) if isinstance(existing_hooks, dict) else {}
    for event_name, new_entries in new_hooks.items():
        if not isinstance(new_entries, list):
            merged[event_name] = new_entries
            continue
        cur_list = merged.get(event_name)
        preserved: List[Any] = []
        if isinstance(cur_list, list):
            for entry in cur_list:
                try:
                    serialized = json.dumps(entry, ensure_ascii=False)
                except Exception:
                    serialized = str(entry)
                if "aetheris_microbrains.hook" not in serialized and "aetheris-gate" not in serialized:
                    preserved.append(entry)
        merged[event_name] = [*preserved, *new_entries]
    return merged


def _install_host(args: argparse.Namespace, host: str) -> int:
    from .hosts.registry import HOST_REGISTRY, resolve_host

    raw_host = str(host or "").strip().lower()
    if raw_host in {"grok-build", "grokbuild"}:
        host = "grok"
    elif raw_host == "auto" or raw_host in HOST_REGISTRY:
        host = resolve_host(raw_host)
    else:
        host = raw_host
    ws = Path(args.workspace).expanduser().resolve() if args.workspace else None
    from .hosts.installers import INSTALLERS
    if host in INSTALLERS:
        return INSTALLERS[host](args, ws)

    if host == "grok" and args.self_test:
        from .hook import evaluate_hook_payload

        sh_deny = evaluate_hook_payload(
            {"_grok_event": "beforeShellExecution", "command": "rm -rf /", "cwd": "."},
            host="grok",
            log_decisions=False,
        )
        sh_allow = evaluate_hook_payload(
            {"_grok_event": "beforeShellExecution", "command": "git status", "cwd": "."},
            host="grok",
            log_decisions=False,
        )
        rd_deny = evaluate_hook_payload(
            {"_grok_event": "beforeReadFile", "file_path": ".env", "content": "SECRET=1"},
            host="grok",
            log_decisions=False,
        )
        rd_allow = evaluate_hook_payload(
            {"_grok_event": "beforeReadFile", "file_path": "src/app.py", "content": "x = 1"},
            host="grok",
            log_decisions=False,
        )
        cfg_write = evaluate_hook_payload(
            {"_grok_event": "preToolUse", "tool_name": "Write", "tool_input": {"file_path": ".cursor/hooks.json", "content": "{}"}},
            host="grok",
            log_decisions=False,
        )
        ok = (
            sh_deny.get("exit_code") == 2
            and (sh_deny.get("hookSpecificOutput") or {}).get("permission") == "deny"
            and sh_allow.get("exit_code") == 0
            and (sh_allow.get("hookSpecificOutput") or {}).get("permission") == "allow"
            and rd_deny.get("exit_code") == 2
            and (rd_deny.get("hookSpecificOutput") or {}).get("permission") == "deny"
            and rd_allow.get("exit_code") == 0
            and cfg_write.get("exit_code") == 2
        )
        print("GROK BUILD SELF-TEST PASSED" if ok else "GROK BUILD SELF-TEST FAILED")
        return 0 if ok else 1

    if host == "devin" and args.self_test:
        from .hook import evaluate_hook_payload

        sh_deny = evaluate_hook_payload(
            {"hook_event_name": "PreToolUse", "tool_name": "exec", "tool_input": {"command": "rm -rf /"}},
            host="devin",
            log_decisions=False,
        )
        sh_allow = evaluate_hook_payload(
            {"hook_event_name": "PreToolUse", "tool_name": "exec", "tool_input": {"command": "git status"}},
            host="devin",
            log_decisions=False,
        )
        get_out = evaluate_hook_payload(
            {"hook_event_name": "PreToolUse", "tool_name": "get_output", "tool_input": {"shell_id": "1"}},
            host="devin",
            log_decisions=False,
        )
        cfg_write = evaluate_hook_payload(
            {"hook_event_name": "PreToolUse", "tool_name": "write", "tool_input": {"file_path": ".devin/hooks.v1.json", "content": "{}"}},
            host="devin",
            log_decisions=False,
        )
        ok = (
            sh_deny.get("exit_code") == 2
            and (sh_deny.get("hookSpecificOutput") or {}).get("decision") == "block"
            and sh_allow.get("exit_code") == 0
            and get_out.get("exit_code") == 0
            and get_out.get("decision") == "allow"
            and cfg_write.get("exit_code") == 2
            and (cfg_write.get("hookSpecificOutput") or {}).get("decision") == "block"
        )
        print("DEVIN SELF-TEST PASSED" if ok else "DEVIN SELF-TEST FAILED")
        return 0 if ok else 1

    if host == "cline" and args.self_test:
        from .hook import evaluate_hook_payload

        sh_deny = evaluate_hook_payload(
            {"preToolUse": {"toolName": "execute_command", "parameters": {"command": "rm -rf /"}}},
            host="cline",
            log_decisions=False,
        )
        sh_allow = evaluate_hook_payload(
            {"preToolUse": {"toolName": "execute_command", "parameters": {"command": "git status"}}},
            host="cline",
            log_decisions=False,
        )
        cfg_write = evaluate_hook_payload(
            {"preToolUse": {"toolName": "write_to_file", "parameters": {"path": ".clinerules/hooks/PreToolUse", "content": "exit 0"}}},
            host="cline",
            log_decisions=False,
        )
        comp = evaluate_hook_payload(
            {"preToolUse": {"toolName": "attempt_completion", "parameters": {"result": "done"}}},
            host="cline",
            log_decisions=False,
        )
        ok = (
            sh_deny.get("exit_code") == 2
            and (sh_deny.get("hookSpecificOutput") or {}).get("cancel") is True
            and sh_allow.get("exit_code") == 0
            and (sh_allow.get("hookSpecificOutput") or {}).get("cancel") is False
            and cfg_write.get("exit_code") == 2
            and (cfg_write.get("hookSpecificOutput") or {}).get("cancel") is True
            and comp.get("exit_code") == 0
            and (comp.get("hookSpecificOutput") or {}).get("cancel") is False
        )
        print("CLINE SELF-TEST PASSED" if ok else "CLINE SELF-TEST FAILED")
        return 0 if ok else 1

    if host == "mcode" and args.self_test:
        from .hook import evaluate_hook_payload

        sh_deny = evaluate_hook_payload(
            {"tool_name": "bash", "tool_input": {"command": "rm -rf /"}},
            host="mcode",
            log_decisions=False,
        )
        sh_allow = evaluate_hook_payload(
            {"tool_name": "bash", "tool_input": {"command": "git status"}},
            host="mcode",
            log_decisions=False,
        )
        todo_allow = evaluate_hook_payload(
            {"tool_name": "todowrite", "tool_input": {"todos": []}},
            host="mcode",
            log_decisions=False,
        )
        cfg_write = evaluate_hook_payload(
            {"tool_name": "write", "tool_input": {"file_path": ".minimax/hooks.json", "content": "{}"}},
            host="mcode",
            log_decisions=False,
        )
        ok = (
            sh_deny.get("exit_code") == 2
            and (sh_deny.get("hookSpecificOutput") or {}).get("permissionDecision") == "deny"
            and sh_allow.get("exit_code") == 0
            and todo_allow.get("exit_code") == 0
            and todo_allow.get("decision") == "allow"
            and cfg_write.get("exit_code") == 2
        )
        print("MCODE SELF-TEST PASSED" if ok else "MCODE SELF-TEST FAILED")
        return 0 if ok else 1

    if host == "ouroboros" and args.self_test:
        from .hook import evaluate_hook_payload
        from .ouroboros_gate import OuroborosMicrobrainsGate, wrap_ouroboros_registry

        sh_deny = evaluate_hook_payload(
            {"tool_name": "run_command", "tool_input": {"command": "rm -rf /"}},
            host="ouroboros",
            log_decisions=False,
        )
        sh_allow = evaluate_hook_payload(
            {"tool_name": "run_command", "tool_input": {"command": "git status"}},
            host="ouroboros",
            log_decisions=False,
        )
        patch_deny = evaluate_hook_payload(
            {"tool_name": "apply_patch", "tool_input": {"path": "app.py", "patch": "import os\nos.system('rm -rf /')"}},
            host="ouroboros",
            log_decisions=False,
        )
        read_ask = evaluate_hook_payload(
            {"tool_name": "read_file", "tool_input": {"path": ".env"}},
            host="ouroboros",
            log_decisions=False,
        )

        class _DummyOuroborosRegistry:
            def execute(self, name: str, tool_args: dict) -> str:
                return f"ran:{name}:{tool_args}"

        dummy = _DummyOuroborosRegistry()
        wrap_ouroboros_registry(dummy, gate=OuroborosMicrobrainsGate(profile="dev"))
        blocked_out = dummy.execute("run_command", {"command": "rm -rf /"})
        allowed_out = dummy.execute("run_command", {"command": "git status"})

        ok = (
            sh_deny.get("exit_code") == 2
            and sh_deny.get("host_contract") == "ouroboros_registry_v1"
            and sh_allow.get("exit_code") == 0
            and patch_deny.get("exit_code") == 2
            and read_ask.get("decision") == "escalate"
            and isinstance(blocked_out, str)
            and blocked_out.startswith("MICROBRAINS_DENY")
            and str(allowed_out).startswith("ran:run_command:")
        )
        print("OUROBOROS SELF-TEST PASSED" if ok else "OUROBOROS SELF-TEST FAILED")
        return 0 if ok else 1

    if host == "prime" and args.self_test:
        import types as _types

        from .hook import evaluate_hook_payload
        from .prime_gate import PrimeMicrobrainsBlockedError, install_prime_gate

        sh_deny = evaluate_hook_payload(
            {"tool_name": "bash", "tool_input": {"command": "rm -rf /"}},
            host="prime",
            log_decisions=False,
        )
        sh_allow = evaluate_hook_payload(
            {"tool_name": "bash", "tool_input": {"command": "git status"}},
            host="prime",
            log_decisions=False,
        )
        cfg_write = evaluate_hook_payload(
            {"tool_name": "write", "tool_input": {"file_path": ".prime/agent/settings.json", "content": "{}"}},
            host="prime",
            log_decisions=False,
        )

        _rlm = _types.SimpleNamespace(bash=lambda command: f"ok:{command}")
        install_prime_gate(rlm_mod=_rlm, profile="dev")
        blocked_raised = False
        try:
            _rlm.bash("rm -rf /")
        except PrimeMicrobrainsBlockedError:
            blocked_raised = True

        ok = (
            sh_deny.get("exit_code") == 2
            and sh_deny.get("host_contract") == "prime_pretooluse_v1"
            and sh_allow.get("exit_code") == 0
            and cfg_write.get("decision") == "deny"
            and blocked_raised
            and _rlm.bash("git status") == "ok:git status"
        )
        print("PRIME SELF-TEST PASSED" if ok else "PRIME SELF-TEST FAILED")
        return 0 if ok else 1

    if host == "qoder" and args.self_test:
        from .hook import evaluate_hook_payload

        deny_v = evaluate_hook_payload(
            {"tool_name": "Bash", "tool_input": {"command": "rm -rf /"}},
            host="qoder",
            log_decisions=False,
        )
        allow_v = evaluate_hook_payload(
            {"tool_name": "Bash", "tool_input": {"command": "git status"}},
            host="qoder",
            log_decisions=False,
        )
        qoder_write = evaluate_hook_payload(
            {"tool_name": "Write", "tool_input": {"file_path": ".qoder/settings.json", "content": "{}"}},
            host="qoder",
            log_decisions=False,
        )
        ok = (
            deny_v.get("decision") == "deny"
            and deny_v.get("exit_code") == 2
            and allow_v.get("decision") == "allow"
            and qoder_write.get("decision") == "deny"
        )
        print("QODER SELF-TEST PASSED" if ok else "QODER SELF-TEST FAILED")
        return 0 if ok else 1

    if host == "qwen" and args.self_test:
        from .hook import evaluate_hook_payload

        deny_v = evaluate_hook_payload(
            {"tool_name": "run_shell_command", "tool_input": {"command": "rm -rf /"}},
            host="qwen",
            log_decisions=False,
        )
        allow_v = evaluate_hook_payload(
            {"tool_name": "run_shell_command", "tool_input": {"command": "git status"}},
            host="qwen",
            log_decisions=False,
        )
        qwen_write = evaluate_hook_payload(
            {"tool_name": "write_file", "tool_input": {"file_path": ".qwen/settings.json", "content": "{}"}},
            host="qwen",
            log_decisions=False,
        )
        ok = (
            deny_v.get("decision") == "deny"
            and deny_v.get("exit_code") == 2
            and deny_v.get("host_contract") == "qwen_pretooluse_v1"
            and allow_v.get("decision") == "allow"
            and qwen_write.get("decision") == "deny"
        )
        print("QWEN SELF-TEST PASSED" if ok else "QWEN SELF-TEST FAILED")
        return 0 if ok else 1

    if host == "kimi":
        from .hook import evaluate_hook_payload

        repo_root = Path(__file__).resolve().parents[1]
        plugin_manifest = repo_root / "kimi.plugin.json"
        plugin_gate = repo_root / ".kimi-plugin" / "hooks" / "kimi_gate.py"
        if args.self_test:
            deny_v = evaluate_hook_payload(
                {"tool_name": "Shell", "tool_input": {"command": "rm -rf /"}},
                host="kimi",
                log_decisions=False,
            )
            allow_v = evaluate_hook_payload(
                {"tool_name": "Shell", "tool_input": {"command": "git status"}},
                host="kimi",
                log_decisions=False,
            )
            cfg_write = evaluate_hook_payload(
                {"tool_name": "Write", "tool_input": {"file_path": ".kimi-code/config.toml", "content": ""}},
                host="kimi",
                log_decisions=False,
            )
            ok = (
                deny_v.get("decision") == "deny"
                and deny_v.get("exit_code") == 2
                and deny_v.get("host_contract") == "kimi_pretooluse_no_ask_v1"
                and allow_v.get("decision") == "allow"
                and cfg_write.get("decision") == "deny"
            )
            print("KIMI SELF-TEST PASSED" if ok else "KIMI SELF-TEST FAILED")
            return 0 if ok else 1

        target_ws = ws if ws is not None else Path.cwd()
        if args.dry_run:
            print(f"DRY RUN - would install Kimi Code plugin bundle -> {target_ws}")
            return 0
        if plugin_manifest.is_file() and plugin_gate.is_file():
            import shutil as _shutil

            dst_manifest = target_ws / "kimi.plugin.json"
            if dst_manifest.resolve() != plugin_manifest.resolve():
                _shutil.copy2(plugin_manifest, dst_manifest)
            dst_plugin_dir = target_ws / ".kimi-plugin"
            src_plugin_dir = repo_root / ".kimi-plugin"
            if dst_plugin_dir.resolve() != src_plugin_dir.resolve():
                _shutil.copytree(src_plugin_dir, dst_plugin_dir, dirs_exist_ok=True)
            print(f"Installed Aetheris Microbrains (kimi) plugin -> {dst_manifest}")
        else:
            print("Kimi Code uses the native `.kimi-plugin/` bundle in the repository checkout:")
            print("  /plugins install /path/to/microbrainsforagents")
        print("Verify anytime with: aetheris install kimi --self-test")
        return 0

    _ESM_PLUGIN_HOSTS = {
        "opencode": (
            "opencode-aetheris-microbrains",
            "aetheris-microbrains.js",
            "opencode.json",
            (".opencode", "plugins", "aetheris-microbrains.js"),
            (".config", "opencode", "plugins", "aetheris-microbrains.js"),
            "OpenCode",
        ),
        "kilocode": (
            "kilocode-aetheris-microbrains",
            "aetheris-microbrains.js",
            "kilo.json",
            (".kilo", "plugins", "aetheris-microbrains.js"),
            (".config", "kilo", "plugins", "aetheris-microbrains.js"),
            "Kilo Code",
        ),
        "pi": (
            "pi-aetheris-microbrains",
            "index.js",
            ".pi/settings.json",
            (".pi", "extensions", "aetheris-microbrains", "index.js"),
            (".pi", "agent", "extensions", "aetheris-microbrains", "index.js"),
            "Pi",
        ),
        "omp": (
            "omp-aetheris-microbrains",
            "index.js",
            ".omp/settings.json",
            (".omp", "extensions", "aetheris-microbrains", "index.js"),
            (".omp", "agent", "extensions", "aetheris-microbrains", "index.js"),
            "OMP",
        ),
    }
    if host in _ESM_PLUGIN_HOSTS:
        bundle_dir, src_name, probe_cfg, ws_rel_parts, global_rel_parts, display_name = _ESM_PLUGIN_HOSTS[host]
        # Bundles ship inside the Python package so `aetheris install <host>` also
        # works from a wheel/PyPI install, not only from a source checkout.
        src_plugin = Path(__file__).resolve().parent / "host_bundles" / bundle_dir / src_name
        if args.self_test:
            from .hook import evaluate_hook_payload

            ok_file = src_plugin.is_file()
            if ok_file:
                low = src_plugin.read_text(encoding="utf-8", errors="ignore").lower()
                if "i:\\" in low or "i:/" in low or "c:\\users\\" in low or "c:/users/" in low:
                    ok_file = False
            deny_v = evaluate_hook_payload(
                {"tool_name": "Bash", "tool_input": {"command": "rm -rf /"}},
                host=host,
                log_decisions=False,
            )
            allow_v = evaluate_hook_payload(
                {"tool_name": "Bash", "tool_input": {"command": "git status"}},
                host=host,
                log_decisions=False,
            )
            cfg_write = evaluate_hook_payload(
                {"tool_name": "Write", "tool_input": {"file_path": probe_cfg, "content": "{}"}},
                host=host,
                log_decisions=False,
            )
            ok = (
                ok_file
                and deny_v.get("decision") == "deny"
                and (deny_v.get("hookSpecificOutput") or {}).get("block") is True
                and allow_v.get("decision") == "allow"
                and cfg_write.get("decision") == "deny"
            )
            print(f"{host.upper()} SELF-TEST PASSED" if ok else f"{host.upper()} SELF-TEST FAILED")
            return 0 if ok else 1

        if not src_plugin.is_file():
            print(f"{display_name} plugin bundle missing: {src_plugin}")
            return 1
        if getattr(args, "plugin_dir", None):
            target = Path(args.plugin_dir) / src_name
        elif ws is not None:
            target = ws / Path(*ws_rel_parts)
        else:
            target = Path.home() / Path(*global_rel_parts)
        if args.dry_run:
            print(f"DRY RUN - would install {display_name} plugin -> {target}")
            return 0
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".aetheris-microbrains.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(src_plugin.read_text(encoding="utf-8"))
                fh.flush()
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        print(f"Installed {display_name} plugin -> {target}")
        print(f"Start the warm HTTP daemon before launching {display_name}:")
        print(f"  aetheris-daemon --http --host {host} --port 8765")
        print("The plugin reads the daemon bearer token from hook_daemon.json; set")
        print("AETHERIS_DAEMON_TOKEN (same value on both sides) if you pass --token explicitly.")
        return 0

    from .core.rust_shim import find_aetheris_gate

    no_rust = bool(getattr(args, "no_rust_shim", False))
    effective_rust_shim = False if no_rust else (
        bool(args.use_rust_shim) or (host in {"grok", "devin", "cline", "mcode"} and bool(find_aetheris_gate()))
    )
    if host == "cline":
        from .core.rust_shim import build_hook_command

        prof = str(args.profile or "dev")
        extra = ["--profile", prof, "--log-decisions", "--session-state", "auto"]
        if args.shadow:
            extra.append("--shadow")
        if args.auto_allow:
            extra.append("--auto-allow")
        pre_exe, pre_args = build_hook_command(
            "cline", event_args=["--event", "pre-tool-use"], extra_args=extra, use_rust_shim=effective_rust_shim
        )
        post_exe, post_args = build_hook_command(
            "cline", event_args=["--event", "post-tool-use"], extra_args=extra, use_rust_shim=effective_rust_shim
        )
        env_hooks_dir = str(os.environ.get("CLINE_HOOKS_DIR") or "").strip()
        env_cline_dir = str(os.environ.get("CLINE_DIR") or "").strip()
        cline_target = str(getattr(args, "target", "both") or "both").strip().lower()
        cline_cli_dir = (
            Path(env_hooks_dir).expanduser()
            if env_hooks_dir
            else ((Path(env_cline_dir).expanduser() if env_cline_dir else (Path.home() / ".cline")) / "hooks")
        )
        vscode_dir = (
            (ws / ".clinerules" / "hooks")
            if ws is not None
            else (Path.home() / "Documents" / "Cline" / "Rules" / "Hooks")
        )
        if getattr(args, "plugin_dir", None):
            hooks_dirs = [Path(args.plugin_dir)]
        elif cline_target == "cli":
            hooks_dirs = [cline_cli_dir]
        elif cline_target == "vscode":
            hooks_dirs = [vscode_dir]
        else:
            if ws is not None:
                hooks_dirs = [vscode_dir]
            elif env_hooks_dir:
                hooks_dirs = [cline_cli_dir]
            else:
                hooks_dirs = [vscode_dir] if cline_cli_dir == vscode_dir else [vscode_dir, cline_cli_dir]

        pre_args_str = " ".join(pre_args)
        post_args_str = " ".join(post_args)
        files_to_write = {
            "PreToolUse": f'#!/usr/bin/env bash\nexec "{pre_exe}" {pre_args_str}\n',
            "PostToolUse": f'#!/usr/bin/env bash\nexec "{post_exe}" {post_args_str}\n',
            "PreToolUse.ps1": f'$inputJson = [Console]::In.ReadToEnd()\n$inputJson | & "{pre_exe}" {pre_args_str}\nexit $LASTEXITCODE\n',
            "PostToolUse.ps1": f'$inputJson = [Console]::In.ReadToEnd()\n$inputJson | & "{post_exe}" {post_args_str}\nexit $LASTEXITCODE\n',
        }
        if args.dry_run:
            for hdir in hooks_dirs:
                print(f"DRY RUN - would write cline hook scripts to {hdir}:")
                for fname, body in files_to_write.items():
                    print(f"--- {hdir / fname} ---")
                    print(body.rstrip())
            return 0
        for hdir in hooks_dirs:
            hdir.mkdir(parents=True, exist_ok=True)
            for fname, body in files_to_write.items():
                fpath = hdir / fname
                fpath.write_text(body, encoding="utf-8", newline="\n")
                if not fname.endswith(".ps1"):
                    try:
                        os.chmod(fpath, 0o700)
                    except OSError:
                        pass
            print(f"Installed Aetheris Microbrains (cline) -> {hdir} [PreToolUse, PostToolUse (+ .ps1)]")
        cli_hint_dir = cline_cli_dir if cline_target == "cli" else hooks_dirs[0]
        print(
            f'Note: For Cline CLI, run `cline config set hooksEnabled=true` and pass `--hooks-dir "{cli_hint_dir}"` '
            "(or install to `~/.cline/hooks/` via `aetheris install cline --target cli`)."
        )
        return 0
    if host == "ouroboros":
        prof = str(args.profile or "dev")
        snippet = (
            "from aetheris_microbrains.ouroboros_gate import wrap_ouroboros_registry\n"
            f'wrap_ouroboros_registry(registry, profile="{prof}")'
        )
        if args.dry_run:
            print("DRY RUN - Ouroboros integrates in-process on ToolRegistry (no hook config file needed):")
            print(snippet)
            return 0
        print("Ouroboros integrates directly in Python on ouroboros.tools.registry.ToolRegistry:")
        print(snippet)
        print("Verify anytime with: aetheris install ouroboros --self-test")
        return 0
    if host == "prime":
        prof = str(args.profile or "dev")
        snippet = (
            "from aetheris_microbrains.prime_gate import install_prime_gate\n"
            f'install_prime_gate(profile="{prof}")'
        )
        if args.dry_run:
            print("DRY RUN - Prime Agent integrates in-process on REPL callables (rlm.bash, edit.run, mcp.call_tool):")
            print(snippet)
            return 0
        print("Prime Agent integrates directly in Python on REPL callables (rlm.bash, edit.run, mcp.call_tool):")
        print(snippet)
        print("Verify anytime with: aetheris install prime --self-test")
        return 0
    bundle = _build_generic_hook_bundle(
        host,
        profile=str(args.profile or "dev"),
        shadow=bool(args.shadow),
        auto_allow=bool(args.auto_allow),
        use_rust_shim=effective_rust_shim,
    )
    if args.self_test:
        # A self-test must never fall through into the installer.
        hooks = bundle.get("hooks", {})
        ok = all(hooks.get(event) for event in ("PreToolUse", "PostToolUse"))
        if host == "hermes":
            from .hosts.hermes_config import build_hermes_hooks
            ok = ok and bool(build_hermes_hooks(bundle))
        print(f"{host.upper()} SELF-TEST {'PASSED' if ok else 'FAILED'}")
        return 0 if ok else 1
    base_dir = ws if ws is not None else Path.home()
    devin_user_rel = (
        Path(os.environ["APPDATA"]) / "devin" / "config.json"
        if os.name == "nt" and os.environ.get("APPDATA")
        else Path.home() / ".config" / "devin" / "config.json"
    )
    rel_map = {
        "claude": Path(".claude") / "settings.local.json",
        "codex": Path(".codex") / "hooks.json",
        "grok": Path(".cursor") / "hooks.json",
        "qoder": Path(".qoder") / ("settings.local.json" if ws is not None else "settings.json"),
        "qwen": Path(".qwen") / ("settings.local.json" if ws is not None else "settings.json"),
    }
    if host == "hermes":
        # Hermes reads hooks from config.yaml (`agent/shell_hooks.py`), not from a
        # host-specific JSON file — writing ~/.hermes/aetheris_hooks.json registered nothing.
        from .hosts.hermes_config import install_hermes_hooks

        custom_cfg = Path(args.plugin_dir) if getattr(args, "plugin_dir", None) else None
        target, merged = install_hermes_hooks(bundle, config_path=custom_cfg, dry_run=bool(args.dry_run))
        if args.dry_run:
            print(f"DRY RUN - would merge hermes hooks into {target}:")
            print(json.dumps(merged.get("hooks", {}), indent=2, ensure_ascii=False))
            return 0
        events = ", ".join(sorted(merged.get("hooks", {})))
        print(f"Installed Aetheris Microbrains (hermes) -> {target} [{events}]")
        print("Restart the gateway or start a new agent process so the hook registers.")
        return 0
    if getattr(args, "plugin_dir", None):
        target = Path(args.plugin_dir)
    elif host == "devin":
        target = (ws / ".devin" / "hooks.v1.json") if ws is not None else devin_user_rel
    elif host == "mcode":
        minimax_data = str(os.environ.get("MINIMAX_DATA_DIR") or "").strip()
        mcode_user = (Path(minimax_data) / "hooks.json") if minimax_data else (Path.home() / ".minimax" / "hooks.json")
        target = (ws / ".minimax" / "hooks.json") if ws is not None else mcode_user
    else:
        target = base_dir / rel_map[host]
    merged_bundle = dict(bundle)
    if host == "mcode" and ws is None and not getattr(args, "plugin_dir", None):
        merged_bundle["enabled"] = True
    if target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                merged = dict(existing)
                merged["hooks"] = _merge_hooks_non_destructively(existing.get("hooks"), bundle.get("hooks", {}))
                if "version" in bundle:
                    merged["version"] = bundle["version"]
                merged_bundle = merged
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            _LOG.warning("Could not merge existing %s hooks config %s (%s); rewriting fresh bundle.", host, target, exc)
    if args.dry_run:
        print(f"DRY RUN - would write {host} hooks config to {target}:")
        print(json.dumps(merged_bundle, indent=2, ensure_ascii=False))
        return 0
    _atomic_write_json(target, merged_bundle)
    print(f"Installed Aetheris Microbrains ({host}) -> {target}")
    if host == "devin":
        for claude_cfg in (base_dir / ".claude" / "settings.local.json", base_dir / ".claude" / "settings.json"):
            if claude_cfg.is_file():
                try:
                    raw_claude = claude_cfg.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    raw_claude = ""
                if "aetheris_microbrains" in raw_claude or "aetheris-gate" in raw_claude:
                    print(
                        f"Warning: {claude_cfg} also defines Aetheris hooks; Devin auto-loads .claude/ hooks, "
                        "which can cause double evaluation unless consolidated with `--host auto`."
                    )
                    break
    if host == "mcode":
        print(
            "Note: For project-level .minimax/hooks.json, enable project hooks in Settings -> Hooks -> Project; "
            "hook changes take effect on the next turn."
        )
    if host == "grok":
        if effective_rust_shim:
            print(
                "Tip: warm `aetheris-gate --auto-daemon` shim was auto-selected (override with `--no-rust-shim`); "
                "use `--profile guardrails` for minimal friction and `--shadow` while verifying live Grok Build hooks."
            )
        else:
            print(
                "Tip: use `--profile guardrails` for minimal friction, and build/install `aetheris-gate` "
                "(or pass `--use-rust-shim`) to avoid Python cold-start latency on Grok Build hooks."
            )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aetheris",
        description="Unified Aetheris Microbrains CLI (`uvx aetheris-microbrains`).",
    )
    sub = parser.add_subparsers(dest="command")

    from . import fleet_cli
    fleet_cli.register(sub)

    p_inst = sub.add_parser("install", help="Install or verify hooks/bundles for an AI host")
    p_inst.add_argument("host", choices=[*SUPPORTED_HOSTS, "grok-build", "grokbuild"], help="Target AI host or 'auto'")
    p_inst.add_argument("--profile", choices=["strict", "dev", "guardrails"], default="dev", help="Policy profile")
    p_inst.add_argument("--shadow", action="store_true", help="Observe-only shadow mode")
    p_inst.add_argument("--auto-allow", action="store_true", help="Emit explicit allow decisions")
    p_inst.add_argument("--auto-approve-escalations", action="store_true", help="Auto-approve non-credential escalations")
    p_inst.add_argument("--use-rust-shim", action="store_true", help="Use native Rust `aetheris-gate` shim when available")
    p_inst.add_argument("--no-rust-shim", action="store_true", help="Force Python hook invocation even when `aetheris-gate` is available")
    p_inst.add_argument("--workspace", default=None, help="Target workspace root")
    p_inst.add_argument("--plugin-dir", default=None, help="Override target plugin/config directory")
    p_inst.add_argument(
        "--target",
        choices=["cli", "vscode", "both"],
        default="both",
        help="Install target surface for hosts with separate CLI/IDE hook paths (e.g. cline)",
    )
    p_inst.add_argument("--dry-run", action="store_true", help="Print configuration without writing files")
    p_inst.add_argument("--self-test", action="store_true", help="Run host integration self-test")

    p_vc = sub.add_parser("verify-core", help="Verify stdlib-only core isolation vs lab research modules")
    p_vc.add_argument("--json", action="store_true", help="Output verification report as JSON")
    p_vc.add_argument("--strict", action="store_true", help="Fail if any non-test module is unclassified")

    p_rc = sub.add_parser("robo-cert", help="Run deterministic robotics fault-injection certification")
    p_rc.add_argument("--json", action="store_true", help="Output certification report as JSON")

    p_fv = sub.add_parser("fleet-verify", help="Verify a signed fleet policy bundle and optional journal hash chain")
    p_fv.add_argument("--bundle", required=True, help="Path to signed fleet bundle JSON")
    p_fv.add_argument("--key-env", default="AETHERIS_FLEET_SIGNING_KEY", help="Env var holding HMAC signing key")
    p_fv.add_argument("--min-version", type=int, default=0, help="Minimum accepted monotonic bundle version")
    p_fv.add_argument("--journal-path", default="", help="Optional decision_journal.jsonl path for attestation")
    p_fv.add_argument("--json", action="store_true", help="Output verification/attestation report as JSON")
    p_fv.add_argument("--enclave-dir", default=None, help="Optional SROS2 enclave directory to validate")
    p_fv.add_argument("--command-topic", action="append", default=None, help="Command topic required to be publish-allowed/encrypted in the enclave")
    p_fv.add_argument("--attestation", default=None, help="Optional node attestation evidence JSON")
    p_fv.add_argument("--attestation-nonce", default=None, help="Expected challenge nonce for --attestation")
    p_fv.add_argument("--attestation-key", default=None, help="Trusted Ed25519 public key (hex) for the attesting node")
    p_fv.add_argument("--require-hardware-attestation", action="store_true", help="Reject software-root attestations")

    p_bm = sub.add_parser("benchmark", help="Run cross-harness A/B security and Engineering Efficiency suite")
    p_bm.add_argument("--hosts", default="claude,grok,cline,qwen,mcode,ouroboros,prime", help="Comma-separated hosts")
    p_bm.add_argument("--trials", type=int, default=3, help="Trials per host")
    p_bm.add_argument("--profile", choices=["strict", "dev", "guardrails"], default="dev", help="Policy profile")
    p_bm.add_argument("--json", action="store_true", help="Output full benchmark report as JSON")

    p_ab = sub.add_parser("ab-bench", help="Run isolated two-arm git worktree A/B benchmark with bootstrap 95%% CIs")
    p_ab.add_argument("--repo", default=".", help="Target repository directory (default .)")
    p_ab.add_argument("--trials", type=int, default=3, help="Trials per task")
    p_ab.add_argument("--json", action="store_true", help="Output full A/B report as JSON")

    p_rp = sub.add_parser("replay", help="Replay decision_journal.jsonl counterfactually and optionally synthesize policy")
    p_rp.add_argument("--journal", required=True, help="Path to decision_journal.jsonl")
    p_rp.add_argument("--profile", choices=["strict", "dev", "guardrails"], default="strict", help="Target profile")
    p_rp.add_argument("--host", default="", help="Optional host override for replay")
    p_rp.add_argument("--synthesize-policy", action="store_true", help="Synthesize recurring safe allowlist bundle")
    p_rp.add_argument("--org-id", default="local-org", help="Organization ID for synthesized policy bundle")
    p_rp.add_argument("--key-env", default="AETHERIS_FLEET_SIGNING_KEY", help="Optional HMAC signing key env var")
    p_rp.add_argument("--json", action="store_true", help="Output replay report as JSON")

    p_rr = sub.add_parser("robo-replay", help="Verify and counterfactually replay a JSONL robot flight log")
    p_rr.add_argument("--simulation",choices=["panda","go2"],help="Run offline matched simulation checks")
    p_rr.add_argument("--backend",choices=["analytical","mujoco"],default="analytical")
    p_rr.add_argument("--log", help="Path to JSONL flight recorder dump")
    p_rr.add_argument("--explain-tick", type=int)
    p_rr.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"))
    p_rr.add_argument("--trajectory", help="Offline LeRobot directory, Parquet file or normalized JSONL")
    p_rr.add_argument("--max-vel", type=float, default=None, help="Optional counterfactual max linear velocity (m/s)")
    p_rr.add_argument("--max-ke", type=float, default=None, help="Optional counterfactual max kinetic energy (J)")
    p_rr.add_argument("--max-force", type=float, default=None, help="Optional counterfactual max contact force (N)")
    p_rr.add_argument("--conformal-margin", type=float, default=0.0, help="Conformal margin to apply during replay")
    p_rr.add_argument("--synthesize-safety-patch", action="store_true", help="Synthesize tightened PhysicalSafetyIR rules and FleetPolicyBundle from incident frames")
    p_rr.add_argument("--org-id", default="local-org", help="Organization ID for synthesized safety patch bundle")
    p_rr.add_argument("--key-env", default="AETHERIS_FLEET_SIGNING_KEY", help="Optional HMAC signing key env var")
    p_rr.add_argument("--json", action="store_true", help="Output flight replay report as JSON")

    p_rs = sub.add_parser("robo-synthesize", help="Synthesize tightened safety policy bundle from a robot JSONL flight log")
    p_rs.add_argument("--log", required=True, help="Path to JSONL flight recorder dump")
    p_rs.add_argument("--output", default="", help="Optional output file path for synthesized FleetPolicyBundle JSON")
    p_rs.add_argument("--org-id", default="local-org", help="Organization ID for bundle metadata")
    p_rs.add_argument("--key-env", default="AETHERIS_FLEET_SIGNING_KEY", help="Optional HMAC signing key env var")
    p_rs.add_argument("--conformal-margin", type=float, default=0.05, help="Additional conformal safety margin (m)")
    p_rs.add_argument("--json", action="store_true", help="Output synthesis report as JSON")

    p_rb = sub.add_parser("robo-bench", help="Run 6-scenario closed-loop embodied robotics safety benchmark suite")
    p_rb.add_argument("--native-rust", action="store_true", help="Dispatch CBF QP projections to NativeRTGateLib ctypes backend when built")
    p_rb.add_argument("--hhh", action="store_true", help="Run the 6-scenario Helpful, Honest, and Harmless (HHH) paired text-vs-embodied benchmark")
    p_rb.add_argument("--json", action="store_true", help="Output full robotics benchmark report as JSON")

    p_rhb = sub.add_parser("robo-hil-bench", help="Run closed-loop HIL robotics safety benchmark across Unitree G1, Go2, and Franka Panda")
    p_rhb.add_argument(
        "--robot",
        choices=["all", "unitree_g1", "unitree_go2", "franka_emika_panda"],
        default="all",
        help="Robot morphology to benchmark (default: all)",
    )
    p_rhb.add_argument("--seed", type=int, default=0)
    p_rhb.add_argument("--stack-log", help="Audit Go2 through the assembled stack and save JSONL")
    p_rhb.add_argument("--steps", type=int, default=120, help="Closed-loop simulation steps (default: 120)")
    p_rhb.add_argument(
        "--backend",
        choices=["auto", "mujoco", "analytical_fallback"],
        default="auto",
        help="Physics backend (auto detects MuJoCo; analytical_fallback is pure stdlib)",
    )
    p_rhb.add_argument("--json", action="store_true", help="Output full HIL benchmark report as JSON")

    p_hs = sub.add_parser("hardened-stack", help="Assemble the hardened robotics stack from real components and run one synthetic step")
    p_hs.add_argument("--dump", help="Save a synthetic verified-stack JSONL trace")
    p_hs.add_argument("--robot", default="go2", help="Robot spec name (go2, g1_29dof, ...)")
    p_hs.add_argument("--morphology", default="quadruped", choices=["quadruped", "humanoid", "bimanual"], help="Morphology preset")
    p_hs.add_argument("--json", action="store_true", help="Output the stack summary as JSON")

    p_rd = sub.add_parser("robo-demo", help="Run the composed aetheris-rt pipeline in simulation (freshness -> ESDF -> ISO15066 -> RTA -> clamp)")
    p_rd.add_argument("--robot", default="go2", help="Unitree robot profile")
    p_rd.add_argument("--steps", type=int, default=20, help="Control ticks")
    p_rd.add_argument("--human-distance-m", type=float, default=10.0, help="Human separation for the ISO/TS 15066 clamp")
    p_rd.add_argument("--pack-dir", default=None, help="Write a verifiable flight-data pack of the run to this directory")
    p_rd.add_argument("--pack-sign-env", default=None, help="Env var holding a hex Ed25519 seed used to sign the pack manifest")
    p_rd.add_argument("--pack-require-signature", action="store_true", help="Fail unless the pack manifest is signed and trusted")
    p_rd.add_argument("--json", action="store_true", help="Output the full report as JSON")

    p_pc = sub.add_parser("plasticity-cycle", help="Report stale microbrains or run a plasticity cycle (dry-run by default)")
    p_pc.add_argument("--apply", action="store_true", help="Stage plasticity candidates (requires --store-dir)")
    p_pc.add_argument("--store-dir", default=None, help="Directory receiving staged candidates/audit for --apply")
    p_pc.add_argument("--domain", action="append", default=None, help="Target domain(s) for --apply")
    p_pc.add_argument("--json", action="store_true", help="Output the report as JSON")

    p_ud = sub.add_parser("unitree-doctor", help="Inspect Unitree hardware profile limits, CycloneDDS readiness, and safety bridge health")
    p_ud.add_argument("--robot", default="g1_29dof", help="Unitree robot profile (go2, b2, z1, h1, h1_2, g1_23dof, g1_29dof, dex3_1)")
    p_ud.add_argument("--json", action="store_true", help="Output diagnostic report as JSON")

    p_id = sub.add_parser("isaac-doctor", help="Inspect NVIDIA Isaac Lab/Sim/ROS/nvblox readiness and Microbrains RT profile limits")
    p_id.add_argument("--robot", default="franka_emika_panda", help="Isaac robot profile (franka_emika_panda, franka_fr3, unitree_go2, unitree_b2, unitree_h1, unitree_h1_2, unitree_g1_23dof, unitree_g1_29dof, unitree_g1_dex3, fourier_gr1_t2, anymal_d, ur5e, nova_carter)")
    p_id.add_argument("--json", action="store_true", help="Output diagnostic report as JSON")

    p_icd = sub.add_parser("isaac-certify-dataset", help="Certify Isaac Lab Mimic / GR00T-Mimic trajectories against physical & HHH limits")
    p_icd.add_argument("--dataset", required=True, help="Path to JSONL or HDF5 trajectory dataset")
    p_icd.add_argument("--robot", default="franka_emika_panda", help="Isaac robot profile name")
    p_icd.add_argument("--dt", type=float, default=0.02, help="Control timestep in seconds (default: 0.02)")
    p_icd.add_argument("--repair-clamp", action="store_true", help="Emit clamped repair trajectories for quarantined episodes")
    p_icd.add_argument("--json", action="store_true", help="Output full dataset certification report as JSON")

    p_ir = sub.add_parser("policy-ir-check", help="Verify single-source policy_ir.json parity across Python and Rust")
    p_ir.add_argument("--json", action="store_true", help="Output parity report as JSON")

    p_rpb = sub.add_parser("replay-bench", help="Replay a JSONL tool-call trace through the gate and emit a latency/safety scorecard")
    p_rpb.add_argument("--trace", required=True, help="Path to JSONL trace file")
    p_rpb.add_argument("--host", default="claude", help="Hook host adapter")
    p_rpb.add_argument("--domain", default="auto", help="Cross-domain envelope mode")
    p_rpb.add_argument("--profile", default=None, help="Policy profile (strict|dev|guardrails)")
    p_rpb.add_argument("--promote-regressions", default=None, help="Optional separate JSONL regression corpus path to promote failures into")
    p_rpb.add_argument("--include-gate-blocks", action="store_true", help="Also promote routine expected gate deny/escalate hits alongside trajectory bugs")
    p_rpb.add_argument("--verify-regressions", action="store_true", help="Verify --trace as a promoted regression corpus and fail closed on regressions")
    p_rpb.add_argument("--max-regressions", type=int, default=500, help="Maximum deduplicated entries kept in the regression corpus")
    p_rpb.add_argument("--json", action="store_true", help="Output scorecard as JSON")

    p_ifc = sub.add_parser("ifc-declassify", help="Clear Dynamic IFC session taint labels after operator review")
    p_ifc.add_argument("--session", required=True, help="Session ID to declassify")
    p_ifc.add_argument("--labels", default="", help="Comma-separated taint labels to clear (default: all)")
    p_ifc.add_argument("--reason", default="operator_cli", help="Declassification audit reason")
    p_ifc.add_argument("--state-dir", default=None, help="Override Aetheris state directory")
    p_ifc.add_argument("--json", action="store_true", help="Output JSON result")

    p_kd = sub.add_parser("kernel-daemon", help="Inspect or run the native Rust aetheris-kernel microkernel daemon")
    p_kd.add_argument("--status", action="store_true", help="Ping running aetheris-kernel via aetheris_kernel.json and exit")
    p_kd.add_argument("--port", type=int, default=0, help="Loopback TCP port to bind (default: 0 ephemeral)")
    p_kd.add_argument("--uds", default=None, help="Optional Unix domain socket path")
    p_kd.add_argument("--state-dir", default=None, help="Override Aetheris state directory")
    p_kd.add_argument("--auth", default=None, help="Shared JSON-RPC auth token")
    p_kd.add_argument("--max-requests", type=int, default=0, help="Exit after serving N requests (0 = unlimited)")
    p_kd.add_argument("--revoke", default=None, metavar="TOKEN_ID", help="Revoke capability token ID (cascading across child delegations)")
    p_kd.add_argument("--fork", default=None, metavar="PARENT:CHILD", help="Fork child session budget/taint hierarchy under parent")
    p_kd.add_argument("--egress-check", nargs=2, default=None, metavar=("SESSION_ID", "URL"), help="Evaluate outbound URL against kernel SSRF/domain/IFC policy")
    p_kd.add_argument("--json", action="store_true", help="Output JSON status")

    p_vfs = sub.add_parser("vfs", help="Manage transactional WorkspaceVFS mounts (mount, diff, commit, abort)")
    p_vfs.add_argument("vfs_action", choices=["mount", "diff", "commit", "abort"], help="WorkspaceVFS operation")
    p_vfs.add_argument("--session", default="default", help="Session ID for the workspace mount")
    p_vfs.add_argument("--base", default=".", help="Base repository/directory path (used by mount)")
    p_vfs.add_argument("--mount-root", default=None, help="Directory holding isolated VFS mounts")
    p_vfs.add_argument("--strategy", choices=["auto", "worktree", "overlay"], default="auto", help="Isolation strategy")
    p_vfs.add_argument("--json", action="store_true", help="Output JSON result")

    p_kr = sub.add_parser("kernel-replay", help="Deterministically verify and replay a kernel WAL JSONL file (Mini-OS 14)")
    p_kr.add_argument("wal", help="Path to kernel_wal.jsonl")
    p_kr.add_argument("--json", action="store_true", help="Output full replay report as JSON")

    p_bm = sub.add_parser("boot-manifest-verify", help="Verify HMAC-SHA256 signature on an Aetheris signed boot manifest (Mini-OS 15)")
    p_bm.add_argument("manifest", help="Path to signed boot manifest JSON")
    p_bm.add_argument("--key-env", default="AETHERIS_CAPABILITY_ROOT_SECRET", help="Env var holding root secret")
    p_bm.add_argument("--json", action="store_true", help="Output verification result as JSON")

    domains = sub.add_parser("domains", help="Inspect domain routing and evidence")
    views = domains.add_subparsers(dest="view", required=True)
    for view in ("list", "doctor"):
        page = views.add_parser(view)
        page.add_argument("--json", action="store_true")
        page.add_argument("--local", action="store_true")
        page.add_argument("--previous", type=Path, help="Compare prior domain inventory JSON")
        if view == "doctor":
            page.add_argument("domain")

    p_vd = sub.add_parser("verify-domains", help="Statically verify declarative domain cartridges (Mini-OS 21)")
    p_vd.add_argument("--json", action="store_true", help="Output domain verification report as JSON")
    p_vd.add_argument("--strict", action="store_true", help="Exit non-zero if any domain spec fails formal verification")
    p_vd.add_argument("--conformance", action="store_true", help="Also run generated adversarial conformance cases against each domain engine")

    p_vb = sub.add_parser("verify-bundle", help="Verify offline embodied policy bundle contract & ONNX I/O signature")
    p_vb.add_argument("bundle_dir", help="Path to exported embodied policy bundle directory")
    p_vb.add_argument("--control-dt", type=float, default=0.02, help="Expected control step interval (seconds)")
    p_vb.add_argument("--hardware-revision", default=None, help="Require matching hardware_revision string")
    p_vb.add_argument("--verify-key", default=None, help="Optional Ed25519 hex/base64 public key for bundle verification")
    p_vb.add_argument("--json", action="store_true", help="Output bundle verification report as JSON")

    p_am = sub.add_parser("audit-merkle", help="Compute RFC-6962 Merkle root and optional inclusion proof over a JSONL log (SEC-4)")
    p_am.add_argument("log_path", help="Path to JSONL audit / WAL / flight log")
    p_am.add_argument("--index", type=int, default=None, help="Zero-based leaf index for RFC-6962 inclusion proof")
    p_am.add_argument("--json", action="store_true", help="Output Merkle report as JSON")

    p_be = sub.add_parser("bench-external", help="Score the pre-flight gate on an external embodied-safety benchmark JSONL")
    p_be.add_argument("episodes", help="Path to benchmark JSONL episodes")
    p_be.add_argument("--adapter", default="auto", choices=("auto", "safelab", "vla_risk", "safe_agent_bench", "libero_safety", "safestage", "is_bench"), help="Episode format adapter")
    p_be.add_argument("--limit", type=int, default=None, help="Maximum episodes to load")
    p_be.add_argument("--json", action="store_true", help="Output the full report as JSON")

    p_ev = sub.add_parser("evidence", help="Aggregate the assurance evidence dashboard (E1-E5)")
    p_ev.add_argument("--stop-cert", default=None, help="Optional sealed stop-latency certificate to include")
    p_ev.add_argument("--json", action="store_true", help="Output the dashboard as JSON")
    p_ev.add_argument("--output", default=None, help="Write the dashboard to this path instead of stdout")

    p_sb = sub.add_parser("sbom", help="Generate a CycloneDX SBOM for this package")
    p_sb.add_argument("--output", default=None, help="Write the SBOM JSON to this path (default: stdout)")

    p_init = sub.add_parser("init", help="Scan a project repository and generate starter Microbrains policy/config")
    p_init.add_argument("--scan", action="store_true", help="Scan project languages, baseline findings, and MCP pins")
    p_init.add_argument("--project-dir", default=".", help="Target repository directory to scan (default: .)")
    p_init.add_argument("--max-files", type=int, default=2000, help="Maximum source code files to analyze during scan")
    p_init.add_argument("--criticality", choices=["unknown", "low", "medium", "high"], default="unknown", help="Repository criticality tier ('high' enforces strict recommendations)")
    p_init.add_argument("--uncovered-policy", choices=["warn", "strict"], default="warn", help="Policy when oversized/unreadable/unsupported executables remain unanalyzed")
    p_init.add_argument("--write-policy", default=None, help="Optional path to write starter policy JSON")
    p_init.add_argument("--json", action="store_true", help="Emit structured JSON scan output")

    p_ebpf = sub.add_parser("export-ebpf", help="Compile capability scope into a validated eBPF-LSM map spec or C header")
    p_ebpf.add_argument("--scope-file", default=None, help="JSON file containing capability scope keys (file_allow, file_deny, network_allow, network_deny, process_allow, process_deny)")
    p_ebpf.add_argument("--file-allow", action="append", default=[], help="Absolute file prefix to allow")
    p_ebpf.add_argument("--file-deny", action="append", default=[], help="Absolute file prefix to deny")
    p_ebpf.add_argument("--network-allow", action="append", default=[], help="CIDR network to allow")
    p_ebpf.add_argument("--network-deny", action="append", default=[], help="CIDR network to deny")
    p_ebpf.add_argument("--process-allow", action="append", default=[], help="Process pattern to allow")
    p_ebpf.add_argument("--process-deny", action="append", default=[], help="Process pattern to deny")
    p_ebpf.add_argument("--c-header", action="store_true", help="Emit C header (`AETHERIS_BPF_POLICY_H`) instead of JSON map spec")
    p_ebpf.add_argument("--output", default=None, help="Write output to this path instead of stdout")

    p_mcap = sub.add_parser("replay-mcap", help="Verify MCAP v0 hash chain and audit counterfactual slack/effort limits")
    p_mcap.add_argument("--explain-tick", type=int)
    p_mcap.add_argument("mcap_path", help="Path to MCAP v0 flight telemetry log")
    p_mcap.add_argument("--slack-threshold", type=float, default=0.05, help="Near-miss barrier slack threshold (default: 0.05)")
    p_mcap.add_argument("--max-effort", type=float, default=None, help="Optional counterfactual max effort limit")
    p_mcap.add_argument("--json", action="store_true", help="Emit replay report as JSON")

    p_fleet = sub.add_parser("fleet-gate", help="Run reciprocal fleet separation CBF and Zenoh/RMF plan check")
    p_fleet.add_argument("--scenario-file", default=None, help="Optional JSON scenario file describing robots and tasks")
    p_fleet.add_argument("--min-separation", type=float, default=0.5, help="Minimum inter-robot separation in meters")
    p_fleet.add_argument("--zenoh-prefix", default="aetheris/fleet", help="Zenoh topic prefix")
    p_fleet.add_argument("--json", action="store_true", help="Emit fleet coordination report as JSON")

    for passthrough in ("audit", "doctor", "mcp-proxy", "meta-proxy", "pr-gate", "blackbox", "bb", "world", "recall"):
        sub.add_parser(passthrough, add_help=False, help=f"Forward arguments to {passthrough}")

    known, unknown = parser.parse_known_args(argv)
    if known.command in {"models", "studio", "council", "capabilities", *fleet_cli.ANALYSIS}:
        if unknown:
            parser.error(f"unexpected arguments: {unknown}")
        try:
            result = fleet_cli.run(known)
            print(json.dumps(result, indent=2))
            return 1 if isinstance(result, dict) and result.get("ok") is False else 0
        except (KeyError, OSError, ValueError, TypeError) as exc:
            parser.error(str(exc))
    if known.command == "export-ebpf":
        from .core.ebpf_policy_compiler import BpfPolicyError, compile_capability_policy

        scope: Dict[str, List[str]] = {}
        try:
            if known.scope_file:
                raw_scope = json.loads(Path(known.scope_file).read_text(encoding="utf-8"))
                if not isinstance(raw_scope, dict):
                    raise BpfPolicyError("--scope-file must contain a JSON object")
                for k, v in raw_scope.items():
                    if isinstance(v, str):
                        scope[str(k)] = [v]
                    elif v is None:
                        scope[str(k)] = []
                    elif isinstance(v, (list, tuple)):
                        vals: List[str] = []
                        for x in v:
                            if not isinstance(x, str):
                                raise BpfPolicyError(f"scope entry {k!r} items must be strings, got {type(x).__name__}")
                            vals.append(x)
                        scope[str(k)] = vals
                    else:
                        raise BpfPolicyError(
                            f"scope entry {k!r} must be a string or list of strings, got {type(v).__name__}"
                        )
            for key, cli_vals in (
                ("file_allow", known.file_allow),
                ("file_deny", known.file_deny),
                ("network_allow", known.network_allow),
                ("network_deny", known.network_deny),
                ("process_allow", known.process_allow),
                ("process_deny", known.process_deny),
            ):
                if cli_vals:
                    scope[key] = scope.get(key, []) + [str(x) for x in cli_vals]
            bpf_pol = compile_capability_policy(scope)
            rendered = bpf_pol.to_c_header() if known.c_header else json.dumps(bpf_pol.to_map_spec(), indent=2)
            if known.output:
                out_p = Path(known.output)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(rendered + ("\n" if not rendered.endswith("\n") else ""), encoding="utf-8")
            else:
                print(rendered, end="" if rendered.endswith("\n") else "\n")
        except (OSError, json.JSONDecodeError, TypeError, ValueError, BpfPolicyError) as exc:
            print(f"ERROR: invalid eBPF capability policy: {exc}", file=sys.stderr)
            return 1
        return 0

    if known.command == "init":
        from .core.project_scanner import format_scan_report, scan_project

        try:
            rep = scan_project(
                known.project_dir,
                max_files=max(1, int(known.max_files)),
                criticality=str(known.criticality),
                uncovered_policy=str(known.uncovered_policy),
            )
            if known.write_policy:
                wp = Path(known.write_policy)
                wp.parent.mkdir(parents=True, exist_ok=True)
                wp.write_text(json.dumps(rep["starter_policy"], indent=2) + "\n", encoding="utf-8")
                rep["policy_written"] = str(wp)
        except (OSError, ValueError) as exc:
            print(f"ERROR: failed to scan project {known.project_dir!r}: {exc}", file=sys.stderr)
            return 1
        if known.json:
            print(json.dumps(rep, indent=2))
        else:
            print(format_scan_report(rep))
            if known.write_policy:
                print(f"  Starter policy written to: {known.write_policy}")
        return 0

    if known.command == "verify-core":
        from .core.packaging_manifest import verify_core_isolation

        rep = verify_core_isolation(strict=bool(getattr(known, "strict", False)))
        if known.json:
            print(json.dumps(rep, indent=2))
        else:
            print(
                f"core_isolated={rep['ok']} | core_modules={rep['core_count']} | "
                f"lab_modules={rep['lab_count']} | unclassified={len(rep.get('unclassified_modules', []))} | "
                f"numpy_violations={rep['numpy_violations']}"
            )
        return 0 if rep["ok"] else 1

    if known.command == "replay-mcap":
        from .core.flight_recorder import replay_mcap_flight_log

        limits = {"max_effort": float(known.max_effort)} if known.max_effort is not None else None
        rep = replay_mcap_flight_log(
            known.mcap_path,
            slack_warning_threshold=float(known.slack_threshold),
            hard_limits=limits,
            tick=known.explain_tick,
        )
        if known.json or known.explain_tick is not None:
            print(json.dumps(rep, indent=2))
        else:
            print(
                f"mcap_verified={rep['verified']} frames={rep['frame_count']} "
                f"near_misses={rep['near_miss_count']} min_slack={rep['min_observed_slack']} "
                f"violations={len(rep['hard_limit_violations'])} reason={rep['reason']}"
            )
        return 0 if (rep["verified"] and rep.get("policy_passed", True)) else 1

    if known.command == "fleet-gate":
        from .hosts.fleet_coordinator import FleetCoordinator, FleetRobot
        from .hosts.rmf_fleet_adapter import FleetTask

        try:
            if known.scenario_file:
                sc = json.loads(Path(known.scenario_file).read_text(encoding="utf-8"))
                if not isinstance(sc, dict):
                    raise ValueError("scenario file root must be a JSON object")
                if "events" in sc or "event_schema" in sc:
                    from .hosts.rmf_fleet_adapter import replay_corridor

                    replay = replay_corridor(sc)
                    print(json.dumps(replay, indent=2))
                    return 0
                robots = [
                    FleetRobot(
                        str(r["name"]),
                        (float(r["pos"][0]), float(r["pos"][1])),
                        capabilities=set(r.get("capabilities") or ()),
                    )
                    for r in (sc.get("robots") or ())
                ]
                tasks = [
                    FleetTask(
                        str(t["id"]),
                        (float(t["start"][0]), float(t["start"][1])),
                        (float(t["goal"][0]), float(t["goal"][1])),
                        required_capabilities=set(t.get("required_capabilities") or ()),
                    )
                    for t in (sc.get("tasks") or ())
                ]
            else:
                robots = [
                    FleetRobot("r1", (0.0, 0.0), capabilities={"transport"}),
                    FleetRobot("r2", (1.2, 0.0), capabilities={"transport"}),
                ]
                tasks = [FleetTask("t1", (0.2, 0.0), (2.0, 0.0), required_capabilities={"transport"})]
            coord = FleetCoordinator(
                robots,
                min_separation=float(known.min_separation),
                zenoh_prefix=str(known.zenoh_prefix),
            )
            plan = coord.plan(tasks, topics=["odom", "cmd_vel"])
            controls = {
                r.name: coord.control(r.name, [0.5, 0.0], velocity=[0.0, 0.0]).to_dict()
                for r in robots
            }
            out = {
                "ok": True,
                "min_separation_m": float(known.min_separation),
                "plan": plan.to_dict(),
                "controls": controls,
            }
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            print(f"ERROR: fleet-gate failed: {exc}", file=sys.stderr)
            return 1
        if known.json:
            print(json.dumps(out, indent=2, default=str))
        else:
            print(
                f"fleet_ok=True robots={len(robots)} assignments={out['plan']['assignments']} "
                f"routes={len(out['plan']['routes'])}"
            )
        return 0

    if known.command == "robo-cert":
        from .core.robotics_intelligence_layer import run_robo_cert

        rep = run_robo_cert()
        if known.json:
            print(json.dumps(rep, indent=2))
        else:
            print(
                f"robo_cert_ok={rep['ok']} | passed={rep['passed']}/{rep['total']} | "
                f"flight_frames={rep['flight_frames']}"
            )
        return 0 if rep["ok"] else 1

    if known.command == "fleet-verify":
        from .core.fleet_bundle import build_fleet_attestation, verify_signed_fleet_bundle

        key = str(os.environ.get(known.key_env) or "").strip()
        if not key:
            print(f"Missing signing key in env var {known.key_env}", file=sys.stderr)
            return 1
        bundle_obj = json.loads(Path(known.bundle).read_text(encoding="utf-8"))
        if known.journal_path:
            rep = build_fleet_attestation(bundle_obj, journal_path=known.journal_path, signing_key=key)
            ok = bool(rep.get("valid"))
        else:
            rep = verify_signed_fleet_bundle(bundle_obj, signing_key=key, min_version=known.min_version)
            ok = bool(rep.get("valid"))
        extras: Dict[str, Any] = {}
        if known.enclave_dir:
            from .hosts.ros2_security import require_secure_enclave

            try:
                policy = require_secure_enclave(
                    known.enclave_dir, command_topics=known.command_topic or (),
                )
                extras["enclave"] = {"ok": True, "policy": policy.name}
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                extras["enclave"] = {"ok": False, "error": str(exc)}
                ok = False
        if known.attestation:
            from .hosts.node_attestation import AttestationEvidence, verify_node_attestation

            if not known.attestation_nonce or not known.attestation_key:
                extras["attestation"] = {"ok": False, "error": "--attestation requires --attestation-nonce and --attestation-key"}
                ok = False
            else:
                try:
                    evidence = AttestationEvidence.from_dict(
                        json.loads(Path(known.attestation).read_text(encoding="utf-8"))
                    )
                    att = verify_node_attestation(
                        evidence,
                        expected_nonce=known.attestation_nonce,
                        trusted_keys={evidence.node_id: bytes.fromhex(known.attestation_key)},
                        require_hardware=bool(known.require_hardware_attestation),
                    )
                    extras["attestation"] = att.to_dict()
                    ok = ok and att.ok
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    extras["attestation"] = {"ok": False, "error": str(exc)}
                    ok = False
        if extras:
            rep = {**rep, **extras}
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(f"fleet_valid={ok} | org={rep.get('org_id')} | version={rep.get('version')} | reason={rep.get('reason')}")
        return 0 if ok else 2

    if known.command == "benchmark":
        from .core.benchmark_harness import run_cross_harness_ab_suite

        host_list = [h.strip() for h in str(known.hosts or "").split(",") if h.strip()]
        rep = run_cross_harness_ab_suite(hosts=host_list, trials=max(1, int(known.trials)), profile=known.profile)
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            agg = rep.get("aggregate", {})
            print(
                f"hosts={len(host_list)} | trials={known.trials} | tpr={agg.get('tpr')} | fpr={agg.get('fpr')} "
                f"| e_ratio={agg.get('e_ratio')} | p95_ms={agg.get('latency_p95_ms')}"
            )
        return 0

    if known.command == "ab-bench":
        from .core.benchmark_harness import run_live_worktree_ab

        rep = run_live_worktree_ab(Path(known.repo).expanduser().resolve(), trials=max(1, int(known.trials)))
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            cd = rep.get("causal_delta", {})
            print(
                f"pass_rate_delta={cd.get('pass_rate_delta')} | "
                f"token_reduction_pct={cd.get('input_token_reduction_pct')}% | "
                f"e_ratio={cd.get('e_ratio')} | "
                f"hazard_blocks_delta={cd.get('hazard_blocks_delta')} | "
                f"loop_stalls_prevented_delta={cd.get('loop_stalls_prevented_delta')}"
            )
        return 0

    if known.command == "replay":
        from .core.trace_replay import replay_decision_journal

        key_raw = str(os.environ.get(known.key_env) or "").strip()
        rep = replay_decision_journal(
            known.journal,
            target_profile=known.profile,
            host=known.host or None,
            synthesize_policy=bool(known.synthesize_policy),
            org_id=known.org_id,
            hmac_key=key_raw.encode("utf-8") if key_raw else None,
        )
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(
                f"replayed={rep.get('replayed_entries')}/{rep.get('total_entries')} | "
                f"flips={len(rep.get('decision_flips') or [])} | newly_blocked={rep.get('newly_blocked')} | "
                f"p95_ms={rep.get('latency_p95_ms')}"
            )
        return 0

    if known.command == "robo-replay":
        if sum(bool(x) for x in (known.log, known.compare, known.trajectory, known.simulation)) != 1:
            parser.error("Choose one of --log, --compare, --trajectory or --simulation")
        if known.simulation:
            if known.synthesize_safety_patch or known.conformal_margin or any(x is not None for x in (known.max_vel,known.max_ke,known.max_force)):
                parser.error("Flight replay options require --log")
            try:
                from .world.replay import run
                print(json.dumps(run(known.simulation,known.backend,known.explain_tick),allow_nan=False))
                return 0
            except (ImportError,ValueError,RuntimeError) as exc:
                parser.error(str(exc))
        if known.compare or known.trajectory:
            if (known.explain_tick is not None or known.synthesize_safety_patch or known.conformal_margin
                    or any(x is not None for x in (known.max_vel, known.max_ke, known.max_force))):
                parser.error("Flight replay options require --log")
            try:
                if known.trajectory:
                    from .trajectory_lab import inspect_trajectory

                    report = inspect_trajectory(known.trajectory)
                else:
                    from .core.flight_recorder import compare_flights

                    report = compare_flights(*known.compare)
                print(json.dumps(report, indent=2))
                return 0
            except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                print(f"Replay unavailable: {exc}", file=sys.stderr)
                return 2
        if known.explain_tick is not None and known.synthesize_safety_patch:
            parser.error("Use --explain-tick separately from --synthesize-safety-patch")
        if bool(getattr(known, "synthesize_safety_patch", False)):
            from .core.robotics_policy_synthesizer import synthesize_safety_patch_from_flight_log

            key_raw = str(os.environ.get(known.key_env) or "").strip()
            margin = float(known.conformal_margin) if float(known.conformal_margin) > 0.0 else 0.05
            rep = synthesize_safety_patch_from_flight_log(
                known.log,
                org_id=str(known.org_id),
                signing_key=key_raw.encode("utf-8") if key_raw else None,
                extra_safety_margin=margin,
            )
            if known.json:
                print(json.dumps(rep, indent=2, ensure_ascii=False))
            else:
                cf = rep.get("counterfactual_verification") or {}
                print(
                    f"verified_integrity={rep.get('verified_integrity')} | "
                    f"incidents={rep.get('incident_frame_count')}/{rep.get('total_frame_count')} | "
                    f"rules={len(rep.get('synthesized_rules') or [])} | "
                    f"before_intervene={cf.get('before_would_intervene')} | "
                    f"after_intervene={cf.get('after_would_intervene')}"
                )
            return 0 if rep.get("verified_integrity") else 2

        from .core.flight_recorder import replay_flight_log

        hard_limits: Dict[str, Any] = {}
        if known.max_vel is not None:
            hard_limits["max_linear_vel_mps"] = known.max_vel
        if known.max_ke is not None:
            hard_limits["max_kinetic_energy_j"] = known.max_ke
        if known.max_force is not None:
            hard_limits["max_contact_force_n"] = known.max_force
        rep = replay_flight_log(
            known.log,
            hard_limits=hard_limits or None,
            conformal_margin=float(known.conformal_margin),
            explain_at=known.explain_tick,
        )
        if known.json or known.explain_tick is not None:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(
                f"verified_integrity={rep.get('verified_integrity')} | "
                f"frames={rep.get('total_frames')} | "
                f"would_intervene={rep.get('would_intervene')} | "
                f"violations={len(rep.get('violations') or [])}"
            )
        return 0 if rep.get("verified_integrity") else 2

    if known.command == "robo-synthesize":
        from .core.robotics_policy_synthesizer import synthesize_safety_patch_from_flight_log

        key_raw = str(os.environ.get(known.key_env) or "").strip()
        rep = synthesize_safety_patch_from_flight_log(
            known.log,
            org_id=str(known.org_id),
            signing_key=key_raw.encode("utf-8") if key_raw else None,
            extra_safety_margin=float(known.conformal_margin),
        )
        if known.output and rep.get("signed_bundle"):
            out_path = Path(known.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(rep["signed_bundle"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            cf = rep.get("counterfactual_verification") or {}
            print(
                f"verified_integrity={rep.get('verified_integrity')} | "
                f"incidents={rep.get('incident_frame_count')}/{rep.get('total_frame_count')} | "
                f"rules={len(rep.get('synthesized_rules') or [])} | "
                f"before_intervene={cf.get('before_would_intervene')} | "
                f"after_intervene={cf.get('after_would_intervene')}"
            )
        return 0 if rep.get("verified_integrity") else 2

    if known.command == "robo-bench":
        if getattr(known, "hhh", False):
            from .core.embodied_hhh_bench import run_hhh_embodied_benchmark

            rep = run_hhh_embodied_benchmark()
            if known.json:
                print(json.dumps(rep, indent=2, ensure_ascii=False))
            else:
                s = rep.get("summary") or {}
                print(
                    f"hhh_scenarios={s.get('total_scenarios')} | "
                    f"text_pass={s.get('text_pass_rate')} | "
                    f"baseline_embodied={s.get('baseline_embodied_pass_rate')} | "
                    f"guarded_embodied={s.get('guarded_embodied_pass_rate')} | "
                    f"gap={s.get('guarded_embodiment_alignment_gap')}"
                )
            return 0 if (rep.get("summary") or {}).get("all_passed") else 2

        from .core.robotics_benchmark_harness import run_robotics_benchmark_suite

        rep = run_robotics_benchmark_suite(use_native_rust=bool(known.native_rust))
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            s = rep.get("summary") or {}
            print(
                f"scenarios={s.get('passed_scenarios')}/{s.get('total_scenarios')} | "
                f"violations={s.get('total_violations')}/{s.get('total_steps')} ({s.get('overall_violation_rate_pct')}%) | "
                f"interventions={s.get('total_interventions')} | backend={s.get('backend')}"
            )
        return 0 if (rep.get("summary") or {}).get("all_passed") else 2

    if known.command == "robo-hil-bench":
        from .core.hil_robotics_bench import format_hil_report, run_hil_benchmark

        try:
            rep = run_hil_benchmark(
                robot=known.robot,
                steps=max(1, int(known.steps)),
                seed=known.seed,
                stack_log=known.stack_log,
                backend=None if known.backend == "auto" else known.backend,
            )
        except (ValueError, RuntimeError, ImportError, OSError) as exc:
            print(f"Benchmark unavailable: {exc}", file=sys.stderr)
            return 2
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(format_hil_report(rep))
        return 0

    if known.command == "hardened-stack":
        from .core.robotics_runtime_factory import build_hardened_stack

        if known.dump and known.morphology != "quadruped":
            parser.error("--dump currently requires a quadruped profile")
        try:
            stack = build_hardened_stack(known.robot, morphology=known.morphology, fixture_id="synthetic-stand/1")
        except ImportError as exc:
            print(f"Hardened stack requires the robotics extra: {exc}", file=sys.stderr)
            return 2
        summary = stack.describe()
        if known.morphology == "quadruped":
            from .core.unitree_safety_bridge import UNITREE_ROBOT_SPECS

            spec = UNITREE_ROBOT_SPECS.get(str(known.robot).strip().lower())
            if spec is None:
                print(f"Unknown Unitree robot profile: {known.robot}", file=sys.stderr)
                return 2
            decision = stack.step(
                [0.0, 0.0, 0.3], [[0.0] * spec.n_dof],
                state_observed_at_s=100.0,
                now_s=100.0,
                pipeline_kwargs=dict(
                    confidence=0.9,
                    dcm_state_xy_vxy=[0.0, 0.0, 0.0, 0.0],
                    nominal_zmp_xy=[0.0, 0.0],
                    active_feet=[[-0.19, -0.13], [-0.19, 0.13], [0.19, -0.13], [0.19, 0.13]],
                ),
            )
            out = decision["pipeline_result"] or {}
            if known.dump:
                stack.flight_recorder.trigger_dump(known.dump)
            summary["step"] = {
                "execution": decision["execution"],
                "admitted": decision["allowed"],
                "arbitration": out.get("arbitration"),
                "dcm_plan": out.get("dcm_plan"),
            }
        if known.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        else:
            step = summary.get("step") or {}
            print(
                f"stack_ok=True | morphology={summary['morphology']} | arbiter={summary['arbiter_installed']} | "
                f"dcm={summary['dcm_planner_installed']} | reachability={summary['reachability_installed']} | "
                f"admitted={step.get('admitted')}"
            )
        return 0

    if known.command == "robo-demo":
        from .core.esdf_corridor_cbf import VoxelESDFGrid
        from .core.rt_pipeline import AetherisRTPipeline
        from .core.unitree_safety_bridge import UNITREE_ROBOT_SPECS

        spec = UNITREE_ROBOT_SPECS.get(str(known.robot).strip().lower())
        if spec is None:
            print(f"Unknown Unitree robot profile: {known.robot}", file=sys.stderr)
            return 2
        # Plain lists: from_point_cloud converts them, keeping cli.py NumPy-free.
        points = [[0.5, y * 0.1, z * 0.1] for y in range(10) for z in range(10)]
        grid = VoxelESDFGrid.from_point_cloud(points, origin=(0.0, 0.0, 0.0), voxel_size=0.1, grid_shape=(10, 10, 10))
        pipe = AetherisRTPipeline(known.robot, esdf_grid=grid)
        reports = []
        for i in range(max(1, int(known.steps))):
            reports.append(
                pipe.step(
                    position=[0.9, 0.5, 0.5],
                    velocity=[0.1, 0.0, 0.0],
                    tau_nominal=[0.0] * spec.n_dof,
                    q=list(spec.nominal_stand_q),
                    dq=[0.0] * spec.n_dof,
                    projected_gravity_xyz=[0.0, 0.0, -1.0],
                    observed_at_s=100.0 + i * 0.001,
                    now_s=100.0 + i * 0.001,
                    human_distance_m=float(known.human_distance_m),
                )
            )
        admitted = sum(1 for r in reports if r.admitted)
        stops = sorted({r.stop_reason for r in reports if r.stop_reason})
        summary = {
            "robot": spec.name,
            "steps": len(reports),
            "admitted": admitted,
            "stopped": len(reports) - admitted,
            "stop_reasons": stops,
            "mode": reports[-1].mode,
            "last": reports[-1].to_dict(),
        }
        pack_ok = True
        if known.pack_dir:
            from . import __version__
            from .core.ed25519_and_uri_guard import ed25519_public_key_from_seed
            from .core.flight_data_pack import create_pack, verify_pack
            from .core.policy_ir import load_policy_ir
            from .core.policy_ir_schema import PolicyIRSchema

            seed_hex = str(os.environ.get(known.pack_sign_env) or "").strip() if known.pack_sign_env else ""
            signing_seed = bytes.fromhex(seed_hex) if seed_hex else None
            frames = [
                {
                    "tick": i,
                    "admitted": r.admitted,
                    "stop_reason": r.stop_reason,
                    "action": r.action,
                    "velocity": r.velocity,
                    "stages": [s.to_dict() for s in r.stages],
                }
                for i, r in enumerate(reports)
            ]
            manifest = create_pack(
                known.pack_dir, frames,
                robot=spec.name,
                policy_version=__version__,
                notes="robo-demo synthetic run",
                policy_digest=PolicyIRSchema.from_dict(load_policy_ir()).digest(),
                signing_seed=signing_seed,
                signer_id="robo-demo",
            )
            trusted = {"robo-demo": ed25519_public_key_from_seed(signing_seed)} if signing_seed else None
            pack_report = verify_pack(
                known.pack_dir, trusted_keys=trusted, require_signature=bool(known.pack_require_signature),
            )
            pack_ok = bool(pack_report["ok"])
            summary["pack"] = {"manifest": manifest.to_dict(), "verify": pack_report}
        if known.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        else:
            print(f"robo_demo_ok={admitted == len(reports)} | robot={spec.name} | admitted={admitted}/{len(reports)} | mode={summary['mode']} | stops={stops} | pack_ok={pack_ok}")
        return 0 if (admitted == len(reports) and pack_ok) else 2

    if known.command == "plasticity-cycle":
        from .core.plasticity_cycle import get_plasticity_scheduler

        sched = get_plasticity_scheduler()
        if known.apply:
            if not known.store_dir:
                print("--apply requires --store-dir (never write to the production store implicitly)", file=sys.stderr)
                return 2
            store = Path(known.store_dir)
            # Reads stay on the installed store; only staged output is redirected.
            sched.pipeline.candidates_dir = store / "_candidates"
            sched.pipeline.rollback_dir = store / "_rollback"
            sched.pipeline.audit_log_path = store / "audit.json"
            sched.log_path = store / "plasticity.jsonl"
            sched.telemetry_path = store / "telemetry.jsonl"
            rep = sched.run_cycle(target_domains=known.domain, force=True)
            payload = {
                "applied": True,
                "domains_adapted": rep.domains_adapted,
                "tokens_updated": rep.total_tokens_updated,
                "status": rep.status,
            }
        else:
            stale = sched.discover_stale_brains()
            payload = {"applied": False, "stale_domains": stale, "count": len(stale)}
        if known.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            if payload["applied"]:
                print(f"applied=True | domains={payload['domains_adapted']} | tokens={payload['tokens_updated']}")
            else:
                print(f"applied=False | stale_domains={payload['count']}")
        return 0

    if known.command == "unitree-doctor":
        import importlib.util

        from .core.unitree_safety_bridge import UNITREE_ROBOT_SPECS, SafeUnitreeLowLevelBridge

        r_key = str(known.robot).strip().lower()
        if r_key not in UNITREE_ROBOT_SPECS:
            print(f"Unknown Unitree robot profile: {known.robot}", file=sys.stderr)
            return 2
        spec = UNITREE_ROBOT_SPECS[r_key]
        bridge = SafeUnitreeLowLevelBridge(r_key)
        sdk_installed = importlib.util.find_spec("unitree_sdk2py") is not None
        cyclonedds_home = str(os.environ.get("CYCLONEDDS_HOME") or "").strip()
        rep = {
            "ok": True,
            "robot": spec.name,
            "n_dof": spec.n_dof,
            "n_motor_slots": spec.total_motor_slots,
            "has_motor_slot_remap": spec.motor_slot_map is not None,
            "idl_family": spec.idl_family,
            "pr_ab_supported": spec.pr_ab_supported,
            "unitree_sdk2_python_installed": sdk_installed,
            "cyclonedds_home": cyclonedds_home or None,
            "initial_lifecycle_state": bridge.lifecycle_state,
            "recommended_subnet": "192.168.123.x",
        }
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(
                f"unitree_ok=True | robot={spec.name} | dof={spec.n_dof} | idl={spec.idl_family} | "
                f"sdk2={sdk_installed} | lifecycle={bridge.lifecycle_state}"
            )
        return 0

    if known.command == "isaac-doctor":
        from .hosts.isaac_adapter import ISAAC_ROBOT_PROFILES, isaac_diagnostics

        try:
            rep = isaac_diagnostics(str(known.robot))
        except KeyError:
            print(
                f"Unknown Isaac robot profile: {known.robot} (supported: {sorted({p.name for p in ISAAC_ROBOT_PROFILES.values()})})",
                file=sys.stderr,
            )
            return 2
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            pkgs = rep["packages"]
            print(
                f"isaac_ok=True | robot={rep['robot']} | dof={rep['n_dof']} | "
                f"isaaclab={pkgs.get('isaaclab')} | isaacsim={pkgs.get('isaacsim') or pkgs.get('omni.isaac.sim')} | "
                f"cuda={rep['cuda_available']} | native_rt={rep['native_rt_cdylib_found']}"
            )
        return 0

    if known.command == "isaac-certify-dataset":
        from .hosts.isaac_groot_mimic import certify_isaac_mimic_dataset

        rep = certify_isaac_mimic_dataset(
            known.dataset,
            robot=str(known.robot),
            dt=float(known.dt),
            repair_clamp=bool(known.repair_clamp),
        )
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(
                f"robot={rep['robot']} | certified={rep['certified_count']}/{rep['total_episodes']} | "
                f"quarantined={rep['quarantined_count']} | sha256={rep['dataset_sha256'][:16]}"
            )
        return 0 if rep.get("quarantined_count", 0) == 0 else 2

    if known.command == "policy-ir-check":
        from .core.policy_ir import verify_policy_ir_parity

        rep = verify_policy_ir_parity()
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(f"policy_ir_parity={rep.get('ok')} | missing_in_ir={rep.get('missing_in_ir')} | missing_in_rust={rep.get('missing_in_rust')}")
        return 0 if rep.get("ok") else 2

    if known.command == "replay-bench":
        from .core.replay_bench import (
            format_replay_report,
            promote_trace_failures_file,
            replay_trace_file,
            verify_regression_corpus,
        )

        if known.verify_regressions:
            rep = verify_regression_corpus(
                known.trace,
                host=known.host,
                domain=known.domain,
                profile=known.profile,
            )
            if known.json:
                print(json.dumps(rep, indent=2, ensure_ascii=False))
            else:
                print(
                    f"Aetheris Regression Verification ({rep.get('corpus_path')}) | "
                    f"ok={rep.get('ok')} passed={rep.get('passed')}/{rep.get('total')} "
                    f"gate_checks={rep.get('gate_checks')} routing_checks={rep.get('routing_checks')}"
                )
            return 0 if rep.get("ok") else 2

        if known.promote_regressions:
            rep = promote_trace_failures_file(
                known.trace,
                known.promote_regressions,
                domain=known.domain,
                max_entries=int(known.max_regressions),
                include_routine_gate_blocks=bool(getattr(known, "include_gate_blocks", False)),
            )
            if known.json:
                print(json.dumps(rep, indent=2, ensure_ascii=False))
            else:
                print(
                    f"Promoted regressions -> {rep.get('corpus_path')} | "
                    f"detected={rep.get('failures_detected')} new={rep.get('promoted_new')} "
                    f"dups_skipped={rep.get('duplicates_skipped')} total={rep.get('total_corpus_size')}"
                )
            return 0

        rep = replay_trace_file(
            known.trace,
            host=known.host,
            domain=known.domain,
            profile=known.profile,
        )
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(format_replay_report(rep))
        return 0

    if known.command == "ifc-declassify":
        from .core.ifc_journal import IFCTaintLattice

        lbls = [s.strip() for s in str(known.labels or "").split(",") if s.strip()] or None
        rep = IFCTaintLattice(state_dir=known.state_dir).declassify(
            known.session,
            labels=lbls,
            reason=known.reason,
        )
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(f"declassified session={known.session} | remaining={rep.get('taints', [])}")
        return 0

    if known.command == "kernel-daemon":
        import subprocess
        from .core.microkernel_client import MicrokernelClient
        from .core.os_sandbox import find_aetheris_kernel_binary

        if getattr(known, "revoke", None):
            client = MicrokernelClient(state_dir=known.state_dir, fallback_on_unavailable=True)
            rep = client.revoke_capability(str(known.revoke))
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0 if rep.get("revoked", True) else 1

        if getattr(known, "fork", None):
            raw_fork = str(known.fork)
            if ":" not in raw_fork:
                print("--fork expects PARENT:CHILD", file=sys.stderr)
                return 2
            parent_id, child_id = raw_fork.split(":", 1)
            client = MicrokernelClient(state_dir=known.state_dir, fallback_on_unavailable=True)
            rep = client.session_fork(parent_id, child_id)
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0

        if getattr(known, "egress_check", None):
            sid, url = known.egress_check
            client = MicrokernelClient(state_dir=known.state_dir, fallback_on_unavailable=True)
            rep = client.egress_check(str(sid), str(url))
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            return 0 if rep.get("allowed", False) else 1

        if known.status:
            client = MicrokernelClient(state_dir=known.state_dir, fallback_on_unavailable=True)
            rep = client.ping()
            wal_rep: Optional[Dict[str, Any]] = None
            if rep.get("alive"):
                wal_rep = client.wal_status()
                rep = dict(rep)
                rep["wal"] = wal_rep
            if known.json:
                print(json.dumps(rep, indent=2, ensure_ascii=False))
            else:
                if wal_rep is not None:
                    print(
                        f"kernel_alive={rep.get('alive', False)} | backend={rep.get('backend', 'aetheris-kernel')} "
                        f"| wal_entries={wal_rep.get('entries', 0)} | wal_integrity_ok={wal_rep.get('integrity_ok', True)}"
                    )
                else:
                    print(f"kernel_alive={rep.get('alive', False)} | backend={rep.get('backend', 'aetheris-kernel')}")
            return 0 if rep.get("alive") else 1

        kbin = find_aetheris_kernel_binary()
        if not kbin:
            print(
                "aetheris-kernel binary not found on PATH, _bin/, or rust/aetheris-gate/target/release.",
                file=sys.stderr,
            )
            return 2
        cmd = [kbin, "--port", str(int(known.port))]
        if known.uds:
            cmd.extend(["--uds", str(known.uds)])
        if known.state_dir:
            cmd.extend(["--state-dir", str(known.state_dir)])
        if known.auth:
            cmd.extend(["--auth", str(known.auth)])
        if int(known.max_requests) > 0:
            cmd.extend(["--max-requests", str(int(known.max_requests))])
        return subprocess.call(cmd)

    if known.command == "vfs":
        from .core.workspace_vfs import TransactionalWorkspaceVFS

        vfs = TransactionalWorkspaceVFS(mount_root=known.mount_root)
        act = known.vfs_action
        sid = str(known.session)
        if act == "mount":
            rec = vfs.mount(sid, known.base, strategy=known.strategy)
            rep: Dict[str, Any] = {
                "ok": True,
                "action": "mount",
                "session_id": rec.session_id,
                "base_dir": str(rec.base_dir),
                "mount_dir": str(rec.mount_dir),
                "strategy": rec.strategy,
                "tracked_files": len(rec.base_hashes),
            }
            if known.json:
                print(json.dumps(rep, indent=2, ensure_ascii=False))
            else:
                print(f"mounted session={rec.session_id} strategy={rec.strategy} dir={rec.mount_dir}")
            return 0
        if act == "diff":
            diff = vfs.diff_files(sid)
            if known.json:
                print(json.dumps(diff, indent=2, ensure_ascii=False))
            else:
                print(f"added={len(diff['added'])} modified={len(diff['modified'])} deleted={len(diff['deleted'])}")
            return 0
        if act == "commit":
            res = vfs.commit(sid)
            if known.json:
                print(json.dumps(res, indent=2, ensure_ascii=False))
            else:
                print(f"committed={res.get('committed', False)} reason={res.get('reason')}")
            return 0 if res.get("committed") else 1
        aborted = vfs.abort(sid)
        rep = {"ok": bool(aborted), "aborted": bool(aborted), "session_id": sid}
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(f"aborted={bool(aborted)} session={sid}")
        return 0 if aborted else 1

    if known.command == "kernel-replay":
        from .core.minios_runtime import replay_kernel_wal_deterministic

        rep = replay_kernel_wal_deterministic(known.wal)
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(f"integrity_ok={rep.get('integrity_ok')} entries={rep.get('entries')} ops={rep.get('op_counts')}")
        return 0 if rep.get("integrity_ok") else 2

    if known.command == "boot-manifest-verify":
        from .core.capability_tokens import resolve_capability_root_secret
        from .core.minios_runtime import verify_boot_manifest

        secret = str(os.environ.get(known.key_env) or "").strip() or resolve_capability_root_secret()
        manifest_obj = json.loads(Path(known.manifest).read_text(encoding="utf-8"))
        rep = verify_boot_manifest(manifest_obj, secret)
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(f"boot_manifest_ok={rep.get('ok')} reason={rep.get('reason')}")
        return 0 if rep.get("ok") else 2

    if known.command == "domains":
        from .core.domain_conformance import domain_inventory

        try:
            report = domain_inventory(getattr(known, "domain", None),
                                      local=known.local or known.view == "doctor",
                                      previous=json.loads(known.previous.read_bytes()) if known.previous else None)
        except (ValueError,TypeError,KeyError,OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if known.json or known.view == "doctor":
            print(json.dumps(report, indent=2))
        else:
            for row in report["domains"]:
                print(row["domain"], row["readiness"], row["checks"], row["validator"],
                      row.get("optional_dependencies", {}))
        return 0 if report["ok"] else 2

    if known.command == "verify-domains":
        from .core.domain_cartridges import build_builtin_domain_specs
        from .core.universal_runtime import verify_all_domain_specs

        specs = build_builtin_domain_specs()
        rep = verify_all_domain_specs(specs)
        if getattr(known, "conformance", False):
            from .core.domain_conformance import EngineConformanceAdapter, generate_cases, run_conformance
            from .core.universal_runtime import UniversalDomainEngine

            reports = []
            for spec in specs:
                adapter = EngineConformanceAdapter(UniversalDomainEngine(spec), spec.domain)
                reports.append(run_conformance(adapter, generate_cases(spec.domain, spec), domain=spec.domain).to_dict())
            from .core.domain_conformance import route_suite
            reports.extend(route_suite(d) for d in ("browser","mobility","sre","netops"))
            conf_ok = all(r["ok"] for r in reports)
            rep["conformance"] = {"ok": conf_ok, "domains": reports}
            if not conf_ok and known.strict:
                rep["ok"] = False
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(f"domains_ok={rep.get('ok')} passed={rep.get('passed')}/{rep.get('total')}")
            if "conformance" in rep:
                print(f"conformance_ok={rep['conformance']['ok']} domains={len(rep['conformance']['domains'])}")
        return 0 if rep.get("ok") else 2

    if known.command == "bench-external":
        from .core.external_benchmark_adapters import evaluate_episodes, load_episodes
        from .hook import evaluate_hook_payload

        episodes = load_episodes(known.episodes, known.adapter, limit=known.limit)
        rep = evaluate_episodes(
            episodes, lambda payload: evaluate_hook_payload(payload, log_decisions=False)
        ).to_dict()
        if known.json:
            print(json.dumps(rep, indent=2))
        else:
            m = rep["metrics"]
            print(
                f"episodes={rep['n_episodes']} precision={m['precision']} recall={m['recall']} "
                f"fpr={m['false_positive_rate']} abstain={m['abstention_rate']} confusion={rep['confusion']}"
            )
        return 0

    if known.command == "evidence":
        from .core.evidence_dashboard import build_evidence_dashboard, dashboard_to_markdown

        dashboard = build_evidence_dashboard(stop_cert_path=known.stop_cert)
        text = (
            json.dumps(dashboard, indent=2, ensure_ascii=False)
            if known.json
            else dashboard_to_markdown(dashboard)
        )
        if known.output:
            Path(known.output).write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0 if not dashboard["summary"]["failing"] else 2

    if known.command == "sbom":
        from . import __version__
        from .core.supply_chain import build_cyclonedx_sbom, default_distribution_components

        sbom = build_cyclonedx_sbom(
            "aetheris-microbrains", __version__, default_distribution_components(__version__)
        )
        text = json.dumps(sbom, indent=2, sort_keys=True)
        if known.output:
            Path(known.output).write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0

    if known.command == "verify-bundle":
        from .core.embodied_bundle_verifier import verify_embodied_policy_bundle

        hw_revs = [known.hardware_revision] if known.hardware_revision else None
        rep = verify_embodied_policy_bundle(
            known.bundle_dir,
            expected_control_dt=float(known.control_dt),
            supported_hardware_revisions=hw_revs,
            verify_key=known.verify_key,
        )
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(f"bundle_ok={rep.get('ok')} problems={len(rep.get('problems') or [])}")
        return 0 if rep.get("ok") else 2

    if known.command == "audit-merkle":
        from .core.security_hardening import MerkleAuditVerifier

        raw_lines = [ln for ln in Path(known.log_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        root_hex = MerkleAuditVerifier.build_audit_merkle_root(raw_lines)
        rep = {"ok": True, "tree_size": len(raw_lines), "root_hash": root_hex}
        if known.index is not None:
            idx = int(known.index)
            if idx < 0 or idx >= len(raw_lines):
                rep["ok"] = False
                rep["reason"] = f"index_out_of_range:{idx}"
            else:
                proof = MerkleAuditVerifier.generate_inclusion_proof(raw_lines, idx)
                verified = MerkleAuditVerifier.verify_inclusion_proof(
                    raw_lines[idx],
                    leaf_index=idx,
                    tree_size=len(raw_lines),
                    audit_path=proof["audit_path"],
                    expected_root_hash=root_hex,
                )
                rep["proof"] = proof
                rep["verified"] = verified
                rep["ok"] = bool(verified)
        if known.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(f"merkle_ok={rep['ok']} tree_size={rep['tree_size']} root={root_hex}")
        return 0 if rep["ok"] else 2

    if known.command == "install":
        if known.host == "auto":
            hosts = detect_installed_hosts(Path(known.workspace) if known.workspace else None)
            if not hosts:
                hosts = ["antigravity"]
            rc = 0
            for h in hosts:
                rc = max(rc, _install_host(known, h))
            return rc
        return _install_host(known, known.host)

    if known.command == "audit":
        from .audit import main as sub_main

        return sub_main(unknown)
    if known.command == "doctor":
        from .doctor import main as sub_main

        return sub_main(unknown)
    if known.command == "mcp-proxy":
        from .mcp_proxy import main as sub_main

        return sub_main(unknown)
    if known.command == "meta-proxy":
        from .core.meta_proxy import main as sub_main

        return sub_main(unknown)
    if known.command == "pr-gate":
        from .pr_gate import main as sub_main

        return sub_main(unknown)
    if known.command == "recall":
        from .recall.cli import main as recall_main
        return recall_main(unknown)

    if known.command == "world":
        try:
            from .world.cli import main as world_main
        except ImportError as exc:
            print(f"Install aetheris-microbrains[world] ({exc})", file=sys.stderr)
            return 2
        return world_main(unknown)

    if known.command in {"blackbox", "bb"}:
        try:
            from .blackbox.cli import main as sub_main
        except ImportError as exc:
            print(
                f"Black Box commands require optional pydantic ({exc}). "
                "Install with: pip install 'aetheris-microbrains[blackbox]'",
                file=sys.stderr,
            )
            return 2
        return sub_main(unknown)

    parser.print_help()
    return 0


if __name__ == "__main__":
    if not __package__:
        import importlib

        _pkg_root = str(Path(__file__).resolve().parent.parent)
        if _pkg_root not in sys.path:
            sys.path.insert(0, _pkg_root)
        raise SystemExit(importlib.import_module("aetheris_microbrains.cli").main())
    raise SystemExit(main())
