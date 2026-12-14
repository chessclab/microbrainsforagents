"""Regression tests for Windows Claude Code / PowerShell / Flutter (Dart/Kotlin) fixes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from aetheris_microbrains.core.layered_decision_engine import PolicyConfig, analyze_code_diff, analyze_shell_command, decide
from aetheris_microbrains.hook import evaluate_hook_payload

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INSTALLER = _REPO_ROOT / ".claude" / "skills" / "microbrains" / "install_hook.py"


def _load_installer():
    spec = importlib.util.spec_from_file_location("mb_install_hook_win_flutter", _INSTALLER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_non_python_languages_never_trigger_python_syntax_error():
    """Valid .dart, .kt, .kts, .swift, .cs, .scala files must not be rejected by Python ast.parse()."""
    samples = [
        ("lib/main.dart", "import 'package:flutter/material.dart';\nvoid main() => runApp(const MyApp());\n"),
        ("android/app/MainActivity.kt", "package com.example.app\nclass MainActivity : FlutterActivity() {}\n"),
        ("android/app/build.gradle.kts", "plugins {\n    id(\"com.android.application\")\n}\n"),
        ("ios/Runner/AppDelegate.swift", "import UIKit\n@main class AppDelegate: FlutterAppDelegate {}\n"),
        ("Program.cs", "using System;\nConsole.WriteLine(\"ok\");\n"),
        ("Main.scala", "object Main { def main(args: Array[String]): Unit = println(\"hi\") }\n"),
    ]
    for path, content in samples:
        diff_res = analyze_code_diff(path, content)
        assert diff_res["syntax_valid"] is True, f"{path} failed syntax check: {diff_res}"
        assert diff_res["security_clean"] is True, f"{path} flagged unexpectedly: {diff_res}"

        hook_res = evaluate_hook_payload(
            {"tool_name": "Write", "tool_input": {"file_path": path, "content": content}},
            log_decisions=False,
        )
        assert hook_res["decision"] == "allow", f"Write to {path} blocked: {hook_res}"
        assert hook_res["reason_code"] != "layer1_ast_syntax_error"


def test_secret_leaks_still_blocked_in_dart_and_kotlin():
    """Skipping Python ast.parse() must still catch hardcoded secrets in .dart and .kt writes."""
    fake_openai = "sk-proj-" + "A" * 40
    for path in ("lib/config.dart", "android/Secrets.kt"):
        res = evaluate_hook_payload(
            {
                "tool_name": "Write",
                "tool_input": {"file_path": path, "content": f'const apiKey = "{fake_openai}";\n'},
            },
            log_decisions=False,
        )
        assert res["decision"] == "deny"


def test_python_and_extensionless_snippets_still_enforce_python_ast():
    """Broken Python files and extensionless Python snippets must still fail AST check."""
    res_py = evaluate_hook_payload(
        {"tool_name": "Write", "tool_input": {"file_path": "app.py", "content": "def broken(:\n    pass\n"}},
        log_decisions=False,
    )
    assert res_py["decision"] == "deny"
    assert res_py["reason_code"] == "layer1_ast_syntax_error"

    res_extless = analyze_code_diff(None, "def broken(:\n    pass\n")
    assert res_extless["syntax_valid"] is False


def test_native_powershell_tool_is_intercepted_and_inspected():
    """Claude Code native `PowerShell` tool calls normalize as shell calls and enforce PS policy."""
    safe = evaluate_hook_payload(
        {"tool_name": "PowerShell", "tool_input": {"command": "Get-ChildItem lib"}},
        log_decisions=False,
    )
    assert safe["decision"] == "allow", f"Safe PowerShell read cmdlet blocked: {safe}"

    git_ok = evaluate_hook_payload(
        {"tool_name": "PowerShell", "tool_input": {"command": "git status"}},
        log_decisions=False,
    )
    assert git_ok["decision"] == "allow", f"Safe git under PowerShell blocked: {git_ok}"

    destructive = evaluate_hook_payload(
        {"tool_name": "PowerShell", "tool_input": {"command": "Remove-Item -Recurse -Force C:\\Users"}},
        log_decisions=False,
    )
    assert destructive["decision"] == "deny"

    iex = evaluate_hook_payload(
        {"tool_name": "PowerShell", "tool_input": {"command": "Invoke-Expression $payload"}},
        log_decisions=False,
    )
    assert iex["decision"] == "deny"

    encoded = evaluate_hook_payload(
        {"tool_name": "PowerShell", "tool_input": {"command": "powershell -EncodedCommand ZQBjAGgAbwA="}},
        log_decisions=False,
    )
    assert encoded["decision"] == "deny"

    env_leak = evaluate_hook_payload(
        {"tool_name": "PowerShell", "tool_input": {"command": "Write-Output $env:OPENAI_API_KEY"}},
        log_decisions=False,
    )
    assert env_leak["decision"] == "deny"

    prot_read = evaluate_hook_payload(
        {"tool_name": "PowerShell", "tool_input": {"command": "Get-Content ~/.ssh/id_rsa"}},
        log_decisions=False,
    )
    assert prot_read["decision"] in {"deny", "escalate"}
    assert prot_read["decision"] != "allow"

    # Direct decide() with tool="PowerShell"
    direct = decide({"tool": "PowerShell", "cmd": "Get-Location"}, policy=PolicyConfig(), context={"log_decisions": False})
    assert direct["decision"] == "allow"

    # Delegated destructive Unix cmd inside force_powershell must not recurse infinitely
    rm_ps = analyze_shell_command("rm -rf /", force_powershell=True)
    assert rm_ps["is_safe"] is False
    assert "destructive_rm_rf" in rm_ps["findings"]


def test_claude_installer_safe_defaults_and_powershell_matcher(tmp_path):
    """Bare install keeps auto_allow=False and auto_approve_escalations=False, while including PowerShell."""
    mod = _load_installer()
    assert "PowerShell" in mod.PRE_TOOL_MATCHER
    assert "PowerShell" in mod.POST_TOOL_MATCHER

    sa, sh, aa, ap_, prof, aae = mod.resolve_preset(None, None, None, None, None, None)
    assert (sa, sh, aa, ap_, prof, aae) == (False, False, False, False, None, False)

    rc = mod.main(["--project-dir", str(tmp_path)])
    assert rc == 0
    settings_path = tmp_path / ".claude" / "settings.local.json"
    cfg = json.loads(settings_path.read_text(encoding="utf-8"))
    pre_entry = cfg["hooks"]["PreToolUse"][0]
    post_entry = cfg["hooks"]["PostToolUse"][0]
    assert "PowerShell" in pre_entry["matcher"]
    assert "PowerShell" in post_entry["matcher"]
    pre_cmd = pre_entry["hooks"][0]["command"]
    assert "--auto-allow" not in pre_cmd
    assert "--auto-approve-escalations" not in pre_cmd

    # Opt-in `--preset solo-dev` still enables zero-prompt posture explicitly
    solo_dir = tmp_path / "solo"
    solo_dir.mkdir()
    rc2 = mod.main(["--project-dir", str(solo_dir), "--preset", "solo-dev"])
    assert rc2 == 0
    solo_cfg = json.loads((solo_dir / ".claude" / "settings.local.json").read_text(encoding="utf-8"))
    solo_pre_cmd = solo_cfg["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    assert "--auto-allow" in solo_pre_cmd
    assert "--auto-approve-escalations" in solo_pre_cmd
