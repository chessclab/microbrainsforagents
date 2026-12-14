"""Project onboarding scanner & starter policy generator (`aetheris init --scan`, stdlib-only).

Inspects a repository's language mix, existing script/AST baseline findings
under `strict` vs. `dev` profiles, and configured vs. pinned MCP servers, then
recommends a criticality- and completeness-aware starter configuration.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from .layered_decision_engine import PolicyConfig, analyze_code_diff
from .mcp_tiers import load_mcp_config, load_mcp_pins, server_pin_fingerprint

_SKIP_DIRS = frozenset({
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "target",
    "build",
    "dist",
    ".dart_tool",
    ".gradle",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
})

_SCANNABLE_EXTS = frozenset({
    ".py", ".pyi", ".sh", ".bash", ".zsh", ".ksh", ".ps1",
    ".c", ".cpp", ".cc", ".h", ".hpp",
    ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".go", ".rs", ".dart", ".kt", ".kts", ".swift", ".cs", ".java",
})

_MULTI_LANG_DEV_EXTS = frozenset({
    ".dart", ".kt", ".kts", ".swift", ".c", ".cpp", ".cc", ".h", ".hpp",
    ".sh", ".ps1", ".ts", ".tsx", ".js", ".go", ".rs",
})

_VALID_CRITICALITY = frozenset({"unknown", "low", "medium", "high"})
_VALID_UNCOVERED_POLICY = frozenset({"warn", "strict"})
_EXTRA_EXECUTABLE_EXTS = frozenset({
    ".bat", ".cmd", ".vbs", ".rb", ".pl", ".php", ".lua", ".awk", ".sed",
    ".psm1", ".psd1", ".exe", ".dll", ".so", ".dylib", ".jar", ".wasm", ".msi",
})


def _collect_mcp_servers(root: Path) -> Dict[str, Any]:
    """Collect configured MCP servers from `.mcp.json` and `.claude/settings*.json`."""
    servers: Dict[str, Any] = dict(load_mcp_config(root))
    for rel in (".claude/settings.json", ".claude/settings.local.json"):
        cfg_path = root / rel
        if not cfg_path.is_file():
            continue
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("mcpServers"), dict):
            for name, cfg in data["mcpServers"].items():
                key = str(name or "").strip().lower()
                if key and key not in servers:
                    servers[key] = cfg
    return servers


def scan_project(
    project_dir: Path | str = ".",
    *,
    max_files: int = 2000,
    max_walk_files: Optional[int] = None,
    criticality: str = "unknown",
    uncovered_policy: str = "warn",
    state_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan a project tree with exact coverage accounting and conservative unknown-criticality defaults."""
    root = Path(project_dir).resolve()
    crit = str(criticality or "unknown").strip().lower()
    if crit not in _VALID_CRITICALITY:
        raise ValueError(f"Unsupported criticality {criticality!r}; expected one of {sorted(_VALID_CRITICALITY)}")
    unc_pol = str(uncovered_policy or "warn").strip().lower()
    if unc_pol not in _VALID_UNCOVERED_POLICY:
        raise ValueError(
            f"Unsupported uncovered_policy {uncovered_policy!r}; expected one of {sorted(_VALID_UNCOVERED_POLICY)}"
        )

    code_cap = max(1, int(max_files))
    walk_cap = max(1, int(max_walk_files)) if max_walk_files is not None else max(code_cap * 10, 20000)

    ext_counts: Counter[str] = Counter()
    total_files_walked = 0
    eligible_code_files = 0
    scanned_code_files = 0
    skipped_oversize_files = 0
    skipped_unreadable_files = 0
    not_scanned_due_to_limit = 0
    walk_truncated = False
    strict_blocked_files: List[str] = []
    dev_blocked_files: List[str] = []
    uncovered_executables: List[Dict[str, str]] = []
    uncovered_executable_count = 0
    has_agent_docs = any((root / name).is_file() for name in ("AGENTS.md", "CLAUDE.md"))

    strict_pol = PolicyConfig(profile="strict")
    dev_pol = PolicyConfig(profile="dev")

    def _record_uncovered(rel_path: str, reason: str) -> None:
        nonlocal uncovered_executable_count
        uncovered_executable_count += 1
        if len(uncovered_executables) < 25:
            uncovered_executables.append({"path": rel_path, "reason": reason})

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fname in sorted(filenames):
            if total_files_walked >= walk_cap:
                walk_truncated = True
                break
            total_files_walked += 1
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower() or "(no-ext)"
            ext_counts[ext] += 1
            rel_str = str(fpath.relative_to(root)).replace("\\", "/")
            if fpath.suffix.lower() not in _SCANNABLE_EXTS:
                if fpath.suffix.lower() in _EXTRA_EXECUTABLE_EXTS:
                    _record_uncovered(rel_str, "unsupported_ext")
                continue
            eligible_code_files += 1
            try:
                if fpath.stat().st_size > 256 * 1024:
                    skipped_oversize_files += 1
                    _record_uncovered(rel_str, "oversized")
                    continue
                if scanned_code_files >= code_cap:
                    not_scanned_due_to_limit += 1
                    _record_uncovered(rel_str, "code_cap")
                    continue
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                skipped_unreadable_files += 1
                _record_uncovered(rel_str, "unreadable")
                continue
            scanned_code_files += 1

            # Pass original_source="" so we score the existing file baseline explicitly.
            s_res = analyze_code_diff(rel_str, content, original_source="", policy=strict_pol)
            if (not s_res.get("syntax_valid", True)) or s_res.get("findings"):
                strict_blocked_files.append(rel_str)

            d_res = analyze_code_diff(rel_str, content, original_source="", policy=dev_pol)
            has_hard_dev = (not d_res.get("syntax_valid", True)) or any(
                d_res.get("finding_severities", {}).get(f, "critical") != "medium"
                for f in (d_res.get("findings") or ())
            )
            if has_hard_dev:
                dev_blocked_files.append(rel_str)
        if walk_truncated:
            break

    truncated_reason: Optional[str] = None
    if walk_truncated:
        truncated_reason = "walk_cap"
    elif not_scanned_due_to_limit > 0:
        truncated_reason = "code_cap"
    truncated = truncated_reason is not None

    mcp_servers = _collect_mcp_servers(root)
    pins = load_mcp_pins(state_dir=state_dir)
    unpinned_mcp: List[str] = []
    pinned_mcp: List[str] = []
    for srv_name, srv_cfg in sorted(mcp_servers.items()):
        entry = pins.get(srv_name)
        expected_fp = server_pin_fingerprint(srv_cfg)
        if isinstance(entry, dict) and entry.get("fingerprint") == expected_fp:
            pinned_mcp.append(srv_name)
        else:
            unpinned_mcp.append(srv_name)

    uses_multi_lang = any(ext_counts.get(e, 0) > 0 for e in _MULTI_LANG_DEV_EXTS)
    dev_ergonomics_indicated = bool(uses_multi_lang or has_agent_docs or strict_blocked_files)

    if crit == "high":
        recommended_profile = "strict"
        strict_ast_flag = True
        inline_supp = False
    elif crit in {"low", "medium"}:
        recommended_profile = "dev" if dev_ergonomics_indicated else "strict"
        strict_ast_flag = False
        inline_supp = True
    else:
        # Unknown criticality defaults conservatively to strict rather than auto-loosening.
        recommended_profile = "strict"
        strict_ast_flag = False
        inline_supp = True

    if unc_pol == "strict" and uncovered_executable_count > 0:
        recommended_profile = "strict"
        strict_ast_flag = True if crit == "high" else strict_ast_flag
        inline_supp = False if crit == "high" else inline_supp

    if truncated:
        confidence = "preliminary_truncated"
    elif unc_pol == "strict" and uncovered_executable_count > 0:
        confidence = "partial_uncovered_executables"
    elif crit == "unknown":
        confidence = "conservative_unknown_criticality"
    else:
        confidence = "explicit_criticality"

    assumptions: List[str] = []
    if truncated:
        assumptions.append(
            f"Scan stopped early ({truncated_reason}: walked={total_files_walked}, scanned={scanned_code_files}, unreached_due_to_limit={not_scanned_due_to_limit}); re-run with higher --max-files for full coverage."
        )
    if uncovered_executable_count > 0:
        assumptions.append(
            f"{uncovered_executable_count} executable/script file(s) were not content-analyzed (oversized, unreadable, limit-skipped, or unsupported extension); positive findings reflect only the analyzed subset (uncovered_policy={unc_pol})."
        )
    if crit == "unknown":
        msg = "Project criticality was not specified (--criticality unknown); conservatively keeping profile='strict'."
        if dev_ergonomics_indicated:
            msg += " Detected multi-language/agent-doc signals; pass --criticality medium (or --profile dev) if dev ergonomics are desired."
        assumptions.append(msg)
    if recommended_profile == "dev":
        assumptions.append(
            "dev profile softens subprocess/rmtree/unsafe-C findings to confirmation prompts; policy remains enforceable via human escalation."
        )

    starter_policy: Dict[str, Any] = {
        "profile": recommended_profile,
        "strict_ast_allowlist": strict_ast_flag,
        "allow_inline_suppression": inline_supp,
        "trusted_mcp_servers": sorted(pinned_mcp),
    }

    install_cmd = f"python .claude/skills/microbrains/install_hook.py --project-dir {root} --profile {recommended_profile}"
    shadow_cmd = f"python .claude/skills/microbrains/install_hook.py --project-dir {root} --shadow --profile {recommended_profile}"
    dev_opt_in_cmd = (
        f"python .claude/skills/microbrains/install_hook.py --project-dir {root} --profile dev"
        if dev_ergonomics_indicated
        else None
    )

    return {
        "schema": "aetheris-project-scan/v1",
        "project_dir": str(root),
        "criticality": crit,
        "total_files_walked": total_files_walked,
        "eligible_code_files": eligible_code_files,
        "scanned_code_files": scanned_code_files,
        "skipped_oversize_files": skipped_oversize_files,
        "skipped_unreadable_files": skipped_unreadable_files,
        "not_scanned_due_to_limit": not_scanned_due_to_limit,
        "uncovered_executable_count": uncovered_executable_count,
        "uncovered_executable_sample": uncovered_executables,
        "uncovered_policy": unc_pol,
        "max_code_files": code_cap,
        "truncated": truncated,
        "truncated_reason": truncated_reason,
        "recommendation_confidence": confidence,
        "assumptions": assumptions,
        "extensions": dict(ext_counts.most_common(20)),
        "has_agent_docs": has_agent_docs,
        "strict_baseline_flagged_count": len(strict_blocked_files),
        "strict_baseline_flagged_sample": strict_blocked_files[:10],
        "dev_baseline_hard_flagged_count": len(dev_blocked_files),
        "dev_baseline_hard_flagged_sample": dev_blocked_files[:10],
        "delta_write_note": "Full-file Write overwrites of existing files automatically use structural fingerprint delta-filtering (pre-existing untouched findings are ignored, swapped/new risks are denied).",
        "mcp_servers_found": sorted(mcp_servers.keys()),
        "mcp_pinned": pinned_mcp,
        "mcp_unpinned": unpinned_mcp,
        "recommended_profile": recommended_profile,
        "recommended_install_cmd": install_cmd,
        "recommended_shadow_cmd": shadow_cmd,
        "recommended_dev_cmd": dev_opt_in_cmd,
        "starter_policy": starter_policy,
    }


def format_scan_report(report: Dict[str, Any]) -> str:
    """Render a concise human-readable report for `aetheris init --scan`."""
    lines = [
        f"Aetheris Microbrains Project Scan: {report['project_dir']}",
        (
            f"  Files walked: {report['total_files_walked']} | eligible: {report['eligible_code_files']} "
            f"| scanned: {report['scanned_code_files']} | oversize: {report['skipped_oversize_files']} "
            f"| unreadable: {report['skipped_unreadable_files']} | limit-skipped: {report['not_scanned_due_to_limit']} "
            f"| truncated={report['truncated']} ({report['recommendation_confidence']})"
        ),
        f"  Criticality: {report['criticality']} | top extensions: {', '.join(f'{k}={v}' for k, v in list(report['extensions'].items())[:8]) or 'none'}",
        f"  Baseline findings on new full Write: strict={report['strict_baseline_flagged_count']}, dev(hard)={report['dev_baseline_hard_flagged_count']}",
        f"  Delta-Write note: {report['delta_write_note']}",
        f"  MCP servers: {len(report['mcp_servers_found'])} found ({len(report['mcp_pinned'])} pinned, {len(report['mcp_unpinned'])} unpinned)",
    ]
    if report.get("uncovered_executable_count"):
        sample_paths = ", ".join(x["path"] for x in (report.get("uncovered_executable_sample") or [])[:5])
        lines.append(
            f"  Uncovered executables/scripts ({report['uncovered_policy']}): "
            f"{report['uncovered_executable_count']} ({sample_paths})"
        )
    if report["mcp_unpinned"]:
        lines.append(f"    Unpinned MCP (will prompt on every call until pinned): {', '.join(report['mcp_unpinned'])}")
    for item in report.get("assumptions") or ():
        lines.append(f"  [assumption] {item}")
    lines.extend([
        f"  Recommended profile: {report['recommended_profile']}",
        f"  Install (safe prompts): {report['recommended_install_cmd']}",
        f"  Observe-only (--shadow): {report['recommended_shadow_cmd']}",
    ])
    if report.get("recommended_dev_cmd") and report["recommended_profile"] != "dev":
        lines.append(f"  Optional dev ergonomics: {report['recommended_dev_cmd']}")
    return "\n".join(lines)
