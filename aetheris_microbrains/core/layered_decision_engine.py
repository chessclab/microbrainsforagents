"""Layered Decision Engine & Structural Code/Shell Parsers (Architecture Layers 0-3).

Separates decisions cleanly by nature rather than conflating rules with ML:
  - Layer 0 (Policy in Code): Tool risk class, protected constitutional paths, and explicit permissions.
  - Layer 1 (Structural Parsers): Real Python AST inspection (with context dedent/wrapping),
    language-aware diff handling (skipping non-Python AST parsing), and shlex-based shell parsing.
  - Layer 2 (Calibrated Classifier Boundary): Micro-classifier inference with Split-Conformal sets.
  - Layer 3 (LLM / Human Escalation): Unknown, destructive, or ambiguous actions escalate.

Contract:
  decide(input_data, context=None) -> {
      decision: "allow" | "deny" | "escalate",
      label: str,
      prediction_set: list[str],
      reason_code: str,
      layer: int,
      model_version: str,
      rules_version: str,
      latency_ms: float,
  }
"""

from __future__ import annotations

import ast
import difflib
import fnmatch
from functools import lru_cache
import hashlib
import importlib
import json
import logging
import math
import os
import posixpath
import re
import shlex
import textwrap
import threading
import time
from collections import Counter, deque
from urllib.parse import urlparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple, Union

from .runtime_paths import append_jsonl_bounded, get_default_journal_path
from .secrets import (
    _SECRET_PATTERNS,
    _SECRET_TOKEN_REGEXES,
    redact_secrets,
)

log = logging.getLogger(__name__)

RULES_VERSION = "2.1.0-layered-structural"
# Honest label: the pre-flight gate is a deterministic structural rule engine.
# The WSP/neuro-brain research layer is not on this path and must not be implied here.
DEFAULT_MODEL_VERSION = "rules-structural-v2.1"
_INITIAL_DEFAULT_JOURNAL_PATH = get_default_journal_path()
DEFAULT_JOURNAL_PATH = _INITIAL_DEFAULT_JOURNAL_PATH
_DECISION_RING_BUFFER: Deque[Dict[str, Any]] = deque(maxlen=500)


def _effective_default_journal_path() -> Path:
    """Resolve journal path dynamically while still honoring test monkeypatches on DEFAULT_JOURNAL_PATH."""
    if DEFAULT_JOURNAL_PATH != _INITIAL_DEFAULT_JOURNAL_PATH:
        return Path(DEFAULT_JOURNAL_PATH)
    return get_default_journal_path()


from .lde_policy_paths import (
    TOOL_RISK_CLASSES,
    DEFAULT_PROTECTED_PATTERNS,
    _PROTECTED_EXACT_BASENAMES,
    DEFAULT_ALLOWED_AST_IMPORTS,
    _CUSTOM_RULES_TLS,
    _validate_custom_rules,
    PolicyConfig,
    DEFAULT_POLICY,
    _DEFAULT_POLICY_PROTECTED_PATTERNS,
    _policy_protected_patterns,
    _CURSOR_WORKSPACE_SUBDIRS,
    _has_non_workspace_cursor_segment,
    _is_protected_path_cached,
    _strip_ntfs_ads_suffix,
    is_unc_network_path,
    is_protected_path,
    _LIVE_PACKAGE_DIR,
    _LIVE_PACKAGE_DIR_RESOLVED,
    _live_package_dir,
    _is_live_package_path_cached,
    _is_live_package_path,
    evaluate_layer0_policy,
    _SENSITIVE_ENV_VAR_RE,
    _PRIVILEGED_SYSTEM_PREFIXES,
    _PRIVILEGED_BASENAMES,
    _is_privileged_or_unsafe_redirect_target,
    _AGENT_CONTROL_PLANE_SEGMENTS,
    _AGENT_CREDENTIAL_SEGMENTS,
    _is_agent_control_plane_path,
    _is_agent_instruction_or_memory_doc,
    _HARNESS_WEB_TOOLS,
    _web_target_allowlisted,
)

from .lde_code_analyzer import (
    _parse_python_with_context_and_source,
    _parse_python_with_context,
    _is_benign_relative_path_literal,
    _const_str,
    _SecurityASTVisitor,
    _extract_defs_from_lines,
    _detect_interface_hazards,
    _SECRET_ASSIGN_RE,
    _SECRET_PLACEHOLDER_MARKERS,
    _DIFF_CONTENT_KEYS,
    _LITERAL_CONCAT_RE,
    _JS_REQUIRE_CALL_RE,
    _JS_LITERAL_ARG_RE,
    _INLINE_INTERPRETER_FLAGS,
    _INLINE_INTERPRETER_SINK_RE,
    _DEV_ESCALATE_ONLY_AST_FINDINGS,
    _NON_PYTHON_LANGUAGE_FILENAMES,
    _NON_PYTHON_LANGUAGE_EXTS,
    _PYTHON_SOURCE_EXTS,
    _PYTHON_AST_DIFF_EXTS,
    _relative_path_escapes,
    _is_write_like_tool,
    _INLINE_SUPPRESS_RE,
    _SUPPRESSIBLE_FINDING_PREFIXES,
    _is_finding_suppressible,
    _parse_inline_suppression,
    _suppression_matches,
    _partition_suppressed_ast_findings_fingerprinted,
    _partition_suppressed_ast_findings,
    _collect_strings_for_egress_scan,
    _scan_outbound_secret_egress,
    _detect_secret_leaks,
    _apply_unified_diff_to_source,
    _collect_ast_node_tags,
    _TREE_SITTER_GRAMMARS,
    _TREE_SITTER_LANG_CACHE,
    _get_tree_sitter_parser_factory,
    _scan_bash_ast_tree_sitter,
    _parse_with_tree_sitter,
    _apply_edit_ops_to_source,
    analyze_code_diff,
    _SOURCE_DELTA_EXTS,
    _added_lines_only,
    _analyze_code_diff_impl,
)

from .lde_shell_analyzer import (
    _clean_shell_grouping,
    _split_command_pipeline_blocks,
    _split_unquoted_pipes,
    _tokenize_shell_segment_checked,
    _tokenize_shell_segment,
    SAFE_SHELL_COMMANDS,
    SAFE_DEV_SHELL_COMMANDS,
    SAFE_GIT_SUBCOMMANDS,
    SAFE_DEV_GIT_SUBCOMMANDS,
    _GUARDRAILS_ESCALATE_COMMANDS,
    _SAFE_ANALYTICAL_TOOLS,
    _FILE_READING_SHELL_COMMANDS,
    _SHELL_WRAPPER_COMMANDS,
    _DANGEROUS_ENV_OVERRIDES,
    _SHELL_MUTATING_COMMANDS,
    _SHELL_SECRET_EGRESS_COMMANDS,
    _SHELL_NETWORK_EGRESS_COMMANDS,
    _AWK_ENVIRON_KEY_RE,
    _AWK_ENVIRON_ANY_RE,
    _JQ_ENV_KEY_RE,
    _JQ_ENV_ANY_RE,
    _PERL_ENV_KEY_RE,
    _PERL_ENV_ANY_RE,
    _is_inplace_mutating_text_tool,
    _PROC_ENVIRON_RE,
    _ENV_ASSIGN_TOKEN_RE,
    _has_unsafe_shell_metachar,
    _extract_shell_redirections,
    _is_safe_dev_pkg_command,
    _is_command_allowlisted,
    _extract_unquoted_env_vars,
    _expand_bash_braces,
    _extract_candidate_paths_from_arg,
    _unwrap_shell_prefix,
    _CRITICAL_RM_PREFIXES,
    _is_destructive_rm_target,
    _split_shell_subcommands,
    _PS_SAFE_READONLY_CMDLETS,
    _PS_DANGEROUS_CMDLETS,
    _PS_MUTATING_CMDLETS,
    _PS_EGRESS_CMDLETS,
    _PS_UNIX_DELEGATED_DESTRUCTIVE,
    _PS_REDIR_RE,
    _PS_DANGEROUS_DOTNET_RE,
    _extract_ps_nested_blocks,
    _tokenize_ps_statement,
    _inspect_ps_script,
    _analyze_powershell_invocation,
    analyze_shell_command,
)
from .script_analyzer import (
    _SHELL_SCRIPT_NONFATAL_FINDINGS,
    analyze_shell_script_content,
    analyze_shell_script_findings_with_fingerprints,
    extract_seg_downloaded_targets as _extract_seg_downloaded_targets,
    extract_shell_substitutions as _extract_shell_substitutions,
    normalize_script_target_token as _normalize_script_target_token,
    seg_executes_downloaded_target as _seg_executes_downloaded_target,
)

def record_decision_journal(entry: Dict[str, Any], journal_path: Optional[Path] = None) -> Dict[str, Any]:
    """Record structured decision telemetry into ring buffer and optional JSONL journal."""
    sanitized = dict(entry)
    if "timestamp" not in sanitized:
        sanitized["timestamp"] = time.time()
    if isinstance(sanitized.get("label"), str):
        sanitized["label"] = redact_secrets(sanitized["label"])
    if isinstance(sanitized.get("payload_preview"), str):
        sanitized["payload_preview"] = redact_secrets(sanitized["payload_preview"])[:200]
    if isinstance(sanitized.get("escalation_contract"), dict):
        contract_copy = dict(sanitized["escalation_contract"])
        if isinstance(contract_copy.get("risk_assessment"), str):
            contract_copy["risk_assessment"] = redact_secrets(contract_copy["risk_assessment"])
        sanitized["escalation_contract"] = contract_copy
    _DECISION_RING_BUFFER.append(sanitized)
    target = journal_path or _effective_default_journal_path()
    try:
        append_jsonl_bounded(target, json.dumps(sanitized, ensure_ascii=False))
        return {"written": True, "path": str(target), "error": None}
    except Exception as exc:
        err_str = redact_secrets(f"{type(exc).__name__}:{exc}")
        log.warning("Failed to append decision journal %s: %s", target, err_str)
        return {"written": False, "path": str(target), "error": err_str}


def get_recent_decision_journal(limit: int = 50) -> List[Dict[str, Any]]:
    """Return most recent decision journal records from the in-memory ring buffer."""
    if limit <= 0:
        return []
    return list(_DECISION_RING_BUFFER)[-limit:]



_VERIFIED_SHELL_TOOLS: Set[str] = {
    "run_command", "execute_shell", "run_tests", "pytest_runner", "git_commit", "powershell", "pwsh",
}
_VERIFIED_EDIT_WRITE_TOOLS: Set[str] = {
    "write_file", "repo_write", "edit_file", "str_replace_editor", "apply_patch", "format_code",
}


def _mcp_tier_verdict(
    clean_tool: str,
    cfg: PolicyConfig,
    project_dir: Optional[Path] = None,
) -> Optional[Tuple[str, str, list, str, int]]:
    """Tiered verdict for `mcp__` tools; None falls through to the fail-closed ask.

    Read-only tools on operator-trusted/pinned servers allow structurally (in
    `dev` profile, or when `require_approval_for_external` is False); write-ish
    tools on trusted servers still escalate (the name heuristic is not proof of
    safety). Unpinned or drifted servers keep `layer1_uninspected_tool`.
    """
    try:
        from .mcp_tiers import mcp_tool_tier

        res = mcp_tool_tier(
            clean_tool,
            trusted_servers=tuple(cfg.trusted_mcp_servers or ()),
            project_dir=project_dir,
        )
    except Exception:
        return None
    server = str(res.get("server") or "")
    tool_seg = str(res.get("tool") or "")
    if res.get("tier") == "trusted_readonly":
        return ("allow", f"mcp:{server}:{tool_seg}", [clean_tool], "layer1_mcp_trusted_readonly", 1)
    if res.get("tier") == "trusted_writeish":
        return (
            "escalate",
            f"mcp_write_tool:{server}:{tool_seg}",
            ["allow", "deny"],
            "layer1_mcp_write_tool_escalate",
            1,
        )
    return None


_PROJECT_MODULE_CACHE: Dict[str, Tuple[Tuple[int, int], List[str]]] = {}
_IMPORT_TAINT_MAX_FILE_BYTES = 512 * 1024
_IMPORT_TAINT_MAX_MODULES = 8
_BENIGN_PEP562_LAZY_FINDINGS = {
    "dynamic_import:importlib.import_module",
    "obfuscated_subscript_builtin:<dynamic>",
}


def _resolve_module_candidates(module_name: str, base_dirs: List[Path]) -> List[Path]:
    """Map an import name (+ relative dots) onto concrete project file candidates."""
    rel = str(module_name or "").strip()
    prefix_dots = 0
    while rel.startswith("."):
        prefix_dots += 1
        rel = rel[1:]
    parts = [p for p in rel.strip().split(".") if p]
    if not parts:
        return []
    out: List[Path] = []
    for base in base_dirs:
        b = base
        for _ in range(max(0, prefix_dots - 1)):
            b = b.parent
        stem = b.joinpath(*parts)
        out.append(stem.with_name(stem.name + ".py"))
        out.append(stem / "__init__.py")
    return out


def _check_imported_project_modules(
    imported_modules: List[str],
    target_path: str,
    policy: Optional[PolicyConfig] = None,
    project_dir: Optional[Path] = None,
) -> List[str]:
    """Depth-1 cross-file taint: flag locally-resolved imports whose module
    source contains AST-vetoed constructs. Escalate-only by contract; results
    are cached per `(st_mtime_ns, st_size)` so the hot path stays cheap."""
    base_dirs: List[Path] = []
    tp = str(target_path or "").strip()
    if tp:
        try:
            tp_path = Path(tp)
            if not tp_path.is_absolute() and project_dir is not None:
                tp_path = Path(project_dir) / tp_path
            base_dirs.append(tp_path.parent.resolve())
        except OSError:
            base_dirs.append(Path(tp).parent)
    if project_dir is not None:
        try:
            base_dirs.append(Path(project_dir).resolve())
        except OSError:
            base_dirs.append(Path(project_dir))
    try:
        base_dirs.append(Path.cwd())
    except OSError:
        pass

    flagged: List[str] = []
    for mod in list(imported_modules)[:_IMPORT_TAINT_MAX_MODULES]:
        resolved_file = None
        for cand in _resolve_module_candidates(str(mod), base_dirs):
            try:
                if cand.is_file() and cand.stat().st_size <= _IMPORT_TAINT_MAX_FILE_BYTES:
                    resolved_file = cand
                    break
            except OSError:
                continue
        if resolved_file is None:
            continue
        key = str(resolved_file)
        if is_protected_path(key, policy):
            continue
        try:
            st = resolved_file.stat()
            sig = (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            continue
        cached = _PROJECT_MODULE_CACHE.get(key)
        if cached is not None and cached[0] == sig:
            module_findings = cached[1]
        else:
            try:
                src = resolved_file.read_text(encoding="utf-8", errors="ignore")
                res = analyze_code_diff(key, src, original_source=src)
                module_findings = [f for f in (res.get("findings") or []) if f]
                if (
                    module_findings
                    and resolved_file.name == "__init__.py"
                    and "def __getattr__(" in src
                ):
                    module_findings = [
                        f for f in module_findings if f not in _BENIGN_PEP562_LAZY_FINDINGS
                    ]
                _PROJECT_MODULE_CACHE[key] = (sig, module_findings)
            except Exception:
                module_findings = ["analyzer_error"]
        if module_findings and str(mod) not in flagged:
            flagged.append(str(mod))
    return flagged


_TOOL_ALIAS_GROUPS: Tuple[frozenset[str], ...] = (
    frozenset({"bash", "shell", "shell_command", "exec_command", "execute_shell", "run_command", "terminal"}),
    frozenset({"edit", "edit_file", "str_replace_editor", "multiedit", "notebookedit", "patch", "apply_patch"}),
    frozenset({"write", "write_file", "repo_write", "fwrite"}),
    frozenset({"read", "read_file", "repo_read", "view_file"}),
    frozenset({"grep", "grep_search", "search_code"}),
    frozenset({"glob", "list_dir"}),
)


def _expand_tool_aliases(clean_tool: str, raw_tool: Optional[str] = None) -> frozenset[str]:
    candidates = {tok for tok in (clean_tool, str(raw_tool or "").strip().lower()) if tok}
    expanded = set(candidates)
    for grp in _TOOL_ALIAS_GROUPS:
        if candidates & grp:
            expanded.update(grp)
    return frozenset(expanded)


def _evaluate_custom_rules(
    cfg: PolicyConfig,
    clean_tool: str,
    target_path: Optional[str],
    cmd_str: Optional[str],
    action_filter: Optional[str] = None,
    vitality_ledger: Any = None,
    now: Optional[float] = None,
    return_rule: bool = False,
    raw_tool: Optional[str] = None,
) -> Optional[Any]:
    """Evaluate AgentSpec-style declarative `PolicyConfig.custom_rules`."""
    rules = getattr(cfg, "custom_rules", ()) or ()
    if not rules:
        return None
    tool_candidates = _expand_tool_aliases(clean_tool, raw_tool)
    norm_path = str(target_path or "").replace("\\", "/").strip()
    norm_cmd = str(cmd_str or "")
    for r in rules:
        if not isinstance(r, dict):
            continue
        action = str(r.get("action") or "").strip().lower()
        if action not in {"deny", "escalate", "allow"}:
            continue
        if action_filter and action != action_filter:
            continue
        tool_pat = r.get("tool")
        if tool_pat is not None:
            pat_str = str(tool_pat)
            if not tool_candidates or not any(re.fullmatch(pat_str, cand, re.IGNORECASE) for cand in tool_candidates):
                continue
        path_glob = r.get("path_glob")
        if path_glob is not None:
            pg = str(path_glob).replace("\\", "/").lower()
            if not norm_path or not fnmatch.fnmatch(norm_path.lower(), pg):
                continue
        cmd_pat = r.get("cmd_regex")
        if cmd_pat is not None:
            if not norm_cmd or not re.search(str(cmd_pat), norm_cmd):
                continue
        rule_id = str(r.get("id") or "custom_rule").strip()
        label = str(r.get("reason") or f"custom_policy_rule:{rule_id}").strip()
        if action == "allow" and vitality_ledger is not None:
            try:
                v_check = vitality_ledger.check_rule(rule_id, now=now)
                if v_check.get("known") and v_check.get("stale"):
                    res = ("escalate", f"stale_custom_rule_reconfirm:{rule_id}", f"layer0_stale_rule_reconfirm:{rule_id}", 0)
                    return (res, r, v_check) if return_rule else res
                res = (action, label, f"layer0_custom_policy_rule:{rule_id}", 0)
                return (res, r, v_check) if return_rule else res
            except Exception:
                res = ("escalate", f"stale_custom_rule_reconfirm:{rule_id}", f"layer0_stale_rule_reconfirm:{rule_id}", 0)
                return (res, r, None) if return_rule else res
        res = (action, label, f"layer0_custom_policy_rule:{rule_id}", 0)
        return (res, r, None) if return_rule else res
    return None


def decide(
    input_data: Any,
    context: Optional[Dict[str, Any]] = None,
    policy: Optional[PolicyConfig] = None,
) -> Dict[str, Any]:
    """Unified 4-Layer Decision Contract.

    Args:
        input_data: Either a tool/action dict (`{"tool": ..., "path": ..., "diff": ..., "cmd": ...}`)
            or a plain text prompt/query string.
        context: Optional metadata (`available_tools`, `file_content`, `shadow_mode`, `journal_path`, `log_decisions`).
        policy: Optional PolicyConfig instance.

    Returns:
        Dictionary adhering to:
        `{decision, label, prediction_set, reason_code, layer, model_version, rules_version, latency_ms, input_sha256, shadow_mode}`
    """
    t0 = time.perf_counter_ns()
    ctx = context or {}
    cfg = policy or DEFAULT_POLICY

    if isinstance(input_data, dict):
        tool_name = str(input_data.get("tool") or input_data.get("action") or input_data.get("tool_name") or "")
        raw_tool = str(input_data.get("raw_tool") or "").strip().lower()
        target_path = input_data.get("path") or input_data.get("file_path")
        nested_input = input_data.get("tool_input")
        if isinstance(nested_input, dict):
            target_path = target_path or nested_input.get("path") or nested_input.get("file_path")
        diff_text = None
        for _dk in ("diff", "payload_diff", "new_string", "content"):
            if _dk in input_data and input_data[_dk] is not None:
                diff_text = str(input_data[_dk])
                break
        # Shell aliases (Bash/terminal/...) get the same target fallback as the
        # canonical names, and nested tool_input is inspected like hook payloads.
        _shell_alias = str(tool_name).strip().lower() in {
            "run_command", "execute_shell", "bash", "powershell", "pwsh", "shell", "shell_command", "exec_command", "terminal",
        }
        cmd_str = input_data.get("cmd") or input_data.get("command")
        if cmd_str is None and _shell_alias:
            # Nested tool_input is a hook-payload shape; only shell tools treat
            # its "command" as a shell command (file editors use it as a verb).
            if isinstance(nested_input, dict):
                cmd_str = nested_input.get("cmd") or nested_input.get("command")
            if cmd_str is None:
                cmd_str = target_path
        query_text = str(input_data.get("query") or input_data.get("task_prompt") or "")
        original_source = input_data.get("file_content") or ctx.get("file_content")
        edit_ops = input_data.get("edit_ops")
        if edit_ops is None and isinstance(input_data.get("old_string"), str) and input_data.get("old_string") and "new_string" in input_data:
            edit_ops = [{
                "old_string": input_data["old_string"],
                "new_string": str(input_data.get("new_string") or ""),
                "replace_all": bool(input_data.get("replace_all", False)),
            }]
    else:
        tool_name = str(ctx.get("tool") or "")
        raw_tool = str(ctx.get("raw_tool") or "").strip().lower()
        target_path = ctx.get("path")
        diff_text = None
        for _dk in ("diff", "new_string", "content"):
            if _dk in ctx and ctx[_dk] is not None:
                diff_text = str(ctx[_dk])
                break
        cmd_str = ctx.get("cmd")
        query_text = str(input_data or "")
        original_source = ctx.get("file_content")
        edit_ops = None

    shadow_mode = bool(ctx.get("shadow_mode", False))
    available_tools = ctx.get("available_tools")
    journal_path = Path(ctx["journal_path"]) if ctx.get("journal_path") else None
    should_log = bool(ctx.get("log_decisions", journal_path is not None))

    canonical_payload = json.dumps(
        input_data
        if isinstance(input_data, dict)
        else {"tool": tool_name, "path": target_path, "cmd": cmd_str, "diff": diff_text, "query": query_text},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    full_sha256 = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
    input_sha256 = full_sha256[:16]

    clean_tool = str(tool_name or "").strip().lower()
    inferred_risk = TOOL_RISK_CLASSES.get(
        clean_tool,
        "EXTERNAL_ACTION" if (cmd_str or clean_tool) else ("REVERSIBLE_WRITE" if diff_text is not None else "READ_ONLY"),
    )

    diff_structural_context: List[Dict[str, Any]] = []
    diff_suppressed_findings: List[Dict[str, Any]] = []
    pending_taint_record: Optional[Tuple[Any, str, str, bool]] = None

    def _tail_journal_recent(path: Path, limit: int = 12) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        try:
            with open(path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - 16384))
                lines = f.read().decode("utf-8", errors="ignore").splitlines()
            items: List[Dict[str, Any]] = []
            for ln in lines[-limit:]:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    items.append(json.loads(ln))
                except (json.JSONDecodeError, ValueError) as exc:
                    log.warning("Skipping malformed journal tail entry in %s: %s", path, exc)
                    continue
            return items
        except OSError as exc:
            log.warning("Failed to tail decision journal %s: %s", path, exc)
            return []

    def _finish(
        decision: str,
        label: str,
        pred_set: List[str],
        reason_code: str,
        layer: int,
        conformal_bound: Optional[float] = None,
        upper_error_bound: Optional[float] = None,
        calibration_basis: Optional[str] = None,
        verified_episodes: int = 0,
        verified_errors: int = 0,
        confidence_level: Optional[float] = None,
        sample_id: Optional[str] = None,
        decision_kind: Optional[str] = None,
        error_metric: Optional[str] = None,
    ) -> Dict[str, Any]:
        matched_rule_prov: Optional[Dict[str, Any]] = None
        if decision == "escalate" and reason_code in {
            "layer1_unrecognized_shell_command_escalate",
            "layer1_uninspected_tool",
            "layer0_external_requires_confirmation",
            "layer3_default_escalation",
        }:
            custom_allow = _evaluate_custom_rules(
                cfg,
                clean_tool,
                target_path,
                cmd_str,
                action_filter="allow",
                vitality_ledger=ctx.get("vitality_ledger"),
                now=ctx.get("now"),
                return_rule=True,
                raw_tool=raw_tool,
            )
            if custom_allow is not None:
                (c_act, c_lbl, c_code, c_layer), c_rule, c_vcheck = custom_allow
                decision = c_act
                label = c_lbl
                reason_code = c_code
                layer = c_layer
                if decision == "allow":
                    pred_set = [clean_tool or label]
                prov = c_rule.get("provenance") if isinstance(c_rule.get("provenance"), dict) else None
                if prov is not None or c_vcheck is not None:
                    matched_rule_prov = dict(prov or {})
                    if c_vcheck is not None and c_vcheck.get("known"):
                        matched_rule_prov["vitality"] = c_vcheck.get("vitality")

        latency_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 4)
        recent = list(_DECISION_RING_BUFFER)[-12:]
        if len(recent) < 9 and (journal_path is not None or should_log):
            j_target = journal_path or _effective_default_journal_path()
            disk_recent = _tail_journal_recent(j_target, limit=12)
            if len(disk_recent) > len(recent):
                recent = disk_recent[-12:]
        ood_hits = sum(
            1
            for item in recent
            if str(item.get("shadow_reason_code") or item.get("reason_code") or "") == "layer2_conformal_abstention_ood"
        )
        if reason_code == "layer2_conformal_abstention_ood":
            ood_hits += 1
        denom = max(1, len(recent) + 1)
        drift_detected = bool(denom >= 10 and (ood_hits / float(denom)) > 0.60)
        upper_error_bound_95 = round(float(conformal_bound), 4) if conformal_bound is not None else None
        active_upper_bound = (
            round(float(upper_error_bound), 4)
            if upper_error_bound is not None
            else upper_error_bound_95
        )
        resolved_kind = decision_kind or (
            "structural_gate" if layer in (0, 1) else ("routing_recommendation" if layer == 2 else "fallback_escalation")
        )
        resolved_error_metric = error_metric or (
            "deterministic_structural_rule" if layer in (0, 1) else "unmeasured"
        )

        # Context preview snippet for human review in escalations / audits (redact BEFORE truncating)
        payload_preview: Optional[str] = None
        if cmd_str:
            payload_preview = redact_secrets(str(cmd_str))[:200]
        elif target_path:
            payload_preview = redact_secrets(str(target_path))[:200]
        elif diff_text:
            payload_preview = redact_secrets(str(diff_text))[:200]
        elif query_text:
            payload_preview = redact_secrets(str(query_text))[:200]

        out: Dict[str, Any] = {
            "decision": decision,
            "decision_kind": resolved_kind,
            "tool": clean_tool or (str(tool_name).strip() if tool_name else None),
            "authorizes_execution": False,
            "label": redact_secrets(label),
            "payload_preview": payload_preview,
            "prediction_set": pred_set,
            "reason_code": reason_code,
            "layer": layer,
            "model_version": DEFAULT_MODEL_VERSION,
            "rules_version": RULES_VERSION,
            "latency_ms": latency_ms,
            "input_sha256": input_sha256,
            "input_sha256_full": full_sha256,
            "shadow_mode": shadow_mode,
            "upper_error_bound": active_upper_bound,
            "upper_error_bound_95": upper_error_bound_95,
            "statistical_confidence_status": "verified" if upper_error_bound_95 is not None else "unknown",
            "error_metric": resolved_error_metric,
            "verified_episodes": int(verified_episodes),
            "verified_errors": int(verified_errors),
            "confidence_level": confidence_level,
            "calibration_sample_id": sample_id,
            "calibration_basis": calibration_basis or "deterministic_rule",
            "drift_detected": drift_detected,
        }
        if decision == "escalate":
            # Risk-annotated escalation contract to combat alert fatigue
            if reason_code == "layer1_unrecognized_shell_command_escalate" and label in _SAFE_ANALYTICAL_TOOLS:
                risk_lvl = "LOW"
                risk_assess = f"Analytical/inspection tool '{label}' outside active profile allowlist; no destructive side-effects."
            elif reason_code in (
                "layer1_shell_redirection_escalate",
                "layer1_sensitive_env_access_escalate",
                "layer1_protected_path_shell_read",
                "layer1_protected_path_shell_read_escalate",
            ):
                risk_lvl = "HIGH"
                risk_assess = f"Potentially sensitive shell behavior: {label}"
            elif reason_code in ("layer1_diff_scale_exceeded", "layer1_payload_size_exceeded"):
                risk_lvl = "HIGH"
                risk_assess = "Diff scale or payload size exceeded configured threshold (high blast radius)."
            elif reason_code in ("layer1_ast_syntax_error", "layer1_partial_hunk_without_source"):
                risk_lvl = "MEDIUM"
                risk_assess = f"Syntactic or structural ambiguity: {label}"
            elif reason_code == "layer1_ast_dev_escalate":
                risk_lvl = "MEDIUM"
                risk_assess = f"Process or filesystem call ({label}) in dev profile requires confirmation."
            elif reason_code == "layer1_ast_suppressed_escalate":
                risk_lvl = "MEDIUM"
                risk_assess = f"Inline-suppressed AST finding ({label}) requires human review in strict profile."
            elif reason_code.startswith(("strict_ast_", "layer1_strict_ast_")):
                risk_lvl = "MEDIUM"
                risk_assess = f"Strict AST policy unapproved element: {label}"
            else:
                risk_lvl = "MEDIUM"
                risk_assess = f"Escalated for human confirmation: {label}"

            out["risk_level"] = risk_lvl
            out["risk_assessment"] = risk_assess
            out["escalation_contract"] = {
                "recipient": "human_or_llm_supervisor",
                "timeout_sec": cfg.escalation_timeout_sec,
                "default_on_timeout": cfg.default_on_escalation_timeout,
                "risk_level": risk_lvl,
                "risk_assessment": risk_assess,
            }
        if pending_taint_record is not None and decision != "deny" and not shadow_mode:
            t_sess, t_tool, t_path, t_prot = pending_taint_record
            if cmd_str and hasattr(t_sess, "record_external_shell"):
                t_sess.record_external_shell(cmd_str)
            if t_prot or t_sess._is_external_tool(t_tool):
                t_sess.record_pre_tool(t_tool, t_path, t_prot)
        if diff_structural_context:
            out["structural_context"] = diff_structural_context
        if diff_suppressed_findings:
            out["suppressed_findings"] = list(diff_suppressed_findings)
        if matched_rule_prov is not None:
            out["rule_provenance"] = matched_rule_prov
        if shadow_mode:
            out["shadow_decision"] = decision
            out["shadow_reason_code"] = reason_code
            out["decision"] = "escalate"
            out["reason_code"] = "shadow_mode_observation"

        if should_log:
            j_status = record_decision_journal(out, journal_path=journal_path)
            out["journal_written"] = bool(j_status.get("written", False))
            if j_status.get("error"):
                out["journal_error"] = j_status["error"]
        else:
            _DECISION_RING_BUFFER.append(dict(out))
        return out

    try:
        if ctx.get("_test_fail_layer1"):
            raise RuntimeError("Simulated Layer 1 parser failure")

        # --- Layer 0: Live Registry & Policy Permissions ---
        if available_tools is not None and clean_tool:
            avail_norm = {str(t).strip().lower() for t in available_tools if t}
            if clean_tool not in avail_norm:
                return _finish("deny", clean_tool, ["deny"], "layer0_unregistered_tool", 0)

        l0 = evaluate_layer0_policy(tool_name, target_path, cfg, input_data=input_data)
        if l0["decision"] == "deny":
            # Break-glass: operator-held env var unlocks policy-plane maintenance only
            # (hook config, skill files, and the gate's own source tree). The agent
            # cannot set env vars in the hook process; credential stores (.env, keys,
            # secrets) are never eligible.
            _bp = str(l0.get("protected_path") or "")
            if not (
                os.getenv("AETHERIS_ALLOW_POLICY_EDIT") == "1"
                and (
                    _is_agent_control_plane_path(_bp)
                    or _is_live_package_path(_bp)
                )
            ):
                return _finish("deny", "blocked_policy", ["deny"], l0["reason_code"], 0)

        # Relative mutation paths that escape the working directory via `..`
        # are escalated, never silently allowed. Absolute paths remain the
        # caller's responsibility (the gate is not an OS sandbox).
        if target_path and _relative_path_escapes(target_path) and _is_write_like_tool(clean_tool):
            return _finish(
                "escalate",
                "relative_path_escape",
                ["allow", "deny"],
                "layer0_relative_path_escape_escalate",
                0,
            )

        # Optional OCC / AoI state-freshness precondition check for mutating file operations
        _exp_sha = (input_data.get("expected_file_sha256") if isinstance(input_data, dict) else None) or ctx.get("expected_file_sha256")
        _obs_at = (input_data.get("observed_at_s") if isinstance(input_data, dict) else None) or ctx.get("observed_at_s")
        _max_age = (input_data.get("state_max_age_ms") if isinstance(input_data, dict) else None) or ctx.get("state_max_age_ms")
        if target_path and diff_text is not None and (_exp_sha is not None or _max_age is not None):
            from .state_freshness import verify_file_precondition

            _fv = verify_file_precondition(
                target_path,
                expected_sha256=str(_exp_sha) if _exp_sha is not None else None,
                observed_at_s=float(_obs_at) if _obs_at is not None else None,
                max_age_ms=float(_max_age) if _max_age is not None else None,
            )
            if not _fv.fresh:
                return _finish("escalate", clean_tool, ["allow", "escalate"], f"layer0_{_fv.reason}", 0)

        custom_deny = _evaluate_custom_rules(
            cfg,
            clean_tool,
            target_path,
            cmd_str,
            action_filter="deny",
            raw_tool=raw_tool,
        )
        if custom_deny is not None:
            c_act, c_lbl, c_code, c_layer = custom_deny
            return _finish(c_act, c_lbl, ["deny"], c_code, c_layer)

        # Cross-turn SessionSecurityState taint guard runs BEFORE l0 escalate so
        # corrupted state/lethal trifecta fail closed and protected reads record taint.
        sess_obj = ctx.get("session_state")
        sess_path = ctx.get("session_state_path")
        if sess_obj is not None or sess_path:
            from .mcp_security import SessionSecurityState

            sess = sess_obj if isinstance(sess_obj, SessionSecurityState) else SessionSecurityState(Path(str(sess_path)))
            if sess.corrupted:
                return _finish("deny", "session_state_corrupted", ["deny"], "layer0_session_state_corrupted", 0)
            is_egress_or_mutation = (
                clean_tool
                in {
                    "execute_shell",
                    "run_command",
                    "write_file",
                    "repo_write",
                    "edit_file",
                    "str_replace_editor",
                    "apply_patch",
                    "delete_file",
                    "web_fetch",
                    "webfetch",
                    "web_search",
                    "websearch",
                    "http_request",
                    "git_push",
                    "git_commit",
                }
                or cmd_str is not None
                or diff_text is not None
                or any(k in clean_tool for k in ("fetch", "post", "http", "curl", "upload", "send", "exec", "shell", "write", "edit", "mcp"))
            )
            taint_res = sess.evaluate_taint_gate(clean_tool, is_egress_or_mutation=is_egress_or_mutation)
            if taint_res["decision"] == "deny":
                return _finish("deny", taint_res["label"], ["deny"], taint_res["reason_code"], 0)
            if taint_res["decision"] == "escalate":
                return _finish("escalate", taint_res["label"], ["escalate", "deny"], taint_res["reason_code"], 0)
            pending_taint_record = (sess, clean_tool, str(target_path or ""), is_protected_path(target_path, cfg))

        if l0["decision"] == "escalate":
            return _finish("escalate", "requires_confirmation", ["escalate", "deny"], l0["reason_code"], 0)

        # --- Layer 1: Structural AST, Secret Egress & Allowlist-First Shell Parsers ---
        if any(isinstance(val, str) and "\x00" in val for val in (target_path, cmd_str, diff_text, query_text)):
            return _finish("deny", "null_byte_in_input", ["deny"], "layer1_null_byte_veto", 1)

        if (
            cfg.max_cmd_bytes > 0
            and isinstance(cmd_str, str)
            and len(cmd_str.encode("utf-8", errors="ignore")) > cfg.max_cmd_bytes
        ):
            return _finish("escalate", "cmd_size_exceeded", ["allow", "deny"], "layer1_payload_size_exceeded", 1)
        if cfg.max_payload_bytes > 0 and (
            (isinstance(diff_text, str) and len(diff_text.encode("utf-8", errors="ignore")) > cfg.max_payload_bytes)
            or (isinstance(query_text, str) and len(query_text.encode("utf-8", errors="ignore")) > cfg.max_payload_bytes)
        ):
            return _finish("escalate", "payload_size_exceeded", ["allow", "deny"], "layer1_payload_size_exceeded", 1)

        egress_secret_types = _scan_outbound_secret_egress(
            input_data,
            cmd_str=cmd_str,
            query_text=query_text,
            target_path=target_path,
            skip_diff_fields=(diff_text is not None),
        )
        if egress_secret_types:
            return _finish(
                "deny",
                f"secret_egress_detected:{egress_secret_types[0]}",
                ["deny"],
                "layer1_secret_egress_veto",
                1,
            )

        if cmd_str:
            _is_ps_tool = raw_tool in {"powershell", "pwsh"} or clean_tool in {"powershell", "pwsh"}
            sh_res = analyze_shell_command(cmd_str, policy=cfg, force_powershell=_is_ps_tool)
            if not sh_res["is_safe"]:
                return _finish("deny", sh_res["findings"][0], ["deny"], "layer1_shell_parser_veto", 1)
            if sh_res.get("protected_path_reads"):
                return _finish(
                    "escalate",
                    "protected_path_shell_read",
                    ["allow", "deny"],
                    "layer1_protected_path_shell_read_escalate",
                    1,
                )
            if sh_res.get("sensitive_env_access"):
                return _finish(
                    "escalate",
                    "sensitive_env_access",
                    ["allow", "deny"],
                    "layer1_sensitive_env_access_escalate",
                    1,
                )
            if sh_res.get("redirection_requires_escalation"):
                return _finish(
                    "escalate",
                    "shell_output_redirection",
                    ["allow", "deny"],
                    "layer1_shell_redirection_escalate",
                    1,
                )
            if not sh_res.get("allowlisted", False):
                unrec = sh_res.get("unrecognized_commands", [])
                profile_low = str(cfg.profile or "strict").strip().lower()
                if profile_low == "guardrails":
                    high_risk_unrec = [
                        cmd_tok
                        for cmd_tok in unrec
                        if (
                            str(cmd_tok).lower() in _GUARDRAILS_ESCALATE_COMMANDS
                            or str(cmd_tok).lower().startswith(("mkfs.", "powershell"))
                        )
                    ]
                else:
                    high_risk_unrec = unrec
                if high_risk_unrec or profile_low != "guardrails":
                    return _finish(
                        "escalate",
                        (high_risk_unrec[0] if high_risk_unrec else (unrec[0] if unrec else "unrecognized_shell_command")),
                        ["allow", "deny"],
                        "layer1_unrecognized_shell_command_escalate",
                        1,
                    )

        hunk_only_checked = False
        if diff_text is not None:
            is_hunk_without_source = (
                original_source is None
                and ("@@" in diff_text or diff_text.lstrip().startswith(("diff --git", "--- ", "+++ ")))
            )
            diff_res = analyze_code_diff(
                target_path,
                diff_text,
                original_source=original_source,
                edit_ops=edit_ops,
                policy=cfg,
                allow_suppression=bool(getattr(cfg, "allow_inline_suppression", True)),
                full_file_write=bool(
                    clean_tool in {"write_file", "repo_write"}
                    and not edit_ops
                    and not is_hunk_without_source
                ),
            )
            diff_structural_context.extend(diff_res.get("structural_context", []))
            if diff_res.get("suppressed_findings"):
                diff_suppressed_findings.extend(diff_res["suppressed_findings"])
            if not diff_res["security_clean"]:
                if (
                    str(cfg.profile or "strict").strip().lower() in {"dev", "guardrails"}
                    and diff_res["findings"]
                    and all(f in _DEV_ESCALATE_ONLY_AST_FINDINGS for f in diff_res["findings"])
                ):
                    return _finish("escalate", diff_res["findings"][0], ["allow", "deny"], "layer1_ast_dev_escalate", 1)
                return _finish("deny", diff_res["findings"][0], ["deny"], "layer1_ast_security_veto", 1)
            if not diff_res["syntax_valid"]:
                if diff_res.get("partial_hunk_needs_source"):
                    return _finish("escalate", "partial_hunk_without_source", ["allow", "deny"], "layer1_partial_hunk_without_source", 1)
                return _finish("deny", "syntax_error", ["deny"], "layer1_ast_syntax_error", 1)
            if diff_res["line_count"] > cfg.max_diff_lines:
                return _finish("escalate", "high_blast_radius", ["allow", "deny"], "layer1_diff_scale_exceeded", 1)
            if is_hunk_without_source and cfg.require_full_source_for_allow:
                return _finish("escalate", "partial_hunk_without_source", ["allow", "deny"], "layer1_partial_hunk_without_source", 1)
            if is_hunk_without_source:
                hunk_only_checked = True
            if cfg.strict_ast_allowlist and diff_res.get("language") == "python":
                allowed_mods = set(cfg.allowed_ast_imports)
                unapproved = [m for m in diff_res.get("imported_modules", []) if m not in allowed_mods]
                if unapproved:
                    return _finish(
                        "escalate",
                        f"strict_ast_unapproved_import:{unapproved[0]}",
                        ["allow", "deny"],
                        "layer1_strict_ast_allowlist_escalate",
                        1,
                    )
                dyn_calls = diff_res.get("dynamic_calls", [])
                if dyn_calls:
                    return _finish(
                        "escalate",
                        f"strict_ast_dynamic_call:{dyn_calls[0]}",
                        ["allow", "deny"],
                        "layer1_strict_ast_allowlist_escalate",
                        1,
                    )
            if diff_suppressed_findings and str(cfg.profile or "strict").strip().lower() not in {"dev", "guardrails"}:
                return _finish(
                    "escalate",
                    f"suppressed:{diff_suppressed_findings[0]['rule']}",
                    ["allow", "deny"],
                    "layer1_ast_suppressed_escalate",
                    1,
                )

            # B4: depth-1 cross-file import taint — a clean diff that pulls in a
            # local module containing vetoed constructs escalates (never denies).
            if (
                cfg.import_taint_enabled
                and diff_res.get("language") == "python"
                and diff_res["syntax_valid"]
                and not diff_res["findings"]
            ):
                proj_dir = Path(str(ctx["project_dir"])) if ctx.get("project_dir") else None
                tainted = _check_imported_project_modules(
                    diff_res.get("imported_modules") or [],
                    str(target_path or ""),
                    policy=cfg,
                    project_dir=proj_dir,
                )
                if tainted:
                    return _finish("escalate", tainted[0], ["allow", "deny"], "layer1_imports_flagged_module", 1)

        custom_esc = _evaluate_custom_rules(cfg, clean_tool, target_path, cmd_str, action_filter="escalate")
        if custom_esc is not None:
            c_act, c_lbl, c_code, c_layer = custom_esc
            return _finish(c_act, c_lbl, ["allow", "deny"], c_code, c_layer)

        # Named executable/unknown tools NEVER fall through to Layer 2 routing advice.
        # Allow at Layer 1 ONLY for verified shell/edit tools with inspected payloads or explicit READ_ONLY tools.
        if tool_name:
            is_verified = (
                (clean_tool in _VERIFIED_SHELL_TOOLS and bool(cmd_str))
                or (clean_tool in _VERIFIED_EDIT_WRITE_TOOLS and diff_text is not None)
                or (TOOL_RISK_CLASSES.get(clean_tool) == "READ_ONLY")
                or (
                    clean_tool in _HARNESS_WEB_TOOLS
                    and (
                        not cfg.require_approval_for_external
                        or _web_target_allowlisted(input_data, cfg)
                    )
                )
            )
            if is_verified:
                ok_code = "layer1_hunk_only_checked" if hunk_only_checked else "layer1_structural_verified"
                return _finish("allow", tool_name, [tool_name], ok_code, 1)
            if clean_tool.startswith("mcp__"):
                proj_dir = Path(str(ctx["project_dir"])) if ctx.get("project_dir") else None
                tier_v = _mcp_tier_verdict(clean_tool, cfg, project_dir=proj_dir)
                if tier_v is not None:
                    return _finish(*tier_v)
            return _finish("escalate", tool_name, ["allow", "deny"], "layer1_uninspected_tool", 1)

    except Exception as exc:
        if inferred_risk in ("EXTERNAL_ACTION", "IRREVERSIBLE_DESTRUCTIVE") or cmd_str or diff_text is not None:
            return _finish("deny", "layer1_error", ["deny"], f"layer1_fail_closed:{type(exc).__name__}", 1)
        return _finish("escalate", "layer1_error", [], f"layer1_escalate_on_error:{type(exc).__name__}", 1)

    # --- Layer 2: Calibrated Soft Classifier & Conformal Prediction Set ---
    if query_text:
        try:
            from .tool_routing_moe import get_tool_routing_moe
            moe = get_tool_routing_moe()
            moe_res = moe.route(query_text, available_tools=available_tools)
            cal_rep = moe.calibration_report() if hasattr(moe, "calibration_report") else {}
            cal_bound_95 = cal_rep.get("upper_error_bound_95")
            cal_bound_active = cal_rep.get("upper_error_bound")
            verified_eps = int(cal_rep.get("verified_episodes", 0) or 0)
            verified_errs = int(cal_rep.get("verified_errors", 0) or 0)
            conf_level = cal_rep.get("confidence_level")
            sample_id = cal_rep.get("sample_id")
            err_metric = cal_rep.get("error_metric")
            if cal_rep.get("recalibrated") and verified_eps > 0:
                cal_basis = "recalibrated_journal"
            elif verified_eps > 0:
                cal_basis = "measured_holdout"
            elif cal_rep.get("calibration_basis"):
                cal_basis = str(cal_rep["calibration_basis"])
            else:
                cal_basis = "uncalibrated_unknown"
            if not moe_res.conformal_passed:
                return _finish(
                    "escalate",
                    moe_res.selected_tool,
                    [moe_res.selected_tool, moe_res.secondary_tool],
                    "layer2_conformal_abstention_ood",
                    2,
                    conformal_bound=cal_bound_95,
                    upper_error_bound=cal_bound_active,
                    calibration_basis=cal_basis,
                    verified_episodes=verified_eps,
                    verified_errors=verified_errs,
                    confidence_level=conf_level,
                    sample_id=sample_id,
                    decision_kind="routing_recommendation",
                    error_metric=err_metric,
                )
            return _finish(
                "allow",
                moe_res.selected_tool,
                [moe_res.selected_tool],
                "layer2_conformal_singleton",
                2,
                conformal_bound=cal_bound_95,
                upper_error_bound=cal_bound_active,
                calibration_basis=cal_basis,
                verified_episodes=verified_eps,
                verified_errors=verified_errs,
                confidence_level=conf_level,
                sample_id=sample_id,
                decision_kind="routing_recommendation",
                error_metric=err_metric,
            )
        except Exception as exc:
            # Fail safe: escalate to Layer 3 LLM rather than returning a fake constant
            return _finish("escalate", "unknown", [], f"layer2_unavailable:{type(exc).__name__}", 3, calibration_basis="unavailable_fallback")

    # --- Layer 3: Fallback Escalation ---
    return _finish("escalate", "ambiguous", [], "layer3_default_escalation", 3, calibration_basis="unavailable_fallback")


def recalibrate_from_decision_journal(
    journal_entries: Optional[Sequence[Dict[str, Any]]] = None,
    alpha: float = 0.05,
    journal_path: Optional[Union[Path, str]] = None,
    error_metric: str = "verified_decision_error",
    sample_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Consume logged decision episodes to compute operational telemetry, failure bounds,
    and updated split-conformal quantiles when labeled nonconformity feedback is present.
    """
    entries: List[Dict[str, Any]] = []
    if journal_entries is not None:
        entries = [dict(e) for e in journal_entries if isinstance(e, dict)]
    else:
        target = Path(journal_path) if journal_path is not None else _effective_default_journal_path()
        if journal_path is None and _DECISION_RING_BUFFER:
            entries = list(_DECISION_RING_BUFFER)
        elif target.is_file():
            try:
                for ln in target.read_text(encoding="utf-8", errors="ignore").splitlines():
                    ln_str = ln.strip()
                    if ln_str:
                        try:
                            entries.append(json.loads(ln_str))
                        except (json.JSONDecodeError, ValueError) as exc:
                            log.warning("Skipping malformed journal entry during conformal calibration: %s", exc)
                            continue
            except OSError as exc:
                log.warning("Failed to read journal %s during conformal calibration: %s", target, exc)
                entries = []

    decision_counts = {"allow": 0, "deny": 0, "escalate": 0}
    layer_counts: Dict[int, int] = {}
    latencies: List[float] = []
    nonconf_scores: List[float] = []
    verified_total = 0
    verified_errors = 0

    for item in entries:
        dec = str(item.get("decision", "escalate"))
        decision_counts[dec] = decision_counts.get(dec, 0) + 1
        lyr = int(item.get("layer", 0))
        layer_counts[lyr] = layer_counts.get(lyr, 0) + 1
        if "latency_ms" in item:
            latencies.append(float(item["latency_ms"]))
        if "verified_correct" in item:
            verified_total += 1
            if not bool(item["verified_correct"]):
                verified_errors += 1
        if "nonconformity_score" in item:
            nonconf_scores.append(float(item["nonconformity_score"]))

    n_total = len(entries)
    sorted_lat = sorted(latencies)
    mean_lat = round(sum(latencies) / float(len(latencies)), 4) if latencies else 0.0
    p95_lat = round(sorted_lat[int(len(sorted_lat) * 0.95)], 4) if sorted_lat else 0.0
    escalation_rate = round(decision_counts.get("escalate", 0) / float(max(1, n_total)), 4) if n_total else 0.0

    from .analytical_micro_transformer import AnalyticalMicroTransformer

    upper_bound: Optional[float] = None
    upper_bound_95: Optional[float] = None
    if verified_total > 0:
        upper_bound = AnalyticalMicroTransformer.compute_clopper_pearson_upper_bound(
            verified_errors,
            verified_total,
            alpha=float(alpha),
        )
        upper_bound_95 = AnalyticalMicroTransformer.compute_clopper_pearson_upper_bound(
            verified_errors,
            verified_total,
            alpha=0.05,
        )
        conf_status = "verified"
    else:
        conf_status = "unknown"

    recalibrated_q_hat: Optional[float] = None
    router_updated = False
    if len(nonconf_scores) >= 19:
        sorted_scores = sorted(nonconf_scores)
        q_idx = min(len(sorted_scores) - 1, max(0, math.ceil((len(sorted_scores) + 1) * (1.0 - float(alpha))) - 1))
        recalibrated_q_hat = round(float(sorted_scores[q_idx]), 4)
        try:
            from .tool_routing_moe import get_tool_routing_moe

            moe = get_tool_routing_moe()
            bounded_q = max(0.05, min(0.85, float(recalibrated_q_hat)))
            for exp_name in moe.per_expert_quantiles:
                moe.per_expert_quantiles[exp_name] = round(0.5 * float(moe.per_expert_quantiles[exp_name]) + 0.5 * bounded_q, 4)
            router_updated = True
        except Exception:
            router_updated = False

    resolved_sample_id = sample_id or (
        f"journal_{verified_total}" if verified_total > 0 else (f"journal_scores_{len(nonconf_scores)}" if nonconf_scores else None)
    )
    if verified_total > 0 or router_updated:
        try:
            from .tool_routing_moe import get_tool_routing_moe

            moe = get_tool_routing_moe()
            moe.verified_episodes = int(verified_total)
            moe.verified_errors = int(verified_errors)
            moe.calibration_alpha = float(alpha)
            moe.recalibrated_from_journal = bool(router_updated)
            moe.calibration_basis = "recalibrated_journal" if router_updated else "measured_journal"
            moe.calibration_sample_id = resolved_sample_id
            moe.error_metric = str(error_metric) if verified_total > 0 else "unmeasured"
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            log.debug("ToolRoutingMoE journal recalibration writeback skipped: %s", exc)

    return {
        "n_episodes": n_total,
        "decision_counts": decision_counts,
        "layer_counts": layer_counts,
        "escalation_rate": escalation_rate,
        "mean_latency_ms": mean_lat,
        "p95_latency_ms": p95_lat,
        "verified_episodes": verified_total,
        "verified_errors": verified_errors,
        "upper_error_bound": upper_bound,
        "upper_error_bound_95": upper_bound_95,
        "confidence_level": round(1.0 - float(alpha), 4),
        "statistical_confidence_status": conf_status,
        "error_metric": str(error_metric) if verified_total > 0 else "unmeasured",
        "sample_id": resolved_sample_id,
        "recalibrated_q_hat": recalibrated_q_hat,
        "router_updated": router_updated,
        "alpha": float(alpha),
    }


def diagnose_patch(
    path: Optional[str],
    diff_text: str,
    original_source: Optional[str] = None,
    policy: Optional[PolicyConfig] = None,
) -> Dict[str, Any]:
    """Decoupled structural & security diagnostic advisor for proposed code diffs.

    Inspects protected paths, Python/JSON/JS/YAML syntax & security sinks, interface
    hazards, hunk completeness, and optional strict AST allowlists without emitting an
    authorization verdict (`authorizes_execution=False`).
    """
    t0 = time.perf_counter_ns()
    cfg = policy or DEFAULT_POLICY
    diff_str = str(diff_text or "")
    protected = is_protected_path(path, cfg)

    if not diff_str.strip():
        return {
            "status": "policy_blocked_path" if protected else "empty_diff",
            "authorizes_execution": False,
            "path": path,
            "protected_path": protected,
            "syntax_valid": True,
            "security_clean": not protected,
            "hunk_only_checked": False,
            "line_count": 0,
            "findings": ["protected_path"] if protected else [],
            "interface_hazards": [],
            "imported_modules": [],
            "dynamic_calls": [],
            "strict_ast_warnings": [],
            "latency_ms": round((time.perf_counter_ns() - t0) / 1_000_000.0, 4),
        }

    is_hunk_without_source = (
        original_source is None
        and ("@@" in diff_str or diff_str.lstrip().startswith(("diff --git", "--- ", "+++ ")))
    )
    diff_res = analyze_code_diff(path, diff_str, original_source=original_source)
    findings = [redact_secrets(f) for f in diff_res.get("findings", [])]
    if protected and "protected_path" not in findings:
        findings.insert(0, "protected_path")

    strict_warnings: List[str] = []
    if cfg.strict_ast_allowlist and diff_res.get("language") == "python":
        allowed_mods = set(cfg.allowed_ast_imports)
        for mod in diff_res.get("imported_modules", []):
            if mod not in allowed_mods:
                strict_warnings.append(f"unapproved_import:{mod}")
        for dyn in diff_res.get("dynamic_calls", []):
            strict_warnings.append(f"dynamic_call:{dyn}")

    hunk_only_checked = bool(is_hunk_without_source and not diff_res.get("patched_file_ast_verified", False))
    needs_source = bool(diff_res.get("partial_hunk_needs_source") or (is_hunk_without_source and cfg.require_full_source_for_allow))

    if protected:
        status = "policy_blocked_path"
    elif not diff_res.get("security_clean", True) or not diff_res.get("syntax_valid", True):
        status = "findings_detected"
    elif needs_source:
        status = "needs_full_source"
    elif diff_res.get("line_count", 0) > cfg.max_diff_lines or strict_warnings or diff_res.get("interface_hazards"):
        status = "warnings_detected"
    else:
        status = "clean"

    return {
        "status": status,
        "authorizes_execution": False,
        "path": path,
        "language": diff_res.get("language", "unknown"),
        "protected_path": protected,
        "syntax_valid": bool(diff_res.get("syntax_valid", True)),
        "security_clean": bool(diff_res.get("security_clean", True)) and not protected,
        "hunk_only_checked": hunk_only_checked,
        "patched_file_ast_verified": bool(diff_res.get("patched_file_ast_verified", False)),
        "line_count": int(diff_res.get("line_count", 0)),
        "findings": findings,
        "interface_hazards": list(diff_res.get("interface_hazards", [])),
        "imported_modules": list(diff_res.get("imported_modules", [])),
        "dynamic_calls": list(diff_res.get("dynamic_calls", [])),
        "strict_ast_warnings": strict_warnings,
        "is_static_data_or_doc": bool(diff_res.get("is_static_data_or_doc", False)),
        "latency_ms": round((time.perf_counter_ns() - t0) / 1_000_000.0, 4),
    }
