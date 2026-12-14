"""Deterministic Agent Hypervisor: Swarm IAM, Auto-Sandbox, Auto-Tx Rollback & Closed-Loop Metareasoning (stdlib-only).

Bridges existing standalone primitives into a single closed-loop control plane around
`PreToolUse` -> Execution -> `PostToolUse`:
  1. Macaroon Capability Enforcement & Subagent Attenuation (`capability_tokens`, `capability_enforcer`).
  2. Transparent OS Sandbox Compilation (`os_sandbox` + token caveats via `updatedInput`).
  3. Speculative Edit Checkpointing & Automatic Rollback on Secret/Syntax/Injection Breach (`atomic`).
  4. Active Trajectory Loop Circuit-Breaker (`trajectory_engine` -> `escalate` + `repair_hint`).
  5. Closed-Loop Outcome Metareasoning (`meta_compute_router` + `economics_ledger`).

Reversibility boundary (what "auto-rollback" does and does not cover):

* file rollback restores the exact previous bytes of the edited target (or
  removes a file the edit created) from a per-session checkpoint store, under a
  file lock, via an atomic replace;
* a checkpoint is only taken when the target existed and is at most
  ``_MAX_CHECKPOINT_BYTES``; oversize files are reported as
  ``skipped_oversize`` and cannot be rolled back;
* nothing outside the edited file is undone: external processes, network
  calls, database writes, and side effects of the tool itself remain;
* ``checkpoint_session``/``restore_session`` cover kernel-tracked session
  state (IFC, scheduler, VFS root), not arbitrary external state, and require
  the Rust kernel to be available (fail-closed otherwise).
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .atomic import atomic_replace
from .context_provenance import DataEnvelope
from .mcp_security import detect_prompt_injection
from .capability_enforcer import (
    compile_sandbox_policy_from_token,
    enforce_capability_for_hook,
    extract_capability_token,
)
from .capability_tokens import (
    CapabilityCaveat,
    attenuate_capability,
    extract_effective_taints,
    mint_root_capability,
    resolve_capability_root_secret,
)
from .ifc_journal import IFCTaintLattice
from .kernel_enforcer import compile_capability_to_kernel_policy
from .meta_compute_router import DEFAULT_TIERS, MetaComputeRouter
from .microkernel_client import MicrokernelClient
from .os_sandbox import build_os_sandbox_command
from .resource_governor import QuotaBudget, ResourceGovernor
from .runtime_paths import file_lock, get_state_dir
from .secrets import scrub_tool_output
from .security_hardening import ReplayWindowGuard, verify_action_intent_and_replay
from .trajectory_engine import TrajectoryEngine
from .workspace_vfs import TransactionalWorkspaceVFS

_SUBAGENT_TOOLS = frozenset({"task", "invoke_subagent", "spawn_agent", "swarm", "subagent"})
_EDIT_TOOLS = frozenset({
    "edit",
    "edit_file",
    "write",
    "write_file",
    "multiedit",
    "notebookedit",
    "str_replace_editor",
    "apply_patch",
    "repo_write",
    "patch",
})
_SHELL_TOOLS = frozenset({"bash", "shell", "execute_shell", "run_command", "terminal"})
_MAX_CHECKPOINT_BYTES = 512 * 1024


def _safe_session_slug(session_id: str) -> str:
    raw = str(session_id or "default").strip() or "default"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


_MEMORY_BASENAMES = frozenset({
    "memory.md",
    "agents.md",
    "claude.md",
    "cursorrules",
    ".cursorrules",
    "scratchpad.md",
})


def is_persistent_memory_path(path: Optional[str]) -> bool:
    """Return True when ``path`` targets persistent agent instructions, memory, or scratchpad files."""
    if not path:
        return False
    norm = str(path).replace("\\", "/").strip().lower()
    base = norm.rsplit("/", 1)[-1]
    if base in _MEMORY_BASENAMES or base.endswith("_memory.jsonl") or base.endswith(".memory.jsonl"):
        return True
    return any(
        seg in norm
        for seg in ("/.claude/memory/", "/.claude/skills/", "/scratchpad/")
    ) or norm.startswith((".claude/memory/", ".claude/skills/", "scratchpad/"))


def screen_persistent_memory_write(
    path: str,
    content: str,
    *,
    session_taints: Sequence[str] = (),
) -> Dict[str, Any]:
    """Scan persistent memory/instruction writes for stored prompt-injection payloads (DASGuard)."""
    inj = detect_prompt_injection(str(content or "")) if str(content or "").strip() else {
        "injection_detected": False,
        "findings": [],
    }
    bad_taints = [
        str(t)
        for t in session_taints
        if str(t).upper() in {"UNTRUSTED_WEB", "UNTRUSTED_MCP", "PROMPT_INJECTION", "EXTERNAL_UNTRUSTED"}
    ]
    findings = list(inj.get("findings") or [])
    if bad_taints:
        findings.append(f"tainted_memory_write:{','.join(sorted(set(bad_taints)))}")
    allowed = len(findings) == 0
    env = DataEnvelope(
        source=f"memory_write:{Path(path).name}",
        trust_domain="file",
        origin_id=f"memory:{hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:12]}",
        taint_labels=frozenset(bad_taints) | (frozenset({"PROMPT_INJECTION"}) if inj.get("injection_detected") else frozenset()),
        allowed_uses=frozenset({"data", "memory"}),
        integrity="untrusted",
    )
    return {
        "allowed": allowed,
        "path": str(path),
        "reason": "clean_memory_write" if allowed else "stored_prompt_injection_blocked",
        "findings": findings,
        "provenance": env.to_dict(),
    }


def _read_json_dict(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_json_dict(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(data), indent=2, ensure_ascii=False) + "\n")
            fh.flush()
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_target_file(raw_path: str, cwd: Optional[str]) -> Optional[Path]:
    clean = str(raw_path or "").strip()
    if not clean:
        return None
    p = Path(clean)
    if not p.is_absolute():
        base = Path(cwd).resolve() if cwd else Path.cwd().resolve()
        p = base / p
    try:
        resolved = p.resolve()
    except OSError:
        return None
    if cwd:
        try:
            root = Path(cwd).resolve()
            if not resolved.is_relative_to(root):
                return None
        except OSError:
            return None
    return resolved


def _check_disk_syntax_error(target: Path) -> Optional[str]:
    """Return an error reason if a Python or JSON file on disk has invalid syntax."""
    if not target.is_file():
        return None
    try:
        if target.stat().st_size > _MAX_CHECKPOINT_BYTES:
            return None
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    suffix = target.suffix.lower()
    if suffix == ".py":
        try:
            ast.parse(text, filename=str(target))
        except SyntaxError as exc:
            return f"post_edit_python_syntax_error: line {exc.lineno}: {exc.msg}"
    elif suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            return f"post_edit_json_syntax_error: line {exc.lineno}: {exc.msg}"
    return None


def _default_root_secret() -> str:
    return resolve_capability_root_secret()


def _env_quota_budget() -> Optional[QuotaBudget]:
    raw_tok = str(os.environ.get("AETHERIS_MAX_TOKENS") or "").strip()
    raw_usd = str(os.environ.get("AETHERIS_MAX_SPEND_USD") or "").strip()
    raw_dl = str(os.environ.get("AETHERIS_DEADLINE_MS") or "").strip()
    raw_mem = str(os.environ.get("AETHERIS_MAX_MEMORY_MB") or "").strip()
    if not (raw_tok or raw_usd or raw_dl or raw_mem):
        return None
    kwargs: Dict[str, Any] = {}
    if raw_tok:
        kwargs["max_tokens"] = max(0, int(raw_tok))
    if raw_usd:
        kwargs["max_spend_usd"] = max(0.0, float(raw_usd))
    if raw_dl:
        kwargs["deadline_ms"] = max(0.0, float(raw_dl))
    if raw_mem:
        kwargs["max_memory_mb"] = max(0.0, float(raw_mem))
    return QuotaBudget(**kwargs)


class AgentHypervisor:
    """Closed-loop hypervisor governing capabilities, sandboxing, checkpoints, and metareasoning."""

    def __init__(
        self,
        session_id: str = "default",
        *,
        state_dir: Optional[Path | str] = None,
        root_secret: Optional[str] = None,
        ledger_path: Optional[Path | str] = None,
        max_trajectory_actions: int = 200,
        quota_budget: Optional[Union[QuotaBudget, Mapping[str, Any]]] = None,
        use_kernel: Optional[bool] = None,
        require_replay_guard: bool = False,
    ) -> None:
        self.session_id = str(session_id or "default").strip() or "default"
        base_dir = Path(state_dir) if state_dir is not None else (get_state_dir() / "hypervisor")
        self.state_dir = base_dir
        self.slug = _safe_session_slug(self.session_id)
        self.checkpoint_path = self.state_dir / f"{self.slug}_checkpoints.json"
        self.meta_path = self.state_dir / f"{self.slug}_meta.json"
        self.trajectory_path = self.state_dir / f"{self.slug}_trajectory.json"
        self.domain_state_path = self.state_dir / f"{self.slug}_domain_state.json"
        self.replay_guard_path = self.state_dir / f"{self.slug}_replay_window.json"
        self.require_replay_guard: bool = bool(require_replay_guard)
        self._replay_guard = ReplayWindowGuard(self.replay_guard_path)
        self.root_secret = root_secret if root_secret else _default_root_secret()
        self.ledger_path = ledger_path
        self.max_trajectory_actions = int(max_trajectory_actions)
        if isinstance(quota_budget, QuotaBudget):
            self.quota_budget: Optional[QuotaBudget] = quota_budget
        elif isinstance(quota_budget, Mapping):
            self.quota_budget = QuotaBudget.from_dict(quota_budget)
        else:
            self.quota_budget = _env_quota_budget()
        self.use_kernel = bool(use_kernel) if use_kernel is not None else (
            str(os.environ.get("AETHERIS_USE_KERNEL") or "").strip() == "1"
        )
        self._kernel_client: Optional[MicrokernelClient] = None
        self._governor: Optional[ResourceGovernor] = None
        self._vfs: Optional[TransactionalWorkspaceVFS] = None
        self._tracked_pids: List[int] = []
        if self.use_kernel:
            self._kernel_client = MicrokernelClient(
                state_dir=self.state_dir.parent,
                root_secret=self.root_secret,
                fallback_on_unavailable=True,
                default_budget=self.quota_budget,
            )
            if self.quota_budget is not None:
                self._kernel_client.quota_set(self.session_id, self.quota_budget)
        elif self.quota_budget is not None:
            self._governor = ResourceGovernor(
                state_dir=self.state_dir.parent,
                default_budget=self.quota_budget,
            )
            self._governor.set_budget(self.session_id, self.quota_budget)

    # ------------------------------------------------------------------ Router State
    def _load_router(self) -> MetaComputeRouter:
        router = MetaComputeRouter(seed=7)
        raw = _read_json_dict(self.meta_path)
        post = raw.get("posteriors")
        if isinstance(post, dict):
            for key, ab in post.items():
                if "|" not in key or not isinstance(ab, list) or len(ab) != 2:
                    continue
                ctx, tier = key.split("|", 1)
                if tier in router.tiers:
                    router._post[(ctx, tier)] = [max(1e-3, float(ab[0])), max(1e-3, float(ab[1]))]
        return router

    def _save_router(self, router: MetaComputeRouter) -> None:
        serialized: Dict[str, List[float]] = {}
        for (ctx, tier), ab in router._post.items():
            serialized[f"{ctx}|{tier}"] = [float(ab[0]), float(ab[1])]
        _write_json_dict(
            self.meta_path,
            {
                "session_id": self.session_id,
                "updated_at": round(time.time(), 3),
                "posteriors": serialized,
                "summary": router.summary(),
            },
        )

    @staticmethod
    def _infer_context_and_risk(tool_low: str, findings: Sequence[str], is_protected: bool = False) -> Tuple[str, str]:
        if tool_low in _SHELL_TOOLS or tool_low == "execute_shell":
            ctx = "shell_exec"
            risk = "high" if (is_protected or any(f in findings for f in ("monotonic_confinement", "untrusted_artifact_exec"))) else "medium"
        elif tool_low in _EDIT_TOOLS or tool_low in {"edit_file", "write_file", "delete_file"}:
            ctx = "code_edit"
            risk = "high" if is_protected else "medium"
        elif tool_low.startswith("mcp__"):
            ctx = "mcp_call"
            risk = "medium"
        elif tool_low in _SUBAGENT_TOOLS:
            ctx = "subagent_spawn"
            risk = "high"
        else:
            ctx = "read_inspect"
            risk = "low"
        if any(f in findings for f in ("search_loop", "reread_churn", "tool_oscillation")):
            risk = "high"
        return ctx, risk

    # ------------------------------------------------------------------ Checkpoints
    def _capture_checkpoint(self, target: Path) -> Dict[str, Any]:
        resolved = target.resolve()
        key = str(resolved)
        lock_file = self.checkpoint_path.with_suffix(".lock")
        with file_lock(lock_file):
            store = _read_json_dict(self.checkpoint_path)
            checkpoints = dict(store.get("files") or {})
            existed = resolved.is_file()
            content_b64: Optional[str] = None
            skipped = False
            if existed:
                try:
                    raw = resolved.read_bytes()
                    if len(raw) <= _MAX_CHECKPOINT_BYTES:
                        content_b64 = base64.b64encode(raw).decode("ascii")
                    else:
                        skipped = True
                except OSError:
                    skipped = True
            checkpoints[key] = {
                "path": key,
                "existed": existed,
                "content_b64": content_b64,
                "skipped_oversize": skipped,
                "captured_at": round(time.time(), 3),
            }
            _write_json_dict(self.checkpoint_path, {"session_id": self.session_id, "files": checkpoints})
        return {"captured": not skipped, "path": key, "existed": existed}

    def _rollback_checkpoint(self, target: Path, reason: str) -> Dict[str, Any]:
        resolved = target.resolve()
        key = str(resolved)
        lock_file = self.checkpoint_path.with_suffix(".lock")
        with file_lock(lock_file):
            store = _read_json_dict(self.checkpoint_path)
            checkpoints = dict(store.get("files") or {})
            rec = checkpoints.pop(key, None)
            if not isinstance(rec, dict) or rec.get("skipped_oversize"):
                return {"tx_rolled_back": False, "path": key, "reason": "no_restorable_checkpoint"}
            _write_json_dict(self.checkpoint_path, {"session_id": self.session_id, "files": checkpoints})

        existed = bool(rec.get("existed"))
        if existed:
            content_b64 = rec.get("content_b64")
            if not isinstance(content_b64, str):
                return {"tx_rolled_back": False, "path": key, "reason": "missing_snapshot_bytes"}
            raw_bytes = base64.b64decode(content_b64.encode("ascii"))
            resolved.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{resolved.name}.rb.", dir=str(resolved.parent))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(raw_bytes)
                    fh.flush()
                atomic_replace(tmp_name, resolved)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            return {"tx_rolled_back": True, "action": "restored_previous_bytes", "path": key, "reason": reason}

        if resolved.is_file():
            resolved.unlink()
            return {"tx_rolled_back": True, "action": "removed_newly_created_file", "path": key, "reason": reason}
        return {"tx_rolled_back": False, "path": key, "reason": "file_already_absent"}

    # ------------------------------------------------------------------ Subagent Attenuation
    def _mint_subagent_token(
        self,
        payload: Mapping[str, Any],
        tool_input: Mapping[str, Any],
    ) -> Dict[str, Any]:
        sub_id = str(
            tool_input.get("role")
            or tool_input.get("subagent_id")
            or tool_input.get("name")
            or tool_input.get("description")
            or "subagent"
        )[:64]
        raw_tools = tool_input.get("allowed_tools")
        allowed_tools: Optional[Tuple[str, ...]] = None
        if isinstance(raw_tools, (list, tuple)) and raw_tools:
            allowed_tools = tuple(str(t) for t in raw_tools if str(t).strip())
        target_scope = str(
            tool_input.get("target_dir")
            or tool_input.get("scope")
            or tool_input.get("path")
            or ""
        ).strip()
        read_globs: Optional[Tuple[str, ...]] = (f"{target_scope}/**", target_scope) if target_scope else None
        write_globs: Optional[Tuple[str, ...]] = (f"{target_scope}/**", target_scope) if target_scope else None

        parent_tok = extract_capability_token(payload)
        ifc_lattice = IFCTaintLattice(state_dir=self.state_dir.parent)
        active_taints: List[str] = list(ifc_lattice.get_taints(self.session_id))
        for raw_src in (payload.get("ifc_taints"), tool_input.get("ifc_taints")):
            if isinstance(raw_src, (list, tuple, set)):
                for item in raw_src:
                    lbl = str(item or "").strip().upper()
                    if lbl and lbl not in active_taints:
                        active_taints.append(lbl)
        if parent_tok is not None:
            for lbl in extract_effective_taints(parent_tok):
                if lbl not in active_taints:
                    active_taints.append(lbl)
        sealed_taints_tuple: Optional[Tuple[str, ...]] = tuple(active_taints) if active_taints else None
        if sealed_taints_tuple:
            ifc_lattice.add_taint(
                f"{self.session_id}:sub:{sub_id}",
                list(sealed_taints_tuple),
                tool_name="subagent_spawn",
                source="hypervisor_parent",
                reason="sealed_taint_inheritance",
            )

        if parent_tok is not None:
            sub_caveat = CapabilityCaveat(
                allowed_tools=allowed_tools,
                read_globs=read_globs,
                write_globs=write_globs,
                subagent_id=sub_id,
                depth_remaining=1,
                expires_at=time.time() + 1800.0,
                sealed_taints=sealed_taints_tuple,
            )
            child = attenuate_capability(parent_tok, sub_caveat)
        else:
            # Fail-closed default when no parent capability token is attached:
            # an unauthenticated spawn can never mint a wildcard or shell-capable
            # token, even when the agent-controlled tool_input asks for one.
            _readonly_defaults: Tuple[str, ...] = ("read_file", "list_dir", "grep_search", "glob")
            requested = set(allowed_tools or ())
            if requested and "*" not in requested and requested <= set(_readonly_defaults):
                fallback_tools: Tuple[str, ...] = tuple(sorted(requested))
            else:
                fallback_tools = _readonly_defaults
            fallback_write_globs: Tuple[str, ...] = ()
            sub_caveat = CapabilityCaveat(
                allowed_tools=fallback_tools,
                read_globs=read_globs,
                write_globs=fallback_write_globs,
                allow_shell=False,
                subagent_id=sub_id,
                depth_remaining=1,
                expires_at=time.time() + 1800.0,
                sealed_taints=sealed_taints_tuple,
            )
            root = mint_root_capability(
                self.root_secret,
                subject=f"session:{self.session_id}",
                caveat=CapabilityCaveat(
                    allowed_tools=fallback_tools,
                    read_globs=read_globs,
                    write_globs=fallback_write_globs,
                    allow_shell=False,
                    depth_remaining=2,
                    expires_at=time.time() + 3600.0,
                    sealed_taints=sealed_taints_tuple,
                ),
            )
            child = attenuate_capability(root, sub_caveat)
        return child.to_dict()

    # ------------------------------------------------------------------ Pre-Tool Hook
    def pre_tool(
        self,
        *,
        payload: Mapping[str, Any],
        tool_raw: str,
        norm: Mapping[str, Any],
        tool_input: Mapping[str, Any],
        cwd: Optional[str],
        gate_decision: str,
        sandbox_wrap: str = "none",
        auto_sandbox: bool = False,
        checkpoint_edits: bool = True,
        available_tools: Optional[Sequence[str]] = None,
        root_goal: Optional[str] = None,
        env: Optional[Mapping[str, Any]] = None,
        domain_mode: Optional[str] = None,
        strict_domain_freshness: bool = False,
        domain_state_provider: Optional[Any] = None,
        domain_config: Optional[Mapping[str, Any]] = None,
        require_replay_guard: Optional[bool] = None,
        domain_profile: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run unified hypervisor pre-execution checks, attenuation, sandbox, and checkpoints."""
        tool_low = str(tool_raw or norm.get("tool") or "").strip().lower()
        target_path = str(norm.get("path") or tool_input.get("file_path") or tool_input.get("path") or "").strip() or None
        cmd_str = str(norm.get("cmd") or tool_input.get("command") or tool_input.get("cmd") or "").strip() or None
        is_write = bool(norm.get("tool") in {"edit_file", "write_file", "delete_file"} or tool_low in _EDIT_TOOLS)
        is_shell = bool(norm.get("tool") == "execute_shell" or tool_low in _SHELL_TOOLS)

        # 1) Cryptographic capability verification (always fail closed if token present)
        tok = extract_capability_token(payload, env=env)
        session_taints: List[str] = []
        if tok is not None:
            # Data-label gate for every backend: a caveat's allowed_labels bound
            # the IFC taints of the data this action may consume.
            from .capability_tokens import check_capability_data_labels

            session_taints = list(IFCTaintLattice(state_dir=self.state_dir.parent).get_taints(self.session_id))
            label_reason = check_capability_data_labels(tok, session_taints)
            if label_reason:
                return {
                    "override_decision": "deny",
                    "reason_code": f"capability_{label_reason}",
                    "label": f"Capability data-label violation ({label_reason}).",
                    "layer": 0,
                    "capability_enforced": True,
                }
        if self._kernel_client is not None and tok is not None:
            cap_res = self._kernel_client.verify_capability(
                tok,
                {
                    "tool_name": tool_raw or str(norm.get("tool") or ""),
                    "path": target_path,
                    "is_write": is_write,
                    "is_shell": is_shell,
                },
                root_secret=self.root_secret,
            )
            cap_res.setdefault("enforced", True)
            cap_res.setdefault("allowed", bool(cap_res.get("authorized", False)))
        else:
            cap_res = enforce_capability_for_hook(
                payload,
                root_secret=self.root_secret,
                tool_name=tool_raw or str(norm.get("tool") or ""),
                path=target_path,
                is_write=is_write,
                is_shell=is_shell,
                env=env,
                data_labels=session_taints or None,
            )
        if cap_res.get("enforced") and not cap_res.get("allowed"):
            return {
                "override_decision": "deny",
                "reason_code": f"capability_{cap_res['reason']}",
                "label": f"Capability token rejected tool execution ({cap_res['reason']}).",
                "layer": 0,
                "capability_enforced": True,
                "capability_result": cap_res,
            }

        # 1a) Mini-OS ResourceGovernor / MicrokernelClient per-session quota check
        quota_verdict: Optional[Dict[str, Any]] = None
        if self._kernel_client is not None and (self.quota_budget is not None):
            quota_verdict = self._kernel_client.quota_charge(self.session_id)
        elif self._governor is not None:
            quota_verdict = self._governor.charge(self.session_id)
        if isinstance(quota_verdict, dict) and not quota_verdict.get("allowed", True):
            exceeded = ",".join(str(x) for x in (quota_verdict.get("exceeded_dimensions") or []))
            preempted_pids = self._maybe_preempt_tracked_pids(quota_verdict)
            return {
                "override_decision": "deny",
                "reason_code": "quota_preempted",
                "label": (
                    f"Session resource quota exceeded ({exceeded or 'budget'}); "
                    f"action={quota_verdict.get('preempt_action')}."
                ),
                "layer": 0,
                "quota_verdict": quota_verdict,
                "preempted_pids": preempted_pids,
            }

        # 1aa) Cross-session stored prompt-injection memory sanitization gate (DASGuard)
        if is_write and target_path and is_persistent_memory_path(target_path):
            write_content = str(
                tool_input.get("content")
                or tool_input.get("new_string")
                or tool_input.get("patch")
                or tool_input.get("text")
                or ""
            )
            mem_res = screen_persistent_memory_write(
                target_path,
                write_content,
                session_taints=session_taints or IFCTaintLattice(state_dir=self.state_dir.parent).get_taints(self.session_id),
            )
            if not mem_res["allowed"]:
                return {
                    "override_decision": "deny",
                    "reason_code": "hypervisor_stored_prompt_injection_memory_block",
                    "label": f"Persistent memory write blocked ({', '.join(mem_res['findings'])}).",
                    "layer": 1,
                    "memory_screen": mem_res,
                }

        # SEC-7: Enforce sealed IFC taints carried in Macaroon caveats (cannot be laundered across subagents)
        sealed_from_tok = extract_effective_taints(tok) if tok is not None else ()
        eff_tool_input: Dict[str, Any] = dict(tool_input)
        if sealed_from_tok:
            IFCTaintLattice(state_dir=self.state_dir.parent).add_taint(
                self.session_id,
                list(sealed_from_tok),
                tool_name=tool_raw or str(norm.get("tool") or ""),
                source="sealed_capability_caveat",
                reason="non_launderable_subagent_taint",
            )
            existing_inp_taints = list(eff_tool_input.get("ifc_taints") or ()) if isinstance(
                eff_tool_input.get("ifc_taints"), (list, tuple, set)
            ) else []
            for st in sealed_from_tok:
                if st not in existing_inp_taints:
                    existing_inp_taints.append(st)
            eff_tool_input["ifc_taints"] = existing_inp_taints

        # 1b) Optional Cross-Domain Safety Envelope evaluation & stateful projection
        eff_req_replay = self.require_replay_guard if require_replay_guard is None else bool(require_replay_guard)
        eff_domain = str(domain_mode or os.getenv("AETHERIS_DOMAIN_MODE") or "none").strip().lower()
        dom_updated_args: Optional[Dict[str, Any]] = None
        dom_res: Optional[Dict[str, Any]] = None
        if eff_domain != "none":
            from .domain_gateway import DomainEnvelopeGateway, resolve_domain_gateway_profile

            eff_dom_profile = resolve_domain_gateway_profile(domain_profile or os.getenv("AETHERIS_DOMAIN_PROFILE"))
            dom_gw = DomainEnvelopeGateway(
                domain_mode=eff_domain,
                strict_freshness=bool(strict_domain_freshness or os.getenv("AETHERIS_DOMAIN_STRICT") == "1"),
                state_provider=domain_state_provider,
                domain_config=domain_config,
                replay_guard=self._replay_guard,
                require_replay_guard=eff_req_replay,
                profile=eff_dom_profile,
            )
            dom_gw.load_state(_read_json_dict(self.domain_state_path))
            dom_res = dom_gw.evaluate_tool_call(
                tool_raw or str(norm.get("tool") or ""),
                eff_tool_input,
            )
            _write_json_dict(self.domain_state_path, dom_gw.export_state())
            if dom_res.get("matched"):
                d_act = str(dom_res.get("action") or "allow")
                if (not dom_res.get("allowed", False)) or d_act in {"deny", "escalate"}:
                    return {
                        "override_decision": "deny" if d_act == "deny" else "escalate",
                        "reason_code": f"domain_{dom_res['domain']}_{dom_res['reason']}",
                        "label": f"Cross-domain {dom_res['domain']} gate triggered ({dom_res['reason']}).",
                        "layer": 1,
                        "domain_verdict": dom_res,
                    }
                if dom_res.get("updated_args") is not None:
                    dom_updated_args = dom_res["updated_args"]

        # 1c) SEC-2: Action-intent binding & sliding replay guard for non-domain-matched tools
        sec2_pending_seq: Optional[int] = None
        if not (dom_res and dom_res.get("matched")):
            sec2_res = verify_action_intent_and_replay(
                guard=self._replay_guard,
                session_id=self.session_id,
                domain="hypervisor",
                tool_name=tool_raw or str(norm.get("tool") or ""),
                args=eff_tool_input,
                extra_meta=payload,
                require_seq=eff_req_replay,
                consume=False,
            )
            if not sec2_res["ok"]:
                return {
                    "override_decision": "deny",
                    "reason_code": f"replay_guard_{sec2_res['reason']}",
                    "label": f"Replay / action-intent guard rejected action ({sec2_res['reason']}).",
                    "layer": 0,
                }
            if sec2_res.get("seq_no") is not None:
                sec2_pending_seq = int(sec2_res["seq_no"])

        # 2) Trajectory loop & drift circuit-breaker
        traj_store = TrajectoryEngine(
            self.session_id,
            state_dir=self.state_dir,
            max_actions=self.max_trajectory_actions,
        )
        traj = traj_store.record_step(
            tool_raw or str(norm.get("tool") or ""),
            path=target_path or "",
            cmd=cmd_str or "",
            root_goal=root_goal or "",
            available_tools=available_tools,
        )
        findings = list(traj.get("findings") or [])

        # 3) Metareasoning tier recommendation on top of deterministic verdict
        router = self._load_router()
        ctx_key, risk_level = self._infer_context_and_risk(tool_low, findings)
        meta_dec = router.route(ctx_key, risk=risk_level, gate_decision=gate_decision, explore=False)
        self._save_router(router)

        out: Dict[str, Any] = {
            "override_decision": None,
            "trajectory": traj,
            "meta_decision": meta_dec.to_dict(),
            "capability_enforced": bool(cap_res.get("enforced")),
            "additional_context_notes": [],
            "updated_cmd": None,
            "updated_domain_args": dom_updated_args,
            "domain_verdict": dom_res,
            "checkpoint": None,
            "subagent_capability_token": None,
        }

        if traj.get("additionalContext"):
            out["additional_context_notes"].append(str(traj["additionalContext"]))

        if traj.get("decision") == "escalate" and gate_decision == "allow":
            rc = str(traj.get("reason_code") or "trajectory_loop_detected")
            hint = (
                "Break out of repetitive loop: summarize what changed, switch tools/tier "
                f"(recommended compute tier: {meta_dec.tier or router.escalation_tier}), or ask user."
            )
            out["override_decision"] = "escalate"
            out["reason_code"] = rc
            out["label"] = f"Trajectory circuit-breaker triggered ({', '.join(findings) or rc})."
            out["repair_hint"] = hint
            return out

        if gate_decision != "allow":
            if gate_decision == "escalate" and checkpoint_edits and is_write and target_path:
                # A human may approve this edit later; snapshot it now or the
                # post-tool rollback has nothing to restore.
                resolved_target = _resolve_target_file(target_path, cwd)
                if resolved_target is not None:
                    out["checkpoint"] = self._capture_checkpoint(resolved_target)
            return out

        # 4) Subagent capability attenuation on agent spawn
        if tool_low in _SUBAGENT_TOOLS:
            child_tok = self._mint_subagent_token(payload, tool_input)
            out["subagent_capability_token"] = child_tok
            out["additional_context_notes"].append(
                f"Attenuated Macaroon capability minted for subagent (token_id={child_tok['token_id'][:12]})."
            )

        # 5) Automatic speculative edit checkpoint
        if checkpoint_edits and is_write and target_path:
            resolved_target = _resolve_target_file(target_path, cwd)
            if resolved_target is not None:
                out["checkpoint"] = self._capture_checkpoint(resolved_target)

        # 6) Transparent OS sandbox compilation (combining token caveats if present)
        eff_mode = sandbox_wrap if sandbox_wrap != "none" else ("auto" if auto_sandbox else "none")
        if eff_mode != "none" and is_shell and cmd_str:
            deny_net = False
            strip_secrets = False
            seccomp_profile: Optional[str] = None
            max_mem_mb: Optional[int] = None
            if tok is not None:
                sb_pol = compile_sandbox_policy_from_token(tok)
                deny_net = bool(sb_pol.get("deny_net"))
                strip_secrets = bool(sb_pol.get("strip_secrets"))
                k_pol = compile_capability_to_kernel_policy(tok)
                seccomp_profile = str((k_pol.get("seccomp_bpf") or {}).get("profile") or "") or None
                raw_mem = (k_pol.get("ebpf_lsm_manifest") or {}).get("max_mem_mb")
                if raw_mem is not None:
                    max_mem_mb = int(raw_mem)
            if max_mem_mb is None and self.quota_budget is not None:
                max_mem_mb = int(self.quota_budget.max_memory_mb)
            wrapped = build_os_sandbox_command(
                cmd_str,
                sandbox_mode=eff_mode,
                project_dir=cwd,
                deny_net=deny_net,
                strip_secrets=strip_secrets,
                seccomp_profile=seccomp_profile,
                max_mem_mb=max_mem_mb,
            )
            if wrapped:
                out["updated_cmd"] = wrapped

        if sec2_pending_seq is not None:
            rec_r = self._replay_guard.check_and_record(self.session_id, sec2_pending_seq)
            if not rec_r.get("ok"):
                return {
                    "override_decision": "deny",
                    "reason_code": f"replay_guard_{rec_r.get('reason')}",
                    "label": f"Replay / action-intent guard rejected action ({rec_r.get('reason')}).",
                    "layer": 0,
                }

        return out

    # ------------------------------------------------------------------ Post-Tool Closed Loop
    def post_tool(
        self,
        *,
        payload: Mapping[str, Any],
        tool_raw: str,
        target_path: Optional[str],
        cwd: Optional[str],
        secrets_found: bool,
        injection_detected: bool,
        host: str = "default",
    ) -> Dict[str, Any]:
        """Verify post-edit invariants (rollback on breach) and update MetaComputeRouter + ledger."""
        tool_low = str(tool_raw or "").strip().lower()
        is_edit = tool_low in _EDIT_TOOLS
        failed = bool(
            payload.get("error")
            or payload.get("is_error")
            or (isinstance(payload.get("exit_code"), int) and int(payload["exit_code"]) != 0)
        )

        rollback_info: Dict[str, Any] = {"tx_rolled_back": False}
        repair_hint: Optional[str] = None
        if is_edit and target_path:
            resolved_target = _resolve_target_file(target_path, cwd)
            if resolved_target is not None:
                breach_reason: Optional[str] = None
                if secrets_found:
                    breach_reason = "post_edit_secret_exposure"
                elif injection_detected:
                    breach_reason = "post_edit_prompt_injection"
                else:
                    breach_reason = _check_disk_syntax_error(resolved_target)

                if breach_reason:
                    rollback_info = self._rollback_checkpoint(resolved_target, breach_reason)
                    if rollback_info.get("tx_rolled_back"):
                        repair_hint = (
                            f"Workspace transaction rolled back {resolved_target.name} due to {breach_reason}; "
                            "fix the violation before re-applying."
                        )

        # Feed outcome back into TrajectoryEngine & MetaComputeRouter
        traj_post: Dict[str, Any] = {}
        if failed or injection_detected:
            traj_store = TrajectoryEngine(
                self.session_id,
                state_dir=self.state_dir,
                max_actions=self.max_trajectory_actions,
            )
            traj_post = traj_store.record_step(
                tool_raw,
                path=target_path or "",
                failed=failed,
                untrusted_external=bool(injection_detected),
            )

        success = not failed and not secrets_found and not injection_detected and not rollback_info.get("tx_rolled_back")
        ctx_key, _ = self._infer_context_and_risk(tool_low, ())
        tier = str(payload.get("meta_tier") or "").strip() or (
            "ensemble" if tool_low in _EDIT_TOOLS | _SHELL_TOOLS else "local"
        )
        if tier not in DEFAULT_TIERS:
            tier = "local"

        router = self._load_router()
        router.record_outcome(
            ctx_key,
            tier,
            success,
            host=host,
            session_id=self.session_id,
            ledger_path=self.ledger_path,
        )
        self._save_router(router)

        quota_post: Optional[Dict[str, Any]] = None
        if self._kernel_client is not None or self._governor is not None:
            raw_tokens = payload.get("tokens") if payload.get("tokens") is not None else payload.get("token_delta", 0)
            raw_spend = payload.get("spend_usd") if payload.get("spend_usd") is not None else payload.get("cost_usd", 0.0)
            raw_cpu = payload.get("cpu_ms", 0.0)
            try:
                tok_delta = max(0, int(raw_tokens or 0))
                usd_delta = max(0.0, float(raw_spend or 0.0))
                cpu_delta = max(0.0, float(raw_cpu or 0.0))
            except (TypeError, ValueError):
                tok_delta, usd_delta, cpu_delta = 0, 0.0, 0.0
            if self._kernel_client is not None and (self.quota_budget is not None or tok_delta or usd_delta or cpu_delta):
                quota_post = self._kernel_client.quota_charge(
                    self.session_id,
                    cpu_ms=cpu_delta,
                    tokens=tok_delta,
                    spend_usd=usd_delta,
                    elapsed_ms=None,
                )
            elif self._governor is not None and (tok_delta or usd_delta or cpu_delta):
                quota_post = self._governor.charge(
                    self.session_id,
                    cpu_ms=cpu_delta,
                    tokens=tok_delta,
                    spend_usd=usd_delta,
                )

        preempted_pids = self._maybe_preempt_tracked_pids(quota_post)
        res_post: Dict[str, Any] = {
            "tx_rolled_back": bool(rollback_info.get("tx_rolled_back")),
            "rollback_details": rollback_info,
            "repair_hint": repair_hint,
            "meta_outcome_recorded": True,
            "meta_context": ctx_key,
            "meta_tier": tier,
            "meta_success": success,
            "meta_expected_success": round(router.expected_success(ctx_key, tier), 4),
            "trajectory_post": traj_post,
            "quota_verdict": quota_post,
        }
        if preempted_pids:
            res_post["preempted_pids"] = preempted_pids
        return res_post

    def _maybe_preempt_tracked_pids(self, verdict: Optional[Mapping[str, Any]]) -> List[int]:
        if not isinstance(verdict, Mapping) or not self._tracked_pids:
            return []
        act = str(verdict.get("action") or verdict.get("preempt_action") or "").strip().lower()
        should_preempt = (
            bool(verdict.get("preempted", False))
            or not verdict.get("allowed", True)
            or act in {"kill", "terminate", "preempt", "preempt_quota_exceeded", "simplex_damping_stop"}
        )
        if not should_preempt:
            return []
        return ResourceGovernor.preempt_pids(self._tracked_pids)

    def register_pid(self, pid: int) -> None:
        """Track a live child PID for quota preemption via ``ResourceGovernor.preempt_pids``."""
        try:
            pid_i = int(pid)
        except (TypeError, ValueError):
            return
        if pid_i > 0 and pid_i not in self._tracked_pids:
            self._tracked_pids.append(pid_i)

    def mount_workspace(
        self,
        base_dir: Union[str, Path],
        *,
        strategy: str = "auto",
        mount_root: Optional[Union[str, Path]] = None,
    ) -> Any:
        """Mount an isolated copy-on-write/worktree workspace for ``self.session_id``."""
        if self._vfs is None or mount_root is not None:
            resolved_root = (
                Path(mount_root)
                if mount_root is not None
                else (self.state_dir.parent / "vfs_mounts")
            )
            self._vfs = TransactionalWorkspaceVFS(mount_root=resolved_root)
        return self._vfs.mount(self.session_id, base_dir, strategy=strategy)

    def commit_workspace(self) -> Dict[str, Any]:
        """Verify syntax, secrets, and OCC base hashes and atomically commit session VFS edits."""
        if self._vfs is None:
            return {"ok": False, "committed": False, "reason": "workspace_not_mounted"}
        return self._vfs.commit(self.session_id)

    def abort_workspace(self) -> Dict[str, Any]:
        """Discard and unmount the session's isolated workspace."""
        if self._vfs is None:
            return {"ok": False, "aborted": False, "reason": "workspace_not_mounted"}
        return self._vfs.abort(self.session_id)

    def ipc_send(self, to_session: str, payload: Any) -> Dict[str, Any]:
        """Send an IFC taint-propagating IPC message via ``aetheris-kernel``."""
        if self._kernel_client is None:
            return {"ok": False, "reason": "kernel_unavailable"}
        return self._kernel_client.ipc_send(self.session_id, to_session, payload)

    def ipc_recv(self, *, limit: int = 16) -> Dict[str, Any]:
        """Receive queued IPC messages for ``self.session_id`` via ``aetheris-kernel``."""
        if self._kernel_client is None:
            return {"ok": False, "messages": [], "reason": "kernel_unavailable"}
        return self._kernel_client.ipc_recv(self.session_id, limit=limit)

    def proc_spawn(
        self,
        program: str,
        args: Optional[Sequence[str]] = None,
        *,
        cwd: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Spawn a kernel-managed child process bound to ``self.session_id``."""
        if self._kernel_client is None:
            return {"ok": False, "reason": "kernel_unavailable"}
        return self._kernel_client.proc_spawn(self.session_id, program, args, cwd=cwd)

    def proc_poll(self, proc_id: str) -> Dict[str, Any]:
        """Poll a kernel-managed child process by ID."""
        if self._kernel_client is None:
            return {"ok": False, "reason": "kernel_unavailable"}
        return self._kernel_client._rpc_call("proc_poll", {"proc_id": str(proc_id)})

    def proc_kill(self, proc_id: str) -> Dict[str, Any]:
        """Kill a kernel-managed child process by ID."""
        if self._kernel_client is None:
            return {"ok": False, "reason": "kernel_unavailable"}
        return self._kernel_client._rpc_call("proc_kill", {"proc_id": str(proc_id)})

    def secret_register(
        self,
        name: str,
        value: str,
        *,
        allowed_domains: Optional[Sequence[str]] = None,
        allowed_sessions: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Register a kernel-brokered secret with domain/session scoping."""
        if self._kernel_client is None:
            return {"ok": False, "reason": "kernel_unavailable"}
        return self._kernel_client.secret_register(
            name,
            value,
            allowed_domains=allowed_domains or (),
            allowed_sessions=allowed_sessions or (),
        )

    def secret_scrub(self, text: str) -> Dict[str, Any]:
        """Scrub kernel-registered and pattern secrets (falls back to pure-stdlib scrubber)."""
        res = scrub_tool_output(text)
        scrubbed = str(res.get("redacted_text", text))
        if self._kernel_client is not None:
            kres = self._kernel_client.secret_scrub(scrubbed)
            if isinstance(kres, dict) and "text" in kres:
                k_count = int(kres.get("redacted_count", 0) or 0)
                return {
                    "ok": True,
                    "text": kres["text"],
                    "redacted_text": kres["text"],
                    "redacted_count": int(res.get("secret_count", 0) or 0) + k_count,
                    "kernel_redacted_count": k_count,
                    "secrets_found": bool(res.get("secrets_found")) or k_count > 0,
                }
        return {
            "ok": True,
            "text": scrubbed,
            "redacted_text": scrubbed,
            "redacted_count": int(res.get("secret_count", 0) or 0),
            "secrets_found": bool(res.get("secrets_found")),
        }

    def egress_check(
        self,
        url: str,
        *,
        allowed_domains: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Verify outbound URL against ``aetheris-kernel`` SSRF/domain/IFC policy."""
        if self._kernel_client is None:
            # Unavailable enforcement is never an allow (matches the other
            # kernel-dependent methods, which return allowed=False).
            return {"ok": False, "allowed": False, "reason": "kernel_unavailable"}
        return self._kernel_client.egress_check(
            self.session_id,
            url,
            allowed_domains=allowed_domains,
        )

    def fork_subagent_session(
        self,
        child_session_id: str,
        *,
        budget_slice: Optional[Union[QuotaBudget, Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Register a child subagent session under ``self.session_id`` for hierarchical quota & taint."""
        if self._kernel_client is not None:
            return self._kernel_client.session_fork(
                self.session_id,
                child_session_id,
                budget=budget_slice,
            )
        if self._governor is not None and budget_slice is not None:
            qb = budget_slice if isinstance(budget_slice, QuotaBudget) else QuotaBudget.from_dict(budget_slice)
            self._governor.set_budget(child_session_id, qb)
        return {
            "ok": True,
            "parent_session_id": self.session_id,
            "child_session_id": str(child_session_id),
            "backend": "local",
        }

    def revoke_capability(self, token_id: str) -> Dict[str, Any]:
        """Revoke a capability token (cascading to child delegations when ``use_kernel=True``)."""
        if self._kernel_client is not None:
            return self._kernel_client.revoke_capability(token_id)
        from .capability_tokens import revoke_capability_token

        res = revoke_capability_token(token_id, reason="hypervisor_revoke")
        return {
            "ok": bool(res.get("ok", True)),
            "token_id": str(token_id),
            "revoked": True,
            "backend": "local_store",
            "revoked_count": int(res.get("revoked_count", 0)),
        }

    def secret_resolve_headers(
        self,
        url: str,
        headers: Mapping[str, str],
        *,
        allowed_domains: Optional[Sequence[str]] = None,
        resolve_dns: bool = False,
        taint_on_egress: bool = True,
    ) -> Dict[str, Any]:
        """Resolve ``$SECRET:<NAME>`` headers inside ``aetheris-kernel`` after egress/IFC verification."""
        if self._kernel_client is None:
            return {"ok": False, "allowed": False, "reason": "kernel_unavailable"}
        return self._kernel_client.secret_resolve_headers(
            self.session_id,
            url,
            headers,
            allowed_domains=allowed_domains,
            resolve_dns=resolve_dns,
            taint_on_egress=taint_on_egress,
        )

    def checkpoint_session(self, *, vfs_root_hash: str = "") -> Dict[str, Any]:
        """Snapshot current session IFC/scheduler/VFS state inside ``aetheris-kernel``."""
        if self._kernel_client is None:
            return {"ok": False, "reason": "kernel_unavailable"}
        return self._kernel_client.session_checkpoint(self.session_id, vfs_root_hash=vfs_root_hash)

    def branch_session(
        self,
        checkpoint_id: str,
        branch_session_id: str,
        *,
        budget_slice: Optional[Union[QuotaBudget, Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Fork a speculative branch session from ``checkpoint_id``."""
        if self._kernel_client is None:
            return {"ok": False, "reason": "kernel_unavailable"}
        return self._kernel_client.session_branch(checkpoint_id, branch_session_id, budget=budget_slice)

    def restore_session(self, checkpoint_id: str) -> Dict[str, Any]:
        """Restore current session state from ``checkpoint_id``."""
        if self._kernel_client is None:
            return {"ok": False, "reason": "kernel_unavailable"}
        return self._kernel_client.session_restore(checkpoint_id, session_id=self.session_id)

    def acquire_device_lease(
        self,
        device: str,
        *,
        role: str = "subagent",
        now_ms: int = 0,
        ttl_ms: int = 500,
    ) -> Dict[str, Any]:
        """Acquire or preempt a kernel ``devfs`` exclusive writer lease for ``self.session_id``."""
        if self._kernel_client is None:
            return {"ok": False, "granted": False, "reason": "kernel_unavailable"}
        return self._kernel_client.dev_lease(
            device,
            self.session_id,
            role=role,
            now_ms=now_ms,
            ttl_ms=ttl_ms,
        )

    def write_device(self, device: str, *, now_ms: int = 0) -> Dict[str, Any]:
        """Authorize an actuator/device write against active ``devfs`` ownership and E-stop."""
        if self._kernel_client is None:
            return {"ok": False, "allowed": False, "reason": "kernel_unavailable"}
        return self._kernel_client.dev_write(device, self.session_id, now_ms=now_ms)

    def trigger_device_estop(self, device: str, *, clear: bool = False) -> Dict[str, Any]:
        """Latch or clear E-stop safe-harbor state on a kernel ``devfs`` device."""
        if self._kernel_client is None:
            return {"ok": False, "reason": "kernel_unavailable"}
        return self._kernel_client.dev_estop(device, clear=clear)


__all__ = ["AgentHypervisor"]
