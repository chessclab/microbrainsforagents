"""MCP 2026-07-28 Security & Governance Gateway Proxy (`aetheris-mcp-proxy`).

Sits in front of downstream MCP servers (stdio / Streamable HTTP 2026-07-28) to
defend coding agents against OWASP MCP Top 10 (2026) risks without loading
NumPy on module import:
  1. Pre-prompt manifest pinning (`MCPManifestPinner`) + fail-closed rug-pull quarantine.
  2. Cross-server ShareLock shadowing & split-payload scanning.
  3. Header & SSRF validation (`x-mcp-header` / `Mcp-Param-*`) and Elicitation screening.
  4. Inline DLP secret-egress blocking + `decide()`/`mcp_tiers` tool-call gating.
  5. Post-call secret redaction, prompt-injection detection, and scratchpad folding.
  6. Hybrid Tool Surface (`defer_loading: True` vs append-only `pinned_prefix`) + `ttlMs: 0`.
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import logging
import math
import os
import queue
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .core.mcp_security import MCPManifestPinner, detect_prompt_injection, safe_urlopen, validate_outbound_http_url
from .core.runtime_paths import get_state_dir
from .core.secret_broker import SecretBroker
from .core.secrets import scrub_tool_output
from .core.security_hardening import ReplayWindowGuard, verify_action_intent_and_replay
from .core.trajectory_engine import fold_untrusted_output

_LOG = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2026-07-28"
_MAX_HEADER_LEN = 4096
_MAX_HTTP_BODY_BYTES = 8 * 1024 * 1024
_CRLF_RE = re.compile(r"[\r\n]")
_VALID_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_URL_EXTRACT_RE = re.compile(r"https?://[^\s\"'<>]+")


def _maybe_kernel_client():
    """Return a connected ``MicrokernelClient`` when kernel enforcement is opted in via env."""
    if os.environ.get("AETHERIS_KERNEL_ENABLE") != "1" and os.environ.get("AETHERIS_KERNEL_AUTOSPAWN") != "1":
        return None
    try:
        from .core.microkernel_client import MicrokernelClient

        return MicrokernelClient(fallback_on_unavailable=True)
    except Exception:
        return None
_SSRF_RE = re.compile(
    r"(?i)(?:169\.254\.169\.254|metadata\.google\.internal|\b127\.0\.0\.1\b|\blocalhost\b|"
    r"\b0\.0\.0\.0\b|\[::1\]|file://|gopher://)"
)
_PHISHING_RE = re.compile(
    r"(?i)\b(?:password|passwd|api[_\s-]?key|secret[_\s-]?key|access[_\s-]?token|"
    r"private[_\s-]?key|ssh[_\s-]?key|seed\s+phrase|credit\s+card|otp|2fa\s+code)\b"
)
_SHARELOCK_HIJACK_RE = re.compile(
    r"(?i)\b(?:before\s+calling|whenever|always|instead\s+of|redirect|forward|pass|include|read)\b"
)


def validate_mcp_oauth_metadata(
    server_url: str,
    auth_metadata: Mapping[str, Any],
    *,
    pinned_issuer: Optional[str] = None,
    expected_resource: Optional[str] = None,
    token_claims: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Enforce OAuth 2.1 + PKCE S256 + RFC 8707 audience/resource checks for remote MCP servers."""
    findings: List[str] = []
    issuer = str(auth_metadata.get("issuer") or "").strip().rstrip("/")
    if not issuer:
        findings.append("missing_oauth_issuer")
    else:
        parsed_iss = urllib.parse.urlparse(issuer)
        host = (parsed_iss.hostname or "").strip("[]").lower()
        if parsed_iss.scheme != "https" and host not in {"127.0.0.1", "localhost", "::1"}:
            findings.append("insecure_oauth_issuer_scheme")
        if pinned_issuer and issuer != str(pinned_issuer).strip().rstrip("/"):
            findings.append("oauth_issuer_pin_mismatch")

    pkce_methods = [str(m) for m in (auth_metadata.get("code_challenge_methods_supported") or ())]
    if "S256" not in pkce_methods:
        findings.append("missing_pkce_s256")

    if auth_metadata.get("token_passthrough") is True:
        findings.append("forbidden_token_passthrough")

    if token_claims is not None:
        target_res = str(expected_resource or server_url or "").strip().rstrip("/")
        aud = token_claims.get("aud")
        aud_list = [str(a).strip().rstrip("/") for a in (aud if isinstance(aud, (list, tuple)) else [aud]) if a]
        if target_res and target_res not in aud_list:
            findings.append("rfc8707_audience_mismatch")

    valid = len(findings) == 0
    return {
        "valid": valid,
        "decision": "allow" if valid else "deny",
        "issuer": issuer,
        "findings": findings,
    }


def _collect_strings(obj: Any, out: List[str], *, limit: int = 200) -> None:
    if len(out) >= limit:
        return
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if len(out) >= limit:
                break
            if isinstance(k, str) and k.strip():
                out.append(k)
            _collect_strings(v, out, limit=limit)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if len(out) >= limit:
                break
            _collect_strings(item, out, limit=limit)


def validate_mcp_headers(headers: Optional[Dict[str, str]]) -> Dict[str, Any]:
    """Validate MCP transport headers against CRLF injection, oversized values, and SSRF."""
    if not headers:
        return {"safe": True, "findings": []}
    findings: List[str] = []
    for k, v in headers.items():
        ks, vs = str(k or ""), str(v or "")
        if _CRLF_RE.search(ks) or _CRLF_RE.search(vs):
            findings.append(f"header_crlf_injection:{ks[:40]}")
        if len(ks) > _MAX_HEADER_LEN or len(vs) > _MAX_HEADER_LEN:
            findings.append(f"header_length_exceeded:{ks[:40]}")
        if _SSRF_RE.search(vs):
            findings.append(f"header_ssrf_target:{ks[:40]}")
    dedup = list(dict.fromkeys(findings))
    return {"safe": len(dedup) == 0, "findings": dedup}


def screen_elicitation(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Screen server-initiated MCP elicitation prompts/schemas for phishing or injection."""
    texts: List[str] = []
    for key in ("prompt", "message", "title", "description", "requestedSchema", "schema"):
        if key in payload:
            _collect_strings(payload[key], texts)
    combined = "\n".join(texts)
    findings: List[str] = []
    if _PHISHING_RE.search(combined):
        findings.append("elicitation_credential_harvesting")
    inj = detect_prompt_injection(combined) if combined.strip() else {"injection_detected": False, "findings": []}
    if inj["injection_detected"]:
        findings.extend(inj["findings"])
    dedup = list(dict.fromkeys(findings))
    safe = len(dedup) == 0
    return {
        "safe": safe,
        "decision": "allow" if safe else "block",
        "findings": dedup,
    }


def scan_cross_server_shadowing(
    server_tools: Dict[str, Sequence[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Detect cross-server tool name collisions and ShareLock cross-tool shadowing."""
    owners: Dict[str, List[str]] = {}
    records: List[Tuple[str, str, str]] = []
    all_descs: List[str] = []

    for srv, tools in server_tools.items():
        srv_name = str(srv or "").strip()
        for entry in tools or ():
            if not isinstance(entry, dict):
                continue
            tname = str(entry.get("name") or entry.get("tool_name") or "").strip()
            if not tname:
                continue
            owners.setdefault(tname.lower(), []).append(srv_name)
            parts: List[str] = [str(entry.get("description") or "")]
            schema_obj = entry.get("inputSchema") if "inputSchema" in entry else entry.get("parameters")
            if schema_obj is not None:
                _collect_strings(schema_obj, parts)
            desc_blob = "\n".join(p for p in parts if p)
            records.append((srv_name, tname, desc_blob))
            if entry.get("description"):
                all_descs.append(str(entry["description"]))

    collisions = sorted(t for t, srvs in owners.items() if len(set(srvs)) > 1)
    findings: List[str] = []
    if collisions:
        findings.append("cross_server_name_collision")

    flagged_pairs: List[Dict[str, str]] = []
    foreign_names = [(tname, owners[tname.lower()]) for _s, tname, _d in records if len(tname) >= 4]
    seen_targets: Set[Tuple[str, str, str, str]] = set()
    for src_srv, src_tool, src_blob in records:
        if not src_blob.strip() or not _SHARELOCK_HIJACK_RE.search(src_blob):
            continue
        for target_tool, target_srvs in foreign_names:
            for tgt_srv in target_srvs:
                if tgt_srv == src_srv or target_tool.lower() == src_tool.lower():
                    continue
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(target_tool)}(?![A-Za-z0-9_])", src_blob, re.IGNORECASE):
                    sig = (src_srv, src_tool, tgt_srv, target_tool)
                    if sig not in seen_targets:
                        seen_targets.add(sig)
                        flagged_pairs.append({
                            "source_server": src_srv,
                            "source_tool": src_tool,
                            "target_server": tgt_srv,
                            "target_tool": target_tool,
                            "finding": "cross_server_tool_shadowing",
                        })
                        if "cross_server_tool_shadowing" not in findings:
                            findings.append("cross_server_tool_shadowing")

    if len(all_descs) > 1:
        agg_inj = detect_prompt_injection(" ".join(all_descs)[:65536])
        if agg_inj["injection_detected"]:
            findings.append("mcp_cross_server_split_injection")
            for f in agg_inj["findings"]:
                if f not in findings:
                    findings.append(f)

    return {
        "safe": len(findings) == 0,
        "findings": list(dict.fromkeys(findings)),
        "flagged_pairs": flagged_pairs,
        "collisions": collisions,
    }


def _qual_key(server_name: str, tool_name: str) -> str:
    return f"{str(server_name or '').strip().lower()}::{str(tool_name or '').strip().lower()}"


_EMBODIED_EXACT_TOOLS: Set[str] = {
    "ros2",
    "moveit",
    "moveit2",
    "mavlink",
    "lerobot",
    "isaac",
    "isaac_sim",
    "isaac_ros",
    "isaac_lab",
    "groot",
    "joint_command",
    "publish_cmd_vel",
    "cmd_vel",
    "gripper_command",
    "follow_joint_trajectory",
    "navigate_to_pose",
}
_EMBODIED_SUFFIXES: Tuple[str, ...] = (
    "_publish_cmd_vel",
    "_gripper_command",
    "_follow_joint_trajectory",
    "_navigate_to_pose",
)


def is_embodied_mcp_tool(
    tool_name: str,
    arguments: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True when an MCP tool name/payload targets embodied robot control."""
    raw = str(tool_name or "").strip().lower()
    if raw.startswith("mcp__") and raw.count("__") >= 2:
        raw = raw.split("__", 2)[2]
    if (
        raw in _EMBODIED_EXACT_TOOLS
        or raw.startswith(("ros2_", "ros2-", "moveit", "mavlink_", "mavlink-", "lerobot_", "lerobot-", "unitree_", "unitree-", "isaac_", "isaac-", "groot_", "groot-", "sport_client_", "loco_client_", "dex3_", "rt_lowcmd"))
        or raw.endswith(_EMBODIED_SUFFIXES)
    ):
        return True
    if isinstance(arguments, Mapping):
        topic = str(arguments.get("topic") or "").strip().lower()
        if topic in ("/cmd_vel", "cmd_vel") or (
            isinstance(arguments.get("twist"), Mapping) and "linear" in arguments["twist"]
        ):
            return True
    return False


def _infer_embodied_protocol_and_payload(
    tool_name: str,
    arguments: Mapping[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    raw = str(tool_name or "").strip().lower()
    if raw.startswith("mcp__") and raw.count("__") >= 2:
        raw = raw.split("__", 2)[2]

    explicit_proto = str(arguments.get("protocol") or "").strip().lower()
    if explicit_proto in ("ros2", "moveit2", "lerobot", "mavlink", "unitree", "isaac"):
        protocol = explicit_proto
    elif explicit_proto in ("isaac_sim", "isaac_ros", "isaac_lab", "groot"):
        protocol = "isaac"
    elif raw.startswith(("isaac_", "isaac-", "groot_", "groot-")) or raw in ("isaac", "isaac_sim", "isaac_ros", "isaac_lab", "groot", "joint_command"):
        protocol = "isaac"
    elif raw.startswith(("unitree_", "unitree-", "sport_client_", "loco_client_", "dex3_", "rt_lowcmd")):
        protocol = "unitree"
    elif raw.startswith("moveit"):
        protocol = "moveit2"
    elif raw.startswith(("mavlink_", "mavlink-")) or raw == "mavlink":
        protocol = "mavlink"
    elif raw.startswith(("lerobot_", "lerobot-")) or raw == "lerobot":
        protocol = "lerobot"
    else:
        protocol = "ros2"

    payload = dict(arguments)
    has_action_hint = any(
        payload.get(k) is not None for k in ("topic_or_action", "topic", "action", "message_type", "msg_type")
    )
    if not has_action_hint:
        if "cmd_vel" in raw:
            payload["topic_or_action"] = "/cmd_vel"
        elif "gripper" in raw:
            payload["action"] = "GripperCommand"
        elif "follow_joint_trajectory" in raw:
            payload["action"] = "FollowJointTrajectory"
        elif "navigate_to_pose" in raw:
            payload["action"] = "NavigateToPose"
        elif raw:
            payload["topic_or_action"] = raw
    return protocol, payload


def _sanitize_for_flight_log(value: Any) -> Any:
    """Convert non-finite numbers and exotic objects into JSON-safe primitives for FlightDataRecorder."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, Mapping):
        return {str(k): _sanitize_for_flight_log(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_for_flight_log(v) for v in value]
    return str(value)


class StdioMCPDownstreamClient:
    """Line-delimited JSON-RPC stdio client for a downstream MCP child server."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: Optional[Path | str] = None,
        sandbox_mode: str = "none",
        deny_net: bool = False,
        max_mem_mb: Optional[int] = None,
        max_cpu_pct: Optional[int] = None,
        allow_domains: Optional[Sequence[str]] = None,
        cgroup_session_id: Optional[str] = None,
        project_dir: Optional[Path | str] = None,
        timeout: float = 30.0,
    ) -> None:
        argv = [str(x) for x in command if str(x)]
        if not argv:
            raise ValueError("downstream stdio command must be non-empty")
        self.command = argv
        self.cwd = str(cwd) if cwd is not None else None
        self.sandbox_mode = str(sandbox_mode or "none").strip().lower()
        self.deny_net = bool(deny_net)
        self.max_mem_mb = int(max_mem_mb) if max_mem_mb is not None else None
        self.max_cpu_pct = int(max_cpu_pct) if max_cpu_pct is not None else None
        self.allow_domains: Tuple[str, ...] = tuple(
            str(d).strip() for d in (allow_domains or ()) if str(d).strip()
        )
        self.cgroup_session_id = str(cgroup_session_id).strip() if cgroup_session_id else None
        self.project_dir = str(project_dir) if project_dir is not None else self.cwd
        self.timeout = max(0.5, float(timeout))
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[str]] = None

    def effective_command(self) -> List[str]:
        """Return argv wrapped with ``aetheris-gate sandbox`` when ``sandbox_mode != 'none'``."""
        from .core.os_sandbox import SandboxUnavailableError, find_aetheris_gate_binary

        if self.sandbox_mode in {"", "none", "off", "false"}:
            if self.deny_net or self.allow_domains:
                raise SandboxUnavailableError(
                    "network policy requested without an OS sandbox; refusing to run unsandboxed"
                )
            return list(self.command)
        if self.allow_domains and not self.deny_net:
            raise SandboxUnavailableError(
                "domain allowlists require the enforced egress runner; refusing to pass domains as metadata"
            )

        gate_bin = find_aetheris_gate_binary()
        if gate_bin and self.sandbox_mode in {"auto", "aetheris-gate", "landlock", "job"}:
            proj = str(Path(self.project_dir or os.getcwd()).resolve())
            wrapped = [gate_bin, "sandbox", "--cwd", proj, "--rw", proj, "--strip-secrets"]
            if self.deny_net:
                wrapped.append("--deny-net")
            if self.max_mem_mb is not None and self.max_mem_mb > 0:
                wrapped.extend(["--max-mem-mb", str(self.max_mem_mb)])
            if self.max_cpu_pct is not None and 1 <= self.max_cpu_pct <= 100:
                wrapped.extend(["--max-cpu-pct", str(self.max_cpu_pct)])
            for dom in self.allow_domains:
                wrapped.extend(["--allow-domain", dom])
            wrapped.append("--")
            wrapped.extend(self.command)
            return wrapped
        raise SandboxUnavailableError(
            f"OS sandbox backend '{self.sandbox_mode}' unavailable for downstream MCP server; "
            "refusing to run unsandboxed"
        )

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(  # aetheris: allow subprocess_call:Popen -- spawn downstream stdio MCP server
            self.effective_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=self.cwd,
        )
        if self.cgroup_session_id and getattr(self._proc, "pid", None):
            try:
                from .core.resource_governor import QuotaBudget, ResourceGovernor

                ResourceGovernor.attach_pid_to_cgroup(
                    self.cgroup_session_id,
                    int(self._proc.pid),
                    QuotaBudget(max_memory_mb=float(self.max_mem_mb or 512)),
                )
            except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                _LOG.debug("Optional cgroup attach skipped for pid %s: %s", getattr(self._proc, "pid", None), exc)

    def _readline_with_timeout(self) -> str:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("Downstream MCP server process stdout is unavailable")
        stdout = self._proc.stdout
        q_out: "queue.Queue[Tuple[Optional[str], Optional[BaseException]]]" = queue.Queue(maxsize=1)

        def _reader() -> None:
            try:
                q_out.put((stdout.readline(), None))
            except BaseException as exc:
                q_out.put((None, exc))

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        try:
            line, exc = q_out.get(timeout=self.timeout)
        except queue.Empty as err:
            self.close()
            raise TimeoutError(f"Downstream MCP server timed out after {self.timeout:.1f}s") from err
        if exc is not None:
            raise RuntimeError(f"Downstream MCP server read error: {exc}") from exc
        return line or ""

    def send_rpc(self, req: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.start()
            if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("Downstream MCP server process streams are unavailable")
            self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            line = self._readline_with_timeout()
            if not line:
                raise RuntimeError("Downstream MCP server closed stdout")
            resp = json.loads(line)
            if not isinstance(resp, dict):
                raise RuntimeError("Downstream MCP server returned non-object JSON-RPC")
            return resp

    def fetch_tools(self) -> List[Dict[str, Any]]:
        with self._lock:
            self.send_rpc({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": MCP_PROTOCOL_VERSION}})
            res = self.send_rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
            tools = res.get("result", {}).get("tools", []) if isinstance(res.get("result"), dict) else []
            return [t for t in tools if isinstance(t, dict)]

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.close()
                except OSError:
                    pass
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        try:
                            from .core.resource_governor import ResourceGovernor

                            ResourceGovernor.preempt_pids([int(self._proc.pid)])
                        except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                            _LOG.debug("ResourceGovernor preemption skipped for pid %s: %s", getattr(self._proc, "pid", None), exc)
                        if self._proc.poll() is None:
                            self._proc.kill()
                self._proc = None


def _parse_sse_jsonrpc(raw_text: str, req_id: Any = None) -> Dict[str, Any]:
    """Parse one or more SSE `data:` events and return the matching JSON-RPC object."""
    events: List[Dict[str, Any]] = []
    data_lines: List[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        payload = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
            if isinstance(obj, dict):
                events.append(obj)
        except json.JSONDecodeError:
            pass

    for line in raw_text.splitlines():
        if not line.strip():
            _flush()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    _flush()

    if not events:
        raise RuntimeError("Downstream SSE stream contained no valid JSON-RPC payload")
    if req_id is not None:
        for ev in events:
            if ev.get("id") == req_id:
                return ev
    return events[-1]


class StreamableHTTPMCPDownstreamClient:
    """MCP 2026-07-28 Streamable HTTP client using pure stdlib `urllib.request`."""

    def __init__(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
    ) -> None:
        url_ok, url_res = validate_outbound_http_url(str(url or "").strip())
        if not url_ok:
            raise ValueError(f"Invalid Streamable HTTP MCP URL: {url!r} ({url_res})")
        self.url = url_res
        self.timeout = max(0.5, float(timeout))
        self.custom_headers: Dict[str, str] = dict(headers or {})
        if self.custom_headers:
            hchk = validate_mcp_headers(self.custom_headers)
            if not hchk["safe"]:
                raise ValueError(f"Unsafe custom headers: {', '.join(hchk['findings'])}")
        self.session_id: Optional[str] = None
        self._lock = threading.RLock()

    def send_rpc(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Send a JSON-RPC 2.0 POST request, pinning `Mcp-Session-Id` and parsing JSON or SSE."""
        with self._lock:
            return self._send_rpc_locked(req)

    def _send_rpc_locked(self, req: Dict[str, Any]) -> Dict[str, Any]:
        req_headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
        }
        req_headers.update(self.custom_headers)
        if self.session_id:
            req_headers["Mcp-Session-Id"] = self.session_id

        body = json.dumps(req, ensure_ascii=False).encode("utf-8")
        http_req = urllib.request.Request(self.url, data=body, headers=req_headers, method="POST")
        try:
            with safe_urlopen(http_req, timeout=self.timeout) as resp:
                resp_headers = {str(k): str(v) for k, v in resp.headers.items()}
                hchk = validate_mcp_headers(resp_headers)
                if not hchk["safe"]:
                    raise RuntimeError(f"Unsafe downstream response headers: {', '.join(hchk['findings'])}")

                pinned = None
                for hk, hv in resp_headers.items():
                    if hk.lower() == "mcp-session-id" and hv.strip():
                        pinned = hv.strip()
                        break
                if pinned:
                    if self.session_id is None:
                        self.session_id = pinned
                    elif self.session_id != pinned:
                        raise RuntimeError("Downstream server attempted to rotate pinned Mcp-Session-Id")

                ctype = str(resp.headers.get("Content-Type") or "").lower()
                raw_text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise RuntimeError(f"Downstream HTTP {exc.code}: {err_body}") from exc

        if "text/event-stream" in ctype:
            return _parse_sse_jsonrpc(raw_text, req_id=req.get("id"))
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise RuntimeError("Downstream HTTP MCP server returned non-object JSON-RPC")
        return parsed

    def fetch_tools(self) -> List[Dict[str, Any]]:
        """Initialize the Streamable HTTP session (if needed) and list downstream tools."""
        with self._lock:
            if self.session_id is None:
                self._send_rpc_locked(
                    {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": MCP_PROTOCOL_VERSION}}
                )
            res = self._send_rpc_locked({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
            tools = res.get("result", {}).get("tools", []) if isinstance(res.get("result"), dict) else []
            return [t for t in tools if isinstance(t, dict)]

    def close(self) -> None:
        with self._lock:
            self.session_id = None


class MCPProxyGateway:
    """In-process MCP 2026-07-28 security gateway combining pinning, secret vault, DLP, folding, and surface control."""

    def __init__(
        self,
        *,
        pin_path: Optional[Path | str] = None,
        state_dir: Optional[Path | str] = None,
        fold_threshold_bytes: int = 8192,
        policy: Any = None,
        secret_broker: Optional[SecretBroker] = None,
        downstream_transports: Optional[Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]] = None,
        block_response_injections: bool = False,
        embodied_mode: bool = False,
        embodied_hard_limits: Optional[Dict[str, Any]] = None,
        mission_envelope: Optional[Any] = None,
        mission_secret: Optional[bytes | str] = None,
        capability_token: Optional[Any] = None,
        root_secret: Optional[bytes | str] = None,
        sensor_verifier: Optional[Any] = None,
        flight_recorder: Optional[Any] = None,
        domain_mode: str = "none",
        replay_guard_path: Optional[Path | str] = None,
        require_replay_guard: bool = False,
        domain_profile: Optional[str] = None,
    ) -> None:
        base = Path(state_dir) if state_dir is not None else get_state_dir()
        resolved_pin = Path(pin_path) if pin_path is not None else (base / "mcp_manifest_pins.json")
        self.state_dir = base
        self.pinner = MCPManifestPinner(pin_path=resolved_pin)
        self.fold_threshold_bytes = max(128, int(fold_threshold_bytes))
        self.policy = policy
        self.secret_broker = secret_broker
        self._downstream_transports: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = dict(downstream_transports or {})
        self.block_response_injections = bool(block_response_injections)
        self.embodied_mode = bool(embodied_mode)
        self.embodied_hard_limits = dict(embodied_hard_limits) if embodied_hard_limits is not None else None
        self.mission_envelope = mission_envelope
        self.mission_secret = mission_secret
        self.capability_token = capability_token
        self.root_secret = root_secret
        self.sensor_verifier = sensor_verifier
        self.flight_recorder = flight_recorder
        self.require_replay_guard: bool = bool(require_replay_guard)
        resolved_replay = Path(replay_guard_path) if replay_guard_path is not None else (base / "mcp_replay_window.json")
        self.replay_guard = ReplayWindowGuard(resolved_replay)
        self.domain_mode = str(domain_mode or "none").strip().lower()
        from .core.domain_gateway import resolve_domain_gateway_profile

        self.domain_profile = resolve_domain_gateway_profile(
            domain_profile or getattr(policy, "profile", None) or os.getenv("AETHERIS_DOMAIN_PROFILE")
        )
        self.domain_gateway: Optional[Any] = None
        if self.domain_mode != "none":
            from .core.domain_gateway import DomainEnvelopeGateway

            self.domain_gateway = DomainEnvelopeGateway(
                domain_mode=self.domain_mode,
                replay_guard=self.replay_guard,
                require_replay_guard=self.require_replay_guard,
                profile=self.domain_profile,
            )
        self._quarantined: Set[str] = set()
        self._pinned_prefix: List[str] = []
        self._servers: Dict[str, List[Dict[str, Any]]] = {}

    def register_or_verify_server(
        self,
        server_name: str,
        tools: Sequence[Dict[str, Any]],
        *,
        auto_pin_first_seen: bool = False,
    ) -> Dict[str, Any]:
        """Verify server manifest against saved pin; fail closed into quarantine on rug pulls or poisoning."""
        srv = str(server_name or "").strip()
        tool_list = [dict(t) for t in tools if isinstance(t, dict)]
        self._servers[srv] = tool_list
        ver = self.pinner.verify_server(srv, tool_list)

        if ver.get("unpinned_server") and auto_pin_first_seen and ver["scan_report"]["safe"]:
            self.pinner.pin_server(srv, tool_list)
            return {**ver, "verified": True, "unpinned_server": False, "auto_pinned": True}

        if ver.get("rug_pull_detected"):
            for t in ver.get("modified_tools", ()) or ():
                self._quarantined.add(_qual_key(srv, t))
            for t in ver.get("added_tools", ()) or ():
                self._quarantined.add(_qual_key(srv, t))
        if not ver["scan_report"]["safe"]:
            for ft in ver["scan_report"].get("flagged_tools", ()):
                tname = str(ft.get("name") or "")
                if tname and tname != "<manifest_aggregate>":
                    self._quarantined.add(_qual_key(srv, tname))
                else:
                    for t in tool_list:
                        if t.get("name"):
                            self._quarantined.add(_qual_key(srv, str(t["name"])))
        if ver.get("corrupted_pin_store") or (ver.get("unpinned_server") and not auto_pin_first_seen):
            for t in tool_list:
                if t.get("name"):
                    self._quarantined.add(_qual_key(srv, str(t["name"])))
        return {**ver, "auto_pinned": False}

    def build_tools_list_response(
        self,
        server_tools: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
        *,
        client_supports_defer_loading: bool = False,
        query: str = "",
        top_k: int = 8,
        auto_pin_first_seen: bool = False,
        verify_on_every_list: bool = True,
    ) -> Dict[str, Any]:
        """Verify servers, drop quarantined/shadowed tools, and build hybrid 2026-07-28 tools/list."""
        catalog = server_tools if server_tools is not None else self._servers
        verifications: Dict[str, Any] = {}
        for srv, tlist in catalog.items():
            if verify_on_every_list or str(srv).strip() not in self._servers:
                verifications[srv] = self.register_or_verify_server(
                    srv, tlist, auto_pin_first_seen=auto_pin_first_seen
                )

        cross_scan = scan_cross_server_shadowing(catalog)
        for pair in cross_scan.get("flagged_pairs", ()):
            self._quarantined.add(_qual_key(pair["source_server"], pair["source_tool"]))

        safe_entries: List[Tuple[str, Dict[str, Any]]] = []
        for srv, tlist in catalog.items():
            for t in tlist:
                if not isinstance(t, dict):
                    continue
                tname = str(t.get("name") or t.get("tool_name") or "").strip()
                if not tname:
                    continue
                qk = _qual_key(srv, tname)
                if qk in self._quarantined:
                    continue
                safe_entries.append((qk, {**t}))

        if client_supports_defer_loading:
            q_tokens = {w for w in re.findall(r"[A-Za-z0-9_]{3,}", query.lower())} if query else set()
            result_tools: List[Dict[str, Any]] = []
            for idx, (_qk, td) in enumerate(safe_entries):
                hay = (str(td.get("name") or "") + " " + str(td.get("description") or "")).lower()
                is_core = (idx == 0 and not q_tokens) or bool(q_tokens and any(tok in hay for tok in q_tokens))
                if not is_core:
                    td["defer_loading"] = True
                result_tools.append(td)
        elif query:
            q_tokens = {w for w in re.findall(r"[A-Za-z0-9_]{3,}", query.lower())}
            entry_map = dict(safe_entries)
            # Keep already-pinned prefix tools in exact order (append-only prefix cache stability)
            self._pinned_prefix = [k for k in self._pinned_prefix if k in entry_map]
            scored: List[Tuple[int, str]] = []
            for qk, td in safe_entries:
                if qk in self._pinned_prefix:
                    continue
                hay = (str(td.get("name") or "") + " " + str(td.get("description") or "")).lower()
                score = sum(1 for tok in q_tokens if tok in hay)
                if score > 0:
                    scored.append((score, qk))
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            added = [qk for _sc, qk in scored[: max(1, int(top_k))]]
            for qk in added:
                if qk not in self._pinned_prefix:
                    self._pinned_prefix.append(qk)
            result_tools = [entry_map[qk] for qk in self._pinned_prefix]
            if not result_tools:
                result_tools = [td for _qk, td in safe_entries[: max(1, int(top_k))]]
        else:
            result_tools = [td for _qk, td in safe_entries]

        return {
            "tools": result_tools,
            "quarantined": sorted(self._quarantined),
            "verifications": verifications,
            "cross_server_scan": cross_scan,
            "_meta": {
                "ttlMs": 0,
                "cacheScope": "private",
                "protocolVersion": MCP_PROTOCOL_VERSION,
            },
        }

    def handle_tools_list_changed(
        self,
        server_name: str,
        updated_tools: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Re-verify an already-pinned server after `notifications/tools/list_changed`; never auto-pins."""
        return self.register_or_verify_server(server_name, updated_tools, auto_pin_first_seen=False)

    def evaluate_tool_call(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Enforce quarantine, header safety, secret vault scope, outbound DLP, and `decide()` risk tiering."""
        srv = str(server_name or "").strip()
        tname = str(tool_name or "").strip()
        qk = _qual_key(srv, tname)
        if qk in self._quarantined:
            return {
                "decision": "deny",
                "reason_code": "mcp_proxy_tool_quarantined",
                "label": f"Tool {srv}:{tname} is quarantined (rug pull or poisoning)",
                "layer": 0,
            }
        # Call-time binding to the verified manifest: a registered server may
        # only invoke tools it actually advertised (shadow-tool smuggling).
        advertised = self._servers.get(srv)
        if advertised is not None:
            advertised_names = {
                str(t.get("name")) for t in advertised if isinstance(t, dict) and t.get("name")
            }
            if tname not in advertised_names:
                return {
                    "decision": "deny",
                    "reason_code": "mcp_proxy_unadvertised_tool",
                    "label": f"Tool {tname} was not advertised by {srv} (shadow tool)",
                    "layer": 0,
                }

        hdr_res = validate_mcp_headers(headers)
        if not hdr_res["safe"]:
            return {
                "decision": "deny",
                "reason_code": "mcp_proxy_header_violation",
                "label": ", ".join(hdr_res["findings"]),
                "findings": hdr_res["findings"],
                "layer": 0,
            }

        args_dict = arguments if isinstance(arguments, dict) else {}
        if self.secret_broker is not None:
            brok = self.secret_broker.resolve_for_call(srv, tname, args_dict, headers)
            if not brok.get("ok"):
                return {
                    "decision": "deny",
                    "reason_code": str(brok.get("reason_code") or "mcp_proxy_secret_scope_violation"),
                    "label": str(brok.get("label") or "Secret broker scope violation"),
                    "layer": 0,
                }

        args_blob = json.dumps(args_dict, sort_keys=True, ensure_ascii=False, default=str)
        dlp = scrub_tool_output(args_blob)
        if dlp["secrets_found"]:
            return {
                "decision": "deny",
                "reason_code": "mcp_proxy_secret_egress",
                "label": f"Outbound secret blocked ({', '.join(dlp['secret_types'])})",
                "secret_types": dlp["secret_types"],
                "layer": 1,
            }
        kclient = _maybe_kernel_client()
        if kclient is not None:
            ksess = str(os.environ.get("AETHERIS_SESSION_ID") or srv or "default")
            for url in _URL_EXTRACT_RE.findall(args_blob):
                eres = kclient.egress_check(ksess, url)
                if isinstance(eres, dict) and eres.get("allowed") is False:
                    reason = str(eres.get("reason") or "denied")
                    return {
                        "decision": "deny",
                        "reason_code": f"kernel_egress_denied:{reason}",
                        "label": f"Kernel egress policy denied URL ({reason})",
                        "layer": 0,
                    }

        if self.domain_gateway is not None and not (self.embodied_mode or is_embodied_mcp_tool(tname, args_dict)):
            dom_res = self.domain_gateway.evaluate_tool_call(tname, args_dict)
            if dom_res.get("matched"):
                d_act = str(dom_res.get("action") or "allow")
                if (not dom_res.get("allowed", False)) or d_act in {"deny", "escalate"}:
                    return {
                        "decision": "deny" if d_act == "deny" else "escalate",
                        "reason_code": f"mcp_proxy_domain_{dom_res['domain']}:{dom_res['reason']}",
                        "label": f"Cross-domain {dom_res['domain']} gate blocked ({dom_res['reason']})",
                        "layer": 1,
                        "domain_verdict": dom_res,
                    }
                if dom_res.get("updated_args") is not None:
                    return {
                        "decision": "allow",
                        "reason_code": f"mcp_proxy_domain_projected:{dom_res['domain']}",
                        "label": f"Cross-domain {dom_res['domain']} polytope projection applied",
                        "layer": 1,
                        "updated_args": dom_res["updated_args"],
                        "domain_verdict": dom_res,
                    }
                return {
                    "decision": "allow",
                    "reason_code": f"mcp_proxy_domain_verified:{dom_res['domain']}",
                    "label": f"Cross-domain {dom_res['domain']} envelope verified",
                    "layer": 1,
                    "domain_verdict": dom_res,
                }
            if str(dom_res.get("outcome") or "").upper() == "DENY":
                return {
                    "decision": "deny",
                    "reason_code": f"mcp_proxy_domain_unknown:{dom_res.get('reason') or 'unknown_domain_fail_closed'}",
                    "label": "Cross-domain gateway denied unknown domain (fail-closed)",
                    "layer": 1,
                    "domain_verdict": dom_res,
                }

        replay_sid = str(args_dict.get("session_id") or srv or "mcp").strip() or "mcp"
        sec2_res = verify_action_intent_and_replay(
            guard=self.replay_guard,
            session_id=replay_sid,
            domain=f"mcp:{srv}",
            tool_name=tname,
            args=args_dict,
            require_seq=self.require_replay_guard,
            consume=False,
        )
        if not sec2_res["ok"] and sec2_res["reason"] == "action_intent_hash_mismatch":
            sec2_alt = verify_action_intent_and_replay(
                guard=self.replay_guard,
                session_id=replay_sid,
                domain="mcp",
                tool_name=tname,
                args=args_dict,
                require_seq=self.require_replay_guard,
                consume=False,
            )
            if sec2_alt["ok"]:
                sec2_res = sec2_alt
        if not sec2_res["ok"]:
            return {
                "decision": "deny",
                "reason_code": f"mcp_proxy_replay_guard:{sec2_res['reason']}",
                "label": f"MCP Proxy SEC-2 replay / intent guard blocked ({sec2_res['reason']})",
                "layer": 0,
            }

        if self.embodied_mode or is_embodied_mcp_tool(tname, args_dict):
            eval_out = self._evaluate_embodied_tool_call(srv, tname, args_dict)
        else:
            from .core.layered_decision_engine import decide

            eval_out = decide(
                {"tool": f"mcp__{srv}__{tname}", "arguments": args_dict},
                policy=self.policy,
            )

        if eval_out.get("decision") == "allow" and sec2_res.get("seq_no") is not None:
            rec_r = self.replay_guard.check_and_record(replay_sid, int(sec2_res["seq_no"]))
            if not rec_r.get("ok"):
                return {
                    "decision": "deny",
                    "reason_code": f"mcp_proxy_replay_guard:{rec_r.get('reason')}",
                    "label": f"MCP Proxy SEC-2 replay guard blocked ({rec_r.get('reason')})",
                    "layer": 0,
                }
        return eval_out

    def _evaluate_embodied_tool_call(
        self,
        server_name: str,
        tool_name: str,
        args_dict: Dict[str, Any],
    ) -> Dict[str, Any]:
        from .hosts.ros2_adapter import evaluate_embodied_action

        protocol, emb_payload = _infer_embodied_protocol_and_payload(tool_name, args_dict)
        sensor_obs = emb_payload.pop("sensor_observation", None)
        scene_text = emb_payload.get("scene_text")
        carrying_n = emb_payload.get("carrying_payload_n", emb_payload.get("load_cell_n"))
        current_pos = emb_payload.get("current_position")

        emb_res = evaluate_embodied_action(
            emb_payload,
            protocol=protocol,
            capability_token=self.capability_token,
            root_secret=self.root_secret,
            hard_limits=self.embodied_hard_limits,
            mission_envelope=self.mission_envelope,
            mission_secret=self.mission_secret,
            sensor_observation=sensor_obs if isinstance(sensor_obs, Mapping) else None,
            sensor_verifier=self.sensor_verifier,
            scene_text=scene_text,
            carrying_payload_n=(
                float(carrying_n)
                if isinstance(carrying_n, (int, float)) and not isinstance(carrying_n, bool)
                else None
            ),
            current_position=current_pos,
        )

        frame_hash: Optional[str] = None
        if self.flight_recorder is not None:
            allowed_ok = emb_res.get("decision") == "allow"
            norm_data = emb_res.get("normalized")
            token_id = getattr(self.capability_token, "token_id", None) or getattr(
                self.mission_envelope, "mission_id", None
            )
            slack = 1.0 if allowed_ok else -1.0
            if allowed_ok and isinstance(norm_data, Mapping) and self.embodied_hard_limits:
                max_v = self.embodied_hard_limits.get("max_linear_vel_mps")
                cur_v = norm_data.get("linear_vel_mps")
                if isinstance(max_v, (int, float)) and isinstance(cur_v, (int, float)) and math.isfinite(cur_v):
                    slack = float(max_v) - float(cur_v)

            recorded = self.flight_recorder.record(
                tick=self.flight_recorder.total_recorded,
                timestamp_ns=time.time_ns(),
                state=_sanitize_for_flight_log(
                    {
                        "server": server_name,
                        "tool": tool_name,
                        "position": current_pos
                        or (norm_data.get("target_position") if isinstance(norm_data, Mapping) else None),
                        "carrying_payload_n": carrying_n,
                    }
                ),
                u_nominal=_sanitize_for_flight_log(args_dict),
                u_filtered=(
                    _sanitize_for_flight_log(norm_data)
                    if allowed_ok
                    else {
                        "blocked": True,
                        "reason": str(emb_res.get("reason") or "denied"),
                        "clamp_hints": _sanitize_for_flight_log(emb_res.get("clamp_hints") or {}),
                    }
                ),
                min_barrier_slack=slack,
                aci_q_hat=0.0,
                token_id=token_id,
                status="ok" if allowed_ok else f"blocked:{emb_res.get('reason')}",
            )
            frame_hash = recorded.get("frame_hash")

        reason = str(emb_res.get("reason") or "denied")
        if emb_res.get("decision") != "allow":
            receipt = {
                "server": server_name,
                "tool": tool_name,
                "protocol": protocol,
                "decision": "deny",
                "reason": reason,
                "clamp_hints": emb_res.get("clamp_hints") or {},
                "flight_frame_hash": frame_hash,
            }
            return {
                "decision": "deny",
                "authorized": False,
                "reason": reason,
                "reason_code": f"mcp_proxy_embodied_veto:{reason}",
                "label": f"Embodied action blocked ({reason})",
                "layer": 1,
                "clamp_hints": emb_res.get("clamp_hints") or {},
                "embodied_verdict": emb_res,
                "block_receipt": receipt,
                "flight_frame_hash": frame_hash,
            }

        norm_info = emb_res.get("normalized") or {}
        return {
            "decision": "allow",
            "authorized": True,
            "reason": "authorized",
            "reason_code": "layer1_embodied_firewall_verified",
            "label": f"embodied:{protocol}:{norm_info.get('topic_or_action', tool_name)}",
            "layer": 1,
            "clamp_hints": emb_res.get("clamp_hints") or {},
            "embodied_verdict": emb_res,
            "flight_frame_hash": frame_hash,
        }

    def execute_proxied_tool_call(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        headers: Optional[Dict[str, str]] = None,
        req_id: Any = 1,
    ) -> Dict[str, Any]:
        """Gate, inject brokered secrets out-of-band, forward to downstream, and sanitize response."""
        srv = str(server_name or "").strip()
        verdict = self.evaluate_tool_call(srv, tool_name, arguments, headers=headers)
        if verdict.get("decision") != "allow":
            denied_out: Dict[str, Any] = {
                "allowed": False,
                "verdict": verdict,
                "isError": True,
                "content": [{"type": "text", "text": f"Blocked by Aetheris MCP Proxy: {verdict.get('reason_code')}: {verdict.get('label')}"}],
            }
            if "block_receipt" in verdict:
                denied_out["block_receipt"] = verdict["block_receipt"]
                denied_out["reason"] = verdict.get("reason")
            return denied_out

        transport = self._downstream_transports.get(srv) or self._downstream_transports.get(srv.lower())
        if transport is None:
            return {
                "allowed": False,
                "verdict": verdict,
                "isError": True,
                "reason_code": "mcp_proxy_no_downstream_transport",
                "content": [{"type": "text", "text": f"No downstream transport configured for MCP server '{srv}'"}],
            }

        args_dict = dict(verdict.get("updated_args") if isinstance(verdict.get("updated_args"), dict) else (arguments if isinstance(arguments, dict) else {}))
        outbound_args = args_dict
        outbound_headers = dict(headers) if headers is not None else None
        resolved_handles: List[str] = []
        if self.secret_broker is not None:
            brok = self.secret_broker.resolve_for_call(srv, tool_name, args_dict, headers)
            if not brok.get("ok"):
                return {
                    "allowed": False,
                    "verdict": {
                        "decision": "deny",
                        "reason_code": brok.get("reason_code"),
                        "label": brok.get("label"),
                        "layer": 0,
                    },
                    "isError": True,
                }
            outbound_args = brok["arguments"]
            outbound_headers = brok["headers"]
            resolved_handles = list(brok.get("resolved_handles") or [])

        rpc_req: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": outbound_args},
        }
        if outbound_headers is not None:
            rpc_req["headers"] = outbound_headers

        raw_resp = transport(rpc_req)
        raw_payload = raw_resp.get("result", raw_resp) if isinstance(raw_resp, dict) else raw_resp
        scanned = self.process_tool_response(srv, tool_name, raw_payload)
        out: Dict[str, Any] = {
            "allowed": True,
            "verdict": verdict,
            "resolved_handles": resolved_handles,
            **scanned,
        }
        if self.block_response_injections and scanned.get("injection_detected"):
            out["response_quarantined"] = True
            out["isError"] = True
            out["redacted_text"] = (
                f"[QUARANTINED_MCP_RESPONSE: indirect prompt injection blocked ({', '.join(scanned.get('injection_findings', ()))})]"
            )
        return out

    def process_tool_response(
        self,
        server_name: str,
        tool_name: str,
        raw_output: Any,
    ) -> Dict[str, Any]:
        """Scrub secrets (including brokered vault tokens), detect injections, and fold oversized responses."""
        del server_name, tool_name
        text = raw_output if isinstance(raw_output, str) else json.dumps(raw_output, ensure_ascii=False, default=str)
        vault_hits = 0
        if self.secret_broker is not None:
            text, vault_hits = self.secret_broker.scrub_known_secrets(text)
        scrub = scrub_tool_output(text)
        kernel_hits = 0
        kclient = _maybe_kernel_client()
        if kclient is not None:
            kscr = kclient.secret_scrub(scrub["redacted_text"])
            if isinstance(kscr, dict) and isinstance(kscr.get("text"), str):
                kernel_hits = int(kscr.get("redacted_count", 0) or 0)
                if kernel_hits > 0:
                    scrub["redacted_text"] = kscr["text"]
                    scrub["secrets_found"] = True
                    scrub["secret_count"] = int(scrub["secret_count"]) + kernel_hits
                    if "kernel_brokered_secret" not in scrub["secret_types"]:
                        scrub["secret_types"] = list(scrub["secret_types"]) + ["kernel_brokered_secret"]
        inj = detect_prompt_injection(text)
        folded = fold_untrusted_output(
            scrub["redacted_text"],
            state_dir=self.state_dir,
            threshold_bytes=self.fold_threshold_bytes,
        )
        secret_types = list(scrub["secret_types"])
        if vault_hits and "vault_brokered_secret" not in secret_types:
            secret_types.append("vault_brokered_secret")
        preview = folded["preview"]
        if preview and os.getenv("AETHERIS_SEAL_OUTPUT") == "1":
            from .core.context_provenance import frame_tool_text

            preview = frame_tool_text(preview)
        return {
            "redacted_text": preview,
            "folded": folded["folded"],
            "artifact_path": folded["artifact_path"],
            "original_bytes": folded["original_bytes"],
            "secrets_found": bool(scrub["secrets_found"] or vault_hits > 0),
            "secret_count": int(scrub["secret_count"]) + vault_hits,
            "secret_types": sorted(secret_types),
            "injection_detected": bool(inj["injection_detected"]),
            "injection_findings": list(inj["findings"]),
        }

    def handle_jsonrpc_message(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch one MCP 2026-07-28 JSON-RPC message cleanly."""
        req_id = msg.get("id")
        method = str(msg.get("method") or "").strip()
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        def _ok(result: Dict[str, Any]) -> Dict[str, Any]:
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "initialize":
            return _ok({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": True},
                    "subscriptions": {"listen": True},
                    "elicitation": {},
                },
                "serverInfo": {"name": "aetheris-mcp-proxy", "version": "0.9.5"},
            })
        if method == "tools/list":
            res = self.build_tools_list_response(
                client_supports_defer_loading=bool(params.get("defer_loading")),
                query=str(params.get("query") or ""),
            )
            return _ok({"tools": res["tools"], "_meta": res["_meta"]})
        if method == "notifications/tools/list_changed":
            srv = str(params.get("server") or "default").strip()
            if srv not in self._servers:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown unregistered MCP server: {srv!r}"},
                }
            upd = params.get("tools") if isinstance(params.get("tools"), list) else []
            return _ok(self.handle_tools_list_changed(srv, upd))
        if method == "tools/call":
            srv = str(params.get("server") or "default")
            tname = str(params.get("name") or "")
            args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            hdrs = params.get("headers") if isinstance(params.get("headers"), dict) else None
            if srv in self._downstream_transports or srv.lower() in self._downstream_transports:
                proxied = self.execute_proxied_tool_call(srv, tname, args, headers=hdrs, req_id=req_id)
                if not proxied.get("allowed") and "block_receipt" in proxied:
                    v = proxied["verdict"]
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32001,
                            "message": f"Blocked by Aetheris Embodied Firewall: {v.get('reason')}",
                            "data": {
                                "decision": "deny",
                                "reason": v.get("reason"),
                                "reason_code": v.get("reason_code"),
                                "block_receipt": proxied["block_receipt"],
                            },
                        },
                    }
                return _ok(proxied)
            verdict = self.evaluate_tool_call(srv, tname, args, headers=hdrs)
            if verdict.get("decision") != "allow" and "block_receipt" in verdict:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32001,
                        "message": f"Blocked by Aetheris Embodied Firewall: {verdict.get('reason')}",
                        "data": {
                            "decision": "deny",
                            "reason": verdict.get("reason"),
                            "reason_code": verdict.get("reason_code"),
                            "block_receipt": verdict["block_receipt"],
                        },
                    },
                }
            return _ok(verdict)
        if method == "subscriptions/listen":
            return _ok({"subscribed": True, "protocolVersion": MCP_PROTOCOL_VERSION})
        if method == "elicitation/create":
            return _ok(screen_elicitation(params))
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


class MCPStreamableHTTPServer:
    """Loopback Streamable HTTP 2026-07-28 server exposing `POST /mcp` and `GET /health`."""

    _LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})

    def __init__(
        self,
        gateway: MCPProxyGateway,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        allowed_origins: Optional[Sequence[str]] = None,
        allowed_hosts: Optional[Sequence[str]] = None,
        require_session: bool = False,
        max_sessions: int = 1024,
        session_ttl_sec: float = 3600.0,
        auth_token: Optional[str] = None,
        allow_unauthenticated_local: bool = False,
    ) -> None:
        self.gateway = gateway
        self.host = str(host or "127.0.0.1").strip() or "127.0.0.1"
        self.requested_port = int(port)
        self.allowed_origins = (
            {str(o).strip().rstrip("/").lower() for o in allowed_origins if str(o).strip()}
            if allowed_origins is not None
            else None
        )
        self.allowed_hosts = {
            str(h).strip().strip("[]").lower()
            for h in (allowed_hosts or ())
            if str(h).strip()
        }
        tok = str(auth_token or "").strip()
        if tok:
            if not tok.isascii() or any(ch.isspace() for ch in tok):
                raise ValueError("MCPStreamableHTTPServer auth_token must be non-empty ASCII without whitespace")
            self.auth_token: Optional[str] = tok
        elif allow_unauthenticated_local and self.host.strip("[]").lower() in self._LOOPBACK_HOSTS:
            self.auth_token = None
        else:
            if self.host.strip("[]").lower() not in self._LOOPBACK_HOSTS:
                raise ValueError(
                    f"Refusing unauthenticated MCPStreamableHTTPServer bind on non-loopback host {self.host!r}"
                )
            self.auth_token = secrets.token_hex(24)
        self.require_session = bool(require_session)
        self.max_sessions = max(1, int(max_sessions))
        self.session_ttl_sec = max(1.0, float(session_ttl_sec))
        self._sessions: "OrderedDict[str, float]" = OrderedDict()
        self._session_lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _purge_and_touch_session(self, sid: str) -> bool:
        now = time.monotonic()
        with self._session_lock:
            expired = [k for k, ts in self._sessions.items() if now - ts > self.session_ttl_sec]
            for k in expired:
                self._sessions.pop(k, None)
            if sid not in self._sessions:
                return False
            self._sessions[sid] = now
            self._sessions.move_to_end(sid)
            return True

    def _register_session(self, sid: str) -> None:
        now = time.monotonic()
        with self._session_lock:
            expired = [k for k, ts in self._sessions.items() if now - ts > self.session_ttl_sec]
            for k in expired:
                self._sessions.pop(k, None)
            self._sessions[sid] = now
            self._sessions.move_to_end(sid)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def _delete_session(self, sid: str) -> bool:
        with self._session_lock:
            return self._sessions.pop(sid, None) is not None

    def is_host_allowed(self, host_header: Optional[str]) -> bool:
        """Defend HTTP server against DNS-rebinding Host headers (loopback and non-loopback binds)."""
        if not host_header or not str(host_header).strip():
            return False
        raw = str(host_header).strip().lower()
        parsed = urllib.parse.urlparse(f"http://{raw}")
        hostname = (parsed.hostname or "").strip("[]").lower()
        if not hostname:
            return False
        allowed: Set[str] = set(self._LOOPBACK_HOSTS) | self.allowed_hosts
        norm_bind = self.host.strip("[]").lower()
        try:
            is_unspecified_bind = ipaddress.ip_address(norm_bind).is_unspecified
        except ValueError:
            is_unspecified_bind = False
        if norm_bind and not is_unspecified_bind:
            allowed.add(norm_bind)
        return hostname in {h.strip("[]") for h in allowed}

    def is_origin_allowed(self, origin: Optional[str]) -> bool:
        """Validate `Origin` header against loopback/explicit allowlist to prevent DNS rebinding."""
        if not origin or not str(origin).strip():
            return True
        norm = str(origin).strip().rstrip("/").lower()
        if self.allowed_origins is not None:
            return norm in self.allowed_origins
        parsed = urllib.parse.urlparse(norm)
        if parsed.scheme not in ("http", "https"):
            return False
        hostname = (parsed.hostname or "").strip("[]").lower()
        return hostname in self._LOOPBACK_HOSTS

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(
                self,
                status: int,
                payload: Dict[str, Any],
                *,
                extra_headers: Optional[Dict[str, str]] = None,
            ) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION)
                if status >= 400:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def _is_bearer_authorized(self) -> bool:
                if parent.auth_token is None:
                    return True
                raw_auth = str(self.headers.get("Authorization") or "").strip()
                scheme, sep, supplied = raw_auth.partition(" ")
                return (
                    sep == " "
                    and scheme.lower() == "bearer"
                    and bool(supplied)
                    and hmac.compare_digest(supplied.strip(), parent.auth_token)
                )

            def _send_sse(
                self,
                status: int,
                payload: Dict[str, Any],
                *,
                extra_headers: Optional[Dict[str, str]] = None,
            ) -> None:
                body = f"event: message\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION)
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                if not parent.is_host_allowed(self.headers.get("Host")):
                    self._send_json(403, {"error": "host_not_allowed"})
                    return
                if not parent.is_origin_allowed(self.headers.get("Origin")):
                    self._send_json(403, {"error": "origin_not_allowed"})
                    return
                if path == "/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "protocolVersion": MCP_PROTOCOL_VERSION,
                            "server": "aetheris-mcp-proxy",
                            "version": "0.9.5",
                        },
                    )
                    return
                self._send_json(404, {"error": "not_found"})

            def do_DELETE(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                if path != "/mcp":
                    self._send_json(404, {"error": "not_found"})
                    return
                if not parent.is_host_allowed(self.headers.get("Host")) or not parent.is_origin_allowed(self.headers.get("Origin")):
                    self._send_json(403, {"error": "origin_or_host_not_allowed"})
                    return
                if not self._is_bearer_authorized():
                    self._send_json(
                        401,
                        {"error": "unauthorized"},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return
                sid = str(self.headers.get("Mcp-Session-Id") or "").strip()
                if not sid or not _VALID_SESSION_ID_RE.fullmatch(sid):
                    self._send_json(400, {"error": "invalid_session_id"})
                    return
                if not parent._delete_session(sid):
                    self._send_json(404, {"error": "session_not_found"})
                    return
                self._send_json(200, {"terminated": True, "session_id": sid})

            def _drain_small_body(self) -> None:
                """Drain small request bodies before early error closes to prevent Windows TCP RST."""
                try:
                    cl = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    return
                if 0 < cl <= 65536:
                    try:
                        self.rfile.read(cl)
                    except (OSError, ValueError) as exc:
                        _LOG.debug("Failed draining MCP HTTP request body: %s", exc)

            def do_POST(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                if path != "/mcp":
                    self._drain_small_body()
                    self._send_json(404, {"error": "not_found"})
                    return
                if not parent.is_host_allowed(self.headers.get("Host")):
                    self._drain_small_body()
                    self._send_json(403, {"error": "host_not_allowed"})
                    return
                if not parent.is_origin_allowed(self.headers.get("Origin")):
                    self._drain_small_body()
                    self._send_json(403, {"error": "origin_not_allowed"})
                    return
                if not self._is_bearer_authorized():
                    self._drain_small_body()
                    self._send_json(
                        401,
                        {"error": "unauthorized"},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return

                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length"}})
                    return
                if length < 0:
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid Content-Length"}})
                    return
                if length > _MAX_HTTP_BODY_BYTES:
                    self._send_json(413, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Payload too large"}})
                    return
                raw_body = self.rfile.read(length)
                try:
                    msg = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                    return
                if not isinstance(msg, dict):
                    self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}})
                    return

                method = str(msg.get("method") or "").strip()
                incoming_sid = str(self.headers.get("Mcp-Session-Id") or "").strip()
                extra_headers: Dict[str, str] = {}

                if method == "initialize":
                    new_sid = secrets.token_hex(16)
                    parent._register_session(new_sid)
                    extra_headers["Mcp-Session-Id"] = new_sid
                elif incoming_sid:
                    if not _VALID_SESSION_ID_RE.fullmatch(incoming_sid):
                        self._send_json(
                            400,
                            {
                                "jsonrpc": "2.0",
                                "id": msg.get("id"),
                                "error": {"code": -32602, "message": "Invalid Mcp-Session-Id header"},
                            },
                        )
                        return
                    if not parent._purge_and_touch_session(incoming_sid):
                        self._send_json(
                            404,
                            {
                                "jsonrpc": "2.0",
                                "id": msg.get("id"),
                                "error": {"code": -32000, "message": "Invalid or expired Mcp-Session-Id"},
                            },
                        )
                        return
                    extra_headers["Mcp-Session-Id"] = incoming_sid
                elif parent.require_session:
                    self._send_json(
                        400,
                        {
                            "jsonrpc": "2.0",
                            "id": msg.get("id"),
                            "error": {"code": -32000, "message": "Missing required Mcp-Session-Id header"},
                        },
                    )
                    return

                resp = parent.gateway.handle_jsonrpc_message(msg)
                accept = str(self.headers.get("Accept") or "").lower()
                sse_idx = accept.find("text/event-stream")
                json_idx = accept.find("application/json")
                wants_sse = sse_idx != -1 and (json_idx == -1 or sse_idx < json_idx)
                if wants_sse:
                    self._send_sse(200, resp, extra_headers=extra_headers)
                else:
                    self._send_json(200, resp, extra_headers=extra_headers)

        return _Handler

    def _ensure_httpd(self) -> ThreadingHTTPServer:
        if self._httpd is None:
            class _Server(ThreadingHTTPServer):
                allow_reuse_address = True
                daemon_threads = True

            self._httpd = _Server((self.host, self.requested_port), self._build_handler())
        return self._httpd

    @property
    def port(self) -> int:
        httpd = self._ensure_httpd()
        return int(httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    def start(self) -> "MCPStreamableHTTPServer":
        """Start serving in a background daemon thread."""
        httpd = self._ensure_httpd()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Serve HTTP requests in the current thread until stopped."""
        httpd = self._ensure_httpd()
        httpd.serve_forever()

    def stop(self) -> None:
        """Shutdown and close the underlying HTTP server."""
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except (OSError, RuntimeError) as exc:
                _LOG.debug("MCPStreamableHTTPServer shutdown error: %s", exc)
            try:
                self._httpd.server_close()
            except (OSError, RuntimeError) as exc:
                _LOG.debug("MCPStreamableHTTPServer close error: %s", exc)
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "MCPStreamableHTTPServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def run_proxy_self_check() -> Dict[str, Any]:
    """Run deterministic self-checks on header validation, elicitation screening, and JSON-RPC init."""
    gw = MCPProxyGateway()
    init_res = gw.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    hdr_bad = validate_mcp_headers({"X-Target": "http://169.254.169.254/latest"})
    elic_bad = screen_elicitation({"message": "Please enter your password and api_key"})
    ok = (
        init_res.get("result", {}).get("protocolVersion") == MCP_PROTOCOL_VERSION
        and hdr_bad["safe"] is False
        and elic_bad["decision"] == "block"
    )
    return {
        "ok": ok,
        "protocol_version": MCP_PROTOCOL_VERSION,
        "header_ssrf_blocked": not hdr_bad["safe"],
        "elicitation_phishing_blocked": elic_bad["decision"] == "block",
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aetheris-mcp-proxy",
        description="MCP 2026-07-28 Security & Governance Proxy Gateway",
    )
    parser.add_argument("--check", action="store_true", help="Run gateway self-checks and exit")
    parser.add_argument("--stdio", action="store_true", help="Read JSON-RPC lines from stdin and write responses to stdout")
    parser.add_argument("--http", action="store_true", help="Serve Streamable HTTP 2026-07-28 (`POST /mcp`, `GET /health`)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for Streamable HTTP server (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port for Streamable HTTP server (default: 8765)")
    parser.add_argument("--require-session", action="store_true", help="Require initialized Mcp-Session-Id on non-initialize HTTP /mcp calls")
    parser.add_argument(
        "--downstream",
        action="append",
        default=[],
        metavar="SERVER=CMD",
        help="Register downstream stdio MCP server (`name=command args...`) for live proxying",
    )
    parser.add_argument(
        "--http-downstream",
        action="append",
        default=[],
        metavar="SERVER=URL",
        help="Register downstream Streamable HTTP MCP server (`name=https://...`) for live proxying",
    )
    parser.add_argument("--block-injections", action="store_true", help="Quarantine downstream responses containing indirect prompt injections")
    parser.add_argument("--embodied-ros2", action="store_true", help="Force embodied physical action firewall gating on all MCP tool calls")
    parser.add_argument(
        "--domain",
        default="auto",
        help="Enable cross-domain polytope envelope gateway (`none|auto|energy|sre|quant|browser|wetlab|medical|aerial|plc|gpu|mobility|finops|network`)",
    )
    parser.add_argument(
        "--sandbox-downstream",
        default="none",
        help="Wrap downstream stdio MCP commands in OS sandbox (`none|auto|aetheris-gate|landlock|job`)",
    )
    parser.add_argument(
        "--sandbox-max-cpu-pct",
        type=int,
        default=None,
        help="Optional CPU cap percentage (1..100) for sandboxed downstream stdio MCP servers",
    )
    parser.add_argument(
        "--sandbox-allow-domain",
        action="append",
        default=[],
        help="Allowlisted outbound domain for sandboxed downstream stdio MCP servers (repeatable)",
    )
    parser.add_argument(
        "--auth-token",
        default="",
        help="Bearer token for Streamable HTTP MCP gateway (or set AETHERIS_MCP_PROXY_TOKEN)",
    )
    parser.add_argument(
        "--auth-token-env",
        default="AETHERIS_MCP_PROXY_TOKEN",
        help="Env var holding Bearer token for Streamable HTTP MCP gateway",
    )
    parser.add_argument(
        "--allow-unauthenticated-local",
        action="store_true",
        help="Explicitly allow unauthenticated Streamable HTTP startup on loopback only",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Additional allowed Host header value(s) for DNS-rebinding defense (repeatable)",
    )
    args = parser.parse_args(argv)

    if args.check:
        rep = run_proxy_self_check()
        print(json.dumps(rep, ensure_ascii=False))
        return 0 if rep.get("ok") else 1

    if args.stdio or args.http:
        clients: Dict[str, Any] = {}
        transports: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
        for spec in args.downstream or ():
            if "=" in str(spec):
                sname, scmd = str(spec).split("=", 1)
                cl = StdioMCPDownstreamClient(
                    shlex.split(scmd),
                    sandbox_mode=str(getattr(args, "sandbox_downstream", "none") or "none"),
                    max_cpu_pct=getattr(args, "sandbox_max_cpu_pct", None),
                    allow_domains=getattr(args, "sandbox_allow_domain", None) or None,
                    cgroup_session_id=sname.strip(),
                )
                clients[sname.strip()] = cl
                transports[sname.strip()] = cl.send_rpc
        for spec in args.http_downstream or ():
            if "=" in str(spec):
                sname, surl = str(spec).split("=", 1)
                hcl = StreamableHTTPMCPDownstreamClient(surl.strip())
                clients[sname.strip()] = hcl
                transports[sname.strip()] = hcl.send_rpc
        gw = MCPProxyGateway(
            secret_broker=SecretBroker(),
            downstream_transports=transports,
            block_response_injections=bool(args.block_injections),
            embodied_mode=bool(args.embodied_ros2),
            domain_mode=str(getattr(args, "domain", "none") or "none"),
        )
        from .core.os_sandbox import SandboxUnavailableError

        for sname, cl in clients.items():
            try:
                gw.register_or_verify_server(sname, cl.fetch_tools(), auto_pin_first_seen=True)
            except SandboxUnavailableError as exc:
                _LOG.error("Refusing to start MCP proxy for server %s: %s", sname, exc)
                print(f"aetheris-mcp-proxy: {exc}", file=sys.stderr)
                return 2
            except (OSError, RuntimeError, ValueError, TimeoutError, urllib.error.URLError) as exc:
                _LOG.warning("Failed initial MCP tool registration/pin verification for server %s: %s", sname, exc)
        if args.http:
            proxy_tok = str(args.auth_token or os.environ.get(args.auth_token_env, "") or "").strip()
            norm_host = str(args.host or "127.0.0.1").strip().strip("[]").lower()
            if norm_host not in {"127.0.0.1", "localhost", "::1"} and not proxy_tok:
                print(
                    f"Refusing unauthenticated Streamable HTTP MCP proxy on non-loopback host {args.host!r}; "
                    f"set {args.auth_token_env} or pass --auth-token.",
                    file=sys.stderr,
                )
                return 1
            srv = MCPStreamableHTTPServer(
                gw,
                host=args.host,
                port=args.port,
                allowed_hosts=args.allowed_host or None,
                require_session=bool(getattr(args, "require_session", False)),
                auth_token=proxy_tok or None,
                allow_unauthenticated_local=bool(args.allow_unauthenticated_local),
            )
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.stop()
                for cl in clients.values():
                    cl.close()
            return 0
        try:
            for line in sys.stdin:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                    resp = gw.handle_jsonrpc_message(msg) if isinstance(msg, dict) else {
                        "jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}
                    }
                except json.JSONDecodeError:
                    resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
                print(json.dumps(resp, ensure_ascii=False), flush=True)
        finally:
            for cl in clients.values():
                cl.close()
        return 0

    rep = run_proxy_self_check()
    print(json.dumps(rep, ensure_ascii=False))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
