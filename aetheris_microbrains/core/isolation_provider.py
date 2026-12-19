"""Explicit runtime-isolation providers, separate from policy enforcement.

Policy enforcement answers *what is allowed*; isolation answers *what the
process is physically able to do*.  The governance core stays
platform-independent by depending only on this interface, and a deployment
declares the isolation capabilities it requires instead of assuming that a
policy decision equals containment.

Providers are selected fail-closed: no available provider satisfying every
required capability means an error, never a silent downgrade.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Mapping, Optional, Protocol, Sequence, runtime_checkable

ISOLATION_CAPABILITIES = frozenset({
    "filesystem_containment",
    "network_denial",
    "process_restriction",
    "ipc_restriction",
    "user_namespace",
    "seccomp",
    "landlock",
    "job_object",
})


class IsolationSelectionError(PermissionError):
    """No available isolation provider satisfies the declared requirement."""


@dataclass(frozen=True)
class IsolationCapabilities:
    names: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        normalized = frozenset(str(n) for n in self.names)
        unknown = normalized - ISOLATION_CAPABILITIES
        if unknown:
            raise ValueError(f"unknown isolation capabilities: {sorted(unknown)}")
        object.__setattr__(self, "names", normalized)

    def has(self, name: str) -> bool:
        return str(name) in self.names

    def missing(self, required: Sequence[str]) -> FrozenSet[str]:
        return frozenset(str(r) for r in required) - self.names

    def to_dict(self) -> Dict[str, Any]:
        return {"capabilities": sorted(self.names)}


@runtime_checkable
class IsolationProvider(Protocol):
    name: str

    def available(self) -> bool: ...

    def capabilities(self) -> IsolationCapabilities: ...

    def describe(self) -> Dict[str, Any]: ...


@dataclass
class NullIsolationProvider:
    """Explicitly unisolated - only acceptable when nothing is required."""

    name: str = "none"

    def available(self) -> bool:
        return True

    def capabilities(self) -> IsolationCapabilities:
        return IsolationCapabilities()

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "available": True, "capabilities": [],
                "note": "explicitly unisolated; policy enforcement only"}


@dataclass
class OsSandboxProvider:
    """Wraps the existing OS sandbox command builder (Landlock/seccomp/Job Objects/bwrap/seatbelt)."""

    mode: str = "auto"
    project_dir: Optional[str] = None
    deny_net: bool = False
    seccomp_profile: Optional[str] = None
    unshare: bool = False
    name: str = "os_sandbox"

    def _resolved_backend(self) -> Optional[str]:
        from .os_sandbox import resolve_sandbox_backend

        return resolve_sandbox_backend(self.mode)

    def wrap(self, command: str) -> Optional[str]:
        from .os_sandbox import build_os_sandbox_command, sandbox_limits_from_env

        limits = sandbox_limits_from_env()
        return build_os_sandbox_command(
            command,
            self.mode,
            self.project_dir,
            deny_net=self.deny_net,
            seccomp_profile=self.seccomp_profile,
            unshare=self.unshare,
            **limits,
        )

    def available(self) -> bool:
        return self._resolved_backend() is not None and self.wrap("true") is not None

    def capabilities(self) -> IsolationCapabilities:
        import shutil
        from .os_sandbox import sandbox_capabilities, sandbox_limits_from_env

        backend = self._resolved_backend()
        if backend is None or self.wrap("true") is None:
            return IsolationCapabilities()
        limits = sandbox_limits_from_env()
        has_limits = any(v is not None and v > 0 for v in limits.values())
        limits_applied = bool(backend == "bwrap" and has_limits and shutil.which("prlimit"))
        return IsolationCapabilities(
            sandbox_capabilities(
                backend,
                deny_net=self.deny_net,
                seccomp_profile=self.seccomp_profile,
                unshare=self.unshare,
                limits_applied=limits_applied,
            )
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "backend": self._resolved_backend(),
            "available": self.available(),
            "mode": self.mode,
            "deny_net": self.deny_net,
            "capabilities": sorted(self.capabilities().names),
        }


def select_provider(providers: Sequence[IsolationProvider], required: Sequence[str]) -> IsolationProvider:
    """First available provider satisfying every required capability (or raise)."""
    req = frozenset(str(r) for r in required)
    unknown = req - ISOLATION_CAPABILITIES
    if unknown:
        raise ValueError(f"unknown isolation capabilities: {sorted(unknown)}")
    for provider in providers:
        if provider.available() and not provider.capabilities().missing(req):
            return provider
    raise IsolationSelectionError(
        f"no available isolation provider satisfies {sorted(req)}; refusing to run unisolated"
    )


def isolation_report(provider: IsolationProvider, required: Sequence[str]) -> Dict[str, Any]:
    caps = provider.capabilities()
    missing = caps.missing(required)
    return {
        "provider": provider.name,
        "available": provider.available(),
        "required": sorted(str(r) for r in required),
        "capabilities": sorted(caps.names),
        "missing": sorted(missing),
        "satisfied": not missing,
        "describe": provider.describe(),
    }


def compile_sandbox_profile_from_policy(
    policy_ir: Mapping[str, Any],
    *,
    workspace_dir: str,
    platform: Optional[str] = None,
    deny_net: bool = True,
) -> Dict[str, Any]:
    """Compile a canonical Policy IR / protected-path mapping into an OS sandbox spec."""
    target_os = str(platform or sys.platform).strip().lower()
    ws = str(workspace_dir or ".").strip() or "."
    protected = [str(p) for p in (policy_ir.get("protected_paths") or ()) if str(p).strip()]
    allow_domains = [str(d) for d in (policy_ir.get("allowed_web_domains") or ()) if str(d).strip()]
    if target_os.startswith("linux"):
        argv = [
            "bwrap",
            "--unshare-all",
            *([] if not deny_net else ["--unshare-net"]),
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
            "--bind",
            ws,
            ws,
            "--chdir",
            ws,
            "--die-with-parent",
        ]
        for p in protected:
            if p.startswith("/"):
                argv.extend(["--ro-bind-try", p, p])
        return {
            "platform": "linux",
            "backend": "bwrap",
            "deny_net": bool(deny_net),
            "argv": argv,
            "protected_paths": protected,
            "allowed_domains": allow_domains,
        }
    if target_os == "darwin":
        deny_net_rule = "(deny network-outbound)" if deny_net else "(allow network-outbound)"
        protected_rules = " ".join(f'(subpath "{p}")' for p in protected if "/" in p)
        profile_lines = [
            "(version 1)",
            "(deny default)",
            "(allow process-exec process-fork)",
            "(allow file-read*)",
            f'(allow file-write* (subpath "{ws}"))',
        ]
        if protected_rules:
            profile_lines.append(f"(deny file-write* {protected_rules})")
        profile_lines.append(deny_net_rule)
        return {
            "platform": "darwin",
            "backend": "seatbelt",
            "deny_net": bool(deny_net),
            "argv": ["sandbox-exec", "-p", "\n".join(profile_lines)],
            "profile": "\n".join(profile_lines),
            "protected_paths": protected,
            "allowed_domains": allow_domains,
        }
    argv = [
        "aetheris-gate",
        "sandbox",
        "--cwd",
        ws,
        "--rw",
        ws,
        "--strip-secrets",
    ]
    if deny_net:
        argv.append("--deny-net")
    for dom in allow_domains:
        argv.extend(["--allow-domain", dom])
    return {
        "platform": target_os,
        "backend": "aetheris_gate_sandbox",
        "deny_net": bool(deny_net),
        "argv": argv,
        "protected_paths": protected,
        "allowed_domains": allow_domains,
    }


def build_mandatory_enforcement_bundle(
    policy_ir: Mapping[str, Any],
    *,
    workspace_dir: str,
    allowed_domains: Sequence[str] = (),
    platform: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a host-independent mandatory OS-sandbox + egress-broker + MCP-pinning bundle."""
    ir_domains = [str(d) for d in (policy_ir.get("allowed_web_domains") or ()) if str(d).strip()]
    merged_domains = tuple(dict.fromkeys([*ir_domains, *(str(d).strip() for d in allowed_domains if str(d).strip())]))
    merged_ir = dict(policy_ir)
    merged_ir["allowed_web_domains"] = list(merged_domains)
    sandbox_profile = compile_sandbox_profile_from_policy(
        merged_ir,
        workspace_dir=workspace_dir,
        platform=platform,
        deny_net=True,
    )
    return {
        "schema": "aetheris-mandatory-enforcement/v1",
        "enforcement_mode": "host_independent_proxy_sandbox",
        "sandbox_profile": sandbox_profile,
        "egress_broker_config": {
            "deny_direct_net": True,
            "allowed_domains": list(merged_domains),
            "inject_secret_handles_at_edge": True,
            "scrub_response_secrets": True,
        },
        "mcp_pinning_config": {
            "verify_on_every_list": True,
            "require_oauth_rfc8707": True,
            "quarantine_on_rug_pull": True,
        },
    }


__all__ = [
    "ISOLATION_CAPABILITIES",
    "IsolationCapabilities",
    "IsolationProvider",
    "IsolationSelectionError",
    "NullIsolationProvider",
    "OsSandboxProvider",
    "build_mandatory_enforcement_bundle",
    "compile_sandbox_profile_from_policy",
    "isolation_report",
    "select_provider",
]
