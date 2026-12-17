"""Capability-to-Kernel Policy Compiler: Seccomp-BPF, aetheris-gate CLI, & eBPF LSM (pure stdlib).

Compiles a `CapabilityCaveat` (or `CapabilityToken` / caveat mapping) into:
1. `seccomp_bpf`: Linux cBPF `(code, jt, jf, k)` instruction sequence & syscall profile
2. `aetheris_gate_flags`: exact `aetheris-gate sandbox ...` CLI argv list
3. `ebpf_lsm_manifest`: exportable JSON schema for `bprm_check_security`,
   `socket_connect`, and `file_open` LSM hooks.
"""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .atomic import atomic_write
from .capability_enforcer import compile_sandbox_policy_from_token
from .capability_tokens import CapabilityCaveat, CapabilityToken
from .runtime_paths import file_lock

# Linux cBPF instruction opcodes (struct sock_filter)
_BPF_LD_W_ABS = 0x20
_BPF_JMP_JEQ_K = 0x15
_BPF_RET_K = 0x06

_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_ERRNO_EPERM = 0x00050001
_SECCOMP_RET_ALLOW = 0x7FFF0000

_SECCOMP_DATA_NR_OFFSET = 0
_SECCOMP_DATA_ARCH_OFFSET = 4

_AUDIT_ARCH: Dict[str, int] = {
    "x86_64": 0xC000003E,
    "aarch64": 0xC00000B7,
}

_SYSCALL_NUMBERS: Dict[str, Dict[str, int]] = {
    "x86_64": {
        "socket": 41,
        "connect": 42,
        "clone": 56,
        "fork": 57,
        "vfork": 58,
        "execve": 59,
        "ptrace": 101,
        "mount": 165,
        "execveat": 322,
        "clone3": 435,
    },
    "aarch64": {
        "mount": 40,
        "ptrace": 117,
        "socket": 198,
        "connect": 203,
        "clone": 220,
        "execve": 221,
        "execveat": 281,
        "clone3": 435,
    },
}

_ARCH_ALIASES = {
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "x64": "x86_64",
    "aarch64": "aarch64",
    "arm64": "aarch64",
}

BpfInstruction = Tuple[int, int, int, int]


def _normalize_arch(arch: str) -> str:
    norm = _ARCH_ALIASES.get(str(arch or "").strip().lower())
    if norm is None:
        raise ValueError(f"Unsupported seccomp architecture {arch!r}; expected 'x86_64' or 'aarch64'")
    return norm


def _coerce_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        s = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
        s = s.strip()
        return [s] if s else []
    out: List[str] = []
    seen = set()
    for item in value:
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _extract_caveat_fields(
    caveat: Union[CapabilityCaveat, CapabilityToken, Mapping[str, Any], Any],
) -> Dict[str, Any]:
    if isinstance(caveat, CapabilityToken):
        compiled = compile_sandbox_policy_from_token(caveat)
        raw_domains = compiled.get("allowed_domains")
        allow_net = not bool(compiled.get("deny_net", False))
        return {
            "allow_shell": bool(compiled.get("allow_shell", False)),
            "allow_net": allow_net,
            "allowed_domains": list(raw_domains) if raw_domains is not None else [],
            "has_domain_allowlist": raw_domains is not None,
            "read_globs": list(compiled.get("read_globs") or []),
            "write_globs": list(compiled.get("write_globs") or []),
            "max_mem_mb": getattr(caveat, "max_mem_mb", None),
        }

    if isinstance(caveat, Mapping):
        getter = caveat.get
    else:
        def getter(key, default=None):
            return getattr(caveat, key, default)

    raw_shell = getter("allow_shell", None)
    allow_shell = False if raw_shell is None else bool(raw_shell)

    raw_domains = getter("allowed_domains", None)
    has_domain_allowlist = raw_domains is not None
    allowed_domains = _coerce_str_list(raw_domains)

    raw_net = getter("allow_net", None)
    if raw_net is not None:
        allow_net = bool(raw_net)
    elif has_domain_allowlist and len(allowed_domains) > 0:
        allow_net = True
    else:
        allow_net = False

    read_globs = _coerce_str_list(getter("read_globs", None))
    write_globs = _coerce_str_list(getter("write_globs", None))

    raw_mem = getter("max_mem_mb", None)
    max_mem_mb = int(raw_mem) if raw_mem is not None else None

    return {
        "allow_shell": allow_shell,
        "allow_net": allow_net,
        "allowed_domains": allowed_domains,
        "has_domain_allowlist": has_domain_allowlist,
        "read_globs": read_globs,
        "write_globs": write_globs,
        "max_mem_mb": max_mem_mb,
    }


def _build_seccomp_bpf(
    *,
    arch: str,
    blocked_syscalls: Sequence[str],
) -> Dict[str, Any]:
    norm_arch = _normalize_arch(arch)
    audit_arch = _AUDIT_ARCH[norm_arch]
    nr_table = _SYSCALL_NUMBERS[norm_arch]

    syscall_pairs: List[Tuple[str, int]] = []
    for name in blocked_syscalls:
        if name in nr_table:
            syscall_pairs.append((name, nr_table[name]))

    # Header: verify seccomp_data.arch == audit_arch, then load seccomp_data.nr
    instructions: List[BpfInstruction] = [
        (_BPF_LD_W_ABS, 0, 0, _SECCOMP_DATA_ARCH_OFFSET),
        (_BPF_JMP_JEQ_K, 1, 0, audit_arch),
        (_BPF_RET_K, 0, 0, _SECCOMP_RET_KILL_PROCESS),
        (_BPF_LD_W_ABS, 0, 0, _SECCOMP_DATA_NR_OFFSET),
    ]

    n_blocked = len(syscall_pairs)
    for idx, (_name, nr) in enumerate(syscall_pairs):
        jump_to_deny = n_blocked - idx
        instructions.append((_BPF_JMP_JEQ_K, jump_to_deny, 0, nr))

    instructions.append((_BPF_RET_K, 0, 0, _SECCOMP_RET_ALLOW))
    instructions.append((_BPF_RET_K, 0, 0, _SECCOMP_RET_ERRNO_EPERM))

    packed = b"".join(struct.pack("<HBBI", code, jt, jf, k) for code, jt, jf, k in instructions)
    return {
        "arch": norm_arch,
        "audit_arch": audit_arch,
        "blocked_syscalls": [name for name, _ in syscall_pairs],
        "blocked_syscall_numbers": {name: nr for name, nr in syscall_pairs},
        "default_action": "ALLOW",
        "deny_action": "ERRNO_EPERM",
        "instructions": instructions,
        "bpf_len": len(instructions),
        "bpf_program_hex": packed.hex(),
    }


def compile_capability_to_kernel_policy(
    caveat: Union[CapabilityCaveat, CapabilityToken, Mapping[str, Any], Any],
    *,
    arch: str = "x86_64",
) -> Dict[str, Any]:
    """Compile a ``CapabilityCaveat`` into Seccomp-BPF, ``aetheris-gate`` CLI flags, and eBPF LSM JSON."""
    fields = _extract_caveat_fields(caveat)
    allow_shell: bool = fields["allow_shell"]
    allow_net: bool = fields["allow_net"]
    deny_net: bool = not allow_net
    allowed_domains: List[str] = fields["allowed_domains"]
    read_globs: List[str] = fields["read_globs"]
    write_globs: List[str] = fields["write_globs"]
    max_mem_mb: Optional[int] = fields["max_mem_mb"]

    if not allow_shell and deny_net:
        profile = "strict"
    elif deny_net:
        profile = "net-deny"
    elif not allow_shell:
        profile = "exec-deny"
    else:
        profile = "strict"

    blocked: List[str] = []
    if deny_net:
        blocked.extend(["socket", "connect"])
    if not allow_shell:
        blocked.extend(["clone", "fork", "vfork", "clone3", "execve", "execveat"])
    blocked.extend(["ptrace", "mount"])

    seccomp_spec = _build_seccomp_bpf(arch=arch, blocked_syscalls=blocked)
    seccomp_spec["profile"] = profile
    seccomp_spec["pre_exec_enforced_profile"] = profile

    gate_flags: List[str] = [
        "aetheris-gate",
        "sandbox",
        "--seccomp-profile",
        profile,
    ]
    if deny_net:
        gate_flags.append("--deny-net")
    for rw_path in write_globs:
        gate_flags.extend(["--rw", rw_path])
    if max_mem_mb is not None:
        gate_flags.extend(["--max-mem-mb", str(max_mem_mb)])

    allowed_paths = list(dict.fromkeys([*read_globs, *write_globs]))
    ebpf_lsm_manifest: Dict[str, Any] = {
        "version": 1,
        "enforcement_mode": "export_spec",
        "arch": seccomp_spec["arch"],
        "lsm_hooks": ["bprm_check_security", "socket_connect", "file_open"],
        "allowed_paths": allowed_paths,
        "read_globs": read_globs,
        "write_globs": write_globs,
        "deny_net": deny_net,
        "allow_shell": allow_shell,
        "allowed_domains": allowed_domains,
        "max_mem_mb": max_mem_mb,
        "seccomp_profile": profile,
    }

    return {
        "seccomp_bpf": seccomp_spec,
        "aetheris_gate_flags": gate_flags,
        "ebpf_lsm_manifest": ebpf_lsm_manifest,
    }


def export_ebpf_lsm_policy(
    caveat: Union[CapabilityCaveat, CapabilityToken, Mapping[str, Any], Any],
    output_path: Union[str, Path],
    *,
    arch: str = "x86_64",
) -> Path:
    """Compile ``caveat`` and atomically export its ``ebpf_lsm_manifest`` JSON to ``output_path``."""
    compiled = compile_capability_to_kernel_policy(caveat, arch=arch)
    target = Path(output_path)
    with file_lock(target):
        atomic_write(target, compiled["ebpf_lsm_manifest"])
    return target


__all__ = [
    "BpfInstruction",
    "compile_capability_to_kernel_policy",
    "export_ebpf_lsm_policy",
]
