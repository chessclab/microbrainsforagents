"""Compile Aetheris capability scope into a pinned eBPF-LSM map specification.

The kernel enforcer currently exports an ``ebpf_lsm_manifest`` JSON spec. This
module makes the policy *auditable and testable* before any privileged loader
exists: capability scope -> validated rule set -> pinned-map spec + C header.

The default action is always deny. The compiler refuses wildcard allows,
conflicting allow/deny entries for the same object, malformed CIDRs and
non-absolute file paths. Loading the program requires ``CAP_BPF`` and is
explicitly out of scope here.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Tuple

_KINDS = frozenset({"file", "network", "process"})
_ACTIONS = frozenset({"allow", "deny"})
_SCOPE_KEYS = {
    "file_allow": ("file", "allow"),
    "file_deny": ("file", "deny"),
    "network_allow": ("network", "allow"),
    "network_deny": ("network", "deny"),
    "process_allow": ("process", "allow"),
    "process_deny": ("process", "deny"),
}


class BpfPolicyError(ValueError):
    """Malformed or unsafe eBPF policy input."""


def escape_c_string(value: str) -> str:
    """Escape a string literal safely for emission inside ISO C double quotes.

    Rejects NUL bytes and ASCII control characters (< 0x20, 0x7f) and escapes
    backslashes, quotes, question marks (preventing C trigraphs), and non-ASCII bytes.
    """
    out: List[str] = []
    for ch in str(value):
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            raise BpfPolicyError(f"disallowed control character 0x{code:02x} in C string literal")
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "?":
            out.append("\\?")
        elif code < 0x80:
            out.append(ch)
        else:
            for b in ch.encode("utf-8"):
                out.append(f"\\x{b:02x}")
    return "".join(out)


@dataclass(frozen=True)
class BpfRule:
    kind: str
    value: str
    action: str = "allow"

    def __post_init__(self) -> None:
        kind = str(self.kind).strip().lower()
        action = str(self.action).strip().lower()
        value = str(self.value).strip()
        if kind not in _KINDS:
            raise BpfPolicyError(f"invalid rule kind {self.kind!r}")
        if action not in _ACTIONS:
            raise BpfPolicyError(f"invalid rule action {self.action!r}")
        if not value:
            raise BpfPolicyError("rule value must be non-empty")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "value", value)

    def to_dict(self) -> Dict[str, str]:
        return {"kind": self.kind, "value": self.value, "action": self.action}


@dataclass
class BpfPolicy:
    rules: Tuple[BpfRule, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", tuple(self.rules))

    def by_action(self, kind: str, action: str) -> List[str]:
        return [r.value for r in self.rules if r.kind == kind and r.action == action]

    def verify(self) -> Dict[str, Any]:
        problems: List[str] = []
        seen: Dict[Tuple[str, str], str] = {}
        for rule in self.rules:
            if any(ord(c) < 0x20 or ord(c) == 0x7F for c in rule.value):
                problems.append(f"invalid_control_char:{rule.kind}")
            key = (rule.kind, rule.value)
            if key in seen and seen[key] != rule.action:
                problems.append(f"conflicting_rules:{rule.kind}:{rule.value}")
            seen[key] = rule.action
            if rule.kind == "file":
                if not rule.value.startswith("/"):
                    problems.append(f"file_path_not_absolute:{rule.value}")
                if rule.value in ("*", "/**", "/*") and rule.action == "allow":
                    problems.append("wildcard_file_allow")
            elif rule.kind == "network":
                try:
                    ipaddress.ip_network(rule.value, strict=False)
                except ValueError:
                    problems.append(f"invalid_cidr:{rule.value}")
            elif rule.kind == "process":
                if not rule.value.strip():
                    problems.append("empty_process_pattern")
        return {
            "ok": not problems,
            "problems": problems,
            "default_action": "deny",
            "counts": {f"{kind}_{action}": len(self.by_action(kind, action)) for kind in sorted(_KINDS) for action in sorted(_ACTIONS)},
        }

    def to_map_spec(self) -> Dict[str, Any]:
        verdict = self.verify()
        if not verdict["ok"]:
            raise BpfPolicyError("; ".join(verdict["problems"]))
        return {
            "schema": "aetheris-bpf-lsm-map/v1",
            "default_action": "deny",
            "maps": {
                "file_allow": self.by_action("file", "allow"),
                "file_deny": self.by_action("file", "deny"),
                "network_allow": self.by_action("network", "allow"),
                "network_deny": self.by_action("network", "deny"),
                "process_allow": self.by_action("process", "allow"),
                "process_deny": self.by_action("process", "deny"),
            },
            "rules": [r.to_dict() for r in self.rules],
        }

    def to_c_header(self) -> str:
        spec = self.to_map_spec()
        lines = [
            "/* Generated by aetheris ebpf_policy_compiler - do not edit. */",
            "#ifndef AETHERIS_BPF_POLICY_H",
            "#define AETHERIS_BPF_POLICY_H",
            "",
            "#define AETHERIS_BPF_DEFAULT_DENY 1",
        ]
        for map_name, values in spec["maps"].items():
            ident = f"AETHERIS_{map_name.upper()}"
            lines.append(f"static const char *const {ident}[] = {{")
            lines.extend(f'    "{escape_c_string(v)}",' for v in values)
            lines.append("    0,")
            lines.append("};")
            lines.append(f"#define {ident}_COUNT {len(values)}")
            lines.append("")
        lines.append("#endif /* AETHERIS_BPF_POLICY_H */")
        return "\n".join(lines) + "\n"


def compile_capability_policy(scope: Mapping[str, Any]) -> BpfPolicy:
    """Translate capability scope keys into a validated eBPF policy."""
    if not isinstance(scope, Mapping):
        raise BpfPolicyError("scope must be a mapping")
    unknown = sorted(set(scope) - set(_SCOPE_KEYS))
    if unknown:
        raise BpfPolicyError(f"unknown scope keys: {unknown}")
    rules: List[BpfRule] = []
    for key, raw in scope.items():
        kind, action = _SCOPE_KEYS[key]
        values = [raw] if isinstance(raw, str) else list(raw or [])
        for value in values:
            rules.append(BpfRule(kind, str(value), action))
    return BpfPolicy(tuple(rules))
