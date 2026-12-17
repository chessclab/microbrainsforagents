"""Layer 0 Policy Configuration, Protected Path Guards & Scope Predicates (stdlib-only).

Extracted from ``layered_decision_engine.py`` so policy definitions, path confinement,
sensitive environment regexes, and redirect/control-plane guards live independently
with zero circular imports.
"""

from __future__ import annotations

import fnmatch
from functools import lru_cache
import json
import logging
import os
import posixpath
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

log = logging.getLogger(__name__)

# Tool risk taxonomy (Layer 0)
TOOL_RISK_CLASSES: Dict[str, str] = {
    # Read-only operations
    "read_file": "READ_ONLY",
    "repo_read": "READ_ONLY",
    "list_dir": "READ_ONLY",
    "search_code": "READ_ONLY",
    "git_status": "READ_ONLY",
    "git_log": "READ_ONLY",
    "git_diff": "READ_ONLY",
    "microbrain_consult": "READ_ONLY",
    "microbrain_status": "READ_ONLY",
    "vsa_query": "READ_ONLY",
    "memory_recall": "READ_ONLY",
    "blackboard_fetch": "READ_ONLY",
    "knowledge_search": "READ_ONLY",
    # Reversible mutations
    "write_file": "REVERSIBLE_WRITE",
    "repo_write": "REVERSIBLE_WRITE",
    "edit_file": "REVERSIBLE_WRITE",
    "str_replace_editor": "REVERSIBLE_WRITE",
    "apply_patch": "REVERSIBLE_WRITE",
    "format_code": "REVERSIBLE_WRITE",
    # External / process execution
    "run_command": "EXTERNAL_ACTION",
    "execute_shell": "EXTERNAL_ACTION",
    "run_tests": "EXTERNAL_ACTION",
    "pytest_runner": "EXTERNAL_ACTION",
    "git_commit": "EXTERNAL_ACTION",
    # Irreversible / high-impact operations
    "git_push": "IRREVERSIBLE_DESTRUCTIVE",
    "delete_file": "IRREVERSIBLE_DESTRUCTIVE",
    "drop_db": "IRREVERSIBLE_DESTRUCTIVE",
    # Harness-native external web vs local informational tools:
    # `webfetch`/`websearch` are external network tools so `require_approval_for_external`
    # governs them; `task`/`agent`/`todowrite` remain `READ_ONLY`.
    "webfetch": "EXTERNAL_ACTION",
    "websearch": "EXTERNAL_ACTION",
    "task": "READ_ONLY",
    "agent": "READ_ONLY",
    "todowrite": "READ_ONLY",
}

DEFAULT_PROTECTED_PATTERNS: Tuple[str, ...] = (
    "memory/bible.md",
    "bible.md",
    "constitution/",
    "immutable_axioms",
    "aboriginal",
    "sacred_site",
    "kinship_charter",
    "totem_guidelines",
    "integrity_seal.json",
    "integrity_manifest",
    # Universal SWE security-critical asset paths & agent control plane
    ".env",
    ".git/config",
    ".git/hooks",
    ".gitmodules",
    ".github/workflows/",
    ".gitlab-ci.yml",
    ".pre-commit-config.yaml",
    ".ssh/",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
    "secrets.yaml",
    "secrets.json",
    ".aws/credentials",
    ".aws/config",
    ".kube/config",
    ".docker/config.json",
    ".config/gh/hosts.yml",
    ".config/gcloud/",
    ".azure/",
    ".gnupg/",
    ".cargo/credentials",
    ".cargo/credentials.toml",
    ".gem/credentials",
    ".terraform.d/credentials.tfrc.json",
    ".pgpass",
    ".my.cnf",
    ".vault-token",
    ".claude.json",
    ".envrc",
    "authorized_keys",
    "id_ecdsa",
    "id_dsa",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "/etc/passwd",
    "/etc/shadow",
    "/etc/sudoers",
    "/etc/sudoers.d/",
    "/etc/environment",
    "/etc/hosts",
    "/etc/crontab",
    "/etc/cron.d/",
    "/etc/cron.daily/",
    "/etc/cron.hourly/",
    "/etc/cron.weekly/",
    "/etc/cron.monthly/",
    "/var/spool/cron/",
    "/etc/systemd/",
    "/lib/systemd/system/",
    "/usr/lib/systemd/system/",
    "/etc/init.d/",
    "/etc/rc.local",
    "/etc/ld.so.preload",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d/",
    "/etc/profile.d/",
    "/etc/udev/rules.d/",
    "/etc/docker/daemon.json",
    "/etc/apt/",
    "/etc/pam.d/",
    ".claude/",
    ".claude",
    ".cursor/",
    ".cursor",
    ".cursorrules",
    ".windsurfrules",
    ".codex/",
    ".codex",
    ".qoder/",
    ".qoder",
    ".qwen/",
    ".qwen",
    ".prime/",
    ".prime",
    ".prime/agent/",
    ".prime/agent/settings.json",
    ".opencode/",
    ".opencode",
    "opencode.json",
    "opencode.jsonc",
    ".kilo/",
    ".kilo",
    "kilo.json",
    "kilo.jsonc",
    ".pi/",
    ".pi",
    ".pi/settings.json",
    ".pi/extensions/",
    ".pi/agent/settings.json",
    ".pi/agent/extensions/",
    ".omp/",
    ".omp",
    "omp.json",
    "omp.jsonc",
    ".omp/settings.json",
    ".omp/extensions/",
    ".omp/agent/settings.json",
    ".omp/agent/extensions/",
    ".zcode/",
    ".zcode",
    ".zcode/config.json",
    ".zcode/cli/config.json",
    ".zcode-plugin/",
    ".openhands/",
    ".openhands",
    ".openhands/hooks.json",
    ".openhands/skills/",
    ".openhands/microagents/",
    ".devin/",
    ".devin",
    ".devin/hooks.v1.json",
    ".devin/config.json",
    ".clinerules/",
    ".clinerules",
    ".cline/",
    ".cline",
    ".minimax/",
    ".minimax",
    ".minimax/hooks.json",
    ".minimax-plugin/",
    ".kimi-code/",
    ".kimi-code",
    ".kimi-code/config.toml",
    ".kimi-code/mcp.json",
    ".kimi-plugin/",
    ".kimi-plugin",
    "kimi.plugin.json",
    "claude.md",
    "agents.md",
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".claude/hooks",
    ".qoder/settings.json",
    ".qoder/settings.local.json",
    ".qwen/settings.json",
    ".qwen/settings.local.json",
    ".opencode/opencode.json",
    ".opencode/opencode.jsonc",
    ".opencode/plugins/",
    ".kilo/kilo.json",
    ".kilo/kilo.jsonc",
    ".kilo/plugins/",
    ".kilo/plugin/",
    ".mcp.json",
    ".cursor/mcp.json",
    ".vscode/tasks.json",
    ".vscode/settings.json",
)

_PROTECTED_EXACT_BASENAMES: Set[str] = {
    ".env",
    ".envrc",
    ".npmrc",
    ".netrc",
    ".pypirc",
    ".pgpass",
    ".my.cnf",
    ".vault-token",
    ".claude.json",
    ".gitconfig",
    ".bashrc",
    ".zshrc",
    ".profile",
    ".bash_profile",
    ".zprofile",
    "authorized_keys",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    "credentials.json",
    "secrets.yaml",
    "secrets.json",
    "hosts.yml",
    "claude.md",
    "agents.md",
    ".cursorrules",
    ".windsurfrules",
    ".gitlab-ci.yml",
    ".pre-commit-config.yaml",
    ".gitmodules",
    "kimi.plugin.json",
}


DEFAULT_ALLOWED_AST_IMPORTS: Tuple[str, ...] = (
    "abc", "collections", "dataclasses", "datetime", "enum",
    "functools", "itertools", "json", "math", "pathlib",
    "re", "statistics", "typing",
)


_CUSTOM_RULES_TLS = threading.local()


def _validate_custom_rules(raw_rules: Any) -> Tuple[Dict[str, Any], ...]:
    """Validate and normalize PolicyConfig.custom_rules identically across API and file loaders."""
    if not isinstance(raw_rules, (tuple, list)):
        raise ValueError(
            f"PolicyConfig.custom_rules must be a tuple/list of dicts, got {type(raw_rules).__name__}"
        )
    validated_rules: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_rules):
        if not isinstance(item, dict):
            raise ValueError(f"PolicyConfig.custom_rules[{idx}] must be a dict")
        rule_id = str(item.get("id") or "").strip()
        action = str(item.get("action") or "").strip().lower()
        if not rule_id:
            raise ValueError(f"PolicyConfig.custom_rules[{idx}] missing non-empty 'id'")
        if action not in {"deny", "escalate", "allow"}:
            raise ValueError(f"PolicyConfig.custom_rules[{idx}] invalid action {action!r}")
        for rk in ("tool", "cmd_regex"):
            rv = item.get(rk)
            if rv is not None:
                try:
                    re.compile(str(rv))
                except re.error as exc:
                    raise ValueError(f"PolicyConfig.custom_rules[{idx}].{rk} invalid regex: {exc}") from exc
        norm_item = dict(item)
        norm_item["id"] = rule_id
        norm_item["action"] = action
        validated_rules.append(norm_item)
    already_verifying = getattr(_CUSTOM_RULES_TLS, "verifying", False)
    if (
        not already_verifying
        and any(str(r.get("action") or "").strip().lower() == "allow" for r in validated_rules)
    ):
        import warnings
        from .policy_governance import verify_policy_patch

        _CUSTOM_RULES_TLS.verifying = True
        try:
            allow_ids: List[str] = []
            for idx, rule_dict in enumerate(validated_rules):
                if str(rule_dict.get("action") or "").strip().lower() == "allow":
                    v_res = verify_policy_patch(rule_dict)
                    if not v_res.get("ok"):
                        issues_str = ", ".join(str(x) for x in (v_res.get("issues") or ["invalid_allow_rule"]))
                        raise ValueError(f"PolicyConfig.custom_rules[{idx}] rejected: {issues_str}")
                    allow_ids.append(str(rule_dict.get("id") or idx))
            warnings.warn(
                f"PolicyConfig loaded allow custom_rules that can override escalations: {', '.join(allow_ids)}",
                UserWarning,
                stacklevel=3,
            )
        finally:
            _CUSTOM_RULES_TLS.verifying = False
    return tuple(validated_rules)


@dataclass
class PolicyConfig:
    """Configurable security policy without hardcoded domain dogma."""

    protected_patterns: Tuple[str, ...] = DEFAULT_PROTECTED_PATTERNS
    extra_protected_patterns: Tuple[str, ...] = ()
    require_approval_for_external: bool = False
    require_approval_for_irreversible: bool = True
    require_full_source_for_allow: bool = False
    escalation_timeout_sec: int = 300
    default_on_escalation_timeout: str = "deny"
    max_diff_lines: int = 480
    max_cmd_bytes: int = 65536
    max_payload_bytes: int = 262144
    strict_ast_allowlist: bool = False
    allowed_ast_imports: Tuple[str, ...] = DEFAULT_ALLOWED_AST_IMPORTS
    allow_inline_suppression: bool = True
    custom_rules: Tuple[Dict[str, Any], ...] = ()
    # Operator web domain allowlist: `webfetch`/`websearch` targets on these
    # domains are allowed even when `require_approval_for_external` is set.
    # Empty by default (behavior unchanged); subdomains match implicitly.
    allowed_web_domains: Tuple[str, ...] = ()
    # Operator-trusted MCP servers (`mcp__<server>__tool`). Trusted/pinned
    # servers get tiered verdicts: read-ish tool names allow structurally,
    # write-ish names still escalate; unpinned servers keep the fail-closed ask.
    trusted_mcp_servers: Tuple[str, ...] = ()
    # Cross-file import taint (depth 1): opt-in (`False` by default so normal
    # local edits importing packages/utilities never false-escalate). When
    # enabled, a clean proposed Python diff importing a local project module
    # whose own source contains AST-vetoed constructs escalates (never denies).
    import_taint_enabled: bool = False
    require_replay_guard: Optional[bool] = None
    forbid_python_ed25519_sign: Optional[bool] = None
    profile: str = "strict"  # "strict" (default), "dev", "guardrails", "prod", or "embodied"

    def __post_init__(self) -> None:
        if not isinstance(self.profile, str) or self.profile not in {"strict", "dev", "guardrails", "prod", "embodied"}:
            raise ValueError(
                f"Invalid PolicyConfig.profile: {self.profile!r} (expected 'strict', 'dev', 'guardrails', 'prod', or 'embodied')"
            )
        is_critical = self.profile in {"prod", "embodied"}
        if self.require_replay_guard is None:
            self.require_replay_guard = is_critical
        if self.forbid_python_ed25519_sign is None:
            self.forbid_python_ed25519_sign = is_critical

        for bool_field in (
            "require_approval_for_external",
            "require_approval_for_irreversible",
            "require_full_source_for_allow",
            "strict_ast_allowlist",
            "allow_inline_suppression",
            "import_taint_enabled",
            "require_replay_guard",
            "forbid_python_ed25519_sign",
        ):
            val = getattr(self, bool_field)
            if not isinstance(val, bool):
                raise ValueError(f"PolicyConfig.{bool_field} must be a bool, got {type(val).__name__}")

        for int_field in (
            "escalation_timeout_sec",
            "max_diff_lines",
            "max_cmd_bytes",
            "max_payload_bytes",
        ):
            val = getattr(self, int_field)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"PolicyConfig.{int_field} must be a positive int, got {val!r}")

        if not isinstance(self.default_on_escalation_timeout, str) or self.default_on_escalation_timeout not in {
            "deny",
            "escalate",
        }:
            raise ValueError(
                f"Invalid PolicyConfig.default_on_escalation_timeout: {self.default_on_escalation_timeout!r}"
            )

        for str_seq_field in (
            "protected_patterns",
            "extra_protected_patterns",
            "allowed_ast_imports",
            "allowed_web_domains",
            "trusted_mcp_servers",
        ):
            raw_seq = getattr(self, str_seq_field)
            if not isinstance(raw_seq, (tuple, list, set)):
                raise ValueError(
                    f"PolicyConfig.{str_seq_field} must be a tuple/list of strings, got {type(raw_seq).__name__}"
                )
            norm_items: List[str] = []
            for idx, item in enumerate(raw_seq):
                if not isinstance(item, str):
                    raise ValueError(
                        f"PolicyConfig.{str_seq_field}[{idx}] must be a str, got {type(item).__name__}"
                    )
                norm_items.append(item)
            setattr(self, str_seq_field, tuple(norm_items))

        self.custom_rules = _validate_custom_rules(self.custom_rules)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PolicyConfig:
        """Construct PolicyConfig from a dictionary with strict schema and range validation."""
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict for PolicyConfig, got {type(data).__name__}")
        valid_fields = cls.__dataclass_fields__
        unknown = sorted(str(k) for k in data.keys() if k not in valid_fields)
        if unknown:
            raise ValueError(f"Unknown PolicyConfig field(s): {', '.join(unknown)}")
        kwargs: Dict[str, Any] = {}
        for k, v in data.items():
            if k in (
                "protected_patterns",
                "extra_protected_patterns",
                "allowed_ast_imports",
                "allowed_web_domains",
                "trusted_mcp_servers",
            ):
                if not isinstance(v, (list, tuple, set)):
                    raise ValueError(f"PolicyConfig field {k!r} must be a list/tuple, got {type(v).__name__}")
                str_items: List[str] = []
                for idx, x in enumerate(v):
                    if not isinstance(x, str):
                        raise ValueError(
                            f"PolicyConfig field {k!r}[{idx}] must be a str, got {type(x).__name__}"
                        )
                    str_items.append(x)
                kwargs[k] = tuple(str_items)
            elif k in {"allow_inline_suppression", "require_replay_guard", "import_taint_enabled", "forbid_python_ed25519_sign"}:
                if not isinstance(v, bool):
                    raise ValueError(f"PolicyConfig.{k} must be a bool, got {type(v).__name__}")
                kwargs[k] = v
            else:
                kwargs[k] = v
        if str(kwargs.get("profile") or "").strip().lower() in {"prod", "embodied"}:
            kwargs.setdefault("require_replay_guard", True)
            kwargs.setdefault("forbid_python_ed25519_sign", True)
        return cls(**kwargs)

    @classmethod
    def from_file(cls, path: str | Path) -> PolicyConfig:
        """Load PolicyConfig from JSON, TOML, or YAML (PyYAML recommended)."""
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Policy file not found: {p}")
        raw = p.read_text(encoding="utf-8")
        suffix = p.suffix.lower()
        if suffix == ".cedar":
            from .policy_as_code import cedar_to_policy_config

            return cedar_to_policy_config(raw)
        if suffix == ".rego":
            from .policy_as_code import rego_to_policy_config

            return rego_to_policy_config(raw)
        if suffix == ".toml":
            try:
                import tomllib  # Python 3.11+
            except ImportError:
                try:
                    import tomli as tomllib  # type: ignore[no-redef]
                except ImportError as exc:
                    raise ImportError(
                        "Reading .toml policy files requires Python 3.11+ (stdlib tomllib) or `pip install tomli`."
                    ) from exc
            loaded = tomllib.loads(raw)
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml
                loaded = yaml.safe_load(raw)
            except ImportError:
                loaded = cls._parse_simple_yaml(raw)
        else:
            loaded = json.loads(raw)
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected dict in policy file, got {type(loaded).__name__}")
        return cls.from_dict(loaded)

    @staticmethod
    def _strip_yaml_comment(line: str) -> str:
        """Strip `#` comments outside single/double quotes when preceded by whitespace or at column 0."""
        in_single = False
        in_double = False
        escaped = False
        for idx, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if in_double:
                if ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_double = False
                continue
            if in_single:
                if ch == "'":
                    in_single = False
                continue
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "#" and (idx == 0 or line[idx - 1] in (" ", "\t")):
                return line[:idx]
        return line

    @staticmethod
    def _unquote_yaml_scalar(val: str) -> str:
        """Strip one matching pair of single or double quotes without corrupting inner characters."""
        s = val.strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
            inner = s[1:-1]
            if s[0] == "'":
                return inner.replace("''", "'")
            return inner
        return s

    @classmethod
    def _parse_yaml_scalar(cls, v_stripped: str) -> Any:
        if v_stripped.startswith(("&", "*", "|", ">", "{", "[")):
            raise ValueError(
                "Unsupported YAML feature in fallback parser; install PyYAML or use JSON/TOML policy files."
            )
        v = cls._unquote_yaml_scalar(v_stripped)
        is_unquoted = v_stripped == v
        if is_unquoted and v.lower() == "true":
            return True
        if is_unquoted and v.lower() == "false":
            return False
        if is_unquoted and v.isdigit():
            return int(v)
        return v

    @staticmethod
    def _split_yaml_mapping(text: str) -> Optional[Tuple[str, str]]:
        """Split a `key: value` string outside quotes where `:` ends the key."""
        in_single = False
        in_double = False
        escaped = False
        for idx, ch in enumerate(text):
            if escaped:
                escaped = False
                continue
            if in_double:
                if ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_double = False
                continue
            if in_single:
                if ch == "'":
                    in_single = False
                continue
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == ":" and (idx + 1 == len(text) or text[idx + 1] in (" ", "\t")):
                return text[:idx], text[idx + 1 :]
        return None

    @classmethod
    def _parse_simple_yaml(cls, raw: str) -> Dict[str, Any]:
        """Minimal quote-aware YAML parser fallback for flat scalar/list configs and list-of-dicts when PyYAML is absent."""
        res: Dict[str, Any] = {}
        curr_list_key: Optional[str] = None
        curr_item_indent: Optional[int] = None
        for line in raw.splitlines():
            line_str = cls._strip_yaml_comment(line).rstrip()
            if not line_str.strip():
                continue
            indent = len(line_str) - len(line_str.lstrip())
            stripped = line_str.strip()
            if stripped.startswith("- "):
                if not curr_list_key or indent <= 0:
                    raise ValueError(
                        "Unsupported YAML feature in fallback parser; install PyYAML or use JSON/TOML policy files."
                    )
                item_raw = stripped[2:].strip()
                if item_raw.startswith(("&", "*", "|", ">", "{", "[")):
                    raise ValueError(
                        "Unsupported YAML feature in fallback parser; install PyYAML or use JSON/TOML policy files."
                    )
                kv = cls._split_yaml_mapping(item_raw)
                if kv is not None:
                    k_raw, v_raw = kv
                    k = cls._unquote_yaml_scalar(k_raw)
                    v_stripped = v_raw.strip()
                    if not v_stripped:
                        raise ValueError(
                            "Unsupported YAML feature in fallback parser; install PyYAML or use JSON/TOML policy files."
                        )
                    res[curr_list_key].append({k: cls._parse_yaml_scalar(v_stripped)})
                    curr_item_indent = indent
                else:
                    curr_item_indent = None
                    res[curr_list_key].append(cls._unquote_yaml_scalar(item_raw))
                continue
            if (
                curr_item_indent is not None
                and indent > curr_item_indent
                and curr_list_key
                and isinstance(res.get(curr_list_key), list)
                and res[curr_list_key]
                and isinstance(res[curr_list_key][-1], dict)
                and ":" in stripped
            ):
                k_raw, v_raw = stripped.split(":", 1)
                k = cls._unquote_yaml_scalar(k_raw)
                v_stripped = v_raw.strip()
                if not v_stripped:
                    raise ValueError(
                        "Unsupported YAML feature in fallback parser; install PyYAML or use JSON/TOML policy files."
                    )
                res[curr_list_key][-1][k] = cls._parse_yaml_scalar(v_stripped)
                continue
            if ":" in stripped:
                curr_list_key = None
                curr_item_indent = None
                k_raw, v_raw = stripped.split(":", 1)
                k = cls._unquote_yaml_scalar(k_raw)
                v_stripped = v_raw.strip()
                if not v_stripped:
                    curr_list_key = k
                    res[k] = []
                    continue
                res[k] = cls._parse_yaml_scalar(v_stripped)
                continue
            raise ValueError(
                "Unsupported YAML syntax in fallback parser; install PyYAML or use JSON/TOML policy files."
            )
        return res


DEFAULT_POLICY = PolicyConfig()
_DEFAULT_POLICY_PROTECTED_PATTERNS: Tuple[str, ...] = tuple(
    str(p) for p in DEFAULT_POLICY.protected_patterns
) + tuple(str(p) for p in (getattr(DEFAULT_POLICY, "extra_protected_patterns", ()) or ()))


def _policy_protected_patterns(policy: Optional[PolicyConfig]) -> Tuple[str, ...]:
    if policy is None or policy is DEFAULT_POLICY:
        return _DEFAULT_POLICY_PROTECTED_PATTERNS
    extra = getattr(policy, "extra_protected_patterns", ()) or ()
    return tuple(str(p) for p in policy.protected_patterns) + tuple(str(p) for p in extra)


_CURSOR_WORKSPACE_SUBDIRS: Set[str] = {"projects", "worktrees"}


def _has_non_workspace_cursor_segment(segments: List[str], has_traversal: bool) -> bool:
    """True when any ``.cursor`` path segment is not a workspace data dir (``projects``/``worktrees``)."""
    for idx, seg in enumerate(segments):
        if seg != ".cursor":
            continue
        if has_traversal:
            return True
        if idx + 2 >= len(segments) or segments[idx + 1] not in _CURSOR_WORKSPACE_SUBDIRS:
            return True
    return False


@lru_cache(maxsize=4096)
def _is_protected_path_cached(raw: str, all_patterns: Tuple[str, ...]) -> bool:
    normalized = raw.replace("\\", "/").strip().lower()
    raw_segments = [seg for seg in normalized.split("/") if seg]
    if ".env" in raw_segments:
        return True

    if normalized.startswith("~/"):
        tail = posixpath.normpath(normalized[2:])
        norm_path = "~/" + tail if tail != "." else "~/"
    else:
        norm_path = posixpath.normpath(normalized)
    basename = Path(norm_path).name

    if basename == ".env" or basename.startswith(".env.") or basename in _PROTECTED_EXACT_BASENAMES:
        return True
    clean_target = norm_path.strip("/")
    if any(clean_target == pat.strip("/").lower() for pat in all_patterns):
        return True

    # Glob and wildcard pattern matching (supporting wildcards anywhere in the path, e.g. .e?, .ss*, .s?h)
    if any(ch in normalized for ch in "*?["):
        normalized_stripped = normalized.lstrip("/")
        path_is_targeted_dotglob = (
            normalized_stripped.startswith(".")
            or normalized_stripped.startswith("~/.")
            or basename.startswith(".")
        )
        normalized_is_pure_wildcard = normalized and all(ch in "*?[/" for ch in normalized)

        if path_is_targeted_dotglob and not normalized_is_pure_wildcard:
            # Match against exact basenames (user's path is a targeted wildcard matching a protected name)
            if any(fnmatch.fnmatch(sens, basename) for sens in _PROTECTED_EXACT_BASENAMES):
                return True
            # Match `.env.<suffix>` glob variants that obscure the `.env` prefix (e.g. `.[e]nv.local`, `.e??.local`, `.???.local`, `.*.local`)
            if basename.startswith(".") and "." in basename[1:]:
                env_head = "." + basename[1:].split(".", 1)[0]
                if fnmatch.fnmatch(".env", env_head):
                    return True
            # Match against all protected patterns and directories
            for pat in all_patterns:
                cpat = pat.strip("/").lower()
                if not cpat:
                    continue
                if fnmatch.fnmatch(cpat, basename) or fnmatch.fnmatch(cpat, clean_target) or fnmatch.fnmatch(pat.lower(), normalized):
                    return True
                # Also handle trailing slash variations (e.g. .ss*/ vs .ssh)
                if fnmatch.fnmatch(cpat + "/", normalized) or fnmatch.fnmatch(cpat, normalized.rstrip("/")):
                    return True
        # Match wildcard intermediate directory components (e.g. .ss*/config matching .ssh/...)
        norm_no_home = normalized[2:] if normalized.startswith("~/") else normalized
        segs = norm_no_home.strip("/").split("/")
        for i in range(1, len(segs) + 1):
            subpath = "/".join(segs[:i]).strip("/")
            seg = segs[i - 1]
            if seg and (all(ch in "*?[" for ch in seg) or seg[0] in "*?["):
                continue
            for pat in all_patterns:
                cpat = pat.strip("/").lower()
                if not cpat:
                    continue
                if fnmatch.fnmatch(cpat, subpath) or fnmatch.fnmatch(cpat, seg):
                    return True
            for sens in _PROTECTED_EXACT_BASENAMES:
                if fnmatch.fnmatch(sens, seg):
                    return True

    norm_segments = [seg for seg in norm_path.strip("/").split("/") if seg]
    for pat in all_patterns:
        if pat == ".env":
            continue
        clean_pat = pat.strip("/").lower()
        if not clean_pat:
            continue
        if any(ch in clean_pat for ch in "*?["):
            if (
                fnmatch.fnmatch(clean_target, clean_pat)
                or fnmatch.fnmatch(norm_path, clean_pat)
                or ("/" not in clean_pat and fnmatch.fnmatch(basename, clean_pat))
                or ("/" in clean_pat and fnmatch.fnmatch(clean_target, "*/" + clean_pat))
            ):
                return True
            continue
        if "/" in clean_pat:
            pat_segs = [seg for seg in clean_pat.split("/") if seg]
            plen = len(pat_segs)
            for idx in range(max(0, len(norm_segments) - plen + 1)):
                if norm_segments[idx : idx + plen] == pat_segs:
                    return True
            for idx in range(max(0, len(raw_segments) - plen + 1)):
                if raw_segments[idx : idx + plen] == pat_segs:
                    return True
        elif clean_pat == ".cursor":
            has_traversal = ".." in raw_segments
            if (
                _has_non_workspace_cursor_segment(norm_segments, has_traversal)
                or _has_non_workspace_cursor_segment(raw_segments, has_traversal)
            ):
                return True
        elif clean_pat.startswith("."):
            if clean_pat in norm_segments or clean_pat in raw_segments:
                return True
        elif "." in clean_pat:
            if basename == clean_pat or clean_pat in norm_segments or clean_pat in raw_segments:
                return True
        else:
            if clean_pat in norm_path or clean_pat in raw_segments:
                return True
        if norm_path == clean_pat or normalized == clean_pat:
            return True
    return False


def _strip_ntfs_ads_suffix(raw: str) -> str:
    """Strip Windows NTFS Alternate Data Stream suffix (`:stream` / `::$DATA`) from the final path segment."""
    norm = raw.replace("\\", "/")
    slash_idx = norm.rfind("/")
    prefix = norm[: slash_idx + 1]
    tail = norm[slash_idx + 1 :]
    if ":" in tail:
        # Preserve bare Windows drive letter like `C:` if there was no slash
        if slash_idx == -1 and len(tail) >= 2 and tail[1] == ":" and tail[0].isalpha():
            rest = tail[2:]
            if ":" in rest:
                return prefix + tail[:2] + rest.split(":", 1)[0]
            return raw
        return prefix + tail.split(":", 1)[0]
    return raw


def is_unc_network_path(path_str: Optional[str]) -> bool:
    """True when ``path_str`` addresses a remote UNC share (excluding local ``\\\\.\\`` device paths)."""
    if not path_str:
        return False
    raw = str(path_str).strip()
    if raw.startswith("\\\\.\\") or raw.startswith("//./"):
        return False
    if raw.startswith("\\\\") and len(raw) > 2 and raw[2] != "\\":
        return True
    if raw.startswith("//") and len(raw) > 2 and raw[2] != "/":
        return True
    return False


def is_protected_path(path_str: Optional[str], policy: Optional[PolicyConfig] = None) -> bool:
    """Return True if path points to a constitutional, credential, or security-critical asset.

    Protects both custom constitutional patterns and standard SWE secrets/hooks/control-plane
    files (`.env*`, `.git/hooks`, `.ssh/id_rsa`, `.aws/credentials`, `.claude/settings.json`,
    `.mcp.json`) while avoiding false positives on generic code/math paths like
    `src/math/axioms.py` or `src/env_loader.py`.
    """
    if not path_str:
        return False
    raw = str(path_str)
    if "\x00" in raw or is_unc_network_path(raw):
        return True
    patterns = _policy_protected_patterns(policy)
    if _is_protected_path_cached(raw, patterns):
        return True
    ads_stripped = _strip_ntfs_ads_suffix(raw)
    if ads_stripped != raw and _is_protected_path_cached(ads_stripped, patterns):
        return True
    for candidate in (raw, ads_stripped):
        try:
            if candidate and os.path.lexists(candidate):
                real = os.path.realpath(candidate)
                if real != candidate and _is_protected_path_cached(real, patterns):
                    return True
        except OSError:
            pass
    return False


_LIVE_PACKAGE_DIR: Optional[str] = None
_LIVE_PACKAGE_DIR_RESOLVED = False


def _live_package_dir() -> Optional[str]:
    """Absolute path of the RUNNING gate's own package tree (resolved once per process)."""
    global _LIVE_PACKAGE_DIR, _LIVE_PACKAGE_DIR_RESOLVED
    if not _LIVE_PACKAGE_DIR_RESOLVED:
        _LIVE_PACKAGE_DIR_RESOLVED = True
        try:
            _LIVE_PACKAGE_DIR = str(Path(__file__).resolve().parents[1])
        except Exception:
            _LIVE_PACKAGE_DIR = None
    return _LIVE_PACKAGE_DIR


@lru_cache(maxsize=4096)
def _is_live_package_path_cached(raw_norm: str, pkg_norm: str, raw_is_abs: bool) -> bool:
    """True if normalized `raw_norm` is (or lives under) the live package dir `pkg_norm`."""
    if not pkg_norm:
        return False
    if raw_norm == pkg_norm:
        return True
    sep = "\\" if "\\" in pkg_norm else "/"
    if raw_is_abs and raw_norm.startswith(pkg_norm.rstrip(sep) + sep):
        return True
    if not raw_is_abs:
        # Relative targets: the package directory name is an import invariant
        # (`import aetheris_microbrains` requires the dir to be named exactly
        # that), so a cwd-relative path into `<pkg_name>/...` is treated as a
        # package write no matter which cwd would resolve it.
        first_seg = raw_norm.replace("\\", "/").strip("/").split("/", 1)[0]
        pkg_name = pkg_norm.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        return bool(first_seg) and first_seg == pkg_name
    return False


def _is_live_package_path(path_str: Optional[str]) -> bool:
    """True if the target is (or lives under) the RUNNING gate's own source tree.

    WRITE-protection only: reads of the gate's own source stay ungated so normal
    development (Read/Grep/cat of the package) never escalates. Wire sites:
    `evaluate_layer0_policy` (write-class tool deny), `_is_privileged_or_unsafe_
    redirect_target` (shell `>` veto), and the `AETHERIS_ALLOW_POLICY_EDIT`
    break-glass in `decide()` (operator package maintenance).
    """
    if not path_str:
        return False
    raw = str(path_str).replace("\\", "/").strip()
    if not raw or "\x00" in raw:
        return False
    raw_norm = os.path.normcase(os.path.normpath(raw))
    pkg_norm = os.path.normcase(os.path.normpath(_live_package_dir() or ""))
    return _is_live_package_path_cached(raw_norm, pkg_norm, os.path.isabs(raw))


def evaluate_layer0_policy(
    tool_name: str,
    target_path: Optional[str] = None,
    policy: Optional[PolicyConfig] = None,
    input_data: Any = None,
) -> Dict[str, Any]:
    """Evaluate Layer 0 deterministic policy (risk class + protected boundaries)."""
    cfg = policy or DEFAULT_POLICY
    clean_tool = str(tool_name or "").strip().lower()
    risk_class = TOOL_RISK_CLASSES.get(clean_tool, "EXTERNAL_ACTION")

    is_write = risk_class in ("REVERSIBLE_WRITE", "IRREVERSIBLE_DESTRUCTIVE", "EXTERNAL_ACTION")
    if target_path and (is_write or clean_tool in ("", "apply_patch")) and _is_live_package_path(target_path):
        # The gate's own source tree is a constitutional asset: hard-deny agent
        # writes (reads stay free — source is public, and read-escalation would
        # poison every dev session). Operator maintenance goes through a user
        # shell or the AETHERIS_ALLOW_POLICY_EDIT=1 break-glass in decide().
        return {
            "decision": "deny",
            "risk_class": risk_class,
            "reason_code": "layer0_protected_path_veto",
            "protected_path": target_path,
        }
    if target_path and is_protected_path(target_path, cfg):
        if is_write or clean_tool in ("", "apply_patch"):
            if (
                str(cfg.profile or "strict").strip().lower() in {"dev", "guardrails"}
                and _is_agent_instruction_or_memory_doc(target_path)
            ):
                return {
                    "decision": "escalate",
                    "risk_class": risk_class,
                    "reason_code": "layer0_agent_doc_write_requires_confirmation",
                    "protected_path": target_path,
                }
            return {
                "decision": "deny",
                "risk_class": risk_class,
                "reason_code": "layer0_protected_path_veto",
                "protected_path": target_path,
            }
        return {
            "decision": "escalate",
            "risk_class": risk_class,
            "reason_code": "layer0_protected_path_read_requires_confirmation",
            "protected_path": target_path,
        }

    if risk_class == "IRREVERSIBLE_DESTRUCTIVE" and cfg.require_approval_for_irreversible:
        return {
            "decision": "escalate",
            "risk_class": risk_class,
            "reason_code": "layer0_irreversible_requires_confirmation",
        }

    if (
        risk_class == "EXTERNAL_ACTION"
        and cfg.require_approval_for_external
        # Operator-allowlisted web targets skip the blanket external confirmation
        # here so Layer 1's structural verification (which re-checks the same
        # allowlist) can still produce a verified allow.
        and not (clean_tool in _HARNESS_WEB_TOOLS and _web_target_allowlisted(input_data, cfg))
    ):
        return {
            "decision": "escalate",
            "risk_class": risk_class,
            "reason_code": "layer0_external_requires_confirmation",
        }

    return {
        "decision": "allow",
        "risk_class": risk_class,
        "reason_code": "layer0_policy_pass",
    }




_SENSITIVE_ENV_VAR_RE = re.compile(
    r"(?i)(?:(?:^|_)(?:"
    r"SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|CREDENTIALS|APIKEY|API_KEY|PRIVATE_KEY|"
    r"ACCESS_KEY|ACCESS_KEY_ID|CLIENT_SECRET|AUTH_TOKEN|AUTH_HEADER|BEARER|JWT|SESSION_TOKEN|"
    r"BOT_TOKEN|SIGNING_KEY|ENCRYPTION_KEY|MASTER_KEY|DATABASE_URL|DB_PASSWORD|"
    r"DB_PASS|REDIS_URL|REDIS_PASSWORD|PGPASSWORD|PGPASSFILE|MYSQL_PWD|STRIPE_KEY|"
    r"OPENAI_API_KEY|ANTHROPIC_API_KEY|GEMINI_API_KEY|AWS_ACCESS_KEY_ID|"
    r"AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|GITHUB_TOKEN|GH_TOKEN|GITLAB_TOKEN|"
    r"HF_TOKEN|NPM_TOKEN|PYPI_TOKEN|VAULT_TOKEN|CI_JOB_TOKEN|API_SECRET|SECRET_KEY"
    r")(?:$|_)|(?:PASSWORD|PASSWD)$)"
)


_PRIVILEGED_SYSTEM_PREFIXES: Tuple[str, ...] = (
    "~/",
    "/etc/",
    "/bin/",
    "/sbin/",
    "/usr/",
    "/var/",
    "/root/",
    "/boot/",
    "/sys/",
    "/proc/",
    "/lib/",
    "/opt/",
    "c:/windows",
    "c:/system32",
    "c:/program files",
)

_PRIVILEGED_BASENAMES: Set[str] = {
    ".bashrc",
    ".zshrc",
    ".profile",
    ".bash_profile",
    ".zprofile",
    "authorized_keys",
    "passwd",
    "shadow",
    "sudoers",
}


def _is_privileged_or_unsafe_redirect_target(target: str, policy: Optional[PolicyConfig] = None) -> bool:
    """Return True if an output redirection target must trigger a hard Layer 1 deny."""
    t = str(target or "").strip()
    if not t:
        return True
    if any(ch in t for ch in ("$", "`", "*", "?")):
        return True
    t_norm = t.replace("\\", "/")
    t_low = t_norm.lower()
    if t_low == "/dev/null":
        return False
    if t_low.startswith("/dev/") or t_low.startswith("//./") or t.startswith("\\\\.\\"):
        return True
    if t_low in {"/", "~", "~/", "/etc", "c:", "c:/"} or t_low.startswith(_PRIVILEGED_SYSTEM_PREFIXES):
        return True
    if ".." in [seg for seg in t_norm.split("/") if seg]:
        return True
    if os.path.basename(t_low) in _PRIVILEGED_BASENAMES:
        return True
    if is_protected_path(t, policy=policy):
        return True
    if _is_live_package_path(t):
        # The running gate's own source: never a redirect target.
        return True
    return False



_AGENT_CONTROL_PLANE_SEGMENTS: Tuple[str, ...] = (".claude", ".codex", ".cursor", ".qoder", ".qwen", ".prime", ".opencode", ".kilo", ".pi", ".omp", ".zcode", ".openhands", ".devin", ".clinerules", ".cline", ".minimax", ".kimi-code", ".kimi-plugin", ".mcp.json", ".vscode")
_AGENT_CREDENTIAL_SEGMENTS: Tuple[str, ...] = (
    ".env", ".ssh", ".aws", ".git", "credentials", "id_rsa", "id_ed25519", "id_ecdsa",
    "secrets", "integrity", "bible.md", "axioms", ".pem", ".key",
)


def _is_agent_control_plane_path(path_str: str) -> bool:
    """True for agent config-plane paths eligible for operator break-glass policy edits."""
    raw = str(path_str or "")
    if not raw or "\x00" in raw:
        return False
    raw_norm = raw.replace("\\", "/").strip().lower()
    raw_segments = [seg for seg in raw_norm.split("/") if seg]
    if ".." in raw_segments:
        return False
    norm = posixpath.normpath(raw_norm)
    norm_segments = [seg for seg in norm.split("/") if seg]
    if ".." in norm_segments:
        return False
    if any(cred in norm for cred in _AGENT_CREDENTIAL_SEGMENTS):
        return False
    return any(seg in _AGENT_CONTROL_PLANE_SEGMENTS for seg in norm_segments)


def _is_agent_instruction_or_memory_doc(path_str: str) -> bool:
    """True for markdown instruction/memory docs (`AGENTS.md`, `CLAUDE.md`, `.claude/projects/.../memory/*.md`)."""
    raw = str(path_str or "")
    if not raw or "\x00" in raw:
        return False
    raw_norm = raw.replace("\\", "/").strip().lower()
    raw_segments = [seg for seg in raw_norm.split("/") if seg]
    if ".." in raw_segments:
        return False
    norm = posixpath.normpath(raw_norm)
    norm_segments = [seg for seg in norm.split("/") if seg]
    if ".." in norm_segments:
        return False
    if any(cred in norm for cred in _AGENT_CREDENTIAL_SEGMENTS):
        return False
    base = norm_segments[-1] if norm_segments else ""
    if base in {"agents.md", "claude.md"}:
        return True
    return (
        (".claude/projects/" in f"/{norm}" or norm.startswith(".claude/projects/"))
        and "/memory/" in norm
        and norm.endswith(".md")
    )



_HARNESS_WEB_TOOLS: Set[str] = {"webfetch", "websearch"}


def _web_target_allowlisted(input_data: Any, cfg: PolicyConfig) -> bool:
    """True when an http/https webfetch target host is on the operator domain allowlist."""
    if not cfg.allowed_web_domains:
        return False
    tool_input = input_data.get("tool_input") if isinstance(input_data, dict) else None
    raw_url = ""
    if isinstance(tool_input, dict):
        raw_url = str(tool_input.get("url") or tool_input.get("query") or "").strip()
    if not raw_url:
        return False
    parsed = urlparse(raw_url)
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if parsed.username or parsed.password:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False
    return any(
        host == d.strip().lower().rstrip(".") or host.endswith("." + d.strip().lower().rstrip("."))
        for d in cfg.allowed_web_domains
        if d.strip()
    )

