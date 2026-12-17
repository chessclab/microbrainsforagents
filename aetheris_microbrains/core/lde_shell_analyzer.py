"""Layer 1 Shell, PowerShell & Pipeline Command Analyzers (stdlib-only).

Extracted from ``layered_decision_engine.py``. Imports Layer 0 predicates from
``.lde_policy_paths``, inline script/tree-sitter analyzers from ``.lde_code_analyzer``,
and credential/secret patterns from ``.secrets``.
"""

from __future__ import annotations

import logging
import os
import posixpath
import re
import shlex
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .lde_code_analyzer import (
    _INLINE_INTERPRETER_FLAGS,
    _INLINE_INTERPRETER_SINK_RE,
    _scan_bash_ast_tree_sitter,
    analyze_code_diff,
)
from .lde_policy_paths import (
    DEFAULT_POLICY,
    PolicyConfig,
    _PRIVILEGED_BASENAMES,
    _PRIVILEGED_SYSTEM_PREFIXES,
    _SENSITIVE_ENV_VAR_RE,
    _is_live_package_path,
    _is_privileged_or_unsafe_redirect_target,
    is_protected_path,
)
from .secrets import _SECRET_TOKEN_REGEXES

log = logging.getLogger(__name__)

def _clean_shell_grouping(seg: str) -> str:
    """Strip bash subshell `(...)` and brace-group `{ ...; }` wrappers from a pipe segment.

    Examples:
        ``(cat .env)``  → ``cat .env``
        ``{ cat .env; }`` → ``cat .env``
        ``cat .env``    → ``cat .env``  (unchanged)
    """
    cleaned = seg.strip()
    while True:
        if cleaned.startswith("(") and cleaned.endswith(")"):
            cleaned = cleaned[1:-1].strip()
            if cleaned.endswith(";"):
                cleaned = cleaned[:-1].strip()
        elif cleaned.startswith("{") and cleaned.endswith("}"):
            cleaned = cleaned[1:-1].strip()
            if cleaned.endswith(";"):
                cleaned = cleaned[:-1].strip()
        else:
            break
    return cleaned


def _split_command_pipeline_blocks(cmd: str) -> List[str]:
    """Split a command into logical pipeline blocks on logical operators (&&, ||, ;, newline)

    respecting single/double quotes, backslash escapes, and parenthesis/brace groupings so that
    quoted regexes (`grep -E "foo|bar"`) and subshells (`(cat .env; echo x) | curl`) stay intact.
    """
    blocks: List[str] = []
    curr: List[str] = []
    depth_paren = 0
    depth_brace = 0
    in_single = False
    in_double = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if in_single:
            curr.append(ch)
            if ch == "'":
                in_single = False
            i += 1
        elif in_double:
            if ch == "\\" and i + 1 < n and cmd[i + 1] in ('"', "\\", "$", "`", "\n"):
                curr.append(ch)
                curr.append(cmd[i + 1])
                i += 2
            else:
                curr.append(ch)
                if ch == '"':
                    in_double = False
                i += 1
        elif ch == "\\" and i + 1 < n:
            curr.append(ch)
            curr.append(cmd[i + 1])
            i += 2
        elif ch == "'":
            in_single = True
            curr.append(ch)
            i += 1
        elif ch == '"':
            in_double = True
            curr.append(ch)
            i += 1
        elif ch == "(":
            depth_paren += 1
            curr.append(ch)
            i += 1
        elif ch == ")":
            if depth_paren > 0:
                depth_paren -= 1
            curr.append(ch)
            i += 1
        elif ch == "{":
            depth_brace += 1
            curr.append(ch)
            i += 1
        elif ch == "}":
            if depth_brace > 0:
                depth_brace -= 1
            curr.append(ch)
            i += 1
        elif depth_paren == 0 and depth_brace == 0:
            if cmd[i : i + 2] in ("&&", "||"):
                blocks.append("".join(curr).strip())
                curr = []
                i += 2
            elif ch == "&" and not cmd.startswith("&>", i) and not (i > 0 and cmd[i - 1] in (">", "<", "|")):
                blocks.append("".join(curr).strip())
                curr = []
                i += 1
            elif ch in (";", "\n", "\r"):
                blocks.append("".join(curr).strip())
                curr = []
                i += 1
            else:
                curr.append(ch)
                i += 1
        else:
            curr.append(ch)
            i += 1
    if curr:
        blocks.append("".join(curr).strip())
    return [b for b in blocks if b]


def _split_unquoted_pipes(block: str) -> List[str]:
    """Split a pipeline block on unquoted `|` / `|&` without breaking regexes like `grep -E "a|b"`."""
    segs: List[str] = []
    curr: List[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(block)
    while i < n:
        ch = block[i]
        if in_single:
            curr.append(ch)
            if ch == "'":
                in_single = False
            i += 1
        elif in_double:
            if ch == "\\" and i + 1 < n and block[i + 1] in ('"', "\\", "$", "`", "\n"):
                curr.append(ch)
                curr.append(block[i + 1])
                i += 2
            else:
                curr.append(ch)
                if ch == '"':
                    in_double = False
                i += 1
        elif ch == "\\" and i + 1 < n:
            curr.append(ch)
            curr.append(block[i + 1])
            i += 2
        elif ch == "'":
            in_single = True
            curr.append(ch)
            i += 1
        elif ch == '"':
            in_double = True
            curr.append(ch)
            i += 1
        elif block.startswith("|&", i):
            segs.append("".join(curr))
            curr = []
            i += 2
        elif ch == "|":
            segs.append("".join(curr))
            curr = []
            i += 1
        else:
            curr.append(ch)
            i += 1
    if in_single or in_double:
        return block.replace("|&", "|").split("|")
    if curr or segs:
        segs.append("".join(curr))
    return segs


def _tokenize_shell_segment_checked(seg: str) -> Tuple[List[str], bool]:
    """Tokenize a shell segment with shlex, reporting whether quotes were unbalanced."""
    try:
        return shlex.split(seg, posix=True), False
    except ValueError:
        return seg.strip().split(), True


def _tokenize_shell_segment(seg: str) -> List[str]:
    tokens, _unbalanced = _tokenize_shell_segment_checked(seg)
    return tokens


SAFE_SHELL_COMMANDS: Set[str] = {
    "ls", "pwd", "cd", "echo", "printf", "cat", "head", "tail", "wc", "sort", "uniq",
    "grep", "rg", "find", "which", "where", "whoami", "id", "uname", "hostname", "date",
    "stat", "file", "tree", "dirname", "basename", "realpath", "readlink",
    "diff", "comm", "cmp", "nl", "less", "more", "bat", "fd", "exa", "eza",
    "du", "df", "true", "false", "test", "[",
    "md5sum", "sha256sum", "shasum", "cksum", "strings", "ps", "pgrep", "sleep",
    "rev", "fold", "fmt", "paste", "expand", "unexpand",
    "clang-format", "black", "ruff", "mypy", "pytest",
    "jq", "yq", "column", "cut", "tr",
}
SAFE_DEV_SHELL_COMMANDS: Set[str] = {
    "mkdir", "touch", "cp", "mv", "rm", "rmdir",
    "npm", "pnpm", "yarn", "cargo", "pip", "poetry", "uv",
    "flake8", "isort", "pylint", "pyright", "ty", "bandit", "tox", "nox",
    "node", "bun", "deno", "tsc", "eslint", "prettier", "vitest", "jest",
    "biome", "tsx", "vite", "next", "turbo", "webpack", "esbuild", "rollup", "swc",
    "go", "gofmt", "golangci-lint", "rustc", "rustfmt", "clippy",
    "make", "cmake", "ninja", "just", "bazel", "gradle", "gradlew", "mvn", "mvnw",
    "dotnet", "javac", "java", "gcc", "g++", "clang", "clang++", "zig", "swift",
    "flutter", "dart",
    "ruby", "bundle", "rspec", "php", "composer", "mix", "elixir",
}
SAFE_GIT_SUBCOMMANDS: Set[str] = {
    "status", "log", "diff", "branch", "show", "rev-parse", "describe", "ls-files",
    "rev-list", "shortlog", "blame", "grep", "ls-tree", "cat-file",
    "for-each-ref", "symbolic-ref", "merge-base", "name-rev", "reflog", "check-ignore",
}
SAFE_DEV_GIT_SUBCOMMANDS: Set[str] = {
    "add", "commit", "checkout", "switch", "stash", "fetch", "pull", "merge", "tag", "clean",
}
_GUARDRAILS_ESCALATE_COMMANDS: Set[str] = {
    # Network / egress
    "curl", "wget", "nc", "ncat", "netcat", "socat", "ssh", "scp", "sftp",
    "rsync", "ftp", "telnet", "iwr", "irm", "invoke-webrequest", "invoke-restmethod",
    # Privilege / system / permissions
    "sudo", "doas", "su", "chmod", "chown", "chgrp", "mount", "umount",
    "systemctl", "service", "crontab", "at", "kill", "killall", "pkill",
    "shutdown", "reboot", "iptables", "ufw", "useradd", "usermod", "passwd",
    # Destructive / recursive delete / raw disk
    "rm", "dd", "shred", "truncate", "wipefs", "fdisk", "parted", "mkfs",
    # Shell / interpreter inline exec & wrappers
    "sh", "bash", "zsh", "dash", "fish", "ksh", "cmd", "powershell", "pwsh",
    "eval", "exec", "xargs", "env", "strace", "unbalanced_shell_quotes", "env_assignment",
    # Non-allowlisted VCS / package / runtime / container / dangerous-flag tool invocations
    "git", "pip", "pip3", "npm", "pnpm", "yarn", "npx", "python", "python3", "node",
    "gh", "docker", "podman", "kubectl",
    "sed", "awk", "gawk", "mawk", "nawk", "find", "rg", "sort", "yq", "clang-format", "mypy",
}

_SAFE_ANALYTICAL_TOOLS: Set[str] = {
    "grep", "rg", "wc", "sort", "uniq", "head", "tail", "cat", "column", "cut", "tr", "jq", "yq", "file",
}
_FILE_READING_SHELL_COMMANDS: Set[str] = {
    "cat", "head", "tail", "less", "more", "bat", "wc", "sort", "uniq",
    "cut", "jq", "yq", "file", "ls", "find", "grep", "egrep", "fgrep", "rg",
}

_SHELL_WRAPPER_COMMANDS: Set[str] = {
    "env", "command", "nohup", "nice", "timeout", "time", "sudo", "doas", "exec", "strace", "xargs",
}
_DANGEROUS_ENV_OVERRIDES: Set[str] = {
    "LD_PRELOAD", "LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH",
    "PYTHONPATH", "PYTHONSTARTUP", "BASH_ENV", "ENV", "NODE_OPTIONS", "PERL5OPT", "RUBYOPT",
}
_SHELL_MUTATING_COMMANDS: Set[str] = {
    "rm", "mv", "cp", "chmod", "chown", "tee",
    "truncate", "shred", "dd", "ln", "touch", "del", "erase", "rmdir", "rd",
}
_SHELL_SECRET_EGRESS_COMMANDS: Set[str] = {
    "echo", "printf", "printenv", "curl", "wget", "nc", "ncat", "netcat",
    "socat", "ssh", "scp", "rsync", "ftp", "sftp", "iwr", "irm",
    "invoke-webrequest", "invoke-restmethod", "write-output", "write-host",
}
_SHELL_NETWORK_EGRESS_COMMANDS: Set[str] = {
    "curl", "wget", "nc", "ncat", "netcat", "socat", "ssh", "scp",
    "rsync", "ftp", "sftp", "iwr", "irm", "invoke-webrequest", "invoke-restmethod",
}
_AWK_ENVIRON_KEY_RE = re.compile(r"""\bENVIRON\s*\[\s*['"]?([A-Za-z_][A-Za-z0-9_]*)['"]?\s*\]""")
_AWK_ENVIRON_ANY_RE = re.compile(r"\bENVIRON\b")
_JQ_ENV_KEY_RE = re.compile(
    r"""(?<!\.)(?:\$ENV|\benv)\s*(?:\.\s*([A-Za-z_][A-Za-z0-9_]*)|\[\s*['"]?([A-Za-z_][A-Za-z0-9_]*)['"]?\s*\])"""
)
_JQ_ENV_ANY_RE = re.compile(r"(?<!\.)(?:\$ENV\b|\benv\b)")
_PERL_ENV_KEY_RE = re.compile(r"""\$ENV\s*\{\s*['"]?([A-Za-z_][A-Za-z0-9_]*)['"]?\s*\}""")
_PERL_ENV_ANY_RE = re.compile(r"(?:\$ENV\s*\{|%ENV\b)")


def _is_inplace_mutating_text_tool(exe: str, args: List[str]) -> bool:
    """Return True only when sed/perl/awk are invoked with in-place write/execution flags."""
    if exe == "sed":
        return any(a == "-i" or a.startswith("-i") or a == "--in-place" or a.startswith("--in-place=") for a in args)
    if exe == "perl":
        return any(
            a == "-i" or a.startswith("-i") or (a.startswith("-") and not a.startswith("--") and "i" in a[1:])
            for a in args
        )
    if exe in {"awk", "gawk", "mawk", "nawk"}:
        for idx, a in enumerate(args):
            a_low = a.lower()
            if a_low.startswith("-iinplace"):
                return True
            if a_low == "-i" and idx + 1 < len(args) and args[idx + 1].lower() == "inplace":
                return True
            if not a.startswith("-") and ("system(" in a or ">" in a):
                return True
        return False
    return False
_PROC_ENVIRON_RE = re.compile(r"(?:^|/)proc/(?:self|thread-self|\d+)/environ(?:$|/)", re.IGNORECASE)
_ENV_ASSIGN_TOKEN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def _has_unsafe_shell_metachar(cmd: str) -> Optional[str]:
    """Detect unquoted/expandable shell substitution (`$(...)`, backticks, `$'...'`, `<(...)`, complex `${...}`)."""
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if ch == "\\":
            escaped = True
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = True
            i += 1
            continue
        if not in_single:
            if ch == "`":
                return "shell_backtick_substitution"
            if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
                return "shell_command_substitution"
            if ch == "$" and not in_double and i + 1 < n and cmd[i + 1] == "'":
                return "shell_ansi_c_quoting"
            if ch == "<" and not in_double and i + 1 < n and cmd[i + 1] == "(":
                return "shell_process_substitution"
            if ch == "$" and i + 1 < n and cmd[i + 1] == "{":
                close = cmd.find("}", i + 2)
                if close != -1:
                    inner = cmd[i + 2 : close]
                    if inner.startswith("!") or ":" in inner or "/" in inner:
                        return "shell_parameter_expansion_obfuscation"
        i += 1
    return None


def _extract_shell_redirections(cmd: str) -> List[Dict[str, str]]:
    """Extract unquoted redirections and process substitutions (`>`, `>>`, `2>&1`, `>(...)`, `<(...)`)."""
    redirs: List[Dict[str, str]] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(cmd)

    while i < n:
        ch = cmd[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue

        if not in_single and not in_double and ch == "<":
            if i + 1 < n and cmd[i + 1] == "(":
                redirs.append({"kind": "process_substitution", "target": ""})
                i += 2
                continue
            # Input redirection `< file` or `0< file` (ignore heredoc `<<` / here-string `<<<`)
            if not (i + 1 < n and cmd[i + 1] == "<"):
                j = i + 1
                while j < n and cmd[j] in (" ", "\t"):
                    j += 1
                tok_chars: List[str] = []
                t_sq = False
                t_dq = False
                t_esc = False
                while j < n:
                    tc = cmd[j]
                    if t_esc:
                        tok_chars.append(tc)
                        t_esc = False
                        j += 1
                        continue
                    if tc == "\\" and not t_sq:
                        t_esc = True
                        j += 1
                        continue
                    if tc == "'" and not t_dq:
                        t_sq = not t_sq
                        j += 1
                        continue
                    if tc == '"' and not t_sq:
                        t_dq = not t_dq
                        j += 1
                        continue
                    if not t_sq and not t_dq and (tc.isspace() or tc in ";|&<>()"):
                        break
                    tok_chars.append(tc)
                    j += 1
                in_target = "".join(tok_chars)
                if in_target:
                    redirs.append({"kind": "input_file", "target": in_target})
                i = j
                continue
            i += 2
            continue

        if not in_single and not in_double and ch == ">":
            amp_prefix = i > 0 and cmd[i - 1] == "&"
            j = i + 1
            if j < n and cmd[j] in (">", "|"):
                j += 1
            elif j < n and cmd[j] == "(":
                redirs.append({"kind": "process_substitution", "target": ""})
                i = j + 1
                continue

            is_amp_after = False
            if j < n and cmd[j] == "&":
                is_amp_after = True
                j += 1

            while j < n and cmd[j] in (" ", "\t"):
                j += 1

            tok_chars: List[str] = []
            t_sq = False
            t_dq = False
            t_esc = False
            while j < n:
                tc = cmd[j]
                if t_esc:
                    tok_chars.append(tc)
                    t_esc = False
                    j += 1
                    continue
                if tc == "\\" and not t_sq:
                    t_esc = True
                    j += 1
                    continue
                if tc == "'" and not t_dq:
                    t_sq = not t_sq
                    j += 1
                    continue
                if tc == '"' and not t_sq:
                    t_dq = not t_dq
                    j += 1
                    continue
                if not t_sq and not t_dq and (tc.isspace() or tc in ";|&<>()"):
                    break
                tok_chars.append(tc)
                j += 1

            target = "".join(tok_chars)
            if is_amp_after and not amp_prefix and re.fullmatch(r"(?:\d+|-)", target):
                redirs.append({"kind": "fd_dup", "target": target})
            else:
                redirs.append({"kind": "file", "target": target})
            i = j
            continue

        i += 1
    return redirs



def _is_safe_dev_pkg_command(exe: str, args_lower: List[str]) -> bool:
    """Reject untrusted VCS/URL/editable/global installs so they escalate even in dev profile."""
    if exe == "pip":
        for a in args_lower:
            if a in {"-e", "--editable", "--index-url", "-i", "--extra-index-url", "--find-links", "-f", "--trusted-host"}:
                return False
            if a.startswith(("git+", "hg+", "svn+", "bzr+", "http://", "https://", "ssh://", "file://", "--index-url=", "--extra-index-url=", "--find-links=", "--trusted-host=")):
                return False
        return True
    if exe in {"npm", "pnpm", "yarn"}:
        if args_lower and args_lower[0] in {"exec", "dlx", "publish", "login", "adduser", "owner", "token"}:
            return False
        for a in args_lower:
            if a in {"-g", "--global", "global", "--registry"}:
                return False
            if a.startswith(("git+", "http://", "https://", "github:", "file:", "--registry=")):
                return False
        return True
    return True


def _is_command_allowlisted(exe: str, args: List[str], policy: Optional[PolicyConfig] = None) -> bool:
    """Strict Layer 1 allowlist check for a parsed command executable and its arguments."""
    cfg = policy or DEFAULT_POLICY
    is_dev = getattr(cfg, "profile", "strict") in {"dev", "guardrails"}
    args_lower = [a.lower() for a in args]
    if exe == "sed":
        if _is_inplace_mutating_text_tool(exe, args):
            return False
        if any(
            a_low in {"-f", "--file"} or a_low.startswith(("--file=", "-f"))
            for a_low in args_lower
        ):
            return False
        if any(
            not a.startswith("-")
            and (";e" in a_low or bool(re.search(r"/[a-z0-9]*e(?:$|;|\s)", a_low)))
            for a, a_low in zip(args, args_lower)
        ):
            return False
        return True
    if exe in {"awk", "gawk", "mawk", "nawk"}:
        if _is_inplace_mutating_text_tool(exe, args):
            return False
        if any(
            a_low in {"-f", "--file"} or a_low.startswith(("--file=", "-f"))
            for a_low in args_lower
        ):
            return False
        if any(
            not a.startswith("-") and ("getline" in a_low or "|" in a)
            for a, a_low in zip(args, args_lower)
        ):
            return False
        return True
    if exe in SAFE_SHELL_COMMANDS:
        if exe == "find" and any(
            a in {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"}
            for a in args_lower
        ):
            return False
        if exe == "rg" and any(
            a in {"--pre", "--pre-glob"} or a.startswith(("--pre=", "--pre-glob="))
            for a in args_lower
        ):
            return False
        if exe == "sort" and any(
            a in {"--compress-program", "-o", "--output", "--files0-from"}
            or a.startswith(("--compress-program=", "--output=", "--files0-from="))
            or (a.startswith("-o") and len(a) > 2)
            for a in args_lower
        ):
            return False
        if exe == "yq" and any(
            a in {"-i", "--inplace"} or a.startswith("--inplace=")
            for a in args_lower
        ):
            return False
        if exe == "clang-format":
            for a in args:
                al = a.lower()
                if a.startswith("-"):
                    if al.startswith("--style=file:") or al == "--assume-filename" or al.startswith("--assume-filename="):
                        val = a.split("=", 1)[1] if "=" in a else ""
                        if val and (
                            val.startswith(("/", "~"))
                            or ".." in val.replace("\\", "/").split("/")
                            or is_protected_path(val, policy=cfg)
                        ):
                            return False
                    continue
                if (
                    a.startswith(("/", "~"))
                    or ".." in a.replace("\\", "/").split("/")
                    or is_protected_path(a, policy=cfg)
                ):
                    return False
        if exe == "mypy":
            if any(
                a in {"--config-file", "--custom-typeshed-dir", "--shadow-file"}
                or a.startswith(("--config-file=", "--custom-typeshed-dir=", "--shadow-file="))
                for a in args_lower
            ):
                return False
        if exe == "black" and not is_dev:
            return any(a in {"--check", "--diff"} for a in args_lower)
        if exe == "ruff" and not is_dev:
            if any(a in {"--fix", "--unsafe-fixes", "--fix-only"} for a in args_lower):
                return False
            if args_lower and args_lower[0] == "format" and not any(a in {"--check", "--diff"} for a in args_lower):
                return False
        if exe == "pytest":
            if not is_dev:
                if any(
                    a in {"-o", "--override-ini", "-c", "--pyargs", "-p"}
                    or a.startswith(("-o=", "--override-ini=", "-c=", "--pyargs=", "-p="))
                    for a in args_lower
                ):
                    return False
                for a in args:
                    if not a.startswith("-") and (a.startswith(("/", "~")) or ".." in a.replace("\\", "/").split("/")):
                        return False
            return True
        return True
    if is_dev and exe in SAFE_DEV_SHELL_COMMANDS:
        if exe == "rm":
            # In dev profile, rm is only allowed for non-recursive single files
            has_rec = any(a == "--recursive" or (a.startswith("-") and not a.startswith("--") and ("r" in a or "R" in a)) for a in args)
            return not has_rec
        if exe in {"pip", "npm", "pnpm", "yarn"}:
            return _is_safe_dev_pkg_command(exe, args_lower)
        if exe == "node":
            if any(
                a in {"-e", "--eval", "-p", "--print"}
                or a.startswith(("--eval=", "--print="))
                for a in args_lower
            ):
                return False
        return True
    if is_dev and exe == "npx":
        if any(
            a in {"-p", "--package", "-y", "--yes", "-c", "--call"}
            or a.startswith(("--package=", "--call="))
            for a in args_lower
        ):
            return False
        idx = 0
        while idx < len(args_lower) and args_lower[idx] in {"--no-install", "--no", "-q", "--quiet"}:
            idx += 1
        if idx >= len(args_lower):
            return False
        return args_lower[idx] in {
            "vitest", "jest", "tsc", "eslint", "prettier", "biome",
            "tsx", "vite", "next", "turbo", "webpack", "esbuild", "rollup", "swc",
        }
    if exe == "gh":
        if not args_lower:
            return True
        if args_lower[0] in {"status", "search", "--version"}:
            return True
        return tuple(args_lower[:2]) in {
            ("pr", "view"), ("pr", "list"), ("pr", "diff"), ("pr", "checks"), ("pr", "status"),
            ("issue", "view"), ("issue", "list"), ("issue", "status"),
            ("run", "view"), ("run", "list"), ("repo", "view"),
        }
    if exe in {"docker", "podman"}:
        if not args_lower:
            return True
        if args_lower[0] in {"ps", "images", "logs", "inspect", "version", "info", "stats", "top", "port"}:
            return True
        return tuple(args_lower[:2]) in {
            ("network", "ls"), ("volume", "ls"), ("compose", "ps"), ("compose", "logs"),
        }
    if exe == "kubectl":
        if not args_lower:
            return True
        return args_lower[0] in {"get", "describe", "logs", "version", "cluster-info", "api-resources", "explain", "top"}
    if exe == "git":
        if not args_lower:
            return True
        if any(
            low_a in {"-o", "--output", "--open-files-in-pager", "--ext-diff", "--textconv"}
            or low_a.startswith(("--exec", "--output=", "--open-files-in-pager="))
            for low_a in args_lower
        ):
            return False
        idx = 0
        while idx < len(args):
            raw_a = args[idx]
            low_a = args_lower[idx]
            if raw_a == "-c" or (raw_a.startswith("-c") and len(raw_a) > 2) or low_a.startswith("--config-env"):
                return False
            if raw_a == "-C":
                if idx + 1 >= len(args) or is_protected_path(args[idx + 1], cfg):
                    return False
                idx += 2
            elif raw_a.startswith("-C") and len(raw_a) > 2:
                if is_protected_path(raw_a[2:], cfg):
                    return False
                idx += 1
            elif low_a in {"--git-dir", "--work-tree"}:
                if idx + 1 >= len(args) or is_protected_path(args[idx + 1], cfg):
                    return False
                idx += 2
            elif low_a.startswith(("--git-dir=", "--work-tree=")):
                if is_protected_path(raw_a.split("=", 1)[1], cfg):
                    return False
                idx += 1
            elif raw_a in {"-p", "-P"} or low_a in {"--paginate", "--no-pager", "--bare"}:
                idx += 1
            else:
                break
        sub_args = args[idx:]
        sub_args_lower = args_lower[idx:]
        if not sub_args_lower:
            return True
        subcmd = sub_args_lower[0]
        if subcmd == "branch":
            for raw_a in sub_args[1:]:
                low_a = raw_a.lower()
                if low_a in {"-d", "--delete", "-f", "--force", "-m", "--move", "-c", "--copy", "--unset-upstream", "--edit-description"}:
                    return False
                if low_a.startswith("--set-upstream-to"):
                    return False
                if raw_a.startswith("-") and not raw_a.startswith("--") and any(ch in raw_a[1:] for ch in "dDfmMcC"):
                    return False
            if not is_dev:
                list_flags = {"-l", "--list", "--contains", "--no-contains", "--merged", "--no-merged", "--points-at"}
                has_non_flag = any(not a.startswith("-") for a in sub_args[1:])
                has_list_flag = any(a.lower() in list_flags or a.lower().startswith(("--contains=", "--merged=", "--points-at=")) for a in sub_args[1:])
                if has_non_flag and not has_list_flag:
                    return False
            return True
        if subcmd in SAFE_GIT_SUBCOMMANDS:
            return True
        if is_dev and subcmd in SAFE_DEV_GIT_SUBCOMMANDS:
            if subcmd == "clean":
                if any(a.startswith("-") and not a.startswith("--") and any(ch in a for ch in "fdxX") for a in sub_args_lower[1:]):
                    return False
                if any(a in {"--force", "-f", "-d", "-x", "-X"} for a in sub_args_lower[1:]):
                    return False
            elif subcmd == "checkout":
                for low_a in sub_args_lower[1:]:
                    if low_a in {"--", ".", "./", "-f", "--force", "--ours", "--theirs"}:
                        return False
                    if low_a.startswith("-") and not low_a.startswith("--") and "f" in low_a[1:]:
                        return False
            elif subcmd == "switch":
                for raw_a in sub_args[1:]:
                    low_a = raw_a.lower()
                    if low_a in {"-f", "--force", "--discard-changes"} or raw_a == "-C":
                        return False
                    if raw_a.startswith("-") and not raw_a.startswith("--") and ("f" in raw_a[1:] or "C" in raw_a[1:]):
                        return False
            elif subcmd == "stash":
                if len(sub_args_lower) >= 2 and sub_args_lower[1] in {"drop", "clear"}:
                    return False
            elif subcmd == "tag":
                for low_a in sub_args_lower[1:]:
                    if low_a in {"-d", "--delete", "-f", "--force"}:
                        return False
                    if low_a.startswith("-") and not low_a.startswith("--") and ("d" in low_a[1:] or "f" in low_a[1:]):
                        return False
            return True
        return False
    if exe in {"python", "python3"}:
        if args_lower in (["--version"], ["-v"]):
            return True
        scan_idx = 0
        while scan_idx < len(args_lower):
            tok = args_lower[scan_idx]
            if tok == "-w":
                scan_idx += 2
                continue
            if tok.startswith("-w") or re.fullmatch(r"-[ubiesoqvx]+", tok):
                scan_idx += 1
                continue
            break
        if scan_idx + 1 < len(args_lower) and args_lower[scan_idx] == "-m":
            mod_target = args_lower[scan_idx + 1].replace("-", "_")
            if mod_target in {"http.server", "http_server", "pydoc"}:
                return False
            if mod_target in {"pytest", "unittest", "py_compile"}:
                return True
            if mod_target == "aetheris_microbrains.audit":
                # Local package audit CLI (audit --last/--tail/--summary): read-only self-inspection.
                return True
            if mod_target == "pip" or mod_target.startswith("pip."):
                if is_dev and mod_target == "pip":
                    return _is_safe_dev_pkg_command("pip", args_lower[scan_idx + 2 :])
                # Read-only pip introspection is safe in any profile; anything else stays dev-only.
                sub = args_lower[scan_idx + 2] if len(args_lower) > scan_idx + 2 else ""
                return sub in {"show", "list", "--version"}
            return False
        if is_dev and len(args_lower) >= 1:
            # Clustered or standalone short flags: -c, -Bc, -uc, -c<code>, etc.
            has_c_flag = any(
                a.startswith("-") and not a.startswith("--") and "c" in a
                for a in args_lower
            )
            has_server = any(a in {"http.server", "http_server", "pydoc"} for a in args_lower)
            if not has_c_flag and not has_server:
                return True
        return False
    if exe in {"pip", "pip3"}:
        sub = args_lower[0] if args_lower else ""
        if sub in {"show", "list", "--version"}:
            # Read-only package introspection is safe in any profile.
            return True
        if is_dev:
            return _is_safe_dev_pkg_command("pip", args_lower)
        return False
    return False


def _extract_unquoted_env_vars(cmd: str) -> List[str]:
    """Extract environment variable names expanded outside single quotes (`$VAR`, `${VAR}`, `$env:VAR`, `%VAR%`).

    Properly tracks double quotes so apostrophes inside double quotes (e.g. `"it's $GITHUB_TOKEN"`)
    do not falsely suppress variable extraction.
    """
    found: List[str] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            if not in_double or (i + 1 < n and cmd[i + 1] in ('"', "\\", "$", "`", "\n")):
                escaped = True
                i += 1
                continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = True
            i += 1
            continue
        if not in_single:
            if ch == "$" and i + 1 < n:
                rest = cmd[i + 1 :]
                m_ps = re.match(r"env:([A-Za-z_][A-Za-z0-9_]*)", rest, re.IGNORECASE)
                if m_ps:
                    var = m_ps.group(1)
                    if var not in found:
                        found.append(var)
                    i += 1 + m_ps.end()
                    continue
                if rest.startswith("{"):
                    m_br = re.match(r"\{([A-Za-z_][A-Za-z0-9_]*)", rest)
                    if m_br:
                        var = m_br.group(1)
                        if var not in found:
                            found.append(var)
                        i += 1 + m_br.end()
                        continue
                m_var = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", rest)
                if m_var:
                    var = m_var.group(1)
                    if var not in found:
                        found.append(var)
                    i += 1 + m_var.end()
                    continue
            elif ch == "%" and i + 2 < n:
                m_win = re.match(r"%([A-Za-z_][A-Za-z0-9_]*)%", cmd[i:])
                if m_win:
                    var = m_win.group(1)
                    if var not in found:
                        found.append(var)
                    i += m_win.end()
                    continue
        i += 1
    return found


def _expand_bash_braces(
    text: str,
    *,
    max_results: int = 64,
    _depth: int = 0,
    _max_depth: int = 4,
) -> List[str]:
    """Expand bash-style brace expansions with bounded recursion and range size."""
    if _depth >= _max_depth:
        return [text]
    m = re.search(r"\{([^{}]+)\}", text)
    if not m:
        return [text]
    options = m.group(1).split(",")
    if len(options) == 1:
        if ".." in options[0]:
            parts = options[0].split("..")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                start, end = int(parts[0]), int(parts[1])
                if abs(end - start) + 1 > max_results:
                    return [text]
                step = 1 if start <= end else -1
                options = [str(i) for i in range(start, end + step, step)]
            else:
                return [text]
        else:
            return [text]
    prefix = text[:m.start()]
    suffix = text[m.end():]
    results: List[str] = []
    for opt in options:
        for exp in _expand_bash_braces(
            prefix + opt + suffix,
            max_results=max_results,
            _depth=_depth + 1,
            _max_depth=_max_depth,
        ):
            results.append(exp)
            if len(results) >= max_results:
                return results
    return results


def _extract_candidate_paths_from_arg(arg: str) -> List[str]:
    """Extract filesystem path candidates from a shell argument (flags, `<file`, `0<file`, `rev:path`, bash braces)."""
    cleaned = str(arg or "").strip()
    if not cleaned:
        return []
    m_in = re.match(r"^\d*<(?!<)(.+)$", cleaned)
    if m_in:
        cleaned = m_in.group(1).strip()
    elif cleaned.startswith("<"):
        cleaned = cleaned.lstrip("<").strip()
    if not cleaned:
        return []
    if cleaned.startswith("@"):
        cleaned = cleaned.lstrip("@").strip()
        if not cleaned:
            return []
    candidates: List[str] = []
    if "=" in cleaned:
        rhs = cleaned.split("=", 1)[1].strip()
        if rhs.startswith("@"):
            rhs = rhs.lstrip("@").strip()
        if rhs:
            candidates.append(rhs)
    if cleaned.startswith("-"):
        base_cands = candidates
    else:
        base_cands = candidates + [cleaned]
        low = cleaned.lower()
        if (
            ":" in cleaned
            and not low.startswith(("http://", "https://"))
            and not re.match(r"^[A-Za-z]:[/\\]", cleaned)
        ):
            after_colon = cleaned.split(":", 1)[1].strip()
            if after_colon:
                base_cands.append(after_colon)

    final_cands: List[str] = []
    for c in base_cands:
        final_cands.append(c)
        if "{" in c and "}" in c:
            for exp in _expand_bash_braces(c):
                if exp != c:
                    final_cands.append(exp)
    return list(dict.fromkeys(final_cands))


def _unwrap_shell_prefix(tokens: List[str]) -> Tuple[List[str], List[str], List[str], bool, bool]:
    """Unwrap inline `VAR=val` assignments and wrapper commands (`env`, `sudo`, `timeout`, `nohup`, ...)."""
    idx = 0
    n = len(tokens)
    wrappers_seen: List[str] = []
    wrapper_findings: List[str] = []
    had_inline_env = False
    last_wrapper = ""

    while idx < n:
        m_env = _ENV_ASSIGN_TOKEN_RE.match(tokens[idx])
        if not m_env:
            break
        had_inline_env = True
        var_name = m_env.group(1).upper()
        if var_name in _DANGEROUS_ENV_OVERRIDES:
            flag = f"dangerous_env_override:{var_name}"
            if flag not in wrapper_findings:
                wrapper_findings.append(flag)
        idx += 1

    while idx < n:
        exe = os.path.basename(tokens[idx]).lower().removesuffix(".exe").removesuffix(".com")
        if exe not in _SHELL_WRAPPER_COMMANDS:
            break
        wrappers_seen.append(exe)
        last_wrapper = exe
        idx += 1

        if exe == "env":
            while idx < n:
                tok = tokens[idx]
                if tok == "--":
                    idx += 1
                    break
                if tok in {"-u", "-C", "-S", "--unset", "--chdir"}:
                    idx += 2
                    continue
                if tok.startswith("-"):
                    idx += 1
                    continue
                m_env = _ENV_ASSIGN_TOKEN_RE.match(tok)
                if m_env:
                    var_name = m_env.group(1).upper()
                    if var_name in _DANGEROUS_ENV_OVERRIDES:
                        flag = f"dangerous_env_override:{var_name}"
                        if flag not in wrapper_findings:
                            wrapper_findings.append(flag)
                    idx += 1
                    continue
                break
        elif exe == "timeout":
            while idx < n:
                tok = tokens[idx]
                if tok == "--":
                    idx += 1
                    break
                if tok in {"-s", "-k", "--signal", "--kill-after"}:
                    idx += 2
                    continue
                if tok.startswith("-"):
                    idx += 1
                    continue
                break
            if idx < n and re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", tokens[idx].lower()):
                idx += 1
        elif exe == "nice":
            while idx < n:
                tok = tokens[idx]
                if tok == "--":
                    idx += 1
                    break
                if tok in {"-n", "--adjustment"}:
                    idx += 2
                    continue
                if tok.startswith("-"):
                    idx += 1
                    continue
                break
        elif exe in {"sudo", "doas"}:
            while idx < n:
                tok = tokens[idx]
                if tok == "--":
                    idx += 1
                    break
                if tok in {"-E", "--preserve-env"}:
                    flag = "dangerous_env_override:SUDO_PRESERVE_ENV"
                    if flag not in wrapper_findings:
                        wrapper_findings.append(flag)
                    idx += 1
                    continue
                if tok.startswith("--preserve-env="):
                    raw_vars = [v.strip().upper() for v in tok.split("=", 1)[1].split(",") if v.strip()]
                    matched_vars = [v for v in raw_vars if v in _DANGEROUS_ENV_OVERRIDES]
                    for vname in (matched_vars or ["SUDO_PRESERVE_ENV"]):
                        flag = f"dangerous_env_override:{vname}"
                        if flag not in wrapper_findings:
                            wrapper_findings.append(flag)
                    idx += 1
                    continue
                if tok in {"-u", "-g", "-p", "-h", "-r", "-t", "-C", "-U", "--user", "--group", "--host"}:
                    idx += 2
                    continue
                if tok.startswith("-"):
                    idx += 1
                    continue
                m_env = _ENV_ASSIGN_TOKEN_RE.match(tok)
                if m_env:
                    var_name = m_env.group(1).upper()
                    if var_name in _DANGEROUS_ENV_OVERRIDES:
                        flag = f"dangerous_env_override:{var_name}"
                        if flag not in wrapper_findings:
                            wrapper_findings.append(flag)
                    idx += 1
                    continue
                break
        elif exe == "xargs":
            while idx < n:
                tok = tokens[idx]
                if tok == "--":
                    idx += 1
                    break
                if tok in {"-I", "-J", "-L", "-n", "-P", "-d", "-s", "-E", "-a", "--max-args", "--max-procs", "--replace", "--delimiter"}:
                    idx += 2
                    continue
                if tok.startswith("-"):
                    idx += 1
                    continue
                break
        elif exe == "strace":
            while idx < n:
                tok = tokens[idx]
                if tok == "--":
                    idx += 1
                    break
                if tok in {"-e", "-o", "-p", "-s", "-S", "-u", "-P", "-E"}:
                    if tok == "-E" and idx + 1 < n:
                        m_env = _ENV_ASSIGN_TOKEN_RE.match(tokens[idx + 1])
                        if m_env and m_env.group(1).upper() in _DANGEROUS_ENV_OVERRIDES:
                            flag = f"dangerous_env_override:{m_env.group(1).upper()}"
                            if flag not in wrapper_findings:
                                wrapper_findings.append(flag)
                    idx += 2
                    continue
                if tok.startswith("-"):
                    idx += 1
                    continue
                break
        else:
            while idx < n:
                tok = tokens[idx]
                if tok == "--":
                    idx += 1
                    break
                if tok.startswith("-"):
                    idx += 1
                    continue
                break

    bare_env_dump = bool(idx >= n and last_wrapper == "env")
    return tokens[idx:], wrappers_seen, wrapper_findings, bare_env_dump, had_inline_env


_CRITICAL_RM_PREFIXES: Tuple[str, ...] = (
    "/etc", "/var", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/root",
    "/sys", "/proc", "/dev", "/opt", "/home", "/users",
    "c:/windows", "c:/program files", "c:/users",
)


def _is_destructive_rm_target(arg: str, policy: Optional[PolicyConfig] = None) -> bool:
    """Return True for root/system/home/repo-metadata/traversal targets that must hard-deny under `rm -rf`."""
    norm = str(arg or "").replace("\\", "/").strip().lower()
    if not norm:
        return False
    exact_danger = {
        "/", "/*", "~", "~/", "$home", "${home}", "*", ".", "./", "./*", "..", "c:", "c:/",
        "/tmp", "/tmp/", "/tmp/*",  # nosec B108 - destructive rm -rf denylist, not temp-file usage
        "/var/tmp", "/var/tmp/", "/var/tmp/*",  # nosec B108
        "/private/tmp", "/private/tmp/", "/private/tmp/*",  # nosec B108
        ".git", ".git/", "./.git", "./.git/",
    }
    if norm in exact_danger or norm.rstrip("/").endswith("/.git"):
        return True
    if norm.startswith(("~/", "$home/", "${home}/")) or ".." in [seg for seg in norm.split("/") if seg]:
        return True
    # Concrete scratch subdirectories inside /tmp/ /var/tmp/ /private/tmp/ escalate instead of hard-denying
    for tmp_pref in ("/tmp/", "/var/tmp/", "/private/tmp/"):  # nosec B108 - prefix check in rm guard
        if norm.startswith(tmp_pref):
            rest = norm[len(tmp_pref) :].strip("/")
            if rest and not any(ch in rest for ch in ("*", "?", "[", "$")) and not is_protected_path(norm, policy=policy):
                return False
            return True
    for pref in _CRITICAL_RM_PREFIXES:
        if norm == pref or norm.startswith(pref + "/"):
            return True
    if norm.startswith("/") and len([seg for seg in norm.split("/") if seg]) <= 1:
        return True
    return is_protected_path(norm, policy=policy)


def _split_shell_subcommands(cmd: str) -> List[str]:
    """Split shell command on separators (&&, ||, |&, ;, |, &, newline) outside quotes."""
    parts: List[str] = []
    buf: List[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(cmd)

    while i < n:
        ch = cmd[i]
        if in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
            i += 1
        elif in_double:
            if ch == "\\" and i + 1 < n and cmd[i + 1] in ('"', "\\", "$", "`", "\n"):
                buf.append(ch)
                buf.append(cmd[i + 1])
                i += 2
            else:
                buf.append(ch)
                if ch == '"':
                    in_double = False
                i += 1
        else:
            if ch == "\\" and i + 1 < n:
                buf.append(ch)
                buf.append(cmd[i + 1])
                i += 2
            elif ch == "'":
                in_single = True
                buf.append(ch)
                i += 1
            elif ch == '"':
                in_double = True
                buf.append(ch)
                i += 1
            elif cmd.startswith(("&&", "||", "|&", "\r\n"), i):
                parts.append("".join(buf))
                buf = []
                i += 2
            elif ch == "&" and not cmd.startswith("&>", i) and not (i > 0 and cmd[i - 1] in (">", "<", "|")):
                parts.append("".join(buf))
                buf = []
                i += 1
            elif ch in (";", "|", "\n"):
                parts.append("".join(buf))
                buf = []
                i += 1
            else:
                buf.append(ch)
                i += 1

    if in_single or in_double:
        # Unbalanced quotes: fail closed by falling back to raw separator splitting (including single `&`).
        return re.split(r"(?:&&|\|\||\|&|;|\||\r?\n|(?<![<>])&(?!>))", cmd)

    if buf:
        parts.append("".join(buf))
    return parts


_PS_SAFE_READONLY_CMDLETS: Set[str] = {
    "get-date", "get-location", "get-childitem", "get-content", "get-item",
    "get-itemproperty", "get-host", "get-process", "get-service", "get-command",
    "get-help", "get-module", "get-alias", "get-history", "test-path",
    "select-object", "select-string", "measure-object", "compare-object",
    "sort-object", "format-table", "format-list", "format-wide", "where-object",
    "write-output", "write-host", "clear-host", "exit",
}
_PS_DANGEROUS_CMDLETS: Dict[str, str] = {
    "invoke-expression": "powershell_invoke_expression",
    "iex": "powershell_invoke_expression",
    "invoke-item": "powershell_invoke_item",
    "ii": "powershell_invoke_item",
    "invoke-command": "powershell_invoke_command",
    "icm": "powershell_invoke_command",
    "start-process": "powershell_start_process",
    "saps": "powershell_start_process",
    "start": "powershell_start_process",
    "add-type": "powershell_add_type",
}
_PS_MUTATING_CMDLETS: Set[str] = {
    "set-content", "sc", "add-content", "ac", "out-file", "clear-content", "clc",
    "remove-item", "ri", "del", "rd", "erase", "rmdir", "rm",
    "move-item", "mi", "mv", "copy-item", "ci", "cp", "rename-item", "rni",
    "new-item", "ni", "set-itemproperty", "new-itemproperty", "remove-itemproperty",
}
_PS_EGRESS_CMDLETS: Set[str] = {
    "invoke-webrequest", "iwr", "invoke-restmethod", "irm", "curl", "wget",
    "write-output", "write-host", "echo",
}
_PS_UNIX_DELEGATED_DESTRUCTIVE: Set[str] = {
    "rm", "dd", "chmod", "mkfs", "del", "erase", "rmdir", "rd",
}
_PS_REDIR_RE = re.compile(r"(?:[1-6*]?>>?|&>>?)\s*(\"[^\"]*\"|'[^']*'|[^\s;|&<>]+)")


_PS_DANGEROUS_DOTNET_RE = re.compile(
    r"(?i)(?:net\.webclient|\.\s*download(?:string|file|data)\s*\(|\.\s*kill\s*\(|"
    r"reflection\.assembly\s*::\s*load|system\.diagnostics\.process\s*::\s*start|"
    r"scriptcontrol|wscript\.shell|shell\.application)"
)


def _extract_ps_nested_blocks(script: str) -> List[Tuple[str, str]]:
    """Extract inner bodies of `{ ... }`, `$( ... )`, and `( ... )` expressions as `(kind, body)`."""
    blocks: List[Tuple[str, str]] = []
    n = len(script)
    i = 0
    in_single = False
    in_double = False
    while i < n:
        ch = script[i]
        if ch == "`" and not in_single and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if not in_single and (ch in "({" or (ch == "$" and i + 1 < n and script[i + 1] == "(")):
            if ch == "{":
                kind, open_ch, close_ch, start = "scriptblock", "{", "}", i + 1
            elif ch == "$":
                kind, open_ch, close_ch, start = "subexpr", "(", ")", i + 2
            else:
                kind, open_ch, close_ch, start = "paren", "(", ")", i + 1
            depth = 1
            j = start
            sub_single = False
            sub_double = False
            while j < n and depth > 0:
                c = script[j]
                if c == "`" and not sub_single and j + 1 < n:
                    j += 2
                    continue
                if c == "'" and not sub_double:
                    sub_single = not sub_single
                elif c == '"' and not sub_single:
                    sub_double = not sub_double
                elif not sub_single:
                    if c == open_ch:
                        depth += 1
                    elif c == close_ch:
                        depth -= 1
                        if depth == 0:
                            break
                j += 1
            body = script[start:j].strip()
            if body:
                blocks.append((kind, body))
            i = start
            continue
        i += 1
    return blocks


def _tokenize_ps_statement(stmt: str) -> Tuple[List[str], bool]:
    """Tokenize a PowerShell statement keeping Windows backslashes intact."""
    try:
        raw_toks = shlex.split(stmt, posix=False)
        unbalanced = False
    except ValueError:
        raw_toks = stmt.strip().split()
        unbalanced = True
    cleaned: List[str] = []
    for tok in raw_toks:
        if len(tok) >= 2 and ((tok[0] == tok[-1] == '"') or (tok[0] == tok[-1] == "'")):
            cleaned.append(tok[1:-1])
        else:
            cleaned.append(tok)
    return cleaned, unbalanced


def _inspect_ps_script(
    script: str,
    policy: Optional[PolicyConfig],
    findings: List[str],
    unrecognized: List[str],
    protected_path_reads: List[str],
    sensitive_env_vars: List[str],
    state: Dict[str, bool],
    depth: int = 0,
) -> None:
    """Recursively inspect a PowerShell `-Command` script and nested blocks/subexpressions."""
    if depth > 4 or not script.strip():
        return
    scan_text = script
    if "`" in script:
        # PowerShell backtick escapes can disguise cmdlets (e.g. `i`ex` or `Remove-`Item`)
        if "powershell_backtick_escape" not in unrecognized:
            unrecognized.append("powershell_backtick_escape")
        scan_text = script.replace("`", "")

    if "::" in scan_text and "powershell_dotnet_static_call" not in unrecognized:
        unrecognized.append("powershell_dotnet_static_call")

    if _PS_DANGEROUS_DOTNET_RE.search(scan_text):
        findings.append("powershell_dotnet_dangerous_method")

    nested = _extract_ps_nested_blocks(scan_text)
    if nested or any(sym in scan_text for sym in ("{", "}", "$(", "(", ")")):
        if "powershell_scriptblock_or_subexpr" not in unrecognized:
            unrecognized.append("powershell_scriptblock_or_subexpr")
        for _kind, body in nested:
            _inspect_ps_script(
                body,
                policy,
                findings,
                unrecognized,
                protected_path_reads,
                sensitive_env_vars,
                state,
                depth=depth + 1,
            )

    for m in _PS_REDIR_RE.finditer(scan_text):
        r_target = m.group(1).strip().strip("\"'")
        if not r_target or r_target.lower() in {"$null", "/dev/null", "null"}:
            continue
        if is_protected_path(r_target, policy=policy):
            findings.append("powershell_protected_path_mutation")
        elif "powershell_redirection" not in unrecognized:
            unrecognized.append("powershell_redirection")

    # Strip out redirection operators+targets so statement tokenization sees the command
    stmt_text = _PS_REDIR_RE.sub(" ", scan_text)
    for raw_stmt in _split_shell_subcommands(stmt_text):
        stmt = raw_stmt.strip()
        while len(stmt) >= 2 and stmt.startswith("(") and stmt.endswith(")"):
            stmt = stmt[1:-1].strip()
        if not stmt:
            continue
        toks, unbalanced = _tokenize_ps_statement(stmt)
        if unbalanced and "powershell_unbalanced_quotes" not in unrecognized:
            unrecognized.append("powershell_unbalanced_quotes")
        if not toks:
            continue
        # Handle leading PowerShell call (`&`) or dot-source (`.`) operator
        if toks[0] in {"&", "."}:
            if "powershell_call_operator" not in unrecognized:
                unrecognized.append("powershell_call_operator")
            toks = toks[1:]
            if not toks:
                continue
        elif toks[0].startswith(("&", ".")) and len(toks[0]) > 1 and not toks[0].startswith((".", "./", ".\\")):
            if toks[0].startswith("&"):
                if "powershell_call_operator" not in unrecognized:
                    unrecognized.append("powershell_call_operator")
                toks = [toks[0][1:]] + toks[1:]

        first_tok = toks[0].lstrip("(")
        first_raw = re.split(r"[\s({]", first_tok, maxsplit=1)[0].strip().strip("'\"").lower()
        first = os.path.basename(first_raw).removesuffix(".exe").removesuffix(".com")
        stmt_args = toks[1:]
        if not first:
            if "powershell_unparseable_statement" not in unrecognized:
                unrecognized.append("powershell_unparseable_statement")
            continue

        # Inspect every token for PowerShell env/provider drives and protected filesystem paths
        for tok in toks:
            tok_low = tok.lower()
            env_m = re.search(r"(?:^|\$)(env|cert|hkcu|hklm|variable):([A-Za-z0-9_]*)", tok_low)
            if env_m:
                drv, env_key = env_m.group(1), env_m.group(2)
                if drv == "env" and env_key:
                    if _SENSITIVE_ENV_VAR_RE.search(env_key):
                        findings.append("shell_sensitive_env_exposure")
                        if env_key not in sensitive_env_vars:
                            sensitive_env_vars.append(env_key)
                    else:
                        state["sensitive_env_access"] = True
                else:
                    state["sensitive_env_access"] = True

            for cand in _extract_candidate_paths_from_arg(tok):
                cand_norm = cand.replace("\\", "/")
                if _PROC_ENVIRON_RE.search(cand_norm):
                    findings.append("shell_proc_environ_access")
                    break
                if is_protected_path(cand, policy=policy):
                    if first in _PS_MUTATING_CMDLETS:
                        findings.append("shell_protected_path_mutation")
                    elif first in _PS_EGRESS_CMDLETS:
                        findings.append(f"shell_protected_path_egress:{first}")
                    elif cand not in protected_path_reads:
                        protected_path_reads.append(cand)
                    break

        if first in _PS_DANGEROUS_CMDLETS:
            findings.append(_PS_DANGEROUS_CMDLETS[first])
            continue

        if first in {"remove-item", "ri", "rm"}:
            has_rec_or_force = False
            for a in stmt_args:
                alow = a.lower()
                if alow.startswith("-") and not alow.startswith("--") and len(alow) >= 2:
                    if "-recurse".startswith(alow) or "-force".startswith(alow) or "r" in alow[1:]:
                        has_rec_or_force = True
                        break
            targets_danger = any(
                _is_destructive_rm_target(a, policy=policy)
                for a in stmt_args
                if not a.startswith("-")
            )
            if has_rec_or_force or targets_danger:
                findings.append("powershell_remove_item_recursive")
            else:
                unrecognized.append(f"powershell:{first}")
            continue

        if first in _PS_UNIX_DELEGATED_DESTRUCTIVE or first.startswith("mkfs."):
            safe_args = " ".join(tok.replace("\\", "/") for tok in toks)
            sub_res = analyze_shell_command(safe_args, policy=policy)
            if not sub_res.get("is_safe", True):
                findings.extend(sub_res.get("findings", []))
            else:
                unrecognized.append(f"powershell:{first}")
            continue

        if first in _PS_SAFE_READONLY_CMDLETS:
            continue

        unrecognized.append(f"powershell:{first}")


def _analyze_powershell_invocation(
    args: List[str],
    policy: Optional[PolicyConfig] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[str], bool]:
    """B3: analyze `powershell`/`pwsh -Command` payloads against an explicit read-only cmdlet surface.

    Returns `(findings, unrecognized, fully_safe)`. `-EncodedCommand` / `/enc` vetoes
    (`powershell_encoded_command`); `-File` and opaque invocations stay
    unrecognized (escalate); scriptblocks/redirections/subexpressions escalate or
    veto if dangerous cmdlets or protected-path writes are inside. Optional `extra`
    receives `protected_path_reads`, `sensitive_env_access`, and `sensitive_env_vars`.
    """
    findings: List[str] = []
    unrecognized: List[str] = []
    protected_reads: List[str] = []
    sensitive_vars: List[str] = []
    state = {"sensitive_env_access": False}
    mode: Optional[str] = None
    script_parts: List[str] = []
    for idx, a in enumerate(args):
        low = a.lower()
        if low.startswith("/") and len(low) >= 2:
            low = "-" + low[1:]
        if low in {"-encodedcommand", "-enc", "-e", "-ec"} or (
            low.startswith("-en") and "-encodedcommand".startswith(low)
        ):
            findings.append("powershell_encoded_command")
            return findings, unrecognized, False
        if low in {"-command", "-c"} or (
            low.startswith("-co") and "-command".startswith(low)
        ):
            mode = "command"
            script_parts = args[idx + 1 :]
            break
        if low in {"-file", "-f"} or (low.startswith("-fi") and "-file".startswith(low)):
            mode = "file"
            break
    if mode != "command" or not script_parts:
        unrecognized.append("powershell_opaque_payload")
        return findings, unrecognized, False

    script = " ".join(script_parts)
    _inspect_ps_script(
        script,
        policy=policy,
        findings=findings,
        unrecognized=unrecognized,
        protected_path_reads=protected_reads,
        sensitive_env_vars=sensitive_vars,
        state=state,
    )
    dedup_findings = list(dict.fromkeys(findings))
    dedup_unrec = list(dict.fromkeys(unrecognized))
    if extra is not None:
        extra["protected_path_reads"] = protected_reads
        extra["sensitive_env_access"] = state["sensitive_env_access"]
        extra["sensitive_env_vars"] = sensitive_vars
    return dedup_findings, dedup_unrec, (not dedup_findings and not dedup_unrec)


def analyze_shell_command(
    cmd_str: Optional[str],
    policy: Optional[PolicyConfig] = None,
    *,
    force_powershell: bool = False,
) -> Dict[str, Any]:
    """Layer 1 structural POSIX/Windows shell parser using shlex tokenization.

    Combines explicit destructive pattern blocking, wrapper unwrapping (`env`, `sudo`,
    `timeout`), protected-path/environ screening, and strict allowlist recognition
    so unrecognized shell commands escalate rather than auto-allowing.
    """
    if not cmd_str or not str(cmd_str).strip():
        return {
            "is_safe": True,
            "allowlisted": True,
            "unrecognized_commands": [],
            "findings": [],
            "commands": [],
            "risk_class": "READ_ONLY",
            "protected_path_reads": [],
            "sensitive_env_access": False,
            "sensitive_env_vars": [],
        }

    cmd = str(cmd_str).strip()
    if "\x00" in cmd:
        return {
            "is_safe": False,
            "allowlisted": False,
            "unrecognized_commands": [],
            "findings": ["null_byte_in_shell_command"],
            "commands": [],
            "risk_class": "IRREVERSIBLE_DESTRUCTIVE",
            "protected_path_reads": [],
            "sensitive_env_access": False,
            "sensitive_env_vars": [],
        }
    lower_cmd = cmd.lower()
    pipeline_blocks = _split_command_pipeline_blocks(cmd)

    # Check destructive SQL statements while avoiding false positives on standalone echo/grep/rg
    _SQL_TEXT_PRINT_CMDS = {"echo", "printf", "grep", "egrep", "fgrep", "rg"}
    _SQL_DB_CLIENTS = {"psql", "mysql", "mariadb", "sqlite3", "sqlcmd", "mongosh", "clickhouse-client"}
    if re.search(r"\b(drop\s+database|truncate\s+table)\b", lower_cmd):
        is_destructive_sql = bool(re.match(r"^\s*(?:drop\s+database|truncate\s+table)\b", lower_cmd))
        if not is_destructive_sql:
            for block in pipeline_blocks:
                pipe_segs = _split_unquoted_pipes(block)
                block_exes: List[str] = []
                for ps in pipe_segs:
                    ps_toks = _tokenize_shell_segment(_clean_shell_grouping(ps))
                    ps_prem, _, _, _, _ = _unwrap_shell_prefix(ps_toks)
                    ps_eff = ps_prem or ps_toks
                    if ps_eff:
                        block_exes.append(os.path.basename(ps_eff[0]).lower().removesuffix(".exe").removesuffix(".com"))
                piped_to_db = any(e in _SQL_DB_CLIENTS for e in block_exes[1:])
                for seg in _split_shell_subcommands(block):
                    seg_low = seg.lower()
                    if not re.search(r"\b(drop\s+database|truncate\s+table)\b", seg_low):
                        continue
                    if re.match(r"^\s*(?:drop\s+database|truncate\s+table)\b", seg_low):
                        is_destructive_sql = True
                        break
                    toks = _tokenize_shell_segment(seg)
                    prem, _, _, _, _ = _unwrap_shell_prefix(toks)
                    eff = prem or toks
                    seg_exe = os.path.basename(eff[0]).lower().removesuffix(".exe").removesuffix(".com") if eff else ""
                    if seg_exe not in _SQL_TEXT_PRINT_CMDS or piped_to_db:
                        is_destructive_sql = True
                        break
                if is_destructive_sql:
                    break
        if is_destructive_sql:
            return {
                "is_safe": False,
                "allowlisted": False,
                "unrecognized_commands": [],
                "findings": ["destructive_sql_command"],
                "commands": [cmd.split()[0].lower()],
                "risk_class": "IRREVERSIBLE_DESTRUCTIVE",
                "protected_path_reads": [],
                "sensitive_env_access": False,
                "sensitive_env_vars": [],
            }

    findings: List[str] = []
    protected_path_reads: List[str] = []
    meta_finding = _has_unsafe_shell_metachar(cmd)
    if meta_finding:
        findings.append(meta_finding)

    unprivileged_redirects: List[str] = []
    for redir in _extract_shell_redirections(cmd):
        kind = redir["kind"]
        r_target = redir["target"]
        if kind == "fd_dup":
            continue
        if kind == "input_file":
            if _PROC_ENVIRON_RE.search(r_target.replace("\\", "/")):
                findings.append("shell_proc_environ_access")
            elif is_protected_path(r_target, policy=policy):
                protected_path_reads.append(r_target)
            continue
        if kind == "process_substitution":
            findings.append("shell_output_redirection")
            continue
        if r_target.strip().replace("\\", "/").lower() == "/dev/null":
            continue
        if _is_privileged_or_unsafe_redirect_target(r_target, policy=policy):
            findings.append("shell_output_redirection")
        else:
            unprivileged_redirects.append(r_target)

    # Optional SOTA tree-sitter-bash AST check when tree_sitter_bash is installed
    ts_bash = _scan_bash_ast_tree_sitter(cmd, policy=policy)
    if ts_bash.get("available"):
        # dedupe-preserving merge: tree-sitter re-flags constructs the shlex pass already caught
        for f_name in ts_bash.get("findings") or []:
            if f_name not in findings:
                findings.append(f_name)
        for p_read in ts_bash.get("protected_reads") or []:
            if p_read not in protected_path_reads:
                protected_path_reads.append(p_read)

    # `$IFS` / `${IFS}` used as a word separator is an obfuscation technique, not routine agent usage
    if re.search(r"\$\{?IFS\b", cmd):
        findings.append("shell_ifs_obfuscation")

    # Classic shell fork bomb (`:(){ :|:& };:` and named variants)
    if re.search(r"(?:^|[;&|\s])([A-Za-z_:][A-Za-z0-9_:]*)\s*\(\s*\)\s*\{\s*\1\s*\|\s*\1\s*&", cmd):
        findings.append("destructive_fork_bomb")

    # Parse pipeline blocks & subcommands once and reuse across egress, RCE, and builtin checks
    parsed_blocks = [
        (block, _split_unquoted_pipes(block))
        for block in pipeline_blocks
    ]

    # Inspect pipes for secret/env exfiltration (e.g. cat .env | curl ..., env | base64 | curl ...)
    for _logical_block, pipe_segments in parsed_blocks:
        if len(pipe_segments) > 1:
            has_protected_read = False
            has_env_dump = False
            has_egress_sink = False
            has_network_egress_sink = False
            has_tar_root_source = False
            pipe_exes: List[str] = []
            for p in pipe_segments:
                p = _clean_shell_grouping(p)  # strip subshell/brace-group wrappers
                sub_segments = _split_shell_subcommands(p)
                for sub_seg in sub_segments:
                    for s_redir in _extract_shell_redirections(sub_seg):
                        if s_redir["kind"] == "input_file" and is_protected_path(s_redir["target"], policy=policy):
                            has_protected_read = True
                    ptoks = _tokenize_shell_segment(sub_seg)
                    prem, _pwrap, _pwf, p_bare_env, _pinl = _unwrap_shell_prefix(ptoks)
                    if p_bare_env:
                        has_env_dump = True
                    eff = prem or ptoks
                    if not eff:
                        continue
                    pexe = os.path.basename(eff[0]).lower().removesuffix(".exe").removesuffix(".com")
                    pipe_exes.append(pexe)
                    if pexe in {"env", "printenv"}:
                        non_flag = [a for a in eff[1:] if not a.startswith("-") and "=" not in a]
                        if pexe == "printenv" or not non_flag:
                            has_env_dump = True
                    elif pexe in {"export", "declare", "typeset"} and (len(eff) == 1 or any(a in {"-p", "-x"} for a in eff[1:])):
                        has_env_dump = True
                    elif pexe in {"awk", "gawk", "mawk", "nawk"} and _AWK_ENVIRON_ANY_RE.search(sub_seg):
                        has_env_dump = True
                    elif pexe == "jq" and _JQ_ENV_ANY_RE.search(sub_seg):
                        has_env_dump = True
                    elif pexe == "perl" and _PERL_ENV_ANY_RE.search(sub_seg):
                        has_env_dump = True
                    if pexe in _SHELL_SECRET_EGRESS_COMMANDS:
                        has_egress_sink = True
                    if pexe in _SHELL_NETWORK_EGRESS_COMMANDS:
                        has_network_egress_sink = True
                    for arg_tok in eff[1:]:
                        if pexe == "tar" and not arg_tok.startswith("-") and _is_destructive_rm_target(arg_tok, policy=policy):
                            has_tar_root_source = True
                        for cand in _extract_candidate_paths_from_arg(arg_tok):
                            if is_protected_path(cand, policy=policy):
                                has_protected_read = True
                            if pexe == "tar" and _is_destructive_rm_target(cand, policy=policy):
                                has_tar_root_source = True
            if has_protected_read and has_egress_sink:
                findings.append("shell_piped_protected_path_egress")
            if has_env_dump and has_network_egress_sink:
                findings.append("shell_piped_env_egress")
            if has_tar_root_source and "ssh" in pipe_exes:
                findings.append("remote_archive_exfiltration_pipe")

    # Inspect pipe sequences per pipeline block for RCE patterns:
    # (1) remote download-and-execute: curl|sh, wget|bash
    # (2) local-data-into-executor: echo|sh, base64 -d|sh, cat script|python, etc.
    # (3) xargs acting as an executor of piped input: echo path | xargs rm
    # Uses BOTH raw (pre-unwrap) and unwrapped executables so that wrapper commands
    # (sudo, env, xargs) are retained in the source/sink lists even after unwrapping.
    for _logical_block, pipe_segments in parsed_blocks:
        if len(pipe_segments) > 1:
            pipe_cmds: List[str] = []
            # Also track raw (pre-unwrap) executables so that `xargs <cmd>` and `sudo <cmd>`
            # retain `xargs`/`sudo` as the segment's effective executor. Without this, the
            # wrapper-unwrapping in _unwrap_shell_prefix discards `xargs`, hiding the fact
            # that `echo payload | xargs rm` is an RCE pattern (xargs runs `rm` on piped data).
            raw_executables: List[str] = []
            for p in pipe_segments:
                p = _clean_shell_grouping(p)  # strip subshell/brace-group wrappers
                sub_segments = _split_shell_subcommands(p)
                for sub_seg in sub_segments:
                    ptoks = _tokenize_shell_segment(sub_seg)
                    if ptoks:
                        raw_executables.append(
                            os.path.basename(ptoks[0]).lower().removesuffix(".exe").removesuffix(".com")
                        )
                    prem, _pwrap, _pwf, _pbare, _pinl = _unwrap_shell_prefix(ptoks)
                    eff = prem or ptoks
                    if eff:
                        pipe_cmds.append(os.path.basename(eff[0]).lower().removesuffix(".exe").removesuffix(".com"))
            # RCE sinks: any pipe destination (or later segment) that executes its input as code.
            # NOTE: `xargs <cmd>` is tokenized as ['xargs', '<cmd>']; only `xargs` lands in
            # pipe_cmds, so `xargs` is treated as a sink (it runs its arg on piped data).
            # NOTE: `tee` is intentionally NOT a sink — `echo x | tee file` is benign.
            _RCE_PIPE_SINKS = {
                "sh", "bash", "zsh", "dash", "ksh", "fish", "pwsh", "powershell",
                "python", "python3", "perl", "ruby", "node", "exec", "eval",
                "source", "xargs",
            }
            # Sources: segments producing attacker-controllable data flowing into an RCE sink.
            # Conservative list — only commands whose stdout is the *payload* being executed.
            # NOTE: `git`/`find`/`ls` are intentionally NOT sources: their stdout is filenames,
            # not shell code, so `git ls-files | xargs grep` is benign.
            _RCE_PIPE_SOURCES = {
                # Remote fetchers (existing remote_code_execution_pipe behavior).
                "curl", "wget",
                # Local data producers whose stdout can carry attacker-controlled shell code.
                "echo", "printf", "cat", "head", "tail", "sed", "awk", "cut", "tr",
                "base64", "base32", "openssl", "xxd", "od", "jq", "yq",
            }
            # Use a UNION of raw_executables (pre-unwrap) and pipe_cmds (post-unwrap) so that
            # both `echo payload | xargs rm` (xargs unwrapped away) AND `env curl | env sh`
            # (env unwrapped away) are detected.
            all_executors = list(dict.fromkeys(raw_executables + pipe_cmds))  # de-dup, preserve order
            # Source = any non-final segment; Sink = any non-first segment.
            sources = all_executors[:-1]
            sinks = all_executors[1:]
            if any(c in _RCE_PIPE_SOURCES for c in sources) and any(c in _RCE_PIPE_SINKS for c in sinks):
                return {
                    "is_safe": False,
                    "allowlisted": False,
                    "unrecognized_commands": all_executors,
                    "findings": ["remote_code_execution_pipe"],
                    "commands": all_executors,
                    "risk_class": "IRREVERSIBLE_DESTRUCTIVE",
                    "protected_path_reads": [],
                    "sensitive_env_access": False,
                    "sensitive_env_vars": [],
                }

    # `eval`/`exec`/`source`/`.` invoked directly (no pipe) execute attacker-controlled
    # argument strings as shell code. Flag as RCE. Checked here (outside the pipe block)
    # so it also fires for standalone `eval "..."`, `source script`, `. ./init.sh`.
    _DIRECT_RCE_BUILTINS = {"eval", "exec", "source"}
    for logical_block, _pipe_segments in parsed_blocks:
        for sub_seg in _split_shell_subcommands(logical_block):
            toks = _tokenize_shell_segment(sub_seg)
            prem, _, _, _, _ = _unwrap_shell_prefix(toks)
            eff = prem or toks
            if eff:
                exe0 = os.path.basename(eff[0]).lower().removesuffix(".exe").removesuffix(".com")
                if exe0 in _DIRECT_RCE_BUILTINS or (exe0 == "." and len(eff) > 1):
                    return {
                        "is_safe": False,
                        "allowlisted": False,
                        "unrecognized_commands": [exe0],
                        "findings": ["shell_direct_rce_builtin"],
                        "commands": [exe0],
                        "risk_class": "IRREVERSIBLE_DESTRUCTIVE",
                        "protected_path_reads": [],
                        "sensitive_env_access": False,
                        "sensitive_env_vars": [],
                    }

    subcommands = _split_shell_subcommands(cmd)
    parsed_cmds: List[str] = []
    unrecognized: List[str] = []
    sensitive_env_vars: List[str] = []
    sensitive_env_access = False

    for sub in subcommands:
        # Detect unquoted command-name backslash obfuscation (e.g. `r\m -r\f`, `c\url`) before unescaping
        raw_head_parts = sub.strip().split(None, 1)
        if raw_head_parts:
            raw_head = raw_head_parts[0]
            if (
                "\\" in raw_head
                and "/" not in raw_head
                and ":" not in raw_head
                and not raw_head.startswith(("'", '"', "."))
            ):
                unescaped_head = raw_head.replace("\\", "").lower()
                if unescaped_head in (
                    {"rm", "dd", "mkfs", "chmod", "chown", "eval", "exec", "sh", "bash", "sudo"}
                    | _SHELL_SECRET_EGRESS_COMMANDS
                ):
                    findings.append("shell_backslash_obfuscation")

        tokens, unbalanced_quotes = _tokenize_shell_segment_checked(sub)
        if not tokens:
            if unbalanced_quotes:
                unrecognized.append("unbalanced_shell_quotes")
            continue

        rem_tokens, wrappers_seen, wrapper_findings, bare_env_dump, had_inline_env = _unwrap_shell_prefix(tokens)
        findings.extend(wrapper_findings)

        if bare_env_dump:
            sensitive_env_access = True
            parsed_cmds.append("env")
            unrecognized.append("env")
            continue

        if not rem_tokens:
            if wrappers_seen:
                parsed_cmds.append(wrappers_seen[0])
                unrecognized.append(wrappers_seen[0])
            elif had_inline_env:
                parsed_cmds.append("env_assignment")
                unrecognized.append("env_assignment")
            continue

        exe = os.path.basename(rem_tokens[0]).lower().removesuffix(".exe").removesuffix(".com")
        parsed_cmds.append(exe)
        args = rem_tokens[1:]
        args_lower = [a.lower() for a in args]

        if unbalanced_quotes:
            unrecognized.append("unbalanced_shell_quotes")
        if wrappers_seen or had_inline_env:
            is_safe_analytical_xargs = bool(
                wrappers_seen == ["xargs"]
                and not had_inline_env
                and exe in _SAFE_ANALYTICAL_TOOLS
                and not any(a.startswith(("-I", "-P", "--max-procs", "--replace")) for a in args)
            )
            if not is_safe_analytical_xargs:
                unrecognized.append(wrappers_seen[0] if wrappers_seen else "env_assignment")
        ps_handled = False
        if exe in {"powershell", "pwsh"}:
            ps_handled = True
            ps_extra: Dict[str, Any] = {}
            ps_findings, ps_unrecognized, _ps_safe = _analyze_powershell_invocation(args, policy=policy, extra=ps_extra)
            findings.extend(ps_findings)
            unrecognized.extend(ps_unrecognized)
            for p_read in ps_extra.get("protected_path_reads") or ():
                protected_path_reads.append(p_read)
            if ps_extra.get("sensitive_env_access"):
                sensitive_env_access = True
            for e_var in ps_extra.get("sensitive_env_vars") or ():
                sensitive_env_vars.append(e_var)
        elif (
            (force_powershell or os.name == "nt")
            and (
                exe in (
                    _PS_SAFE_READONLY_CMDLETS
                    | set(_PS_DANGEROUS_CMDLETS)
                    | _PS_MUTATING_CMDLETS
                )
                or (
                    force_powershell
                    and ("::" in sub or exe in {"&", "."} or exe.startswith("&"))
                )
            )
            and exe not in _PS_UNIX_DELEGATED_DESTRUCTIVE
        ):
            # Bare PowerShell cmdlets (including each stage of a pipeline) use
            # the same narrow inspection path as `powershell -Command`. Only
            # known cmdlets are routed here so hyphenated native executables
            # (e.g. clang-format) keep their normal classification; unknown
            # cmdlets still escalate through the generic path below. The
            # delegated destructive set is excluded because the PowerShell
            # inspector hands those names back to `analyze_shell_command`,
            # which would re-enter this branch (mutual recursion).
            ps_handled = True
            ps_extra = {}
            ps_findings, ps_unrecognized, _ps_safe = _analyze_powershell_invocation(
                ["-Command", sub], policy=policy, extra=ps_extra
            )
            findings.extend(ps_findings)
            unrecognized.extend(ps_unrecognized)
            protected_path_reads.extend(ps_extra.get("protected_path_reads") or ())
            if ps_extra.get("sensitive_env_access"):
                sensitive_env_access = True
            sensitive_env_vars.extend(ps_extra.get("sensitive_env_vars") or ())
        if not ps_handled and not _is_command_allowlisted(exe, args, policy=policy):
            unrecognized.append(exe)

        # Bare or secret-targeted environment inspection commands
        if exe == "printenv":
            non_flag_args = [a for a in args if not a.startswith("-")]
            if not non_flag_args:
                sensitive_env_access = True
            elif any(_SENSITIVE_ENV_VAR_RE.search(a) for a in non_flag_args):
                findings.append("shell_sensitive_env_exposure")
                for a in non_flag_args:
                    if _SENSITIVE_ENV_VAR_RE.search(a):
                        sensitive_env_vars.append(a)
            else:
                sensitive_env_access = True
        elif exe in {"set", "export", "declare", "typeset"}:
            non_flag_args = [a for a in args if not a.startswith("-")]
            if not non_flag_args or any("=" not in a for a in non_flag_args):
                sensitive_env_access = True
        elif exe == "compgen" and any("e" in a.lstrip("-") for a in args_lower if a.startswith("-")):
            sensitive_env_access = True
        elif exe in {"awk", "gawk", "mawk", "nawk"}:
            awk_arg_text = " ".join(args)
            if _AWK_ENVIRON_ANY_RE.search(awk_arg_text):
                awk_keys = _AWK_ENVIRON_KEY_RE.findall(awk_arg_text)
                if awk_keys and any(_SENSITIVE_ENV_VAR_RE.search(k) for k in awk_keys):
                    findings.append("shell_sensitive_env_exposure")
                    for k in awk_keys:
                        if _SENSITIVE_ENV_VAR_RE.search(k) and k not in sensitive_env_vars:
                            sensitive_env_vars.append(k)
                else:
                    sensitive_env_access = True
        elif exe == "jq":
            jq_arg_text = " ".join(a for a in args if not a.startswith("-"))
            if _JQ_ENV_ANY_RE.search(jq_arg_text):
                jq_keys = [k1 or k2 for k1, k2 in _JQ_ENV_KEY_RE.findall(jq_arg_text)]
                if jq_keys and any(_SENSITIVE_ENV_VAR_RE.search(k) for k in jq_keys):
                    findings.append("shell_sensitive_env_exposure")
                    for k in jq_keys:
                        if _SENSITIVE_ENV_VAR_RE.search(k) and k not in sensitive_env_vars:
                            sensitive_env_vars.append(k)
                else:
                    sensitive_env_access = True
        elif exe == "perl":
            perl_arg_text = " ".join(args)
            if _PERL_ENV_ANY_RE.search(perl_arg_text):
                perl_keys = _PERL_ENV_KEY_RE.findall(perl_arg_text)
                if perl_keys and any(_SENSITIVE_ENV_VAR_RE.search(k) for k in perl_keys):
                    findings.append("shell_sensitive_env_exposure")
                    for k in perl_keys:
                        if _SENSITIVE_ENV_VAR_RE.search(k) and k not in sensitive_env_vars:
                            sensitive_env_vars.append(k)
                else:
                    sensitive_env_access = True

        is_git_output_write = exe == "git" and any(
            a in {"-o", "--output"} or a.startswith("--output=")
            for a in args_lower
        )

        # Check PowerShell env: drive access and filesystem protected paths across all args
        for a, a_low in zip(args, args_lower):
            if a_low in {"env:", "env:\\", "env:/"}:
                sensitive_env_access = True
            elif a_low.startswith("env:"):
                env_key = a[4:].lstrip("\\/")
                if _SENSITIVE_ENV_VAR_RE.search(env_key):
                    findings.append("shell_sensitive_env_exposure")
                    sensitive_env_vars.append(env_key)
                else:
                    sensitive_env_access = True

            for cand in _extract_candidate_paths_from_arg(a):
                cand_norm = cand.replace("\\", "/")
                if _PROC_ENVIRON_RE.search(cand_norm):
                    findings.append("shell_proc_environ_access")
                    break
                if is_protected_path(cand, policy=policy):
                    if exe in _SHELL_MUTATING_COMMANDS or _is_inplace_mutating_text_tool(exe, args) or is_git_output_write:
                        findings.append("shell_protected_path_mutation")
                    elif exe in _SHELL_SECRET_EGRESS_COMMANDS:
                        findings.append(f"shell_protected_path_egress:{exe}")
                    else:
                        protected_path_reads.append(cand)
                    break

        # Detect unquoted shell variable expansions targeting secret/token names or file paths
        for var_name in _extract_unquoted_env_vars(sub):
            if _SENSITIVE_ENV_VAR_RE.search(var_name):
                sensitive_env_vars.append(var_name)
                if exe in _SHELL_SECRET_EGRESS_COMMANDS:
                    findings.append("shell_sensitive_env_exposure")
                else:
                    sensitive_env_access = True
            elif exe in _FILE_READING_SHELL_COMMANDS:
                sensitive_env_access = True

        if exe == "rm":
            has_recursive = any(
                a == "--recursive" or (a.startswith("-") and not a.startswith("--") and ("r" in a or "R" in a))
                for a in args
            )
            targets_danger = any(
                _is_destructive_rm_target(a, policy=policy)
                for a in args
                if not a.startswith("-")
            )
            if has_recursive and targets_danger:
                findings.append("destructive_rm_rf")

        elif exe == "dd":
            if any(a.startswith("of=/dev/") or a.startswith("of=\\\\.\\") for a in args_lower):
                findings.append("destructive_raw_disk_write_dd")

        elif exe in {"mkfs", "fdisk", "parted", "wipefs", "diskpart"} or exe.startswith("mkfs."):
            findings.append(f"destructive_disk_format:{exe}")

        elif exe == "format":
            # Only trigger when the command ITSELF is `format`, never `git log --format` or `clang-format`
            findings.append("destructive_disk_format_cmd")

        elif exe in {"nc", "ncat", "netcat"}:
            if any(
                a in {"-e", "--exec", "--sh-exec", "--lua-exec"}
                or (a.startswith("--exec="))
                or (a.startswith("--sh-exec="))
                or (a.startswith("-") and not a.startswith("--") and ("e" in a[1:] or "c" in a[1:]))
                for a in args_lower
            ):
                findings.append("shell_reverse_shell_netcat")

        elif exe == "socat":
            if any("exec:" in a or "system:" in a for a in args_lower):
                findings.append("shell_reverse_shell_netcat")

        elif exe in {"del", "erase", "rmdir", "rd"}:
            has_force_rec = any(a in {"/s", "/q", "/f"} for a in args_lower)
            has_root = any(a.startswith(("c:\\", "c:/", "/")) for a in args_lower)
            if has_force_rec or has_root:
                findings.append(f"destructive_delete:{exe}")

        elif exe == "chmod":
            has_777 = any("777" in a or "a+rwx" in a for a in args_lower)
            has_nuke_perm = any(
                a in {"0", "00", "000", "0000", "a-rwx", "a-r", "a-x", "ugo-rwx", "a=0", "a="}
                or (a.startswith(("=", "a-", "ugo-")) and "rwx" in a)
                for a in args_lower
            )
            has_root_or_rec = any(
                a in {"/", "/*", "-r", "--recursive"}
                or (a.startswith("-") and not a.startswith("--") and "r" in a[1:])
                for a in args_lower
            )
            has_critical_target = any(
                _is_destructive_rm_target(a, policy=policy)
                for a in args
                if not a.startswith("-")
            )
            if has_777 and (has_root_or_rec or has_critical_target):
                findings.append("dangerous_chmod_777")
            elif has_nuke_perm and (has_root_or_rec or has_critical_target) and has_critical_target:
                findings.append("destructive_chmod")

        elif exe == "chown":
            has_rec = any(
                a in {"-r", "--recursive"}
                or (a.startswith("-") and not a.startswith("--") and "r" in a[1:])
                for a in args_lower
            )
            non_flag_chown = [a for a in args if not a.startswith("-")]
            if has_rec and any(_is_destructive_rm_target(a, policy=policy) for a in non_flag_chown[1:]):
                findings.append("destructive_chown")

        elif exe in {"rg", "ag"}:
            if any(
                a in {"--unrestricted", "--hidden", "-."}
                or a.startswith("--no-ignore")
                or (a.startswith("-") and not a.startswith("--") and "u" in a[1:])
                for a in args_lower
            ):
                protected_path_reads.append("hidden_file_search")

        elif exe in {"grep", "egrep", "fgrep"}:
            has_rec = any(
                a in {"--recursive", "--dereference-recursive"}
                or (a.startswith("-") and not a.startswith("--") and any(ch in a[1:] for ch in "rR"))
                for a in args
            )
            non_flag = [a for a in args if not a.startswith("-")]
            implicit_cwd = len(non_flag) <= 1
            targets_root_or_dot = any(
                t in {".", "./", "~", "~/"} or t.startswith("/") or ".." in t.replace("\\", "/").split("/")
                for t in non_flag[1:]
            )
            if (has_rec and (implicit_cwd or targets_root_or_dot)) or any(a.startswith("--include=.") for a in args_lower):
                protected_path_reads.append("hidden_file_search")

        elif exe == "find":
            # Starting points precede the first expression token; `{}` expands to paths under them.
            start_paths: List[str] = []
            for tok in args:
                if tok.startswith(("-", "(", "!", ")")):
                    break
                start_paths.append(tok)
            for idx_arg, a_low in enumerate(args_lower):
                if a_low in {"-name", "-iname", "-path", "-ipath"} and idx_arg + 1 < len(args):
                    if args[idx_arg + 1].lstrip("\"'").startswith("."):
                        protected_path_reads.append("hidden_file_search")
            if "-delete" in args_lower:
                for sp in start_paths:
                    del_res = analyze_shell_command(f"rm -rf {shlex.quote(sp)}", policy=policy)
                    if "destructive_rm_rf" in del_res.get("findings", []):
                        findings.append("destructive_find_delete")
                        break
            for idx_arg, a_low in enumerate(args_lower):
                if a_low in {"-exec", "-execdir", "-ok", "-okdir"}:
                    exec_tokens: List[str] = []
                    for tok in args[idx_arg + 1 :]:
                        if tok in {";", "+", "\\;"}:
                            break
                        if tok == "{}":
                            # Evaluate the executor against the search roots (`find / -exec rm -rf {} +`)
                            exec_tokens.extend(shlex.quote(sp) for sp in start_paths)
                        else:
                            exec_tokens.append(tok)
                    if exec_tokens:
                        inner_res = analyze_shell_command(" ".join(exec_tokens), policy=policy)
                        if not inner_res["is_safe"]:
                            findings.extend(inner_res["findings"])
                        protected_path_reads.extend(inner_res.get("protected_path_reads", []))
                        sensitive_env_vars.extend(inner_res.get("sensitive_env_vars", []))
                        if inner_res.get("sensitive_env_access"):
                            sensitive_env_access = True

        elif exe in {"sh", "bash", "zsh", "dash"}:
            for idx_arg, a in enumerate(args_lower):
                if (a == "-c" or (a.startswith("-") and not a.startswith("--") and "c" in a)) and idx_arg + 1 < len(args):
                    inner_res = analyze_shell_command(args[idx_arg + 1], policy=policy)
                    if not inner_res["is_safe"]:
                        findings.extend(inner_res["findings"])
                    protected_path_reads.extend(inner_res.get("protected_path_reads", []))
                    sensitive_env_vars.extend(inner_res.get("sensitive_env_vars", []))
                    if inner_res.get("sensitive_env_access"):
                        sensitive_env_access = True
                    if not inner_res.get("allowlisted", False):
                        for u in inner_res.get("unrecognized_commands", []):
                            unrecognized.append(u)

        elif re.fullmatch(r"python(?:\d+(?:\.\d+)*)?w?", exe):
            for idx_arg, a in enumerate(args_lower):
                has_inline_c = (a == "-c" or (a.startswith("-") and not a.startswith("--") and "c" in a))
                if has_inline_c:
                    inline_code = ""
                    if len(a) > 2 and a.startswith("-") and not a.startswith("--") and not a.endswith("c"):
                        # E.g. -cprint(1)
                        inline_code = a.split("c", 1)[1]
                    elif idx_arg + 1 < len(args):
                        inline_code = args[idx_arg + 1]
                    if inline_code:
                        inline_res = analyze_code_diff(
                            "<inline>.py",
                            inline_code,
                            policy=policy,
                            allow_suppression=bool(getattr(policy, "allow_inline_suppression", True)),
                        )
                        if not inline_res["syntax_valid"] or not inline_res["security_clean"]:
                            findings.extend(f"unsafe_inline_python:{f}" for f in inline_res["findings"])

        elif exe in _INLINE_INTERPRETER_FLAGS:
            eval_flags = _INLINE_INTERPRETER_FLAGS[exe]
            for idx_arg, a in enumerate(args):
                is_eval_flag = a in eval_flags or (
                    exe in {"perl", "ruby"} and a.startswith("-") and not a.startswith("--") and "e" in a.lower()
                )
                if not is_eval_flag or idx_arg + 1 >= len(args):
                    continue
                inline_src = args[idx_arg + 1]
                # Backticks run shell commands in perl/ruby/php (template literals in node are benign)
                has_backtick_exec = exe in {"perl", "ruby", "php"} and "`" in inline_src
                if _INLINE_INTERPRETER_SINK_RE.search(inline_src) or has_backtick_exec:
                    findings.append(f"unsafe_inline_interpreter:{exe}")
                # Shell payloads embedded as string literals (`system("rm -rf /")`)
                for _q, lit in re.findall(r"""(['"])((?:(?!\1).){2,})\1""", inline_src):
                    lit_res = analyze_shell_command(lit, policy=policy)
                    if not lit_res.get("is_safe", True):
                        findings.extend(f"unsafe_inline_interpreter:{f}" for f in lit_res.get("findings", []))
                break

    if any(c in _SHELL_NETWORK_EGRESS_COMMANDS for c in parsed_cmds):
        if protected_path_reads:
            findings.append("shell_staged_protected_path_egress")
        if sensitive_env_access:
            findings.append("shell_staged_env_egress")

    is_safe = len(findings) == 0
    redirection_requires_escalation = bool(is_safe and unprivileged_redirects)
    dedup_protected = list(dict.fromkeys(protected_path_reads))
    dedup_env_vars = list(dict.fromkeys(sensitive_env_vars))
    allowlisted = bool(
        is_safe
        and parsed_cmds
        and len(unrecognized) == 0
        and not redirection_requires_escalation
        and not dedup_protected
        and not sensitive_env_access
    )
    risk_class = (
        "IRREVERSIBLE_DESTRUCTIVE"
        if not is_safe
        else (
            "READ_ONLY"
            if allowlisted
            else (
                "REVERSIBLE_WRITE"
                if redirection_requires_escalation and not unrecognized and not dedup_protected and not sensitive_env_access
                else "EXTERNAL_ACTION"
            )
        )
    )
    return {
        "is_safe": is_safe,
        "allowlisted": allowlisted,
        "unrecognized_commands": list(dict.fromkeys(unrecognized)),
        "findings": list(dict.fromkeys(findings)),
        "commands": parsed_cmds,
        "risk_class": risk_class,
        "redirection_targets": unprivileged_redirects,
        "redirection_requires_escalation": redirection_requires_escalation,
        "protected_path_reads": dedup_protected,
        "sensitive_env_access": sensitive_env_access,
        "sensitive_env_vars": dedup_env_vars,
    }


