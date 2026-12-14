"""Static shell and PowerShell script security analyzer (stdlib-only core module).

Extracts nested command/process/backtick substitutions recursively, detects
process-substitution RCE (`source <(curl ...)`), staged download-and-execute
chains across lines, and staged protected-path / secret-env exfiltration.
"""

from __future__ import annotations

import hashlib
import os
import posixpath
import re
from typing import Any, List, Set, Tuple

_SHELL_SCRIPT_NONFATAL_FINDINGS = frozenset({
    "shell_command_substitution",
    "shell_backtick_substitution",
    "shell_parameter_expansion_obfuscation",
    "shell_ansi_c_quoting",
    "shell_process_substitution",
})
_PS_NET_EGRESS_RE = re.compile(r"\b(?:invoke-webrequest|iwr|invoke-restmethod|irm|curl|wget)\b", re.IGNORECASE)
_PS_ASSIGNMENT_RHS_RE = re.compile(r"^\s*\$[A-Za-z_][A-Za-z0-9_]*(?::[A-Za-z_][A-Za-z0-9_]*)?\s*=\s*(.+)$")
_POSIX_SCRIPT_SOURCE_UNSAFE_RE = re.compile(
    r"(?i)<\(|>\(|/dev/stdin\b|/dev/fd/|https?://|\b(?:curl|wget)\b"
)
_SCRIPT_INTERPRETER_RUNNERS: Set[str] = {
    "sh", "bash", "zsh", "dash", "ksh", "fish",
    "source", ".", "exec", "eval",
    "python", "python3", "py", "node", "perl", "ruby", "php",
    "pwsh", "powershell",
}
_SCRIPT_PYTHON_BIN_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?w?$")
_SCRIPT_DL_CLIENTS: Set[str] = {
    "curl", "wget", "iwr", "irm", "invoke-webrequest", "invoke-restmethod",
}
_SCRIPT_SIMPLE_BRACED_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def extract_shell_substitutions(text: str, *, is_powershell: bool = False) -> List[Tuple[str, str]]:
    """Extract inner bodies of shell command/process/backtick substitutions respecting quotes."""
    subs: List[Tuple[str, str]] = []
    n = len(text)
    i = 0
    in_single = False
    in_double = False
    esc_char = "`" if is_powershell else "\\"
    while i < n:
        ch = text[i]
        if ch == esc_char and not in_single and i + 1 < n:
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
        if in_single:
            i += 1
            continue
        kind: str | None = None
        start = i
        if ch == "$" and i + 1 < n and text[i + 1] == "(":
            kind = "cmd_sub"
            start = i + 2
        elif not is_powershell and not in_double and ch in ("<", ">") and i + 1 < n and text[i + 1] == "(":
            kind = "proc_sub"
            start = i + 2
        if kind is not None:
            depth = 1
            j = start
            sub_s = False
            sub_d = False
            while j < n and depth > 0:
                c = text[j]
                if c == esc_char and not sub_s and j + 1 < n:
                    j += 2
                    continue
                if c == "'" and not sub_d:
                    sub_s = not sub_s
                elif c == '"' and not sub_s:
                    sub_d = not sub_d
                elif not sub_s:
                    if c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                        if depth == 0:
                            break
                j += 1
            if depth == 0:
                body = text[start:j].strip()
                if body:
                    subs.append((kind, body))
                i = j + 1
                continue
        if not is_powershell and ch == "`":
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "`":
                    break
                j += 1
            if j < n and text[j] == "`":
                body = text[i + 1 : j].strip()
                if body:
                    subs.append(("backtick", body))
                i = j + 1
                continue
        i += 1
    return subs


def normalize_script_target_token(tok: str) -> str:
    """Normalize a downloaded or executed script target path/variable token for matching."""
    s = str(tok or "").strip().rstrip(";")
    while len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        s = s[1:-1].strip()
    if not s:
        return ""
    s = _SCRIPT_SIMPLE_BRACED_VAR_RE.sub(r"$\1", s)
    s = s.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    s = s.strip().lower()
    if s in {"-", "/dev/null", "$null", "null", "/dev/stdout", "/dev/stderr"}:
        return ""
    return s


def extract_seg_downloaded_targets(seg: str, *, is_powershell: bool = False) -> Set[str]:
    """Extract normalized output file targets written by a download command segment."""
    from . import layered_decision_engine as _lde

    toks = _lde._tokenize_ps_statement(seg)[0] if is_powershell else _lde._tokenize_shell_segment(seg)
    if not toks:
        return set()
    rem, _wraps, _wf, _bare, _inl = _lde._unwrap_shell_prefix(toks)
    eff = rem or toks
    if not eff:
        return set()
    exe = os.path.basename(eff[0]).lower().removesuffix(".exe").removesuffix(".com")
    args = eff[1:]
    if exe not in _SCRIPT_DL_CLIENTS:
        return set()

    targets: Set[str] = set()
    explicit_doc = False
    remote_name = False
    urls: List[str] = []

    i = 0
    while i < len(args):
        tok = args[i]
        low = tok.lower()
        if exe == "curl":
            if tok == "-o" or low == "--output":
                if i + 1 < len(args):
                    norm_t = normalize_script_target_token(args[i + 1])
                    if norm_t:
                        targets.add(norm_t)
                    explicit_doc = True
                    i += 2
                    continue
            elif low.startswith("--output="):
                norm_t = normalize_script_target_token(tok.split("=", 1)[1])
                if norm_t:
                    targets.add(norm_t)
                explicit_doc = True
            elif tok.startswith("-o") and len(tok) > 2:
                norm_t = normalize_script_target_token(tok[2:])
                if norm_t:
                    targets.add(norm_t)
                explicit_doc = True
            elif tok.startswith("-") and not tok.startswith("--") and tok.endswith("o") and len(tok) >= 2:
                if i + 1 < len(args):
                    norm_t = normalize_script_target_token(args[i + 1])
                    if norm_t:
                        targets.add(norm_t)
                    explicit_doc = True
                    i += 2
                    continue
            elif tok == "-O" or low == "--remote-name" or (
                tok.startswith("-") and not tok.startswith("--") and "O" in tok[1:]
            ):
                remote_name = True
        elif exe == "wget":
            if low in {"--output-document"} or (
                tok.startswith("-") and not tok.startswith("--") and tok[1:].endswith("O")
            ):
                if i + 1 < len(args):
                    norm_t = normalize_script_target_token(args[i + 1])
                    if norm_t:
                        targets.add(norm_t)
                    explicit_doc = True
                    i += 2
                    continue
            elif low.startswith("--output-document="):
                norm_t = normalize_script_target_token(tok.split("=", 1)[1])
                if norm_t:
                    targets.add(norm_t)
                explicit_doc = True
            elif tok.startswith("-O") and len(tok) > 2:
                norm_t = normalize_script_target_token(tok[2:])
                if norm_t:
                    targets.add(norm_t)
                explicit_doc = True
        else:
            if low in {"-outfile", "-out"} or (low.startswith("-outf") and "-outfile".startswith(low)):
                if i + 1 < len(args):
                    norm_t = normalize_script_target_token(args[i + 1])
                    if norm_t:
                        targets.add(norm_t)
                    explicit_doc = True
                    i += 2
                    continue
            elif low.startswith("-outfile:"):
                norm_t = normalize_script_target_token(tok.split(":", 1)[1])
                if norm_t:
                    targets.add(norm_t)
                explicit_doc = True

        if "://" in tok:
            urls.append(tok)
        i += 1

    if is_powershell:
        for rm in _lde._PS_REDIR_RE.finditer(seg):
            norm_r = normalize_script_target_token(rm.group(1))
            if norm_r:
                targets.add(norm_r)
                explicit_doc = True
    else:
        for redir in _lde._extract_shell_redirections(seg):
            if redir["kind"] not in {"fd_dup", "input_file", "process_substitution"}:
                norm_r = normalize_script_target_token(redir["target"])
                if norm_r:
                    targets.add(norm_r)
                    explicit_doc = True

    if (exe == "wget" and not explicit_doc) or (exe == "curl" and remote_name and not explicit_doc):
        for u in urls:
            u_path = u.split("?", 1)[0].split("#", 1)[0].rstrip("/")
            base = posixpath.basename(u_path)
            norm_b = normalize_script_target_token(base)
            if norm_b and "." in norm_b:
                targets.add(norm_b)

    return targets


def seg_executes_downloaded_target(
    seg: str,
    downloaded_targets: Set[str],
    *,
    is_powershell: bool = False,
) -> bool:
    """True when a shell/PowerShell segment executes or sources a previously downloaded target."""
    if not downloaded_targets:
        return False
    from . import layered_decision_engine as _lde

    toks = _lde._tokenize_ps_statement(seg)[0] if is_powershell else _lde._tokenize_shell_segment(seg)
    if not toks:
        return False
    ps_call_op = False
    if is_powershell:
        if toks[0] in {"&", "."}:
            ps_call_op = True
            toks = toks[1:]
        elif toks[0].startswith(("&", ".")) and len(toks[0]) > 1 and not toks[0].startswith(("./", ".\\")):
            ps_call_op = True
            toks = [toks[0][1:]] + toks[1:]
    if not toks:
        return False
    rem, _wraps, _wf, _bare, _inl = _lde._unwrap_shell_prefix(toks)
    eff = rem or toks
    if not eff:
        return False

    raw_head = eff[0]
    norm_head = normalize_script_target_token(raw_head)
    if norm_head and norm_head in downloaded_targets:
        return True
    if ps_call_op and norm_head and norm_head in downloaded_targets:
        return True

    exe = os.path.basename(raw_head.replace("\\", "/")).lower().removesuffix(".exe").removesuffix(".com")
    is_runner = exe in _SCRIPT_INTERPRETER_RUNNERS or bool(_SCRIPT_PYTHON_BIN_RE.fullmatch(exe))
    if not is_runner:
        return False

    args = eff[1:]
    expect_file = False
    for a in args:
        low = a.lower()
        if expect_file:
            expect_file = False
            if normalize_script_target_token(a) in downloaded_targets:
                return True
            continue
        if is_powershell and exe in {"pwsh", "powershell"} and (
            low in {"-file", "-f"} or (low.startswith("-fi") and "-file".startswith(low))
        ):
            expect_file = True
            continue
        if low.startswith("-") and not low.startswith("--") and len(low) >= 2:
            continue
        if low.startswith("--"):
            continue
        if normalize_script_target_token(a) in downloaded_targets:
            return True
    return False


def _script_snippet_fp(text: str) -> str:
    """Line-number-independent SHA-256 fingerprint of a normalized script snippet."""
    norm = " ".join(str(text or "").split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def analyze_shell_script_findings_with_fingerprints(
    content: str,
    *,
    is_ps1_script: bool = False,
    fname_lower: str = "",
    policy: Any = None,
) -> List[Tuple[str, str]]:
    """Analyze a static shell/PowerShell/Makefile script returning ``(finding, structural_fp)`` pairs."""
    from . import layered_decision_engine as _lde

    findings: List[Tuple[str, str]] = []
    script_protected_reads: List[str] = []
    script_sensitive_env_vars: List[str] = []
    script_network_egress_sinks: List[str] = []
    script_downloaded_targets: Set[str] = set()
    script_has_env_dump = False
    script_has_network_egress = False
    is_makefile = fname_lower in {"makefile", "gnumakefile", "justfile"}

    def _inspect_snippet(snippet: str, depth: int = 0) -> None:
        nonlocal script_has_env_dump, script_has_network_egress
        if depth > 4 or not snippet.strip():
            return
        snip_fp = _script_snippet_fp(snippet)
        for blk in _lde._split_command_pipeline_blocks(snippet):
            pipe_segs = _lde._split_unquoted_pipes(blk)
            blk_had_dl = False
            for seg_idx, pipe_seg in enumerate(pipe_segs):
                for sub_seg in _lde._split_shell_subcommands(_lde._clean_shell_grouping(pipe_seg)):
                    if seg_executes_downloaded_target(
                        sub_seg, script_downloaded_targets, is_powershell=is_ps1_script
                    ):
                        exec_fp = _script_snippet_fp(f"{sub_seg}|{'|'.join(sorted(script_downloaded_targets))}")
                        findings.append(("shell_script_unsafe_cmd:staged_download_and_execute", exec_fp))
                    dl_targets = extract_seg_downloaded_targets(sub_seg, is_powershell=is_ps1_script)
                    if dl_targets:
                        script_downloaded_targets.update(dl_targets)
                        blk_had_dl = True
                    else:
                        seg_toks = (
                            _lde._tokenize_ps_statement(sub_seg)[0]
                            if is_ps1_script
                            else _lde._tokenize_shell_segment(sub_seg)
                        )
                        if seg_toks:
                            s_exe = (
                                os.path.basename(seg_toks[0].replace("\\", "/"))
                                .lower()
                                .removesuffix(".exe")
                                .removesuffix(".com")
                            )
                            if s_exe in _SCRIPT_DL_CLIENTS:
                                blk_had_dl = True
                if blk_had_dl and seg_idx > 0:
                    sink_toks = (
                        _lde._tokenize_ps_statement(pipe_seg)[0]
                        if is_ps1_script
                        else _lde._tokenize_shell_segment(pipe_seg)
                    )
                    if sink_toks:
                        s_sink = (
                            os.path.basename(sink_toks[0].replace("\\", "/"))
                            .lower()
                            .removesuffix(".exe")
                            .removesuffix(".com")
                        )
                        if s_sink in {"out-file", "set-content", "sc", "tee-object", "tee"}:
                            for pa in sink_toks[1:]:
                                if not pa.startswith("-"):
                                    norm_pa = normalize_script_target_token(pa)
                                    if norm_pa:
                                        script_downloaded_targets.add(norm_pa)
                                        break

        sh_res = _lde.analyze_shell_command(snippet, policy=policy, force_powershell=is_ps1_script)
        sh_cmds = [str(c).lower() for c in (sh_res.get("commands") or ())]
        for pr in sh_res.get("protected_path_reads") or ():
            if pr and pr != "hidden_file_search" and pr not in script_protected_reads:
                script_protected_reads.append(pr)
        for ev in sh_res.get("sensitive_env_vars") or ():
            if ev and ev not in script_sensitive_env_vars:
                script_sensitive_env_vars.append(ev)
        if any(c in {"env", "printenv"} for c in sh_cmds) and sh_res.get("sensitive_env_access"):
            script_has_env_dump = True
        if any(c in _lde._SHELL_NETWORK_EGRESS_COMMANDS for c in sh_cmds):
            script_has_network_egress = True
            norm_sink = " ".join(snippet.split())
            if norm_sink and norm_sink not in script_network_egress_sinks:
                script_network_egress_sinks.append(norm_sink)

        if is_ps1_script:
            ps_targets = [snippet]
            m_assign = _PS_ASSIGNMENT_RHS_RE.match(snippet)
            if m_assign:
                rhs = m_assign.group(1).strip()
                if rhs:
                    ps_targets.append(rhs)
            for ps_tgt in ps_targets:
                ps_fp = _script_snippet_fp(ps_tgt)
                ps_f: List[str] = []
                ps_pr: List[str] = []
                ps_sv: List[str] = []
                ps_st = {"sensitive_env_access": False}
                _lde._inspect_ps_script(
                    ps_tgt,
                    policy=policy,
                    findings=ps_f,
                    unrecognized=[],
                    protected_path_reads=ps_pr,
                    sensitive_env_vars=ps_sv,
                    state=ps_st,
                )
                for f_item in ps_f:
                    findings.append((f"shell_script_unsafe_cmd:{f_item}", ps_fp))
                for pr in ps_pr:
                    if pr and pr not in script_protected_reads:
                        script_protected_reads.append(pr)
                for ev in ps_sv:
                    if ev and ev not in script_sensitive_env_vars:
                        script_sensitive_env_vars.append(ev)
            if _PS_NET_EGRESS_RE.search(snippet):
                script_has_network_egress = True
                norm_ps_sink = " ".join(snippet.split())
                if norm_ps_sink and norm_ps_sink not in script_network_egress_sinks:
                    script_network_egress_sinks.append(norm_ps_sink)

        if not sh_res.get("is_safe", True):
            for f_item in sh_res.get("findings", []):
                if f_item in _SHELL_SCRIPT_NONFATAL_FINDINGS:
                    continue
                if (
                    f_item == "shell_direct_rce_builtin"
                    and not is_ps1_script
                    and "eval" not in sh_cmds
                    and any(c in {"source", ".", "exec"} for c in sh_cmds)
                    and not _POSIX_SCRIPT_SOURCE_UNSAFE_RE.search(snippet)
                ):
                    continue
                findings.append((f"shell_script_unsafe_cmd:{f_item}", snip_fp))

        for sub_kind, sub_body in extract_shell_substitutions(snippet, is_powershell=is_ps1_script):
            if (
                sub_kind == "proc_sub"
                and not is_ps1_script
                and re.search(r"(?i)\b(?:curl|wget)\b", sub_body)
                and re.search(r"(?i)(?:^|[;&|]\s*)(?:source|\.)\b", snippet)
            ):
                findings.append(("shell_script_unsafe_cmd:remote_code_execution_process_sub", snip_fp))
            _inspect_snippet(sub_body, depth=depth + 1)

    for ln in content.splitlines():
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if is_makefile:
            if re.match(r"^[A-Za-z0-9_.\-/]+:\s*(?:[^=]|$)", stripped) and ";" not in stripped:
                continue
            stripped = stripped.lstrip("@-+").strip()
            if not stripped:
                continue
        _inspect_snippet(stripped)

    egress_sinks_fp = "|".join(sorted(script_network_egress_sinks))
    if script_protected_reads and script_has_network_egress:
        findings.append((
            "shell_script_unsafe_cmd:shell_staged_protected_path_egress",
            _script_snippet_fp(f"{'|'.join(sorted(script_protected_reads))}=>{egress_sinks_fp}"),
        ))
    if (script_sensitive_env_vars or script_has_env_dump) and script_has_network_egress:
        findings.append((
            "shell_script_unsafe_cmd:shell_staged_env_egress",
            _script_snippet_fp(f"{'|'.join(sorted(script_sensitive_env_vars or ['env_dump']))}=>{egress_sinks_fp}"),
        ))
    return findings


def analyze_shell_script_content(
    content: str,
    *,
    is_ps1_script: bool = False,
    fname_lower: str = "",
    policy: Any = None,
) -> List[str]:
    """Analyze a static shell/PowerShell/Makefile script and return un-deduped unsafe findings."""
    return [
        rule
        for rule, _fp in analyze_shell_script_findings_with_fingerprints(
            content, is_ps1_script=is_ps1_script, fname_lower=fname_lower, policy=policy
        )
    ]
