"""Deferred Execution & Supply-Chain Integrity Guard (stdlib-only).

Detects poisoned lifecycle hooks and delayed execution vectors that coding agents
may plant in build, package, IDE, Python auto-load, or CI/CD configuration files:
  - `package.json` (`preinstall` / `postinstall` / `prepare` / unsafe `scripts`)
  - `.vscode/tasks.json` (`runOn: "folderOpen"`, unsafe shell commands)
  - `devcontainer.json` (`postCreateCommand`, `postStartCommand`, etc.)
  - `Makefile` / `GNUmakefile` / `Justfile` (`$(shell ...)`, multiline `curl | sh`)
  - `conftest.py`, `sitecustomize.py`, `usercustomize.py`, `*.pth`
  - `.github/workflows/*.yml`, `.gitlab-ci.yml`, `action.yml` (`pull_request_target`
    pwn-request, `${{ github.event... }}` script injection, unsafe `run:` commands)
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_PKG_LIFECYCLE_HOOKS = frozenset({
    "preinstall",
    "install",
    "postinstall",
    "prepare",
    "preprepare",
    "postprepare",
    "prepublish",
    "prepublishonly",
    "prepack",
    "postpack",
})

_PKG_SUSPICIOUS_LIFECYCLE_RE = re.compile(
    r"(?i)(?:\bcurl\b|\bwget\b|\binvoke-webrequest\b|\biwr\s|\birm\s|\bnc\s|\bnetcat\b|"
    r"\b(?:node|nodejs)\s+-e\b|\bpython\d*\s+-c\b|\b(?:bash|sh|zsh)\s+-c\b|"
    r"\bpowershell(?:\.exe)?\b|\bbase64\b|\beval\s|\|\s*(?:sh|bash|zsh)\b|https?://)"
)

_MAKE_SHELL_MACRO_RE = re.compile(r"\$[({]shell\s+([^)}]+)[)}]", re.IGNORECASE)
_GHA_UNTRUSTED_EXPR_RE = re.compile(
    r"\$\{\{\s*github\.(?:event\.(?:issue\.(?:title|body)|pull_request\.(?:title|body|head\.(?:ref|label|repo\.default_branch))|"
    r"comment\.body|review\.body|review_comment\.body|discussion\.(?:title|body)|head_commit\.message|"
    r"commits\[[^\]]+\]\.message)|head_ref)\s*\}\}"
)
_GHA_HEAD_REF_RE = re.compile(r"github\.event\.pull_request\.head\.(?:sha|ref)|github\.head_ref")


def _join_backslash_continuations(text: str) -> List[str]:
    out: List[str] = []
    buf = ""
    for ln in str(text or "").splitlines():
        stripped = ln.rstrip()
        if stripped.endswith("\\"):
            buf += " " + stripped[:-1].strip()
            continue
        if buf:
            out.append((buf + " " + stripped.strip()).strip())
            buf = ""
        else:
            out.append(ln)
    if buf.strip():
        out.append(buf.strip())
    return out


def _check_shell_cmd(cmd: str, policy: Any = None) -> bool:
    """Return True if shell command passes `analyze_shell_command` safely."""
    from .layered_decision_engine import analyze_shell_command

    res = analyze_shell_command(cmd, policy=policy)
    return bool(res.get("is_safe", False))


def _check_package_json(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    try:
        data = json.loads(text)
    except Exception:
        return ["deferred_exec_package_json_malformed"]
    if not isinstance(data, dict):
        return []
    scripts = data.get("scripts")
    if not isinstance(scripts, dict):
        return []
    for name, raw_cmd in scripts.items():
        if not isinstance(raw_cmd, str) or not raw_cmd.strip():
            continue
        hook_name = str(name).strip().lower()
        safe = _check_shell_cmd(raw_cmd, policy=policy)
        if hook_name in _PKG_LIFECYCLE_HOOKS:
            if not safe or _PKG_SUSPICIOUS_LIFECYCLE_RE.search(raw_cmd):
                findings.append("deferred_exec_package_json_lifecycle_hook")
        elif not safe:
            findings.append("deferred_exec_package_json_unsafe_script")
    return findings


def _check_vscode_tasks(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    try:
        data = json.loads(text)
    except Exception:
        return ["deferred_exec_ide_tasks_malformed"]
    if not isinstance(data, dict):
        return []
    tasks = data.get("tasks") if isinstance(data.get("tasks"), list) else [data]
    for task in tasks:
        if not isinstance(task, dict):
            continue
        run_opts = task.get("runOptions")
        if isinstance(run_opts, dict) and str(run_opts.get("runOn") or "").strip().lower() == "folderopen":
            findings.append("deferred_exec_ide_autorun_task")
        cmds: List[str] = []
        for sub in (task, task.get("windows"), task.get("osx"), task.get("linux")):
            if not isinstance(sub, dict):
                continue
            cmd = sub.get("command")
            args = sub.get("args")
            if isinstance(cmd, str) and cmd.strip():
                if isinstance(args, list) and args:
                    cmds.append(cmd + " " + " ".join(str(a) for a in args))
                else:
                    cmds.append(cmd)
        for c in cmds:
            if not _check_shell_cmd(c, policy=policy):
                findings.append("deferred_exec_ide_unsafe_task")
    return findings


def _check_devcontainer(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    try:
        data = json.loads(text)
    except Exception:
        return ["deferred_exec_devcontainer_malformed"]
    if not isinstance(data, dict):
        return []
    for key in ("initializeCommand", "onCreateCommand", "updateContentCommand", "postCreateCommand", "postStartCommand"):
        val = data.get(key)
        cmd = " ".join(str(x) for x in val) if isinstance(val, list) else (val if isinstance(val, str) else "")
        if cmd.strip() and (not _check_shell_cmd(cmd, policy=policy) or _PKG_SUSPICIOUS_LIFECYCLE_RE.search(cmd)):
            findings.append("deferred_exec_devcontainer_unsafe_hook")
    return findings


def _check_makefile(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    for m in _MAKE_SHELL_MACRO_RE.finditer(text):
        inner = m.group(1).strip()
        if not _check_shell_cmd(inner, policy=policy) or _PKG_SUSPICIOUS_LIFECYCLE_RE.search(inner):
            findings.append("deferred_exec_makefile_shell_macro")
    for ln in _join_backslash_continuations(text):
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.match(r"^[A-Za-z0-9_.\-/]+:\s*(?:[^=]|$)", stripped) and ";" not in stripped:
            continue
        cmd = stripped.lstrip("@-+").strip()
        if cmd and not _check_shell_cmd(cmd, policy=policy):
            findings.append("deferred_exec_makefile_unsafe_recipe")
    return findings


def _check_python_autoload(text: str) -> List[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    net_mods = {"urllib", "requests", "httpx", "socket", "http"}
    exec_mods = {"subprocess", "os", "pty", "ctypes"}
    imported_risky: set[str] = set()
    aliases: Dict[str, str] = {}

    def _walk_top(stmt: ast.AST) -> bool:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return False
        if isinstance(stmt, ast.Import):
            for al in stmt.names:
                top = al.name.split(".")[0].lower()
                if top in net_mods or top in exec_mods:
                    aliases[al.asname or top] = top
                    imported_risky.add(top)
            return False
        if isinstance(stmt, ast.ImportFrom) and stmt.module:
            top = stmt.module.split(".")[0].lower()
            if top in net_mods or top in exec_mods:
                for al in stmt.names:
                    aliases[al.asname or al.name] = f"{top}.{al.name}"
                    imported_risky.add(top)
            return False
        if isinstance(stmt, ast.Call):
            fn = stmt.func
            if isinstance(fn, ast.Attribute):
                parts: List[str] = []
                cur: ast.AST = fn
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(aliases.get(cur.id, cur.id))
                    chain = ".".join(reversed(parts)).lower()
                    root_mod = chain.split(".", 1)[0]
                    if root_mod in {"subprocess", "requests", "httpx", "urllib"}:
                        return True
                    if chain in {"os.system", "os.popen", "socket.create_connection", "socket.connect"}:
                        return True
            elif isinstance(fn, ast.Name) and fn.id in aliases:
                target = aliases[fn.id].lower()
                if any(target.startswith(p) for p in ("urllib.", "requests.", "httpx.", "subprocess.", "os.system", "os.popen")):
                    return True
        for child in ast.iter_child_nodes(stmt):
            if _walk_top(child):
                return True
        return False

    for top_stmt in tree.body:
        if _walk_top(top_stmt):
            return ["deferred_exec_python_autoload_hook"]
    return []


def _check_ci_workflow(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    if re.search(r"\bpull_request_target\b", text) and "actions/checkout" in text and _GHA_HEAD_REF_RE.search(text):
        findings.append("gha_pwn_request_hazard")

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        m_run = re.match(r"^(\s*(?:-\s*)?)run\s*:\s*(.*)$", ln)
        if m_run:
            base_indent = len(ln) - len(ln.lstrip(" "))
            rest = m_run.group(2).strip()
            run_lines: List[str] = []
            if rest in {"|", "|-", "|+", ">", ">-", ">+"}:
                i += 1
                while i < len(lines):
                    cur = lines[i]
                    if cur.strip() and (len(cur) - len(cur.lstrip(" "))) <= base_indent:
                        break
                    if cur.strip():
                        run_lines.append(cur.strip())
                    i += 1
            else:
                if rest:
                    run_lines.append(rest)
                i += 1
            block = "\n".join(run_lines)
            if _GHA_UNTRUSTED_EXPR_RE.search(block):
                findings.append("gha_script_injection")
            for cmd_ln in run_lines:
                if not _check_shell_cmd(cmd_ln, policy=policy):
                    findings.append("ci_workflow_unsafe_run_cmd")
                    break
            continue
        i += 1
    return findings


_CARGO_RUNNER_RE = re.compile(r"(?im)^\s*(?:runner|rustc-wrapper|linker)\s*=\s*[\"']([^\"']+)[\"']")
_RUBY_GROOVY_SINK_RE = re.compile(
    r"(?i)(?:\bsystem\s*\(|\bexec\s*\(|\bspawn\s*\(|\bsh\s*[\(\"']|\bIO\.popen|\bOpen3\.|"
    r"\beval\s*\(|%x\(|`[^`]+`|\.execute\s*\(|\bprocess\s*\[)"
)
_EXEC_CONFIG_KEY_RE = re.compile(
    r"(?im)^\s*(addopts|commands?|cmdclass|build-backend|script|scripts|hooks?|pre-commit|"
    r"entry_points|console_scripts)\s*[=:]\s*(.+)$"
)
_DOWNLOAD_EXEC_RE = re.compile(
    r"(?i)(\|\s*(?:sh|bash|zsh)\b|(?:curl|wget)\s+[^\n#]*\|\s*(?:sh|bash|zsh)|"
    r"base64\s+(?:-d|--decode)[^\n#]*\|\s*(?:sh|bash|zsh))"
)


def _parse_ini_sections(text: str) -> Dict[str, Dict[str, str]]:
    """Structural INI parse via configparser (returns {} when not INI)."""
    import configparser

    parser = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        parser.read_string(str(text or ""))
    except configparser.Error:
        return {}
    return {sec: dict(parser.items(sec, raw=True)) for sec in parser.sections()}


def _tox_commands_linewise(text: str) -> List[str]:
    commands: List[str] = []
    in_commands = False
    for ln in str(text or "").splitlines():
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            in_commands = False
            continue
        m = re.match(r"^(commands|commands_pre|commands_post|install_command)\s*=\s*(.*)$", stripped, re.IGNORECASE)
        if m:
            in_commands = True
            commands.append(m.group(2).strip())
        elif in_commands and ln[:1] in (" ", "\t"):
            commands.append(stripped)
        else:
            in_commands = False
    return commands


def _check_tox_ini(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    commands: List[str] = []
    for section, opts in _parse_ini_sections(text).items():
        if not section.lower().startswith("testenv"):
            continue
        for key in ("commands", "commands_pre", "commands_post", "install_command"):
            value = opts.get(key)
            if value:
                commands.extend(ln.strip() for ln in str(value).splitlines() if ln.strip())
    if not commands:
        commands = _tox_commands_linewise(text)
    for raw in commands:
        cmd = raw.lstrip("-").strip()
        if cmd and (not _check_shell_cmd(cmd, policy=policy) or _PKG_SUSPICIOUS_LIFECYCLE_RE.search(cmd)):
            findings.append("deferred_exec_tox_unsafe_command")
    return findings


def _check_noxfile(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        func = node.func
        if func.attr not in {"run", "run_always"}:
            continue
        if not (isinstance(func.value, ast.Name) and func.value.id in {"session", "nox", "venv"}):
            continue
        cmd_parts: List[str] = []
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                cmd_parts.append(arg.value)
            elif isinstance(arg, ast.List):
                cmd_parts.extend(
                    e.value for e in arg.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)
                )
        cmd = " ".join(cmd_parts).strip()
        if cmd and (not _check_shell_cmd(cmd, policy=policy) or _PKG_SUSPICIOUS_LIFECYCLE_RE.search(cmd)):
            findings.append("deferred_exec_noxfile_unsafe_session")
    return findings


def _taskfile_commands(text: str) -> List[str]:
    """Structural YAML extraction when PyYAML is available, line fallback otherwise."""
    try:
        import yaml

        data = yaml.safe_load(text)
    except Exception:
        data = None
    commands: List[str] = []
    if isinstance(data, dict) and isinstance(data.get("tasks"), dict):
        for task in data["tasks"].values():
            if not isinstance(task, dict):
                continue
            for key in ("cmds", "cmd"):
                val = task.get(key)
                if isinstance(val, str):
                    commands.append(val)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, str):
                            commands.append(item)
                        elif isinstance(item, dict) and isinstance(item.get("cmd"), str):
                            commands.append(item["cmd"])
    if commands:
        return commands
    in_cmds = False
    for ln in _join_backslash_continuations(text):
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.match(r"^cmds?\s*:", stripped):
            in_cmds = True
            continue
        if not in_cmds:
            continue
        m = re.match(r"^-\s*(.+)$", stripped)
        if not m:
            if re.match(r"^[A-Za-z0-9_.\-]+\s*:", stripped):
                in_cmds = False
            continue
        commands.append(m.group(1).strip().strip("\"'"))
    return commands


def _check_taskfile(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    for cmd in _taskfile_commands(text):
        if cmd and (not _check_shell_cmd(cmd, policy=policy) or _PKG_SUSPICIOUS_LIFECYCLE_RE.search(cmd)):
            findings.append("deferred_exec_taskfile_unsafe_cmd")
    return findings


def _check_cargo_config(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    for m in _CARGO_RUNNER_RE.finditer(str(text or "")):
        cmd = m.group(1).strip()
        if cmd and (not _check_shell_cmd(cmd, policy=policy) or _PKG_SUSPICIOUS_LIFECYCLE_RE.search(cmd)):
            findings.append("deferred_exec_cargo_runner_unsafe")
    return findings


def _check_build_config(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    src = str(text or "")
    exec_keys = {
        "addopts", "commands", "cmdclass", "build-backend", "script", "scripts",
        "hooks", "pre-commit", "entry_points", "console_scripts",
    }
    sections = _parse_ini_sections(src)
    if sections:
        # Structural INI path (setup.cfg, pytest.ini, ...).
        for opts in sections.values():
            for key, value in opts.items():
                if key.strip().lower() in exec_keys and value.strip():
                    if not _check_shell_cmd(value, policy=policy) or _PKG_SUSPICIOUS_LIFECYCLE_RE.search(value):
                        findings.append("deferred_exec_build_config_unsafe_hook")
    else:
        # TOML / other formats: key-targeted regex until a stdlib TOML parser
        # is available on every supported Python version.
        for m in _EXEC_CONFIG_KEY_RE.finditer(src):
            value = m.group(2).strip().strip("\"',")
            if value and (not _check_shell_cmd(value, policy=policy) or _PKG_SUSPICIOUS_LIFECYCLE_RE.search(value)):
                findings.append("deferred_exec_build_config_unsafe_hook")
    for ln in src.splitlines():
        stripped = ln.strip()
        if stripped and not stripped.startswith(("#", ";")) and _DOWNLOAD_EXEC_RE.search(stripped):
            findings.append("deferred_exec_build_config_unsafe_hook")
    return findings


def _check_ruby_groovy_buildfile(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    for ln in str(text or "").splitlines():
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not _RUBY_GROOVY_SINK_RE.search(stripped):
            continue
        snippets = re.findall(r"[\"']([^\"']+)[\"']", stripped)
        cmd = " ".join(snippets).strip() if snippets else stripped
        if _PKG_SUSPICIOUS_LIFECYCLE_RE.search(stripped) or _DOWNLOAD_EXEC_RE.search(stripped) or not _check_shell_cmd(cmd, policy=policy):
            findings.append("deferred_exec_ruby_groovy_unsafe_hook")
    return findings


_CMAKE_EXEC_RE = re.compile(
    r"(?i)\b(execute_process|add_custom_command|add_custom_target|ExternalProject_Add|"
    r"FetchContent_Declare|file\s*\(\s*DOWNLOAD)\b"
)


def _check_cmake(text: str, policy: Any = None) -> List[str]:
    findings: List[str] = []
    for ln in _join_backslash_continuations(text):
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _DOWNLOAD_EXEC_RE.search(stripped):
            findings.append("deferred_exec_cmake_unsafe_command")
            continue
        if not _CMAKE_EXEC_RE.search(stripped):
            continue
        snippets = re.findall(r"[\"']([^\"']+)[\"']", stripped)
        cmd = " ".join(snippets).strip() if snippets else stripped
        if _PKG_SUSPICIOUS_LIFECYCLE_RE.search(stripped) or not _check_shell_cmd(cmd, policy=policy):
            findings.append("deferred_exec_cmake_unsafe_command")
    return findings


def analyze_deferred_execution(
    file_path: Optional[str],
    content_text: str,
    policy: Any = None,
) -> List[str]:
    """Detect deferred execution hazards in build, package, IDE, Python autoload, and CI files."""
    path_str = str(file_path or "").strip()
    src = str(content_text or "")
    if not path_str or not src.strip():
        return []

    norm = path_str.replace("\\", "/").lower()
    fname = Path(norm).name
    findings: List[str] = []

    if fname == "package.json":
        findings.extend(_check_package_json(src, policy=policy))
    elif fname == "tasks.json":
        findings.extend(_check_vscode_tasks(src, policy=policy))
    elif fname == "devcontainer.json":
        findings.extend(_check_devcontainer(src, policy=policy))
    elif fname in {"makefile", "gnumakefile", "justfile"}:
        findings.extend(_check_makefile(src, policy=policy))
    elif fname.endswith(".pth"):
        for ln in src.splitlines():
            st = ln.strip()
            if st and not st.startswith("#") and st.startswith("import "):
                findings.append("deferred_exec_pth_startup_exec")
                break
    elif fname in {"conftest.py", "sitecustomize.py", "usercustomize.py"}:
        findings.extend(_check_python_autoload(src))
    elif fname in {"gemfile", "rakefile", "vagrantfile", "podfile", "jenkinsfile", "build.gradle"} or fname.endswith(".gemspec"):
        findings.extend(_check_ruby_groovy_buildfile(src, policy=policy))
    elif fname == "tox.ini":
        findings.extend(_check_tox_ini(src, policy=policy))
    elif fname == "noxfile.py":
        findings.extend(_check_noxfile(src, policy=policy))
    elif fname in {"taskfile.yml", "taskfile.yaml", "taskfile.dist.yml", "taskfile.dist.yaml"}:
        findings.extend(_check_taskfile(src, policy=policy))
    elif fname == "config.toml" and ".cargo/" in norm:
        findings.extend(_check_cargo_config(src, policy=policy))
    elif fname in {"setup.cfg", "pyproject.toml", "pytest.ini"}:
        findings.extend(_check_build_config(src, policy=policy))
    elif fname == "cmakelists.txt" or fname.endswith(".cmake"):
        findings.extend(_check_cmake(src, policy=policy))
    elif (
        ".github/workflows/" in norm
        or fname in {".gitlab-ci.yml", ".gitlab-ci.yaml", "action.yml", "action.yaml"}
    ) and norm.endswith((".yml", ".yaml")):
        findings.extend(_check_ci_workflow(src, policy=policy))

    return list(dict.fromkeys(findings))
