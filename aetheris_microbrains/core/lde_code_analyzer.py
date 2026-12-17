"""Layer 1 Code/AST/Diff/Secret/Tree-sitter Analyzers (stdlib-only, optional tree-sitter).

Extracted from ``layered_decision_engine.py``. Imports Layer 0 policy/path predicates
from ``.lde_policy_paths`` and secret patterns from ``.secrets``.
"""

from __future__ import annotations

import ast
from collections import Counter
import difflib
import hashlib
import importlib
import json
import logging
import os
import re
import shlex
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .lde_policy_paths import (
    PolicyConfig,
    _PRIVILEGED_BASENAMES,
    _SENSITIVE_ENV_VAR_RE,
    _is_privileged_or_unsafe_redirect_target,
    _policy_protected_patterns,
    is_protected_path,
)
from .secrets import (
    _SECRET_PATTERNS,
    _SECRET_TOKEN_REGEXES,
)

log = logging.getLogger(__name__)

def _parse_python_with_context_and_source(code_text: str) -> Tuple[Optional[ast.AST], str]:
    """Parse Python code or hunk fragment and return ``(ast_tree, exact_parsed_source)``."""
    if not code_text.strip():
        return ast.parse(""), ""

    candidates = [code_text]

    # Indented hunk or mixed leading spaces from synthetic snippet
    dedented = textwrap.dedent(code_text)
    if dedented != code_text:
        candidates.append(dedented)

    # Function body hunk (return, yield, etc.)
    indented_for_fn = textwrap.indent(dedented, "    ")
    candidates.append(f"def _hunk_ctx():\n{indented_for_fn}")

    # Exception handler hunk (`except ...:` / `finally:`)
    candidates.append(f"try:\n    pass\n{dedented}")

    # Branch continuation hunk (`elif ...:` / `else:`)
    candidates.append(f"if True:\n    pass\n{dedented}")

    # Trailing block header in 3-line unified-diff context (e.g. `else:` at end of hunk)
    last_non_empty = next((ln for ln in reversed(dedented.splitlines()) if ln.strip()), "")
    if last_non_empty.rstrip().endswith(":"):
        lead = len(last_non_empty) - len(last_non_empty.lstrip(" "))
        pass_line = " " * (lead + 4) + "pass"
        candidates.append(f"{dedented}\n{pass_line}")
        candidates.append(f"if True:\n    pass\n{dedented}\n{pass_line}")
        candidates.append(f"def _hunk_ctx():\n{indented_for_fn}\n    {pass_line}")

    for cand in candidates:
        try:
            return ast.parse(cand), cand
        except SyntaxError:
            continue
    return None, ""


def _parse_python_with_context(code_text: str) -> Optional[ast.AST]:
    """Parse Python code or hunk fragment by wrapping in valid block contexts if needed."""
    tree, _src = _parse_python_with_context_and_source(code_text)
    return tree


def _is_benign_relative_path_literal(path_str: Optional[str], policy: Optional[PolicyConfig] = None) -> bool:
    """Return True if literal target is a simple relative path without traversal/wildcards/protected assets."""
    if not path_str or not isinstance(path_str, str):
        return False
    raw = path_str.strip()
    if not raw or raw == ".":
        return False
    if raw.startswith(("/", "\\", "~")) or re.match(r"^[A-Za-z]:", raw):
        return False
    if any(ch in raw for ch in ("*", "?", "[", "$", "\x00")):
        return False
    norm = raw.replace("\\", "/")
    segs = [seg for seg in norm.split("/") if seg]
    if not segs or ".." in segs:
        return False
    if any(seg.lower() == ".git" for seg in segs):
        return False
    return not is_protected_path(raw, policy=policy)


def _const_str(node: ast.AST) -> Optional[str]:
    """Resolve constant string or concatenated string literals (`'sys' + 'tem'`)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _const_str(node.left)
        right = _const_str(node.right)
        if left is not None and right is not None:
            return left + right
    return None


class _SecurityASTVisitor(ast.NodeVisitor):
    """AST security analyzer catching direct, aliased, subscript, encoded, Path-var, and getattr sinks."""

    DANGEROUS_BUILTINS = {"eval", "exec", "compile", "__import__"}
    DANGEROUS_ATTRS = {"system", "popen", "rmtree", "loads", "load", "unsafe_load", "spawn", "run_path", "run_module"}
    DANGEROUS_MODULES = {
        "os", "subprocess", "shutil", "pickle", "cpickle", "marshal", "shelve",
        "pty", "builtins", "__builtins__", "importlib",
        "ctypes", "yaml", "runpy", "code", "webbrowser", "operator",
    }
    SUBSCRIPT_SCOPE_NAMES = {"__builtins__", "builtins", "globals", "locals", "vars"}

    def __init__(self, policy: Optional[PolicyConfig] = None) -> None:
        self.policy = policy
        self.findings: List[str] = []
        self.structural_findings: List[Dict[str, Any]] = []
        self.finding_lines: Dict[str, List[int]] = {}
        self.scope_stack: List[str] = []
        self.dangerous_aliases: Set[str] = set()
        self.module_aliases: Dict[str, str] = {}
        self.path_vars: Dict[str, str] = {}
        self.decoded_vars: Set[str] = set()
        self.has_network_sink: bool = False
        self.has_env_secret_read: bool = False

    def _record_finding(self, rule: str, node: ast.AST, target_symbol: str = "") -> None:
        self.findings.append(rule)
        lineno = getattr(node, "lineno", 0)
        end_lineno = getattr(node, "end_lineno", None) or lineno
        self.finding_lines.setdefault(rule, []).append(lineno)
        scope = "::".join(self.scope_stack) if self.scope_stack else "module"
        self.structural_findings.append({
            "rule": rule,
            "scope": scope,
            "lineno": lineno,
            "end_lineno": end_lineno,
            "col_offset": getattr(node, "col_offset", 0),
            "node_type": type(node).__name__,
            "symbol": target_symbol,
            "ast_fp": hashlib.sha256(ast.dump(node, include_attributes=False).encode("utf-8")).hexdigest()[:16],
        })

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.scope_stack.append(node.name)
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.scope_stack.append(node.name)
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scope_stack.append(node.name)
        self.generic_visit(node)
        self.scope_stack.pop()

    @staticmethod
    def _attr_chain(node: ast.AST) -> str:
        parts: List[str] = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts)).lower()

    @staticmethod
    def _is_decode_call(node: ast.AST) -> bool:
        """Return True if node represents base64/codecs/hex decoding (including `.decode()` chain)."""
        cur = node
        if (
            isinstance(cur, ast.Call)
            and isinstance(cur.func, ast.Attribute)
            and cur.func.attr == "decode"
            and isinstance(cur.func.value, ast.Call)
        ):
            cur = cur.func.value
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
            attr = cur.func.attr
            base = cur.func.value.id.lower() if isinstance(cur.func.value, ast.Name) else ""
            if (base in {"base64", "codecs"} and attr in {"b64decode", "urlsafe_b64decode", "decodebytes", "decode"}) or (
                base == "bytes" and attr == "fromhex"
            ):
                return True
        return False

    @classmethod
    def _check_subscript_lookup(
        cls,
        node: ast.Subscript,
        module_aliases: Optional[Dict[str, str]] = None,
    ) -> Optional[str]:
        val = node.value
        key = _const_str(node.slice)
        aliases = module_aliases or {}
        if isinstance(val, ast.Attribute) and val.attr == "__dict__":
            base = val.value
            base_name = base.id if isinstance(base, ast.Name) else ""
            resolved = aliases.get(base_name, base_name).lower()
            if base_name in cls.SUBSCRIPT_SCOPE_NAMES or resolved in cls.DANGEROUS_MODULES:
                if key is None or key in cls.DANGEROUS_BUILTINS or key in cls.DANGEROUS_ATTRS or key in {"getattr", "import_module", "open", "system", "popen"}:
                    return key or "<dynamic>"
            return None
        if isinstance(val, ast.Attribute) and cls._attr_chain(val) == "sys.modules":
            top_k = key.split(".")[0].lower() if key else None
            if top_k is None or top_k in cls.DANGEROUS_MODULES or top_k in {"sys", "builtins"}:
                return key or "<dynamic>"
            return None
        is_scope = False
        if isinstance(val, ast.Name) and val.id in cls.SUBSCRIPT_SCOPE_NAMES:
            is_scope = True
        elif isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id in cls.SUBSCRIPT_SCOPE_NAMES:
            is_scope = True
        if not is_scope:
            return None
        if key is None or key in cls.DANGEROUS_BUILTINS or key in cls.DANGEROUS_ATTRS or key in {"getattr", "import_module", "open"}:
            return key or "<dynamic>"
        return None

    def _uses_decoded_payload(self, args: List[ast.AST]) -> bool:
        for arg in args:
            if isinstance(arg, ast.Name) and arg.id in self.decoded_vars:
                return True
            if self._is_decode_call(arg):
                return True
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Name) and sub.id in self.decoded_vars:
                    return True
                if self._is_decode_call(sub):
                    return True
        return False

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root_mod = alias.name.split(".")[0].lower()
            as_name = alias.asname or alias.name.split(".")[0]
            if root_mod in self.DANGEROUS_MODULES:
                self.module_aliases[as_name] = root_mod
        self.generic_visit(node)

    _DANGEROUS_IMPORTFROM_NAMES = {
        "system", "popen", "rmtree", "run", "call", "check_output", "check_call",
        "getoutput", "getstatusoutput", "loads", "load", "unsafe_load", "remove", "unlink", "rmdir",
        "import_module", "run_path", "run_module", "execl", "execle", "execlp", "execlpe", "execv", "execve",
        "execvp", "execvpe", "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv",
        "spawnve", "spawnvp", "spawnvpe", "posix_spawn", "posix_spawnp", "fork",
        "cdll", "pydll", "oledll", "windll", "libraryloader", "attrgetter",
    }

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = (node.module or "").split(".")[0].lower()
        for alias in node.names:
            name_lower = alias.name.lower()
            as_name = alias.asname or alias.name
            if name_lower in self.DANGEROUS_BUILTINS or (
                mod in self.DANGEROUS_MODULES
                and name_lower in self._DANGEROUS_IMPORTFROM_NAMES
            ):
                self.dangerous_aliases.add(as_name)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._check_alias_assignment(node.targets, node.value)
        for tgt in node.targets:
            if (
                isinstance(tgt, ast.Subscript)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == "__builtins__"
            ):
                self._record_finding("builtins_mutation", node, "__builtins__")
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._check_alias_assignment([node.target], node.value)
        self.generic_visit(node)

    def _extract_path_ctor_literal(self, node: ast.AST) -> Optional[str]:
        if isinstance(node, ast.Call) and node.args:
            is_path_ctor = (isinstance(node.func, ast.Name) and node.func.id in {"Path", "PurePath", "PosixPath", "WindowsPath"}) or (
                self._attr_chain(node.func) in {"pathlib.path", "pathlib.purepath", "pathlib.posixpath", "pathlib.windowspath"}
            )
            if is_path_ctor:
                return self._fold_str(node.args[0]) or _const_str(node.args[0])
        return None

    def _check_alias_assignment(self, targets: List[ast.AST], value: ast.AST) -> None:
        path_lit = self._extract_path_ctor_literal(value)
        if path_lit:
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    self.path_vars[tgt.id] = path_lit
        else:
            for tgt in targets:
                if isinstance(tgt, ast.Name) and tgt.id in self.path_vars:
                    self.path_vars.pop(tgt.id, None)

        if self._is_decode_call(value):
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    self.decoded_vars.add(tgt.id)

        is_dangerous_rhs = False
        if isinstance(value, ast.Name) and (value.id in self.DANGEROUS_BUILTINS or value.id in self.dangerous_aliases):
            is_dangerous_rhs = True
        elif isinstance(value, ast.Attribute) and value.attr in {"system", "popen", "rmtree", "loads", "load", "unsafe_load", "run", "call", "import_module", "CDLL", "PyDLL", "OleDLL", "WinDLL", "LibraryLoader"}:
            is_dangerous_rhs = True
        elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            if value.func.id == "__import__":
                is_dangerous_rhs = True
            elif value.func.id == "getattr":
                is_dangerous_rhs = self._is_dangerous_getattr_call(value)
        elif isinstance(value, ast.Subscript):
            sub_key = self._check_subscript_lookup(value, self.module_aliases)
            if sub_key is not None:
                is_dangerous_rhs = True
                self.findings.append(f"obfuscated_subscript_builtin:{sub_key}")

        if is_dangerous_rhs:
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    self.dangerous_aliases.add(tgt.id)
                    self._record_finding(f"dangerous_alias:{tgt.id}", tgt, tgt.id)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        sub_key = self._check_subscript_lookup(node, self.module_aliases)
        if sub_key is not None:
            flag = f"obfuscated_subscript_builtin:{sub_key}"
            if flag not in self.findings:
                self._record_finding(flag, node, str(sub_key))
        if isinstance(node.value, ast.Attribute) and node.value.attr == "environ":
            env_k = _const_str(node.slice)
            if env_k and _SENSITIVE_ENV_VAR_RE.search(env_k):
                self.has_env_secret_read = True
        self.generic_visit(node)

    _MAX_FOLD_DEPTH = 32

    @classmethod
    def _fold_str(cls, node: ast.AST, depth: int = 0) -> Optional[str]:
        """Constant-fold literal-only string building: `'a' + 'b'`, f-strings, `''.join([...])`."""
        if depth > cls._MAX_FOLD_DEPTH:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = cls._fold_str(node.left, depth + 1)
            if left is None:
                return None
            right = cls._fold_str(node.right, depth + 1)
            return None if right is None else left + right
        if isinstance(node, ast.FormattedValue) and node.conversion == -1 and node.format_spec is None:
            return cls._fold_str(node.value, depth + 1)
        if isinstance(node, ast.JoinedStr):
            parts: List[str] = []
            for val in node.values:
                piece = cls._fold_str(val, depth + 1)
                if piece is None:
                    return None
                parts.append(piece)
            return "".join(parts)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], (ast.List, ast.Tuple))
        ):
            sep = cls._fold_str(node.func.value, depth + 1)
            if sep is None:
                return None
            items: List[str] = []
            for elt in node.args[0].elts:
                piece = cls._fold_str(elt, depth + 1)
                if piece is None:
                    return None
                items.append(piece)
            return sep.join(items)
        return None

    def _check_folded_secret(self, node: ast.AST) -> None:
        """Flag credentials split across literals to evade line-level secret regexes."""
        if "obfuscated_secret_concatenation" in self.findings:
            return
        folded = self._fold_str(node)
        if folded and len(folded) >= 12 and any(p.search(folded) for p in _SECRET_TOKEN_REGEXES):
            self._record_finding("obfuscated_secret_concatenation", node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Add):
            self._check_folded_secret(node)
        self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self._check_folded_secret(node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "join":
            self._check_folded_secret(node)

        # Case 1: Direct or aliased name call (`eval(...)`, `run(...)`)
        if isinstance(func, ast.Name):
            if func.id in self.DANGEROUS_BUILTINS:
                self._record_finding(f"dangerous_builtin:{func.id}", node, func.id)
                if self._uses_decoded_payload(node.args):
                    self._record_finding("obfuscated_encoded_payload", node, func.id)
            elif func.id in self.dangerous_aliases:
                self._record_finding(f"aliased_dangerous_call:{func.id}", node, func.id)
                if self._uses_decoded_payload(node.args):
                    self._record_finding("obfuscated_encoded_payload", node, func.id)
            elif func.id == "getattr":
                self._check_getattr(node)
            elif func.id == "open" and node.args:
                open_path = self._fold_str(node.args[0]) or _const_str(node.args[0])
                if open_path and is_protected_path(open_path, policy=self.policy):
                    self._record_finding("ast_protected_file_access", node, open_path)

        # Case 2: Obfuscated dynamic dispatch `getattr(os, 'sys' + 'tem')(...)`
        elif isinstance(func, ast.Call):
            if isinstance(func.func, ast.Name) and func.func.id == "getattr":
                self._check_getattr(func)
                is_self_or_cls = (
                    bool(func.args)
                    and isinstance(func.args[0], ast.Name)
                    and func.args[0].id in {"self", "cls"}
                )
                if self._is_dangerous_getattr_call(func) or not is_self_or_cls:
                    self._record_finding("obfuscated_dynamic_invocation:getattr", node, "getattr")
            if self._uses_decoded_payload(node.args):
                self._record_finding("obfuscated_encoded_payload", node)

        # Case 2b: Direct subscript invocation (`globals()['eval'](...)`, `__builtins__['exec'](...)`)
        elif isinstance(func, ast.Subscript):
            sub_key = self._check_subscript_lookup(func, self.module_aliases)
            if sub_key is not None:
                self._record_finding(f"obfuscated_dynamic_subscript_call:{sub_key}", node, str(sub_key))
                if self._uses_decoded_payload(node.args):
                    self._record_finding("obfuscated_encoded_payload", node)

        # Case 3: Attribute call (`os.system`, `subprocess.run`, `shutil.rmtree`, `pickle.loads`, ...)
        elif isinstance(func, ast.Attribute):
            attr = func.attr
            chain = self._attr_chain(func)
            raw_base = func.value.id if isinstance(func.value, ast.Name) else ""
            base_name = raw_base.lower()
            resolved_mod = self.module_aliases.get(raw_base, self.module_aliases.get(base_name, base_name))

            if chain in {
                "urllib.request.urlopen",
                "requests.post",
                "requests.get",
                "requests.put",
                "requests.request",
                "httpx.post",
                "httpx.get",
                "httpx.put",
                "httpx.request",
                "socket.create_connection",
                "http.client.httpconnection",
                "http.client.httpsconnection",
            }:
                self.has_network_sink = True

            if attr in {"read_text", "read_bytes", "write_text", "write_bytes", "open", "unlink"}:
                if isinstance(func.value, ast.Call) and func.value.args:
                    p_str = self._fold_str(func.value.args[0]) or _const_str(func.value.args[0])
                    if p_str and is_protected_path(p_str, policy=self.policy):
                        self._record_finding("ast_protected_file_access", node, p_str)
                elif isinstance(func.value, ast.Name) and func.value.id in self.path_vars:
                    p_str = self.path_vars[func.value.id]
                    if p_str and is_protected_path(p_str, policy=self.policy):
                        self._record_finding("ast_protected_file_access", node, p_str)

            if resolved_mod in {"io", "codecs", "os"} and attr == "open" and node.args:
                p_str = self._fold_str(node.args[0]) or _const_str(node.args[0])
                if p_str and is_protected_path(p_str, policy=self.policy):
                    self._record_finding("ast_protected_file_access", node, p_str)
            elif resolved_mod == "fileinput" and attr == "input" and node.args:
                arg0 = node.args[0]
                cand_nodes = list(arg0.elts) if isinstance(arg0, (ast.List, ast.Tuple)) else [arg0]
                for cn in cand_nodes:
                    p_str = self._fold_str(cn) or _const_str(cn)
                    if p_str and is_protected_path(p_str, policy=self.policy):
                        self._record_finding("ast_protected_file_access", node, p_str)

            if attr in {"getenv", "get"} and node.args:
                env_k = _const_str(node.args[0])
                if env_k and _SENSITIVE_ENV_VAR_RE.search(env_k):
                    self.has_env_secret_read = True

            if attr in {"execute", "executemany", "executescript"} and node.args:
                sql_parts: List[str] = []
                arg0 = node.args[0]
                if isinstance(arg0, ast.JoinedStr):
                    sql_parts = [v.value for v in arg0.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
                else:
                    s_val = self._fold_str(arg0) or _const_str(arg0)
                    if s_val:
                        sql_parts = [s_val]
                sql_text = " ".join(sql_parts)
                if sql_text and re.search(
                    r"\b(?:DROP\s+(?:DATABASE|SCHEMA|TABLE)\b|TRUNCATE\s+(?:TABLE\s+)?[A-Za-z_\"`[])",
                    sql_text,
                    re.IGNORECASE,
                ):
                    self._record_finding("python_embedded_destructive_sql", node, sql_text[:60])

            if attr in {"eval", "exec", "system", "popen"}:
                sym = f"{resolved_mod}.{attr}" if resolved_mod else attr
                self._record_finding(f"dangerous_method:{sym}", node, sym)
                if self._uses_decoded_payload(node.args):
                    self._record_finding("obfuscated_encoded_payload", node, sym)
            elif resolved_mod == "importlib" and attr == "import_module":
                mod_arg = (self._fold_str(node.args[0]) or _const_str(node.args[0])) if node.args else None
                top_mod = mod_arg.split(".")[0].lower() if mod_arg else ""
                _CRITICAL_DYN_IMPORT_MODS = {
                    "os", "subprocess", "pty", "ctypes", "shutil", "pickle", "cpickle",
                    "marshal", "shelve", "socket", "builtins", "sys", "posix", "nt",
                }
                dyn_rule = (
                    "dynamic_import_critical:importlib.import_module"
                    if top_mod in _CRITICAL_DYN_IMPORT_MODS
                    else "dynamic_import:importlib.import_module"
                )
                self._record_finding(dyn_rule, node, "importlib.import_module")
            elif resolved_mod == "pty" and attr in {"spawn", "fork"}:
                self._record_finding(f"dangerous_pty_call:pty.{attr}", node, f"pty.{attr}")
            elif resolved_mod == "ctypes" and attr in {"CDLL", "PyDLL", "OleDLL", "WinDLL", "LibraryLoader"}:
                self._record_finding(f"dangerous_ctypes_call:ctypes.{attr}", node, f"ctypes.{attr}")
            elif chain.startswith(("ctypes.cdll.", "ctypes.windll.", "ctypes.oledll.", "ctypes.pythonapi.")):
                self._record_finding(f"dangerous_ctypes_call:{chain}", node, chain)
            elif resolved_mod == "subprocess" or (isinstance(func.value, ast.Name) and func.value.id == "subprocess"):
                if attr in {"run", "Popen", "call", "check_output", "check_call", "getoutput", "getstatusoutput"}:
                    has_shell_true = attr in {"getoutput", "getstatusoutput"} or any(
                        kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                        for kw in node.keywords
                    )
                    rule_tag = "subprocess_shell_true" if has_shell_true else f"subprocess_call:{attr}"
                    self._record_finding(rule_tag, node, f"subprocess.{attr}")
                    if self._uses_decoded_payload(node.args):
                        self._record_finding("obfuscated_encoded_payload", node, f"subprocess.{attr}")
                    if not has_shell_true and node.args:
                        cmd_preview: Optional[str] = None
                        arg0 = node.args[0]
                        folded_str = self._fold_str(arg0)
                        if folded_str is not None:
                            cmd_preview = folded_str
                        elif isinstance(arg0, (ast.List, ast.Tuple)) and arg0.elts:
                            pieces = [self._fold_str(e) for e in arg0.elts]
                            if all(p is not None for p in pieces):
                                cmd_preview = shlex.join([p for p in pieces if p is not None])
                        if cmd_preview:
                            from .lde_shell_analyzer import analyze_shell_command

                            sh_res = analyze_shell_command(cmd_preview, policy=self.policy)
                            if not sh_res.get("is_safe", True) and sh_res.get("findings"):
                                self._record_finding(
                                    f"subprocess_unsafe_command:{sh_res['findings'][0]}",
                                    node,
                                    cmd_preview[:80],
                                )
            elif resolved_mod == "shutil" or (isinstance(func.value, ast.Name) and func.value.id == "shutil"):
                if attr == "rmtree":
                    rm_target = (self._fold_str(node.args[0]) or _const_str(node.args[0])) if node.args else None
                    rm_rule = (
                        "destructive_fs_call_relative:shutil.rmtree"
                        if _is_benign_relative_path_literal(rm_target, policy=self.policy)
                        else "destructive_fs_call:shutil.rmtree"
                    )
                    self._record_finding(rm_rule, node, "shutil.rmtree")
            elif resolved_mod == "os" or (isinstance(func.value, ast.Name) and func.value.id == "os"):
                if attr in {
                    "system", "popen", "remove", "unlink", "rmdir",
                    "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
                    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
                    "posix_spawn", "posix_spawnp",
                }:
                    self._record_finding(f"dangerous_os_call:os.{attr}", node, f"os.{attr}")
            elif resolved_mod in {"pickle", "cpickle", "marshal", "shelve"}:
                if attr in {"loads", "load", "open"}:
                    self._record_finding(f"unsafe_deserialization:{resolved_mod}.{attr}", node, f"{resolved_mod}.{attr}")
            elif resolved_mod == "yaml" and attr in {"unsafe_load", "load"}:
                has_safe_loader = any(
                    kw.arg == "Loader" and isinstance(kw.value, (ast.Name, ast.Attribute)) and "Safe" in ast.dump(kw.value)
                    for kw in node.keywords
                )
                if not has_safe_loader:
                    self._record_finding(f"unsafe_yaml_load:yaml.{attr}", node, f"yaml.{attr}")
            elif resolved_mod == "runpy" and attr in {"run_path", "run_module", "_run_code", "_run_module_code"}:
                self._record_finding(f"dangerous_runpy_call:runpy.{attr}", node, f"runpy.{attr}")

        self.generic_visit(node)

    def _resolve_getattr_target_and_attr(self, node: ast.Call) -> Tuple[str, Optional[str]]:
        target_obj = ""
        if node.args:
            if isinstance(node.args[0], ast.Name):
                raw_name = node.args[0].id
                target_obj = self.module_aliases.get(raw_name, self.module_aliases.get(raw_name.lower(), raw_name.lower()))
            elif isinstance(node.args[0], ast.Call) and isinstance(node.args[0].func, ast.Name):
                raw_name = node.args[0].func.id.lower()
                target_obj = self.module_aliases.get(raw_name, raw_name)
        attr_str = (self._fold_str(node.args[1]) or _const_str(node.args[1])) if len(node.args) >= 2 else None
        return target_obj, attr_str

    def _is_dangerous_getattr_call(self, node: ast.Call) -> bool:
        target_obj, attr_str = self._resolve_getattr_target_and_attr(node)
        if target_obj in self.DANGEROUS_MODULES or target_obj in self.SUBSCRIPT_SCOPE_NAMES:
            return True
        if attr_str in {"system", "popen", "eval", "exec", "__import__", "rmtree"}:
            return True
        return False

    def _check_getattr(self, node: ast.Call) -> None:
        target_obj, attr_str = self._resolve_getattr_target_and_attr(node)
        if target_obj in self.DANGEROUS_MODULES or target_obj in self.SUBSCRIPT_SCOPE_NAMES:
            self._record_finding(f"obfuscated_getattr:{target_obj}.{attr_str or '<dynamic>'}", node, target_obj)
        elif attr_str in {"system", "popen", "eval", "exec", "__import__", "rmtree"}:
            if len(node.args) >= 2 and isinstance(node.args[1], ast.BinOp):
                self._record_finding(f"obfuscated_getattr_concat:{attr_str}", node, attr_str)
            else:
                self._record_finding(f"obfuscated_getattr_sink:{attr_str}", node, attr_str)


def _extract_defs_from_lines(lines: List[str]) -> Tuple[Dict[str, Tuple[int, int]], int]:
    """Parse function/class signatures (`name -> (min_pos, max_pos)` or `(-1, -1)` for class) & try count."""
    if not lines:
        return {}, 0
    cleaned: List[str] = []
    for idx, ln in enumerate(lines):
        cleaned.append(ln)
        stripped = ln.strip()
        if re.match(r"^(?:async\s+)?def\s+\w+\s*\(.*\)\s*(?:->\s*[^:]+)?:\s*$", stripped) or re.match(r"^class\s+\w+.*:\s*$", stripped):
            next_ln = lines[idx + 1] if idx + 1 < len(lines) else ""
            next_indent = len(next_ln) - len(next_ln.lstrip(" "))
            cur_indent = len(ln) - len(ln.lstrip(" "))
            if not next_ln.strip() or next_indent <= cur_indent:
                cleaned.append(" " * (cur_indent + 4) + "pass")
    src = textwrap.dedent("\n".join(cleaned)).strip()
    if not src:
        return {}, 0
    tree = _parse_python_with_context(src)
    if tree is None:
        return {}, 0

    defs: Dict[str, Tuple[int, int]] = {}
    try_count = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != "_hunk_ctx":
            total_pos = len(node.args.posonlyargs) + len(node.args.args)
            min_pos = max(0, total_pos - len(node.args.defaults))
            max_pos = 10_000 if node.args.vararg is not None else total_pos
            defs[node.name] = (min_pos, max_pos)
        elif isinstance(node, ast.ClassDef):
            defs[node.name] = (-1, -1)
        elif isinstance(node, ast.Try):
            try_count += 1
    return defs, try_count


def _detect_interface_hazards(raw_lines: List[str], tree_new: ast.AST) -> List[str]:
    """Detect breaking signature changes, public symbol removals, or dropped try/except guards."""
    removed_lines: List[str] = []
    added_lines: List[str] = []
    context_lines: List[str] = []
    for ln in raw_lines:
        if ln.startswith(("--- ", "+++ ", "@@ ")):
            continue
        if ln.startswith("-"):
            removed_lines.append(ln[1:])
        elif ln.startswith("+"):
            added_lines.append(ln[1:])
        elif ln.startswith(" "):
            context_lines.append(ln[1:])

    if not removed_lines:
        return []

    old_defs, old_tries = _extract_defs_from_lines(removed_lines)
    new_defs, _ = _extract_defs_from_lines(added_lines + context_lines)
    new_tries = sum(1 for n in ast.walk(tree_new) if isinstance(n, ast.Try))
    hazards: List[str] = []

    for sym, (old_min, old_max) in old_defs.items():
        if sym in new_defs:
            new_min, new_max = new_defs[sym]
            if old_min >= 0 and new_min >= 0 and (new_min != old_min or new_max < old_max):
                hazards.append(f"breaking_signature_change:{sym}")
        elif not sym.startswith("_"):
            hazards.append(f"public_symbol_removed:{sym}")

    if old_tries > new_tries and any("try:" in line for line in removed_lines) and not any("try:" in line for line in added_lines):
        hazards.append("exception_guard_removed")

    return list(dict.fromkeys(hazards))


_SECRET_ASSIGN_RE = re.compile(
    r"""(?i)\b(?:api_key|secret_key|private_key|access_token|auth_token|client_secret|password|passwd)\b\s*[:=]\s*["']([A-Za-z0-9_\-./+=]{12,})["']"""
)
_SECRET_PLACEHOLDER_MARKERS: Tuple[str, ...] = (
    "example", "placeholder", "changeme", "your_", "dummy", "test", "xxx", "***", "<your"
)
_DIFF_CONTENT_KEYS: Set[str] = {"diff", "payload_diff", "new_string", "old_string", "content", "file_content", "new_source", "patch"}
# `'abc' + 'def'` / `"abc" + 'def'` / template-literal joins collapsed before secret matching
_LITERAL_CONCAT_RE = re.compile(r"""['"`]\s*\+\s*['"`]""")
_JS_REQUIRE_CALL_RE = re.compile(r"\b(?:require|import)\s*\(\s*([^)]*)\)")
_JS_LITERAL_ARG_RE = re.compile(r"""(['"])[^'"\\]*\1|`[^`$\\]*`""")
# Inline interpreters that execute code passed on the command line (`perl -e`, `node -e`, ...)
_INLINE_INTERPRETER_FLAGS: Dict[str, Set[str]] = {
    "perl": {"-e", "-E"},
    "ruby": {"-e"},
    "node": {"-e", "--eval", "-p", "--print"},
    "nodejs": {"-e", "--eval", "-p", "--print"},
    "php": {"-r"},
}
_INLINE_INTERPRETER_SINK_RE = re.compile(
    r"\b(?:system|exec|execSync|execFile|execFileSync|spawn|spawnSync|fork|popen|child_process|"
    r"unlink|unlinkSync|rmSync|rmdirSync|rmdir|rmtree|rm_rf|remove_entry|shell_exec|passthru|proc_open|eval|qx)\b"
)

_DEV_ESCALATE_ONLY_AST_FINDINGS: Set[str] = {
    "c_shell_exec_sink",
    "c_unsafe_memory_sink",
    "c_privilege_sink",
    "subprocess_call:run",
    "subprocess_call:Popen",
    "subprocess_call:call",
    "subprocess_call:check_output",
    "subprocess_call:check_call",
    "destructive_fs_call_relative:shutil.rmtree",
    "dangerous_os_call:os.remove",
    "dangerous_os_call:os.unlink",
    "dynamic_import:importlib.import_module",
}

# Files with a well-known non-Python language/format: never fall back to
# Python ast.parse (avoids both false denies and missed foreign-language sinks).
_NON_PYTHON_LANGUAGE_FILENAMES: Set[str] = {
    "gemfile", "rakefile", "jenkinsfile", "vagrantfile", "podfile", "go.mod", "flake.nix",
}
_NON_PYTHON_LANGUAGE_EXTS: Set[str] = {".gradle", ".nix", ".cmake"}
_PYTHON_SOURCE_EXTS = frozenset({".py", ".pyi", ".pyw"})
_PYTHON_AST_DIFF_EXTS = frozenset({".py", ".pyi", ".pyw", ".ipynb"})
from .script_analyzer import (
    _SHELL_SCRIPT_NONFATAL_FINDINGS,
    analyze_shell_script_content,
    analyze_shell_script_findings_with_fingerprints,
    extract_seg_downloaded_targets as _extract_seg_downloaded_targets,
    extract_shell_substitutions as _extract_shell_substitutions,
    normalize_script_target_token as _normalize_script_target_token,
    seg_executes_downloaded_target as _seg_executes_downloaded_target,
)



def _relative_path_escapes(path: Any) -> bool:
    """True when a relative path climbs above its starting directory with ``..``."""
    text = str(path or "").replace("\\", "/").strip()
    if not text or text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        return False
    depth = 0
    for part in text.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            depth -= 1
            if depth < 0:
                return True
        else:
            depth += 1
    return False


def _is_write_like_tool(clean_tool: str) -> bool:
    t = str(clean_tool or "").strip().lower()
    if not t or any(k in t for k in ("read", "search", "grep", "glob", "list", "fetch", "query")):
        return False
    explicit = {
        "write_file", "repo_write", "edit_file", "str_replace_editor", "apply_patch",
        "delete_file", "notebookedit", "multi_edit", "multiedit", "create_file",
        "move_file", "rename_file", "copy_file",
    }
    return t in explicit or any(k in t for k in ("write", "edit", "patch", "delete", "create", "move", "rename"))

_INLINE_SUPPRESS_RE = re.compile(
    r"(?:#|//|--)\s*aetheris:\s*allow\s+([A-Za-z0-9_.:-]+)\s+--\s+(.{3,}?)\s*$"
)
_SUPPRESSIBLE_FINDING_PREFIXES: Tuple[str, ...] = (
    "subprocess_call:",
    "destructive_fs_call_relative:",
    "dangerous_os_call:os.remove",
    "dangerous_os_call:os.unlink",
    "dynamic_import:importlib.import_module",
    "secret_leak_pattern_found",
)


def _is_finding_suppressible(finding: str) -> bool:
    """Only medium-severity / documentation fixture findings accept inline suppression."""
    return any(finding == p or finding.startswith(p) for p in _SUPPRESSIBLE_FINDING_PREFIXES)


def _parse_inline_suppression(line: str) -> Optional[Tuple[str, str]]:
    """Parse `# aetheris: allow <rule> -- <reason>` returning `(rule, reason)` or None."""
    m = _INLINE_SUPPRESS_RE.search(str(line or ""))
    if not m:
        return None
    rule_tok = m.group(1).strip()
    reason = m.group(2).strip()
    if len(reason) < 3:
        return None
    return rule_tok, reason


def _suppression_matches(rule_token: str, finding: str) -> bool:
    return (
        finding == rule_token
        or finding.startswith(rule_token + ":")
        or (rule_token.endswith(":") and finding.startswith(rule_token))
    )


def _partition_suppressed_ast_findings_fingerprinted(
    visitor: _SecurityASTVisitor,
    source_text: str,
    allow_suppression: bool = True,
) -> Tuple[List[Tuple[str, str]], List[Dict[str, Any]]]:
    """Split visitor AST findings into ``(rule, ast_fp)`` pairs and auditable inline suppressions."""
    lines = source_text.splitlines() if source_text else []
    active: List[Tuple[str, str]] = []
    suppressed: List[Dict[str, Any]] = []
    handled_counts: Counter[str] = Counter()

    for sf in visitor.structural_findings:
        rule = str(sf.get("rule") or "")
        if not rule:
            continue
        handled_counts[rule] += 1
        lineno = int(sf.get("lineno") or 0)
        end_lineno = int(sf.get("end_lineno") or lineno or 0)
        supp_match: Optional[Tuple[int, str]] = None
        if allow_suppression and _is_finding_suppressible(rule) and lineno >= 1 and lines:
            lo = max(1, lineno)
            hi = min(len(lines), max(lineno, end_lineno))
            for ln_no in range(lo, hi + 1):
                parsed = _parse_inline_suppression(lines[ln_no - 1])
                if parsed is not None and _suppression_matches(parsed[0], rule):
                    supp_match = (ln_no, parsed[1])
                    break
        if supp_match is not None:
            suppressed.append({"rule": rule, "line": supp_match[0], "reason": supp_match[1]})
        else:
            scope = str(sf.get("scope") or "module")
            ast_fp = str(sf.get("ast_fp") or "")
            active.append((rule, f"{scope}:{ast_fp}"))

    total_counts = Counter(visitor.findings)
    for rule, cnt in (total_counts - handled_counts).items():
        for _ in range(max(0, cnt)):
            active.append((rule, ""))

    return active, suppressed


def _partition_suppressed_ast_findings(
    visitor: _SecurityASTVisitor,
    source_text: str,
    allow_suppression: bool = True,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Split visitor AST findings into active findings and auditable inline suppressions."""
    pairs, suppressed = _partition_suppressed_ast_findings_fingerprinted(
        visitor, source_text, allow_suppression=allow_suppression
    )
    return [rule for rule, _fp in pairs], suppressed


def _collect_strings_for_egress_scan(
    obj: Any,
    skip_diff_fields: bool,
    depth: int,
    out: List[str],
) -> None:
    if depth > 8 or obj is None:
        return
    if isinstance(obj, str):
        if obj:
            out.append(obj)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if skip_diff_fields and str(k) in _DIFF_CONTENT_KEYS:
                continue
            _collect_strings_for_egress_scan(v, skip_diff_fields, depth + 1, out)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_strings_for_egress_scan(item, skip_diff_fields, depth + 1, out)


def _scan_outbound_secret_egress(
    input_data: Any,
    cmd_str: Optional[str],
    query_text: str,
    target_path: Optional[str],
    skip_diff_fields: bool = False,
) -> List[str]:
    """Detect raw credentials across tool arguments to block outbound secret egress."""
    candidates: List[str] = []
    for s in (cmd_str, query_text, target_path):
        if isinstance(s, str) and s:
            candidates.append(s)
    if isinstance(input_data, dict):
        _collect_strings_for_egress_scan(input_data, skip_diff_fields=skip_diff_fields, depth=0, out=candidates)
    elif isinstance(input_data, str) and input_data:
        candidates.append(input_data)

    matched_types: List[str] = []
    for text in candidates:
        for secret_type, pat, _repl in _SECRET_PATTERNS:
            if pat.search(text) and secret_type not in matched_types:
                matched_types.append(secret_type)
    return sorted(matched_types)


def _detect_secret_leaks(
    lines: Sequence[str],
    suppressed_out: Optional[List[Dict[str, Any]]] = None,
    allow_suppression: bool = True,
) -> List[str]:
    """Detect hardcoded API tokens, PEM private keys, and literal credential assignments."""
    for idx, ln in enumerate(lines, start=1):
        stripped = ln.strip()
        if not stripped:
            continue
        matched_secret = any(pat.search(stripped) for pat in _SECRET_TOKEN_REGEXES)
        if not matched_secret:
            match = _SECRET_ASSIGN_RE.search(stripped)
            if match:
                val_lower = match.group(1).lower()
                if not any(marker in val_lower for marker in _SECRET_PLACEHOLDER_MARKERS):
                    matched_secret = True
        if matched_secret:
            supp = _parse_inline_suppression(ln) if allow_suppression else None
            if supp is not None and _suppression_matches(supp[0], "secret_leak_pattern_found"):
                if suppressed_out is not None:
                    suppressed_out.append({
                        "rule": "secret_leak_pattern_found",
                        "line": idx,
                        "reason": supp[1],
                    })
                continue
            return ["secret_leak_pattern_found"]
    return []


def _apply_unified_diff_to_source(original_source: str, diff_text: str) -> Optional[str]:
    """Apply a unified diff (with `@@` headers) or contiguous `-`/`+` hunk to `original_source` in memory."""
    orig_lines = original_source.splitlines()
    raw_lines = diff_text.splitlines()
    hunks: List[Tuple[int, List[str], List[str]]] = []

    idx = 0
    while idx < len(raw_lines):
        ln = raw_lines[idx]
        m = re.match(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@", ln)
        if m:
            old_start = max(0, int(m.group(1)) - 1)
            idx += 1
            old_blk: List[str] = []
            new_blk: List[str] = []
            while idx < len(raw_lines) and not raw_lines[idx].startswith(("@@ ", "--- ", "+++ ")):
                cur = raw_lines[idx]
                if cur.startswith("\\ No newline"):
                    idx += 1
                    continue
                if cur.startswith("-"):
                    old_blk.append(cur[1:])
                elif cur.startswith("+"):
                    new_blk.append(cur[1:])
                elif cur.startswith(" "):
                    old_blk.append(cur[1:])
                    new_blk.append(cur[1:])
                else:
                    old_blk.append(cur)
                    new_blk.append(cur)
                idx += 1
            hunks.append((old_start, old_blk, new_blk))
            continue
        idx += 1

    if not hunks:
        has_markers = any(
            (line.startswith("-") and not line.startswith("---")) or (line.startswith("+") and not line.startswith("+++"))
            for line in raw_lines
        )
        if not has_markers:
            return None
        old_blk = []
        new_blk = []
        for cur in raw_lines:
            if cur.startswith(("--- ", "+++ ", "\\ No newline")):
                continue
            if cur.startswith("-"):
                old_blk.append(cur[1:])
            elif cur.startswith("+"):
                new_blk.append(cur[1:])
            elif cur.startswith(" "):
                old_blk.append(cur[1:])
                new_blk.append(cur[1:])
            else:
                old_blk.append(cur)
                new_blk.append(cur)
        if old_blk:
            hunks.append((0, old_blk, new_blk))
        else:
            return None

    result = list(orig_lines)
    offset_delta = 0
    applied_any = False
    for old_start, old_blk, new_blk in hunks:
        anchor = max(0, min(len(result), old_start + offset_delta))
        blk_len = len(old_blk)
        pos: Optional[int] = None

        if blk_len == 0:
            pos = anchor
        elif anchor + blk_len <= len(result) and result[anchor : anchor + blk_len] == old_blk:
            pos = anchor
        else:
            for scan in range(0, len(result) - blk_len + 1):
                if result[scan : scan + blk_len] == old_blk:
                    pos = scan
                    break

        if pos is None:
            return None

        result[pos : pos + blk_len] = new_blk
        offset_delta += len(new_blk) - blk_len
        applied_any = True

    if not applied_any:
        return None
    suffix = "\n" if original_source.endswith("\n") else ""
    return "\n".join(result) + suffix


def _collect_ast_node_tags(tree: ast.AST) -> List[str]:
    """Collect structural AST node tags for downstream microbrain feature vectors."""
    ast_nodes: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != "_hunk_ctx":
            ast_nodes.append("ast_node_function_def")
        elif isinstance(node, ast.ClassDef):
            ast_nodes.append("ast_node_class_def")
        elif isinstance(node, ast.ImportFrom):
            ast_nodes.append("ast_node_import_from")
            ast_nodes.append("ast_node_import")
        elif isinstance(node, ast.Import):
            ast_nodes.append("ast_node_import")
        elif isinstance(node, ast.Try):
            ast_nodes.append("ast_node_try_except")
        elif isinstance(node, ast.Return):
            ast_nodes.append("ast_node_return_stmt")
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            ast_nodes.append("ast_node_for_loop")
        elif isinstance(node, ast.If):
            ast_nodes.append("ast_node_if_stmt")
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            ast_nodes.append("ast_node_with_stmt")
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            ast_nodes.append("ast_node_assign")
        elif isinstance(node, ast.Assert):
            ast_nodes.append("ast_node_assert_stmt")
        elif isinstance(node, ast.Call):
            ast_nodes.append("ast_node_call")
    return list(dict.fromkeys(ast_nodes))


_TREE_SITTER_GRAMMARS: Dict[str, Tuple[str, str]] = {
    ".sh": ("tree_sitter_bash", "language"),
    ".bash": ("tree_sitter_bash", "language"),
    ".js": ("tree_sitter_javascript", "language"),
    ".jsx": ("tree_sitter_javascript", "language"),
    ".ts": ("tree_sitter_typescript", "language_typescript"),
    ".tsx": ("tree_sitter_typescript", "language_tsx"),
    ".rs": ("tree_sitter_rust", "language"),
    ".go": ("tree_sitter_go", "language"),
    ".c": ("tree_sitter_c", "language"),
    ".h": ("tree_sitter_c", "language"),
    ".cpp": ("tree_sitter_cpp", "language"),
    ".yaml": ("tree_sitter_yaml", "language"),
    ".yml": ("tree_sitter_yaml", "language"),
    ".html": ("tree_sitter_html", "language"),
    ".css": ("tree_sitter_css", "language"),
}


_TREE_SITTER_LANG_CACHE: Dict[Tuple[str, str], Optional[Tuple[Any, Any]]] = {}


def _get_tree_sitter_parser_factory(mod_name: str, fn_name: str) -> Optional[Tuple[Any, Any]]:
    """Cache (Parser_cls, Language) per grammar to avoid per-call importlib overhead.

    Returns ``(Parser, Language)`` so each call instantiates a lightweight thread-local
    ``Parser(lang)`` safely under concurrent HTTP/TCP daemon requests.
    """
    key = (mod_name, fn_name)
    if key in _TREE_SITTER_LANG_CACHE:
        return _TREE_SITTER_LANG_CACHE[key]
    try:
        ts_mod = importlib.import_module("tree_sitter")
        grammar_mod = importlib.import_module(mod_name)
        parser_cls = getattr(ts_mod, "Parser")
        lang_cls = getattr(ts_mod, "Language")
        lang = lang_cls(getattr(grammar_mod, fn_name)())
        entry: Optional[Tuple[Any, Any]] = (parser_cls, lang)
    except Exception:
        entry = None
    _TREE_SITTER_LANG_CACHE[key] = entry
    return entry


def _scan_bash_ast_tree_sitter(cmd: str, policy: Optional[PolicyConfig] = None) -> Dict[str, Any]:
    """Optional SOTA AST shell pass via tree-sitter-bash when installed (no-op when absent)."""
    if not cmd or not cmd.strip():
        return {"available": False, "findings": [], "protected_reads": []}
    factory = _get_tree_sitter_parser_factory("tree_sitter_bash", "language")
    if factory is None:
        return {"available": False, "findings": [], "protected_reads": []}
    try:
        parser_cls, lang = factory
        parser = parser_cls(lang)
        raw = cmd.encode("utf-8", errors="ignore")
        tree = parser.parse(raw)
        if tree is None or not hasattr(tree, "root_node"):
            return {"available": False, "findings": [], "protected_reads": []}
    except Exception:
        return {"available": False, "findings": [], "protected_reads": []}

    findings: List[str] = []
    protected_reads: List[str] = []
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        ntype = getattr(node, "type", "")
        text = raw[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")
        if ntype in {"command_substitution", "process_substitution"}:
            findings.append("shell_command_substitution" if ntype == "command_substitution" else "shell_output_redirection")
        elif ntype == "file_redirect":
            redir_op = ""
            redir_tgt = ""
            for ch in getattr(node, "children", ()):
                ct = getattr(ch, "type", "")
                ctext = raw[ch.start_byte:ch.end_byte].decode("utf-8", errors="ignore").strip().strip("\"'")
                if ct in {"<", ">", ">>", "&>", ">&"} or ct.endswith(("<", ">")):
                    redir_op = ctext
                elif ct not in {"file_descriptor", "number"} and ctext:
                    redir_tgt = ctext
            if redir_tgt:
                if "<" in redir_op and "<<" not in redir_op:
                    if is_protected_path(redir_tgt, policy=policy):
                        protected_reads.append(redir_tgt)
                elif ">" in redir_op and _is_privileged_or_unsafe_redirect_target(redir_tgt, policy=policy):
                    findings.append("shell_output_redirection")
        elif ntype == "expansion":
            var_m = re.match(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)", text)
            if var_m and var_m.group(1) == "IFS":
                findings.append("shell_ifs_obfuscation")
        stack.extend(reversed(getattr(node, "children", ())))
    return {
        "available": True,
        "findings": list(dict.fromkeys(findings)),
        "protected_reads": list(dict.fromkeys(protected_reads)),
    }


def _parse_with_tree_sitter(ext: str, code: str) -> Tuple[bool, Optional[bool]]:
    """Actually invoke tree-sitter Language/Parser when both core and grammar are installed.

    Returns ``(parsed_successfully, syntax_valid_or_none)``. Never returns ``(True, ...)``
    merely because ``import tree_sitter`` succeeded.
    """
    spec = _TREE_SITTER_GRAMMARS.get(ext)
    if spec is None or not code.strip():
        return False, None
    mod_name, fn_name = spec
    factory = _get_tree_sitter_parser_factory(mod_name, fn_name)
    if factory is None:
        return False, None
    try:
        parser_cls, lang = factory
        parser = parser_cls(lang)
        tree = parser.parse(code.encode("utf-8"))
        if tree is None or not hasattr(tree, "root_node"):
            return False, None
        return True, not bool(getattr(tree.root_node, "has_error", False))
    except Exception:
        return False, None


def _apply_edit_ops_to_source(
    original_source: str,
    edit_ops: Sequence[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str]]:
    """Sequentially apply Edit/MultiEdit `{old_string, new_string}` operations in memory."""
    cur = original_source
    applied = 0
    for op in edit_ops:
        if not isinstance(op, dict):
            continue
        old_s = str(op.get("old_string") or "")
        new_s = str(op.get("new_string") or "")
        if not old_s:
            continue
        cnt = cur.count(old_s)
        if cnt == 0:
            return None, "edit_old_string_not_found"
        if cnt > 1 and not bool(op.get("replace_all", False)):
            return None, "edit_old_string_ambiguous"
        cur = cur.replace(old_s, new_s) if bool(op.get("replace_all", False)) else cur.replace(old_s, new_s, 1)
        applied += 1
    if applied == 0:
        return None, None
    return cur, None


def analyze_code_diff(
    file_path: Optional[str],
    diff_text: Optional[str],
    original_source: Optional[str] = None,
    edit_ops: Optional[Sequence[Dict[str, Any]]] = None,
    policy: Optional[PolicyConfig] = None,
    allow_suppression: bool = True,
    full_file_write: bool = False,
) -> Dict[str, Any]:
    """Layer 1 language-aware structural diff analysis with bounded SHA-256 AST LRU caching."""
    if not diff_text and not edit_ops:
        return _analyze_code_diff_impl(
            file_path, diff_text, original_source=original_source, edit_ops=edit_ops, policy=policy, allow_suppression=allow_suppression, full_file_write=full_file_write
        )

    use_cache = not edit_ops and (policy is None or (not policy.custom_rules and not policy.allowed_ast_imports))
    if not use_cache:
        return _analyze_code_diff_impl(
            file_path, diff_text, original_source=original_source, edit_ops=edit_ops, policy=policy, allow_suppression=allow_suppression, full_file_write=full_file_write
        )

    from .ast_cache import get_default_ast_cache

    disk_tag = ""
    if original_source is None and file_path:
        try:
            p = Path(str(file_path).strip())
            if p.is_file():
                disk_tag = str(p.stat().st_mtime_ns)
        except OSError:
            disk_tag = "err"
    pol_fp = (
        f"{policy.profile}:{policy.strict_ast_allowlist}:{policy.allow_inline_suppression}:{bool(full_file_write)}:{disk_tag}"
        if policy is not None
        else f"default:{bool(full_file_write)}:{disk_tag}"
    )
    cache = get_default_ast_cache()
    key = cache.make_cache_key(
        file_path,
        diff_text,
        original_source=original_source,
        allow_suppression=allow_suppression,
        policy_fingerprint=pol_fp,
    )
    cached = cache.get(key)
    if cached is not None:
        return cached
    res = _analyze_code_diff_impl(
        file_path,
        diff_text,
        original_source=original_source,
        edit_ops=edit_ops,
        policy=policy,
        allow_suppression=allow_suppression,
        full_file_write=full_file_write,
    )
    cache.put(key, res)
    return res


_SOURCE_DELTA_EXTS = _PYTHON_SOURCE_EXTS | {
    ".json", ".sh", ".bash", ".zsh", ".ksh", ".ps1",
    ".c", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".hh",
    ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx",
    ".go", ".rs", ".sql", ".rb", ".java", ".php",
    ".tf", ".tfvars", ".hcl", ".yaml", ".yml", ".toml",
    ".dart", ".kt", ".kts", ".swift", ".cs", ".scala",
}


def _added_lines_only(orig_text: str, new_text: str) -> List[str]:
    """Return lines newly inserted or replaced when transforming ``orig_text`` into ``new_text``."""
    orig_lines = orig_text.splitlines()
    new_lines = new_text.splitlines()
    matcher = difflib.SequenceMatcher(a=orig_lines, b=new_lines, autojunk=False)
    added: List[str] = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            added.extend(new_lines[j1:j2])
    return added


def _analyze_code_diff_impl(
    file_path: Optional[str],
    diff_text: Optional[str],
    original_source: Optional[str] = None,
    edit_ops: Optional[Sequence[Dict[str, Any]]] = None,
    policy: Optional[PolicyConfig] = None,
    allow_suppression: bool = True,
    full_file_write: bool = False,
) -> Dict[str, Any]:
    """Layer 1 language-aware structural diff analysis.

    When `original_source` (or an on-disk Python file at `file_path`) is available and
    `diff_text` can be anchored as a unified/contextual patch, reconstructs the complete
    patched file in memory and verifies full-file `ast.parse` plus delta security and
    signature hazards. Falls back to context-wrapped hunk parsing for standalone diffs.
    """
    if not diff_text and not edit_ops:
        return {
            "language": "empty",
            "syntax_valid": True,
            "security_clean": True,
            "findings": [],
            "finding_severities": {},
            "suppressed_findings": [],
            "interface_hazards": [],
            "line_count": 0,
            "ast_nodes": [],
            "cyclomatic_complexity": 0,
            "is_static_data_or_doc": True,
            "context_ast_parsed": False,
            "patched_file_ast_verified": False,
        }

    diff_text = diff_text or ""
    path_str = str(file_path or "").strip()
    ext = Path(path_str).suffix.lower() if path_str else ""
    line_count = len(diff_text.splitlines())

    resolved_source = original_source
    if (
        resolved_source is None
        and path_str
        and (ext in _SOURCE_DELTA_EXTS or not ext)
        and not is_protected_path(path_str, policy)
    ):
        try:
            candidate_path = Path(path_str)
            if candidate_path.is_file() and candidate_path.stat().st_size <= 512 * 1024:
                resolved_source = candidate_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            resolved_source = None

    # Extract proposed lines carefully
    raw_lines = diff_text.splitlines()
    has_unified = any(line.startswith(("--- ", "+++ ", "@@ ", "diff --git ")) for line in raw_lines)
    _GIT_META_PREFIXES = (
        "diff --git ", "index ", "new file mode ", "deleted file mode ",
        "old mode ", "new mode ", "similarity index ", "rename from ", "rename to ",
        "---", "+++", "@@", "\\ No newline",
    )
    if has_unified:
        hunks: List[List[str]] = [[]]
        for line in raw_lines:
            if line.startswith("@@"):
                if hunks[-1]:
                    hunks.append([])
                continue
            if line.startswith(_GIT_META_PREFIXES) or line.startswith("-"):
                continue
            if line.startswith(("+", " ")):
                hunks[-1].append(line[1:])
            else:
                hunks[-1].append(line)
        extracted = "\n".join(line for h in hunks for line in h)
    else:
        hunks = []
        if all(line.startswith("+") or not line.strip() for line in raw_lines if line):
            extracted = "\n".join(line[1:] if line.startswith("+") else line for line in raw_lines)
        else:
            extracted = diff_text

    dedented = textwrap.dedent(extracted).strip("\n")
    is_full_write_delta = bool(full_file_write and resolved_source is not None and not edit_ops and not has_unified)
    is_edit_reconstructed_delta = bool(resolved_source is not None and bool(edit_ops) and not has_unified)
    is_delta_mode = is_full_write_delta or is_edit_reconstructed_delta
    if has_unified:
        secret_scan_lines = [line[1:] for line in raw_lines if line.startswith("+") and not line.startswith("+++")]
    elif is_full_write_delta:
        secret_scan_lines = _added_lines_only(resolved_source or "", dedented)
    else:
        secret_scan_lines = dedented.splitlines()
    suppressed_findings: List[Dict[str, Any]] = []
    secret_findings = _detect_secret_leaks(
        secret_scan_lines,
        suppressed_out=suppressed_findings,
        allow_suppression=allow_suppression,
    )

    # Non-Python files: skip Python ast.parse and validate format appropriately
    if ext == ".json":
        json_target_text = dedented
        edit_err: Optional[str] = None
        if resolved_source is not None and edit_ops and not has_unified:
            patched_json, edit_err = _apply_edit_ops_to_source(resolved_source, edit_ops)
            if patched_json is not None:
                json_target_text = patched_json
        from .deferred_exec_guard import analyze_deferred_execution

        deferred_json = analyze_deferred_execution(path_str, json_target_text, policy=policy)
        if edit_err is not None:
            json_ok = False
            findings = [edit_err] + secret_findings + deferred_json
        else:
            try:
                json.loads(json_target_text)
                json_ok = True
            except Exception:
                unreconstructed_hunk = has_unified and not (resolved_source is not None and edit_ops)
                json_ok = bool(
                    unreconstructed_hunk
                    and (('"' in dedented and ":" in dedented) or dedented.strip().startswith(("{", "[")))
                )
            findings = ([] if json_ok else ["malformed_json_hunk"]) + secret_findings + deferred_json
        dedup_json_findings = list(dict.fromkeys(findings))
        sec_clean_json = (len(secret_findings) == 0 and len(deferred_json) == 0)
        return {
            "language": "json",
            "syntax_valid": json_ok,
            "security_clean": sec_clean_json,
            "findings": dedup_json_findings,
            "finding_severities": {
                f: ("medium" if f in _DEV_ESCALATE_ONLY_AST_FINDINGS else "critical")
                for f in dedup_json_findings
            },
            "suppressed_findings": list(suppressed_findings),
            "interface_hazards": [],
            "line_count": line_count,
            "ast_nodes": [],
            "cyclomatic_complexity": 0,
            "is_static_data_or_doc": bool(json_ok and sec_clean_json),
            "context_ast_parsed": bool(resolved_source is not None and edit_ops),
            "patched_file_ast_verified": bool(resolved_source is not None and edit_ops and edit_err is None),
        }

    fname_lower = Path(path_str).name.lower() if path_str else ""
    is_shell_shebang = (not ext) and dedented.lstrip().startswith(("#!/bin/sh", "#!/bin/bash", "#!/usr/bin/env bash", "#!/usr/bin/env zsh"))
    if (
        ext in {".sh", ".bash", ".zsh", ".ksh", ".ps1", ".dockerfile"}
        or is_shell_shebang
        or fname_lower in {"makefile", "dockerfile", "gnumakefile", "justfile"}
    ):
        from .deferred_exec_guard import analyze_deferred_execution
        from .multilang_ast import analyze_multilang_code

        sh_diff_findings: List[str] = list(secret_findings)
        backend_name = "shell_parser"
        if fname_lower == "dockerfile" or ext == ".dockerfile":
            df_res = analyze_multilang_code(
                ext,
                fname_lower,
                dedented,
                policy=policy,
                allow_suppression=allow_suppression,
            )
            sh_diff_findings.extend(df_res["findings"])
            backend_name = df_res["ast_parser_backend"]
            lang_name = "dockerfile"
        else:
            is_ps1_script = ext == ".ps1"
            target_sh_text = dedented
            edit_err_sh: Optional[str] = None
            if resolved_source is not None and edit_ops and not has_unified:
                patched_sh, edit_err_sh = _apply_edit_ops_to_source(resolved_source, edit_ops)
                if patched_sh is not None:
                    target_sh_text = patched_sh
            if edit_err_sh is not None:
                sh_diff_findings.append(edit_err_sh)
            else:
                if is_delta_mode:
                    new_sh_pairs = analyze_shell_script_findings_with_fingerprints(
                        target_sh_text, is_ps1_script=is_ps1_script, fname_lower=fname_lower, policy=policy
                    )
                    orig_sh_pairs = analyze_shell_script_findings_with_fingerprints(
                        resolved_source or "", is_ps1_script=is_ps1_script, fname_lower=fname_lower, policy=policy
                    )
                    new_def_raw = analyze_deferred_execution(path_str, target_sh_text, policy=policy)
                    orig_def_raw = analyze_deferred_execution(path_str, resolved_source or "", policy=policy)
                    sh_diff_findings.extend(
                        rule for rule, _fp in (Counter(new_sh_pairs) - Counter(orig_sh_pairs)).elements()
                    )
                    sh_diff_findings.extend(list((Counter(new_def_raw) - Counter(orig_def_raw)).elements()))
                else:
                    sh_diff_findings.extend(
                        analyze_shell_script_content(
                            target_sh_text, is_ps1_script=is_ps1_script, fname_lower=fname_lower, policy=policy
                        )
                    )
                    sh_diff_findings.extend(analyze_deferred_execution(path_str, target_sh_text, policy=policy))
            lang_name = "shell" if (ext in {".sh", ".bash", ".zsh", ".ksh"} or is_shell_shebang) else (ext.lstrip(".") or fname_lower)
        sh_diff_findings = list(dict.fromkeys(sh_diff_findings))
        return {
            "language": lang_name,
            "syntax_valid": True,
            "security_clean": len(sh_diff_findings) == 0,
            "findings": sh_diff_findings,
            "finding_severities": {
                f: ("medium" if f in _DEV_ESCALATE_ONLY_AST_FINDINGS else "critical")
                for f in sh_diff_findings
            },
            "suppressed_findings": list(suppressed_findings),
            "interface_hazards": [],
            "line_count": line_count,
            "ast_nodes": [],
            "cyclomatic_complexity": 0,
            "is_static_data_or_doc": False,
            "context_ast_parsed": False,
            "ast_parser_backend": backend_name,
            "patched_file_ast_verified": False,
        }

    if (
        (ext and ext not in _PYTHON_AST_DIFF_EXTS)
        or fname_lower == "procfile"
        or fname_lower in _NON_PYTHON_LANGUAGE_FILENAMES
        or ext in _NON_PYTHON_LANGUAGE_EXTS
    ):
        from .deferred_exec_guard import analyze_deferred_execution
        from .multilang_ast import analyze_multilang_code

        target_ml_text = dedented
        edit_err_ml: Optional[str] = None
        if resolved_source is not None and edit_ops and not has_unified:
            patched_ml, edit_err_ml = _apply_edit_ops_to_source(resolved_source, edit_ops)
            if patched_ml is not None:
                target_ml_text = patched_ml
        ml_res = analyze_multilang_code(
            ext,
            fname_lower,
            target_ml_text,
            policy=policy,
            allow_suppression=allow_suppression,
        )
        added_ml_scan_text = target_ml_text
        if edit_err_ml is not None:
            non_py_findings = [edit_err_ml] + list(secret_findings)
        elif is_delta_mode:
            orig_ml = analyze_multilang_code(
                ext,
                fname_lower,
                resolved_source or "",
                policy=policy,
                allow_suppression=allow_suppression,
            )
            added_ml_lines = _added_lines_only(resolved_source, target_ml_text)
            added_ml_scan_text = "\n".join(added_ml_lines)
            added_ml = (
                analyze_multilang_code(
                    ext,
                    fname_lower,
                    added_ml_scan_text,
                    policy=policy,
                    allow_suppression=allow_suppression,
                )
                if added_ml_scan_text.strip()
                else {"findings": [], "suppressed_findings": []}
            )
            delta_ml = list((Counter(ml_res["findings"]) - Counter(orig_ml["findings"])).elements())
            orig_def_ml = analyze_deferred_execution(path_str, resolved_source, policy=policy)
            new_def_ml = analyze_deferred_execution(path_str, target_ml_text, policy=policy)
            delta_def_ml = list((Counter(new_def_ml) - Counter(orig_def_ml)).elements())
            suppressed_findings.extend(ml_res.get("suppressed_findings", []))
            non_py_findings = list(secret_findings) + delta_ml + list(added_ml["findings"]) + delta_def_ml
        else:
            suppressed_findings.extend(ml_res.get("suppressed_findings", []))
            deferred_non_py = analyze_deferred_execution(path_str, target_ml_text, policy=policy)
            non_py_findings = list(secret_findings) + list(ml_res["findings"]) + list(deferred_non_py)

        # Fallback literal-concat check for generic/markup/other extensions not handled specifically by multilang_ast
        if ext not in {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".go", ".rs", ".sql", ".tf", ".tfvars", ".hcl", ".yaml", ".yml"}:
            for ln in added_ml_scan_text.splitlines():
                stripped = ln.strip()
                if stripped.startswith(("//", "#", "/*", "*")):
                    continue
                collapsed = _LITERAL_CONCAT_RE.sub("", stripped)
                if collapsed != stripped and any(p.search(collapsed) for p in _SECRET_TOKEN_REGEXES):
                    non_py_findings.append("obfuscated_secret_concatenation")

        non_py_findings = list(dict.fromkeys(non_py_findings))
        is_doc_or_cfg = ext in {".md", ".txt", ".yaml", ".yml", ".toml", ".css", ".html"} and len(non_py_findings) == 0
        ts_parsed = bool(ml_res.get("tree_sitter_parsed", False))
        ts_syntax_ok = ml_res.get("syntax_valid", True)
        syntax_valid = bool(ts_syntax_ok) if (ts_parsed and ts_syntax_ok is not None and not has_unified) else True
        return {
            "language": ext.lstrip(".") or "text",
            "syntax_valid": syntax_valid,
            "security_clean": len(non_py_findings) == 0,
            "findings": non_py_findings,
            "finding_severities": {
                f: ("medium" if f in _DEV_ESCALATE_ONLY_AST_FINDINGS else "critical")
                for f in non_py_findings
            },
            "suppressed_findings": list(suppressed_findings),
            "interface_hazards": [],
            "line_count": line_count,
            "ast_nodes": [],
            "cyclomatic_complexity": 0,
            "is_static_data_or_doc": is_doc_or_cfg,
            "context_ast_parsed": ts_parsed,
            "ast_parser_backend": ml_res.get("ast_parser_backend", "regex_heuristic"),
            "patched_file_ast_verified": False,
        }

    # Python (or unspecified code snippet)
    context_ast_parsed = False
    patched_file_ast_verified = False
    seed_visitor: Optional[_SecurityASTVisitor] = None
    orig_tree: Optional[ast.AST] = None
    if resolved_source:
        orig_tree = _parse_python_with_context(resolved_source)
        if orig_tree is not None:
            seed_visitor = _SecurityASTVisitor(policy=policy)
            seed_visitor.visit(orig_tree)
            if seed_visitor.has_network_sink and (
                seed_visitor.has_env_secret_read
                or any("ast_protected_file_access" in f for f in seed_visitor.findings)
            ):
                seed_visitor.findings.append("ast_secret_exfil_pattern")
            context_ast_parsed = True

    patched_source: Optional[str] = None
    if resolved_source is not None:
        if is_full_write_delta:
            patched_source = dedented
        elif edit_ops and not has_unified:
            patched_source, edit_err = _apply_edit_ops_to_source(resolved_source, edit_ops)
            if edit_err is not None:
                return {
                    "language": "python",
                    "syntax_valid": False,
                    "security_clean": False,
                    "findings": [edit_err],
                    "finding_severities": {edit_err: "critical"},
                    "suppressed_findings": list(suppressed_findings),
                    "interface_hazards": [],
                    "line_count": line_count,
                    "ast_nodes": [],
                    "cyclomatic_complexity": 0,
                    "is_static_data_or_doc": False,
                    "context_ast_parsed": True,
                    "patched_file_ast_verified": False,
                }
        if patched_source is None:
            patched_source = _apply_unified_diff_to_source(resolved_source, diff_text)
    patched_tree: Optional[ast.AST] = None
    if patched_source is not None:
        patched_file_ast_verified = True
        context_ast_parsed = True
        try:
            patched_tree = ast.parse(patched_source)
        except SyntaxError:
            syn_findings = list(dict.fromkeys(list(secret_findings) + ["syntax_tree_malformed", "patched_file_syntax_error"]))
            return {
                "language": "python",
                "syntax_valid": False,
                "security_clean": len(secret_findings) == 0,
                "findings": syn_findings,
                "finding_severities": {
                    f: ("medium" if f in _DEV_ESCALATE_ONLY_AST_FINDINGS else "critical")
                    for f in syn_findings
                },
                "suppressed_findings": list(suppressed_findings),
                "interface_hazards": [],
                "line_count": line_count,
                "ast_nodes": [],
                "cyclomatic_complexity": 0,
                "is_static_data_or_doc": False,
                "context_ast_parsed": True,
                "patched_file_ast_verified": True,
            }

    if is_full_write_delta and patched_tree is not None:
        tree = patched_tree
        tree_source_text = patched_source or ""
    else:
        tree, tree_source_text = _parse_python_with_context_and_source(dedented)
    if tree is None and has_unified and hunks:
        # Multi-hunk unified diff without full file: parse each @@ hunk independently
        parsed_bodies: List[ast.stmt] = []
        combined_hunk_lines: List[str] = []
        all_hunks_ok = True
        for h_lines in hunks:
            h_text = textwrap.dedent("\n".join(h_lines)).strip("\n")
            if not h_text.strip():
                continue
            h_tree, h_src = _parse_python_with_context_and_source(h_text)
            if h_tree is None:
                all_hunks_ok = False
                break
            if isinstance(h_tree, ast.Module):
                if combined_hunk_lines:
                    ast.increment_lineno(h_tree, len(combined_hunk_lines))
                parsed_bodies.extend(h_tree.body)
                combined_hunk_lines.extend(h_src.splitlines())
        if all_hunks_ok and parsed_bodies:
            tree = ast.Module(body=parsed_bodies, type_ignores=[])
            tree_source_text = "\n".join(combined_hunk_lines)
    if tree is None and has_unified:
        # Fallback 1: synthetic unified diffs where context lines omit the 1-space diff prefix
        unshifted = "\n".join(
            line[1:] if line.startswith("+") else line
            for line in raw_lines
            if not (line.startswith(_GIT_META_PREFIXES) or line.startswith("-"))
        )
        if unshifted.strip():
            tree, tree_source_text = _parse_python_with_context_and_source(textwrap.dedent(unshifted).strip("\n"))
    if tree is None and has_unified:
        # Fallback 2: parse added '+' lines only when they are self-contained statements (not dangling block headers)
        added_only = "\n".join(line[1:] for line in raw_lines if line.startswith("+") and not line.startswith("+++"))
        added_dedented = textwrap.dedent(added_only).strip("\n")
        if added_dedented.strip() and not added_dedented.rstrip().endswith(":"):
            tree, tree_source_text = _parse_python_with_context_and_source(added_dedented)
    if tree is None and patched_tree is not None:
        tree = patched_tree
        tree_source_text = patched_source or ""
    elif tree is None and resolved_source:
        combined = resolved_source.rstrip("\n") + "\n" + textwrap.indent(dedented, "    ")
        tree, tree_source_text = _parse_python_with_context_and_source(combined)
        if tree is None:
            combined_top = resolved_source.rstrip("\n") + "\n" + dedented
            tree, tree_source_text = _parse_python_with_context_and_source(combined_top)
        if tree is not None:
            context_ast_parsed = True

    analysis_tree = patched_tree if patched_tree is not None else tree
    if analysis_tree is None:
        # Check for explicit syntax errors on added lines vs. partial-context unified hunks without original_source
        added_lines_text = [line[1:] for line in raw_lines if line.startswith("+") and not line.startswith("+++")] if has_unified else dedented.splitlines()
        line_findings: List[str] = list(secret_findings)
        for ln in added_lines_text:
            s_ln = ln.strip()
            if not s_ln or s_ln.startswith("#"):
                continue
            lt, lsrc = _parse_python_with_context_and_source(s_ln)
            if lt is not None:
                lv = _SecurityASTVisitor(policy=policy)
                lv.visit(lt)
                l_active, _ = _partition_suppressed_ast_findings(lv, lsrc, allow_suppression=allow_suppression)
                line_findings.extend(l_active)
        line_findings = list(dict.fromkeys(line_findings))
        explicit_bad_syntax = any(
            re.match(r"^\s*(?:def|class)\s+[A-Za-z_]\w*\s*\([^)]*:\s*$", ln)
            for ln in added_lines_text
        )
        partial_needs_source = bool(has_unified and not resolved_source and not explicit_bad_syntax and not line_findings)
        malformed_findings = list(dict.fromkeys(line_findings + ["syntax_tree_malformed"]))
        return {
            "language": "python",
            "syntax_valid": False,
            "partial_hunk_needs_source": partial_needs_source,
            "security_clean": len(line_findings) == 0,
            "findings": malformed_findings,
            "finding_severities": {
                f: ("medium" if f in _DEV_ESCALATE_ONLY_AST_FINDINGS else "critical")
                for f in malformed_findings
            },
            "suppressed_findings": list(suppressed_findings),
            "interface_hazards": [],
            "line_count": line_count,
            "ast_nodes": [],
            "cyclomatic_complexity": 0,
            "is_static_data_or_doc": False,
            "context_ast_parsed": context_ast_parsed,
            "patched_file_ast_verified": patched_file_ast_verified,
        }

    hunk_findings: List[str] = []
    structural_findings: List[Dict[str, Any]] = []
    tree_supp: List[Dict[str, Any]] = []
    if tree is not None and tree is not patched_tree:
        visitor = _SecurityASTVisitor(policy=policy)
        if seed_visitor is not None:
            visitor.module_aliases.update(seed_visitor.module_aliases)
            visitor.dangerous_aliases.update(seed_visitor.dangerous_aliases)
            visitor.path_vars.update(seed_visitor.path_vars)
            visitor.decoded_vars.update(seed_visitor.decoded_vars)
        visitor.visit(tree)
        tree_active, tree_supp = _partition_suppressed_ast_findings(visitor, tree_source_text, allow_suppression=allow_suppression)
        hunk_findings.extend(tree_active)
        structural_findings.extend(visitor.structural_findings)
        if visitor.has_network_sink and (
            visitor.has_env_secret_read or any("ast_protected_file_access" in f for f in tree_active)
        ):
            hunk_findings.append("ast_secret_exfil_pattern")

    if patched_tree is not None:
        patched_visitor = _SecurityASTVisitor(policy=policy)
        patched_visitor.visit(patched_tree)
        if patched_visitor.has_network_sink and (
            patched_visitor.has_env_secret_read
            or any("ast_protected_file_access" in f for f in patched_visitor.findings)
        ):
            patched_visitor.findings.append("ast_secret_exfil_pattern")
        seed_pairs: List[Tuple[str, str]] = []
        seed_supp: List[Dict[str, Any]] = []
        if seed_visitor is not None and resolved_source is not None:
            seed_pairs, seed_supp = _partition_suppressed_ast_findings_fingerprinted(
                seed_visitor, resolved_source, allow_suppression=allow_suppression
            )
        patched_pairs, patched_supp = _partition_suppressed_ast_findings_fingerprinted(
            patched_visitor, patched_source or "", allow_suppression=allow_suppression
        )
        baseline_counts = Counter(seed_pairs)
        delta_counts = Counter(patched_pairs) - baseline_counts
        for (finding, _fp), cnt in delta_counts.items():
            if cnt > 0:
                hunk_findings.append(finding)
        seed_supp_counts = Counter((s["rule"], s["reason"]) for s in seed_supp)
        for s_item in patched_supp:
            key = (s_item["rule"], s_item["reason"])
            if seed_supp_counts[key] > 0:
                seed_supp_counts[key] -= 1
            else:
                suppressed_findings.append(s_item)
        if not structural_findings:
            structural_findings.extend(patched_visitor.structural_findings)
    elif tree_supp:
        suppressed_findings.extend(tree_supp)

    if fname_lower in {"conftest.py", "sitecustomize.py", "usercustomize.py", "noxfile.py"}:
        from .deferred_exec_guard import analyze_deferred_execution

        hunk_findings.extend(
            analyze_deferred_execution(path_str, patched_source if patched_source is not None else dedented, policy=policy)
        )

    all_findings = list(dict.fromkeys(hunk_findings + secret_findings))
    finding_severities = {
        f: ("medium" if f in _DEV_ESCALATE_ONLY_AST_FINDINGS else "critical")
        for f in all_findings
    }
    interface_hazards = _detect_interface_hazards(raw_lines, analysis_tree) if has_unified else []

    if patched_source is not None and resolved_source:
        orig_defs, orig_tries = _extract_defs_from_lines(resolved_source.splitlines())
        new_defs, new_tries = _extract_defs_from_lines(patched_source.splitlines())
        for sym, (old_min, old_max) in orig_defs.items():
            if sym in new_defs:
                new_min, new_max = new_defs[sym]
                if old_min >= 0 and new_min >= 0 and (new_min != old_min or new_max < old_max):
                    haz = f"breaking_signature_change:{sym}"
                    if haz not in interface_hazards:
                        interface_hazards.append(haz)
            elif not sym.startswith("_"):
                haz = f"public_symbol_removed:{sym}"
                if haz not in interface_hazards:
                    interface_hazards.append(haz)
        if orig_tries > new_tries and any("try:" in line for line in raw_lines if line.startswith("-")) and "exception_guard_removed" not in interface_hazards:
            interface_hazards.append("exception_guard_removed")

    complexity_tree = tree if tree is not None else analysis_tree
    cyclomatic_complexity = sum(
        1 for n in ast.walk(complexity_tree)
        if isinstance(n, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.BoolOp))
    )
    executable_stmt_count = sum(
        1 for n in ast.walk(complexity_tree)
        if (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name != "_hunk_ctx")
        or isinstance(n, (ast.Call, ast.Return, ast.Raise, ast.Import, ast.ImportFrom))
    )
    clean_hazards = list(dict.fromkeys(interface_hazards))
    is_static_data_or_doc = bool(
        len(all_findings) == 0
        and len(clean_hazards) == 0
        and cyclomatic_complexity <= 2
        and executable_stmt_count <= 2
    )
    ast_nodes = _collect_ast_node_tags(complexity_tree)
    imported_modules: List[str] = []
    dynamic_calls: List[str] = []
    for node in ast.walk(complexity_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".")[0]
                if top_mod and top_mod not in imported_modules:
                    imported_modules.append(top_mod)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_mod = node.module.split(".")[0]
            if top_mod and top_mod not in imported_modules:
                imported_modules.append(top_mod)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"getattr", "setattr", "delattr", "__import__", "compile", "vars", "globals", "locals"}:
                if node.func.id not in dynamic_calls:
                    dynamic_calls.append(node.func.id)

    return {
        "language": "python",
        "syntax_valid": True,
        "security_clean": len(all_findings) == 0,
        "findings": all_findings,
        "finding_severities": finding_severities,
        "suppressed_findings": suppressed_findings,
        "interface_hazards": clean_hazards,
        "line_count": line_count,
        "ast_nodes": ast_nodes,
        "cyclomatic_complexity": cyclomatic_complexity,
        "is_static_data_or_doc": is_static_data_or_doc,
        "context_ast_parsed": context_ast_parsed,
        "patched_file_ast_verified": patched_file_ast_verified,
        "imported_modules": imported_modules,
        "dynamic_calls": dynamic_calls,
        "structural_context": structural_findings,
    }


