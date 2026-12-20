"""OS-Level Execution Sandboxing & Domain-Allowlisted Network Proxy (stdlib-only).

Provides two defense-in-depth primitives:
  1. `build_os_sandbox_command(...)`: wraps approved shell commands with
     OS isolation backends (`srt`, Linux `bwrap` / `aetheris-gate` Landlock LSM,
     macOS `sandbox-exec` Seatbelt, Windows `aetheris-gate` Job Object + secret scrub).
  2. `DomainAllowlistProxy`: lightweight loopback HTTP / CONNECT proxy enforcing
     host-level domain allowlisting while rejecting raw IPs, loopback, and metadata URLs.
"""

from __future__ import annotations

import ipaddress
import os
import select
import shlex
import shutil
import socket
import socketserver
import sys
import threading
from pathlib import Path
from typing import Dict, FrozenSet, Optional, Sequence, Tuple
from urllib.parse import urlsplit

_BLOCKED_LITERAL_HOSTS = frozenset({
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
})


class _BlockedResolvedAddressError(PermissionError):
    """Raised when DNS resolves an allowlisted host to a non-public address."""


def _is_disallowed_ip(raw_ip: str) -> bool:
    try:
        ip = ipaddress.ip_address(str(raw_ip).strip("[]").split("%", 1)[0])
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _resolve_and_pin_public_addrs(
    host: str, port: int
) -> Sequence[Tuple[int, int, int, str, Tuple]]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not infos:
        raise OSError(f"DNS resolution returned no addresses for {host}")
    pinned = []
    for af, socktype, proto, canonname, sockaddr in infos:
        addr_ip = sockaddr[0]
        if _is_disallowed_ip(addr_ip):
            raise _BlockedResolvedAddressError(
                f"allowlisted host {host!r} resolved to disallowed address {addr_ip!r}"
            )
        pinned.append((af, socktype, proto, canonname, sockaddr))
    return pinned


def _connect_pinned_upstream(host: str, port: int, timeout: float) -> socket.socket:
    """Resolve `host` once, verify all addresses are public, and connect by pinned IP."""
    pinned = _resolve_and_pin_public_addrs(host, port)
    last_err: Optional[OSError] = None
    for af, socktype, proto, _canonname, sockaddr in pinned:
        sock: Optional[socket.socket] = None
        try:
            sock = socket.socket(af, socktype, proto)
            sock.settimeout(timeout)
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            last_err = exc
            if sock is not None:
                sock.close()
    if last_err is not None:
        raise last_err
    raise OSError(f"failed to connect to {host}:{port}")


def _is_domain_allowlisted(host: str, allowed_domains: Sequence[str]) -> bool:
    clean = str(host or "").strip().lower().rstrip(".")
    if not clean or clean in _BLOCKED_LITERAL_HOSTS or clean.endswith(".local"):
        return False
    try:
        ipaddress.ip_address(clean.strip("[]"))
        return False  # Never allow raw IP literals via domain allowlist
    except ValueError:
        pass
    for dom in allowed_domains:
        d = str(dom or "").strip().lower().lstrip("*.").rstrip(".")
        if d and (clean == d or clean.endswith("." + d)):
            return True
    return False


def _relay_bidirectional(client: socket.socket, upstream: socket.socket, timeout: float = 5.0) -> None:
    sockets = [client, upstream]
    try:
        while True:
            readable, _, _ = select.select(sockets, [], [], timeout)
            if not readable:
                break
            for sock in readable:
                data = sock.recv(16384)
                if not data:
                    return
                peer = upstream if sock is client else client
                peer.sendall(data)
    except OSError:
        return


def _extract_host_port(request_line: str, headers: Dict[str, str]) -> Tuple[str, int, str]:
    parts = request_line.split()
    method = parts[0].upper() if parts else ""
    target = parts[1] if len(parts) > 1 else ""
    if method == "CONNECT":
        if ":" in target:
            h, p_str = target.rsplit(":", 1)
            try:
                return h.strip("[]"), int(p_str), method
            except ValueError:
                return h.strip("[]"), 443, method
        return target.strip("[]"), 443, method
    if target.startswith(("http://", "https://")):
        parsed = urlsplit(target)
        default_port = 443 if parsed.scheme == "https" else 80
        return str(parsed.hostname or ""), int(parsed.port or default_port), method
    host_hdr = headers.get("host", "")
    if ":" in host_hdr:
        h, p_str = host_hdr.rsplit(":", 1)
        try:
            return h.strip("[]"), int(p_str), method
        except ValueError:
            return h.strip("[]"), 80, method
    return host_hdr.strip("[]"), 80, method


class _AllowlistProxyServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, allowed_domains: Sequence[str], connect_timeout: float = 5.0) -> None:
        self.allowed_domains = tuple(str(d).strip().lower() for d in allowed_domains if str(d).strip())
        self.connect_timeout = float(connect_timeout)
        super().__init__(("127.0.0.1", 0), _AllowlistProxyHandler)


class _AllowlistProxyHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server: _AllowlistProxyServer = self.server  # type: ignore[assignment]
        try:
            raw_line = self.rfile.readline(8192).decode("latin-1", errors="replace").strip()
            if not raw_line:
                return
            headers: Dict[str, str] = {}
            header_lines = []
            for _ in range(100):
                line = self.rfile.readline(8192).decode("latin-1", errors="replace")
                if not line or line in ("\r\n", "\n"):
                    break
                header_lines.append(line)
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            host, port, method = _extract_host_port(raw_line, headers)
            if not _is_domain_allowlisted(host, server.allowed_domains):
                body = b"domain_not_allowlisted"
                self.wfile.write(
                    b"HTTP/1.1 403 Forbidden\r\n"
                    b"Content-Type: text/plain\r\n"
                    + f"Content-Length: {len(body)}\r\n".encode("ascii")
                    + b"X-Aetheris-Reason: domain_not_allowlisted\r\n"
                    b"Connection: close\r\n\r\n"
                    + body
                )
                self.wfile.flush()
                return

            try:
                upstream_sock = _connect_pinned_upstream(host, port, server.connect_timeout)
            except _BlockedResolvedAddressError:
                body = b"blocked_resolved_address"
                self.wfile.write(
                    b"HTTP/1.1 403 Forbidden\r\n"
                    b"Content-Type: text/plain\r\n"
                    + f"Content-Length: {len(body)}\r\n".encode("ascii")
                    + b"X-Aetheris-Reason: blocked_resolved_address\r\n"
                    b"Connection: close\r\n\r\n"
                    + body
                )
                self.wfile.flush()
                return

            with upstream_sock as upstream:
                if method == "CONNECT":
                    self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    self.wfile.flush()
                else:
                    parts = raw_line.split(" ", 2)
                    req_target = parts[1] if len(parts) > 1 else "/"
                    if req_target.startswith(("http://", "https://")):
                        sp = urlsplit(req_target)
                        req_target = (sp.path or "/") + (f"?{sp.query}" if sp.query else "")
                    ver = parts[2] if len(parts) > 2 else "HTTP/1.1"
                    fwd_head = f"{method} {req_target} {ver}\r\n" + "".join(
                        ln for ln in header_lines if not ln.lower().startswith("proxy-connection:")
                    ) + "\r\n"
                    upstream.sendall(fwd_head.encode("latin-1"))
                _relay_bidirectional(self.connection, upstream)
        except Exception:
            try:
                self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                pass


class DomainAllowlistProxy:
    """Loopback HTTP/CONNECT egress proxy restricting outbound traffic to `allowed_domains`."""

    def __init__(self, allowed_domains: Sequence[str], *, connect_timeout: float = 5.0) -> None:
        self.allowed_domains = tuple(str(d).strip().lower() for d in allowed_domains if str(d).strip())
        self.connect_timeout = float(connect_timeout)
        self._srv: Optional[_AllowlistProxyServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        if self._srv is None:
            raise RuntimeError("DomainAllowlistProxy is not running")
        return int(self._srv.server_address[1])

    @property
    def proxy_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def env_overrides(self) -> Dict[str, str]:
        url = self.proxy_url
        return {"HTTP_PROXY": url, "HTTPS_PROXY": url, "ALL_PROXY": url, "NO_PROXY": ""}

    def start(self) -> "DomainAllowlistProxy":
        if self._srv is None:
            self._srv = _AllowlistProxyServer(self.allowed_domains, connect_timeout=self.connect_timeout)
            self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        if self._srv is not None:
            try:
                self._srv.shutdown()
                self._srv.server_close()
            except OSError:
                pass
            self._srv = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def __enter__(self) -> "DomainAllowlistProxy":
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()


def _find_native_rust_binary(bin_stem: str) -> Optional[str]:
    """Locate a native Rust binary (`aetheris-gate`, `aetheris-kernel`, ...) on PATH, `_bin/`, or repo build dir."""
    try:
        on_path = shutil.which(bin_stem)
    except (AttributeError, OSError):
        on_path = None
    if on_path:
        return on_path
    exe_name = f"{bin_stem}.exe" if os.name == "nt" else bin_stem
    pkg_bin = Path(__file__).resolve().parents[1] / "_bin" / exe_name
    if pkg_bin.is_file():
        return str(pkg_bin)
    repo_bin = Path(__file__).resolve().parents[2] / "rust" / "aetheris-gate" / "target" / "release" / exe_name
    if repo_bin.is_file():
        return str(repo_bin)
    return None


def find_aetheris_gate_binary() -> Optional[str]:
    """Locate the native `aetheris-gate` Rust binary on PATH or in the repo build directory."""
    return _find_native_rust_binary("aetheris-gate")


def find_aetheris_kernel_binary() -> Optional[str]:
    """Locate the native `aetheris-kernel` Rust daemon binary on PATH, `_bin/`, or target/release."""
    return _find_native_rust_binary("aetheris-kernel")


def _win_quote(tok: str) -> str:
    s = str(tok).replace("\r", " ").replace("\n", " ")
    if not s or any(ch in s for ch in (' ', '\t', '"', '&', '|', '<', '>', '^', '%')):
        return '"' + s.replace('"', '""') + '"'
    return s


DEFAULT_MAX_PROCS = 512


class SandboxUnavailableError(PermissionError):
    """Raised when a required OS sandbox backend or limit helper is unavailable."""


def _parse_optional_pos_int(raw: Optional[str], *, default: Optional[int] = None, zero_disables: bool = False) -> Optional[int]:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        val = int(str(raw).strip())
    except ValueError:
        return default
    if zero_disables and val == 0:
        return None
    return val if val > 0 else default


def sandbox_limits_from_env() -> Dict[str, Optional[int]]:
    """Read OS sandbox resource limits from environment variables."""
    return {
        "max_procs": _parse_optional_pos_int(
            os.getenv("AETHERIS_SANDBOX_MAX_PROCS"),
            default=DEFAULT_MAX_PROCS,
            zero_disables=True,
        ),
        "max_mem_mb": _parse_optional_pos_int(
            os.getenv("AETHERIS_SANDBOX_MAX_MEM_MB"),
            default=None,
        ),
        "max_cpu_s": _parse_optional_pos_int(
            os.getenv("AETHERIS_SANDBOX_MAX_CPU_S"),
            default=None,
        ),
    }


def resolve_sandbox_backend(
    sandbox_mode: str = "none",
    *,
    gate_bin: Optional[str] = None,
    platform: Optional[str] = None,
) -> Optional[str]:
    """Resolve `sandbox_mode` to an actually available backend name, or `None`."""
    mode = str(sandbox_mode or "none").strip().lower()
    if mode in {"", "none", "off", "false"}:
        return None
    plat = str(platform or sys.platform).strip().lower()
    if mode == "auto":
        if shutil.which("srt"):
            return "srt"
        if plat.startswith("linux") and shutil.which("bwrap"):
            return "bwrap"
        if plat == "darwin" and shutil.which("sandbox-exec"):
            return "seatbelt"
        if (gate_bin or find_aetheris_gate_binary()) is not None:
            return "aetheris-gate"
        return None
    if mode == "srt":
        return "srt" if shutil.which("srt") else None
    if mode == "bwrap":
        if not plat.startswith("linux"):
            return None
        return "bwrap" if shutil.which("bwrap") else None
    if mode == "seatbelt":
        if plat != "darwin":
            return None
        return "seatbelt" if shutil.which("sandbox-exec") else None
    if mode in {"aetheris-gate", "landlock", "job"}:
        return "aetheris-gate" if (gate_bin or find_aetheris_gate_binary()) is not None else None
    return None


def sandbox_capabilities(
    backend: Optional[str],
    *,
    deny_net: bool = False,
    seccomp_profile: Optional[str] = None,
    unshare: bool = False,
    limits_applied: bool = False,
    platform: Optional[str] = None,
) -> FrozenSet[str]:
    """Single source of truth for OS sandbox capabilities enforced by `backend`."""
    plat = str(platform or sys.platform).strip().lower()
    b = str(backend or "").strip().lower()
    if b in {"landlock", "job"}:
        b = "aetheris-gate"
    if b == "bwrap":
        caps = {"filesystem_containment", "user_namespace", "ipc_restriction"}
        if limits_applied:
            caps.add("process_restriction")
        if deny_net:
            caps.add("network_denial")
        # Bubblewrap itself does not install seccomp or Landlock filters here.
        return frozenset(caps)
    if b == "seatbelt":
        caps = {"filesystem_containment"}
        if deny_net:
            caps.add("network_denial")
        return frozenset(caps)
    if b == "srt":
        return frozenset({"filesystem_containment"})
    if b == "aetheris-gate":
        if plat.startswith("linux"):
            caps = {"landlock", "filesystem_containment"}
            if deny_net:
                caps.add("network_denial")
            if seccomp_profile:
                caps.add("seccomp")
            if unshare:
                caps.add("user_namespace")
            return frozenset(caps)
        if plat == "win32":
            # rust/aetheris-gate/src/sandbox.rs on Windows enforces only a Job Object
            # (kill-on-close, active process limit, optional memory/CPU caps). It has
            # no AppContainer, restricted token, filesystem containment, or WFP/firewall.
            return frozenset({"job_object", "process_restriction"})
        return frozenset()
    return frozenset()


def build_os_sandbox_command(
    raw_cmd: str,
    sandbox_mode: str = "none",
    project_dir: Optional[str] = None,
    *,
    deny_net: bool = False,
    strip_secrets: bool = True,
    gate_bin: Optional[str] = None,
    seccomp_profile: Optional[str] = None,
    max_mem_mb: Optional[int] = None,
    max_cpu_pct: Optional[int] = None,
    max_procs: Optional[int] = None,
    max_cpu_s: Optional[int] = None,
    allow_domains: Optional[Sequence[str]] = None,
    unshare: bool = False,
) -> Optional[str]:
    """Wrap an allowed shell command with OS sandboxing (`srt`, `bwrap`, `seatbelt`, `aetheris-gate`)."""
    backend = resolve_sandbox_backend(sandbox_mode, gate_bin=gate_bin)
    if backend is None:
        return None
    resolved_gate: Optional[str] = None
    if backend == "aetheris-gate":
        resolved_gate = gate_bin or find_aetheris_gate_binary()

    if backend == "srt":
        if deny_net:
            # Cannot prove `srt` enforces network denial with this invocation config; fail closed.
            return None
        return f"srt -- /bin/sh -c {shlex.quote(raw_cmd)}"

    proj = str(Path(project_dir or os.getcwd()).resolve())
    quoted_cmd = shlex.quote(raw_cmd)
    if backend == "bwrap":
        limit_flags = []
        if max_procs is not None and int(max_procs) > 0:
            n = int(max_procs)
            limit_flags.append(f"--nproc={n}:{n}")
        if max_mem_mb is not None and int(max_mem_mb) > 0:
            mem_bytes = int(max_mem_mb) * 1024 * 1024
            limit_flags.append(f"--as={mem_bytes}:{mem_bytes}")
        if max_cpu_s is not None and int(max_cpu_s) > 0:
            cpu_s = int(max_cpu_s)
            limit_flags.append(f"--cpu={cpu_s}:{cpu_s}")
        argv = []
        if limit_flags:
            prlimit_bin = shutil.which("prlimit")
            if not prlimit_bin:
                return None
            argv.extend([prlimit_bin, *limit_flags, "--"])
        argv.extend([
            "bwrap",
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--bind", proj, proj,
            "--chdir", proj,
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            *(["--unshare-net"] if deny_net else []),
            "--die-with-parent",
            "--new-session",
            "--", "/bin/sh", "-c", raw_cmd,
        ])
        return " ".join(shlex.quote(tok) for tok in argv)
    if backend == "seatbelt":
        sbpl_proj = proj.replace("\\", "\\\\").replace('"', '\\"')
        net_clause = "(deny network*)" if deny_net else ""
        profile = (
            "(version 1)(allow default)"
            f"{net_clause}"
            '(deny file-write* (subpath "/"))'
            f'(allow file-write* (subpath "{sbpl_proj}") (subpath "/tmp") (subpath "/private/tmp") (subpath "/private/var/folders"))'
        )
        return f"sandbox-exec -p {shlex.quote(profile)} /bin/sh -c {quoted_cmd}"
    if backend == "aetheris-gate":
        if resolved_gate is None:
            return None
        flags = ["--cwd", proj, "--rw", proj]
        if strip_secrets:
            flags.append("--strip-secrets")
        if deny_net:
            flags.append("--deny-net")
        if seccomp_profile:
            clean_prof = str(seccomp_profile).strip().lower()
            if clean_prof:
                flags.extend(["--seccomp-profile", clean_prof])
        if max_mem_mb is not None and int(max_mem_mb) > 0:
            flags.extend(["--max-mem-mb", str(int(max_mem_mb))])
        if max_cpu_pct is not None and 1 <= int(max_cpu_pct) <= 100:
            flags.extend(["--max-cpu-pct", str(int(max_cpu_pct))])
        if allow_domains:
            for dom in allow_domains:
                clean_dom = str(dom or "").strip().lower()
                if clean_dom:
                    flags.extend(["--allow-domain", clean_dom])
        if unshare:
            flags.append("--unshare")
        if sys.platform == "win32":
            q_parts = [_win_quote(resolved_gate), "sandbox", *(_win_quote(f) for f in flags), "--", "cmd.exe", "/d", "/s", "/c", _win_quote(raw_cmd)]
            return " ".join(q_parts)
        q_parts = [shlex.quote(resolved_gate), "sandbox", *(shlex.quote(f) for f in flags), "--", "/bin/sh", "-c", quoted_cmd]
        return " ".join(q_parts)
    return None
