"""Run a shell command behind a fail-closed, domain-allowlisted egress proxy.

The public seam is ``run_domain_scoped_subprocess``. On Linux it starts the
existing host-side ``DomainAllowlistProxy``, mounts only its private Unix socket
into a Bubblewrap network namespace, and runs an in-namespace loopback bridge.
The child therefore has no direct network route; proxy environment variables
are convenience, not the enforcement mechanism.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import shlex
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import cast

from .os_sandbox import (
    DomainAllowlistProxy,
    build_os_sandbox_command,
    resolve_sandbox_backend,
    sandbox_limits_from_env,
)

_PROXY_SOCKET_IN_SANDBOX = "/tmp/aetheris-egress/proxy.sock"
_SECRET_ENV_NAMES = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_ACCESS_KEY_ID",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "STRIPE_SECRET_KEY",
        "SLACK_TOKEN",
        "NPM_TOKEN",
        "PYPI_TOKEN",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "VAULT_TOKEN",
        "DATABASE_URL",
        "DEEPSEEK_API_KEY",
        "GROQ_API_KEY",
        "XAI_API_KEY",
        "AETHERIS_CAPABILITY_TOKEN",
        "AETHERIS_CAPABILITY_SECRET",
        "AETHERIS_CAPABILITY_ROOT_SECRET",
        "AETHERIS_DAEMON_TOKEN",
        "SSH_AUTH_SOCK",
        "SSH_AGENT_PID",
        "GPG_AGENT_INFO",
        "DBUS_SESSION_BUS_ADDRESS",
        "DOCKER_HOST",
        "PODMAN_HOST",
        "CONTAINER_HOST",
        "BUILDKIT_HOST",
    }
)


def _clean_domains(domains: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(str(domain).strip().lower().rstrip(".") for domain in domains if str(domain).strip()))


def build_domain_egress_runner_command(
    raw_cmd: str,
    allowed_domains: Sequence[str],
    project_dir: str | None = None,
    *,
    token_id: str | None = None,
    journal_path: str | None = None,
    sandbox_mode: str | None = None,
) -> str | None:
    """Build a shell-safe command for the Linux/Bubblewrap egress runner.

    Return ``None`` unless the current host can provide the required Linux
    network namespace. The returned command contains policy metadata, never the
    capability signing secret.
    """
    domains = _clean_domains(allowed_domains)
    if not raw_cmd or not domains or not sys.platform.startswith("linux"):
        return None
    requested_mode = str(sandbox_mode or "").strip().lower()
    if requested_mode and requested_mode not in {"none", "off", "false", "auto", "bwrap"}:
        return None
    if resolve_sandbox_backend("bwrap") != "bwrap":
        return None
    package_root = str(Path(__file__).resolve().parents[2])
    entrypoint = (
        "import sys; "
        f"sys.path.insert(0, {package_root!r}); "
        "from aetheris_microbrains.core.egress_runtime import main; "
        "raise SystemExit(main())"
    )
    argv = [
        sys.executable,
        "-c",
        entrypoint,
        "--project-dir",
        str(Path(project_dir or os.getcwd()).resolve()),
        "--domains-json",
        json.dumps(domains, separators=(",", ":")),
        "--command",
        str(raw_cmd),
    ]
    if token_id:
        argv.extend(["--token-id", str(token_id)[:128]])
    if journal_path:
        argv.extend(["--journal-path", str(journal_path)])
    return shlex.join(argv)


def _strip_secret_environment(env: dict[str, str]) -> dict[str, str]:
    safe = dict(env)
    proxy_names = {
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    }
    for name in tuple(safe):
        upper = name.upper()
        if (
            upper in _SECRET_ENV_NAMES
            or upper.endswith(("_API_KEY", "_SECRET_KEY", "_ACCESS_TOKEN", "_AUTH_TOKEN", "_TOKEN", "_SECRET", "_PASSWORD"))
            or name in proxy_names
        ):
            safe.pop(name, None)
    return safe


def _record_journal_event(event: dict[str, object], journal_path: str | None) -> bool:
    from .layered_decision_engine import record_decision_journal

    entry: dict[str, object] = {
        "event_type": "egress_proxy_decision",
        "source": "domain_allowlist_proxy",
        **event,
    }
    result = record_decision_journal(
        entry,
        journal_path=Path(journal_path) if journal_path else None,
    )
    return bool(result.get("written"))


def _relay_bidirectional(left: socket.socket, right: socket.socket) -> None:
    readers = [left, right]
    peers = {left: right, right: left}
    while readers:
        readable, _, _ = select.select(readers, [], [], 60.0)
        if not readable:
            return
        for source in readable:
            try:
                chunk = source.recv(65536)
            except OSError:
                return
            if not chunk:
                readers.remove(source)
                try:
                    peers[source].shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                continue
            try:
                peers[source].sendall(chunk)
            except OSError:
                return


class _BridgeHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        server = cast(_BridgeServer, self.server)
        af_unix = getattr(socket, "AF_UNIX", None)
        if af_unix is None:
            print("egress bridge requires Unix-domain sockets", file=sys.stderr)
            return
        try:
            with socket.socket(af_unix, socket.SOCK_STREAM) as upstream:
                upstream.settimeout(10.0)
                upstream.connect(server.socket_path)
                upstream.settimeout(None)
                _relay_bidirectional(self.request, upstream)
        except OSError:
            try:
                self.request.sendall(
                    b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
            except OSError:
                pass


class _BridgeServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, socket_path: str) -> None:
        self.socket_path = socket_path
        super().__init__(("127.0.0.1", 0), _BridgeHandler)


def _run_bridge(socket_path: str, raw_cmd: str) -> int:
    if getattr(socket, "AF_UNIX", None) is None:
        print("egress bridge requires Unix-domain sockets", file=sys.stderr)
        return 126
    server = _BridgeServer(socket_path)
    proxy_url = f"http://127.0.0.1:{server.server_address[1]}"
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    env = os.environ.copy()
    for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        env[key] = proxy_url
    for key in ("NO_PROXY", "no_proxy"):
        env[key] = ""
    try:
        child = subprocess.Popen(["/bin/sh", "-c", raw_cmd], env=env)
        return int(child.wait())
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=1.0)


def run_domain_scoped_subprocess(
    raw_cmd: str,
    allowed_domains: Sequence[str],
    project_dir: str | None = None,
    *,
    token_id: str | None = None,
    journal_path: str | None = None,
) -> int:
    """Run ``raw_cmd`` with egress permitted only through the domain proxy.

    Unsupported platforms, unavailable Bubblewrap, proxy setup errors, and
    sandbox construction failures all return 126 without launching the command.
    """
    domains = _clean_domains(allowed_domains)
    if not raw_cmd or not domains or not sys.platform.startswith("linux"):
        print("domain-scoped egress is unavailable for this request", file=sys.stderr)
        return 126
    if resolve_sandbox_backend("bwrap") != "bwrap":
        print("Bubblewrap is required for domain-scoped egress", file=sys.stderr)
        return 126

    project = str(Path(project_dir or os.getcwd()).resolve())
    try:
        with tempfile.TemporaryDirectory(prefix="ae-") as proxy_dir:
            host_socket = str(Path(proxy_dir) / "proxy.sock")
            proxy = DomainAllowlistProxy(
                domains,
                unix_socket_path=host_socket,
                audit_callback=lambda event: _record_journal_event(event, journal_path),
                token_id=token_id,
            ).start()
            try:
                bridge_command = shlex.join(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import sys; "
                            f"sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r}); "
                            "from aetheris_microbrains.core.egress_runtime import main; "
                            "raise SystemExit(main())"
                        ),
                        "--bridge",
                        "--socket-path",
                        _PROXY_SOCKET_IN_SANDBOX,
                        "--command",
                        raw_cmd,
                    ]
                )
                wrapped = build_os_sandbox_command(
                    bridge_command,
                    sandbox_mode="bwrap",
                    project_dir=project,
                    deny_net=True,
                    strip_secrets=True,
                    allow_domains=domains,
                    proxy_socket_dir=proxy_dir,
                    **sandbox_limits_from_env(),
                )
                if not wrapped:
                    print("Bubblewrap egress sandbox could not be constructed", file=sys.stderr)
                    return 126
                result = subprocess.run(
                    shlex.split(wrapped),
                    cwd=project,
                    env=_strip_secret_environment(os.environ.copy()),
                    check=False,
                )
                return int(result.returncode)
            finally:
                proxy.stop()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"domain-scoped egress setup failed: {type(exc).__name__}", file=sys.stderr)
        return 126


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", action="store_true")
    parser.add_argument("--socket-path")
    parser.add_argument("--domains-json")
    parser.add_argument("--project-dir")
    parser.add_argument("--token-id")
    parser.add_argument("--journal-path")
    parser.add_argument("--command", required=True)
    args = parser.parse_args(argv)
    if args.bridge:
        if not args.socket_path:
            print("--socket-path is required in bridge mode", file=sys.stderr)
            return 126
        return _run_bridge(args.socket_path, args.command)
    try:
        raw_domains = json.loads(args.domains_json or "[]")
    except (TypeError, ValueError):
        print("invalid domain allowlist", file=sys.stderr)
        return 126
    if not isinstance(raw_domains, list) or not all(isinstance(item, str) for item in raw_domains):
        print("invalid domain allowlist", file=sys.stderr)
        return 126
    return run_domain_scoped_subprocess(
        args.command,
        raw_domains,
        project_dir=args.project_dir,
        token_id=args.token_id,
        journal_path=args.journal_path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
