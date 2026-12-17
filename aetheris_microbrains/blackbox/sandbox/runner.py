"""Sandbox runners that execute a command under a :class:`SandboxPolicy`.

This is *process* sandboxing, not a full OS sandbox.  The default
:class:`SubprocessSandbox` gives the child a scrubbed environment, enforces a
wall-clock timeout and an output cap, and kills the whole process tree when
the timeout expires.  It cannot isolate the network, memory or process count;
:attr:`SandboxResult.enforcement` says so with ``"*:advisory-only"`` markers
instead of claiming confinement it does not have.  Real isolation belongs to
``aetheris-gate`` or a container runtime (see ``docs/architecture.md``).

:class:`NullSandbox` executes directly with the parent environment for
trusted local tests, but still enforces the timeout and output cap.
"""

from __future__ import annotations

import codecs
import os
import signal
import subprocess
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Protocol, runtime_checkable

from .policy import SandboxPolicy, SandboxResult

__all__ = ["NullSandbox", "SandboxRunner", "SandboxUnavailable", "SubprocessSandbox"]

_CHUNK_SIZE = 64 * 1024
_KILL_GRACE_S = 10.0
_DRAIN_GRACE_S = 5.0


class SandboxUnavailable(RuntimeError):
    """Raised when no usable sandbox mechanism is available on this host."""


@runtime_checkable
class SandboxRunner(Protocol):
    """Anything that can execute ``argv`` in ``cwd`` under a policy."""

    def run(self, argv: Sequence[str], cwd: Path, policy: SandboxPolicy) -> SandboxResult:
        ...


class _OutputCapture:
    """Thread-safe capture of both pipes under one shared byte budget."""

    def __init__(self, limit: int) -> None:
        self._limit = max(int(limit), 0)
        self._total = 0
        self._lock = threading.Lock()
        self._parts: dict[str, list[str]] = {"stdout": [], "stderr": []}
        self._decoders = {
            name: codecs.getincrementaldecoder("utf-8")(errors="replace")
            for name in ("stdout", "stderr")
        }
        self.truncated = False

    @property
    def captured_bytes(self) -> int:
        with self._lock:
            return self._total

    def drain(self, stream: IO[bytes], name: str) -> None:
        """Read ``stream`` to EOF, keeping at most the shared budget.

        Bytes beyond the budget are read and discarded so the child never
        blocks on a full pipe.
        """
        read = getattr(stream, "read1", None) or stream.read
        try:
            while True:
                chunk = read(_CHUNK_SIZE)
                if not chunk:
                    break
                with self._lock:
                    remaining = self._limit - self._total
                    if remaining <= 0:
                        self.truncated = True
                        continue
                    if len(chunk) > remaining:
                        self.truncated = True
                        chunk = chunk[:remaining]
                    self._total += len(chunk)
                    self._parts[name].append(self._decoders[name].decode(chunk))
        except (OSError, ValueError):
            # Pipe closed or process killed mid-read; keep what we have.
            pass

    def finish(self, *, finalize: bool = True) -> tuple[str, str]:
        with self._lock:
            if finalize:
                for name in ("stdout", "stderr"):
                    tail = self._decoders[name].decode(b"", final=True)
                    if tail:
                        self._parts[name].append(tail)
            return "".join(self._parts["stdout"]), "".join(self._parts["stderr"])


def _scrubbed_env(policy: SandboxPolicy) -> dict[str, str]:
    """Only allowlisted parent variables plus explicit overrides."""
    parent = os.environ
    if os.name == "nt":
        # Windows environment variable names are case-insensitive.
        available = {key.upper(): value for key, value in parent.items()}
        env = {
            name: available[name.upper()]
            for name in policy.env_allowlist
            if name.upper() in available
        }
    else:
        env = {name: parent[name] for name in policy.env_allowlist if name in parent}
    env.update({str(key): str(value) for key, value in policy.env_overrides.items()})
    return env


def _enforcement(policy: SandboxPolicy, *, env_scrubbed: bool) -> tuple[str, ...]:
    """What this run actually enforced, and what is merely advisory."""
    markers: list[str] = []
    if env_scrubbed:
        markers.append("env")
    markers.extend(("timeout", "output-cap", "process-tree-kill"))
    if not policy.network:
        markers.append("network:advisory-only")
    if policy.memory_mb > 0:
        markers.append("memory:advisory-only")
    if policy.max_processes > 0:
        markers.append("processes:advisory-only")
    if policy.writable_dirs:
        markers.append("writable-dirs:advisory-only")
    return tuple(markers)


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    """Kill ``proc`` and every descendant, preferring OS-level tree kill."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            completed = subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_KILL_GRACE_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            completed = None
        if completed is not None and completed.returncode == 0:
            return
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _reap(proc: subprocess.Popen[bytes]) -> None:
    """Wait for a killed process, escalating once if it will not die."""
    try:
        proc.wait(timeout=_KILL_GRACE_S)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=_KILL_GRACE_S)
    except subprocess.TimeoutExpired:
        pass


def _execute(
    argv: Sequence[str],
    cwd: Path,
    policy: SandboxPolicy,
    *,
    env: dict[str, str] | None,
    env_scrubbed: bool,
) -> SandboxResult:
    argv_tuple = tuple(str(arg) for arg in argv)
    cwd_value = str(cwd)
    enforcement = _enforcement(policy, env_scrubbed=env_scrubbed)
    started = time.perf_counter()

    def make(
        *,
        exit_code: int | None,
        timed_out: bool,
        stdout: str,
        stderr: str,
        truncated: bool = False,
        killed_reason: str | None = None,
    ) -> SandboxResult:
        return SandboxResult(
            argv=argv_tuple,
            cwd=cwd_value,
            exit_code=exit_code,
            timed_out=timed_out,
            duration_s=time.perf_counter() - started,
            stdout=stdout,
            stderr=stderr,
            truncated=truncated,
            killed_reason=killed_reason,
            enforcement=enforcement,
        )

    if not argv_tuple:
        return make(
            exit_code=None,
            timed_out=False,
            stdout="",
            stderr="argv must not be empty",
            killed_reason="spawn-error",
        )

    popen_kwargs: dict[str, object] = {
        "cwd": cwd_value,
        "env": None if env is None else dict(env),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if os.name == "nt":
        # New process group so a console Ctrl+C is not relayed to the child.
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        # New session/process group so killpg can reach the whole tree.
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(argv_tuple, **popen_kwargs)  # type: ignore[arg-type]
    except OSError as exc:
        return make(
            exit_code=None,
            timed_out=False,
            stdout="",
            stderr=f"{type(exc).__name__}: {exc}",
            killed_reason="spawn-error",
        )

    capture = _OutputCapture(policy.max_output_bytes)
    readers: list[threading.Thread] = []
    for stream, name in ((proc.stdout, "stdout"), (proc.stderr, "stderr")):
        if stream is None:  # pragma: no cover - PIPE guarantees not None
            continue
        thread = threading.Thread(
            target=capture.drain,
            args=(stream, name),
            name=f"blackbox-sandbox-{name}",
            daemon=True,
        )
        thread.start()
        readers.append(thread)

    timed_out = False
    killed_reason: str | None = None
    try:
        proc.wait(timeout=max(float(policy.timeout_s), 0.0))
    except subprocess.TimeoutExpired:
        timed_out = True
        killed_reason = "timeout"
        _kill_tree(proc)
        _reap(proc)
    except BaseException:
        # Do not orphan the child if the caller is interrupted.
        _kill_tree(proc)
        _reap(proc)
        raise

    for thread in readers:
        thread.join(timeout=_DRAIN_GRACE_S)

    drained = all(not thread.is_alive() for thread in readers)
    stdout, stderr = capture.finish(finalize=drained)
    exit_code = None if timed_out or proc.returncode is None else proc.returncode
    return make(
        exit_code=exit_code,
        timed_out=timed_out,
        stdout=stdout,
        stderr=stderr,
        truncated=capture.truncated,
        killed_reason=killed_reason,
    )


class NullSandbox:
    """Direct execution for trusted local tests only.

    The child inherits the parent environment (no scrubbing), but timeout,
    output cap and process-tree kill are still enforced.
    """

    def run(self, argv: Sequence[str], cwd: Path, policy: SandboxPolicy) -> SandboxResult:
        return _execute(argv, cwd, policy, env=None, env_scrubbed=False)


class SubprocessSandbox:
    """Default runner: subprocess with scrubbed env, timeout, output cap, tree kill."""

    def run(self, argv: Sequence[str], cwd: Path, policy: SandboxPolicy) -> SandboxResult:
        return _execute(
            argv, cwd, policy, env=_scrubbed_env(policy), env_scrubbed=True
        )
