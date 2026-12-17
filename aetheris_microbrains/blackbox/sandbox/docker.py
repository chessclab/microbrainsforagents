"""Container-based sandbox runner backed by Docker (or a Docker-compatible CLI)."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

from .policy import SandboxPolicy, SandboxResult
from .runner import (
    _DRAIN_GRACE_S,
    _KILL_GRACE_S,
    SandboxUnavailable,
    _kill_tree,
    _OutputCapture,
    _reap,
    _scrubbed_env,
)

__all__ = ["DockerSandbox"]


def _resolve_dir(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


class DockerSandbox:
    """Execute a command inside a confined container under :class:`SandboxPolicy`."""

    def __init__(
        self,
        image: str = "python:3.11-slim",
        *,
        binary: str = "docker",
        extra_args: Sequence[str] = (),
    ) -> None:
        self.image = image
        self.binary = binary
        self.extra_args = tuple(str(arg) for arg in extra_args)

    def build_command(
        self,
        argv: Sequence[str],
        cwd: Path,
        policy: SandboxPolicy,
        *,
        container_name: str,
    ) -> list[str]:
        """Build the ``docker run`` invocation for ``argv`` under ``policy``."""
        resolved_cwd = _resolve_dir(Path(cwd))
        writable = [_resolve_dir(Path(p)) for p in policy.writable_dirs]
        cwd_rw = resolved_cwd in writable
        cwd_mode = "rw" if cwd_rw else "ro"

        cmd: list[str] = [
            self.binary,
            "run",
            "--rm",
            "--init",
            "--name",
            container_name,
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid",
        ]
        if not policy.network:
            cmd.append("--network=none")
        if policy.memory_mb > 0:
            cmd.append(f"--memory={policy.memory_mb}m")
        if policy.max_processes > 0:
            cmd.append(f"--pids-limit={policy.max_processes}")

        cmd.extend(["-v", f"{resolved_cwd}:/workspace:{cwd_mode}", "-w", "/workspace"])

        extra_idx = 0
        for extra_dir in writable:
            if extra_dir == resolved_cwd:
                continue
            cmd.extend(["-v", f"{extra_dir}:/writable/{extra_idx}:rw"])
            extra_idx += 1

        for key, value in sorted(_scrubbed_env(policy).items()):
            cmd.extend(["-e", f"{key}={value}"])

        cmd.extend(self.extra_args)
        cmd.append(self.image)
        cmd.extend(str(arg) for arg in argv)
        return cmd

    @staticmethod
    def _enforcement(policy: SandboxPolicy) -> tuple[str, ...]:
        markers = ["container", "env", "timeout", "output-cap", "read-only-root"]
        if not policy.network:
            markers.append("network")
        if policy.memory_mb > 0:
            markers.append("memory")
        if policy.max_processes > 0:
            markers.append("processes")
        return tuple(markers)

    def _force_remove(self, container_name: str) -> None:
        try:
            subprocess.run(
                [self.binary, "rm", "-f", container_name],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_KILL_GRACE_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def run(self, argv: Sequence[str], cwd: Path, policy: SandboxPolicy) -> SandboxResult:
        if shutil.which(self.binary) is None:
            raise SandboxUnavailable(f"container binary not found on PATH: {self.binary}")

        argv_tuple = tuple(str(arg) for arg in argv)
        cwd_value = str(cwd)
        enforcement = self._enforcement(policy)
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

        container_name = f"blackbox-{uuid.uuid4().hex[:12]}"
        cmd = self.build_command(argv_tuple, Path(cwd), policy, container_name=container_name)

        popen_kwargs: dict[str, object] = {
            "cwd": cwd_value,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)  # type: ignore[arg-type]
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
            if stream is None:  # pragma: no cover
                continue
            thread = threading.Thread(
                target=capture.drain,
                args=(stream, name),
                name=f"blackbox-docker-{name}",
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
            self._force_remove(container_name)
            _kill_tree(proc)
            _reap(proc)
        except BaseException:
            self._force_remove(container_name)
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
