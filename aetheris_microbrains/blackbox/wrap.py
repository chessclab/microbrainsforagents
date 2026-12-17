"""Zero-friction command wrapper (``bb wrap``) for any agent or test invocation."""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from .events import Actor, EventKind
from .recorder import Recorder
from .sandbox import SandboxPolicy, SandboxRunner, SubprocessSandbox

__all__ = ["WrapReport", "wrap_command"]


class WrapReport(BaseModel):
    """Summary returned by :func:`wrap_command`."""

    run_id: str
    run_dir: str
    command: list[str]
    exit_code: int | None
    timed_out: bool
    duration_s: float
    diff_blob: str | None = None
    gate_decision: str | None = None


def _split_command(cmd: str) -> list[str]:
    if os.name == "nt":
        tokens = shlex.split(cmd, posix=False)
        cleaned: list[str] = []
        for token in tokens:
            if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
                cleaned.append(token[1:-1])
            else:
                cleaned.append(token)
        return cleaned
    return shlex.split(cmd)


def _git_output(cwd: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _git_diff(cwd: Path) -> str | None:
    diff = _git_output(cwd, "diff", "HEAD")
    if diff is None:
        diff = _git_output(cwd, "diff")
    return diff if diff and diff.strip() else None


def wrap_command(
    argv: Sequence[str],
    run_dir: Path | str,
    *,
    cwd: Path | str | None = None,
    agent: str = "wrapped",
    parent_run_id: str | None = None,
    policy: SandboxPolicy | None = None,
    sandbox: SandboxRunner | None = None,
    gate_cmd: str | Sequence[str] | None = None,
) -> WrapReport:
    """Execute ``argv`` inside a Black Box run, capturing output, git diff and optional gate."""
    cmd_list = [str(arg) for arg in argv]
    if not cmd_list:
        raise ValueError("argv must not be empty")

    work_dir = Path(cwd) if cwd is not None else Path.cwd()
    active_policy = policy or SandboxPolicy()
    active_sandbox: SandboxRunner = sandbox or SubprocessSandbox()
    target_dir = Path(run_dir)

    diff_blob: str | None = None
    gate_decision: str | None = None

    recorder = Recorder.open(
        target_dir,
        agent=agent,
        parent_run_id=parent_run_id,
        metadata={"wrapped_command": cmd_list},
    )
    status = "failed"
    try:
        pre_head = _git_output(work_dir, "rev-parse", "HEAD")
        pre_status = _git_output(work_dir, "status", "--porcelain")
        if pre_head is not None:
            recorder.record(
                EventKind.STATE_SNAPSHOT,
                {
                    "phase": "pre",
                    "git_head": pre_head.strip(),
                    "dirty": bool(pre_status and pre_status.strip()),
                },
                actor=Actor.SYSTEM,
            )

        recorder.record(
            EventKind.TOOL_CALL,
            {"tool": "command", "argv": cmd_list, "cwd": str(work_dir)},
            actor=Actor.AGENT,
        )
        result = active_sandbox.run(cmd_list, work_dir, active_policy)
        recorder.record(
            EventKind.TOOL_RESULT,
            {
                "tool": "command",
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "duration_s": result.duration_s,
                "ok": result.ok,
                "enforcement": list(result.enforcement),
            },
            actor=Actor.SANDBOX,
        )

        if result.stdout:
            recorder.record_blob(
                EventKind.OBSERVATION,
                {"stream": "stdout", "truncated": result.truncated},
                result.stdout,
                actor=Actor.SANDBOX,
                filename="stdout.txt",
            )
        if result.stderr:
            recorder.record_blob(
                EventKind.OBSERVATION,
                {"stream": "stderr", "truncated": result.truncated},
                result.stderr,
                actor=Actor.SANDBOX,
                filename="stderr.txt",
            )

        recorder.record(
            EventKind.BUDGET,
            {"amount": result.duration_s, "unit": "seconds", "kind": "wall_time"},
            actor=Actor.SANDBOX,
        )

        diff_text = _git_diff(work_dir)
        if diff_text is not None:
            diff_event = recorder.record_blob(
                EventKind.CODE_DIFF,
                {"source": "git_diff"},
                diff_text,
                actor=Actor.AGENT,
                filename="changes.diff",
            )
            blob_ref = diff_event.payload.get("blob")
            diff_blob = str(blob_ref) if blob_ref is not None else None

        if gate_cmd is not None:
            gate_argv = (
                _split_command(gate_cmd)
                if isinstance(gate_cmd, str)
                else [str(part) for part in gate_cmd]
            )
            gate_result = active_sandbox.run(gate_argv, work_dir, active_policy)
            recorder.record(
                EventKind.EVAL_RESULT,
                {
                    "suite": "wrap_gate",
                    "passed": gate_result.ok,
                    "exit_code": gate_result.exit_code,
                    "timed_out": gate_result.timed_out,
                    "duration_s": gate_result.duration_s,
                },
                actor=Actor.JUDGE,
            )
            gate_decision = "accept" if gate_result.ok else "reject"
            recorder.record(
                EventKind.GATE_DECISION,
                {
                    "decision": gate_decision,
                    "suite": "wrap_gate",
                    "exit_code": gate_result.exit_code,
                },
                actor=Actor.JUDGE,
            )

        if result.ok and gate_decision in (None, "accept"):
            status = "completed"
    finally:
        recorder.close(status=status)

    return WrapReport(
        run_id=recorder.run_id,
        run_dir=str(target_dir),
        command=cmd_list,
        exit_code=result.exit_code,
        timed_out=result.timed_out,
        duration_s=result.duration_s,
        diff_blob=diff_blob,
        gate_decision=gate_decision,
    )
