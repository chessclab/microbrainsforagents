"""Sandbox contracts shared by the runner and the judge."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

DEFAULT_ENV_ALLOWLIST = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "PYTHONPATH",
    "PYTHONHOME",
    "LANG",
    "LC_ALL",
)


@dataclass(frozen=True)
class SandboxPolicy:
    """What a sandboxed process may consume and touch.

    ``network`` is advisory unless the runner has OS-level support: the default
    runner cannot enforce it, and must say so in its result.
    """

    timeout_s: float = 60.0
    memory_mb: int = 512
    max_processes: int = 16
    max_output_bytes: int = 1_000_000
    network: bool = False
    writable_dirs: tuple[Path, ...] = ()
    env_allowlist: tuple[str, ...] = DEFAULT_ENV_ALLOWLIST
    env_overrides: Mapping[str, str] = field(default_factory=dict)


@dataclass
class SandboxResult:
    argv: tuple[str, ...]
    cwd: str
    exit_code: int | None
    timed_out: bool
    duration_s: float
    stdout: str
    stderr: str
    truncated: bool = False
    killed_reason: str | None = None
    enforcement: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out
