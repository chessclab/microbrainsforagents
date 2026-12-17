"""Task suites: execute cases in a sandbox and score the results.

The judge codes against the ``SandboxRunner`` protocol from
``blackbox.sandbox.runner``. That module is a sibling deliverable built in
parallel, so when it is not importable yet we fall back to a local structural
copy of the protocol.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol, Sequence

from pydantic import BaseModel, Field

from ..sandbox.policy import SandboxPolicy, SandboxResult

try:  # pragma: no cover - depends on a sibling deliverable
    from ..sandbox.runner import SandboxRunner
except ImportError:  # pragma: no cover - runner.py may not exist yet

    class SandboxRunner(Protocol):
        """Minimal structural copy of the sandbox runner contract."""

        def run(
            self, argv: Sequence[str], cwd: Path, policy: SandboxPolicy
        ) -> SandboxResult: ...


class Case(BaseModel):
    """One executable check in a suite."""

    id: str
    argv: list[str]
    cwd: str | None = None
    timeout_s: float = 60.0
    expect_exit: int = 0
    expect_stdout_contains: str | None = None
    weight: float = 1.0
    tags: list[str] = Field(default_factory=list)
    env_overrides: dict[str, str] = Field(default_factory=dict)


class Suite(BaseModel):
    """A named collection of cases."""

    name: str
    cases: list[Case]


class CaseResult(BaseModel):
    """Judged outcome of a single case."""

    case_id: str
    passed: bool
    score: float
    duration_s: float
    detail: str = ""
    stdout: str = ""
    stderr: str = ""


class SuiteResult(BaseModel):
    """Aggregated outcome of a whole suite."""

    suite: str
    passed: bool
    mean_score: float
    cases: list[CaseResult]


def _resolve_cwd(workdir: Path, cwd: str | None) -> Path:
    if not cwd:
        return workdir
    path = Path(cwd)
    return path if path.is_absolute() else workdir / path


def _as_text(value: Any) -> str:
    return "" if value is None else str(value)


def _duration(value: Any, fallback: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return fallback


def _run_case(case: Case, runner: SandboxRunner, workdir: Path) -> CaseResult:
    cwd = _resolve_cwd(workdir, case.cwd)
    policy = SandboxPolicy(timeout_s=case.timeout_s, env_overrides=dict(case.env_overrides))
    started = time.perf_counter()
    try:
        result = runner.run(list(case.argv), cwd, policy)
    except Exception as exc:  # a broken runner must not abort the whole suite
        elapsed = time.perf_counter() - started
        return CaseResult(
            case_id=case.id,
            passed=False,
            score=0.0,
            duration_s=round(elapsed, 6),
            detail=f"runner error: {type(exc).__name__}: {exc}",
        )

    elapsed = time.perf_counter() - started
    exit_code = getattr(result, "exit_code", None)
    timed_out = bool(getattr(result, "timed_out", False))
    stdout = _as_text(getattr(result, "stdout", ""))
    stderr = _as_text(getattr(result, "stderr", ""))
    duration_s = _duration(getattr(result, "duration_s", None), elapsed)

    problems: list[str] = []
    if timed_out:
        problems.append(f"timed out after {case.timeout_s:g}s")
    elif exit_code is None:
        problems.append("no exit code (killed or crashed)")
    elif exit_code != case.expect_exit:
        problems.append(f"exit {exit_code} != expected {case.expect_exit}")
    if case.expect_stdout_contains is not None and case.expect_stdout_contains not in stdout:
        problems.append(f"stdout missing {case.expect_stdout_contains!r}")

    passed = not problems
    return CaseResult(
        case_id=case.id,
        passed=passed,
        score=1.0 if passed else 0.0,
        duration_s=round(duration_s, 6),
        detail="; ".join(problems) if problems else "ok",
        stdout=stdout,
        stderr=stderr,
    )


def run_suite(suite: Suite, runner: SandboxRunner, workdir: Path) -> SuiteResult:
    """Run every case and aggregate the outcomes.

    A failing (or crashing, or timing-out) case is reported, never raised.
    ``passed`` is true only when the suite has at least one case and every case
    passed; an empty suite fails closed. ``mean_score`` is the weight-averaged
    case score (weights are clamped at zero).
    """
    workdir = Path(workdir)
    results = [_run_case(case, runner, workdir) for case in suite.cases]
    weights = [max(case.weight, 0.0) for case in suite.cases]
    total_weight = sum(weights)
    if results and total_weight > 0:
        mean_score = sum(r.score * w for r, w in zip(results, weights)) / total_weight
    elif results:
        mean_score = sum(r.score for r in results) / len(results)
    else:
        mean_score = 0.0
    return SuiteResult(
        suite=suite.name,
        passed=bool(results) and all(r.passed for r in results),
        mean_score=mean_score,
        cases=results,
    )
