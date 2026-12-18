"""Import Ouroboros runtime logs into Black Box events.

Source layout (an Ouroboros data directory)::

    logs/events.jsonl          task lifecycle, LLM rounds, breaker, evolution
    logs/tools.jsonl           one row per tool call, sanitized args
    logs/supervisor.jsonl      worker/task supervision events
    state/evolution_reports/*.json   IMPROVED / NEUTRAL / REGRESSED / MIXED

One Ouroboros task id maps to one Black Box run; pass ``task_id`` to import a
single task. Task text and tool arguments are never stored -- only shapes,
lengths and digests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..events import Actor, EventKind
from ..recorder import Recorder
from .base import ImportReport, ReportBuilder, iter_jsonl, read_json, redact_value

_EVENT_KEYS = (
    "task_id",
    "round",
    "model",
    "provider",
    "source",
    "model_category",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "cost_usd",
    "reasoning_effort",
    "ts",
)
_EVAL_KEYS = ("task_id", "task_type", "ok", "duration_sec", "tool_calls", "tool_errors", "response_len", "ts")
_DONE_KEYS = ("task_id", "task_type", "cost_usd", "total_rounds", "prompt_tokens", "completion_tokens", "ts")
_EVOLUTION_KEYS = ("task_id", "direction_id", "verdict", "regressions", "improvements", "ts")


def _task_id(record: dict[str, Any]) -> str | None:
    value = record.get("task_id")
    if isinstance(value, str) and value:
        return value
    task = record.get("task")
    if isinstance(task, dict):
        inner = task.get("id")
        if isinstance(inner, str) and inner:
            return inner
    return None


def _pick(record: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: record[key] for key in keys if key in record and record[key] is not None}


def _shape(value: Any) -> Any:
    """Describe a tool argument without storing any of its string values."""
    if isinstance(value, str):
        return redact_value(value)
    if isinstance(value, dict):
        return {str(key): _shape(item) for key, item in list(value.items())[:50]}
    if isinstance(value, (list, tuple)):
        return [_shape(item) for item in list(value)[:50]]
    return value


class OuroborosAdapter:
    """Import an Ouroboros data dir (or one task of it)."""

    name = "ouroboros"

    def __init__(self, name: str = "ouroboros", task_id: str | None = None) -> None:
        self.name = name
        self.task_id = task_id

    def import_run(self, source: Path, recorder: Recorder) -> ImportReport:
        source = Path(source)
        report = ReportBuilder(self.name, source)
        handlers = {
            "events.jsonl": self._event_record,
            "tools.jsonl": self._tool_record,
            "supervisor.jsonl": self._supervisor_record,
        }
        for filename, handler in handlers.items():
            path = source / "logs" / filename
            if path.is_file():
                self._import_lines(path, handler, recorder, report)
        self._import_evolution_reports(source / "state" / "evolution_reports", recorder, report)
        return report.build()

    # -- shared ------------------------------------------------------------

    def _import_lines(self, path: Path, handler: Any, recorder: Recorder, report: ReportBuilder) -> None:
        for lineno, record, error in iter_jsonl(path):
            if error is not None:
                report.skip(error)
                continue
            if record is None:
                raise RuntimeError("expected parsed record after error check")
            if not self._matches(record):
                continue
            try:
                handler(record, recorder, report)
            except Exception as exc:  # tolerance: one bad row never aborts an import
                report.skip(f"{path.name}:{lineno}: {type(exc).__name__} while mapping")

    def _matches(self, record: dict[str, Any]) -> bool:
        if self.task_id is None:
            return True
        return _task_id(record) == self.task_id

    # -- logs/events.jsonl ---------------------------------------------------

    def _event_record(self, record: dict[str, Any], recorder: Recorder, report: ReportBuilder) -> None:
        etype = str(record.get("type") or "")
        if etype == "task_received":
            task = record.get("task") if isinstance(record.get("task"), dict) else {}
            payload: dict[str, Any] = {
                "event": etype,
                "task_id": task.get("id"),
                "task_type": task.get("type"),
                "chat_id": task.get("chat_id"),
                "ts": record.get("ts"),
            }
            if "text" in task:
                payload["instruction"] = redact_value(task["text"])
            report.record(recorder, EventKind.OBSERVATION, payload)
        elif etype == "llm_round":
            report.record(recorder, EventKind.MODEL_RESPONSE, {"event": etype, **_pick(record, _EVENT_KEYS)})
        elif etype == "task_eval":
            report.record(
                recorder,
                EventKind.EVAL_RESULT,
                {"suite": record.get("task_type") or "task_eval", "event": etype, **_pick(record, _EVAL_KEYS)},
            )
        elif etype == "task_done":
            report.record(recorder, EventKind.NOTE, {"event": etype, **_pick(record, _DONE_KEYS)})
        elif etype == "evolution_report":
            payload = {"suite": "evolution", "event": etype, **_pick(record, _EVOLUTION_KEYS)}
            payload["rollback_recommended"] = str(record.get("verdict") or "").upper() == "REGRESSED"
            report.record(recorder, EventKind.EVAL_RESULT, payload)
        elif etype == "circuit_breaker_triggered":
            payload = {
                "event": etype,
                "consecutive_errors": record.get("consecutive_errors"),
                "paused_until": record.get("paused_until"),
                "ts": record.get("ts"),
            }
            if "last_error" in record:
                payload["last_error"] = redact_value(record["last_error"])
            report.record(recorder, EventKind.RUN_ERROR, payload, actor=Actor.SYSTEM)
        elif etype == "tool_error":
            payload = {"event": etype, "task_id": _task_id(record), "tool": record.get("tool"), "ts": record.get("ts")}
            if "args" in record:
                payload["args"] = _shape(record["args"])
            if "error" in record:
                payload["error"] = redact_value(record["error"])
            report.record(recorder, EventKind.FAILURE, payload)
        elif etype == "commit_test_failure":
            self._commit_test_failure(record, recorder, report)

    # -- logs/tools.jsonl ---------------------------------------------------

    def _tool_record(self, record: dict[str, Any], recorder: Recorder, report: ReportBuilder) -> None:
        if record.get("type") != "tool_call":
            return
        common = {"tool": record.get("tool"), "task_id": _task_id(record), "ts": record.get("ts")}
        report.record(recorder, EventKind.TOOL_CALL, {**common, "args": _shape(record.get("args"))})
        if "result_preview" in record:
            report.record(
                recorder, EventKind.TOOL_RESULT, {**common, "result_preview": redact_value(record["result_preview"])}
            )

    # -- logs/supervisor.jsonl ----------------------------------------------

    def _supervisor_record(self, record: dict[str, Any], recorder: Recorder, report: ReportBuilder) -> None:
        etype = str(record.get("type") or "")
        if etype == "commit_test_failure":
            self._commit_test_failure(record, recorder, report)
        elif etype == "evolution_task_failure_tracked":
            payload = {"event": etype, "task_id": _task_id(record), "ts": record.get("ts")}
            payload.update(_pick(record, ("failure_count", "count", "task_type", "direction_id")))
            for key in ("reason", "error", "last_error"):
                if key in record:
                    payload[key] = redact_value(record[key])
            report.record(recorder, EventKind.FAILURE, payload)
        elif etype in {"worker_crash", "worker_dead_detected", "task_hard_timeout", "crash_storm_detected"}:
            payload = {"event": etype, "task_id": _task_id(record), "ts": record.get("ts")}
            payload.update(_pick(record, ("worker_pid", "pid", "count", "reason_code", "signal")))
            report.record(recorder, EventKind.RUN_ERROR, payload, actor=Actor.SYSTEM)
        elif etype == "worker_sha_verify" and record.get("ok") is False:
            report.record(
                recorder,
                EventKind.FAILURE,
                {
                    "event": etype,
                    "expected_sha": record.get("expected_sha"),
                    "observed_sha": record.get("observed_sha"),
                    "worker_pid": record.get("worker_pid"),
                    "ts": record.get("ts"),
                },
                actor=Actor.SYSTEM,
            )

    def _commit_test_failure(self, record: dict[str, Any], recorder: Recorder, report: ReportBuilder) -> None:
        payload: dict[str, Any] = {"event": "commit_test_failure", "task_id": _task_id(record), "ts": record.get("ts")}
        payload.update(_pick(record, ("tests_failed", "failed", "passed", "returncode", "attempt", "commit", "sha")))
        for key in ("output", "error", "detail", "stderr", "stdout"):
            if key in record:
                payload[key] = redact_value(record[key])
        report.record(recorder, EventKind.FAILURE, payload)

    # -- state/evolution_reports/*.json ---------------------------------------

    def _import_evolution_reports(
        self, directory: Path, recorder: Recorder, report: ReportBuilder
    ) -> None:
        if not directory.is_dir():
            return
        for path in sorted(directory.glob("*.json")):
            data, error = read_json(path)
            if error is not None:
                report.skip(error)
                continue
            if not isinstance(data, dict):
                report.skip(f"{path.name}: not a JSON object")
                continue
            if not self._matches(data):
                continue
            try:
                verdict = str(data.get("verdict") or "UNKNOWN").upper()
                comparison = data.get("comparison") if isinstance(data.get("comparison"), dict) else {}
                tests = data.get("test_comparison") if isinstance(data.get("test_comparison"), dict) else {}
                payload = {
                    "suite": "evolution_report",
                    "verdict": verdict,
                    "task_id": data.get("task_id"),
                    "direction_id": data.get("direction_id"),
                    "direction_label": data.get("direction_label"),
                    "generated_at": data.get("generated_at"),
                    "improvements": len(comparison.get("improvements") or []),
                    "regressions": len(comparison.get("regressions") or []),
                    "tests_passed_before": tests.get("passed_before"),
                    "tests_passed_after": tests.get("passed_after"),
                    "tests_failed_before": tests.get("failed_before"),
                    "tests_failed_after": tests.get("failed_after"),
                    "rollback_recommended": verdict == "REGRESSED",
                    "report": path.stem,
                }
                report.record(recorder, EventKind.EVAL_RESULT, payload)
            except Exception as exc:  # tolerance
                report.skip(f"{path.name}: {type(exc).__name__} while mapping")
