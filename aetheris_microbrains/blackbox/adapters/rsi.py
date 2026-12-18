"""Import RSI / ECHO evidence and eval ledgers into Black Box events.

Sources (a repo root or any directory holding the ledgers)::

    evidence.jsonl       AttemptEvidence rows + attempt_start/attempt_end
    eval_ledger.jsonl    EvalResult rows (exam-gate and decision records)

Attempt lifecycles map to TOOL_CALL / TOOL_RESULT; settled attempt evidence
maps to ACTION (the attempt) plus OBSERVATION (its outcome), and a failed
attempt also records a FAILURE. Eval ledger rows map to EVAL_RESULT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..events import EventKind
from ..recorder import Recorder
from .base import ImportReport, ReportBuilder, iter_jsonl

_EVIDENCE_KEYS = (
    "evidence_id",
    "attempt_id",
    "task_id",
    "family",
    "cluster_id",
    "split",
    "proposed_route",
    "executed_route",
    "fallback_used",
    "artifact_hash",
    "artifact_stage",
    "protocol_id",
    "latency_ms",
    "ts",
)
_OUTCOME_KEYS = ("evidence_id", "disposition", "correctness", "failure_class")
_FAILED_DISPOSITIONS = {"failed", "error"}


def _pick(record: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: record[key] for key in keys if key in record}


class RSIAdapter:
    """Import AttemptEvidence JSONL and eval_ledger.jsonl."""

    name = "rsi"

    def __init__(self, name: str = "rsi") -> None:
        self.name = name

    def import_run(self, source: Path, recorder: Recorder) -> ImportReport:
        source = Path(source)
        report = ReportBuilder(self.name, source)
        for path in self._evidence_paths(source):
            self._import_evidence(path, recorder, report)
        ledger = source / "eval_ledger.jsonl"
        if ledger.is_file():
            self._import_eval_ledger(ledger, recorder, report)
        return report.build()

    def _evidence_paths(self, source: Path) -> list[Path]:
        candidates = [
            source / "evidence.jsonl",
            source / "evidence" / "evidence.jsonl",
            source / "state" / "evidence" / "evidence.jsonl",
            source / ".echo" / "state" / "evidence" / "evidence.jsonl",
        ]
        found = [path for path in candidates if path.is_file()]
        if not found and source.is_dir():
            found = sorted(path for path in source.glob("*evidence*.jsonl") if path.is_file())
        return found[:5]

    # -- AttemptEvidence -----------------------------------------------------

    def _import_evidence(self, path: Path, recorder: Recorder, report: ReportBuilder) -> None:
        for lineno, record, error in iter_jsonl(path):
            if error is not None:
                report.skip(error)
                continue
            if record is None:
                raise RuntimeError("expected parsed record after error check")
            try:
                recognised = self._map_evidence(record, recorder, report)
            except Exception as exc:  # tolerance
                report.skip(f"{path.name}:{lineno}: {type(exc).__name__} while mapping")
                continue
            if not recognised:
                report.skip(f"{path.name}:{lineno}: unrecognized evidence record")

    def _map_evidence(self, record: dict[str, Any], recorder: Recorder, report: ReportBuilder) -> bool:
        common = _pick(record, _EVIDENCE_KEYS)
        if "extra" in record:
            common["extra"] = record["extra"]  # sanitized on emit

        lifecycle = record.get("lifecycle")
        if lifecycle == "attempt_start":
            report.record(recorder, EventKind.TOOL_CALL, {"lifecycle": lifecycle, **common})
            return True
        if lifecycle == "attempt_end":
            report.record(
                recorder,
                EventKind.TOOL_RESULT,
                {
                    "lifecycle": lifecycle,
                    "attempt_id": record.get("attempt_id"),
                    "disposition": record.get("disposition"),
                    "ts": record.get("ts"),
                },
            )
            return True

        if not any(key in record for key in ("evidence_id", "attempt_id", "task_id", "executed_route")):
            return False

        report.record(recorder, EventKind.ACTION, {"phase": "attempt", **common})
        outcome = _pick(record, _OUTCOME_KEYS)
        if outcome:
            report.record(recorder, EventKind.OBSERVATION, outcome)
        if record.get("correctness") is False or record.get("disposition") in _FAILED_DISPOSITIONS:
            report.record(
                recorder,
                EventKind.FAILURE,
                {
                    "evidence_id": record.get("evidence_id"),
                    "task_id": record.get("task_id"),
                    "disposition": record.get("disposition"),
                    "failure_class": record.get("failure_class"),
                },
            )
        return True

    # -- eval_ledger.jsonl -----------------------------------------------------

    def _import_eval_ledger(self, path: Path, recorder: Recorder, report: ReportBuilder) -> None:
        for lineno, record, error in iter_jsonl(path):
            if error is not None:
                report.skip(error)
                continue
            if record is None:
                raise RuntimeError("expected parsed record after error check")
            try:
                self._map_eval(record, recorder, report)
            except Exception as exc:  # tolerance
                report.skip(f"{path.name}:{lineno}: {type(exc).__name__} while mapping")

    def _map_eval(self, record: dict[str, Any], recorder: Recorder, report: ReportBuilder) -> None:
        payload: dict[str, Any] = {"suite": str(record.get("tag") or record.get("gate") or "eval")}
        if "passed" in record:
            payload["passed"] = bool(record["passed"])
            payload["score"] = record.get("score")
        elif "decision" in record:
            payload["passed"] = bool(record["decision"])
            payload["score"] = record.get("mean_delta")
        else:
            payload["score"] = record.get("score")
        payload.update(_pick(record, ("task_id", "version", "duration_ms", "timestamp", "ts", "claim", "gate")))
        for key in ("old", "new", "regressions", "improvements"):
            if key in record:
                payload[key] = record[key]  # sanitized on emit
        for key in ("detail", "error", "message"):
            if key in record:
                payload[key] = record[key]  # content keys are hashed on emit
        report.record(recorder, EventKind.EVAL_RESULT, payload)
