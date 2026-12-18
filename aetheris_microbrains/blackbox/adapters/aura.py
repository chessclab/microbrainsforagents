"""Import Aura OS ledgers into Black Box events.

Sources (an Aura data dir)::

    flight/ledger.jsonl           hash-chained FlightRecorder entries
    cognitive_event_log.json      JSON array of CognitiveEventLog entries

Flight ledger entries become NOTE/APPROVAL events (APPROVAL when a judge or an
approval-like kind is present) and their ``prevHash`` linkage is checked --
a break is a FAILURE, not a crash. Cognitive events become ACTION /
OBSERVATION / EVAL_RESULT events, keeping the causal ``parentEventId`` /
``traceId`` linkage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..events import Actor, EventKind
from ..recorder import Recorder
from .base import ImportReport, ReportBuilder, iter_jsonl, read_json

_APPROVAL_WORDS = ("approval", "approve", "commit", "promotion", "promote", "apply", "gate")

_TRANSPARENCY_KINDS: dict[str, EventKind] = {
    "tool_requested": EventKind.ACTION,
    "pause_requested": EventKind.ACTION,
    "plan_revised": EventKind.ACTION,
    "risk_changed": EventKind.ACTION,
    "tool_completed": EventKind.OBSERVATION,
    "evidence_added": EventKind.OBSERVATION,
    "task_interpreted": EventKind.OBSERVATION,
    "pause_decision": EventKind.OBSERVATION,
    "coordination_degradation": EventKind.OBSERVATION,
    "verification_completed": EventKind.EVAL_RESULT,
    "outcome_committed": EventKind.EVAL_RESULT,
    "feedback_veto": EventKind.EVAL_RESULT,
    "task_refused": EventKind.EVAL_RESULT,
    "self_modification": EventKind.EVAL_RESULT,
}

_COGNITIVE_KEYS = {
    "kind",
    "task_id",
    "status",
    "risk_level",
    "artifact_refs",
    "claim_refs",
}


class AuraAdapter:
    """Import an Aura data dir (flight ledger + cognitive event log)."""

    name = "aura"

    def __init__(self, name: str = "aura") -> None:
        self.name = name

    def import_run(self, source: Path, recorder: Recorder) -> ImportReport:
        source = Path(source)
        report = ReportBuilder(self.name, source)
        ledger = self._find(source, "flight/ledger.jsonl", "ledger.jsonl")
        if ledger is not None:
            self._import_ledger(ledger, recorder, report)
        cognitive = self._find(
            source, "cognitive_event_log.json", "data/cognitive_event_log.json"
        )
        if cognitive is not None:
            self._import_cognitive(cognitive, recorder, report)
        return report.build()

    def _find(self, source: Path, *relative: str) -> Path | None:
        if source.is_file():
            names = {Path(rel).name for rel in relative}
            return source if source.name in names else None
        for rel in relative:
            candidate = source / rel
            if candidate.is_file():
                return candidate
        return None

    # -- flight/ledger.jsonl -------------------------------------------------

    def _import_ledger(self, path: Path, recorder: Recorder, report: ReportBuilder) -> None:
        prev_hash: str | None = None
        for lineno, record, error in iter_jsonl(path):
            if error is not None:
                report.skip(error)
                continue
            if record is None:
                raise RuntimeError("expected parsed record after error check")
            try:
                current_prev = record.get("prevHash")
                if current_prev != prev_hash:
                    report.record(
                        recorder,
                        EventKind.FAILURE,
                        {
                            "reason": "ledger_chain_break",
                            "seq": record.get("seq"),
                            "expected_prev": prev_hash,
                            "actual_prev": current_prev,
                        },
                        actor=Actor.SYSTEM,
                    )
                prev_hash = record.get("hash")

                kind_name = str(record.get("kind") or "event")
                lowered = kind_name.lower()
                event_kind = (
                    EventKind.APPROVAL
                    if record.get("judgeId") or any(word in lowered for word in _APPROVAL_WORDS)
                    else EventKind.NOTE
                )
                payload: dict[str, Any] = {
                    "seq": record.get("seq"),
                    "at": record.get("at"),
                    "kind": kind_name,
                    "artifact_hash": record.get("artifactHash"),
                    "witness_id": record.get("witnessId"),
                    "judge_id": record.get("judgeId"),
                }
                if "summary" in record:
                    payload["summary"] = record["summary"]  # content key: hashed on emit
                if record.get("payload") is not None:
                    payload["payload"] = record["payload"]  # sanitized on emit
                report.record(
                    recorder,
                    event_kind,
                    {key: value for key, value in payload.items() if value is not None},
                    actor=Actor.SYSTEM,
                )
            except Exception as exc:  # tolerance
                report.skip(f"{path.name}:{lineno}: {type(exc).__name__} while mapping")

    # -- cognitive_event_log.json ---------------------------------------------

    def _import_cognitive(self, path: Path, recorder: Recorder, report: ReportBuilder) -> None:
        data, error = read_json(path)
        if error is not None:
            report.skip(error)
            return
        if not isinstance(data, list):
            report.skip(f"{path.name}: expected a JSON array")
            return
        for position, entry in enumerate(data):
            if not isinstance(entry, dict):
                report.skip(f"{path.name}[{position}]: not a JSON object")
                continue
            try:
                self._map_cognitive(entry, recorder, report)
            except Exception as exc:  # tolerance
                report.skip(f"{path.name}[{position}]: {type(exc).__name__} while mapping")

    def _map_cognitive(self, entry: dict[str, Any], recorder: Recorder, report: ReportBuilder) -> None:
        event_type = str(entry.get("type") or "Observation")
        data = entry.get("data") if isinstance(entry.get("data"), dict) else {}
        kind = data.get("kind") if isinstance(data.get("kind"), str) else None
        event_kind = self._cognitive_kind(event_type, kind)

        payload: dict[str, Any] = {
            "event_id": entry.get("id"),
            "type": event_type,
            "trace_id": entry.get("traceId"),
            "parent_event_id": entry.get("parentEventId"),
            "timestamp": entry.get("timestamp"),
            "source": entry.get("source"),
            "kind": kind,
            "task_id": data.get("task_id"),
            "status": data.get("status"),
            "risk_level": data.get("risk_level"),
            "artifact_refs": data.get("artifact_refs"),
            "claim_refs": data.get("claim_refs"),
            "tokens": entry.get("tokens"),
            "cost": entry.get("cost"),
            "model": entry.get("model"),
            "kolmogorov_weight": entry.get("kolmogorovWeight"),
        }
        payload = {key: value for key, value in payload.items() if value is not None}
        extra = {key: value for key, value in data.items() if key not in _COGNITIVE_KEYS}
        if extra:
            payload["data"] = extra  # rationale summaries, content and secrets are hashed on emit
        report.record(recorder, event_kind, payload, actor=Actor.SYSTEM)

    def _cognitive_kind(self, event_type: str, kind: str | None) -> EventKind:
        if kind is not None and kind in _TRANSPARENCY_KINDS:
            return _TRANSPARENCY_KINDS[kind]
        lowered = event_type.lower()
        if lowered in {"action", "plan", "tool", "toolcall"}:
            return EventKind.ACTION
        if lowered in {"evaluation", "verification", "eval", "decision"}:
            return EventKind.EVAL_RESULT
        return EventKind.OBSERVATION
