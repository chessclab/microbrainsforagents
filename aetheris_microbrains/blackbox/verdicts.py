"""Consume recorded evolution verdicts and decide accept / reject / rollback.

Ouroboros already computes IMPROVED / NEUTRAL / REGRESSED / MIXED verdicts and
stores them, but nothing acts on them. This module turns a recorded run into a
gate decision and can append that decision to the run's hash-chained log.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
from typing import Literal

from pydantic import BaseModel, Field

from .events import Actor, Event, EventKind
from .log import ChainError, EventLog
from .store import BlobStore, Index

Decision = Literal["accept", "reject", "rollback", "insufficient_evidence"]
_SOURCE_INTEGRITY_REASONS = frozenset(
    {"chain_break", "frame_hash_mismatch", "frame_count_mismatch", "head_hash_mismatch"}
)


class VerdictGateReport(BaseModel):
    run_id: str
    verdicts: list[str] = Field(default_factory=list)
    decision: Decision
    rollback_recommended: bool
    integrity_verified: bool = True
    source_integrity_verified: bool = True
    artifacts_verified: bool = True
    evidence_available: bool = True
    missing_artifacts: list[str] = Field(default_factory=list)
    replayable: bool = True
    reasons: list[str] = Field(default_factory=list)
    baseline: dict[str, float] = Field(default_factory=dict)
    candidate: dict[str, float] = Field(default_factory=dict)
    evidence: list[str] = Field(default_factory=list)


def _verdict_events(events: list[Event]) -> list[Event]:
    """Evolution eval results: anything carrying a verdict or an evolution suite."""
    out: list[Event] = []
    for event in events:
        if event.kind != EventKind.EVAL_RESULT:
            continue
        payload = event.payload
        if payload.get("verdict") or payload.get("suite") in {"evolution", "evolution_report"}:
            out.append(event)
    return out


def _as_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _has_source_integrity_failure(events: list[Event]) -> bool:
    for event in events:
        if event.kind == EventKind.FAILURE and event.payload.get("reason") in _SOURCE_INTEGRITY_REASONS:
            return True
        if (
            event.kind == EventKind.NOTE
            and event.payload.get("event") == "flight_log_import_summary"
            and event.payload.get("source_integrity_ok") is False
        ):
            return True
    return False


def evaluate_events(events: list[Event], run_id: str = "") -> VerdictGateReport:
    """Decide what to do with a run's recorded evolution verdicts.

    Conservative by construction: any source evidence integrity failure, any
    REGRESSED verdict, any explicit rollback_recommended flag, or any test
    regression rejects or rolls back the change even if another report in the
    same run improved.
    """
    from ..evidence_snapshot import external_observation
    source_ok = not external_observation(events) and not _has_source_integrity_failure(events)
    reports = _verdict_events(events)
    if not reports:
        if not source_ok:
            return VerdictGateReport(
                run_id=run_id,
                decision="reject",
                rollback_recommended=False,
                source_integrity_verified=False,
                reasons=["source evidence integrity failure recorded"],
            )
        return VerdictGateReport(
            run_id=run_id,
            decision="insufficient_evidence",
            rollback_recommended=False,
            reasons=["no evolution verdict recorded"],
        )

    verdicts = [str(event.payload.get("verdict") or "UNKNOWN").upper() for event in reports]
    baseline = {"tests_passed": 0.0, "tests_failed": 0.0, "regressions": 0.0}
    candidate = {"tests_passed": 0.0, "tests_failed": 0.0, "regressions": 0.0}
    per_report_reject = False
    per_report_reasons: list[str] = []
    for idx, event in enumerate(reports, start=1):
        payload = event.payload
        passed_before = _as_float(payload.get("tests_passed_before"))
        failed_before = _as_float(payload.get("tests_failed_before"))
        passed_after = _as_float(payload.get("tests_passed_after"))
        failed_after = _as_float(payload.get("tests_failed_after"))
        baseline["tests_passed"] += passed_before
        baseline["tests_failed"] += failed_before
        candidate["tests_passed"] += passed_after
        candidate["tests_failed"] += failed_after
        candidate["regressions"] += _as_float(payload.get("regressions"))

        suite_label = str(payload.get("name") or payload.get("suite") or f"report#{idx}")
        if failed_after > failed_before:
            per_report_reject = True
            per_report_reasons.append(
                f"test failures increased in {suite_label} ({failed_before:.0f} -> {failed_after:.0f})"
            )
        if passed_after < passed_before:
            per_report_reject = True
            per_report_reasons.append(
                f"passing tests decreased in {suite_label} ({passed_before:.0f} -> {passed_after:.0f})"
            )

    reasons: list[str] = []
    rollback = False
    reject = False

    if not source_ok:
        reject = True
        reasons.append("source evidence integrity failure recorded")
    if "REGRESSED" in verdicts:
        rollback = True
        reasons.append("verdict REGRESSED")
    if any(event.payload.get("rollback_recommended") is True for event in reports):
        rollback = True
        reasons.append("report explicitly recommends rollback")
    if per_report_reject:
        reject = True
        reasons.extend(per_report_reasons)
    if candidate["regressions"] > 0:
        reject = True
        reasons.append(f"recorded regression(s): {candidate['regressions']:.0f}")
    if "MIXED" in verdicts:
        reject = True
        reasons.append("verdict MIXED needs human review")
    if not rollback and not reject and any(v not in {"IMPROVED", "NEUTRAL"} for v in verdicts):
        reject = True
        reasons.append(f"unrecognized verdict(s): {sorted(set(verdicts))}")

    if rollback:
        decision: Decision = "rollback"
    elif reject:
        decision = "reject"
    else:
        decision = "accept"

    return VerdictGateReport(
        run_id=run_id,
        verdicts=verdicts,
        decision=decision,
        rollback_recommended=rollback,
        source_integrity_verified=source_ok,
        reasons=reasons,
        baseline=baseline,
        candidate=candidate,
        evidence=[event.hash or event.event_id for event in reports],
    )


def evaluate_evolution_run(
    run_dir: Path | str,
    *,
    require_evidence: bool = False,
) -> VerdictGateReport:
    root = Path(run_dir)
    try:
        log = EventLog(root / "events.jsonl")
        log.verify()
        events = list(log.iter_events())
    except (ChainError, OSError, ValueError) as exc:
        return VerdictGateReport(
            run_id="",
            decision="reject",
            rollback_recommended=True,
            integrity_verified=False,
            source_integrity_verified=False,
            artifacts_verified=False,
            evidence_available=False,
            replayable=False,
            reasons=[f"event log integrity failure: {exc}"],
        )
    report = evaluate_events(events, run_id=events[0].run_id if events else "")

    verdict_reports = _verdict_events(events)
    verdict_refs = sorted(
        {
            ref
            for event in verdict_reports
            for ref in event.refs
            if isinstance(ref, str) and ref
        }
    )
    unbacked_verdicts = [
        event
        for event in verdict_reports
        if not any(isinstance(ref, str) and ref for ref in event.refs)
    ]

    refs = sorted({ref for event in events for ref in event.refs if isinstance(ref, str) and ref})
    blobs_dir = root / "blobs"
    missing: list[str] = []
    artifacts_ok = True
    corrupted: list[str] = []
    if refs:
        blobs = BlobStore(blobs_dir)
        for digest in refs:
            if not blobs.has(digest):
                missing.append(digest)
                continue
            try:
                data = blobs.get(digest)
                actual = hashlib.sha256(data).hexdigest()
            except OSError:
                missing.append(digest)
                continue
            if actual != digest:
                artifacts_ok = False
                corrupted.append(digest)

    evidence_available = len(missing) == 0
    reasons = list(report.reasons)
    decision = report.decision
    rollback = report.rollback_recommended
    if not artifacts_ok:
        decision = "reject"
        reasons.append(f"corrupted artifact blob(s): {corrupted[:5]}")
    if require_evidence and not verdict_refs:
        evidence_available = False
        decision = "reject"
        reasons.append("no evidence artifacts bound to verdict event(s)")
    elif require_evidence and unbacked_verdicts:
        evidence_available = False
        decision = "reject"
        reasons.append("verdict event(s) missing bound evidence artifacts")
    elif require_evidence and not evidence_available:
        decision = "reject"
        reasons.append(f"required evidence artifact(s) unavailable: {missing[:5]}")
    replayable = (
        report.integrity_verified
        and report.source_integrity_verified
        and artifacts_ok
        and evidence_available
    )
    return report.model_copy(
        update={
            "decision": decision,
            "rollback_recommended": rollback,
            "artifacts_verified": artifacts_ok,
            "evidence_available": evidence_available,
            "missing_artifacts": missing,
            "replayable": replayable,
            "reasons": reasons,
        }
    )


def record_decision(run_dir: Path | str, report: VerdictGateReport) -> Event:
    """Append the gate decision to the run's log (never rewrites history)."""
    root = Path(run_dir)
    log = EventLog(root / "events.jsonl")
    event = log.append(
        Event(
            seq=0,
            run_id=log.run_id,
            kind=EventKind.GATE_DECISION,
            actor=Actor.JUDGE,
            payload=report.model_dump(mode="json"),
        )
    )
    index = Index(root / "index.db")
    try:
        index.add_event(event)
    finally:
        index.close()
    return event
