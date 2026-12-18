"""Import Aetheris / Microbrains flight logs into Black Box events.

A flight log is JSONL: a ``flight_log_header`` line, then hash-chained frames::

    {"record_type": "flight_log_header", "schema_version": 1, "frame_count": N,
     "first_tick": ..., "last_tick": ..., "anchor_prev_hash": ..., "head_hash": ...}
    {"tick": 10, "timestamp_ns": ..., "state": ..., "u_nominal": ...,
     "u_filtered": ..., "min_barrier_slack": ..., "aci_q_hat": ...,
     "token_id": ..., "status": "ok", "prev_hash": ..., "frame_hash": ...}

Each frame becomes an OBSERVATION (state hash + safety scalars) and an ACTION
(control inputs). When frames carry ``prev_hash``/``frame_hash`` the chain is
recomputed; a break is recorded as a FAILURE event and the import continues.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..events import Actor, EventKind, canonical_json
from ..recorder import Recorder
from .base import ImportReport, ReportBuilder, iter_jsonl, sanitize

_GENESIS = "0" * 64
_FRAME_CANDIDATES = ("frames.jsonl", "flight_log.jsonl", "flight.jsonl")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def frame_hash(frame: dict[str, Any]) -> str:
    """Recompute the Aetheris frame hash (canonical JSON without frame_hash)."""
    body = {key: value for key, value in frame.items() if key != "frame_hash"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class MicrobrainsAdapter:
    """Import one flight-log JSONL file (or a dir containing one)."""

    name = "microbrains"

    def __init__(self, name: str = "microbrains") -> None:
        self.name = name

    def import_run(self, source: Path, recorder: Recorder) -> ImportReport:
        source = Path(source)
        report = ReportBuilder(self.name, source)
        path = self._resolve(source)
        if path is None:
            report.skip(f"{source.name}: no flight log JSONL found")
            return report.build()
        self._import_flight_log(path, recorder, report)
        return report.build()

    def _resolve(self, source: Path) -> Path | None:
        if source.is_file():
            return source
        if not source.is_dir():
            return None
        for name in _FRAME_CANDIDATES:
            candidate = source / name
            if candidate.is_file():
                return candidate
        for candidate in sorted(source.glob("*.jsonl")):
            try:
                with candidate.open("r", encoding="utf-8-sig", errors="replace") as handle:
                    first = handle.readline()
            except OSError:
                continue
            if "flight_log_header" in first:
                return candidate
        return None

    def _import_flight_log(self, path: Path, recorder: Recorder, report: ReportBuilder) -> None:
        header: dict[str, Any] | None = None
        expected_prev: str | None = None
        chain_ok = True
        source_integrity_ok = True
        frames = 0
        last_hash: str | None = None
        source_blob_ref: str | None = None
        try:
            source_blob_ref = recorder.blob(path.read_bytes())
        except OSError:
            source_integrity_ok = False
        blob_refs = [source_blob_ref] if source_blob_ref else None

        for lineno, record, error in iter_jsonl(path):
            if error is not None:
                source_integrity_ok = False
                report.skip(error)
                continue
            if record is None:
                raise RuntimeError("expected parsed record after error check")
            try:
                if header is None and record.get("record_type") == "flight_log_header":
                    header = record
                    expected_prev = str(record.get("anchor_prev_hash") or _GENESIS)
                    report.record(
                        recorder,
                        EventKind.NOTE,
                        {
                            "event": "flight_log_header",
                            "schema_version": record.get("schema_version"),
                            "frame_count": record.get("frame_count"),
                            "first_tick": record.get("first_tick"),
                            "last_tick": record.get("last_tick"),
                            "head_hash": record.get("head_hash"),
                            "source_blob": source_blob_ref,
                        },
                        actor=Actor.SYSTEM,
                        refs=blob_refs,
                    )
                    continue
                if "tick" not in record and "frame_hash" not in record:
                    report.skip(f"{path.name}:{lineno}: not a flight frame")
                    continue

                frames += 1
                if "prev_hash" in record or "frame_hash" in record:
                    if expected_prev is None:
                        expected_prev = str(record.get("prev_hash") or _GENESIS)
                    if chain_ok and record.get("prev_hash") != expected_prev:
                        report.record(
                            recorder,
                            EventKind.FAILURE,
                            {
                                "reason": "chain_break",
                                "frame_index": frames,
                                "tick": record.get("tick"),
                                "expected_prev": expected_prev,
                                "actual_prev": record.get("prev_hash"),
                            },
                            actor=Actor.SYSTEM,
                            refs=blob_refs,
                        )
                        chain_ok = False
                        source_integrity_ok = False
                    if chain_ok and record.get("frame_hash") != frame_hash(record):
                        report.record(
                            recorder,
                            EventKind.FAILURE,
                            {
                                "reason": "frame_hash_mismatch",
                                "frame_index": frames,
                                "tick": record.get("tick"),
                                "recorded": record.get("frame_hash"),
                                "computed": frame_hash(record),
                            },
                            actor=Actor.SYSTEM,
                            refs=blob_refs,
                        )
                        chain_ok = False
                        source_integrity_ok = False
                    expected_prev = record.get("frame_hash")
                    last_hash = record.get("frame_hash")

                raw_state = record.get("state")
                state_text = canonical_json(sanitize(raw_state))
                exec_trace = raw_state.get("execution") if isinstance(raw_state, dict) else None
                exec_fields: dict[str, Any] = {}
                if isinstance(exec_trace, dict) and exec_trace.get("schema") == "robot-step/1":
                    for k in (
                        "reason",
                        "allowed",
                        "intervened",
                        "decision_stage",
                        "stages",
                        "changes",
                        "observation_age_s",
                        "barrier_slack_measured",
                        "measured_barrier_slack",
                        "profile_revision",
                        "config_digest",
                        "task_progress",
                    ):
                        if k in exec_trace:
                            out_k = "execution_reason" if k == "reason" else k
                            exec_fields[out_k] = exec_trace[k]

                report.record(
                    recorder,
                    EventKind.OBSERVATION,
                    {
                        "tick": record.get("tick"),
                        "timestamp_ns": record.get("timestamp_ns"),
                        "status": record.get("status"),
                        "min_barrier_slack": record.get("min_barrier_slack"),
                        "aci_q_hat": record.get("aci_q_hat"),
                        "token_id": record.get("token_id"),
                        "state_hash": _sha256(state_text),
                        "state_chars": len(state_text),
                        **exec_fields,
                    },
                    refs=blob_refs,
                )
                report.record(
                    recorder,
                    EventKind.ACTION,
                    {
                        "tick": record.get("tick"),
                        "timestamp_ns": record.get("timestamp_ns"),
                        "status": record.get("status"),
                        "u_nominal": record.get("u_nominal"),
                        "u_filtered": record.get("u_filtered"),
                    },
                    refs=blob_refs,
                )
            except Exception as exc:  # tolerance
                source_integrity_ok = False
                report.skip(f"{path.name}:{lineno}: {type(exc).__name__} while mapping")

        if header is not None and chain_ok:
            declared = header.get("frame_count")
            if isinstance(declared, int) and declared != frames:
                source_integrity_ok = False
                report.record(
                    recorder,
                    EventKind.FAILURE,
                    {"reason": "frame_count_mismatch", "declared": declared, "observed": frames},
                    actor=Actor.SYSTEM,
                    refs=blob_refs,
                )
            if last_hash is not None and header.get("head_hash") not in (None, last_hash):
                source_integrity_ok = False
                report.record(
                    recorder,
                    EventKind.FAILURE,
                    {"reason": "head_hash_mismatch", "declared": header.get("head_hash"), "observed": last_hash},
                    actor=Actor.SYSTEM,
                    refs=blob_refs,
                )

        report.record(
            recorder,
            EventKind.NOTE,
            {
                "event": "flight_log_import_summary",
                "source_integrity_ok": source_integrity_ok and frames > 0,
                "source_blob": source_blob_ref,
                "frames_imported": frames,
            },
            actor=Actor.SYSTEM,
            refs=blob_refs,
        )
