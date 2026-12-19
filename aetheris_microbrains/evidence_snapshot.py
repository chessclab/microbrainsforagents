"""Black Box event vocabulary and verified snapshots shared by offline readers."""

from __future__ import annotations

import hashlib
from hashlib import sha256
import json
import math
import re
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from typing import Any
from .core.secrets import redact_secrets

SCHEMA_VERSION = "0.1.0"


class EventKind(str, Enum):
    RUN_START = "run.start"
    RUN_END = "run.end"
    RUN_ERROR = "run.error"
    MODEL_REQUEST = "model.request"
    MODEL_RESPONSE = "model.response"
    TOOL_CALL = "tool.call"
    TOOL_RESULT = "tool.result"
    ACTION = "action"
    OBSERVATION = "observation"
    STATE_SNAPSHOT = "state.snapshot"
    CODE_DIFF = "code.diff"
    EVAL_RESULT = "eval.result"
    GATE_DECISION = "gate.decision"
    ROLLBACK = "rollback"
    FAILURE = "failure.record"
    APPROVAL = "approval"
    BUDGET = "budget.update"
    NOTE = "note"


class Actor(str, Enum):
    AGENT = "agent"
    HUMAN = "human"
    JUDGE = "judge"
    SANDBOX = "sandbox"
    SYSTEM = "system"


def canonical_json(data: Any) -> str:
    """Stable serialization used for hashing and signing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ChainError(RuntimeError):
    """Raised when a log has been tampered with or is internally inconsistent."""


class WireEvent(SimpleNamespace):
    """Strict stdlib view of the sealed Recorder format."""

    @classmethod
    def model_validate_json(cls, line):
        raw = json.loads(line)
        if not isinstance(raw, dict) or set(raw) != set(
            "seq event_id run_id ts kind actor payload refs prev_hash hash schema_version".split()
        ):
            raise ValueError("unexpected event fields")
        if (
            type(raw["seq"]) is not int
            or type(raw["ts"]) not in (int, float)
            or not isinstance(raw["payload"], dict)
            or not isinstance(raw["refs"], list)
            or not all(isinstance(x, str) for x in raw["refs"])
            or not all(
                isinstance(raw[k], str) and raw[k]
                for k in ("run_id", "event_id", "hash")
            )
            or raw["schema_version"] != SCHEMA_VERSION
        ):
            raise ValueError("invalid event")
        raw["kind"] = EventKind(raw["kind"])
        raw["actor"] = Actor(raw["actor"])
        return cls(**raw)

    def verify(self):
        return self.hash == sha256_text(
            canonical_json({k: v for k, v in vars(self).items() if k != "hash"})
        )


def iter_events(path, event_type):
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield event_type.model_validate_json(line)
            except ValueError as exc:  # pragma: no cover - corrupted input
                raise ChainError(f"{path}:{line_no}: invalid event") from exc


def verify_chain(events) -> int:
    """Check hashes and linkage; return the number of verified events."""
    prev = None
    count = 0
    for event in events:
        if prev is None:
            if event.seq != 0:
                raise ChainError(f"first event has seq {event.seq}, expected 0")
            if event.prev_hash is not None:
                raise ChainError("first event has a prev_hash")
        else:
            if event.run_id != prev.run_id:
                raise ChainError(
                    f"run_id mismatch at seq {event.seq}: expected {prev.run_id!r}, got {event.run_id!r}"
                )
            if event.seq != prev.seq + 1:
                raise ChainError(f"seq gap after {prev.seq}: got {event.seq}")
            if event.prev_hash != prev.hash:
                raise ChainError(f"broken chain at seq {event.seq}")
        if not event.verify():
            raise ChainError(f"hash mismatch at seq {event.seq}")
        prev = event
        count += 1
    return count


HEX = re.compile("[0-9a-f]{64}")
VERSION = 1


def inside(root, path):
    resolved = (root / path).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError("outside workspace")
    return resolved


def clean(text):
    return " ".join(redact_secrets(text).split())[:300]


def external_observation(events):
    """The chain, not mutable manifest metadata, carries the trust boundary."""
    return any(
        e.payload.get("external_observation") is True
        or (e.kind == EventKind.RUN_START and e.payload.get("agent") == "hypervisor")
        for e in events
    )


def snapshot(
    root, *, event_type=WireEvent, inspect=None, max_bytes=None, forensic=False
):
    """Optionally bound total bytes read from the log, manifest and linked blobs."""

    def read(path):
        nonlocal max_bytes
        if max_bytes is None:
            return path.read_bytes()
        if path.stat().st_size > max_bytes:
            raise ValueError("snapshot byte limit")
        with path.open("rb") as stream:
            data = stream.read(max_bytes + 1)
        max_bytes -= len(data)
        if max_bytes < 0:
            raise ValueError("snapshot byte limit")
        return data

    raw = read(inside(root, "events.jsonl"))
    manifest = json.loads(read(inside(root, "manifest.json")))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = folder / "events.jsonl"
        path.write_bytes(raw)
        events = list(iter_events(path, event_type))
        verify_chain(events)
        if len(events) < 2 or events[0].kind != EventKind.RUN_START:
            raise ValueError("missing start")
        run = events[0].run_id
        if (
            not re.fullmatch(r"[a-zA-Z0-9._:-]{1,128}", run)
            or clean(run) != run
            or manifest["run_id"] != run
            or events[0].actor != Actor.SYSTEM
        ):
            raise ValueError("wrong identity")
        ended = False
        ids = set()
        for e in events:
            if not math.isfinite(e.ts) or e.event_id in ids or e.run_id != run:
                raise ValueError("duplicate or invalid event")
            ids.add(e.event_id)
            if e.seq and e.kind == EventKind.RUN_START:
                if not ended or e.actor != Actor.SYSTEM:
                    raise ValueError("repeated start")
                ended = False
                continue
            if ended and (e.kind != EventKind.GATE_DECISION or e.actor != Actor.JUDGE):
                raise ValueError("unexpected post-run event")
            if e.kind == EventKind.RUN_END:
                if e.actor != Actor.SYSTEM or e.payload.get("status") not in (
                    "completed",
                    "failed",
                ):
                    raise ValueError("invalid end")
                ended = True
        if external_observation(events) and not forensic:
            raise ValueError("external observation excluded from evidence")
        if not ended:
            raise ValueError("incomplete")
        for ref in {r for e in events for r in e.refs}:
            if not HEX.fullmatch(ref):
                raise ValueError("invalid blob reference")
            relative = Path("blobs") / ref[:2] / ref[2:]
            blob = read(inside(root, relative))
            if sha256(blob).hexdigest() != ref:
                raise ValueError("corrupt artifact")
            (folder / relative).parent.mkdir(parents=True, exist_ok=True)
            (folder / relative).write_bytes(blob)
        result = inspect(folder, events) if inspect else None
        return events, sha256(raw).hexdigest(), result
