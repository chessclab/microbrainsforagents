"""Consolidation job ("sleep/dream loop"): turn a finished run into knowledge.

One pass over ``<run_dir>/events.jsonl`` does three things:

1. **Failure indexing** - every ``failure.record`` event is classified into a
   taxonomy and written to the run's :class:`FailureDB`, which deduplicates by
   stable signature. Signatures that did not exist before this pass are
   reported as ``new_signatures``.
2. **Skill extraction** - successful ``tool.call``/``tool.result`` pairs are
   chained into contiguous per-task sequences; identical sequences are
   aggregated and kept once they have at least ``min_evidence`` occurrences.
3. **Pruning accounting** - how much duplicate/dead material was collapsed::

       pruned = sum(max(count(sig) - 1, 0) for sig in signatures touched by this run)
              + sum(1 for seq in aggregated sequences if seq.count < min_evidence)

   The first term is the number of duplicate failure occurrences collapsed by
   signature dedupe (a signature seen ``n`` times keeps one canonical record,
   so ``n - 1`` occurrences are pruned). The second term counts skill
   candidates discarded for insufficient evidence, one per aggregated
   sequence.

The resulting :class:`ConsolidationReport` is written to
``<run_dir>/consolidated.json`` so the loop is resumable. The job is
idempotent in the sense that re-running it adds no new signatures and yields
the same skills; failure counts (and therefore the first pruning term) grow on
each pass, which is expected.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .events import Event, EventKind
from .failuredb import FailureDB, signature_of
from .log import EventLog
from .store import Index

__all__ = ["ConsolidationReport", "SkillCandidate", "consolidate_run"]

# Payload keys that identify a failure. FailureDB normalizes their values, so
# volatile noise (timestamps, paths, ids) does not split one failure class.
_KEY_FIELDS = ("event", "tool", "failure_class", "reason", "disposition")

_CRASH_EVENTS = frozenset({"tool_error", "worker_crash"})
_REGRESSION_EVENTS = frozenset({"evolution_task_failure_tracked", "commit_test_failure"})

_REWARD_HACK_MARKERS = (
    "reward hack",
    "reward_hack",
    "reward gaming",
    "gaming the eval",
    "eval gaming",
    "game the eval",
    "reward exploit",
    "cheat",
)
_SECURITY_MARKERS = (
    "security",
    "permission",
    "unauthorized",
    "forbidden",
    "access denied",
    "credential",
    "secret",
    "injection",
    "sandbox escape",
)
_RESOURCE_MARKERS = (
    "budget",
    "resource",
    "quota",
    "rate limit",
    "out of memory",
    "oom",
    "disk full",
    "exhausted",
)


class SkillCandidate(BaseModel):
    """A tool sequence that succeeded often enough to be worth remembering."""

    name: str
    steps: list[str]
    run_id: str
    evidence: list[str]
    count: int


class ConsolidationReport(BaseModel):
    """Outcome of one consolidation pass over a run directory."""

    run_id: str
    failures_indexed: int
    new_signatures: list[str]
    skills: list[SkillCandidate]
    pruned: int
    errors: list[str] = Field(default_factory=list)


# --------------------------------------------------------------- helpers


def _as_text(value: Any) -> str:
    return "" if value is None else str(value)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _tool_name(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    tool = payload.get("tool")
    return tool if isinstance(tool, str) and tool else None


def _pair_key(payload: Any) -> str | None:
    """Identity that pairs a call with its result: tool name, else attempt id.

    Ouroboros tool rows carry a tool name; ECHO attempt lifecycles carry only an
    ``attempt_id`` shared by attempt_start and attempt_end.
    """
    if not isinstance(payload, dict):
        return None
    tool = payload.get("tool")
    if isinstance(tool, str) and tool:
        return f"tool:{tool}"
    attempt = payload.get("attempt_id")
    if isinstance(attempt, str) and attempt:
        return f"attempt:{attempt}"
    return None


def _step_label(payload: Any) -> str:
    """A readable step name for a successful call, preferring the tool name."""
    if isinstance(payload, dict):
        for key in ("tool", "family", "executed_route", "proposed_route"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
    return "step"


def _task_key(payload: Any) -> str:
    if isinstance(payload, dict):
        task = payload.get("task_id")
        if isinstance(task, str) and task:
            return task
    return ""


def _manifest_run_id(run_dir: Path) -> str | None:
    try:
        data = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    run_id = data.get("run_id") if isinstance(data, dict) else None
    return run_id if isinstance(run_id, str) and run_id else None


# ------------------------------------------------------------- event input


def _load_events(run_dir: Path, errors: list[str]) -> tuple[str, list[Event]]:
    """Read the run's event log, tolerating malformed lines.

    ``EventLog`` is opened first so a well-formed run is read through the
    canonical API. A corrupted chain makes even ``EventLog`` construction
    raise, so in that case the file is scanned line by line and bad lines are
    reported instead of aborting the consolidation.
    """
    path = run_dir / "events.jsonl"
    events: list[Event] = []
    if not path.is_file():
        errors.append(f"events.jsonl: missing at {path}")
        return _manifest_run_id(run_dir) or "unknown", events

    log: EventLog | None = None
    try:
        log = EventLog(path)
    except Exception as exc:  # ChainError, OSError, ...
        errors.append(f"events.jsonl: {type(exc).__name__}: {exc}")

    if log is not None:
        try:
            events = list(log.iter_events())
        except Exception as exc:  # pragma: no cover - constructor already read it
            errors.append(f"events.jsonl: {type(exc).__name__}: {exc}")
            events = []
    else:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(Event.model_validate_json(line))
                except ValueError as exc:
                    errors.append(
                        f"events.jsonl:{line_no}: invalid event ({type(exc).__name__})"
                    )

    run_id = events[0].run_id if events else _manifest_run_id(run_dir) or "unknown"
    return run_id, events


# --------------------------------------------------------- failure indexing


def _taxonomy(payload: dict[str, Any]) -> str:
    """Classify a failure payload into one of the FailureDB taxonomies.

    Honors an explicit ``taxonomy`` field when present; otherwise falls back to
    heuristic rules in priority order: crash events, regression events, timeout
    wording, reward/eval-gaming wording, security/permission wording,
    budget/resource wording, else ``unknown``.
    """
    explicit = payload.get("taxonomy")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    event = _as_text(payload.get("event")).lower()
    failure_class = _as_text(payload.get("failure_class")).lower()
    disposition = _as_text(payload.get("disposition")).lower()
    reason = _as_text(payload.get("reason")).lower()
    killed = _as_text(payload.get("killed_reason")).lower()

    if event in _CRASH_EVENTS:
        return "crash"
    if event in _REGRESSION_EVENTS:
        return "regression"

    wording = " ".join(
        _as_text(payload.get(key)).lower()
        for key in ("event", "reason", "failure_class", "error", "message", "disposition")
    )
    if "timeout" in wording or "timeout" in killed:
        return "timeout"
    if any(marker in wording for marker in _REWARD_HACK_MARKERS):
        return "reward_hack"
    if any(marker in wording for marker in _SECURITY_MARKERS):
        return "security"
    if any(marker in wording for marker in _RESOURCE_MARKERS):
        return "resource"
    if disposition in {"failed", "error"} or any(
        marker in failure_class for marker in ("exception", "crash", "error")
    ):
        return "crash"
    if any(marker in failure_class for marker in ("assert", "verif", "test", "regress")):
        return "regression"
    return "unknown"


def _summary(payload: dict[str, Any]) -> str:
    for key in ("summary", "reason", "error", "message", "event"):
        text = _as_text(payload.get(key)).strip()
        if text:
            return _clip(text, 300)
    return "failure"


def _key_fields(payload: dict[str, Any], summary: str) -> dict[str, Any]:
    explicit = payload.get("key_fields")
    if isinstance(explicit, dict) and explicit:
        return dict(explicit)
    fields = {key: payload[key] for key in _KEY_FIELDS if payload.get(key) is not None}
    # A failure with no identifying payload still deserves its own identity
    # rather than sharing one bucket with every other anonymous failure.
    return fields or {"summary": summary}


def _detail(payload: dict[str, Any]) -> dict[str, Any]:
    detail: dict[str, Any] = {}
    explicit = payload.get("detail")
    if isinstance(explicit, dict):
        for key, value in explicit.items():
            detail[str(key)] = _clip(value, 500) if isinstance(value, str) else value
    for key in (*_KEY_FIELDS, "task_id"):
        if key in detail:
            continue
        value = payload.get(key)
        if value is None:
            continue
        detail[key] = _clip(value, 500) if isinstance(value, str) else value
    return detail


def _index_failures(
    events: list[Event], db: FailureDB, errors: list[str]
) -> tuple[int, list[str], int]:
    """Record every ``failure.record`` event; return (indexed, new, pruned)."""
    indexed = 0
    new_signatures: list[str] = []
    seen_new: set[str] = set()
    touched: set[str] = set()

    for event in events:
        if event.kind is not EventKind.FAILURE:
            continue
        try:
            payload = event.payload if isinstance(event.payload, dict) else {}
            taxonomy = _taxonomy(payload)
            summary = _summary(payload)
            fields = _key_fields(payload, summary)
            signature = signature_of(taxonomy, fields)
            existed = db.lookup(signature) is not None
            record = db.record(
                taxonomy,
                summary,
                _detail(payload),
                key_fields=fields,
                run_id=event.run_id,
                event_hash=event.hash or event.event_id,
            )
        except Exception as exc:  # one bad row never aborts the pass
            errors.append(f"failure.record seq {event.seq}: {type(exc).__name__}: {exc}")
            continue

        indexed += 1
        touched.add(record.signature)
        if record.signature != signature:
            # Defensive only: FailureDB derives the signature from the same
            # taxonomy+fields, so this would mean the API changed underneath us.
            errors.append(
                f"failure.record seq {event.seq}: signature mismatch "
                f"({signature[:12]} != {record.signature[:12]})"
            )
            existed = record.count > 1
        if not existed and record.signature not in seen_new:
            seen_new.add(record.signature)
            new_signatures.append(record.signature)

    pruned = 0
    for signature in touched:
        record = db.lookup(signature)
        if record is not None:
            pruned += max(record.count - 1, 0)
    return indexed, new_signatures, pruned


# ---------------------------------------------------------- skill mining


def _result_ok(payload: Any) -> bool:
    """True when a ``tool.result`` payload carries no error indicator."""
    if not isinstance(payload, dict):
        return True
    if payload.get("error"):
        return False
    if payload.get("failed") is True:
        return False
    if payload.get("ok") is False:
        return False
    if payload.get("disposition") in {"failed", "error"}:
        return False
    return True


def _failure_intervened(
    call_index: int,
    result_index: int,
    tool: str,
    task: str,
    failures: list[tuple[int, dict[str, Any]]],
) -> bool:
    """True if a matching failure was recorded between a call and its result.

    A failure matches when its tool (if any) is the pair's tool and its task
    (if any) is the pair's task. Failures that name neither match everything:
    when in doubt a step is not considered successful.
    """
    for index, payload in failures:
        if not call_index < index < result_index:
            continue
        failure_tool = payload.get("tool")
        failure_task = payload.get("task_id")
        if isinstance(failure_tool, str) and failure_tool and tool and failure_tool != tool:
            continue
        if isinstance(failure_task, str) and failure_task and task and failure_task != task:
            continue
        return True
    return False


def _extract_skills(
    events: list[Event], run_id: str, min_evidence: int, errors: list[str]
) -> tuple[list[SkillCandidate], int]:
    """Mine repeated contiguous successful tool sequences; return (skills, dropped)."""
    pending: dict[str, deque[tuple[int, Event]]] = defaultdict(deque)
    failures: list[tuple[int, dict[str, Any]]] = []
    current: dict[str, list[tuple[str, str]]] = defaultdict(list)
    occurrences: list[list[tuple[str, str]]] = []

    def flush(task: str) -> None:
        steps = current.pop(task, None)
        if steps:
            occurrences.append(steps)

    for index, event in enumerate(events):
        if event.kind is EventKind.FAILURE:
            payload = event.payload if isinstance(event.payload, dict) else {}
            failures.append((index, payload))
            task = payload.get("task_id")
            if isinstance(task, str) and task:
                flush(task)
            else:
                for key in list(current):
                    flush(key)
        elif event.kind is EventKind.TOOL_CALL:
            key = _pair_key(event.payload)
            if key is None:
                errors.append(f"tool.call seq {event.seq}: missing tool name or attempt id")
                continue
            pending[key].append((index, event))
        elif event.kind is EventKind.TOOL_RESULT:
            key = _pair_key(event.payload)
            if key is None:
                errors.append(f"tool.result seq {event.seq}: missing tool name or attempt id")
                continue
            queue = pending.get(key)
            if not queue:
                continue  # orphan result: nothing to pair it with
            call_index, call = queue.popleft()
            task = _task_key(call.payload) or _task_key(event.payload)
            success = _result_ok(event.payload) and not _failure_intervened(
                call_index, index, _tool_name(call.payload) or "", task, failures
            )
            if success:
                current[task].append((_step_label(call.payload), event.hash or event.event_id))
            else:
                flush(task)

    for key in list(current):
        flush(key)

    grouped: dict[tuple[str, ...], dict[str, Any]] = {}
    for occurrence in occurrences:
        steps = tuple(tool for tool, _ in occurrence)
        entry = grouped.setdefault(steps, {"count": 0, "evidence": []})
        entry["count"] += 1
        entry["evidence"].extend(digest for _, digest in occurrence)

    skills: list[SkillCandidate] = []
    dropped = 0
    for steps, entry in grouped.items():
        if entry["count"] < min_evidence:
            dropped += 1
            continue
        skills.append(
            SkillCandidate(
                name="-".join(steps[:3]),
                steps=list(steps),
                run_id=run_id,
                evidence=entry["evidence"],
                count=entry["count"],
            )
        )
    skills.sort(key=lambda candidate: (-candidate.count, candidate.name))
    return skills, dropped


# ----------------------------------------------------------------- entry point


def consolidate_run(run_dir: Path, *, min_evidence: int = 2) -> ConsolidationReport:
    """Consolidate one finished run into failure memory and skill candidates.

    Opens ``<run_dir>/events.jsonl`` through :class:`EventLog` and
    ``<run_dir>/index.db`` through :class:`Index` (closed on return), indexes
    every ``failure.record`` event in the :class:`FailureDB`, mines repeated
    successful tool sequences, and writes ``<run_dir>/consolidated.json``.

    ``min_evidence`` is the number of occurrences an identical tool sequence
    needs before it is kept as a :class:`SkillCandidate`.

    Malformed log lines and malformed payloads never raise: each problem is
    appended to ``errors`` and the pass continues. Re-running on the same run
    is idempotent for signatures and skills; failure counts grow, which is the
    documented pruning behaviour (see the module docstring for the exact
    formula).
    """
    run_dir = Path(run_dir)
    errors: list[str] = []
    failures_indexed = 0
    new_signatures: list[str] = []
    failure_pruned = 0
    skills: list[SkillCandidate] = []
    skill_pruned = 0

    if not run_dir.exists():
        errors.append(f"run directory does not exist: {run_dir}")
        return ConsolidationReport(
            run_id="unknown",
            failures_indexed=0,
            new_signatures=[],
            skills=[],
            pruned=0,
            errors=errors,
        )

    run_id, events = _load_events(run_dir, errors)

    try:
        with Index(run_dir / "index.db") as index:
            failures_indexed, new_signatures, failure_pruned = _index_failures(
                events, FailureDB(index), errors
            )
    except Exception as exc:  # corrupt index: keep the rest of the pass alive
        errors.append(f"index.db: {type(exc).__name__}: {exc}")

    try:
        skills, skill_pruned = _extract_skills(events, run_id, min_evidence, errors)
    except Exception as exc:
        errors.append(f"skill extraction: {type(exc).__name__}: {exc}")

    pruned = failure_pruned + skill_pruned
    report = ConsolidationReport(
        run_id=run_id,
        failures_indexed=failures_indexed,
        new_signatures=new_signatures,
        skills=skills,
        pruned=pruned,
        errors=errors,
    )

    try:
        target = run_dir / "consolidated.json"
        target.write_text(
            json.dumps(report.model_dump(), indent=2),
            encoding="utf-8",
            newline="\n",
        )
    except OSError as exc:
        report.errors.append(f"consolidated.json: {type(exc).__name__}: {exc}")

    return report
