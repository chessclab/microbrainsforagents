"""Flight-recorder replay for Black Box runs.

Replay here is *reconstruction*, not re-execution: the recorded event log is
read back, integrity-checked, cross-checked against the run's blob store and
folded into a report.  A :class:`StepHandler` may substitute an event outcome
in memory, but the recorded log on disk is never modified and nothing that was
recorded is executed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from .events import Event, EventKind
from .log import ChainError, EventLog
from .store import BlobStore

__all__ = [
    "DETERMINISM_KEYS",
    "MISSING",
    "EventDiff",
    "ReplayReport",
    "Replayer",
    "RunDiff",
    "StepHandler",
    "TimelineEntry",
]

#: Payload keys that make a recorded run reproducible.  A ``run.start`` event
#: carrying none of them is a log, not a recorder entry.  Callers may extend
#: this tuple with their own fingerprint keys.
DETERMINISM_KEYS: tuple[str, ...] = (
    "seed",
    "model",
    "model_version",
    "env_fingerprint",
    "git_sha",
)

#: Sentinel used by :class:`EventDiff` for a field that exists on one side only.
MISSING = "<missing>"

#: Maximum length of a :class:`TimelineEntry` summary.
SUMMARY_LIMIT = 120


class TimelineEntry(BaseModel):
    """One human-readable line of a run's timeline."""

    seq: int
    ts: float
    kind: str
    summary: str


class EventDiff(BaseModel):
    """A single differing field between two events with the same seq.

    ``field`` is a dotted path (``kind``, ``actor``, ``payload.args.cmd``,
    ``payload.items[0]``).  ``a``/``b`` are the values from each side; the
    :data:`MISSING` sentinel marks a field absent on that side.
    """

    seq: int
    field: str
    a: Any
    b: Any


class RunDiff(BaseModel):
    """Structural diff between two runs, keyed by event seq.

    ``same_run`` is true when both logs belong to the same (non-empty) run id;
    it says nothing about whether their contents match - that is what
    ``only_a``, ``only_b`` and ``changed`` describe.
    """

    same_run: bool
    only_a: list[int]
    only_b: list[int]
    changed: list[EventDiff]


class ReplayReport(BaseModel):
    """Result of reconstructing a run from its recorded log.

    ``first_seq``/``last_seq`` are ``-1`` for an empty log.  ``verified`` is the
    hash-chain verdict; ``divergences`` lists everything that made the replay
    less than a faithful reconstruction (broken chain, missing determinism
    fingerprint, handler substitutions).
    """

    run_id: str
    event_count: int
    verified: bool
    first_seq: int
    last_seq: int
    divergences: list[str]
    missing_blobs: list[str]
    state_snapshots: list[dict]


class StepHandler(Protocol):
    """Hook invoked for every event during :meth:`Replayer.replay`.

    Return a substituted event to use in-memory for the rest of the replay, or
    ``None`` to keep the recorded event.  The handler receives a deep copy, so
    it cannot mutate the recorded log.
    """

    def on_event(self, event: Event) -> Event | None: ...


class Replayer:
    """Reconstructs one recorded run directory; never executes anything."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.log_path = self.run_dir / "events.jsonl"
        self.blob_root = self.run_dir / "blobs"

    # -- log access ---------------------------------------------------------

    def _log(self) -> EventLog:
        if not self.log_path.exists():
            raise FileNotFoundError(f"no event log at {self.log_path}")
        return EventLog(self.log_path)

    def load(self) -> list[Event]:
        """Parse the run's event log in order.

        Raises ``FileNotFoundError`` when the run has no log and
        :class:`~blackbox.log.ChainError` when a line is not a valid event.
        """
        return list(self._log().iter_events())

    def verify(self) -> int:
        """Check hashes and chain linkage; return the verified event count.

        Raises :class:`~blackbox.log.ChainError` if the log was tampered with.
        """
        return self._log().verify()

    # -- views --------------------------------------------------------------

    def timeline(self) -> list[TimelineEntry]:
        """One readable summary per event (kind plus a short payload hint)."""
        return [
            TimelineEntry(
                seq=event.seq,
                ts=event.ts,
                kind=event.kind.value,
                summary=_summarize(event),
            )
            for event in self.load()
        ]

    def compare(self, other: "Replayer") -> RunDiff:
        """Diff two runs event-by-event by seq.

        Seqs present on one side only are reported in ``only_a``/``only_b``;
        for shared seqs the top-level fields ``kind``, ``actor`` and ``payload``
        are compared (payload recursively, with dotted paths).
        """
        a_events = self.load()
        b_events = other.load()
        a_by_seq = {event.seq: event for event in a_events}
        b_by_seq = {event.seq: event for event in b_events}

        only_a = sorted(set(a_by_seq) - set(b_by_seq))
        only_b = sorted(set(b_by_seq) - set(a_by_seq))

        changed: list[EventDiff] = []
        for seq in sorted(set(a_by_seq) & set(b_by_seq)):
            a = a_by_seq[seq]
            b = b_by_seq[seq]
            if a.kind.value != b.kind.value:
                changed.append(EventDiff(seq=seq, field="kind", a=a.kind.value, b=b.kind.value))
            if a.actor.value != b.actor.value:
                changed.append(EventDiff(seq=seq, field="actor", a=a.actor.value, b=b.actor.value))
            _diff_value(seq, "payload", a.payload, b.payload, changed)

        run_a = a_events[0].run_id if a_events else ""
        run_b = b_events[0].run_id if b_events else ""
        return RunDiff(
            same_run=bool(run_a) and run_a == run_b,
            only_a=only_a,
            only_b=only_b,
            changed=changed,
        )

    # -- replay -------------------------------------------------------------

    def replay(self, handler: StepHandler | None = None) -> ReplayReport:
        """Walk the log in order and reconstruct the run without executing it.

        Checks that every recorded ref resolves in the run's blob store,
        collects ``state.snapshot`` payloads, flags ``run.start`` events with
        no determinism fingerprint and optionally lets ``handler`` substitute
        event outcomes in memory.  The recorded log is never written to.
        """
        events = self.load()
        divergences: list[str] = []
        missing_blobs: list[str] = []
        state_snapshots: list[dict] = []

        try:
            self.verify()
            verified = True
        except ChainError as exc:
            verified = False
            divergences.append(f"log verification failed: {exc}")

        # Do not create a blobs directory while merely replaying; if it is
        # absent every ref is simply missing.
        blobs = BlobStore(self.blob_root) if self.blob_root.is_dir() else None
        seen_missing: set[str] = set()

        for event in events:
            if event.kind == EventKind.RUN_START and not any(
                key in event.payload for key in DETERMINISM_KEYS
            ):
                divergences.append("run.start lacks determinism fingerprint")

            for ref in event.refs:
                if ref in seen_missing:
                    continue
                if blobs is None or not blobs.has(ref):
                    seen_missing.add(ref)
                    missing_blobs.append(ref)

            effective = event
            if handler is not None:
                substituted = handler.on_event(event.model_copy(deep=True))
                if substituted is not None:
                    effective = substituted
                    divergences.append(f"handler substituted event at seq {event.seq}")

            if effective.kind == EventKind.STATE_SNAPSHOT:
                state_snapshots.append(dict(effective.payload))

        return ReplayReport(
            run_id=events[0].run_id if events else "",
            event_count=len(events),
            verified=verified,
            first_seq=events[0].seq if events else -1,
            last_seq=events[-1].seq if events else -1,
            divergences=divergences,
            missing_blobs=missing_blobs,
            state_snapshots=state_snapshots,
        )


# -- helpers ----------------------------------------------------------------


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _short_value(value: Any, limit: int = 48) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        except (TypeError, ValueError):  # pragma: no cover - exotic payloads
            text = repr(value)
    return _truncate(" ".join(text.split()), limit)


def _payload_hint(payload: dict[str, Any]) -> str:
    if not payload:
        return ""
    return " ".join(f"{key}={_short_value(value)}" for key, value in payload.items())


def _summarize(event: Event) -> str:
    hint = _payload_hint(event.payload)
    text = f"{event.kind.value}: {hint}" if hint else event.kind.value
    return _truncate(text, SUMMARY_LIMIT)


def _diff_value(seq: int, path: str, a: Any, b: Any, out: list[EventDiff]) -> None:
    """Recursively diff JSON-like values, appending dotted-path EventDiffs."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            child = f"{path}.{key}"
            if key not in a:
                out.append(EventDiff(seq=seq, field=child, a=MISSING, b=b[key]))
            elif key not in b:
                out.append(EventDiff(seq=seq, field=child, a=a[key], b=MISSING))
            else:
                _diff_value(seq, child, a[key], b[key], out)
    elif isinstance(a, list) and isinstance(b, list):
        for index in range(max(len(a), len(b))):
            child = f"{path}[{index}]"
            if index >= len(a):
                out.append(EventDiff(seq=seq, field=child, a=MISSING, b=b[index]))
            elif index >= len(b):
                out.append(EventDiff(seq=seq, field=child, a=a[index], b=MISSING))
            else:
                _diff_value(seq, child, a[index], b[index], out)
    elif a != b:
        out.append(EventDiff(seq=seq, field=path, a=a, b=b))
