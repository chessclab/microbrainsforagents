"""Deterministic durable execution with signed history and compensation.

Event-history replay in the Temporal/DBOS style: activities are recorded, a
restarted workflow is re-executed against the recorded history, and completed
activities return their recorded result instead of running again. Safety rules:

* **non-determinism is fatal** - if the workflow asks for a different activity
  or arguments than the history recorded, replay raises instead of guessing;
* **replay is not a safe retry** - an activity scheduled but never completed
  (a crash window) is only re-executed if it is idempotent or an explicit
  ``reauthorize`` callback approves it;
* **authenticity** - when a signing seed is configured, every event is signed
  with Ed25519 and a signed checkpoint can prove that a history is an extension
  of a previously observed prefix (completeness relative to the checkpoint);
* **compensation** - when a workflow fails, completed activities that declare a
  compensation are undone in reverse order, and already-compensated activities
  are never undone twice on replay.

The history is a hash chain, so tampering with recorded results is detected.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .ed25519_and_uri_guard import ed25519_sign, ed25519_verify


class NonDeterminismError(RuntimeError):
    """The workflow diverged from its recorded history (or the history is corrupt)."""


class ActivityRequiresReauthorization(PermissionError):
    """A non-idempotent activity would be retried after a restart without approval."""


class CompensationError(RuntimeError):
    """A compensation handler failed; the system may be in a partially undone state."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _digest(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj)).hexdigest()


@dataclass(frozen=True)
class Event:
    seq: int
    kind: str
    name: str
    payload_digest: str = ""
    result: Any = None
    timestamp_ns: int = 0
    prev_hash: str = ""
    event_hash: str = ""
    actor: str = ""
    session_id: str = ""
    policy_version: str = ""
    signature: str = ""

    def body(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "kind": self.kind,
            "name": self.name,
            "payload_digest": self.payload_digest,
            "result": self.result,
            "timestamp_ns": self.timestamp_ns,
            "prev_hash": self.prev_hash,
            "actor": self.actor,
            "session_id": self.session_id,
            "policy_version": self.policy_version,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {**self.body(), "event_hash": self.event_hash, "signature": self.signature}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Event":
        return cls(
            seq=int(data["seq"]),
            kind=str(data["kind"]),
            name=str(data["name"]),
            payload_digest=str(data.get("payload_digest", "")),
            result=data.get("result"),
            timestamp_ns=int(data.get("timestamp_ns", 0)),
            prev_hash=str(data.get("prev_hash", "")),
            event_hash=str(data.get("event_hash", "")),
            actor=str(data.get("actor", "")),
            session_id=str(data.get("session_id", "")),
            policy_version=str(data.get("policy_version", "")),
            signature=str(data.get("signature", "")),
        )


class EventHistory:
    """Append-only, hash-chained and optionally signed history of events."""

    def __init__(
        self,
        events: Optional[List[Event]] = None,
        *,
        signing_seed: Optional[bytes] = None,
        actor: str = "",
        session_id: str = "",
        policy_version: str = "",
    ):
        self.events: List[Event] = list(events or [])
        self.signing_seed = signing_seed
        self.actor = str(actor)
        self.session_id = str(session_id)
        self.policy_version = str(policy_version)

    def append(
        self,
        kind: str,
        name: str,
        *,
        payload_digest: str = "",
        result: Any = None,
        now_ns: Optional[int] = None,
    ) -> Event:
        seq = len(self.events)
        prev = self.events[-1].event_hash if self.events else ""
        draft = Event(
            seq=seq,
            kind=str(kind),
            name=str(name),
            payload_digest=str(payload_digest),
            result=result,
            timestamp_ns=int(time.time_ns() if now_ns is None else now_ns),
            prev_hash=prev,
            actor=self.actor,
            session_id=self.session_id,
            policy_version=self.policy_version,
        )
        event_hash = _digest(draft.body())
        signature = ""
        if self.signing_seed is not None:
            signature = ed25519_sign(self.signing_seed, bytes.fromhex(event_hash)).hex()
        event = Event(**{**draft.__dict__, "event_hash": event_hash, "signature": signature})
        self.events.append(event)
        return event

    def verify_chain(self, trusted_key: Optional[bytes] = None) -> bool:
        """Verify the hash chain and, when a key is given, every event signature."""
        prev = ""
        for idx, event in enumerate(self.events):
            if event.seq != idx or event.prev_hash != prev:
                return False
            if event.event_hash != _digest(event.body()):
                return False
            if trusted_key is not None:
                if not event.signature:
                    return False
                try:
                    sig = bytes.fromhex(event.signature)
                except ValueError:
                    return False
                if not ed25519_verify(trusted_key, bytes.fromhex(event.event_hash), sig):
                    return False
            prev = event.event_hash
        return True

    def checkpoint(self) -> Optional[Dict[str, Any]]:
        """Signed commitment to the current history prefix (requires a signing seed)."""
        if not self.events or self.signing_seed is None:
            return None
        last = self.events[-1]
        commitment = {"seq": last.seq, "event_hash": last.event_hash, "timestamp_ns": time.time_ns()}
        commitment["signature"] = ed25519_sign(self.signing_seed, _canonical(commitment)).hex()
        return commitment

    @staticmethod
    def verify_checkpoint(checkpoint: Mapping[str, Any], history: "EventHistory", trusted_key: bytes) -> bool:
        """True when ``history`` extends the signed checkpoint prefix."""
        try:
            seq = int(checkpoint["seq"])
            event_hash = str(checkpoint["event_hash"])
            signature = bytes.fromhex(str(checkpoint["signature"]))
        except (KeyError, TypeError, ValueError):
            return False
        commitment = {"seq": seq, "event_hash": event_hash, "timestamp_ns": int(checkpoint["timestamp_ns"])}
        if not ed25519_verify(trusted_key, _canonical(commitment), signature):
            return False
        if seq >= len(history.events) or history.events[seq].event_hash != event_hash:
            return False
        return history.verify_chain(trusted_key=None)

    def scheduled(self) -> List[Event]:
        return [e for e in self.events if e.kind == "ActivityScheduled"]

    def to_dicts(self) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in self.events]

    @classmethod
    def from_dicts(cls, data: List[Mapping[str, Any]], **kwargs: Any) -> "EventHistory":
        return cls([Event.from_dict(d) for d in data], **kwargs)


@dataclass(frozen=True)
class ActivitySpec:
    """An activity implementation plus replay/compensation policy."""

    fn: Callable[..., Any]
    idempotent: bool = True
    compensate: Optional[Callable[[Any], Any]] = None


class WorkflowContext:
    """Handle passed to the workflow function; only activities are allowed side effects."""

    def __init__(self, engine: "DurableEngine"):
        self._engine = engine

    def activity(self, name: str, *args: Any, **kwargs: Any) -> Any:
        return self._engine._activity(name, args, kwargs)


class DurableEngine:
    """Replay a workflow against an event history, executing only what is missing."""

    def __init__(
        self,
        history: EventHistory,
        activities: Mapping[str, ActivitySpec],
        *,
        reauthorize: Optional[Callable[[str, Tuple[Any, ...], Dict[str, Any]], bool]] = None,
    ):
        self.history = history
        self.activities = dict(activities)
        self.reauthorize = reauthorize
        self._cursor = 0
        self.replayed_activities = 0
        self.executed_activities = 0

    def run(self, workflow_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if not self.history.verify_chain():
            raise NonDeterminismError("event history hash chain is invalid")
        self._cursor = 0
        try:
            return workflow_fn(WorkflowContext(self), *args, **kwargs)
        except (NonDeterminismError, ActivityRequiresReauthorization):
            # Replay/permission problems must never trigger side-effecting
            # compensations based on a history we do not trust.
            raise
        except BaseException as exc:
            compensation = self.compensate()
            if compensation["failed"]:
                raise CompensationError(
                    f"compensation failed for {compensation['failed']}; system may be partially undone"
                ) from exc
            raise

    def _next_scheduled(self) -> Optional[Tuple[int, Event]]:
        for idx in range(self._cursor, len(self.history.events)):
            if self.history.events[idx].kind == "ActivityScheduled":
                return idx, self.history.events[idx]
        return None

    def _completion_after(self, idx: int, name: str, digest: str) -> Optional[Event]:
        events = self.history.events
        completion_idx: Optional[int] = None
        for i in range(idx + 1, len(events)):
            event = events[i]
            if event.kind == "ActivityCompleted" and event.name == name and event.payload_digest == digest:
                completion_idx = i
                break
            if event.kind == "ActivityScheduled":
                break
        if completion_idx is None:
            return None
        # A completion that was later compensated is no longer durable state:
        # replaying its stale result would silently skip the work. Only a newer
        # completion of the same activity+payload revives it.
        state: Optional[Event] = events[completion_idx]
        for event in events[completion_idx + 1:]:
            if event.name != name or getattr(event, "payload_digest", None) != digest:
                continue
            if event.kind == "ActivityCompensated":
                state = None
            elif event.kind == "ActivityCompleted":
                state = event
        return state

    def _activity(self, name: str, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        spec = self.activities.get(name)
        if spec is None:
            raise KeyError(f"unknown activity {name!r}")
        digest = _digest({"args": list(args), "kwargs": kwargs})
        pending = self._next_scheduled()
        if pending is not None:
            idx, scheduled = pending
            if scheduled.name != name or scheduled.payload_digest != digest:
                raise NonDeterminismError(
                    f"workflow diverged: requested {name} {digest[:12]} but history has "
                    f"{scheduled.name} {scheduled.payload_digest[:12]}"
                )
            completed = self._completion_after(idx, name, digest)
            if completed is not None:
                self._cursor = idx + 1
                self.replayed_activities += 1
                return completed.result
            # Crash window: scheduled but never completed.
            if not spec.idempotent and not (
                self.reauthorize is not None and self.reauthorize(name, args, kwargs)
            ):
                raise ActivityRequiresReauthorization(
                    f"non-idempotent activity {name!r} requires reauthorization after restart"
                )
            out = spec.fn(*args, **kwargs)
            self.history.append("ActivityCompleted", name, payload_digest=digest, result=out)
            self._cursor = idx + 1
            self.executed_activities += 1
            return out
        self.history.append("ActivityScheduled", name, payload_digest=digest)
        out = spec.fn(*args, **kwargs)
        self.history.append("ActivityCompleted", name, payload_digest=digest, result=out)
        self._cursor = len(self.history.events)
        self.executed_activities += 1
        return out

    # -- compensation ------------------------------------------------------
    def compensate(self) -> Dict[str, List[str]]:
        """Undo completed, not-yet-compensated activities in reverse order."""
        compensated_digests = {
            (e.name, e.payload_digest) for e in self.history.events if e.kind == "ActivityCompensated"
        }
        completed = [
            e for e in self.history.events
            if e.kind == "ActivityCompleted" and (e.name, e.payload_digest) not in compensated_digests
        ]
        done: List[str] = []
        failed: List[str] = []
        for event in reversed(completed):
            spec = self.activities.get(event.name)
            if spec is None or spec.compensate is None:
                continue
            try:
                result = spec.compensate(event.result)
            except Exception as exc:  # noqa: BLE001 - recorded and surfaced as CompensationError
                self.history.append(
                    "CompensationFailed", event.name,
                    payload_digest=event.payload_digest, result=f"{type(exc).__name__}: {exc}",
                )
                failed.append(event.name)
                continue
            self.history.append(
                "ActivityCompensated", event.name, payload_digest=event.payload_digest, result=result,
            )
            done.append(event.name)
        return {"compensated": done, "failed": failed}
