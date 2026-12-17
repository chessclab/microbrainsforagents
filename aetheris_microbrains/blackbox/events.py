"""Event schema for Black Box runs.

Every observable thing an agent does becomes an Event. Events are appended to a
hash-chained log so a run can be replayed and audited, while large payloads live
in a content-addressed blob store and are referenced by hash.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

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


class Event(BaseModel):
    """One entry in a run's hash-chained log."""

    seq: int = Field(ge=0)
    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    run_id: str
    ts: float = Field(default_factory=time.time)
    kind: EventKind
    actor: Actor = Actor.AGENT
    payload: dict[str, Any] = Field(default_factory=dict)
    refs: list[str] = Field(default_factory=list)
    prev_hash: str | None = None
    hash: str | None = None
    schema_version: str = SCHEMA_VERSION

    def body(self) -> dict[str, Any]:
        """The signed part of the event: everything except its own hash."""
        return self.model_dump(mode="json", exclude={"hash"})

    def compute_hash(self) -> str:
        return sha256_text(canonical_json(self.body()))

    def sealed(self) -> Event:
        return self.model_copy(update={"hash": self.compute_hash()})

    def verify(self) -> bool:
        return self.hash is not None and self.hash == self.compute_hash()
