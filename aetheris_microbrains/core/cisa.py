"""CISA-lite: a typed vocabulary of cognitive operations compiled to a task graph.

CISA-lite is not a new runtime.  It names the five operations a governed
cognitive step can express, validates the order in which they may appear, and
compiles the result onto the existing :class:`TaskGraph` so execution, durable
replay and compensation come from the same engine as any other workflow:

* ``OBSERVE`` gathers facts without authority,
* ``INFER`` derives a conclusion from observations,
* ``VERIFY`` checks a conclusion against evidence,
* ``COMMIT`` acts on a verified conclusion,
* ``ABSTAIN`` stops without acting.

The plan enforces two safety properties: an ``ABSTAIN`` is terminal (nothing
may depend on it), and a ``COMMIT`` must have a ``VERIFY`` among its
ancestors.  A plan is a *description*, not an authorization - the activities
that execute it still run under the normal policy engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from .cognitive_task_graph import (
    GraphRunResult,
    TaskGraph,
    TaskGraphExecutor,
    TaskNode,
)
from .durable_execution import ActivitySpec, EventHistory


class CisaPlanError(ValueError):
    """The plan is malformed (duplicate ids, unknown dependency, cycle, ...)."""


class CognitiveOpKind(str, Enum):
    """The five CISA-lite operation kinds."""

    OBSERVE = "observe"
    INFER = "infer"
    VERIFY = "verify"
    COMMIT = "commit"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class CognitiveOp:
    """One typed operation with its dependencies and literal inputs."""

    op_id: str
    kind: CognitiveOpKind
    subject: str = ""
    depends_on: FrozenSet[str] = frozenset()
    inputs: Tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if not str(self.op_id).strip():
            raise CisaPlanError("op_id must be non-empty")
        if not isinstance(self.kind, CognitiveOpKind):
            object.__setattr__(self, "kind", CognitiveOpKind(str(self.kind)))
        object.__setattr__(self, "depends_on", frozenset(str(d) for d in self.depends_on))
        object.__setattr__(self, "inputs", tuple(self.inputs))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_id": self.op_id,
            "kind": self.kind.value,
            "subject": self.subject,
            "depends_on": sorted(self.depends_on),
            "inputs": list(self.inputs),
        }


@dataclass
class CisaPlan:
    """Validated sequence of cognitive operations."""

    ops: Tuple[CognitiveOp, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "ops", tuple(self.ops))
        self.validate()

    def by_id(self) -> Dict[str, CognitiveOp]:
        return {op.op_id: op for op in self.ops}

    def _ancestors(self, by_id: Mapping[str, CognitiveOp]) -> Dict[str, FrozenSet[str]]:
        """Transitive dependency sets, or raise on a cycle."""
        remaining = {op_id: set(op.depends_on) for op_id, op in by_id.items()}
        order: List[str] = []
        while remaining:
            ready = sorted(op_id for op_id, deps in remaining.items() if not deps)
            if not ready:
                raise CisaPlanError(f"dependency cycle involving: {sorted(remaining)}")
            for op_id in ready:
                order.append(op_id)
                remaining.pop(op_id)
            for deps in remaining.values():
                deps.difference_update(ready)
        ancestors: Dict[str, FrozenSet[str]] = {}
        for op_id in order:
            acc = set(by_id[op_id].depends_on)
            for dep in by_id[op_id].depends_on:
                acc |= ancestors[dep]
            ancestors[op_id] = frozenset(acc)
        return ancestors

    def validate(self) -> None:
        by_id = self.by_id()
        if len(by_id) != len(self.ops):
            raise CisaPlanError("duplicate op ids")
        for op in self.ops:
            unknown = sorted(op.depends_on - by_id.keys())
            if unknown:
                raise CisaPlanError(f"op {op.op_id!r} depends on unknown ops: {unknown}")
        ancestors = self._ancestors(by_id)
        for op in self.ops:
            abstained = sorted(a for a in ancestors[op.op_id] if by_id[a].kind is CognitiveOpKind.ABSTAIN)
            if abstained:
                raise CisaPlanError(f"op {op.op_id!r} depends on ABSTAIN {abstained}; abstention is terminal")
            if op.kind is CognitiveOpKind.COMMIT and not any(
                by_id[a].kind is CognitiveOpKind.VERIFY for a in ancestors[op.op_id]
            ):
                raise CisaPlanError(f"COMMIT {op.op_id!r} requires a VERIFY ancestor")

    def to_task_graph(self) -> TaskGraph:
        """Compile to the durable task graph (same ids, dependencies and inputs)."""
        return TaskGraph(
            tuple(
                TaskNode(op.op_id, depends_on=op.depends_on, inputs=op.inputs)
                for op in self.ops
            )
        )

    def run(
        self,
        activities: Mapping[str, ActivitySpec],
        history: Optional[EventHistory] = None,
        *,
        reauthorize: Optional[Any] = None,
    ) -> GraphRunResult:
        """Execute the plan through the durable engine."""
        return TaskGraphExecutor(
            self.to_task_graph(),
            history or EventHistory(),
            activities,
            reauthorize=reauthorize,
        ).run()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-cisa-plan/v1",
            "ops": [op.to_dict() for op in self.ops],
            "order": self.to_task_graph().topological_order(),
        }


__all__ = [
    "CisaPlan",
    "CisaPlanError",
    "CognitiveOp",
    "CognitiveOpKind",
]
