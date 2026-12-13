"""Dependency-graph execution on top of durable replay.

A :class:`TaskGraph` is a DAG of activities.  :class:`TaskGraphExecutor` walks
it in deterministic topological order through a :class:`DurableEngine`, so:

* completed nodes are replayed from the event history and never re-executed,
* extending a graph with new downstream nodes recomputes only the new part,
* a crash resumes without duplicating side effects,
* a failing node triggers the durable compensation of already-completed ones.

This is the "cognitive task graph" abstraction expressed with existing
primitives instead of a new runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from .durable_execution import ActivitySpec, DurableEngine, EventHistory


class TaskGraphError(ValueError):
    """The graph is malformed (duplicate ids, unknown dependency, cycle, ...)."""


@dataclass(frozen=True)
class TaskNode:
    """One node: an activity id, its dependencies and literal inputs."""

    task_id: str
    depends_on: FrozenSet[str] = frozenset()
    inputs: Tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if not str(self.task_id).strip():
            raise TaskGraphError("task_id must be non-empty")
        object.__setattr__(self, "depends_on", frozenset(str(d) for d in self.depends_on))
        object.__setattr__(self, "inputs", tuple(self.inputs))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "depends_on": sorted(self.depends_on),
            "inputs": list(self.inputs),
        }


@dataclass
class TaskGraph:
    """Validated DAG of task nodes."""

    nodes: Tuple[TaskNode, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        self.validate()

    def validate(self) -> None:
        ids = [n.task_id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise TaskGraphError("duplicate task ids")
        known = set(ids)
        for node in self.nodes:
            unknown = sorted(node.depends_on - known)
            if unknown:
                raise TaskGraphError(f"task {node.task_id!r} depends on unknown tasks: {unknown}")
        order = self.topological_order()
        if len(order) != len(ids):
            done = set(order)
            raise TaskGraphError(f"dependency cycle involving: {sorted(known - done)}")

    def topological_order(self) -> List[str]:
        """Deterministic Kahn order (ties broken by task id)."""
        remaining = {n.task_id: set(n.depends_on) for n in self.nodes}
        order: List[str] = []
        while remaining:
            ready = sorted(t for t, deps in remaining.items() if not deps)
            if not ready:
                break
            for task_id in ready:
                order.append(task_id)
                remaining.pop(task_id)
            for deps in remaining.values():
                deps.difference_update(ready)
        return order

    def by_id(self) -> Dict[str, TaskNode]:
        return {n.task_id: n for n in self.nodes}

    def to_dict(self) -> Dict[str, Any]:
        return {"nodes": [n.to_dict() for n in self.nodes], "order": self.topological_order()}


@dataclass
class GraphRunResult:
    results: Dict[str, Any] = field(default_factory=dict)
    order: List[str] = field(default_factory=list)
    executed: List[str] = field(default_factory=list)
    replayed: List[str] = field(default_factory=list)
    halted: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "results": dict(self.results),
            "order": list(self.order),
            "executed": list(self.executed),
            "replayed": list(self.replayed),
            "halted": self.halted,
            "reason": self.reason,
        }


class TaskGraphExecutor:
    """Execute a TaskGraph through a durable event history."""

    def __init__(
        self,
        graph: TaskGraph,
        history: EventHistory,
        activities: Mapping[str, ActivitySpec],
        *,
        reauthorize: Optional[Any] = None,
    ):
        self.graph = graph
        self.history = history
        self.reauthorize = reauthorize
        node_ids = {n.task_id for n in graph.nodes}
        if set(activities) != node_ids:
            missing = sorted(node_ids - set(activities))
            extra = sorted(set(activities) - node_ids)
            raise TaskGraphError(f"activities must match graph nodes (missing={missing}, extra={extra})")
        self.activities = dict(activities)

    def _completed_results(self) -> Dict[str, Any]:
        """Latest durable results, with compensated activities removed again."""
        results: Dict[str, Any] = {}
        for event in self.history.events:
            if event.kind == "ActivityCompleted":
                results[event.name] = event.result
            elif event.kind == "ActivityCompensated":
                results.pop(event.name, None)
        return results

    def _replayed(self, order: List[str], executed: List[str]) -> List[str]:
        """Nodes served from durable history, not merely ones that never ran."""
        completed = self._completed_results()
        return [t for t in order if t not in executed and t in completed]

    def run(self) -> GraphRunResult:
        order = self.graph.topological_order()
        by_id = self.graph.by_id()
        executed: List[str] = []

        def _wrap(task_id: str, spec: ActivitySpec) -> ActivitySpec:
            def fn(*args: Any, **kwargs: Any) -> Any:
                executed.append(task_id)
                return spec.fn(*args, **kwargs)

            return ActivitySpec(fn, idempotent=spec.idempotent, compensate=spec.compensate)

        wrapped = {tid: _wrap(tid, spec) for tid, spec in self.activities.items()}
        engine = DurableEngine(self.history, wrapped, reauthorize=self.reauthorize)

        def workflow(ctx: Any) -> Dict[str, Any]:
            results: Dict[str, Any] = {}
            for task_id in order:
                node = by_id[task_id]
                args = list(node.inputs) + [results[dep] for dep in sorted(node.depends_on)]
                results[task_id] = ctx.activity(task_id, *args)
            return results

        try:
            results = engine.run(workflow)
        except Exception as exc:  # noqa: BLE001 - reported, not hidden
            return GraphRunResult(
                results=self._completed_results(),
                order=order,
                executed=executed,
                replayed=self._replayed(order, executed),
                halted=True,
                reason=f"{type(exc).__name__}: {exc}",
            )
        return GraphRunResult(
            results=results,
            order=order,
            executed=executed,
            replayed=self._replayed(order, executed),
        )


__all__ = ["GraphRunResult", "TaskGraph", "TaskGraphError", "TaskGraphExecutor", "TaskNode"]
