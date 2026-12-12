"""Tests for durable dependency-graph execution."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.cognitive_task_graph import (
    TaskGraph,
    TaskGraphError,
    TaskGraphExecutor,
    TaskNode,
)
from aetheris_microbrains.core.durable_execution import ActivitySpec, EventHistory


def _graph(*nodes) -> TaskGraph:
    return TaskGraph(tuple(nodes))


def _activities(calls, names=("a", "b", "c"), fail: str = ""):
    def make(name):
        def fn(*args):
            calls.append((name, args))
            if name == fail:
                raise RuntimeError(f"{name} failed")
            return f"{name}:{sum(a for a in args if isinstance(a, int))}"
        return fn

    return {
        name: ActivitySpec(make(name), idempotent=False, compensate=lambda _r, n=name: calls.append((f"undo-{n}", ())))
        for name in names
    }


def test_graph_validation():
    with pytest.raises(TaskGraphError):
        _graph(TaskNode("a"), TaskNode("a"))
    with pytest.raises(TaskGraphError):
        _graph(TaskNode("a", depends_on=frozenset({"ghost"})))
    with pytest.raises(TaskGraphError):
        _graph(TaskNode("a", depends_on=frozenset({"b"})), TaskNode("b", depends_on=frozenset({"a"})))
    graph = _graph(TaskNode("b", depends_on=frozenset({"a"})), TaskNode("a"))
    assert graph.topological_order() == ["a", "b"]


def test_execution_respects_dependencies():
    calls = []
    graph = _graph(
        TaskNode("c", depends_on=frozenset({"a", "b"}), inputs=(1,)),
        TaskNode("a"),
        TaskNode("b", depends_on=frozenset({"a"})),
    )
    result = TaskGraphExecutor(graph, EventHistory(), _activities(calls)).run()
    assert result.halted is False
    assert result.order == ["a", "b", "c"]
    assert [name for name, _args in calls] == ["a", "b", "c"]
    assert result.results["c"] == "c:1"


def test_replay_does_not_reexecute():
    calls = []
    graph = _graph(TaskNode("a"), TaskNode("b", depends_on=frozenset({"a"})))
    history = EventHistory()
    first = TaskGraphExecutor(graph, history, _activities(calls, ("a", "b"))).run()
    assert first.executed == ["a", "b"]
    second = TaskGraphExecutor(graph, history, _activities(calls, ("a", "b"))).run()
    assert second.executed == []
    assert second.replayed == ["a", "b"]
    assert second.results == first.results
    assert [name for name, _ in calls] == ["a", "b"]


def test_extending_graph_recomputes_only_new_nodes():
    calls = []
    history = EventHistory()
    base = _graph(TaskNode("a"), TaskNode("b", depends_on=frozenset({"a"})))
    TaskGraphExecutor(base, history, _activities(calls, ("a", "b"))).run()
    extended = _graph(
        TaskNode("a"),
        TaskNode("b", depends_on=frozenset({"a"})),
        TaskNode("c", depends_on=frozenset({"b"})),
    )
    result = TaskGraphExecutor(extended, history, _activities(calls)).run()
    assert result.executed == ["c"]
    assert result.replayed == ["a", "b"]
    assert [name for name, _ in calls] == ["a", "b", "c"]


def test_failure_compensates_and_reports():
    calls = []
    graph = _graph(TaskNode("a"), TaskNode("b", depends_on=frozenset({"a"})), TaskNode("c", depends_on=frozenset({"b"})))
    result = TaskGraphExecutor(graph, EventHistory(), _activities(calls, fail="b")).run()
    assert result.halted is True
    assert "b failed" in result.reason
    assert ("undo-a", ()) in calls
    assert result.results.get("a", "").startswith("a:")


def test_executor_requires_matching_activities():
    graph = _graph(TaskNode("a"))
    with pytest.raises(TaskGraphError):
        TaskGraphExecutor(graph, EventHistory(), {})
    with pytest.raises(TaskGraphError):
        TaskGraphExecutor(graph, EventHistory(), {"a": ActivitySpec(lambda: 1), "b": ActivitySpec(lambda: 2)})
