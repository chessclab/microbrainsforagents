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
    # "a" was compensated: its result must not be reported as durable state.
    assert "a" not in result.results
    # "c" never ran and has no history entry, so it is not a replay either.
    assert result.replayed == []


def test_replay_after_compensation_reexecutes_compensated_nodes():
    calls = []
    graph = _graph(TaskNode("a"), TaskNode("b", depends_on=frozenset({"a"})))
    history = EventHistory()
    failed = TaskGraphExecutor(graph, history, _activities(calls, ("a", "b"), fail="b")).run()
    assert failed.halted is True

    calls.clear()
    second = TaskGraphExecutor(
        graph, history, _activities(calls, ("a", "b")),
        reauthorize=lambda *_a: True,
    ).run()
    assert second.halted is False
    # "a" was undone by compensation, so it must run again, not be replayed.
    assert second.executed == ["a", "b"]
    assert second.replayed == []


def test_replay_counts_only_nodes_with_durable_completions():
    def plain(calls, names=("a", "b", "c", "d"), fail=""):
        def make(name):
            def fn(*args):
                calls.append((name, args))
                if name == fail:
                    raise RuntimeError(f"{name} failed")
                return f"{name}:{sum(a for a in args if isinstance(a, int))}"
            return fn
        return {n: ActivitySpec(make(n), idempotent=False) for n in names}

    calls = []
    history = EventHistory()
    TaskGraphExecutor(
        _graph(TaskNode("a"), TaskNode("b", depends_on=frozenset({"a"}))),
        history, plain(calls, ("a", "b")),
    ).run()

    graph = _graph(
        TaskNode("a"),
        TaskNode("b", depends_on=frozenset({"a"})),
        TaskNode("c", depends_on=frozenset({"b"})),
        TaskNode("d", depends_on=frozenset({"c"})),
    )
    result = TaskGraphExecutor(graph, history, plain(calls, fail="c")).run()
    assert result.halted is True
    # "a" and "b" are served from history; "c" failed and "d" never started,
    # so neither may be reported as replayed.
    assert result.replayed == ["a", "b"]
    assert "c" not in result.replayed and "d" not in result.replayed


def test_executor_requires_matching_activities():
    graph = _graph(TaskNode("a"))
    with pytest.raises(TaskGraphError):
        TaskGraphExecutor(graph, EventHistory(), {})
    with pytest.raises(TaskGraphError):
        TaskGraphExecutor(graph, EventHistory(), {"a": ActivitySpec(lambda: 1), "b": ActivitySpec(lambda: 2)})
