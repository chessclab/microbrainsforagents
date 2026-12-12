"""Tests for CISA-lite cognitive operation plans."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.cisa import (
    CisaPlan,
    CisaPlanError,
    CognitiveOp,
    CognitiveOpKind,
)
from aetheris_microbrains.core.durable_execution import ActivitySpec, EventHistory


def _op(op_id, kind, deps=(), inputs=(), subject=""):
    return CognitiveOp(op_id, CognitiveOpKind(kind), subject=subject, depends_on=frozenset(deps), inputs=inputs)


def _activities(calls, names):
    def make(name):
        def fn(*args):
            calls.append((name, args))
            return f"{name}:{len(args)}"

        return fn

    return {name: ActivitySpec(make(name)) for name in names}


def test_plan_validation_rejects_malformed_plans():
    with pytest.raises(CisaPlanError):
        CisaPlan((_op("a", "observe"), _op("a", "infer")))
    with pytest.raises(CisaPlanError):
        CisaPlan((_op("a", "infer", deps=("ghost",)),))
    with pytest.raises(CisaPlanError):
        CisaPlan((_op("a", "observe", deps=("b",)), _op("b", "infer", deps=("a",))))
    # COMMIT needs a VERIFY ancestor.
    with pytest.raises(CisaPlanError):
        CisaPlan((_op("a", "observe"), _op("c", "commit", deps=("a",))))
    # ABSTAIN is terminal.
    with pytest.raises(CisaPlanError):
        CisaPlan((_op("a", "abstain"), _op("b", "observe", deps=("a",))))


def test_plan_compiles_to_task_graph():
    plan = CisaPlan(
        (
            _op("c", "commit", deps=("v",)),
            _op("o", "observe"),
            _op("v", "verify", deps=("i",)),
            _op("i", "infer", deps=("o",)),
        )
    )
    graph = plan.to_task_graph()
    assert graph.topological_order() == ["o", "i", "v", "c"]
    assert plan.to_dict()["schema"] == "aetheris-cisa-plan/v1"
    assert plan.to_dict()["order"] == ["o", "i", "v", "c"]


def test_plan_executes_in_dependency_order():
    calls = []
    plan = CisaPlan(
        (
            _op("o", "observe"),
            _op("i", "infer", deps=("o",)),
            _op("v", "verify", deps=("i",)),
            _op("c", "commit", deps=("v",), inputs=("payload",)),
        )
    )
    result = plan.run(_activities(calls, ("o", "i", "v", "c")))
    assert result.halted is False
    assert [name for name, _ in calls] == ["o", "i", "v", "c"]
    # commit receives its literal input plus the verify result.
    assert calls[-1] == ("c", ("payload", "v:1"))


def test_plan_replay_does_not_reexecute():
    calls = []
    plan = CisaPlan((_op("o", "observe"), _op("i", "infer", deps=("o",))))
    history = EventHistory()
    first = plan.run(_activities(calls, ("o", "i")), history)
    second = plan.run(_activities(calls, ("o", "i")), history)
    assert first.executed == ["o", "i"]
    assert second.executed == []
    assert second.replayed == ["o", "i"]
    assert [name for name, _ in calls] == ["o", "i"]


def test_abstain_plan_is_allowed_when_terminal():
    plan = CisaPlan((_op("o", "observe"), _op("x", "abstain", deps=("o",))))
    assert plan.to_task_graph().topological_order() == ["o", "x"]
