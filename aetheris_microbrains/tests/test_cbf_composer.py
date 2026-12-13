"""Tests for lexicographic CBF tier composition."""

from __future__ import annotations

import numpy as np
import pytest

from aetheris_microbrains.core.cbf_composer import CBFComposer
from aetheris_microbrains.core.state_cbf_filter import HalfPlaneBarrier, LinearDynamics


def _integrator() -> LinearDynamics:
    return LinearDynamics(np.array([[0.0]]), np.array([[1.0]]))


def _wall(a: float, b: float, alpha: float = 0.5) -> HalfPlaneBarrier:
    """h(x) = a*x - b >= 0."""
    return HalfPlaneBarrier([a], b, alpha=alpha)


class _Backup:
    def __init__(self, action):
        self.action = action

    def compute_safe_action(self, x):
        return self.action


def test_all_tiers_active_when_feasible():
    composer = CBFComposer(
        _integrator(),
        [("safety", [_wall(-1.0, -1.0)]), ("goal", [_wall(-1.0, 0.0)])],
        u_min=[-2.0], u_max=[2.0],
    )
    res = composer.filter([0.2], [0.0])
    assert res.verified_safe is True
    assert res.active_tiers == ["safety", "goal"]
    assert res.relaxed_tiers == []
    assert res.status == "composed_safe"
    assert res.u_safe[0] <= 0.0 + 1e-6


def test_infeasible_tier_is_relaxed_explicitly():
    composer = CBFComposer(
        _integrator(),
        [("safety", [_wall(-1.0, -1.0)]), ("conflicting", [_wall(1.0, 2.0)])],
        u_min=[-2.0], u_max=[2.0],
    )
    res = composer.filter([0.5], [0.0])
    assert res.verified_safe is True
    assert res.active_tiers == ["safety"]
    assert res.relaxed_tiers == ["conflicting"]
    assert res.status == "composed_with_relaxation"
    assert res.per_tier["conflicting"]["verified_safe"] is False
    # the surviving tier is still enforced (safety: u <= 0.25 at x=0.5)
    assert res.u_safe[0] <= 0.25 + 1e-6
    assert res.per_tier["safety"]["verified_safe"] is True


def test_failed_top_tier_is_not_bypassed_by_lower_tier():
    # The top tier is infeasible; a lower tier alone would be feasible. The
    # composer must not return that lower-tier solution as verified_safe.
    composer = CBFComposer(
        _integrator(),
        [("top", [_wall(-1.0, 0.0), _wall(1.0, 2.0)]), ("low", [_wall(-1.0, -1.0)])],
        u_min=[-2.0], u_max=[2.0],
        backup_controller=_Backup([0.5]),
    )
    res = composer.filter([1.0], [0.0])
    assert res.verified_safe is False
    assert res.status == "simplex_braking_engaged"
    assert "low" not in res.active_tiers
    assert res.relaxed_tiers == ["top", "low"]
    assert res.per_tier["low"]["status"] == "not_evaluated"


def test_failed_top_tier_without_backup_is_unsafe():
    composer = CBFComposer(
        _integrator(),
        [("top", [_wall(-1.0, 0.0), _wall(1.0, 2.0)]), ("low", [_wall(-1.0, -1.0)])],
        u_min=[-2.0], u_max=[2.0],
    )
    res = composer.filter([1.0], [0.0])
    assert res.verified_safe is False
    assert res.status == "unsafe_no_solution"


def test_priority_order_decides_which_tier_survives():
    high_first = CBFComposer(
        _integrator(),
        [("high", [_wall(-1.0, -1.0)]), ("low", [_wall(1.0, 2.0)])],
        u_min=[-2.0], u_max=[2.0],
    )
    low_first = CBFComposer(
        _integrator(),
        [("low", [_wall(1.0, 2.0)]), ("high", [_wall(-1.0, -1.0)])],
        u_min=[-2.0], u_max=[2.0],
    )
    assert high_first.filter([0.5], [0.0]).active_tiers == ["high"]
    assert low_first.filter([0.5], [0.0]).active_tiers == ["low"]


def test_simplex_backup_when_top_tier_infeasible():
    composer = CBFComposer(
        _integrator(),
        [("opposed", [_wall(-1.0, 0.0), _wall(1.0, 2.0)])],
        u_min=[-2.0], u_max=[2.0],
        backup_controller=_Backup([0.5]),
    )
    res = composer.filter([1.0], [0.0])
    assert res.verified_safe is False
    assert res.status == "simplex_braking_engaged"
    assert res.backend == "backup_controller"
    assert res.u_safe[0] == pytest.approx(0.5)


def test_unsafe_without_backup():
    composer = CBFComposer(
        _integrator(),
        [("opposed", [_wall(-1.0, 0.0), _wall(1.0, 2.0)])],
        u_min=[-2.0], u_max=[2.0],
    )
    res = composer.filter([1.0], [0.0])
    assert res.verified_safe is False
    assert res.status == "unsafe_no_solution"


def test_invalid_input_fails_closed():
    composer = CBFComposer(_integrator(), [("s", [_wall(-1.0, -1.0)])], u_min=[-1.0], u_max=[1.0])
    res = composer.filter([float("nan")], [0.0])
    assert res.verified_safe is False
    assert res.status == "invalid_nonfinite_input"
    assert res.relaxed_tiers == ["s"]


def test_box_bounds_are_respected():
    composer = CBFComposer(
        _integrator(), [("s", [_wall(-1.0, -1.0)])], u_min=[-0.3], u_max=[0.3],
    )
    res = composer.filter([0.0], [5.0])
    assert -0.3 - 1e-9 <= res.u_safe[0] <= 0.3 + 1e-9


def test_deterministic():
    composer = CBFComposer(
        _integrator(), [("a", [_wall(-1.0, -1.0)]), ("b", [_wall(1.0, 1.0)])], u_min=[-2.0], u_max=[2.0],
    )
    first = composer.filter([0.3], [0.4]).to_dict()
    second = composer.filter([0.3], [0.4]).to_dict()
    assert first == second


def test_validation():
    with pytest.raises(ValueError):
        CBFComposer(_integrator(), [])
    with pytest.raises(ValueError):
        CBFComposer(_integrator(), [("a", [_wall(-1.0, -1.0)]), ("a", [_wall(1.0, 0.0)])])
    with pytest.raises(ValueError):
        CBFComposer(_integrator(), [("a", [])])
    with pytest.raises(TypeError):
        CBFComposer(_integrator(), [("a", ["not-a-barrier"])])


def test_bounds_must_match_control_dim():
    with pytest.raises(ValueError):
        CBFComposer(_integrator(), [("s", [_wall(-1.0, -1.0)])], u_min=[-1.0, -1.0])
    with pytest.raises(ValueError):
        CBFComposer(_integrator(), [("s", [_wall(-1.0, -1.0)])], u_max=[1.0, 1.0])
    with pytest.raises(ValueError):
        CBFComposer(_integrator(), [("s", [_wall(-1.0, -1.0)])], u_min=[1.0], u_max=[-1.0])


class _BrokenBackup:
    def compute_safe_action(self, x):
        raise RuntimeError("solver diverged")


class _NonFiniteBackup:
    def compute_safe_action(self, x):
        return [float("nan")]


def test_failing_backup_is_reported_and_fails_closed():
    composer = CBFComposer(
        _integrator(),
        [("opposed", [_wall(-1.0, 0.0), _wall(1.0, 2.0)])],
        u_min=[-2.0],
        u_max=[2.0],
        backup_controller=_BrokenBackup(),
    )
    res = composer.filter([1.0], [0.0])
    assert res.verified_safe is False
    assert res.status == "unsafe_no_solution"
    assert res.backend == "python_numpy"
    assert res.per_tier["_backup"]["status"] == "error"
    assert "solver diverged" in res.per_tier["_backup"]["error"]


def test_nonfinite_backup_action_is_rejected():
    composer = CBFComposer(
        _integrator(),
        [("opposed", [_wall(-1.0, 0.0), _wall(1.0, 2.0)])],
        u_min=[-2.0],
        u_max=[2.0],
        backup_controller=_NonFiniteBackup(),
    )
    res = composer.filter([1.0], [0.0])
    assert res.verified_safe is False
    assert res.status == "unsafe_no_solution"
