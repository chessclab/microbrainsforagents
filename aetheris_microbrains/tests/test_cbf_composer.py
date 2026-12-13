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


def test_randomized_property_vs_monolithic_qp():
    from aetheris_microbrains.core.state_cbf_filter import StateCBFSafetyFilter

    rng = np.random.default_rng(20261213)
    dyn = LinearDynamics(np.array([[-0.1, 0.2], [0.0, -0.1]]), np.eye(2))
    u_min = np.array([-3.0, -3.0])
    u_max = np.array([3.0, 3.0])

    # 1. Randomized multi-tier instances compared against monolithic StateCBFSafetyFilter
    for _ in range(25):
        x = rng.uniform(-1.0, 1.0, size=2)
        u_nom = rng.uniform(-4.0, 4.0, size=2)
        tiers = []
        for t_idx in range(3):
            barriers = []
            for _b in range(2):
                a = rng.normal(size=2)
                if np.linalg.norm(a) < 0.2:
                    a = np.array([1.0, 0.5])
                b_val = float(rng.uniform(-2.0, 0.5))
                alpha = float(rng.uniform(0.3, 1.5))
                barriers.append(HalfPlaneBarrier(a, b_val, alpha=alpha))
            tiers.append((f"tier_{t_idx}", barriers))

        all_barriers = [b for _name, bs in tiers for b in bs]
        mono_res = StateCBFSafetyFilter(dyn, all_barriers, u_min, u_max, max_iters=400, tol=1e-9).filter(x, u_nom)
        composer = CBFComposer(dyn, tiers, u_min=u_min, u_max=u_max, max_iters=400, tol=1e-9)
        comp_res = composer.filter(x, u_nom)

        if mono_res.get("verified_safe"):
            assert comp_res.verified_safe is True
            assert comp_res.relaxed_tiers == []
            assert np.all(comp_res.u_safe >= u_min - 1e-6)
            assert np.all(comp_res.u_safe <= u_max + 1e-6)
            fx = dyn.f(x)
            gx = dyn.g(x)
            for b in all_barriers:
                grad = b.grad_h(x)
                lhs = float(np.dot(grad, fx) + np.dot(grad, gx @ comp_res.u_safe) + b.alpha * b.h(x))
                assert lhs >= -1e-4

        # Any tier marked active must actually hold for u_safe; any tier after failure must be not_evaluated
        failed_seen = False
        for t_name, t_bs in tiers:
            if failed_seen:
                assert comp_res.per_tier[t_name]["status"] == "not_evaluated"
            elif t_name in comp_res.relaxed_tiers:
                failed_seen = True
            else:
                fx = dyn.f(x)
                gx = dyn.g(x)
                for b in t_bs:
                    grad = b.grad_h(x)
                    lhs = float(np.dot(grad, fx) + np.dot(grad, gx @ comp_res.u_safe) + b.alpha * b.h(x))
                    assert lhs >= -1e-4

    # 2. Explicit check: infeasible higher tier prevents evaluating later feasible tiers
    for _ in range(5):
        x = rng.uniform(-0.5, 0.5, size=2)
        u_nom = rng.uniform(-1.0, 1.0, size=2)
        infeasible_high = [HalfPlaneBarrier([1.0, 0.0], 10.0, alpha=1.0), HalfPlaneBarrier([-1.0, 0.0], 10.0, alpha=1.0)]
        feasible_low = [HalfPlaneBarrier([0.0, 1.0], -5.0, alpha=1.0)]
        comp = CBFComposer(dyn, [("high", infeasible_high), ("low", feasible_low)], u_min=u_min, u_max=u_max)
        res = comp.filter(x, u_nom)
        assert res.verified_safe is False
        assert res.active_tiers == []
        assert res.relaxed_tiers == ["high", "low"]
        assert res.per_tier["low"]["status"] == "not_evaluated"
