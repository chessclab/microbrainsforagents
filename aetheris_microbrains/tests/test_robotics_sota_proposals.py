"""Tests for Phase 1 Robotics SOTA proposals."""

from __future__ import annotations

import numpy as np
import pytest

from aetheris_microbrains.core.cbf_composer import MonotonicRiskModulator
from aetheris_microbrains.core.hil_robotics_bench import run_hil_fault_injection_matrix
from aetheris_microbrains.core.state_cbf_filter import HalfPlaneBarrier, LinearDynamics, StateCBFSafetyFilter
from aetheris_microbrains.core.vla_gating import SkillLibrary, VLActionGate, lse_barrier_gradient
from aetheris_microbrains.hosts.fleet_coordinator import FleetCoordinator, FleetRobot


class _ZeroBackup:
    def compute_safe_action(self, x):
        return np.zeros(len(x), dtype=np.float64)


def test_vla_chunk_prefix_shield_and_lse_gradient():
    dyn = LinearDynamics(np.array([[0.0]]), np.array([[1.0]]))
    barriers = [HalfPlaneBarrier([-1.0], -1.0, alpha=0.5)]  # x <= 1.0
    sf = StateCBFSafetyFilter(dyn, barriers, u_min=[-1.0], u_max=[1.0])
    gate = VLActionGate(skill_library=SkillLibrary(), safety_filter=sf)

    # First step safe, uncertainty growth inflates margin until infeasible at later step
    res = gate.certify_action_chunk_prefix(
        [0.0],
        [[0.2], [0.2], [0.2], [0.2], [0.2]],
        dt=0.5,
        uncertainty_growth=1.2,
        backup_controller=_ZeroBackup(),
    )
    assert res["total_steps"] == 5
    assert 1 <= res["certified_steps"] < 5
    assert res["truncated"] is True
    assert res["fallback_engaged"] is True
    assert res["fallback_action"] == [0.0]

    val, grad_u = lse_barrier_gradient([0.5], [0.0], dyn, barriers, beta=8.0)
    assert np.isfinite(val)
    # h = 1 - x => grad_x = [-1], g = [[1]] => d/du points negative (moving left increases barrier)
    assert grad_u[0] < 0.0


def test_monotonic_risk_modulator_never_relaxes():
    mod = MonotonicRiskModulator()
    out = mod.modulate(0.05, 0.8, ["human_occluded", "slippery_surface", "unknown_tag"])
    assert out["effective_margin"] > 0.05
    assert 0.0 < out["effective_alpha"] < 0.8

    clean = mod.modulate(0.05, 0.8, [])
    assert clean["effective_margin"] == 0.05
    assert clean["effective_alpha"] == 0.8


def test_fleet_coordinator_resolve_joint_conflicts():
    fc = FleetCoordinator(
        [FleetRobot("r1", (0.0, 0.0)), FleetRobot("r2", (2.0, 0.0))],
        min_separation=0.5,
    )
    res = fc.resolve_joint_conflicts({"r1": (1.0, 1.0), "r2": (1.1, 1.0)}, priority_order=["r2", "r1"])
    assert res["conflict_free"] is False
    assert res["decisions"] == {"r2": "proceed", "r1": "yield"}
    assert len(res["conflicts"]) == 1


@pytest.mark.hil
def test_hil_fault_injection_matrix_all_fail_closed():
    report = run_hil_fault_injection_matrix()
    assert report["total"] == 4
    assert report["passed"] == 4
    assert report["all_fail_closed"] is True
    assert "not physical hardware safety certification" in report["disclaimer"]
