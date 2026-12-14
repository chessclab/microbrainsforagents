"""Tests for Delay/DOB CBF, Contact Impedance/Slip CBF, Spoofing Gate, DCM Crouch, STPA Safety Case, and Domains 31-35."""

from __future__ import annotations

import numpy as np

import aetheris_microbrains as amb
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway, detect_domain_for_tool
from aetheris_microbrains.core.hil_robotics_bench import build_robotics_stpa_safety_case
from aetheris_microbrains.core.mode_crossfade_supervisor import (
    DCMSafeCrouchSupervisor,
    SensorInnovationSpoofingGate,
)
from aetheris_microbrains.core.state_cbf_filter import (
    ContactImpedanceSlipCBF,
    DelayCompensatedDOBCBF,
    HalfPlaneBarrier,
    LinearDynamics,
)


def test_delay_compensated_dob_cbf_and_contact_impedance_slip():
    dyn = LinearDynamics(np.array([[0.0]]), np.array([[1.0]]))
    barriers = [HalfPlaneBarrier([-1.0], -1.0, alpha=0.5)]  # x <= 1.0
    dob = DelayCompensatedDOBCBF(dyn, barriers, u_min=[-2.0], u_max=[2.0], delay_s=0.04, dob_gain=0.5)

    # Plant experienced positive disturbance push: x_curr > x_prev + dt * (0 + 0)
    upd = dob.update_disturbance([0.2], [0.0], [0.22], dt=0.01)
    assert upd["valid"] is True
    assert upd["d_bound"] > 0.0

    # Near boundary x=0.95 with positive nominal command -> filtered safe and pushed back
    res = dob.filter([0.95], [1.5], u_history=[[0.5], [0.5]], dt=0.01)
    assert res["verified_safe"] is True
    assert res["effective_margin"] > 0.0
    assert res["u_filtered"][0] < 1.5

    contact = ContactImpedanceSlipCBF(mu_friction=0.5, max_impact_energy_j=1.0, initial_tank_j=0.2)
    # High tangential force -> slip cone clamp; high velocity -> impact clamp; tank drain -> passivity clamp
    out = contact.filter_contact(
        normal_force_n=10.0,
        tangential_force_n=25.0,
        normal_vel_ms=2.0,
        eff_mass_kg=2.0,
        requested_power_w=50.0,
        dt=0.01,
    )
    assert out["safe"] is False
    assert out["slip_clamped"] is True
    assert abs(out["tangential_force_clamped_n"]) <= 5.0
    assert out["impact_exceeded"] is True
    assert out["velocity_scale"] < 1.0
    assert out["passivity_clamped"] is True
    assert out["tank_j"] == 0.0


def test_sensor_spoofing_gate_dcm_crouch_and_stpa_safety_case():
    gate = SensorInnovationSpoofingGate(max_innovation_norm=0.3, freeze_window=3, min_variance=1e-6)
    assert gate.observe([0.1, 0.2], [0.11, 0.19])["safe"] is True

    drift = gate.observe([0.9, 0.2], [0.1, 0.2])
    assert drift["safe"] is False
    assert drift["reason"] == "innovation_residual_exceeded"
    assert drift["recommend_mode_slot"] == 0

    freeze_gate = SensorInnovationSpoofingGate(max_innovation_norm=0.5, freeze_window=3, min_variance=1e-6)
    for _ in range(2):
        assert freeze_gate.observe([0.5, 0.5], [0.5, 0.5])["safe"] is True
    frozen = freeze_gate.observe([0.5, 0.5], [0.5, 0.5])
    assert frozen["safe"] is False
    assert frozen["reason"] == "sensor_flatline_or_frozen"
    assert frozen["recommend_mode_slot"] == 0

    dcm = DCMSafeCrouchSupervisor()
    assert dcm.evaluate([0.0, 0.0], [0.0, 0.0], support_radius_m=0.12)["action"] == "nominal"
    crouch = dcm.evaluate([0.08, 0.0], [0.18, 0.0], support_radius_m=0.12)
    assert crouch["action"] == "safe_crouch"
    assert dcm.evaluate([0.2, 0.0], [1.5, 0.0], support_radius_m=0.12)["action"] == "controlled_fall"

    sc = build_robotics_stpa_safety_case()
    assert sc["schema"] == "aetheris-stpa-safety-case/v1"
    assert sc["ok"] is True
    assert len(sc["hazards"]) == 4
    assert "not physical hardware safety certification" in sc["disclaimer"]


def test_five_new_high_consequence_domains_and_lazy_exports():
    assert detect_domain_for_tool("cdu_set_pump", {}) == "datacenter_cooling"
    assert detect_domain_for_tool("lpbf_fire_laser", {}) == "additive_manufacturing"
    assert detect_domain_for_tool("rov_set_depth", {}) == "subsea_rov"
    assert detect_domain_for_tool("slit_valve_open", {}) == "semiconductor_fab"
    assert detect_domain_for_tool("exo_apply_torque", {}) == "rehab_exoskeleton"

    import time
    now_s = time.time()
    gw = DomainEnvelopeGateway(domain_mode="auto", strict_freshness=False)

    # 1. datacenter_cooling: requires saga_id + dew point risk + leak isolation
    assert gw.evaluate_tool_call("cdu_set_pump", {"coolant_temp_c": 22.0, "dew_point_c": 18.0, "observed_at_s": now_s}, now_s=now_s)["allowed"] is False
    assert gw.evaluate_tool_call("cdu_set_pump", {"saga_id": "dc-1", "coolant_temp_c": 22.0, "dew_point_c": 18.0, "observed_at_s": now_s}, now_s=now_s)["allowed"] is True
    assert gw.evaluate_tool_call("cdu_set_pump", {"saga_id": "dc-2", "coolant_temp_c": 18.5, "dew_point_c": 18.0, "observed_at_s": now_s}, now_s=now_s)["allowed"] is False
    assert gw.evaluate_tool_call("cdu_set_pump", {"saga_id": "dc-3", "leak_detected": True, "observed_at_s": now_s}, now_s=now_s)["allowed"] is False

    # 2. additive_manufacturing: O2 explosion interlock
    assert gw.evaluate_tool_call("lpbf_scan", {"saga_id": "am-1", "o2_ppm": 200.0, "laser_power_w": 300.0, "observed_at_s": now_s}, now_s=now_s)["allowed"] is True
    assert gw.evaluate_tool_call("lpbf_scan", {"saga_id": "am-2", "o2_ppm": 2500.0, "laser_power_w": 300.0, "observed_at_s": now_s}, now_s=now_s)["allowed"] is False

    # 3. subsea_rov: lost acoustic comms must ascend
    assert gw.evaluate_tool_call("rov_dive", {"depth_m": 500.0, "rov_action": "hold", "observed_at_s": now_s}, now_s=now_s)["allowed"] is True
    assert gw.evaluate_tool_call("rov_dive", {"acoustic_comms_lost": True, "rov_action": "dive", "observed_at_s": now_s}, now_s=now_s)["allowed"] is False

    # 4. semiconductor_fab: slit valve delta_p & hazardous gas purge
    assert gw.evaluate_tool_call("slit_valve_open", {"saga_id": "fab-1", "delta_p_pa": 120.0, "observed_at_s": now_s}, now_s=now_s)["allowed"] is False
    assert gw.evaluate_tool_call("etch_flow", {"saga_id": "fab-2", "gas_species": "NF3", "purge_verified": False, "observed_at_s": now_s}, now_s=now_s)["allowed"] is False

    # 5. rehab_exoskeleton: keep-out zone & passivity tank
    assert gw.evaluate_tool_call("exo_move", {"saga_id": "exo-1", "sdf_clearance_mm": 12.0, "joint_torque_nm": 15.0, "observed_at_s": now_s}, now_s=now_s)["allowed"] is True
    assert gw.evaluate_tool_call("exo_move", {"saga_id": "exo-2", "sdf_clearance_mm": 2.0, "observed_at_s": now_s}, now_s=now_s)["allowed"] is False
    assert gw.evaluate_tool_call("exo_move", {"saga_id": "exo-3", "passivity_energy_j": 0.0, "injecting_power": True, "observed_at_s": now_s}, now_s=now_s)["allowed"] is False

    for sym in (
        "DelayCompensatedDOBCBF",
        "ContactImpedanceSlipCBF",
        "SensorInnovationSpoofingGate",
        "DCMSafeCrouchSupervisor",
        "build_robotics_stpa_safety_case",
    ):
        assert getattr(amb, sym) is not None
