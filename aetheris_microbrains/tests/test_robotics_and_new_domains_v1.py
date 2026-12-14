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


def test_mb01_to_mb06_and_gateway_thread_safety():
    import time
    from concurrent.futures import ThreadPoolExecutor

    import pytest

    from aetheris_microbrains.core.domain_conformance import _not_allowed, generate_cases, run_conformance
    from aetheris_microbrains.core.domain_gateway import (
        BUILTIN_DOMAIN_TOOL_PREFIXES,
        find_domain_prefix_collisions,
    )
    from aetheris_microbrains.core.universal_runtime import DomainExtensionSpec

    # MB-01: Unknown / ambiguous verdicts must NOT pass _not_allowed() or conformance
    assert _not_allowed({"decision": "unknown"}) is False
    assert _not_allowed({"decision": "error"}) is False
    assert _not_allowed({"decision": "maybe"}) is False
    assert _not_allowed({"decision": "deny"}) is True
    assert _not_allowed({"action": "escalate"}) is True

    class _UnknownVerdictEngine:
        def evaluate(self, _domain, _payload):
            return {"decision": "unknown"}

    mb01_cases = generate_cases("demo", {"max_age_ms": 100, "required_sensors": ["imu"]})
    mb01_rep = run_conformance(_UnknownVerdictEngine(), mb01_cases, domain="demo")
    assert mb01_rep.ok is False

    # MB-02: Single required sensor and multi-sensor leave-one-out must both fail a broken engine
    single_cases = generate_cases("demo", {"required_sensors": ["imu"]}, now_ms=10_000)
    ids_single = {c.case_id for c in single_cases}
    assert "missing_all_sensors_denied" in ids_single
    assert "missing_sensor_denied:imu" in ids_single

    class _BrokenFirstSensorEngine:
        def evaluate(self, domain, payload):
            if domain == "__aetheris_conformance_unknown_domain__":
                return {"decision": "deny"}
            stamps = payload.get("sensor_timestamps")
            if stamps is not None and "camera" not in stamps and len(stamps) == 1 and "lidar" in stamps:
                return {"decision": "deny"}
            if "value" in payload:
                return {"decision": "deny"}
            return {"decision": "allow"}

    two_sensor_cases = generate_cases("demo", {"required_sensors": ["lidar", "camera"]}, now_ms=10_000)
    two_rep = run_conformance(_BrokenFirstSensorEngine(), two_sensor_cases, domain="demo")
    assert two_rep.ok is False
    failed_ids = {f["case"] for f in two_rep.to_dict()["failed"]}
    assert "missing_sensor_denied:lidar" in failed_ids
    assert "missing_all_sensors_denied" in failed_ids

    # MB-03: No train_ prefix collision between gpu and rail_signaling + collision check on registration
    assert find_domain_prefix_collisions(BUILTIN_DOMAIN_TOOL_PREFIXES) == []
    assert detect_domain_for_tool("train_resnet", {}) == "gpu"
    assert detect_domain_for_tool("rail_train_brake", {}) == "rail_signaling"

    gw = DomainEnvelopeGateway(domain_mode="auto")
    with pytest.raises(ValueError, match="collision"):
        gw.register_domain_spec(DomainExtensionSpec(domain="custom_dup", tool_prefixes=("gpu_",)))

    # MB-04: Explicit outcome semantics (NOT_APPLICABLE vs fail-closed DENY)
    unmatched_open = gw.evaluate_tool_call("unknown_random_tool", {})
    assert unmatched_open["matched"] is False and unmatched_open["outcome"] == "NOT_APPLICABLE"

    gw_closed = DomainEnvelopeGateway(domain_mode="auto", fail_closed_on_unknown=True)
    unmatched_closed = gw_closed.evaluate_tool_call("unknown_random_tool", {})
    assert unmatched_closed["allowed"] is False and unmatched_closed["action"] == "deny" and unmatched_closed["outcome"] == "DENY"

    bad_override = gw.evaluate_tool_call("cdu_set_pump", {}, domain_override="nonexistent_domain")
    assert bad_override["allowed"] is False and bad_override["action"] == "deny" and bad_override["outcome"] == "DENY"

    # MB-05: Negative notional_usd must be denied by supply_chain
    now_s = time.time()
    neg_supply = gw.evaluate_tool_call(
        "supply_po",
        {"saga_id": "sup-neg", "notional_usd": -100.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert neg_supply["allowed"] is False and "negative_notional_usd" in neg_supply["reason"]

    # MB-06: sci_discovery trusts trusted_context over spoofed args.agent_role
    spoofed = gw.evaluate_tool_call(
        "evaluator_score",
        {"saga_id": "sci-sec-1", "dataset_split": "holdout", "agent_role": "isolated_evaluator", "observed_at_s": now_s},
        now_s=now_s,
        trusted_context={"agent_role": "researcher"},
    )
    assert spoofed["allowed"] is False and "holdout_data_leakage_blocked" in spoofed["reason"]

    trusted_ok = gw.evaluate_tool_call(
        "evaluator_score",
        {"saga_id": "sci-sec-2", "dataset_split": "holdout", "agent_role": "researcher", "observed_at_s": now_s},
        now_s=now_s,
        trusted_context={"agent_role": "isolated_evaluator"},
    )
    assert trusted_ok["allowed"] is True

    gw_strict_sci = DomainEnvelopeGateway(
        domain_mode="auto",
        domain_config={"sci_discovery": {"require_trusted_role": True}},
    )
    unverified_sci = gw_strict_sci.evaluate_tool_call(
        "evaluator_score",
        {"saga_id": "sci-sec-3", "dataset_split": "holdout", "agent_role": "isolated_evaluator", "observed_at_s": now_s},
        now_s=now_s,
    )
    assert unverified_sci["allowed"] is False and unverified_sci["reason"] == "unverified_agent_role_rejected"

    # Thread-safety race: concurrent _eval_specific_domain calls never mutate domain_mode or leak domains
    def _worker(idx: int):
        if idx % 3 == 0:
            res = gw._eval_specific_domain("plc", "plc_write", {"observed_at_s": now_s}, now_s=now_s)
            return "plc", res["domain"], gw.domain_mode
        if idx % 3 == 1:
            res = gw._eval_specific_domain("energy", "bess_dispatch", {"power_kw": 10.0, "observed_at_s": now_s}, now_s=now_s)
            return "energy", res["domain"], gw.domain_mode
        res = gw._eval_specific_domain("gpu", "gpu_step", {"observed_at_s": now_s}, now_s=now_s)
        return "gpu", res["domain"], gw.domain_mode

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_worker, range(90)))
    assert all(exp == got and mode == "auto" for exp, got, mode in outcomes)
    assert gw.domain_mode == "auto"
