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

    # MB-04: Explicit outcome semantics (NOT_APPLICABLE has allowed=False vs fail-closed DENY)
    unmatched_open = gw.evaluate_tool_call("unknown_random_tool", {})
    assert unmatched_open["matched"] is False and unmatched_open["allowed"] is False and unmatched_open["outcome"] == "NOT_APPLICABLE"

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


def test_new01_to_new06_hardening_and_concurrency_stress():
    import time
    from concurrent.futures import ThreadPoolExecutor

    import pytest

    from aetheris_microbrains.core.domain_conformance import EngineConformanceAdapter
    from aetheris_microbrains.core.domain_envelopes import EnvelopeVerdict
    from aetheris_microbrains.core.domain_gateway import (
        BUILTIN_DOMAIN_TOOL_PREFIXES,
        find_domain_prefix_collisions,
    )
    from aetheris_microbrains.core.universal_runtime import (
        DomainExtensionSpec,
        FieldBound,
        StateMachineSpec,
        UniversalDomainEngine,
    )

    now_s = time.time()

    # NEW-01: sci_discovery requires trusted_context by default (zero config)
    gw_default = DomainEnvelopeGateway(domain_mode="auto")
    untrusted_default = gw_default.evaluate_tool_call(
        "evaluator_score",
        {"saga_id": "sci-def-1", "dataset_split": "holdout", "agent_role": "isolated_evaluator", "observed_at_s": now_s},
        now_s=now_s,
    )
    assert untrusted_default["allowed"] is False and untrusted_default["reason"] == "unverified_agent_role_rejected"

    # NEW-02: NOT_APPLICABLE never sets allowed=True
    none_gw = DomainEnvelopeGateway(domain_mode="none")
    res_none = none_gw.evaluate_tool_call("cdu_set_pump", {})
    assert res_none["matched"] is False and res_none["allowed"] is False
    assert res_none["action"] == "not_applicable" and res_none["outcome"] == "NOT_APPLICABLE"

    res_unmatched = gw_default.evaluate_tool_call("totally_unknown_tool", {})
    assert res_unmatched["matched"] is False and res_unmatched["allowed"] is False
    assert res_unmatched["action"] == "not_applicable" and res_unmatched["outcome"] == "NOT_APPLICABLE"

    # NEW-03: Partial prefix overlaps detected & pump_station_ routes cleanly to water
    partial = find_domain_prefix_collisions({"a": ("gpu_",), "b": ("gpu_admin_",)})
    assert len(partial) == 1 and "gpu_" in partial[0][0] and "gpu_admin_" in partial[0][0]
    assert find_domain_prefix_collisions(BUILTIN_DOMAIN_TOOL_PREFIXES) == []
    assert detect_domain_for_tool("pump_station_open", {}) == "water"
    assert detect_domain_for_tool("med_pump_bolus", {}) == "medical"
    with pytest.raises(ValueError, match="collision"):
        gw_default.register_domain_spec(DomainExtensionSpec(domain="custom_gpu_sub", tool_prefixes=("gpu_admin_",)))

    # NEW-04: Non-canonical domain names rejected on registration
    for bad_name in ("MyCustom", " spaced_dom ", "bad.domain", ""):
        with pytest.raises(ValueError, match="Non-canonical"):
            gw_default.register_domain_spec(DomainExtensionSpec(domain=bad_name, tool_prefixes=("x_bad_",)))
    gw_default.register_domain_spec(DomainExtensionSpec(domain="custom_ok", tool_prefixes=("customok_",)))
    assert "custom_ok" in gw_default.envelopes and gw_default._custom_prefix_map["custom_ok"] == ("customok_",)

    # NEW-05: EngineConformanceAdapter preserves escalate/project actions and updated_args
    sup_adapter = EngineConformanceAdapter(gw_default.envelopes["supply_chain"], "supply_chain")
    esc_res = sup_adapter.evaluate(
        "supply_chain",
        {"tool_name": "supply_po", "saga_id": "s-1", "notional_usd": 999_999.0, "observed_at_s": now_s, "now_s": now_s},
    )
    assert esc_res["decision"] == "escalate" and esc_res["action"] == "escalate" and esc_res["allowed"] is False

    proj_adapter = EngineConformanceAdapter(gw_default.envelopes["bms"], "bms")
    proj_res = proj_adapter.evaluate(
        "bms",
        {"tool_name": "bms_set", "saga_id": "b-1", "hvac_setpoint_c": 40.0, "observed_at_s": now_s, "now_s": now_s},
    )
    assert proj_res["decision"] == "project" and proj_res["allowed"] is True
    assert proj_res["updated_args"]["hvac_setpoint_c"] < 40.0

    # NEW-06: Thread-safe atomic state updates, monotonic recorder ticks, and OCC conflict guard
    def _inc_validator(_tool: str, _args, state):
        state["count"] = int(state.get("count", 0)) + 1
        return EnvelopeVerdict("stress_dom", True, "allow", "ok")

    stress_spec = DomainExtensionSpec(
        domain="stress_dom",
        tool_prefixes=("stress_",),
        bounds=(FieldBound("x", 0.0, 10.0, 1.0),),
        fsm=StateMachineSpec(
            states=("READY", "ACTIVE", "SAFE_HALT"),
            initial_state="READY",
            safe_halt_state="SAFE_HALT",
            transitions={"READY": {"go": "ACTIVE", "halt": "SAFE_HALT"}, "ACTIVE": {"halt": "SAFE_HALT"}, "SAFE_HALT": {}},
        ),
        custom_validator=_inc_validator,
    )
    engine = UniversalDomainEngine(stress_spec)

    def _run_eval(i: int):
        v = engine.evaluate("stress_step", {"x": 2.0, "observed_at_s": now_s}, now_s=now_s)
        assert v.allowed is True

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_run_eval, range(320)))

    assert engine.state_store["count"] == 320
    assert engine._state_version == 320
    assert len(engine.recorder) == 640
    assert [f["tick"] for f in engine.recorder._frames] == list(range(1, 641))
    phases = [f["state"]["phase"] for f in engine.recorder._frames]
    assert phases.count("PREPARED") == 320 and phases.count("COMMITTED") == 320

    # Optimistic concurrency & duplicate-commit guard in explicit prepare() -> commit()
    prep_a = engine.prepare("stress_go", {"fsm_event": "go", "x": 1.0, "observed_at_s": now_s}, now_s=now_s)
    prep_b = engine.prepare("stress_go", {"fsm_event": "go", "x": 1.0, "observed_at_s": now_s}, now_s=now_s)
    prep_a.commit()
    assert engine.fsm.state == "ACTIVE"
    with pytest.raises(RuntimeError, match="prepared_evaluation_already_committed"):
        prep_a.commit()
    with pytest.raises(RuntimeError, match="concurrent_state_conflict"):
        prep_b.commit()


def test_aet01_to_aet11_atomicity_audit_and_integrations(tmp_path):
    import json
    import time

    from aetheris_microbrains.core.domain_conformance import generate_cases, run_conformance
    from aetheris_microbrains.core.domain_envelopes import EnvelopeVerdict
    from aetheris_microbrains.core.domain_gateway import CRITICAL_PHYSICAL_DOMAINS
    from aetheris_microbrains.core.universal_runtime import (
        DomainExtensionSpec,
        FieldBound,
        PersistentLeaseRegistry,
        StateMachineSpec,
        UniversalDomainEngine,
        mint_offline_lease,
    )
    from aetheris_microbrains.hook import evaluate_hook_payload
    from aetheris_microbrains.mcp_proxy import MCPProxyGateway

    now_s = time.time()

    # AET-01 & AET-02: Atomic commit failure rollback (OSError in lease_registry) + PREPARED/COMMITTED/ABORTED audit phases
    def _state_bump(_tool: str, _args, state):
        state["applied"] = int(state.get("applied", 0)) + 1
        return EnvelopeVerdict("atomic_dom", True, "allow", "ok")

    atomic_spec = DomainExtensionSpec(
        domain="atomic_dom",
        tool_prefixes=("atm_",),
        bounds=(FieldBound("val", 0.0, 10.0, 1.0),),
        fsm=StateMachineSpec(
            states=("INIT", "RUN", "SAFE_HALT"),
            initial_state="INIT",
            safe_halt_state="SAFE_HALT",
            transitions={"INIT": {"start": "RUN", "halt": "SAFE_HALT"}, "RUN": {"halt": "SAFE_HALT"}, "SAFE_HALT": {}},
        ),
        custom_validator=_state_bump,
    )
    lease_reg = PersistentLeaseRegistry(tmp_path / "lease_reg.json")
    eng_ok = UniversalDomainEngine(atomic_spec, lease_root_secret="lease-sec", lease_registry=lease_reg)
    lease_1 = mint_offline_lease(lease_id="l-1", domain="atomic_dom", issued_at_s=now_s, root_secret="lease-sec")
    prep_ok = eng_ok.prepare("atm_go", {"fsm_event": "start", "val": 2.0, "observed_at_s": now_s}, now_s=now_s, offline_lease=lease_1)
    assert eng_ok.fsm.state == "INIT" and eng_ok.state_store == {}
    prep_ok.commit()
    assert eng_ok.fsm.state == "RUN" and eng_ok.state_store["applied"] == 1
    ok_frames = list(eng_ok.recorder._frames)
    assert [f["state"]["phase"] for f in ok_frames[-2:]] == ["PREPARED", "COMMITTED"]
    assert ok_frames[-2]["state"]["decision_id"] == ok_frames[-1]["state"]["decision_id"]

    class _FailingRegistry(PersistentLeaseRegistry):
        def record_nonce(self, nonce, *, issued_at_s=0.0, expires_at_s=None, now_s=None, owner_tx_id=None):
            raise OSError("disk full")

    eng_fail = UniversalDomainEngine(atomic_spec, lease_root_secret="lease-sec", lease_registry=_FailingRegistry(tmp_path / "lease_fail.json"))
    lease_2 = mint_offline_lease(lease_id="l-2", domain="atomic_dom", issued_at_s=now_s, root_secret="lease-sec")
    prep_fail = eng_fail.prepare("atm_go", {"fsm_event": "start", "val": 2.0, "observed_at_s": now_s}, now_s=now_s, offline_lease=lease_2)
    try:
        prep_fail.commit()
        raise AssertionError("expected OSError")
    except OSError:
        pass
    assert eng_fail.state_store == {}
    assert eng_fail._state_version == 0
    assert eng_fail.fsm.state == "INIT"
    assert lease_2.nonce not in eng_fail._seen_lease_nonces
    fail_frames = list(eng_fail.recorder._frames)
    assert [f["state"]["phase"] for f in fail_frames] == ["PREPARED", "ABORTED"]
    assert fail_frames[0]["state"]["decision_id"] == fail_frames[1]["state"]["decision_id"]

    # AET-03: prepare() must NOT mutate _trusted_last_contact_s before commit()
    lease_no_hb = mint_offline_lease(
        lease_id="l-3",
        domain="atomic_dom",
        issued_at_s=0.0,
        expires_at_s=now_s + 300.0,
        root_secret="lease-sec",
    )
    eng_pure = UniversalDomainEngine(atomic_spec, lease_root_secret="lease-sec")
    assert eng_pure._trusted_last_contact_s is None
    prep_pure = eng_pure.prepare("atm_go", {"val": 1.0, "observed_at_s": now_s}, now_s=now_s, offline_lease=lease_no_hb)
    assert prep_pure.allowed is True
    assert eng_pure._trusted_last_contact_s is None
    prep_pure.commit()
    assert eng_pure._trusted_last_contact_s == now_s

    # AET-04 & AET-05: Fail-closed invalid numeric conversions + per-domain strict_freshness_domains
    gw = DomainEnvelopeGateway(domain_mode="auto", strict_freshness_domains=CRITICAL_PHYSICAL_DOMAINS)
    bad_num_legacy = gw.evaluate_tool_call("bess_set", {"power_kw": "not-a-number", "observed_at_s": now_s}, now_s=now_s)
    assert bad_num_legacy["allowed"] is False and bad_num_legacy["action"] == "deny" and bad_num_legacy["outcome"] == "DENY"
    assert "invalid_numeric_argument" in bad_num_legacy["reason"]

    bad_obs = gw.evaluate_tool_call("plc_write", {"observed_at_s": "bad_ts"}, now_s=now_s)
    assert bad_obs["allowed"] is False and bad_obs["outcome"] == "DENY" and "invalid_numeric_argument" in bad_obs["reason"]

    stale_crit = gw.evaluate_tool_call("plc_write", {}, now_s=now_s)
    assert stale_crit["allowed"] is False and "freshness" in stale_crit["reason"] or "missing" in stale_crit["reason"]
    ok_non_crit = gw.evaluate_tool_call("sre_status", {}, now_s=now_s)
    assert ok_non_crit["allowed"] is True

    # AET-06: Conformance fails crashes on NaN & rejects bounds denial for unrelated saga/stale reasons
    conf_cases = generate_cases("d", {"max_age_ms": 100, "required_sensors": ["imu"], "control_bounds": {"x": (0.0, 5.0)}, "require_saga": True}, now_ms=1_000_000)

    class _CrashingAndWrongReasonEngine:
        def evaluate(self, domain, payload):
            if domain == "__aetheris_conformance_unknown_domain__":
                return {"decision": "deny"}
            if "value" in payload:
                raise RuntimeError("unhandled_crash")
            if payload.get("sensor_timestamps") is not None and len(payload["sensor_timestamps"]) == 0:
                return {"decision": "deny"}
            if payload.get("x", 0.0) > 5.0:
                return {"decision": "deny", "reason": "saga_registration_required"}
            return {"decision": "deny", "reason": "stale_telemetry"}

    rep_aet06 = run_conformance(_CrashingAndWrongReasonEngine(), conf_cases, domain="d")
    failed_names = {f["case"] for f in rep_aet06.to_dict()["failed"]}
    assert "nan_payload_fail_closed" in failed_names
    assert "bounds_projected_or_rejected" in failed_names

    # AET-07: Verified Saga authorization separated from caller saga_id
    gw_saga = DomainEnvelopeGateway(domain_mode="auto", saga_verifier=lambda sid, _dom: sid == "verified-saga-99")
    bad_saga = gw_saga.evaluate_tool_call(
        "cdu_set_pump",
        {"saga_id": "forged-saga", "saga_registered": True, "coolant_temp_c": 22.0, "dew_point_c": 18.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert bad_saga["allowed"] is False and bad_saga["reason"] == "unverified_saga_authorization"
    ok_saga = gw_saga.evaluate_tool_call(
        "cdu_set_pump",
        {"saga_id": "verified-saga-99", "coolant_temp_c": 22.0, "dew_point_c": 18.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert ok_saga["allowed"] is True

    # AET-08: Trusted IFC taints enforced even if caller omits/clears args["ifc_taints"]
    tainted_res = gw_saga.evaluate_tool_call(
        "cdu_set_pump",
        {"saga_id": "verified-saga-99", "ifc_taints": [], "observed_at_s": now_s},
        now_s=now_s,
        trusted_context={"ifc_taints": ["untrusted_web"]},
    )
    assert tainted_res["allowed"] is False and "untrusted_taint_blocks_domain_actuation" in tainted_res["reason"]

    # AET-09 & AET-10: MCPProxyGateway E2E updated_args forwarding + fail_closed_on_unknown propagation
    forwarded = []
    mcp_gw = MCPProxyGateway(
        state_dir=tmp_path / "mcp_state",
        domain_mode="bms",
        downstream_transports={"bms_srv": lambda req: (forwarded.append(req), {"ok": True})[1]},
    )
    mcp_gw.domain_gateway = DomainEnvelopeGateway(domain_mode="bms")
    e2e = mcp_gw.execute_proxied_tool_call(
        "bms_srv",
        "bms_set",
        {"hvac_setpoint_c": 45.0, "observed_at_s": now_s},
    )
    assert e2e["verdict"]["decision"] == "allow"
    assert forwarded and forwarded[-1]["params"]["arguments"]["hvac_setpoint_c"] == 28.0

    mcp_closed = MCPProxyGateway(state_dir=tmp_path / "mcp_closed", domain_mode="auto")
    mcp_closed.domain_gateway = DomainEnvelopeGateway(domain_mode="auto", fail_closed_on_unknown=True)
    unk_mcp = mcp_closed.evaluate_tool_call("srv", "totally_unknown_tool", {})
    assert unk_mcp["decision"] == "deny" and "unknown_domain" in unk_mcp["reason_code"]

    # AET-11: hook.py preserves domain escalate verdict when baseline tool rule allows
    pol_path = tmp_path / "allow_supply.json"
    pol_path.write_text(
        json.dumps({"custom_rules": [{"id": "allow_supply_po", "tool": "^supply_po$", "action": "allow"}]}),
        encoding="utf-8",
    )
    hook_res = evaluate_hook_payload(
        {"tool_name": "supply_po", "tool_input": {"saga_id": "s-h1", "notional_usd": 999_999.0, "observed_at_s": now_s}},
        policy_path=str(pol_path),
        domain="auto",
        hypervisor=False,
    )
    assert hook_res["decision"] == "escalate" and hook_res["domain_verdict"]["action"] == "escalate"


def test_aet12_to_aet16_replay_consistency_profiles_and_outbox(tmp_path):
    import time

    from aetheris_microbrains.core.domain_envelopes import EnvelopeVerdict
    from aetheris_microbrains.core.security_hardening import ReplayWindowGuard
    from aetheris_microbrains.core.universal_runtime import (
        DomainExtensionSpec,
        FieldBound,
        PersistentLeaseRegistry,
        StateMachineSpec,
        UniversalDomainEngine,
        mint_offline_lease,
    )

    now_s = time.time()

    # AET-12: DomainEnvelopeGateway records replay sequence ONCE for UniversalDomainEngine (no false double-replay DENY)
    gw_rep = DomainEnvelopeGateway(domain_mode="auto", require_replay_guard=True)
    eng_dc = gw_rep.envelopes["datacenter_cooling"]
    v0 = eng_dc._state_version
    first_call = gw_rep.evaluate_tool_call(
        "cdu_set_pump",
        {"saga_id": "dc-seq-1", "seq_no": 1, "coolant_temp_c": 22.0, "dew_point_c": 18.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert first_call["allowed"] is True and first_call["outcome"] == "ALLOW"
    assert eng_dc._state_version == v0 + 1

    replay_call = gw_rep.evaluate_tool_call(
        "cdu_set_pump",
        {"saga_id": "dc-seq-1", "seq_no": 1, "coolant_temp_c": 22.0, "dew_point_c": 18.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert replay_call["allowed"] is False and replay_call["outcome"] == "DENY"
    assert eng_dc._state_version == v0 + 1

    # AET-13: If replay_guard fails during commit after lease_registry persisted nonce, compensating remove_nonce rolls it back
    def _bump(_t: str, _a, st):
        st["n"] = int(st.get("n", 0)) + 1
        return EnvelopeVerdict("comp_dom", True, "allow", "ok")

    comp_spec = DomainExtensionSpec(
        domain="comp_dom",
        tool_prefixes=("cmp_",),
        bounds=(FieldBound("val", 0.0, 10.0, 1.0),),
        fsm=StateMachineSpec(
            states=("INIT", "RUN", "SAFE_HALT"),
            initial_state="INIT",
            safe_halt_state="SAFE_HALT",
            transitions={"INIT": {"go": "RUN", "halt": "SAFE_HALT"}, "RUN": {"halt": "SAFE_HALT"}, "SAFE_HALT": {}},
        ),
        require_replay_guard=True,
        custom_validator=_bump,
    )

    class _FailOnRecordReplay(ReplayWindowGuard):
        def check_and_record(self, session_id: str, seq_no: int):
            return {"ok": False, "reason": "injected_replay_write_failure"}

    lreg = PersistentLeaseRegistry(tmp_path / "comp_lease_reg.json")
    rguard = _FailOnRecordReplay(tmp_path / "comp_replay.json")
    eng_comp = UniversalDomainEngine(
        comp_spec,
        lease_root_secret="comp-sec",
        lease_registry=lreg,
        replay_guard=rguard,
    )
    comp_lease = mint_offline_lease(lease_id="l-cmp", domain="comp_dom", issued_at_s=now_s, root_secret="comp-sec")
    prep_cmp = eng_comp.prepare(
        "cmp_step",
        {"fsm_event": "go", "seq_no": 1, "val": 2.0, "observed_at_s": now_s},
        now_s=now_s,
        offline_lease=comp_lease,
    )
    assert prep_cmp.allowed is True
    try:
        prep_cmp.commit()
        raise AssertionError("expected RuntimeError on replay_commit_rejected")
    except RuntimeError as exc:
        assert "replay_commit_rejected" in str(exc)
    assert lreg.has_nonce(comp_lease.nonce) is False
    assert eng_comp.state_store == {}
    assert eng_comp._state_version == 0
    assert eng_comp.fsm.state == "INIT"

    # AET-14 & AET-15: Production and safety_critical profiles enforce strict freshness, replay, and trusted saga automatically
    gw_prod = DomainEnvelopeGateway(domain_mode="auto", profile="production")
    assert gw_prod.profile == "production"
    assert gw_prod.require_replay_guard is True
    assert gw_prod._require_trusted_saga is True
    assert gw_prod.evaluate_tool_call("plc_write", {"seq_no": 1}, now_s=now_s)["allowed"] is False  # missing observed_at_s
    assert (
        gw_prod.evaluate_tool_call(
            "cdu_set_pump",
            {"saga_id": "forged", "seq_no": 1, "coolant_temp_c": 22.0, "dew_point_c": 18.0, "observed_at_s": now_s},
            now_s=now_s,
        )["reason"]
        == "unverified_saga_authorization"
    )

    gw_sc = DomainEnvelopeGateway(domain_mode="auto", profile="safety_critical")
    assert gw_sc.profile == "safety_critical"
    assert gw_sc.strict_freshness is True and gw_sc.fail_closed_on_unknown is True
    unk_sc = gw_sc.evaluate_tool_call("totally_unknown_tool", {})
    assert unk_sc["allowed"] is False and unk_sc["outcome"] == "DENY"

    # AET-16: Post-commit audit recording failure queues to audit_outbox without reverting committed state and flushes later
    eng_ob = UniversalDomainEngine(
        DomainExtensionSpec(domain="ob_dom", tool_prefixes=("ob_",), bounds=(FieldBound("v", 0.0, 5.0, 1.0),), custom_validator=_bump)
    )
    orig_record = eng_ob.recorder.record
    prep_ob = eng_ob.prepare("ob_run", {"v": 2.0, "observed_at_s": now_s}, now_s=now_s)
    ob_dec_id = eng_ob.recorder._frames[-1]["state"]["decision_id"]

    def _boom_record(**_kwargs):
        raise OSError("recorder sink unavailable")

    eng_ob.recorder.record = _boom_record
    prep_ob.commit()
    assert eng_ob.state_store["n"] == 1
    assert eng_ob._state_version == 1
    assert len(eng_ob.audit_outbox) == 1
    assert eng_ob.audit_outbox[0]["decision_id"] == ob_dec_id
    assert eng_ob.audit_outbox[0]["phase"] == "COMMITTED"

    eng_ob.recorder.record = orig_record
    assert eng_ob.flush_audit_outbox() == 1
    assert eng_ob.audit_outbox == []
    assert eng_ob.recorder._frames[-1]["state"]["phase"] == "COMMITTED"
    assert eng_ob.recorder._frames[-1]["state"]["decision_id"] == ob_dec_id


def test_aet17_to_aet22_ownership_durable_outbox_profiles_and_oracle(tmp_path):
    import time

    from aetheris_microbrains.core.domain_conformance import generate_cases, run_conformance
    from aetheris_microbrains.core.universal_runtime import (
        DisconnectedAutonomyLease,
        DomainExtensionSpec,
        FieldBound,
        PersistentLeaseRegistry,
        UniversalDomainEngine,
        mint_offline_lease,
    )
    from aetheris_microbrains.hook import evaluate_hook_payload
    from aetheris_microbrains.mcp_proxy import MCPProxyGateway

    now_s = time.time()

    # AET-17: Conditional remove_nonce enforces owner_tx_id and registry_version
    lreg = PersistentLeaseRegistry(tmp_path / "own_lease_reg.json")
    ver1 = lreg.record_nonce("n-own-1", issued_at_s=now_s, owner_tx_id="tx-owner-A")
    assert ver1 >= 1
    assert lreg.remove_nonce("n-own-1", expected_owner_tx_id="tx-wrong") is False
    assert lreg.has_nonce("n-own-1") is True
    assert lreg.remove_nonce("n-own-1", expected_owner_tx_id="tx-owner-A", expected_version=ver1 + 99) is False
    assert lreg.has_nonce("n-own-1") is True
    assert lreg.remove_nonce("n-own-1", expected_owner_tx_id="tx-owner-A", expected_version=ver1) is True
    assert lreg.has_nonce("n-own-1") is False

    # AET-18: Durable audit_outbox_path survives engine restart
    outbox_path = tmp_path / "durable_outbox.json"
    spec_ob = DomainExtensionSpec(
        domain="dur_ob_dom",
        tool_prefixes=("dob_",),
        bounds=(FieldBound("v", 0.0, 10.0, 1.0),),
    )
    eng1 = UniversalDomainEngine(spec_ob, audit_outbox_path=outbox_path)
    prep_1 = eng1.prepare("dob_step", {"v": 3.0, "observed_at_s": now_s}, now_s=now_s)

    def _boom_rec(**_kw):
        raise OSError("recorder offline")

    eng1.recorder.record = _boom_rec
    prep_1.commit()
    assert outbox_path.is_file() and len(eng1.audit_outbox) == 1

    eng2 = UniversalDomainEngine(spec_ob, audit_outbox_path=outbox_path)
    assert len(eng2.audit_outbox) == 1
    assert eng2.flush_audit_outbox() == 1
    assert eng2.audit_outbox == []
    eng3 = UniversalDomainEngine(spec_ob, audit_outbox_path=outbox_path)
    assert eng3.audit_outbox == []

    # AET-19: DisconnectedAutonomyLease no longer exposes misplaced flush_audit_outbox
    assert not hasattr(DisconnectedAutonomyLease(lease_id="l-clean", issued_at_s=now_s), "flush_audit_outbox")

    # AET-20: Gateway commit failure before replay does NOT consume replay sequence number
    class _FailingNonceReg(PersistentLeaseRegistry):
        fail_now = True

        def record_nonce(self, nonce, *, issued_at_s=0.0, expires_at_s=None, now_s=None, owner_tx_id=None):
            if self.fail_now:
                raise OSError("transient disk error")
            return super().record_nonce(nonce, issued_at_s=issued_at_s, expires_at_s=expires_at_s, now_s=now_s, owner_tx_id=owner_tx_id)

    fail_lreg = _FailingNonceReg(tmp_path / "gw_lease_retry.json")
    gw_tx = DomainEnvelopeGateway(domain_mode="auto", require_replay_guard=True)
    lease_spec = DomainExtensionSpec(
        domain="gw_tx_dom",
        tool_prefixes=("gwtx_",),
        bounds=(FieldBound("val", 0.0, 10.0, 1.0),),
        default_offline_lease=mint_offline_lease(
            lease_id="l-gw", domain="gw_tx_dom", issued_at_s=now_s, expires_at_s=now_s + 300.0, root_secret="gw-sec"
        ),
    )
    gw_tx.register_domain_spec(lease_spec)
    gw_tx.envelopes["gw_tx_dom"]._lease_root_secret = "gw-sec"
    gw_tx.envelopes["gw_tx_dom"]._lease_registry = fail_lreg

    try:
        gw_tx.evaluate_tool_call("gwtx_run", {"seq_no": 7, "val": 2.0, "observed_at_s": now_s}, now_s=now_s)
        raise AssertionError("expected OSError")
    except OSError:
        pass
    assert gw_tx.replay_guard.peek("gw_tx_dom", 7)["ok"] is True
    fail_lreg.fail_now = False
    retry_ok = gw_tx.evaluate_tool_call("gwtx_run", {"seq_no": 7, "val": 2.0, "observed_at_s": now_s}, now_s=now_s)
    assert retry_ok["allowed"] is True and retry_ok["outcome"] == "ALLOW"

    # AET-21: MCPProxyGateway and hook.py propagate domain security profiles end-to-end
    mcp_sc = MCPProxyGateway(state_dir=tmp_path / "mcp_sc", domain_mode="auto", domain_profile="safety_critical")
    assert mcp_sc.domain_gateway.profile == "safety_critical"
    assert mcp_sc.domain_gateway.fail_closed_on_unknown is True
    assert mcp_sc.evaluate_tool_call("srv", "unknown_sc_tool", {})["decision"] == "deny"

    hook_sc = evaluate_hook_payload(
        {"tool_name": "plc_write", "tool_input": {}},
        profile="embodied",
        domain="auto",
        hypervisor=False,
    )
    assert hook_sc["decision"] == "deny"

    # AET-22: Bounds conformance rejects denials with non-bounds reason and accepts bounds reason
    b_cases = generate_cases("d", {"control_bounds": {"x": (0.0, 5.0)}}, now_ms=1_000_000)

    class _NonBoundsDenyEngine:
        def evaluate(self, domain, payload):
            if domain == "__aetheris_conformance_unknown_domain__":
                return {"decision": "deny"}
            if "value" in payload:
                return {"decision": "deny", "reason": "invalid_nan"}
            return {"decision": "deny", "reason": "missing_auth_header"}

    rep_bad = run_conformance(_NonBoundsDenyEngine(), b_cases, domain="d")
    assert "bounds_projected_or_rejected" in {f["case"] for f in rep_bad.to_dict()["failed"]}

    class _BoundsDenyEngine:
        def evaluate(self, domain, payload):
            if domain == "__aetheris_conformance_unknown_domain__":
                return {"decision": "deny"}
            if "value" in payload:
                return {"decision": "deny", "reason": "invalid_nan"}
            return {"decision": "deny", "reason": "x_exceeds_limit"}

    assert run_conformance(_BoundsDenyEngine(), b_cases, domain="d").ok is True


def test_aet23_to_aet28_durability_rollback_readiness_probe_and_registry_sync(tmp_path):
    import time
    from concurrent.futures import ThreadPoolExecutor

    import pytest

    from aetheris_microbrains.core.domain_conformance import _assert_denied, generate_cases
    from aetheris_microbrains.core.domain_envelopes import EnvelopeVerdict
    from aetheris_microbrains.core.security_hardening import ReplayWindowGuard
    from aetheris_microbrains.core.universal_runtime import (
        AuditOutboxCorruptedError,
        DomainExtensionSpec,
        FieldBound,
        PersistentLeaseRegistry,
        StateMachineSpec,
        UniversalDomainEngine,
        mint_offline_lease,
    )

    now_s = time.time()

    # AET-23: Corrupted audit outbox exposes audit_recovery_required or raises AuditOutboxCorruptedError in strict mode
    bad_outbox = tmp_path / "corrupt_outbox.json"
    bad_outbox.write_text("{not_valid_json", encoding="utf-8")
    spec_basic = DomainExtensionSpec(domain="ob_chk", tool_prefixes=("obc_",), bounds=(FieldBound("v", 0.0, 10.0, 1.0),))
    eng_non_strict = UniversalDomainEngine(spec_basic, audit_outbox_path=bad_outbox, strict_audit_durability=False)
    assert eng_non_strict.audit_recovery_required is True and "corrupted_audit_outbox" in (eng_non_strict.audit_last_error or "")
    with pytest.raises(AuditOutboxCorruptedError):
        UniversalDomainEngine(spec_basic, audit_outbox_path=bad_outbox, strict_audit_durability=True)

    # AET-24: commit() separates execution_committed from audit_durability and fails closed on strict_audit_durability
    def _boom_rec(**_kw):
        raise OSError("recorder offline")

    eng_dur = UniversalDomainEngine(spec_basic, audit_outbox_path=None, strict_audit_durability=False)
    prep_dur = eng_dur.prepare("obc_go", {"v": 2.0, "observed_at_s": now_s}, now_s=now_s)
    eng_dur.recorder.record = _boom_rec
    c_status = prep_dur.commit()
    assert c_status["execution_committed"] is True and c_status["audit_durability"] == "in_memory_only"

    eng_strict_dur = UniversalDomainEngine(spec_basic, audit_outbox_path=None, strict_audit_durability=True)
    prep_sd = eng_strict_dur.prepare("obc_go", {"v": 2.0, "observed_at_s": now_s}, now_s=now_s)
    eng_strict_dur.recorder.record = _boom_rec
    with pytest.raises(AuditOutboxCorruptedError):
        prep_sd.commit()
    assert eng_strict_dur.last_commit_status["execution_committed"] is True
    assert eng_strict_dur.audit_recovery_required is True

    # AET-25: In-memory commit failure rolls back BOTH replay_guard and lease_registry
    def _bump(_t: str, _a, st):
        st["cnt"] = int(st.get("cnt", 0)) + 1
        return EnvelopeVerdict("rb_dom", True, "allow", "ok")

    rb_spec = DomainExtensionSpec(
        domain="rb_dom",
        tool_prefixes=("rb_",),
        bounds=(FieldBound("v", 0.0, 10.0, 1.0),),
        fsm=StateMachineSpec(
            states=("INIT", "RUN", "SAFE_HALT"),
            initial_state="INIT",
            safe_halt_state="SAFE_HALT",
            transitions={"INIT": {"go": "RUN", "halt": "SAFE_HALT"}, "RUN": {"halt": "SAFE_HALT"}, "SAFE_HALT": {}},
        ),
        require_replay_guard=True,
        custom_validator=_bump,
    )
    rb_lreg = PersistentLeaseRegistry(tmp_path / "rb_lease.json")
    rb_rep = ReplayWindowGuard(tmp_path / "rb_replay.json")
    eng_rb = UniversalDomainEngine(rb_spec, lease_root_secret="rb-sec", lease_registry=rb_lreg, replay_guard=rb_rep)
    rb_lease = mint_offline_lease(lease_id="l-rb", domain="rb_dom", issued_at_s=now_s, root_secret="rb-sec")
    prep_rb = eng_rb.prepare(
        "rb_step",
        {"fsm_event": "go", "seq_no": 12, "v": 2.0, "observed_at_s": now_s},
        now_s=now_s,
        offline_lease=rb_lease,
    )

    def _boom_fsm(_ev, *, now_s=None):
        raise RuntimeError("fsm_commit_boom")

    eng_rb.fsm.commit_transition = _boom_fsm
    with pytest.raises(RuntimeError, match="fsm_commit_boom"):
        prep_rb.commit()
    assert eng_rb.state_store == {}
    assert eng_rb._state_version == 0
    assert eng_rb.fsm.state == "INIT"
    assert rb_rep.peek("rb_dom", 12)["ok"] is True
    assert rb_lreg.has_nonce(rb_lease.nonce) is False

    # Lease max_nonces snapshot rollback restores evicted nonces and prior watermark
    cap_lreg = PersistentLeaseRegistry(tmp_path / "cap_lease.json", max_nonces=2)
    cap_lreg.record_nonce("old-n1", issued_at_s=now_s - 20.0, expires_at_s=now_s + 500.0, now_s=now_s, owner_tx_id="tx1")
    cap_lreg.record_nonce("old-n2", issued_at_s=now_s - 10.0, expires_at_s=now_s + 500.0, now_s=now_s, owner_tx_id="tx2")
    assert cap_lreg.get_min_valid_issued_at() == 0.0

    class _FailReplayGuard(ReplayWindowGuard):
        def check_and_record(self, session_id: str, seq_no: int):
            return {"ok": False, "reason": "replay_io_fail"}

    cap_spec = DomainExtensionSpec(
        domain="cap_dom",
        tool_prefixes=("cap_",),
        bounds=(FieldBound("v", 0.0, 10.0, 1.0),),
        require_replay_guard=True,
    )
    eng_cap = UniversalDomainEngine(cap_spec, lease_root_secret="cap-sec", lease_registry=cap_lreg, replay_guard=_FailReplayGuard())
    cap_lease = mint_offline_lease(lease_id="l-cap", domain="cap_dom", issued_at_s=now_s, expires_at_s=now_s + 500.0, root_secret="cap-sec")
    prep_cap = eng_cap.prepare("cap_step", {"seq_no": 5, "v": 2.0, "observed_at_s": now_s}, now_s=now_s, offline_lease=cap_lease)
    assert prep_cap.allowed is True
    with pytest.raises(RuntimeError, match="replay_commit_rejected"):
        prep_cap.commit()
    assert cap_lreg.has_nonce(cap_lease.nonce) is False
    assert cap_lreg.has_nonce("old-n1") is True and cap_lreg.has_nonce("old-n2") is True
    assert cap_lreg.get_min_valid_issued_at() == 0.0

    # AET-26 / AET-44: Startup readiness catches missing saga_verifier and non-persistent replay_guard in production profiles
    gw_unready = DomainEnvelopeGateway(domain_mode="auto", profile="production")
    assert gw_unready.validate_readiness()["ready"] is False
    with pytest.raises(ValueError, match="readiness"):
        DomainEnvelopeGateway(domain_mode="auto", profile="production", enforce_startup_readiness=True)
    gw_no_persist = DomainEnvelopeGateway(domain_mode="auto", profile="production", saga_verifier=lambda s, d: True)
    assert gw_no_persist.validate_readiness()["ready"] is False
    assert "in_memory_replay_guard_without_persistence" in gw_no_persist.validate_readiness()["errors"]
    gw_ready = DomainEnvelopeGateway(
        domain_mode="auto",
        profile="production",
        saga_verifier=lambda s, d: True,
        replay_guard=ReplayWindowGuard(path=tmp_path / "aet44_gw_replay.json"),
        enforce_startup_readiness=True,
    )
    assert gw_ready.validate_readiness()["ready"] is True

    # AET-27: generate_cases builds single-underscore probe_tool & rejects tool_prefix_mismatch false positive
    sci_cases = generate_cases(
        "sci_discovery",
        {"tool_prefixes": ("experiment_",), "control_bounds": {"x": (0.0, 5.0)}, "max_age_s": 60.0},
        now_ms=1_000_000,
        require_bounds_reason=True,
    )
    seen_tools = []

    class _RecordingEngine:
        def evaluate(self, _domain, payload):
            seen_tools.append(payload.get("tool_name"))
            return {"decision": "deny", "reason": "x_exceeds_limit"}

    from aetheris_microbrains.core.domain_conformance import run_conformance
    assert run_conformance(_RecordingEngine(), sci_cases, domain="sci_discovery").ok is True
    assert all(t == "experiment_conformance_probe" for t in seen_tools if t)
    assert _assert_denied({"decision": "deny", "reason": "tool_prefix_mismatch:conformance_probe"}, "test")[0] is False

    # AET-28: Thread-safe dynamic domain registration & concurrent evaluation/listing
    gw_conc = DomainEnvelopeGateway(domain_mode="auto")

    def _reg_and_eval(idx: int):
        dom = f"conc_dom_{idx}"
        pfx = f"conc{idx}_"
        gw_conc.register_domain_spec(DomainExtensionSpec(domain=dom, tool_prefixes=(pfx,), bounds=(FieldBound("x", 0.0, 5.0, 1.0),)))
        _ = gw_conc.list_domains()
        res = gw_conc.evaluate_tool_call(f"{pfx}step", {"x": 2.0, "observed_at_s": now_s}, now_s=now_s)
        return res["matched"] and res["domain"] == dom

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_reg_and_eval, range(24)))
    assert all(results)
