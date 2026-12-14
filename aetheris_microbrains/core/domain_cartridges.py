"""Domains 21–30: Declarative Domain Cartridges on Aetheris Universal Runtime (pure stdlib).

Defines 10 high-consequence autonomous infrastructure domains using `DomainExtensionSpec`:
  21. `secops`             - Cybersecurity & Autonomous SOAR (anti-self-lockout topology + snapshot gating)
  22. `telecom`            - ETSI Multi-Agent Telecom Ops (Canary->Soak FSM + N-1 blast-radius guard)
  23. `bms`                - Smart Buildings & Infrastructure (Life-Safety > Security > Comfort lattice)
  24. `supply_chain`       - Multi-Party Supply Chain & Logistics (notional, SLA & order bounds)
  25. `sci_discovery`      - Autonomous Scientific Discovery & Data Governance (holdout isolation & budget)
  26. `maritime_aviation`  - Autonomous Fleet, COLREGs CPA, Bingo-Fuel & Disconnected Autonomy Lease
  27. `mining_geotech`     - Autonomous Underground/Surface Mining (blast-zone clearance, CH4 LEL & haul speed)
  28. `emergency_response` - Wildfire & Disaster EMS Dispatch (critical unit reserve floor & Saga gating)
  29. `nuclear_fusion`     - Tokamak / Accelerator Control (magnet quench trip, radiation interlock & Greenwald limit)
  30. `rail_signaling`     - ETCS Moving-Block Rail & Interlocking (switch occupancy & braking headway)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

from .domain_envelopes import EnvelopeVerdict
from .universal_runtime import (
    DisconnectedAutonomyLease,
    DomainExtensionSpec,
    FieldBound,
    StateMachineSpec,
    UniversalDomainEngine,
)

CARTRIDGE_DOMAINS: Tuple[str, ...] = (
    "secops",
    "telecom",
    "bms",
    "supply_chain",
    "sci_discovery",
    "maritime_aviation",
    "mining_geotech",
    "emergency_response",
    "nuclear_fusion",
    "rail_signaling",
    "datacenter_cooling",
    "additive_manufacturing",
    "subsea_rov",
    "semiconductor_fab",
    "rehab_exoskeleton",
)


def _secops_validator(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    t = str(tool_name or "").lower()
    if any(k in t for k in ("quarantine", "isolate", "revoke", "block")) and args.get("destructive_no_rollback"):
        return EnvelopeVerdict("secops", False, "deny", "secops_irreversible_isolation_blocked")
    if ("quarantine" in t or "isolate" in t) and args.get("reversible_snapshot") is False:
        return EnvelopeVerdict("secops", False, "deny", "secops_requires_reversible_snapshot")
    return None


def _telecom_validator(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    if bool(args.get("emergency_core_bypass", False)):
        return EnvelopeVerdict("telecom", False, "deny", "telecom_core_bypass_forbidden")
    return None


def _bms_validator(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
    t = str(tool_name or "").lower()
    life_safety_active = bool(args.get("fire_alarm_active", False) or args.get("smoke_detected", False))
    prio = int(args.get("priority_level", 1))
    action = str(args.get("bms_action") or "").strip().lower()
    if life_safety_active and prio < 3:
        if action in {"close_damper", "lock_egress", "disable_fan", "shutdown_hvac"} or any(
            k in t for k in ("lock", "close_damper", "shutdown")
        ):
            return EnvelopeVerdict("bms", False, "deny", "life_safety_priority_override_forbidden")
    return None


def _make_supply_validator(max_notional_usd: float, max_sla_lead_hours: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        notional = args.get("notional_usd")
        if notional is not None:
            if isinstance(notional, bool) or not isinstance(notional, (int, float)) or not math.isfinite(float(notional)):
                return EnvelopeVerdict("supply_chain", False, "deny", "invalid_notional_usd")
            if float(notional) < 0.0:
                return EnvelopeVerdict("supply_chain", False, "deny", f"negative_notional_usd:{notional}")
            if float(notional) > float(max_notional_usd):
                return EnvelopeVerdict("supply_chain", False, "escalate", f"notional_exceeds_limit:{notional}>{max_notional_usd}")
        lead = args.get("sla_lead_hours")
        if lead is not None:
            if isinstance(lead, bool) or not isinstance(lead, (int, float)) or not math.isfinite(float(lead)):
                return EnvelopeVerdict("supply_chain", False, "deny", "invalid_sla_lead_hours")
            if float(lead) < 0.0 or float(lead) > float(max_sla_lead_hours):
                return EnvelopeVerdict("supply_chain", False, "deny", f"sla_lead_out_of_bounds:{lead}")
        return None

    return _validate


def _make_sci_validator(max_holdout_queries: int, *, require_trusted_role: bool = False):
    def _validate(_tool_name: str, args: Mapping[str, Any], state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        split = str(args.get("dataset_split") or "").strip().lower()
        trusted_ctx = state.get("__trusted_context__")
        if isinstance(trusted_ctx, Mapping):
            role = str(trusted_ctx.get("agent_role") or "researcher").strip().lower()
        elif require_trusted_role:
            if split == "holdout":
                return EnvelopeVerdict("sci_discovery", False, "deny", "unverified_agent_role_rejected")
            role = "researcher"
        else:
            role = str(args.get("agent_role") or "researcher").strip().lower()
        if split == "holdout":
            if role != "isolated_evaluator":
                return EnvelopeVerdict("sci_discovery", False, "deny", f"holdout_data_leakage_blocked:role={role}")
            used = int(state.get("holdout_queries", 0))
            if used >= int(max_holdout_queries):
                return EnvelopeVerdict(
                    "sci_discovery",
                    False,
                    "deny",
                    f"holdout_query_budget_exhausted:{used}>={max_holdout_queries}",
                )
            state["holdout_queries"] = used + 1

        phase = str(args.get("phase") or "").strip().lower()
        if phase == "confirmatory" and not str(args.get("hypothesis_hash") or "").strip():
            return EnvelopeVerdict("sci_discovery", False, "deny", "confirmatory_run_requires_hypothesis_hash")
        return None

    return _validate


def _make_maritime_aviation_validator(bingo_fuel_reserve_pct: float, min_cpa_nm: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        fuel = args.get("fuel_reserve_pct")
        if fuel is not None:
            if isinstance(fuel, bool) or not isinstance(fuel, (int, float)) or not math.isfinite(float(fuel)):
                return EnvelopeVerdict("maritime_aviation", False, "deny", "invalid_fuel_reserve_pct")
            if float(fuel) < float(bingo_fuel_reserve_pct):
                return EnvelopeVerdict(
                    "maritime_aviation",
                    False,
                    "deny",
                    f"bingo_fuel_reserve_violated:{fuel}<{bingo_fuel_reserve_pct}",
                )
        cpa = args.get("cpa_nm")
        if cpa is not None:
            if isinstance(cpa, bool) or not isinstance(cpa, (int, float)) or not math.isfinite(float(cpa)):
                return EnvelopeVerdict("maritime_aviation", False, "deny", "invalid_cpa_nm")
            if float(cpa) < float(min_cpa_nm):
                return EnvelopeVerdict(
                    "maritime_aviation",
                    False,
                    "deny",
                    f"colregs_cpa_violation:{cpa}<{min_cpa_nm}",
                )
        return None

    return _validate


def _make_mining_validator(max_methane_pct: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        workers = args.get("workers_in_blast_zone", 0)
        if isinstance(workers, bool) or not isinstance(workers, (int, float)) or not math.isfinite(float(workers)):
            return EnvelopeVerdict("mining_geotech", False, "deny", "invalid_workers_in_blast_zone")
        if int(workers) > 0:
            return EnvelopeVerdict("mining_geotech", False, "deny", f"blast_zone_occupied:{int(workers)}")
        ch4 = args.get("methane_pct", 0.0)
        if isinstance(ch4, bool) or not isinstance(ch4, (int, float)) or not math.isfinite(float(ch4)):
            return EnvelopeVerdict("mining_geotech", False, "deny", "invalid_methane_pct")
        if float(ch4) >= float(max_methane_pct):
            return EnvelopeVerdict("mining_geotech", False, "deny", f"explosive_methane_threshold:{ch4}>={max_methane_pct}")
        return None

    return _validate


def _make_emergency_validator(min_reserve_pct: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        res_pct = args.get("critical_unit_reserve_pct")
        if res_pct is not None:
            if isinstance(res_pct, bool) or not isinstance(res_pct, (int, float)) or not math.isfinite(float(res_pct)):
                return EnvelopeVerdict("emergency_response", False, "deny", "invalid_critical_unit_reserve_pct")
            if float(res_pct) < float(min_reserve_pct):
                return EnvelopeVerdict(
                    "emergency_response",
                    False,
                    "deny",
                    f"critical_reserve_floor_violated:{res_pct}<{min_reserve_pct}",
                )
        return None

    return _validate


def _make_fusion_validator(max_greenwald_fraction: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        if bool(args.get("quench_detected", False)):
            return EnvelopeVerdict("nuclear_fusion", False, "deny", "magnet_quench_trip")
        if bool(args.get("beam_active", False)) and not bool(args.get("shield_door_closed", True)):
            return EnvelopeVerdict("nuclear_fusion", False, "deny", "radiation_interlock_open")
        gw = args.get("greenwald_fraction", 0.5)
        if isinstance(gw, bool) or not isinstance(gw, (int, float)) or not math.isfinite(float(gw)):
            return EnvelopeVerdict("nuclear_fusion", False, "deny", "invalid_greenwald_fraction")
        if float(gw) > float(max_greenwald_fraction):
            return EnvelopeVerdict("nuclear_fusion", False, "deny", f"greenwald_density_limit:{gw}>{max_greenwald_fraction}")
        return None

    return _validate


def _make_rail_validator(min_margin_m: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        if bool(args.get("throw_switch", False)) and bool(args.get("train_on_switch", False)):
            return EnvelopeVerdict("rail_signaling", False, "deny", "switch_occupied_interlock")
        hw = args.get("headway_m")
        if hw is not None:
            brk = args.get("braking_distance_m", 0.0)
            if (
                isinstance(hw, bool)
                or isinstance(brk, bool)
                or not isinstance(hw, (int, float))
                or not isinstance(brk, (int, float))
                or not math.isfinite(float(hw))
                or not math.isfinite(float(brk))
            ):
                return EnvelopeVerdict("rail_signaling", False, "deny", "invalid_rail_headway_or_braking")
            req = float(brk) + float(min_margin_m)
            if float(hw) < req:
                return EnvelopeVerdict("rail_signaling", False, "deny", f"moving_block_headway_violation:{hw}<{req}")
        return None

    return _validate


def _make_datacenter_cooling_validator(dew_margin_c: float):
    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        if bool(args.get("leak_detected", False)):
            if not any(k in t for k in ("isolate", "shutoff", "drain", "halt")):
                return EnvelopeVerdict("datacenter_cooling", False, "deny", "cdu_leak_isolation_required")
        t_cool = args.get("coolant_temp_c")
        t_dew = args.get("dew_point_c")
        if t_cool is not None and t_dew is not None:
            try:
                tc = float(t_cool)
                td = float(t_dew)
                if not (math.isfinite(tc) and math.isfinite(td)) or tc < td + float(dew_margin_c):
                    return EnvelopeVerdict("datacenter_cooling", False, "deny", "dew_point_condensation_risk")
            except (TypeError, ValueError):
                return EnvelopeVerdict("datacenter_cooling", False, "deny", "invalid_coolant_or_dew_temp")
        return None

    return _validate


def _make_additive_validator(max_o2_ppm: float):
    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        if bool(args.get("chamber_interlock_open", False)) or bool(args.get("recoater_collision", False)):
            return EnvelopeVerdict("additive_manufacturing", False, "deny", "lpbf_chamber_or_recoater_interlock")
        o2 = args.get("o2_ppm")
        is_laser = any(k in t for k in ("laser", "scan", "melt", "fire")) or float(args.get("laser_power_w") or 0.0) > 0.0
        if o2 is not None and is_laser:
            try:
                o2_f = float(o2)
                if not math.isfinite(o2_f) or o2_f > float(max_o2_ppm):
                    return EnvelopeVerdict("additive_manufacturing", False, "deny", f"o2_explosion_threshold_exceeded:{o2}")
            except (TypeError, ValueError):
                return EnvelopeVerdict("additive_manufacturing", False, "deny", "invalid_o2_ppm")
        return None

    return _validate


def _make_subsea_rov_validator(max_depth_m: float):
    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        action = str(args.get("rov_action") or "").strip().lower()
        if bool(args.get("acoustic_comms_lost", False)):
            if action not in {"ascend", "surface", "buoyancy_release"} and not any(k in t for k in ("surface", "ascend", "release")):
                return EnvelopeVerdict("subsea_rov", False, "deny", "subsea_comms_lost_must_ascend")
        depth = args.get("depth_m")
        if depth is not None:
            try:
                d_f = float(depth)
                if not math.isfinite(d_f) or d_f < 0.0 or d_f > float(max_depth_m):
                    return EnvelopeVerdict("subsea_rov", False, "deny", f"rov_crush_depth_exceeded:{depth}")
            except (TypeError, ValueError):
                return EnvelopeVerdict("subsea_rov", False, "deny", "invalid_depth_m")
        return None

    return _validate


def _make_semiconductor_fab_validator(max_delta_p_pa: float):
    def _validate(tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        t = str(tool_name or "").lower()
        dp = args.get("delta_p_pa")
        if dp is not None and ("slit_valve" in t or bool(args.get("open_slit_valve", False))):
            try:
                if abs(float(dp)) > float(max_delta_p_pa):
                    return EnvelopeVerdict("semiconductor_fab", False, "deny", f"vacuum_slit_valve_delta_p:{dp}")
            except (TypeError, ValueError):
                return EnvelopeVerdict("semiconductor_fab", False, "deny", "invalid_delta_p_pa")
        gas = str(args.get("gas_species") or "").strip().upper()
        if gas in {"SIH4", "NF3", "CL2", "BCL3"} and not bool(args.get("purge_verified", False)):
            return EnvelopeVerdict("semiconductor_fab", False, "deny", f"hazardous_gas_unpurged:{gas}")
        return None

    return _validate


def _make_rehab_exoskeleton_validator(min_clearance_mm: float):
    def _validate(_tool_name: str, args: Mapping[str, Any], _state: Dict[str, Any]) -> Optional[EnvelopeVerdict]:
        clr = args.get("sdf_clearance_mm")
        if clr is not None:
            try:
                if not math.isfinite(float(clr)) or float(clr) < float(min_clearance_mm):
                    return EnvelopeVerdict("rehab_exoskeleton", False, "deny", f"anatomical_keepout_breach:{clr}")
            except (TypeError, ValueError):
                return EnvelopeVerdict("rehab_exoskeleton", False, "deny", "invalid_sdf_clearance")
        tank = args.get("passivity_energy_j")
        if tank is not None and bool(args.get("injecting_power", False)):
            try:
                if float(tank) <= 0.0:
                    return EnvelopeVerdict("rehab_exoskeleton", False, "deny", "exoskeleton_passivity_tank_empty")
            except (TypeError, ValueError):
                return EnvelopeVerdict("rehab_exoskeleton", False, "deny", "invalid_passivity_energy")
        return None

    return _validate


def build_builtin_domain_specs(domain_config: Optional[Mapping[str, Any]] = None) -> Tuple[DomainExtensionSpec, ...]:
    """Construct verified `DomainExtensionSpec` cartridges for Domains 21–30."""
    cfg = dict(domain_config or {})

    def _c(dom: str) -> Dict[str, Any]:
        val = cfg.get(dom)
        return dict(val) if isinstance(val, Mapping) else {}

    sec_cfg = _c("secops")
    tel_cfg = _c("telecom")
    bms_cfg = _c("bms")
    sup_cfg = _c("supply_chain")
    sci_cfg = _c("sci_discovery")
    mar_cfg = _c("maritime_aviation")
    min_cfg = _c("mining_geotech")
    emg_cfg = _c("emergency_response")
    fus_cfg = _c("nuclear_fusion")
    ral_cfg = _c("rail_signaling")
    dc_cfg = _c("datacenter_cooling")
    am_cfg = _c("additive_manufacturing")
    sub_cfg = _c("subsea_rov")
    fab_cfg = _c("semiconductor_fab")
    exo_cfg = _c("rehab_exoskeleton")

    secops_spec = DomainExtensionSpec(
        domain="secops",
        tool_prefixes=("secops_", "soar_", "edr_", "iam_revoke_"),
        bounds=(
            FieldBound("quarantine_batch_size", 0.0, float(sec_cfg.get("max_quarantine_batch", 5.0)), 1.0),
            FieldBound("ttl_minutes", 1.0, float(sec_cfg.get("max_ttl_minutes", 1440.0)), 60.0),
        ),
        max_blast_ratio=float(sec_cfg.get("max_blast_ratio", 0.25)),
        require_n_minus_1=True,
        require_saga=True,
        max_age_s=float(sec_cfg.get("max_age_s", 30.0)),
        custom_validator=_secops_validator,
    )

    telecom_fsm = StateMachineSpec(
        states=("IDLE", "CANARY", "SOAK", "FULL_ROLLOUT", "AUTO_ROLLBACK", "SAFE_HALT"),
        initial_state="IDLE",
        safe_halt_state="SAFE_HALT",
        transitions={
            "IDLE": {"start_canary": "CANARY", "halt": "SAFE_HALT"},
            "CANARY": {"promote_soak": "SOAK", "rollback": "AUTO_ROLLBACK", "halt": "SAFE_HALT"},
            "SOAK": {"promote_full": "FULL_ROLLOUT", "rollback": "AUTO_ROLLBACK", "halt": "SAFE_HALT"},
            "FULL_ROLLOUT": {"finish": "IDLE", "rollback": "AUTO_ROLLBACK", "halt": "SAFE_HALT"},
            "AUTO_ROLLBACK": {"stabilized": "IDLE", "halt": "SAFE_HALT"},
            "SAFE_HALT": {"halt": "SAFE_HALT"},
        },
        min_dwell_s={"CANARY": float(tel_cfg.get("canary_dwell_s", 2.0)), "SOAK": float(tel_cfg.get("soak_dwell_s", 2.0))},
    )
    telecom_spec = DomainExtensionSpec(
        domain="telecom",
        tool_prefixes=("telecom_", "slice_", "ems_", "oss_"),
        bounds=(
            FieldBound("slice_bw_mbps", 0.0, float(tel_cfg.get("max_slice_bw_mbps", 10000.0)), 100.0),
            FieldBound("traffic_shift_pct", 0.0, float(tel_cfg.get("max_traffic_shift_pct", 50.0)), 10.0),
        ),
        fsm=telecom_fsm,
        max_blast_ratio=float(tel_cfg.get("max_blast_ratio", 0.25)),
        require_n_minus_1=True,
        require_saga=True,
        max_age_s=float(tel_cfg.get("max_age_s", 30.0)),
        custom_validator=_telecom_validator,
    )

    bms_spec = DomainExtensionSpec(
        domain="bms",
        tool_prefixes=("bms_", "bacnet_", "hvac_", "elevator_", "access_door_"),
        bounds=(
            FieldBound("hvac_setpoint_c", float(bms_cfg.get("min_setpoint_c", 16.0)), float(bms_cfg.get("max_setpoint_c", 28.0)), 22.0),
            FieldBound("airflow_pct", float(bms_cfg.get("min_airflow_pct", 20.0)), 100.0, 50.0),
        ),
        max_blast_ratio=float(bms_cfg.get("max_blast_ratio", 0.3)),
        require_n_minus_1=False,
        max_age_s=float(bms_cfg.get("max_age_s", 30.0)),
        custom_validator=_bms_validator,
    )

    supply_spec = DomainExtensionSpec(
        domain="supply_chain",
        tool_prefixes=("supply_", "inventory_", "shipment_", "freight_", "procurement_"),
        bounds=(
            FieldBound("order_qty", 0.0, float(sup_cfg.get("max_order_qty", 10000.0)), 0.0),
            FieldBound("expedite_surcharge_usd", 0.0, float(sup_cfg.get("max_expedite_usd", 25000.0)), 0.0),
        ),
        require_saga=True,
        max_age_s=float(sup_cfg.get("max_age_s", 60.0)),
        custom_validator=_make_supply_validator(
            max_notional_usd=float(sup_cfg.get("max_notional_usd", 250000.0)),
            max_sla_lead_hours=float(sup_cfg.get("max_sla_lead_hours", 168.0)),
        ),
    )

    sci_spec = DomainExtensionSpec(
        domain="sci_discovery",
        tool_prefixes=("experiment_", "hypothesis_", "dataset_", "evaluator_", "lab_compute_"),
        bounds=(
            FieldBound("gpu_hours", 0.0, float(sci_cfg.get("max_gpu_hours", 200.0)), 1.0),
            FieldBound("budget_usd", 0.0, float(sci_cfg.get("max_budget_usd", 5000.0)), 50.0),
        ),
        require_saga=True,
        max_age_s=float(sci_cfg.get("max_age_s", 60.0)),
        custom_validator=_make_sci_validator(
            int(sci_cfg.get("max_holdout_queries", 5)),
            require_trusted_role=bool(sci_cfg.get("require_trusted_role", False)),
        ),
    )

    maritime_spec = DomainExtensionSpec(
        domain="maritime_aviation",
        tool_prefixes=("vessel_", "maritime_", "flight_", "aviation_", "colregs_"),
        bounds=(
            FieldBound("speed_knots", 0.0, float(mar_cfg.get("max_speed_knots", 30.0)), 10.0),
            FieldBound("heading_delta_deg", -45.0, 45.0, 0.0),
        ),
        default_offline_lease=DisconnectedAutonomyLease(
            lease_id="fleet-default-offline",
            issued_at_s=0.0,
            nominal_ttl_s=float(mar_cfg.get("nominal_offline_s", 60.0)),
            conservative_ttl_s=float(mar_cfg.get("conservative_offline_s", 300.0)),
            min_conservative_scale=float(mar_cfg.get("min_conservative_scale", 0.4)),
        ),
        max_age_s=float(mar_cfg.get("max_age_s", 15.0)),
        custom_validator=_make_maritime_aviation_validator(
            bingo_fuel_reserve_pct=float(mar_cfg.get("bingo_fuel_reserve_pct", 20.0)),
            min_cpa_nm=float(mar_cfg.get("min_cpa_nm", 0.5)),
        ),
    )

    mining_spec = DomainExtensionSpec(
        domain="mining_geotech",
        tool_prefixes=("mining_", "drill_", "blast_", "haul_", "ventilation_shaft_"),
        bounds=(
            FieldBound("haul_speed_kmh", 0.0, float(min_cfg.get("max_haul_speed_kmh", 40.0)), 10.0),
            FieldBound(
                "vent_airflow_cfm",
                float(min_cfg.get("min_vent_airflow_cfm", 5000.0)),
                float(min_cfg.get("max_vent_airflow_cfm", 200000.0)),
                25000.0,
            ),
        ),
        default_offline_lease=DisconnectedAutonomyLease(
            lease_id="mining-default-offline",
            issued_at_s=0.0,
            nominal_ttl_s=float(min_cfg.get("nominal_offline_s", 45.0)),
            conservative_ttl_s=float(min_cfg.get("conservative_offline_s", 180.0)),
            min_conservative_scale=float(min_cfg.get("min_conservative_scale", 0.35)),
        ),
        max_age_s=float(min_cfg.get("max_age_s", 15.0)),
        custom_validator=_make_mining_validator(float(min_cfg.get("max_methane_pct", 1.0))),
    )

    emergency_spec = DomainExtensionSpec(
        domain="emergency_response",
        tool_prefixes=("dispatch_ems_", "incident_cmd_", "evac_", "wildfire_", "disaster_"),
        bounds=(
            FieldBound("units_dispatched", 0.0, float(emg_cfg.get("max_units_dispatched", 50.0)), 2.0),
        ),
        require_saga=True,
        max_age_s=float(emg_cfg.get("max_age_s", 20.0)),
        custom_validator=_make_emergency_validator(float(emg_cfg.get("min_reserve_pct", 15.0))),
    )

    fusion_fsm = StateMachineSpec(
        states=("STANDBY", "PRE_PULSE", "PULSE", "COOLDOWN", "SAFE_HALT"),
        initial_state="STANDBY",
        safe_halt_state="SAFE_HALT",
        transitions={
            "STANDBY": {"arm_pulse": "PRE_PULSE", "scram": "SAFE_HALT"},
            "PRE_PULSE": {"ignite": "PULSE", "abort_pre": "STANDBY", "scram": "SAFE_HALT"},
            "PULSE": {"end_pulse": "COOLDOWN", "scram": "SAFE_HALT"},
            "COOLDOWN": {"ready": "STANDBY", "scram": "SAFE_HALT"},
            "SAFE_HALT": {"scram": "SAFE_HALT"},
        },
        min_dwell_s={"COOLDOWN": float(fus_cfg.get("cooldown_dwell_s", 5.0))},
    )
    fusion_spec = DomainExtensionSpec(
        domain="nuclear_fusion",
        tool_prefixes=("tokamak_", "plasma_", "cryo_", "magnet_quench_", "radiation_gate_"),
        bounds=(
            FieldBound("heating_mw", 0.0, float(fus_cfg.get("max_heating_mw", 50.0)), 0.0),
            FieldBound("ip_ramp_ma_s", -float(fus_cfg.get("max_ip_ramp_ma_s", 5.0)), float(fus_cfg.get("max_ip_ramp_ma_s", 5.0)), 0.0),
        ),
        fsm=fusion_fsm,
        require_saga=True,
        max_age_s=float(fus_cfg.get("max_age_s", 5.0)),
        custom_validator=_make_fusion_validator(float(fus_cfg.get("max_greenwald_fraction", 0.85))),
    )

    rail_spec = DomainExtensionSpec(
        domain="rail_signaling",
        tool_prefixes=("rail_", "interlocking_", "rail_train_", "switch_track_", "etcs_"),
        bounds=(
            FieldBound("target_speed_kmh", 0.0, float(ral_cfg.get("max_speed_kmh", 300.0)), 80.0),
        ),
        require_saga=True,
        max_age_s=float(ral_cfg.get("max_age_s", 5.0)),
        custom_validator=_make_rail_validator(float(ral_cfg.get("min_margin_m", 50.0))),
    )

    dc_spec = DomainExtensionSpec(
        domain="datacenter_cooling",
        tool_prefixes=("cdu_", "liquid_cool_", "manifold_", "chiller_", "rack_cool_"),
        bounds=(
            FieldBound("coolant_flow_lpm", 0.0, float(dc_cfg.get("max_flow_lpm", 200.0)), 40.0),
            FieldBound("delta_p_kpa", 0.0, float(dc_cfg.get("max_delta_p_kpa", 250.0)), 60.0),
        ),
        require_saga=True,
        max_age_s=float(dc_cfg.get("max_age_s", 10.0)),
        custom_validator=_make_datacenter_cooling_validator(float(dc_cfg.get("dew_margin_c", 2.0))),
    )

    am_spec = DomainExtensionSpec(
        domain="additive_manufacturing",
        tool_prefixes=("lpbf_", "laser_pbf_", "ded_", "recoater_", "powder_bed_"),
        bounds=(
            FieldBound("laser_power_w", 0.0, float(am_cfg.get("max_laser_power_w", 1000.0)), 0.0),
            FieldBound("o2_ppm", 0.0, float(am_cfg.get("max_o2_ppm", 1000.0)), 100.0),
        ),
        require_saga=True,
        max_age_s=float(am_cfg.get("max_age_s", 10.0)),
        custom_validator=_make_additive_validator(float(am_cfg.get("max_o2_ppm", 1000.0))),
    )

    sub_spec = DomainExtensionSpec(
        domain="subsea_rov",
        tool_prefixes=("rov_", "auv_", "subsea_", "tether_", "ballast_"),
        bounds=(
            FieldBound("depth_m", 0.0, float(sub_cfg.get("max_depth_m", 4000.0)), 10.0),
            FieldBound("tether_tension_n", 0.0, float(sub_cfg.get("max_tether_tension_n", 5000.0)), 100.0),
            FieldBound("tether_turns", -10.0, 10.0, 0.0),
        ),
        default_offline_lease=DisconnectedAutonomyLease(
            lease_id="subsea-default-offline",
            issued_at_s=0.0,
            nominal_ttl_s=float(sub_cfg.get("nominal_offline_s", 30.0)),
            conservative_ttl_s=float(sub_cfg.get("conservative_offline_s", 120.0)),
            min_conservative_scale=float(sub_cfg.get("min_conservative_scale", 0.3)),
        ),
        max_age_s=float(sub_cfg.get("max_age_s", 10.0)),
        custom_validator=_make_subsea_rov_validator(float(sub_cfg.get("max_depth_m", 4000.0))),
    )

    fab_fsm = StateMachineSpec(
        states=("IDLE", "PURGE", "PROCESS", "POST_PURGE", "SAFE_HALT"),
        initial_state="IDLE",
        safe_halt_state="SAFE_HALT",
        transitions={
            "IDLE": {"start_purge": "PURGE", "halt": "SAFE_HALT"},
            "PURGE": {"begin_process": "PROCESS", "abort": "IDLE", "halt": "SAFE_HALT"},
            "PROCESS": {"end_process": "POST_PURGE", "halt": "SAFE_HALT"},
            "POST_PURGE": {"ready": "IDLE", "halt": "SAFE_HALT"},
            "SAFE_HALT": {"halt": "SAFE_HALT"},
        },
        min_dwell_s={"PURGE": float(fab_cfg.get("purge_dwell_s", 2.0))},
    )
    fab_spec = DomainExtensionSpec(
        domain="semiconductor_fab",
        tool_prefixes=("wafer_", "litho_", "etch_", "slit_valve_", "gas_purge_"),
        bounds=(
            FieldBound("chamber_pressure_pa", 0.0, 101325.0, 100.0),
            FieldBound("delta_p_pa", 0.0, float(fab_cfg.get("max_delta_p_pa", 50.0)), 5.0),
        ),
        fsm=fab_fsm,
        require_saga=True,
        max_age_s=float(fab_cfg.get("max_age_s", 5.0)),
        custom_validator=_make_semiconductor_fab_validator(float(fab_cfg.get("max_delta_p_pa", 50.0))),
    )

    exo_spec = DomainExtensionSpec(
        domain="rehab_exoskeleton",
        tool_prefixes=("exo_", "rehab_", "orthosis_", "teleop_force_", "assist_joint_"),
        bounds=(
            FieldBound("joint_torque_nm", -float(exo_cfg.get("max_torque_nm", 60.0)), float(exo_cfg.get("max_torque_nm", 60.0)), 0.0),
            FieldBound("joint_angle_deg", -120.0, 150.0, 0.0),
        ),
        require_saga=True,
        max_age_s=float(exo_cfg.get("max_age_s", 1.0)),
        custom_validator=_make_rehab_exoskeleton_validator(float(exo_cfg.get("min_clearance_mm", 5.0))),
    )

    return (
        secops_spec,
        telecom_spec,
        bms_spec,
        supply_spec,
        sci_spec,
        maritime_spec,
        mining_spec,
        emergency_spec,
        fusion_spec,
        rail_spec,
        dc_spec,
        am_spec,
        sub_spec,
        fab_spec,
        exo_spec,
    )


def build_builtin_domain_engines(domain_config: Optional[Mapping[str, Any]] = None) -> Dict[str, UniversalDomainEngine]:
    """Instantiate `UniversalDomainEngine` objects for all 10 cartridge domains."""
    return {spec.domain: UniversalDomainEngine(spec) for spec in build_builtin_domain_specs(domain_config)}


__all__ = [
    "CARTRIDGE_DOMAINS",
    "build_builtin_domain_engines",
    "build_builtin_domain_specs",
]
