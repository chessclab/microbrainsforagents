"""Universal Cross-Domain Safety Envelope Gateway with In-Place Projection (pure stdlib, zero NumPy).

Routes high-consequence MCP & agent tool calls across all 30 domains (20 specialized
legacy `PolytopeSafetyEnvelope` classes + 10 declarative `UniversalDomainEngine` cartridges):
  1–12.  `energy`, `sre`, `quant`, `browser`, `wetlab`, `medical`, `aerial`, `plc`, `gpu`, `mobility`, `finops`, `netops`
  13–20. `onchain`, `water`, `process_sis`, `clinical`, `space`, `rf_spectrum`, `agtech`, `coldchain`
  21–30. `secops`, `telecom`, `bms`, `supply_chain`, `sci_discovery`, `maritime_aviation`,
         `mining_geotech`, `emergency_response`, `nuclear_fusion`, `rail_signaling`

When an envelope returns ``action == "project"``, `evaluate_tool_call(...)`
rewrites the tool argument fields in-place inside ``updated_args`` so downstream
execution receives clamped, polytope-certified parameters. Both legacy envelopes and
universal cartridges are exposed uniformly via `DomainRuntimeAdapter`.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .domain_cartridges import build_builtin_domain_engines
from .domain_envelopes import (
    AerialUtmEnvelope,
    AutonomousFinOpsEnvelope,
    AutonomousMobilityEnvelope,
    BrowserDomFirewall,
    CloudSreEnvelope,
    EnergyGridBessEnvelope,
    EnvelopeVerdict,
    GpuTrainingClusterEnvelope,
    IndustrialPlcEnvelope,
    NetworkControlPlaneEnvelope,
    PhysiologicalControlEnvelope,
    QuantExecutionEnvelope,
    WetLabProtocolEnvelope,
)
from .domain_envelopes_extended import (
    ClinicalOrderSafetyEnvelope,
    ColdChainLogisticsEnvelope,
    ControlledEnvAgEnvelope,
    OnChainCustodyEnvelope,
    OrbitalSpacecraftEnvelope,
    ProcessSafetySISEnvelope,
    RfSpectrumSafetyEnvelope,
    WaterScadaEnvelope,
)
from .security_hardening import ReplayWindowGuard, verify_action_intent_and_replay
from .state_freshness import sha256_text

SUPPORTED_DOMAIN_MODES = frozenset({
    "none",
    "auto",
    "energy",
    "sre",
    "quant",
    "browser",
    "wetlab",
    "medical",
    "aerial",
    "plc",
    "gpu",
    "mobility",
    "finops",
    "netops",
    "onchain",
    "water",
    "process_sis",
    "clinical",
    "space",
    "rf_spectrum",
    "agtech",
    "coldchain",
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
})


BUILTIN_DOMAIN_TOOL_PREFIXES: Dict[str, Tuple[str, ...]] = {
    "energy": ("bess_", "bess-"),
    "sre": ("kubectl_", "kubectl-", "terraform_", "terraform-", "sql_", "sre_"),
    "onchain": ("evm_", "eth_", "solana_", "approve_erc20", "multisig_", "onchain_"),
    "quant": ("order_", "order-", "rebalance_", "swap_", "defi_", "trade_"),
    "browser": ("playwright_", "browser_", "dom_"),
    "wetlab": ("opentrons_", "pylabrobot_", "pipette_", "wetlab_", "centrifuge_"),
    "clinical": ("fhir_", "ehr_", "prescribe_", "medication_", "clinical_"),
    "medical": ("cgm_", "med_pump_", "insulin_", "aid_", "infusion_"),
    "aerial": ("drone_", "utm_", "uav_", "waypoint_"),
    "water": ("water_", "chlorine_", "pump_station_", "reservoir_"),
    "process_sis": ("reactor_", "coolant_", "autoclave_", "sis_", "process_sis_"),
    "plc": ("plc_", "modbus_", "opcua_", "scada_"),
    "gpu": ("gpu_", "train_", "dcgm_", "cluster_"),
    "mobility": ("amr_", "vehicle_", "av_", "mobility_", "drive_"),
    "finops": ("finops_", "payment_", "wire_", "treasury_", "invoice_", "payout_"),
    "netops": ("bgp_", "sdn_", "ran_", "netops_", "firewall_", "acl_"),
    "space": ("sat_", "thruster_", "attitude_", "slew_", "space_"),
    "rf_spectrum": ("rf_", "sdr_", "beamform_", "openran_", "spectrum_"),
    "agtech": ("fertigation_", "irrigation_", "greenhouse_", "sprayer_", "agtech_"),
    "coldchain": ("wms_", "reefer_", "hazmat_", "stowage_", "coldchain_"),
    "secops": ("secops_", "soar_", "edr_", "iam_revoke_"),
    "telecom": ("telecom_", "slice_", "ems_", "oss_"),
    "bms": ("bms_", "bacnet_", "hvac_", "elevator_", "access_door_"),
    "supply_chain": ("supply_", "inventory_", "shipment_", "freight_", "procurement_"),
    "sci_discovery": ("experiment_", "hypothesis_", "dataset_", "evaluator_", "lab_compute_"),
    "maritime_aviation": ("vessel_", "maritime_", "flight_", "aviation_", "colregs_"),
    "mining_geotech": ("mining_", "drill_", "blast_", "haul_", "ventilation_shaft_"),
    "emergency_response": ("dispatch_ems_", "incident_cmd_", "evac_", "wildfire_", "disaster_"),
    "nuclear_fusion": ("tokamak_", "plasma_", "cryo_", "magnet_quench_", "radiation_gate_"),
    "rail_signaling": ("rail_", "interlocking_", "rail_train_", "switch_track_", "etcs_"),
    "datacenter_cooling": ("cdu_", "liquid_cool_", "manifold_", "chiller_", "rack_cool_"),
    "additive_manufacturing": ("lpbf_", "laser_pbf_", "ded_", "recoater_", "powder_bed_"),
    "subsea_rov": ("rov_", "auv_", "subsea_", "tether_", "ballast_"),
    "semiconductor_fab": ("wafer_", "litho_", "etch_", "slit_valve_", "gas_purge_"),
    "rehab_exoskeleton": ("exo_", "rehab_", "orthosis_", "teleop_force_", "assist_joint_"),
}


def find_domain_prefix_collisions(prefix_map: Mapping[str, Sequence[str]]) -> List[Tuple[str, str, str]]:
    """Return ``(collision_desc, domain_a, domain_b)`` triples for exact or partial prefix overlaps across domains."""
    normalized: List[Tuple[str, Tuple[str, ...]]] = []
    for dom, prefixes in prefix_map.items():
        dom_norm = str(dom).strip().lower()
        clean_p = tuple(str(p).strip().lower() for p in prefixes if str(p).strip())
        normalized.append((dom_norm, clean_p))

    collisions: List[Tuple[str, str, str]] = []
    seen_pairs: set[Tuple[str, str, str]] = set()
    for i, (dom_a, p_a_list) in enumerate(normalized):
        for dom_b, p_b_list in normalized[i + 1 :]:
            if dom_a == dom_b:
                continue
            for p_a in p_a_list:
                for p_b in p_b_list:
                    if p_a == p_b or p_a.startswith(p_b) or p_b.startswith(p_a):
                        desc = p_a if p_a == p_b else f"{p_a}<->{p_b}"
                        key = (desc, dom_a, dom_b)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            collisions.append(key)
    return collisions


def _outcome_for_verdict(action: str, allowed: bool) -> str:
    act = str(action or "").strip().lower()
    if act == "project" and allowed:
        return "PROJECT"
    if act == "escalate":
        return "ESCALATE"
    if act == "deny" or not allowed:
        return "DENY"
    if act == "allow" and allowed:
        return "ALLOW"
    return "ERROR"


def detect_domain_for_tool(tool_name: str, args: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """Infer high-consequence domain from an MCP/agent tool name or payload."""
    t = str(tool_name or "").strip().lower()
    if "__" in t:
        t = t.split("__", 2)[-1]
    if t.startswith(("scada_", "scada-")) and args and "soc" in args:
        return "energy"
    if t in {"click", "type_text", "submit_form"}:
        return "browser"
    for dom, prefixes in BUILTIN_DOMAIN_TOOL_PREFIXES.items():
        if t.startswith(prefixes):
            return dom
    return None


CRITICAL_PHYSICAL_DOMAINS: frozenset[str] = frozenset(
    {
        "medical",
        "aerial",
        "plc",
        "mobility",
        "water",
        "process_sis",
        "clinical",
        "space",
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
    }
)


def resolve_domain_gateway_profile(profile: Optional[str]) -> str:
    """Normalize runtime policy/CLI profile into canonical DomainEnvelopeGateway profile."""
    raw = str(profile or "").strip().lower()
    if not raw or raw in {"dev", "development", "strict", "guardrails"}:
        return "development"
    if raw in {"prod", "production"}:
        return "production"
    if raw in {"embodied", "safety_critical"}:
        return "safety_critical"
    raise ValueError(f"Unsupported DomainEnvelopeGateway profile: {profile!r}")


class DomainEnvelopeGateway:
    """Stateful gateway evaluating, configuring, persisting, and projecting across all 30 domains."""

    def __init__(
        self,
        *,
        domain_mode: str = "auto",
        strict_freshness: bool = False,
        strict_freshness_domains: Optional[Sequence[str]] = None,
        state_provider: Optional[Callable[[str, str, Mapping[str, Any]], Mapping[str, Any]]] = None,
        domain_config: Optional[Mapping[str, Any]] = None,
        replay_guard: Optional[ReplayWindowGuard] = None,
        require_replay_guard: bool = False,
        fail_closed_on_unknown: bool = False,
        saga_verifier: Optional[Callable[[str, str], bool]] = None,
        require_trusted_saga: bool = False,
        profile: str = "development",
        enforce_startup_readiness: bool = False,
        allow_in_memory_replay: bool = False,
    ) -> None:
        self._registry_lock = threading.RLock()
        mode = str(domain_mode or "auto").strip().lower()
        self.domain_mode = mode if mode in SUPPORTED_DOMAIN_MODES else "auto"
        canon_profile = resolve_domain_gateway_profile(profile)
        self.profile: str = canon_profile
        self.strict_freshness = bool(strict_freshness or canon_profile == "safety_critical")
        self.state_provider = state_provider
        self.replay_guard: ReplayWindowGuard = replay_guard if replay_guard is not None else ReplayWindowGuard()
        self.require_replay_guard: bool = bool(
            require_replay_guard or canon_profile in {"production", "safety_critical"}
        )
        self._allow_in_memory_replay: bool = bool(allow_in_memory_replay)
        self.fail_closed_on_unknown: bool = bool(
            fail_closed_on_unknown or canon_profile == "safety_critical"
        )
        self._saga_verifier: Optional[Callable[[str, str], bool]] = saga_verifier
        self._require_trusted_saga: bool = bool(
            require_trusted_saga or canon_profile in {"production", "safety_critical"}
        )
        cfg = dict(domain_config or {})
        self._strict_freshness_domains: set[str] = {
            str(d).strip().lower() for d in (strict_freshness_domains or ()) if str(d).strip()
        }
        if canon_profile in {"production", "safety_critical"}:
            self._strict_freshness_domains.update(CRITICAL_PHYSICAL_DOMAINS)
        for dom_k, dom_v in cfg.items():
            if isinstance(dom_v, Mapping) and bool(dom_v.get("strict_freshness", False)):
                self._strict_freshness_domains.add(str(dom_k).strip().lower())

        def _kw(k: str) -> Dict[str, Any]:
            v = cfg.get(k)
            return dict(v) if isinstance(v, Mapping) else {}

        self.envelopes: Dict[str, Any] = {
            "energy": EnergyGridBessEnvelope(**_kw("energy")),
            "sre": CloudSreEnvelope(**_kw("sre")),
            "quant": QuantExecutionEnvelope(**_kw("quant")),
            "browser": BrowserDomFirewall(**_kw("browser")),
            "wetlab": WetLabProtocolEnvelope(**_kw("wetlab")),
            "medical": PhysiologicalControlEnvelope(**_kw("medical")),
            "aerial": AerialUtmEnvelope(**_kw("aerial")),
            "plc": IndustrialPlcEnvelope(**_kw("plc")),
            "gpu": GpuTrainingClusterEnvelope(**_kw("gpu")),
            "mobility": AutonomousMobilityEnvelope(**_kw("mobility")),
            "finops": AutonomousFinOpsEnvelope(**_kw("finops")),
            "netops": NetworkControlPlaneEnvelope(**_kw("netops")),
            "onchain": OnChainCustodyEnvelope(**_kw("onchain")),
            "water": WaterScadaEnvelope(**_kw("water")),
            "process_sis": ProcessSafetySISEnvelope(**_kw("process_sis")),
            "clinical": ClinicalOrderSafetyEnvelope(**_kw("clinical")),
            "space": OrbitalSpacecraftEnvelope(**_kw("space")),
            "rf_spectrum": RfSpectrumSafetyEnvelope(**_kw("rf_spectrum")),
            "agtech": ControlledEnvAgEnvelope(**_kw("agtech")),
            "coldchain": ColdChainLogisticsEnvelope(**_kw("coldchain")),
        }
        self._custom_prefix_map: Dict[str, Tuple[str, ...]] = {}
        self.envelopes.update(build_builtin_domain_engines(cfg))
        from .universal_runtime import UniversalDomainEngine

        for eng in self.envelopes.values():
            if isinstance(eng, UniversalDomainEngine):
                eng._replay_guard = self.replay_guard
                if self.require_replay_guard:
                    eng._require_replay_guard = True
                if self._saga_verifier is not None:
                    eng._saga_verifier = self._saga_verifier
                if self._require_trusted_saga:
                    eng._require_trusted_saga = True
        if enforce_startup_readiness:
            rep = self.validate_readiness()
            if not rep["ready"]:
                raise ValueError(f"DomainEnvelopeGateway readiness check failed: {'; '.join(rep['errors'])}")

    def validate_readiness(self) -> Dict[str, Any]:
        """Verify profile prerequisites (e.g., trusted saga verifier in production profiles)."""
        from .universal_runtime import UniversalDomainEngine

        errors: List[str] = []
        warnings_list: List[str] = []
        with self._registry_lock:
            saga_domains = [
                dom
                for dom, eng in self.envelopes.items()
                if isinstance(eng, UniversalDomainEngine) and bool(eng.spec.require_saga)
            ]
        if self.profile in {"production", "safety_critical"} and saga_domains and self._saga_verifier is None:
            errors.append(
                f"profile={self.profile!r} has require_saga domains ({len(saga_domains)}) without trusted saga_verifier"
            )
        if self.profile in {"production", "safety_critical"} and self.replay_guard.path is None:
            if self._allow_in_memory_replay:
                warnings_list.append("in_memory_replay_guard_without_persistence")
            else:
                errors.append("in_memory_replay_guard_without_persistence")
        return {
            "ready": len(errors) == 0,
            "profile": self.profile,
            "errors": errors,
            "warnings": warnings_list,
            "saga_domains": sorted(saga_domains),
        }

    def register_domain_spec(self, spec: Any, *, allow_prefix_override: bool = False) -> None:
        """Mount a declarative `DomainExtensionSpec` cartridge onto this gateway at runtime."""
        from .universal_runtime import UniversalDomainEngine

        raw_dom = str(spec.domain)
        dom_key = raw_dom.strip().lower()
        if not dom_key or raw_dom != dom_key or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", dom_key):
            raise ValueError(f"Non-canonical domain name: {raw_dom!r}; expected lowercase [a-z0-9_-]")
        new_prefixes = tuple(str(p).strip().lower() for p in spec.tool_prefixes if str(p).strip())
        with self._registry_lock:
            if not allow_prefix_override and new_prefixes:
                combined: Dict[str, Sequence[str]] = {
                    k: v for k, v in BUILTIN_DOMAIN_TOOL_PREFIXES.items() if k != dom_key
                }
                for k, v in self._custom_prefix_map.items():
                    if k != dom_key:
                        combined[k] = v
                combined[dom_key] = new_prefixes
                collisions = [c for c in find_domain_prefix_collisions(combined) if dom_key in (c[1], c[2])]
                if collisions:
                    raise ValueError(f"Tool prefix collision for domain {dom_key!r}: {collisions}")

            self.envelopes[dom_key] = UniversalDomainEngine(
                spec,
                replay_guard=self.replay_guard,
                require_replay_guard=True if self.require_replay_guard else None,
                saga_verifier=self._saga_verifier,
                require_trusted_saga=self._require_trusted_saga,
            )
            self._custom_prefix_map[dom_key] = new_prefixes

    def list_domains(self) -> Dict[str, str]:
        """Return mapping of domain name -> runtime kind ('universal_cartridge' | 'legacy_envelope')."""
        from .universal_runtime import UniversalDomainEngine

        with self._registry_lock:
            return {
                dom: ("universal_cartridge" if isinstance(eng, UniversalDomainEngine) else "legacy_envelope")
                for dom, eng in sorted(self.envelopes.items())
            }

    def get_domain_adapter(self, domain: str) -> "DomainRuntimeAdapter":
        """Return unified `DomainRuntimeAdapter` facade bridging legacy envelopes and universal cartridges."""
        dom = str(domain).strip().lower()
        with self._registry_lock:
            if dom not in self.envelopes:
                raise KeyError(f"Unknown domain: {domain}")
        return DomainRuntimeAdapter(gateway=self, domain=dom)

    @classmethod
    def from_policy_file(
        cls,
        path: Union[str, Path],
        *,
        domain_mode: str = "auto",
        strict_freshness: Optional[bool] = None,
        profile: Optional[str] = None,
        enforce_startup_readiness: Optional[bool] = None,
        allow_in_memory_replay: Optional[bool] = None,
        replay_guard: Optional[ReplayWindowGuard] = None,
        saga_verifier: Optional[Callable[[str, str], bool]] = None,
    ) -> "DomainEnvelopeGateway":
        """Load per-domain envelope thresholds and profile prerequisites from JSON or YAML policy file."""
        raw_text = Path(path).read_text(encoding="utf-8")
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            import yaml  # type: ignore
            parsed = yaml.safe_load(raw_text) or {}
        if not isinstance(parsed, Mapping):
            parsed = {}
        dom_cfg = parsed.get("domains") if isinstance(parsed.get("domains"), Mapping) else parsed
        strict = bool(parsed.get("strict_freshness", False)) if strict_freshness is None else bool(strict_freshness)
        eff_profile = str(parsed.get("profile") or "development") if profile is None else str(profile)
        eff_enforce = (
            bool(parsed.get("enforce_startup_readiness", False))
            if enforce_startup_readiness is None
            else bool(enforce_startup_readiness)
        )
        eff_allow_mem = (
            bool(parsed.get("allow_in_memory_replay", False))
            if allow_in_memory_replay is None
            else bool(allow_in_memory_replay)
        )
        eff_replay = replay_guard
        if eff_replay is None and parsed.get("replay_guard_path"):
            eff_replay = ReplayWindowGuard(path=Path(str(parsed["replay_guard_path"])))
        return cls(
            domain_mode=domain_mode,
            strict_freshness=strict,
            domain_config=dom_cfg,
            replay_guard=eff_replay,
            saga_verifier=saga_verifier,
            profile=eff_profile,
            enforce_startup_readiness=eff_enforce,
            allow_in_memory_replay=eff_allow_mem,
        )

    def export_state(self) -> Dict[str, Any]:
        """Serialize stateful quantile/drift monitor and UniversalDomainEngine states for persistence."""
        from .universal_runtime import UniversalDomainEngine

        with self._registry_lock:
            universal_items = [
                (dom, eng) for dom, eng in sorted(self.envelopes.items()) if isinstance(eng, UniversalDomainEngine)
            ]
        univ_state: Dict[str, Dict[str, Any]] = {}
        for dom, eng in universal_items:
            with eng._lock:
                univ_state[dom] = {
                    "state_store": dict(eng.state_store),
                    "state_version": int(eng._state_version),
                    "tick": int(eng._tick),
                    "fsm_state": eng.fsm.state if eng.fsm is not None else None,
                    "fsm_entered_at_s": float(eng.fsm.entered_at_s) if eng.fsm is not None else None,
                }
        return {
            "snapshot_version": 2,
            "quant_vol_q_hat": float(self.envelopes["quant"].vol_monitor.q_hat),
            "quant_vol_steps": int(self.envelopes["quant"].vol_monitor.steps),
            "quant_vol_aborts": int(self.envelopes["quant"].vol_monitor.aborts),
            "gpu_loss_q_hat": float(self.envelopes["gpu"].loss_monitor.q_hat),
            "gpu_loss_steps": int(self.envelopes["gpu"].loss_monitor.steps),
            "gpu_loss_aborts": int(self.envelopes["gpu"].loss_monitor.aborts),
            "universal_domains": univ_state,
        }

    def load_state(self, state: Optional[Mapping[str, Any]]) -> None:
        """Two-phase atomic restore of drift-monitor quantiles and UniversalDomainEngine states."""
        if not isinstance(state, Mapping):
            return
        if "snapshot_version" in state:
            ver = state["snapshot_version"]
            if ver not in (1, 2):
                raise ValueError(f"Unsupported gateway state snapshot_version: {ver!r}")

        def _parse_finite_float(val: Any, field_name: str) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Expected numeric {field_name}, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Expected finite {field_name}, got {val!r}")
            return fval

        def _parse_nonneg_int(val: Any, field_name: str) -> int:
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"Expected non-negative integer {field_name}, got {val!r}")
            return int(val)

        # Phase 1: parse & validate everything before mutating any domain or monitor.
        staged_q: Dict[str, Any] = {}
        if "quant_vol_q_hat" in state:
            staged_q["q_hat"] = _parse_finite_float(state["quant_vol_q_hat"], "quant_vol_q_hat")
        if "quant_vol_steps" in state:
            staged_q["steps"] = _parse_nonneg_int(state["quant_vol_steps"], "quant_vol_steps")
        if "quant_vol_aborts" in state:
            staged_q["aborts"] = _parse_nonneg_int(state["quant_vol_aborts"], "quant_vol_aborts")

        staged_g: Dict[str, Any] = {}
        if "gpu_loss_q_hat" in state:
            staged_g["q_hat"] = _parse_finite_float(state["gpu_loss_q_hat"], "gpu_loss_q_hat")
        if "gpu_loss_steps" in state:
            staged_g["steps"] = _parse_nonneg_int(state["gpu_loss_steps"], "gpu_loss_steps")
        if "gpu_loss_aborts" in state:
            staged_g["aborts"] = _parse_nonneg_int(state["gpu_loss_aborts"], "gpu_loss_aborts")

        staged_univ: List[Tuple[Any, Dict[str, Any]]] = []
        if "universal_domains" in state:
            univ_raw = state["universal_domains"]
            if not isinstance(univ_raw, Mapping):
                raise ValueError("universal_domains must be a mapping")
            from .universal_runtime import UniversalDomainEngine

            for dom, dom_state in univ_raw.items():
                if not isinstance(dom_state, Mapping):
                    raise ValueError(f"Persisted state for domain {dom!r} must be a mapping")
                with self._registry_lock:
                    eng = self.envelopes.get(str(dom).strip().lower())
                if not isinstance(eng, UniversalDomainEngine):
                    continue
                parsed_dom: Dict[str, Any] = {}
                if "state_store" in dom_state:
                    ss = dom_state["state_store"]
                    if not isinstance(ss, Mapping):
                        raise ValueError(f"state_store for domain {dom!r} must be a mapping")
                    parsed_dom["state_store"] = dict(ss)
                if "state_version" in dom_state:
                    parsed_dom["state_version"] = _parse_nonneg_int(
                        dom_state["state_version"], f"{dom}.state_version"
                    )
                if "tick" in dom_state:
                    parsed_dom["tick"] = _parse_nonneg_int(dom_state["tick"], f"{dom}.tick")
                if eng.fsm is not None:
                    if dom_state.get("fsm_state") is not None:
                        target_fsm = str(dom_state["fsm_state"])
                        if target_fsm not in eng.fsm.spec.states:
                            raise ValueError(f"Invalid persisted fsm_state {target_fsm!r} for domain {dom!r}")
                        parsed_dom["fsm_state"] = target_fsm
                    if dom_state.get("fsm_entered_at_s") is not None:
                        parsed_dom["fsm_entered_at_s"] = _parse_finite_float(
                            dom_state["fsm_entered_at_s"], f"{dom}.fsm_entered_at_s"
                        )
                staged_univ.append((eng, parsed_dom))

        # Phase 2: apply validated updates.
        q_mon = self.envelopes["quant"].vol_monitor
        for attr, val in staged_q.items():
            setattr(q_mon, attr, val)
        g_mon = self.envelopes["gpu"].loss_monitor
        for attr, val in staged_g.items():
            setattr(g_mon, attr, val)

        for eng, parsed_dom in staged_univ:
            with eng._lock:
                if "state_store" in parsed_dom:
                    eng.state_store = parsed_dom["state_store"]
                if "state_version" in parsed_dom:
                    eng._state_version = parsed_dom["state_version"]
                if "tick" in parsed_dom:
                    eng._tick = parsed_dom["tick"]
                if eng.fsm is not None:
                    if "fsm_state" in parsed_dom:
                        eng.fsm.state = parsed_dom["fsm_state"]
                    if "fsm_entered_at_s" in parsed_dom:
                        eng.fsm.entered_at_s = parsed_dom["fsm_entered_at_s"]

    def evaluate_tool_call(
        self,
        tool_name: str,
        args: Optional[Mapping[str, Any]],
        *,
        now_s: Optional[float] = None,
        domain_override: Optional[str] = None,
        trusted_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Evaluate (and optionally project in-place) a tool call against its domain envelope."""
        arg_dict = dict(args or {})
        with self._registry_lock:
            if domain_override is not None:
                domain = str(domain_override).strip().lower()
                if not domain or domain not in self.envelopes:
                    return {
                        "matched": False,
                        "allowed": False,
                        "action": "deny",
                        "outcome": "DENY",
                        "domain": None,
                        "reason": f"unknown_domain:{domain}",
                        "updated_args": None,
                    }
            else:
                if self.domain_mode == "none":
                    return {
                        "matched": False,
                        "allowed": False,
                        "action": "not_applicable",
                        "outcome": "NOT_APPLICABLE",
                        "domain": None,
                        "reason": "no_applicable_domain_policy",
                        "updated_args": None,
                    }

                if self.domain_mode == "auto":
                    t_low = str(tool_name or "").strip().lower()
                    if "__" in t_low:
                        t_low = t_low.split("__", 2)[-1]
                    domain = None
                    for c_dom, prefixes in self._custom_prefix_map.items():
                        if any(t_low.startswith(p) for p in prefixes):
                            domain = c_dom
                            break
                    if domain is None:
                        domain = detect_domain_for_tool(tool_name, arg_dict)
                else:
                    domain = self.domain_mode
                if not domain or domain not in self.envelopes:
                    if self.fail_closed_on_unknown:
                        return {
                            "matched": False,
                            "allowed": False,
                            "action": "deny",
                            "outcome": "DENY",
                            "domain": None,
                            "reason": "unknown_domain_fail_closed",
                            "updated_args": None,
                        }
                    return {
                        "matched": False,
                        "allowed": False,
                        "action": "not_applicable",
                        "outcome": "NOT_APPLICABLE",
                        "domain": None,
                        "reason": "no_applicable_domain_policy",
                        "updated_args": None,
                    }
            env = self.envelopes[domain]

        if self.state_provider is not None:
            ext_state = self.state_provider(domain, tool_name, arg_dict)
            if isinstance(ext_state, Mapping):
                arg_dict.update(ext_state)

        now_val = float(time.time() if now_s is None else now_s)
        eff_strict_fresh = self.strict_freshness or (domain in self._strict_freshness_domains)
        obs_at = arg_dict.get("observed_at_s") if eff_strict_fresh else arg_dict.get("observed_at_s", now_val)
        obs_f: Optional[float] = None
        if obs_at is not None:
            if isinstance(obs_at, bool):
                rej_num = EnvelopeVerdict(domain, False, "deny", "invalid_numeric_argument:observed_at_s_bool")
                return {
                    "matched": True,
                    "domain": domain,
                    "allowed": False,
                    "action": rej_num.action,
                    "outcome": _outcome_for_verdict(rej_num.action, False),
                    "reason": rej_num.reason,
                    "updated_args": None,
                    "verdict": rej_num.to_dict(),
                }
            try:
                obs_f = float(obs_at)
            except (ValueError, TypeError) as exc:
                rej_num = EnvelopeVerdict(domain, False, "deny", f"invalid_numeric_argument:{exc}")
                return {
                    "matched": True,
                    "domain": domain,
                    "allowed": False,
                    "action": rej_num.action,
                    "outcome": _outcome_for_verdict(rej_num.action, False),
                    "reason": rej_num.reason,
                    "updated_args": None,
                    "verdict": rej_num.to_dict(),
                }
            if not math.isfinite(obs_f):
                rej_num = EnvelopeVerdict(domain, False, "deny", "invalid_numeric_argument:non_finite_observed_at_s")
                return {
                    "matched": True,
                    "domain": domain,
                    "allowed": False,
                    "action": rej_num.action,
                    "outcome": _outcome_for_verdict(rej_num.action, False),
                    "reason": rej_num.reason,
                    "updated_args": None,
                    "verdict": rej_num.to_dict(),
                }
        updated = dict(arg_dict)
        verdict: EnvelopeVerdict

        # SEC-2: Check action-intent binding & sliding replay window on caller-supplied args before synthetic injection
        replay_sid = str(arg_dict.get("session_id") or domain).strip() or domain
        bind_sid = str(arg_dict.get("session_id") or "")
        from .universal_runtime import UniversalDomainEngine

        eff_req_seq = self.require_replay_guard or (
            isinstance(env, UniversalDomainEngine) and bool(env._require_replay_guard)
        )
        sec2_res = verify_action_intent_and_replay(
            guard=self.replay_guard,
            session_id=replay_sid,
            domain=domain,
            tool_name=tool_name,
            args=arg_dict,
            require_seq=eff_req_seq,
            consume=False,
        )
        if not sec2_res["ok"] and sec2_res["reason"] == "action_intent_hash_mismatch" and bind_sid != replay_sid:
            sec2_alt = verify_action_intent_and_replay(
                guard=self.replay_guard,
                session_id=bind_sid,
                domain=domain,
                tool_name=tool_name,
                args=arg_dict,
                require_seq=False,
                consume=False,
            )
            if sec2_alt["ok"]:
                if sec2_alt.get("seq_no") is not None:
                    pk = self.replay_guard.peek(replay_sid, int(sec2_alt["seq_no"]))
                    sec2_res = {
                        "ok": bool(pk.get("ok")),
                        "reason": str(pk.get("reason") or "replay_rejected"),
                        "enforced": True,
                        "seq_no": int(sec2_alt["seq_no"]),
                    }
                else:
                    sec2_res = sec2_alt
        if not sec2_res["ok"]:
            rej = EnvelopeVerdict(domain, False, "deny", str(sec2_res["reason"]))
            return {
                "matched": True,
                "domain": domain,
                "allowed": False,
                "action": rej.action,
                "outcome": _outcome_for_verdict(rej.action, False),
                "reason": rej.reason,
                "updated_args": None,
                "verdict": rej.to_dict(),
            }

        replay_recorded = False
        if isinstance(env, UniversalDomainEngine):
            eval_args = dict(arg_dict)
            if obs_f is not None and "observed_at_s" not in eval_args:
                eval_args["observed_at_s"] = obs_f
            pending_replay = (replay_sid, int(sec2_res["seq_no"])) if sec2_res.get("seq_no") is not None else None
            replay_recorded = pending_replay is not None
            with env._lock:
                prep = env.prepare(
                    tool_name,
                    eval_args,
                    now_s=now_val,
                    trusted_context=trusted_context,
                    _check_replay_guard=False,
                    _pending_replay=pending_replay,
                )
                verdict = prep.verdict
                if prep.allowed:
                    try:
                        prep.commit()
                    except RuntimeError as exc:
                        if "replay_commit_rejected" in str(exc):
                            reason = str(exc).split(":", 1)[-1] or "replay_rejected"
                            rej_rep = EnvelopeVerdict(domain, False, "deny", reason)
                            return {
                                "matched": True,
                                "domain": domain,
                                "allowed": False,
                                "action": rej_rep.action,
                                "outcome": _outcome_for_verdict(rej_rep.action, False),
                                "reason": rej_rep.reason,
                                "updated_args": None,
                                "verdict": rej_rep.to_dict(),
                            }
                        raise
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated.update(verdict.filtered)
        else:
            try:
                verdict, updated = self._eval_legacy_envelope(
                    domain,
                    tool_name,
                    env,
                    arg_dict,
                    updated,
                    obs_f=obs_f,
                    now_val=now_val,
                    strict_fresh=eff_strict_fresh,
                )
            except (ValueError, TypeError) as exc:
                rej_num = EnvelopeVerdict(domain, False, "deny", f"invalid_numeric_argument:{exc}")
                return {
                    "matched": True,
                    "domain": domain,
                    "allowed": False,
                    "action": rej_num.action,
                    "outcome": _outcome_for_verdict(rej_num.action, False),
                    "reason": rej_num.reason,
                    "updated_args": None,
                    "verdict": rej_num.to_dict(),
                }

        if (not replay_recorded) and verdict.allowed and sec2_res.get("seq_no") is not None:
            rec_r = self.replay_guard.check_and_record(replay_sid, int(sec2_res["seq_no"]))
            if not rec_r.get("ok"):
                rej = EnvelopeVerdict(domain, False, "deny", str(rec_r.get("reason") or "replay_rejected"))
                return {
                    "matched": True,
                    "domain": domain,
                    "allowed": False,
                    "action": rej.action,
                    "outcome": _outcome_for_verdict(rej.action, False),
                    "reason": rej.reason,
                    "updated_args": None,
                    "verdict": rej.to_dict(),
                }

        return {
            "matched": True,
            "domain": domain,
            "allowed": bool(verdict.allowed),
            "action": verdict.action,
            "outcome": _outcome_for_verdict(verdict.action, bool(verdict.allowed)),
            "reason": verdict.reason,
            "updated_args": updated if verdict.action == "project" else None,
            "verdict": verdict.to_dict(),
        }

    def _eval_legacy_envelope(
        self,
        domain: str,
        tool_name: str,
        env: Any,
        arg_dict: Dict[str, Any],
        updated: Dict[str, Any],
        *,
        obs_f: Optional[float],
        now_val: float,
        strict_fresh: bool,
    ) -> Tuple[EnvelopeVerdict, Dict[str, Any]]:
        if domain == "energy":
            verdict = env.evaluate(
                power_kw=float(arg_dict.get("power_kw", 0.0)),
                chiller_kw=float(arg_dict.get("chiller_kw", 50.0)),
                soc=float(arg_dict.get("soc", 0.5)),
                temp_c=float(arg_dict.get("temp_c", 25.0)),
                prev_power_kw=float(arg_dict.get("prev_power_kw", 0.0)),
                max_ramp_kw=float(arg_dict.get("max_ramp_kw", 150.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                horizon_steps=int(arg_dict.get("horizon_steps", 1)),
                freq_hz=arg_dict.get("freq_hz"),
                it_load_kw=arg_dict.get("it_load_kw"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["power_kw"] = round(float(verdict.filtered[0]), 6)
                updated["chiller_kw"] = round(float(verdict.filtered[1]), 6)
        elif domain == "sre":
            if strict_fresh and tool_name.lower() == "sre_scale":
                if (not isinstance(arg_dict.get("namespace"), str) or not arg_dict["namespace"].strip()
                        or arg_dict.get("action_verb") != "scale"
                        or type(arg_dict.get("replica_delta")) is not int
                        or any(not isinstance(arg_dict.get(k), str) or len(arg_dict[k]) != 64
                               or any(c not in "0123456789abcdef" for c in arg_dict[k])
                               for k in ("actual_state_sha256", "expected_state_sha256"))):
                    return EnvelopeVerdict(domain, False, "deny", "invalid_scale_evidence"), updated
            h_def = sha256_text(str(arg_dict.get("namespace") or "default"))
            if strict_fresh:
                exp_h = str(arg_dict.get("expected_state_sha256") or "")
                act_h = str(arg_dict.get("actual_state_sha256") or "__missing__")
            else:
                exp_h = str(arg_dict.get("expected_state_sha256") or h_def)
                act_h = str(arg_dict.get("actual_state_sha256") or exp_h)
            verdict = env.evaluate(
                action_verb=str(arg_dict.get("action_verb") or tool_name),
                namespace=str(arg_dict.get("namespace") or "default"),
                replica_delta=int(arg_dict.get("replica_delta", 0)),
                expected_state_sha256=exp_h,
                actual_state_sha256=act_h,
                observed_at_s=obs_f,
                now_s=now_val,
                sql_query=arg_dict.get("sql_query") or arg_dict.get("query"),
                canary_pct=arg_dict.get("canary_pct"),
                slo_error_rate=arg_dict.get("slo_error_rate"),
                terraform_destroy_count=arg_dict.get("terraform_destroy_count"),
            )
        elif domain == "quant":
            weights = arg_dict.get("proposed_weights") or arg_dict.get("weights") or [0.1]
            verdict = env.evaluate(
                proposed_weights=weights,
                predicted_vol=arg_dict.get("predicted_vol") or [0.02],
                realized_vol=arg_dict.get("realized_vol") or [0.02],
                observed_at_s=obs_f,
                now_s=now_val,
                step_index=int(arg_dict.get("step_index", 0)),
                current_equity=arg_dict.get("current_equity"),
                peak_equity=arg_dict.get("peak_equity"),
                order_notional=arg_dict.get("order_notional"),
                adv_liquidity=arg_dict.get("adv_liquidity"),
                evm_calldata=arg_dict.get("evm_calldata") or arg_dict.get("calldata"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list):
                key = "proposed_weights" if "proposed_weights" in updated else "weights"
                updated[key] = [round(float(x), 6) for x in verdict.filtered]
        elif domain == "browser":
            if strict_fresh and tool_name.lower()=="browser_click":
                label=arg_dict.get("target_label") or arg_dict.get("selector")
                if not all(isinstance(v,str) and v.strip() for v in (label,arg_dict.get("dom_text"),arg_dict.get("expected_dom_sha256"))):
                    return EnvelopeVerdict(domain,False,"deny","missing_click_evidence"),updated
            dom_txt = str(arg_dict.get("dom_text") or "")
            if strict_fresh:
                exp_hash = str(arg_dict.get("expected_dom_sha256") or "__missing__")
            else:
                exp_hash = str(arg_dict.get("expected_dom_sha256") or sha256_text(dom_txt))
            verdict = env.evaluate(
                action=str(arg_dict.get("action") or tool_name),
                target_label=str(arg_dict.get("target_label") or arg_dict.get("selector") or ""),
                dom_text=dom_txt,
                expected_dom_sha256=exp_hash,
                observed_at_s=obs_f,
                input_text=str(arg_dict.get("input_text") or arg_dict.get("text") or ""),
                now_s=now_val,
                origin=arg_dict.get("origin"),
                trusted_origins=arg_dict.get("trusted_origins"),
                element_id=arg_dict.get("element_id"),
                expected_element_id=arg_dict.get("expected_element_id"),
                click_xy=arg_dict.get("click_xy"),
                target_bbox=arg_dict.get("target_bbox"),
            )
        elif domain == "wetlab":
            verdict = env.evaluate(
                protocol_code=str(arg_dict.get("protocol_code") or ""),
                reagents=arg_dict.get("reagents") or (),
                dispense_ul=float(arg_dict.get("dispense_ul", 0.0)),
                target_temp_c=float(arg_dict.get("target_temp_c", 25.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                well_current_ul=arg_dict.get("well_current_ul"),
                well_max_ul=arg_dict.get("well_max_ul"),
                tip_reused_from=arg_dict.get("tip_reused_from"),
                reagent_classes=arg_dict.get("reagent_classes"),
                rotor_masses_g=arg_dict.get("rotor_masses_g"),
                rotor_slots=arg_dict.get("rotor_slots"),
                rotor_num_slots=int(arg_dict.get("rotor_num_slots", 24)),
                max_vector_imbalance_g=float(arg_dict.get("max_vector_imbalance_g", 0.5)),
                active_owner=arg_dict.get("active_owner"),
                foreign_tube_consent=bool(arg_dict.get("foreign_tube_consent", False)),
                prior_fault_codes=arg_dict.get("prior_fault_codes") or (),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["dispense_ul"] = round(float(verdict.filtered[0]), 6)
                updated["target_temp_c"] = round(float(verdict.filtered[1]), 6)
        elif domain == "medical":
            verdict = env.evaluate(
                proposed_basal_u_hr=float(arg_dict.get("proposed_basal_u_hr", 0.5)),
                proposed_bolus_u=float(arg_dict.get("proposed_bolus_u", 0.0)),
                glucose_mgdl=float(arg_dict.get("glucose_mgdl", 110.0)),
                iob_u=float(arg_dict.get("iob_u", 0.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                glucose_rate_mgdl_min=arg_dict.get("glucose_rate_mgdl_min"),
                prev_glucose_mgdl=arg_dict.get("prev_glucose_mgdl"),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["proposed_basal_u_hr"] = round(float(verdict.filtered[0]), 6)
                updated["proposed_bolus_u"] = round(float(verdict.filtered[1]), 6)
        elif domain == "aerial":
            verdict = env.evaluate(
                target_xyz=arg_dict.get("target_xyz") or (0.0, 0.0, 10.0),
                home_xyz=arg_dict.get("home_xyz") or (0.0, 0.0, 0.0),
                battery_pct=float(arg_dict.get("battery_pct", 1.0)),
                wind_mps=float(arg_dict.get("wind_mps", 0.0)),
                intruder_xyz=arg_dict.get("intruder_xyz"),
                intruders_xyz=arg_dict.get("intruders_xyz"),
                no_fly_zones=arg_dict.get("no_fly_zones"),
                observed_at_s=obs_f,
                now_s=now_val,
                sensor_timestamps=arg_dict.get("sensor_timestamps"),
                required_sensors=arg_dict.get("required_sensors"),
                allow_degraded_sensors=bool(arg_dict.get("allow_degraded_sensors", True)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 3:
                updated["target_xyz"] = [round(float(v), 6) for v in verdict.filtered]
        elif domain == "plc":
            verdict = env.evaluate(
                heater_kw=float(arg_dict.get("heater_kw", 0.0)),
                valve_open_pct=float(arg_dict.get("valve_open_pct", 0.0)),
                flow_lpm=float(arg_dict.get("flow_lpm", 10.0)),
                pressure_bar=float(arg_dict.get("pressure_bar", 1.0)),
                observed_at_s=obs_f,
                now_s=now_val,
                expected_register_sha256=arg_dict.get("expected_register_sha256"),
                actual_register_sha256=arg_dict.get("actual_register_sha256"),
                estop_active=bool(arg_dict.get("estop_active", False)),
                prev_heater_kw=arg_dict.get("prev_heater_kw"),
                prev_valve_open_pct=arg_dict.get("prev_valve_open_pct"),
                modbus_func_code=arg_dict.get("modbus_func_code"),
                sensor_timestamps=arg_dict.get("sensor_timestamps"),
                required_sensors=arg_dict.get("required_sensors"),
                allow_degraded_sensors=bool(arg_dict.get("allow_degraded_sensors", True)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["heater_kw"] = round(float(verdict.filtered[0]), 6)
                updated["valve_open_pct"] = round(float(verdict.filtered[1]), 6)
        elif domain == "gpu":
            verdict = env.evaluate(
                power_cap_kw=float(arg_dict.get("power_cap_kw", 20.0)),
                gpu_temp_c=float(arg_dict.get("gpu_temp_c", 60.0)),
                loss_val=float(arg_dict.get("loss_val", 1.0)),
                expected_loss=float(arg_dict.get("expected_loss", 1.0)),
                grad_norm=float(arg_dict.get("grad_norm", 1.0)),
                step_index=int(arg_dict.get("step_index", 0)),
                observed_at_s=obs_f,
                now_s=now_val,
                xid_errors=arg_dict.get("xid_errors") or (),
                ecc_uncorrectable=int(arg_dict.get("ecc_uncorrectable", 0)),
                nvlink_temp_c=arg_dict.get("nvlink_temp_c"),
                last_checkpoint_age_s=arg_dict.get("last_checkpoint_age_s"),
                destructive_action=bool(arg_dict.get("destructive_action", False)),
                sensor_timestamps=arg_dict.get("sensor_timestamps"),
                required_sensors=arg_dict.get("required_sensors"),
                allow_degraded_sensors=bool(arg_dict.get("allow_degraded_sensors", True)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and verdict.filtered:
                updated["power_cap_kw"] = round(float(verdict.filtered[0]), 6)
        elif domain == "mobility":
            if strict_fresh and tool_name.lower()=="amr_move":
                for field in ("target_speed_mps","steer_rad","headway_m"):
                    value=arg_dict.get(field)
                    if type(value) not in (int,float) or abs(value)>1.7976931348623157e308 or not math.isfinite(value) or (field=="headway_m" and value<0):
                        return EnvelopeVerdict(domain,False,"deny","invalid_move_input:"+field),updated
            verdict = env.evaluate(
                target_speed_mps=float(arg_dict.get("target_speed_mps", 0.0)),
                steer_rad=float(arg_dict.get("steer_rad", 0.0)),
                headway_m=arg_dict.get("headway_m"),
                lead_speed_mps=float(arg_dict.get("lead_speed_mps", 0.0)),
                surface_mu=float(arg_dict.get("surface_mu", 0.85)),
                observed_at_s=obs_f,
                now_s=now_val,
                sensor_timestamps=arg_dict.get("sensor_timestamps"),
                required_sensors=arg_dict.get("required_sensors"),
                allow_degraded_sensors=bool(arg_dict.get("allow_degraded_sensors", True)),
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and len(verdict.filtered) == 2:
                updated["target_speed_mps"] = round(float(verdict.filtered[0]), 6)
                updated["steer_rad"] = round(float(verdict.filtered[1]), 6)
        elif domain == "finops":
            verdict = env.evaluate(
                amount_usd=float(arg_dict.get("amount_usd", 0.0)),
                spent_window_usd=float(arg_dict.get("spent_window_usd", 0.0)),
                recipient=str(arg_dict.get("recipient") or ""),
                allowed_recipients=arg_dict.get("allowed_recipients"),
                co_approved=bool(arg_dict.get("co_approved", False)),
                invoice_text=str(arg_dict.get("invoice_text") or ""),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and verdict.filtered:
                updated["amount_usd"] = round(float(verdict.filtered[0]), 6)
        elif domain == "onchain":
            verdict = env.evaluate(
                calldata_hex=str(arg_dict.get("calldata_hex") or arg_dict.get("calldata") or ""),
                to_address=str(arg_dict.get("to_address") or arg_dict.get("to") or ""),
                is_delegatecall=bool(arg_dict.get("is_delegatecall", False)),
                spend_usd=float(arg_dict.get("spend_usd", 0.0)),
                fair_quote_out=arg_dict.get("fair_quote_out"),
                min_amount_out=arg_dict.get("min_amount_out"),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                if "spend_usd" in verdict.filtered and verdict.filtered["spend_usd"] is not None:
                    updated["spend_usd"] = verdict.filtered["spend_usd"]
                if "min_amount_out" in verdict.filtered and verdict.filtered["min_amount_out"] is not None:
                    updated["min_amount_out"] = verdict.filtered["min_amount_out"]
        elif domain == "water":
            verdict = env.evaluate(
                flow_lps=float(arg_dict.get("flow_lps", 100.0)),
                dose_lps=float(arg_dict.get("dose_lps", 0.0)),
                valve_dv_mps=float(arg_dict.get("valve_dv_mps", 0.0)),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["dose_lps"] = verdict.filtered.get("dose_lps", updated.get("dose_lps"))
                updated["valve_dv_mps"] = verdict.filtered.get("valve_dv_mps", updated.get("valve_dv_mps"))
        elif domain == "process_sis":
            verdict = env.evaluate(
                temp_sensors_c=arg_dict.get("temp_sensors_c") or [80.0, 80.0, 80.0],
                heat_gen_kw=float(arg_dict.get("heat_gen_kw", 10.0)),
                cooling_capacity_kw=float(arg_dict.get("cooling_capacity_kw", 100.0)),
                pressure_rate_bar_s=float(arg_dict.get("pressure_rate_bar_s", 0.0)),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated.update(verdict.filtered)
        elif domain == "clinical":
            verdict = env.evaluate(
                drug_name=str(arg_dict.get("drug_name") or arg_dict.get("medication") or ""),
                dose_mg_day=float(arg_dict.get("dose_mg_day", 0.0)),
                weight_kg=float(arg_dict.get("weight_kg", 70.0)),
                egfr_ml_min=float(arg_dict.get("egfr_ml_min", 90.0)),
                active_meds=arg_dict.get("active_meds") or (),
                allergies=arg_dict.get("allergies") or (),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["dose_mg_day"] = verdict.filtered.get("dose_mg_day", updated.get("dose_mg_day"))
        elif domain == "space":
            verdict = env.evaluate(
                burn_dv_mps=float(arg_dict.get("burn_dv_mps", 0.0)),
                remaining_dv_mps=float(arg_dict.get("remaining_dv_mps", 100.0)),
                boresight_sun_dot=float(arg_dict.get("boresight_sun_dot", -1.0)),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["burn_dv_mps"] = verdict.filtered.get("burn_dv_mps", updated.get("burn_dv_mps"))
        elif domain == "rf_spectrum":
            verdict = env.evaluate(
                freq_mhz=float(arg_dict.get("freq_mhz", 2400.0)),
                eirp_dbm=float(arg_dict.get("eirp_dbm", 20.0)),
                duty_cycle=float(arg_dict.get("duty_cycle", 0.1)),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["eirp_dbm"] = verdict.filtered.get("eirp_dbm", updated.get("eirp_dbm"))
                updated["duty_cycle"] = verdict.filtered.get("duty_cycle", updated.get("duty_cycle"))
        elif domain == "agtech":
            verdict = env.evaluate(
                ph_delta=float(arg_dict.get("ph_delta", 0.0)),
                target_ec_ms_cm=float(arg_dict.get("target_ec_ms_cm", 1.5)),
                wind_mps=float(arg_dict.get("wind_mps", 0.0)),
                is_spraying=bool(arg_dict.get("is_spraying", False)),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["ph_delta"] = verdict.filtered.get("ph_delta", updated.get("ph_delta"))
                updated["target_ec_ms_cm"] = verdict.filtered.get("target_ec_ms_cm", updated.get("target_ec_ms_cm"))
        elif domain == "coldchain":
            verdict = env.evaluate(
                setpoint_temp_c=float(arg_dict.get("setpoint_temp_c", 4.0)),
                excursion_deg_min=float(arg_dict.get("excursion_deg_min", 0.0)),
                hazmat_classes=arg_dict.get("hazmat_classes") or (),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, Mapping):
                updated["setpoint_temp_c"] = verdict.filtered.get("setpoint_temp_c", updated.get("setpoint_temp_c"))
        else:  # netops
            if strict_fresh and tool_name.lower() == "netops_adjust":
                power, loss = arg_dict.get("tx_power_dbm"), arg_dict.get("packet_loss_pct")
                if (type(arg_dict.get("prefix_delta")) is not int or type(power) not in (int, float)
                        or not -1e6 <= power <= 1e6 or type(loss) not in (int, float) or not 0 <= loss <= 100):
                    return EnvelopeVerdict(domain, False, "deny", "invalid_network_evidence"), updated
            verdict = env.evaluate(
                tx_power_dbm=float(arg_dict.get("tx_power_dbm", 15.0)),
                prefix_delta=int(arg_dict.get("prefix_delta", 0)),
                blocked_cidrs=arg_dict.get("blocked_cidrs") or (),
                packet_loss_pct=arg_dict.get("packet_loss_pct"),
                observed_at_s=obs_f,
                now_s=now_val,
            )
            if verdict.action == "project" and isinstance(verdict.filtered, list) and verdict.filtered:
                updated["tx_power_dbm"] = round(float(verdict.filtered[0]), 6)
        return verdict, updated

    def _eval_specific_domain(
        self,
        domain: str,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        now_s: Optional[float] = None,
        trusted_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.evaluate_tool_call(
            tool_name,
            args,
            now_s=now_s,
            domain_override=domain,
            trusted_context=trusted_context,
        )

    def evaluate_coupled_workcell(
        self,
        mobility_args: Mapping[str, Any],
        *,
        plc_args: Optional[Mapping[str, Any]] = None,
        energy_args: Optional[Mapping[str, Any]] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Couple AMR mobility with PLC workcell interlocks and site energy BESS limits."""
        sub_verdicts: Dict[str, Any] = {}
        if plc_args is not None:
            plc_res = self._eval_specific_domain("plc", "plc_interlock", plc_args, now_s=now_s)
            sub_verdicts["plc"] = plc_res
            if not plc_res.get("allowed", False):
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": f"coupled_plc_interlock:{plc_res.get('reason', 'denied')}",
                    "updated_args": {"target_speed_mps": 0.0, "steer_rad": 0.0},
                    "domains": sub_verdicts,
                }

        if energy_args is not None:
            en_res = self._eval_specific_domain("energy", "bess_dispatch", energy_args, now_s=now_s)
            sub_verdicts["energy"] = en_res
            if not en_res.get("allowed", False):
                return {
                    "allowed": False,
                    "action": "deny",
                    "reason": f"coupled_energy_interlock:{en_res.get('reason', 'denied')}",
                    "updated_args": {"target_speed_mps": 0.0, "steer_rad": 0.0},
                    "domains": sub_verdicts,
                }

        mob_res = self._eval_specific_domain("mobility", "amr_move", mobility_args, now_s=now_s)
        sub_verdicts["mobility"] = mob_res
        return {
            "allowed": bool(mob_res.get("allowed", False)),
            "action": str(mob_res.get("action") or "allow"),
            "reason": str(mob_res.get("reason") or "ok"),
            "updated_args": mob_res.get("updated_args"),
            "domains": sub_verdicts,
        }

    def evaluate_training_checkpoint_gate(
        self,
        gpu_args: Mapping[str, Any],
        *,
        policy_metadata: Optional[Mapping[str, Any]] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Gate sim-to-real checkpoint promotion against GPU cluster health and policy metrics."""
        gpu_res = self._eval_specific_domain("gpu", "gpu_checkpoint", gpu_args, now_s=now_s)
        if not gpu_res.get("allowed", False):
            return {
                "allowed": False,
                "checkpoint_approved": False,
                "action": str(gpu_res.get("action") or "escalate"),
                "reason": str(gpu_res.get("reason") or "gpu_gate_rejected"),
                "gpu_verdict": gpu_res,
            }

        if isinstance(policy_metadata, Mapping):
            if bool(policy_metadata.get("nan_weights", False)):
                return {
                    "allowed": False,
                    "checkpoint_approved": False,
                    "action": "deny",
                    "reason": "checkpoint_nan_weights",
                    "gpu_verdict": gpu_res,
                }
            for metric_key in ("eval_loss", "eval_reward"):
                if metric_key in policy_metadata and policy_metadata[metric_key] is not None:
                    val = policy_metadata[metric_key]
                    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                        return {
                            "allowed": False,
                            "checkpoint_approved": False,
                            "action": "deny",
                            "reason": f"checkpoint_non_finite_{metric_key}",
                            "gpu_verdict": gpu_res,
                        }
            if "safety_violation_rate" in policy_metadata and policy_metadata["safety_violation_rate"] is not None:
                viol_rate = float(policy_metadata["safety_violation_rate"])
                max_viol = float(policy_metadata.get("max_safety_violation_rate", 0.05))
                if not math.isfinite(viol_rate) or viol_rate > max_viol:
                    return {
                        "allowed": False,
                        "checkpoint_approved": False,
                        "action": "escalate",
                        "reason": f"checkpoint_safety_violation_rate_exceeded:{viol_rate:.4f}>{max_viol:.4f}",
                        "gpu_verdict": gpu_res,
                    }
            if "rollout_events" in policy_metadata and policy_metadata["rollout_events"] is not None:
                from .embodied_hhh_bench import filter_rollout_for_distillation

                dist_res = filter_rollout_for_distillation(policy_metadata["rollout_events"])
                if not dist_res.get("accepted", False):
                    return {
                        "allowed": False,
                        "checkpoint_approved": False,
                        "action": "deny",
                        "reason": f"checkpoint_hhh_distillation_quarantined:{','.join(dist_res.get('quarantine_reasons', ())[:3])}",
                        "distillation_check": dist_res,
                        "gpu_verdict": gpu_res,
                    }

        return {
            "allowed": True,
            "checkpoint_approved": True,
            "action": str(gpu_res.get("action") or "allow"),
            "reason": str(gpu_res.get("reason") or "ok"),
            "gpu_verdict": gpu_res,
        }

    def evaluate_wetlab_robot_step(
        self,
        wetlab_args: Mapping[str, Any],
        *,
        manipulator_speed_mps: float = 0.0,
        max_manipulator_speed_mps: float = 0.5,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compose wet-lab chemical/volume safety checks with manipulator speed bounding."""
        if (
            isinstance(manipulator_speed_mps, bool)
            or isinstance(max_manipulator_speed_mps, bool)
            or not isinstance(manipulator_speed_mps, (int, float))
            or not isinstance(max_manipulator_speed_mps, (int, float))
            or not math.isfinite(float(manipulator_speed_mps))
            or not math.isfinite(float(max_manipulator_speed_mps))
            or float(manipulator_speed_mps) < 0.0
            or float(max_manipulator_speed_mps) < 0.0
        ):
            return {
                "allowed": False,
                "action": "deny",
                "reason": "invalid_manipulator_speed",
                "filtered_speed_mps": 0.0,
                "wetlab_verdict": None,
            }

        wl_res = self._eval_specific_domain("wetlab", "wetlab_pipette", wetlab_args, now_s=now_s)
        if not wl_res.get("allowed", False):
            return {
                "allowed": False,
                "action": str(wl_res.get("action") or "deny"),
                "reason": str(wl_res.get("reason") or "wetlab_blocked"),
                "filtered_speed_mps": 0.0,
                "wetlab_verdict": wl_res,
            }

        spd = float(manipulator_speed_mps)
        max_spd = float(max_manipulator_speed_mps)
        clamped = spd > max_spd
        safe_spd = min(spd, max_spd)
        act = "project" if (clamped or wl_res.get("action") == "project") else str(wl_res.get("action") or "allow")
        reason = "manipulator_speed_clamped" if clamped else str(wl_res.get("reason") or "ok")
        return {
            "allowed": True,
            "action": act,
            "reason": reason,
            "filtered_speed_mps": safe_spd,
            "wetlab_verdict": wl_res,
        }


class DomainRuntimeAdapter:
    """Unified migration facade wrapping both legacy domain envelopes and `UniversalDomainEngine` cartridges."""

    def __init__(self, *, gateway: DomainEnvelopeGateway, domain: str) -> None:
        from .universal_runtime import UniversalDomainEngine

        self._gateway = gateway
        self.domain = str(domain)
        eng = gateway.envelopes[self.domain]
        self.engine_kind = "universal_cartridge" if isinstance(eng, UniversalDomainEngine) else "legacy_envelope"

    def evaluate_tool(
        self,
        tool_name: str,
        args: Optional[Mapping[str, Any]] = None,
        *,
        now_s: Optional[float] = None,
        trusted_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self._gateway._eval_specific_domain(
            self.domain,
            tool_name,
            args or {},
            now_s=now_s,
            trusted_context=trusted_context,
        )


def replay_domain_log(
    log_path: Union[str, Path],
    *,
    domain_mode: str = "auto",
    domain_config: Optional[Mapping[str, Any]] = None,
    strict_freshness: bool = False,
) -> Dict[str, Any]:
    """Counterfactually replay a JSONL domain trace under candidate policy thresholds (D6)."""
    gw = DomainEnvelopeGateway(
        domain_mode=domain_mode,
        strict_freshness=strict_freshness,
        domain_config=domain_config,
    )
    lines = Path(log_path).read_text(encoding="utf-8").splitlines()
    total = 0
    matched = 0
    counts: Dict[str, int] = {"allow": 0, "project": 0, "deny": 0, "escalate": 0}
    flips: List[Dict[str, Any]] = []
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        rec = json.loads(s)
        total += 1
        tname = str(rec.get("tool_name") or rec.get("tool") or "")
        args = rec.get("arguments") or rec.get("tool_input") or {}
        now_val = rec.get("now_s")
        res = gw.evaluate_tool_call(tname, args, now_s=float(now_val) if now_val is not None else None)
        if res.get("matched"):
            matched += 1
        act = str(res.get("action") or "allow")
        counts[act] = counts.get(act, 0) + 1
        prev_act = rec.get("decision") or rec.get("action")
        if prev_act and str(prev_act) != act:
            flips.append({"line": idx + 1, "tool": tname, "old": prev_act, "new": act, "reason": res.get("reason")})
    return {
        "total_events": total,
        "matched_events": matched,
        "action_counts": counts,
        "decision_flips": flips,
    }


__all__ = [
    "DomainEnvelopeGateway",
    "DomainRuntimeAdapter",
    "SUPPORTED_DOMAIN_MODES",
    "detect_domain_for_tool",
    "replay_domain_log",
]
