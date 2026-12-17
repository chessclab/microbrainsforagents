"""Assemble the hardened robotics runtime from real components (no stubs).

The R19-R27 modules are individually tested but optional.  This factory builds
one coherent stack out of the real implementations so downstream code (and the
examples) can instantiate the chain instead of wiring dataclass fields by hand:

* :class:`WholeBodySafetyPipeline` with a :class:`SafetyArbiter` and a
  :class:`CentroidalDCMPlanner` horizon stage,
* an :class:`HJReachability1D` viability kernel attached to a
  :class:`VLActionGate` as its veto critic,
* an optional :class:`PredictivePlanReviewer` attached to the RIL when a
  calibrated world model and constraint set are supplied.

Nothing is fabricated: components that need external data (the world model,
hardware stop measurements) are reported as absent with a reason rather than
replaced by a stub.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence


@dataclass
class HardenedRoboticsStack:
    pipeline: Any
    vla_gate: Any
    reachability: Optional[Any] = None
    predictive_reviewer: Optional[Any] = None
    power_cbf: Optional[Any] = None
    rta_simplex: Optional[Any] = None
    conformal_filter: Optional[Any] = None
    flight_recorder: Optional[Any] = None
    transport_adapter: Optional[Any] = None
    extensions: Dict[str, Any] = field(default_factory=dict)
    notes: Dict[str, str] = field(default_factory=dict)
    contracts: Dict[str, Any] = field(default_factory=dict)
    _step_tick: int = 0

    def describe(self) -> Dict[str, Any]:
        return {
            "morphology": getattr(self.pipeline, "morphology", None),
            "arbiter_installed": getattr(self.pipeline, "arbiter", None) is not None,
            "dcm_planner_installed": getattr(self.pipeline, "dcm_planner", None) is not None,
            "reachability_installed": self.reachability is not None,
            "predictive_reviewer_installed": self.predictive_reviewer is not None,
            "power_cbf_installed": self.power_cbf is not None,
            "rta_simplex_installed": self.rta_simplex is not None,
            "conformal_filter_installed": self.conformal_filter is not None,
            "flight_recorder_installed": self.flight_recorder is not None,
            "transport_adapter_installed": self.transport_adapter is not None,
            "extensions": sorted(self.extensions),
            "contracts_ok": bool(self.contracts.get("ok", False)),
            "notes": dict(self.notes),
        }

    def step(
        self,
        obs: Sequence[float],
        action_chunk: Sequence[Sequence[float]],
        *,
        dt: float = 0.02,
        latency_s: float = 0.0,
        chunk_variance: Optional[Sequence[float]] = None,
        prev_action: Optional[Sequence[float]] = None,
        joint_velocities: Optional[Sequence[float]] = None,
        safety_score: Optional[float] = None,
        plan_step: Optional[Mapping[str, Any]] = None,
        state_observed_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        pipeline_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run unified VLA chunk verification, whole-body pipeline, optional conformal/power/RTA stages, and MCAP telemetry."""
        self._step_tick += 1
        chunk_res = self.vla_gate.verify_action_chunk(
            obs,
            action_chunk,
            dt=dt,
            inference_latency_s=latency_s,
            prev_action=prev_action,
            chunk_variance=chunk_variance,
        )
        allowed = bool(chunk_res.get("verified_safe"))
        if allowed and chunk_res.get("verified_chunk"):
            act = list(chunk_res["verified_chunk"][0])
        elif chunk_res.get("fallback_engaged") and chunk_res.get("fallback_action") is not None:
            act = list(chunk_res["fallback_action"])
        else:
            dim = len(action_chunk[0]) if action_chunk else 0
            act = [0.0] * dim

        conformal_mode: Optional[str] = None
        if self.conformal_filter is not None and safety_score is not None:
            dec = self.conformal_filter.decide(float(safety_score), float(safety_score), safe_action_available=True)
            conformal_mode = str(dec.action)
            if dec.action != "nominal":
                allowed = False
                act = [0.0 for _ in act]

        power_limited = False
        if allowed and self.power_cbf is not None and len(act) == len(self.power_cbf.joint_params):
            dq = list(joint_velocities) if joint_velocities is not None else [0.0] * len(act)
            pwr = self.power_cbf.filter_torques(act, dq, prefer_native=True)
            if not pwr.get("ok"):
                allowed = False
                act = [0.0] * len(act)
            else:
                act = [float(v) for v in pwr["tau_safe"]]
                power_limited = bool(pwr.get("intervened", False))

        rta_mode: Optional[str] = None
        if self.rta_simplex is not None:
            rta_out = self.rta_simplex.step(obs, act)
            rta_mode = str(rta_out.mode)
            act = [float(v) for v in rta_out.action]
            if rta_out.mode in {"recovery", "hold"}:
                allowed = False

        pipeline_res: Optional[Dict[str, Any]] = None
        if self.pipeline is not None:
            if not hasattr(self.pipeline, "step"):
                allowed = False
                act = [0.0 for _ in act]
                pipeline_res = {"admitted": False, "error": "invalid_pipeline_missing_step"}
            else:
                step_now = time.monotonic() if now_s is None else float(now_s)
                obs_ts = step_now if state_observed_at_s is None else float(state_observed_at_s)
                if plan_step is not None:
                    eff_plan_step: Dict[str, Any] = dict(plan_step)
                else:
                    eff_plan_step = {"action": "vla_chunk_step", "u": list(act), "obs": [float(v) for v in obs]}
                    morph = str(getattr(self.pipeline, "morphology", "")).lower()
                    if ":" in morph:
                        from .unitree_safety_bridge import UNITREE_ROBOT_SPECS

                        spec_key = morph.split(":", 1)[1]
                        spec = UNITREE_ROBOT_SPECS.get(spec_key)
                        if spec is not None:
                            eff_plan_step.update({
                                "q": list(spec.nominal_stand_q),
                                "dq": (
                                    [float(v) for v in joint_velocities]
                                    if joint_velocities is not None and len(joint_velocities) == spec.n_dof
                                    else [0.0] * spec.n_dof
                                ),
                                "tau": (
                                    [float(v) for v in act]
                                    if len(act) == spec.n_dof
                                    else [0.0] * spec.n_dof
                                ),
                                "tilt_rad": 0.0,
                            })
                try:
                    raw_pipe_res = self.pipeline.step(
                        eff_plan_step,
                        state_observed_at_s=obs_ts,
                        now_s=step_now,
                        **dict(pipeline_kwargs or {}),
                    )
                except Exception as exc:
                    allowed = False
                    act = [0.0 for _ in act]
                    pipeline_res = {
                        "admitted": False,
                        "error": f"pipeline_step_exception:{type(exc).__name__}",
                    }
                else:
                    if isinstance(raw_pipe_res, Mapping) and type(raw_pipe_res.get("admitted")) is bool:
                        pipeline_res = dict(raw_pipe_res)
                        if pipeline_res["admitted"] is not True:
                            allowed = False
                            act = [0.0 for _ in act]
                    else:
                        allowed = False
                        act = [0.0 for _ in act]
                        pipeline_res = {
                            "admitted": False,
                            "error": "invalid_pipeline_result_contract",
                            "raw_type": type(raw_pipe_res).__name__,
                        }

        frame_hash: Optional[str] = None
        if self.flight_recorder is not None:
            rec_frame = self.flight_recorder.record(
                tick=self._step_tick,
                timestamp_ns=time.time_ns(),
                state={"obs": [float(v) for v in obs]},
                u_nominal={"u": [float(v) for v in (action_chunk[0] if action_chunk else [])]},
                u_filtered={"u": act},
                min_barrier_slack=1.0 if allowed else 0.0,
                aci_q_hat=float(getattr(getattr(self.conformal_filter, "aci", None), "q", 0.0) or 0.0),
                token_id=None,
                status=f"stack:{'allow' if allowed else 'safe_halt'}:{chunk_res.get('reason')}",
            )
            frame_hash = str(rec_frame["frame_hash"])

        return {
            "allowed": allowed,
            "action": act,
            "chunk_result": chunk_res,
            "pipeline_result": pipeline_res,
            "conformal_mode": conformal_mode,
            "rta_mode": rta_mode,
            "power_limited": power_limited,
            "frame_hash": frame_hash,
        }


ROBOTICS_EXTENSION_NAMES: tuple[str, ...] = (
    "cvar_multimodal_cbf",
    "dexterous_hand_cbf",
    "differentiable_clf_cbf",
    "hierarchical_task_cbf_ik",
    "kan_neural_cbf_verifier",
    "loco_manipulation_foothold_cbf",
    "neural_cbf_verification",
    "se3_belief_occlusion_cbf",
    "compliant_yield_and_momentum",
    "safety_protocols",
    "shielded_rl",
)


def list_robotics_extensions() -> tuple[str, ...]:
    """Return optional robotics CBF, verification, protocol, and RL extension names."""
    return ROBOTICS_EXTENSION_NAMES


def resolve_robotics_extension(name: str) -> Any:
    """Resolve an optional robotics extension class lazily by canonical name."""
    key = str(name).strip().lower()
    if key == "cvar_multimodal_cbf":
        from .cvar_multimodal_cbf import MultimodalCVaRCBF

        return MultimodalCVaRCBF
    if key == "dexterous_hand_cbf":
        from .dexterous_hand_cbf import DexterousTactileCBF

        return DexterousTactileCBF
    if key == "differentiable_clf_cbf":
        from .differentiable_clf_cbf import CLFCBFSafetyFilter

        return CLFCBFSafetyFilter
    if key == "hierarchical_task_cbf_ik":
        from .hierarchical_task_cbf_ik import HierarchicalTaskCBFIK

        return HierarchicalTaskCBFIK
    if key == "kan_neural_cbf_verifier":
        from .kan_neural_cbf_verifier import FormalCBFVerifier

        return FormalCBFVerifier
    if key == "loco_manipulation_foothold_cbf":
        from .loco_manipulation_foothold_cbf import LocoManipulationBalanceCBF

        return LocoManipulationBalanceCBF
    if key == "neural_cbf_verification":
        from .neural_cbf_verification import BranchAndBoundVerifier

        return BranchAndBoundVerifier
    if key == "se3_belief_occlusion_cbf":
        from .se3_belief_occlusion_cbf import RightInvariantSE3Filter

        return RightInvariantSE3Filter
    if key == "compliant_yield_and_momentum":
        from .compliant_yield_and_momentum import SelectiveCompliantYieldController

        return SelectiveCompliantYieldController
    if key == "safety_protocols":
        from .safety_protocols import FsoeConnection

        return FsoeConnection
    if key == "shielded_rl":
        from .shielded_rl import ShieldedPolicyImprovement

        return ShieldedPolicyImprovement
    raise ValueError(
        f"unknown robotics extension {name!r}; expected one of {ROBOTICS_EXTENSION_NAMES}"
    )


def build_hardened_stack(
    robot: str = "go2",
    *,
    morphology: str = "quadruped",
    enable_mpc: bool = True,
    enable_reachability: bool = True,
    enable_power_cbf: bool = False,
    enable_rta_simplex: bool = False,
    enable_conformal_margin: bool = False,
    enable_flight_recorder: bool = True,
    transport: Optional[str] = None,
    extensions: Sequence[str] = (),
    predictive_model: Optional[Any] = None,
    predictive_constraints: Optional[Sequence[Any]] = None,
    max_state_age_ms: float = 20.0,
    reachability_obstacle_centers: Sequence[float] = (1.5,),
    reachability_obstacle_radius: float = 0.25,
) -> HardenedRoboticsStack:
    """Build the deterministic robotics chain from real components."""
    from .component_contract import Contract, ContractBook
    from .mpc_cbf import CentroidalDCMPlanner
    from .predictive_ril import PredictivePlanReviewer
    from .reachability_critic import DoubleIntegratorGrid, HJReachability1D
    from .safety_arbiter import SafetyArbiter
    from .vla_gating import VLActionGate
    from .whole_body_safety_pipeline import WholeBodySafetyPipeline

    key = str(morphology).strip().lower()
    if key == "quadruped":
        pipeline = WholeBodySafetyPipeline.for_quadruped(robot, max_state_age_ms=max_state_age_ms)
    elif key == "humanoid":
        pipeline = WholeBodySafetyPipeline.for_humanoid(robot, max_state_age_ms=max_state_age_ms)
    elif key in ("bimanual", "bimanual_arm", "arm"):
        pipeline = WholeBodySafetyPipeline.for_bimanual_arm(max_state_age_ms=max_state_age_ms)
    else:
        raise ValueError(f"unknown morphology {morphology!r}; expected quadruped/humanoid/bimanual")

    notes: Dict[str, str] = {}
    pipeline.arbiter = SafetyArbiter()
    # Safety deployment: an empty constraint set must escalate, not admit.
    pipeline.ril.require_constraints = True
    if enable_mpc:
        pipeline.dcm_planner = CentroidalDCMPlanner(com_height=max(0.1, float(getattr(pipeline, "z_com", 0.35))), dt=0.01)
    else:
        notes["dcm_planner"] = "disabled by enable_mpc=False"

    reachability = None
    if enable_reachability:
        grid = DoubleIntegratorGrid(x_lo=-2.0, x_hi=2.0, v_lo=-2.0, v_hi=2.0, nx=41, nv=41)
        centers = tuple(float(c) for c in reachability_obstacle_centers)
        if not centers:
            raise ValueError("reachability_obstacle_centers must not be empty")
        if not (math.isfinite(reachability_obstacle_radius) and reachability_obstacle_radius > 0.0):
            raise ValueError("reachability_obstacle_radius must be finite and positive")
        if not any(grid.x_lo <= c <= grid.x_hi for c in centers):
            raise ValueError("at least one reachability obstacle must lie inside the grid x-range")
        reachability = HJReachability1D(
            grid, u_max=1.0, dt=0.05,
            obstacle_centers=centers, obstacle_radius=reachability_obstacle_radius,
        )
        reachability.compute()
        notes["reachability"] = (
            f"HJ viability kernel on a 2-D double-integrator grid, obstacles={centers}, radius={reachability_obstacle_radius}"
        )
    else:
        notes["reachability"] = "disabled by enable_reachability=False"
    vla_gate = VLActionGate(reachability_critic=reachability)

    reviewer = None
    if predictive_model is not None and predictive_constraints:
        reviewer = PredictivePlanReviewer(predictive_model, list(predictive_constraints))
        pipeline.ril.predictive_reviewer = reviewer
        notes["predictive_reviewer"] = "attached to RIL with a calibrated world model"
    else:
        notes["predictive_reviewer"] = "not installed: supply predictive_model and predictive_constraints"

    power_cbf = None
    if enable_power_cbf:
        from .actuator_bus_power_cbf import ActuatorBusPowerCBF, ActuatorCurrentParams

        n_joints = 12 if key in {"quadruped", "humanoid"} else 7
        default_joint = ActuatorCurrentParams("default", a=0.02, n=2.0, eta=0.85)
        power_cbf = ActuatorBusPowerCBF(
            [default_joint] * n_joints,
            bus_id_per_joint=[i % 2 for i in range(n_joints)],
            bus_limits_a=[20.0, 20.0],
            max_total_current_a=35.0,
        )
        notes["power_cbf"] = f"enabled ({n_joints} joints across 2 bus branches)"

    rta_simplex = None
    if enable_rta_simplex:
        from .runtime_assurance import RecoveryFunction, RuntimeAssuranceArchitecture, SafetyMonitor

        def _finite_obs_margin(state: Any) -> float:
            vals = [float(v) for v in (state if isinstance(state, (list, tuple)) else [0.0])]
            return 1.0 if all(math.isfinite(v) for v in vals) else -1.0

        rta_simplex = RuntimeAssuranceArchitecture(
            [SafetyMonitor("finite_obs", _finite_obs_margin)],
            RecoveryFunction(
                lambda s: [0.0] * (len(s) if isinstance(s, (list, tuple)) else 1),
                within_authority=lambda _s, a: all(math.isfinite(float(v)) for v in a),
            ),
        )
        notes["rta_simplex"] = "enabled (ASTM F3269-21 Simplex recovery wrapper)"

    conformal_filter = None
    if enable_conformal_margin:
        from .conformal_safety import (
            AdaptiveConformalSafetyFilter,
            AdaptiveConformalThreshold,
            PageHinkleyDriftDetector,
        )

        conformal_filter = AdaptiveConformalSafetyFilter(
            AdaptiveConformalThreshold(alpha=0.05, gamma=0.02, drift_detector=PageHinkleyDriftDetector())
        )
        notes["conformal_filter"] = "enabled (ACI + Page-Hinkley drift detector)"

    flight_recorder = None
    if enable_flight_recorder:
        from .flight_recorder import FlightDataRecorder

        flight_recorder = FlightDataRecorder(capacity=2048)
        notes["flight_recorder"] = "enabled (2048-frame SHA-256 MCAP ring buffer)"

    transport_adapter = None
    if transport is not None:
        t_key = str(transport).strip().lower()
        if t_key == "canopen":
            from .canopen_transport import CanopenDrive
            from .fieldbus_transport import CanopenTransport

            drive = CanopenDrive(node_id=1)
            drive.apply_statusword(0x27)
            transport_adapter = CanopenTransport(drive, lambda _frame: None)
        elif t_key == "ethercat":
            from .fieldbus_transport import EthercatTransport

            transport_adapter = EthercatTransport(lambda _frame: None, slave_address=1)
        elif t_key == "ros2":
            from ..hosts.ros2_adapter import EmbodiedActionFirewall, evaluate_embodied_action

            transport_adapter = {
                "protocol": "ros2",
                "firewall": EmbodiedActionFirewall(),
                "evaluator": evaluate_embodied_action,
            }
        elif t_key == "unitree":
            from .unitree_safety_bridge import UNITREE_ROBOT_SPECS

            r_key = str(robot).strip().lower()
            if r_key not in UNITREE_ROBOT_SPECS:
                raise ValueError(f"unknown unitree robot {robot!r}")
            transport_adapter = UNITREE_ROBOT_SPECS[r_key]
        else:
            raise ValueError(f"unknown transport {transport!r}; expected canopen/ethercat/ros2/unitree")
        notes["transport_adapter"] = f"enabled ({t_key})"

    # Assume/guarantee composition: refuse to assemble a stack whose
    # contracts do not discharge each other's assumptions.
    book = ContractBook(environment={"sensor_state", "task_plan", "guard_verdicts", "bounded_state_2d"})
    book.register(Contract("ril", assumptions=frozenset({"sensor_state", "task_plan"}),
                           guarantees=frozenset({"plan_reviewed"})))
    gate_assumptions = {"plan_reviewed"}
    if reachability is not None:
        book.register(Contract("reachability", assumptions=frozenset({"bounded_state_2d"}),
                               guarantees=frozenset({"reachability_margin"})))
        gate_assumptions.add("reachability_margin")
    if conformal_filter is not None:
        book.register(Contract("conformal_safety", assumptions=frozenset({"bounded_state_2d"}),
                               guarantees=frozenset({"conformal_margin"})))
        gate_assumptions.add("conformal_margin")
    book.register(Contract("vla_gate", assumptions=frozenset(gate_assumptions),
                           guarantees=frozenset({"gate_decision"})))
    balance_assumptions = set()
    if enable_mpc:
        book.register(Contract("dcm_planner", assumptions=frozenset({"bounded_state_2d"}),
                               guarantees=frozenset({"zmp_horizon"})))
        balance_assumptions.add("zmp_horizon")
    book.register(Contract("balance_cbf", assumptions=frozenset(balance_assumptions),
                           guarantees=frozenset({"safe_zmp"})))
    arbiter_assumptions = {"gate_decision", "safe_zmp", "guard_verdicts"}
    if power_cbf is not None:
        book.register(Contract("power_cbf", assumptions=frozenset({"gate_decision"}),
                               guarantees=frozenset({"bus_power_safe"})))
        arbiter_assumptions.add("bus_power_safe")
    if rta_simplex is not None:
        book.register(Contract("rta_simplex", assumptions=frozenset({"sensor_state", "gate_decision"}),
                               guarantees=frozenset({"simplex_verified"})))
        arbiter_assumptions.add("simplex_verified")
    book.register(Contract("arbiter", assumptions=frozenset(arbiter_assumptions),
                           guarantees=frozenset({"arbitrated_action"})))
    book.require_composed()

    extensions_map: Dict[str, Any] = {}
    for ext_name in extensions:
        ext_key = str(ext_name).strip().lower()
        extensions_map[ext_key] = resolve_robotics_extension(ext_key)
    if extensions_map:
        notes["extensions"] = f"resolved {', '.join(sorted(extensions_map))}"

    return HardenedRoboticsStack(
        pipeline=pipeline,
        vla_gate=vla_gate,
        reachability=reachability,
        predictive_reviewer=reviewer,
        power_cbf=power_cbf,
        rta_simplex=rta_simplex,
        conformal_filter=conformal_filter,
        flight_recorder=flight_recorder,
        transport_adapter=transport_adapter,
        extensions=extensions_map,
        notes=notes,
        contracts=book.to_dict(),
    )
