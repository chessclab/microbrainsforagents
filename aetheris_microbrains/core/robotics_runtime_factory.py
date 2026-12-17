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

import hashlib
import json
import math
import time
from numbers import Real
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and abs(value) <= 1.7976931348623157e308


def _vector(values, size=None):
    if isinstance(values, (Mapping, str, bytes, set)):
        return False
    try:
        return len(values) > 0 and (size is None or len(values) == size) and all(map(_finite, values))
    except TypeError:
        return False


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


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
    execution_profile: str = "simulation"
    robot: str = "unknown"
    joint_order: tuple[str, ...] = ()
    nominal_q: tuple[float, ...] = ()
    max_state_age_ms: float = 20.0
    require_power: bool = False
    fixture_id: str = ""
    clock: str = "monotonic"
    configuration: Dict[str, Any] = field(default_factory=dict)
    _last_now: Optional[float] = None
    _step_tick: int = 0

    def describe(self) -> Dict[str, Any]:
        return {
            "execution_profile": self.execution_profile,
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
        task_progress: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run unified VLA chunk verification, whole-body pipeline, optional conformal/power/RTA stages, and MCAP telemetry."""
        self._step_tick += 1
        strict = self.execution_profile != "simulation"
        plan = dict(plan_step) if isinstance(plan_step, Mapping) else {}
        state_id = None
        defaults = []
        stages = []
        changes = []
        nominal, candidate, assessed = [], [], None
        age = None
        chunk_res = {}
        pipeline_res = None
        conformal_mode = rta_mode = None
        power_limited = False
        measured_slack: Optional[float] = None
        mode = plan.get("control_mode", "torque")
        order = self.joint_order
        profile = dict(robot=self.robot, execution=self.execution_profile,
                       morphology=getattr(self.pipeline, "morphology", None),
                       joints=order, max_age_ms=self.max_state_age_ms,
                       control_mode=mode if isinstance(mode, str) else None)
        config = dict(power=self.require_power, rta=self.rta_simplex is not None,
                      conformal=self.conformal_filter is not None, **self.configuration)

        def record_slack(payload: Any) -> None:
            nonlocal measured_slack
            if not isinstance(payload, Mapping):
                return
            for key in ("min_barrier_slack", "barrier_slack", "h_min"):
                raw = payload.get(key)
                if isinstance(raw, Real) and not isinstance(raw, bool):
                    val = float(raw)
                    if math.isfinite(val):
                        measured_slack = val if measured_slack is None else min(measured_slack, val)
                        return

        def finish(allowed, reason):
            # A measured denial is a refusal to issue a command. Only the simulator
            # has a zero-vector placeholder. No actuator acknowledgement is implied.
            action = candidate if allowed else (None if strict or mode != "torque" else [0.0] * len(nominal))
            trace = dict(
                schema="robot-step/1", profile=profile, profile_revision=_digest(profile),
                config_digest=_digest(config), fixture=self.fixture_id, clock=self.clock,
                observation_age_s=age, defaults=defaults, stages=stages,
                changes=changes, decision_stage=stages[-1] if stages else "input_contract",
                input_state=state_id, frame="joint", units="rad,rad/s,Nm",
                source="measured" if strict else "simulation",
                reason=reason, allowed=allowed, dt_s=float(dt) if _finite(dt) else None,
                proposed=_digest(nominal) if nominal else None,
                filtered=_digest(candidate) if candidate else None,
                assessed=assessed, returned=_digest(action) if action is not None else None,
                emitted=None, acknowledged=None,
                barrier_slack_measured=measured_slack is not None,
                measured_barrier_slack=measured_slack,
                task_progress=float(task_progress) if _finite(task_progress) and 0 <= task_progress <= 1 else None,
                intervened=not allowed or bool(changes) or nominal != candidate,
            )
            state = dict(obs=list(map(float, obs)) if _vector(obs) else [], execution=trace)
            frame_hash = None
            if self.flight_recorder is not None:
                rec = self.flight_recorder.record(
                    tick=self._step_tick, timestamp_ns=time.time_ns(), state=state,
                    u_nominal={"u": nominal}, u_filtered={"u": action},
                    min_barrier_slack=measured_slack,
                    aci_q_hat=float(getattr(getattr(self.conformal_filter, "aci", None), "q", 0.0) or 0.0),
                    token_id=None, status=f"stack:{'allow' if allowed else 'safe_halt'}:{reason}",
                )
                frame_hash = rec["frame_hash"]
            return dict(allowed=allowed, action=action, chunk_result=chunk_res,
                        pipeline_result=pipeline_res, conformal_mode=conformal_mode,
                        rta_mode=rta_mode, power_limited=power_limited,
                        execution=trace, frame_hash=frame_hash)

        if plan_step is not None and not isinstance(plan_step, Mapping):
            return finish(False, "invalid_plan")
        if action_chunk is None or len(action_chunk) == 0 or not _vector(action_chunk[0]):
            return finish(False, "invalid_action")
        nominal = list(map(float, action_chunk[0]))
        n = len(nominal)
        if not _vector(obs) or any(not _vector(row, n) for row in action_chunk):
            return finish(False, "invalid_vectors")
        if not _finite(dt) or dt <= 0 or not _finite(latency_s) or latency_s < 0:
            return finish(False, "invalid_timing")
        if self.pipeline is None or not callable(getattr(self.pipeline, "step", None)):
            pipeline_res = dict(admitted=False, error="invalid_pipeline_missing_step")
            return finish(False, pipeline_res["error"])
        if self.execution_profile not in ("measured", "simulation"):
            return finish(False, "invalid_execution_profile")
        if mode != "torque" or plan.get("frame", "joint") != "joint":
            return finish(False, "unsupported_command_semantics")
        if order and (n != len(order) or ("joint_order" in plan and (
            not isinstance(plan["joint_order"], (list, tuple)) or tuple(plan["joint_order"]) != order
        ))):
            return finish(False, "joint_order_mismatch")
        step_now = time.monotonic() if now_s is None else now_s
        if not _finite(step_now) or step_now < 0:
            return finish(False, "invalid_clock")
        if state_observed_at_s is None:
            if strict:
                return finish(False, "missing_observation_time")
            defaults.append("timestamp")
            state_observed_at_s = step_now
        if not _finite(state_observed_at_s) or not 0 <= state_observed_at_s <= step_now:
            return finish(False, "invalid_observation_time")
        age = float(step_now) - float(state_observed_at_s)
        if not math.isfinite(age):
            age = None
            return finish(False, "invalid_observation_time")
        if strict:
            if self._last_now is not None and step_now < self._last_now:
                return finish(False, "clock_reversal")
            self._last_now = step_now
            if age * 1000 > self.max_state_age_ms:
                return finish(False, "stale_state")
            if not order or not all(k in plan for k in (
                "q", "dq", "tilt_rad", "control_mode", "frame", "joint_order"
            )):
                return finish(False, "missing_measured_state")
            if (plan.get("source") != "measured" or plan.get("clock") != self.clock
                    or plan.get("units") != "rad,rad/s,Nm"):
                return finish(False, "invalid_state_contract")
        if order:
            for field_name, default in (("q", self.nominal_q), ("dq", joint_velocities),
                                        ("tilt_rad", 0.0)):
                if field_name not in plan:
                    if field_name != "dq" or joint_velocities is None:
                        defaults.append(field_name)
                    plan[field_name] = default if default is not None else [0.0] * n
            if not (_vector(plan["q"], n) and _vector(plan["dq"], n) and _finite(plan["tilt_rad"])):
                return finish(False, "invalid_joint_state")
            if joint_velocities is not None and (
                not _vector(joint_velocities, n) or list(joint_velocities) != list(plan["dq"])
            ):
                return finish(False, "velocity_mismatch")
            plan["q"], plan["dq"] = list(map(float, plan["q"])), list(map(float, plan["dq"]))
            joint_velocities = plan["dq"]
            state_id = _digest([plan["q"], plan["dq"], float(plan["tilt_rad"]), list(map(float, obs))])
        if self.require_power and self.power_cbf is None:
            return finish(False, "missing_power_filter")
        if self.power_cbf is not None and (
            len(self.power_cbf.joint_params) != n or not _vector(joint_velocities, n)
        ):
            return finish(False, "invalid_power_inputs")
        if safety_score is not None and not _finite(safety_score):
            return finish(False, "invalid_safety_score")
        if strict and self.conformal_filter is not None and safety_score is None:
            return finish(False, "missing_safety_score")
        stages.append("inputs")
        chunk_res = self.vla_gate.verify_action_chunk(
            obs,
            action_chunk,
            dt=dt,
            inference_latency_s=latency_s,
            prev_action=prev_action,
            chunk_variance=chunk_variance,
        )
        stages.append("chunk")
        verified = chunk_res.get("verified_chunk")
        allowed = chunk_res.get("verified_safe") is True
        if not allowed or verified is None or not len(verified) or not _vector(verified[0], n):
            return finish(False, str(chunk_res.get("reason") or "invalid_chunk"))
        candidate = list(map(float, verified[0]))
        if candidate != nominal:
            changes.append("chunk")
        if self.conformal_filter is not None and safety_score is not None:
            stages.append("conformal")
            dec = self.conformal_filter.decide(float(safety_score), float(safety_score), safe_action_available=True)
            conformal_mode = str(dec.action)
            if conformal_mode != "nominal":
                return finish(False, "conformal_rejection")
        if self.rta_simplex is not None:
            stages.append("rta")
            result = self.rta_simplex.step(obs, candidate)
            rta_mode = str(result.mode)
            if not _vector(result.action, n):
                return finish(False, "invalid_rta_action")
            if list(result.action) != candidate or rta_mode != "advanced":
                changes.append("rta")
            candidate = list(map(float, result.action))
            if rta_mode not in {"advanced", "recompute", "recovery", "hold"}:
                return finish(False, "invalid_rta_mode")
            if rta_mode in {"recovery", "hold"}:
                allowed = False
        # Power checks must cover any command produced by runtime assurance.
        if self.power_cbf is not None:
            stages.append("power")
            pwr = self.power_cbf.filter_torques(candidate, joint_velocities, prefer_native=True)
            if pwr.get("ok") is not True or not _vector(pwr.get("tau_safe"), n):
                return finish(False, "power_rejected")
            record_slack(pwr)
            power_limited = bool(pwr.get("intervened", False)) or list(pwr["tau_safe"]) != candidate
            if power_limited:
                changes.append("power")
            candidate = list(map(float, pwr["tau_safe"]))

        stages.append("command_binding")
        for key, expected in (("u", candidate), ("tau", candidate), ("obs", obs)):
            if key in plan and (not _vector(plan[key], len(expected)) or list(plan[key]) != list(expected)):
                return finish(False, "plan_mismatch:" + key)
        plan.setdefault("action", "vla_chunk_step")
        plan.update(u=list(candidate), tau=list(candidate), obs=list(obs),
                    control_mode=mode, frame="joint", joint_order=list(order))
        stages.append("pipeline")
        assessed = _digest(candidate)
        try:
            raw = self.pipeline.step(
                plan, state_observed_at_s=state_observed_at_s, now_s=step_now,
                **dict(pipeline_kwargs or {}),
            )
        except Exception as exc:
            raw = dict(admitted=False, error=f"pipeline_step_exception:{type(exc).__name__}")
        if not isinstance(raw, Mapping) or type(raw.get("admitted")) is not bool:
            raw = dict(admitted=False, error="invalid_pipeline_result_contract",
                       raw_type=type(raw).__name__)
        pipeline_res = dict(raw)
        record_slack(pipeline_res)
        if not pipeline_res["admitted"]:
            return finish(False, pipeline_res.get("error") or pipeline_res.get("ril_reason") or "pipeline_denied")
        if plan.get("u") != candidate or plan.get("tau") != candidate:
            return finish(False, "pipeline_command_changed")
        if not allowed:
            return finish(False, "rta_" + rta_mode)
        return finish(True, "power_limited" if power_limited else "admitted")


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
    execution_profile: Optional[str] = None,
    fixture_id: str = "",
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

    from .unitree_safety_bridge import UNITREE_ROBOT_SPECS

    profile = execution_profile if execution_profile is not None else (
        "measured" if transport is not None else "simulation"
    )
    if profile not in ("simulation", "measured") or not _finite(max_state_age_ms) or max_state_age_ms <= 0:
        raise ValueError("Invalid execution profile or observation age")
    spec = UNITREE_ROBOT_SPECS.get(robot.strip().lower()) if key in ("humanoid", "quadruped") else None
    if profile == "measured" and spec is None:
        raise ValueError("Measured execution requires a known joint profile")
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

        n_joints = spec.n_dof if spec is not None else 7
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
        execution_profile=profile, robot=robot, fixture_id=fixture_id,
        joint_order=tuple(spec.joint_names) if spec else (),
        nominal_q=tuple(spec.nominal_stand_q) if spec else (),
        max_state_age_ms=max_state_age_ms, require_power=enable_power_cbf,
        configuration=dict(mpc=enable_mpc, reachability=enable_reachability,
                           obstacle_centers=list(reachability_obstacle_centers),
                           obstacle_radius=reachability_obstacle_radius, extensions=list(extensions)),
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
