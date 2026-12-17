"""Composable Whole-Body Robotics Safety Pipeline (R4/R7/R13 lab orchestrator).

Composes the specialized lab CBFs into turnkey morphological pipelines:
  - ``WholeBodySafetyPipeline.for_quadruped("go2")``
  - ``WholeBodySafetyPipeline.for_humanoid("g1_29dof")``
  - ``WholeBodySafetyPipeline.for_bimanual_arm()``

Wires online payload inertial identification (`PhysicalPayloadIdentifier`),
legged ZMP/DCM support-polygon CBF (`SupportPolygonBalanceCBF`) with dynamic
swing/stance contact switching (`update_stance_feet`), floating-base Euler-Lagrange
dynamics (`FloatingBaseDynamicsAdapter`), bimanual cooperative grasp CBF
(`CooperativeWrenchCBF`), virtual energy tank passivity
(`EnergyTankPassivityFilter`), and `RoboticsIntelligenceLayer` plan/freshness
admission into one unified `step(...)` interface.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .bimanual_grasp_cbf import CooperativeWrenchCBF
from .hybrid_contact_passivity import EnergyTankPassivityFilter
from .legged_centroidal_cbf import SupportPolygonBalanceCBF
from .online_inertial_sysid import PhysicalPayloadIdentifier
from .robotics_intelligence_layer import (
    RoboticsIntelligenceLayer,
    braking_tube_obstacle_check,
)
from .urdf_spatial_kinematics import hat_so3


def _rot_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """SO(3) rotation matrix R_z(yaw) @ R_y(pitch) @ R_x(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _rot_quat_xyzw(quat: Sequence[float]) -> np.ndarray:
    """SO(3) rotation matrix from unit quaternion [qx, qy, qz, qw]."""
    q = np.asarray(quat, dtype=np.float64).flatten()
    n = float(np.linalg.norm(q))
    if n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = q / n
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


class FloatingBaseDynamicsAdapter:
    """6-DoF floating-base + joint dynamics adapter for whole-body torque feasibility.

    Wraps an optional external callback ``(q, dq) -> (M, C_q_dot, g, J_contact)``
    (e.g. from Pinocchio or MuJoCo), or provides a deterministic analytical
    6-DoF floating-base + joint Euler-Lagrange model:

        M(q) = block_diag(m * I_3, I_base(q), diag(I_j))
        tau  = M(q) * qdd + C(q, dq) + g(q) - J_contact(q)^T f_contact
    """

    def __init__(
        self,
        n_joints: int = 12,
        *,
        base_mass_kg: float = 15.0,
        base_inertia_diag: Sequence[float] = (0.25, 0.35, 0.30),
        joint_inertias: Optional[Sequence[float]] = None,
        z_com: float = 0.35,
        gravity: float = 9.81,
        dynamics_fn: Optional[
            Callable[[np.ndarray, np.ndarray], Tuple[Any, Any, Any, Any]]
        ] = None,
        tau_max: Optional[Union[float, Sequence[float]]] = None,
    ) -> None:
        if int(n_joints) < 0:
            raise ValueError(f"n_joints must be non-negative, got {n_joints}")
        self.n_joints = int(n_joints)
        self.nv = 6 + self.n_joints
        self.base_mass_kg = max(1e-3, float(base_mass_kg))
        base_i = np.asarray(base_inertia_diag, dtype=np.float64).flatten()
        if base_i.shape[0] != 3 or np.any(base_i <= 0.0):
            raise ValueError("base_inertia_diag must have 3 strictly positive entries")
        self.base_inertia_diag = base_i
        if joint_inertias is None:
            self.joint_inertias = np.full(self.n_joints, 0.05, dtype=np.float64)
        else:
            ji = np.asarray(joint_inertias, dtype=np.float64).flatten()
            if ji.shape[0] != self.n_joints or np.any(ji <= 0.0):
                raise ValueError(f"joint_inertias must have length {self.n_joints} with positive values")
            self.joint_inertias = ji
        self.z_com = max(0.05, float(z_com))
        self.gravity = max(0.0, float(gravity))
        self.dynamics_fn = dynamics_fn
        self.tau_max = tau_max

    def _normalize_q_dq(
        self, q: Sequence[float], dq: Sequence[float]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_raw = np.asarray(q, dtype=np.float64).flatten()
        dq_raw = np.asarray(dq, dtype=np.float64).flatten()

        if q_raw.shape[0] == self.n_joints:
            R_base = np.eye(3, dtype=np.float64)
            q_joints = q_raw
            q_full = np.concatenate([np.array([0.0, 0.0, self.z_com, 0.0, 0.0, 0.0]), q_joints])
        elif q_raw.shape[0] == 6 + self.n_joints:
            R_base = _rot_zyx(float(q_raw[3]), float(q_raw[4]), float(q_raw[5]))
            q_joints = q_raw[6:]
            q_full = q_raw
        elif q_raw.shape[0] == 7 + self.n_joints:
            R_base = _rot_quat_xyzw(q_raw[3:7])
            q_joints = q_raw[7:]
            q_full = q_raw
        else:
            raise ValueError(
                f"Expected q length {self.n_joints}, {6 + self.n_joints}, or {7 + self.n_joints}; "
                f"got {q_raw.shape[0]}"
            )

        if dq_raw.shape[0] == self.n_joints:
            dq_full = np.concatenate([np.zeros(6, dtype=np.float64), dq_raw])
        elif dq_raw.shape[0] == self.nv:
            dq_full = dq_raw
        else:
            raise ValueError(
                f"Expected dq length {self.n_joints} or {self.nv}; got {dq_raw.shape[0]}"
            )

        return q_full, dq_full, R_base, q_joints

    def get_dynamics(
        self,
        q: Sequence[float],
        dq: Sequence[float],
        *,
        active_feet: Optional[Sequence[Sequence[float]]] = None,
        n_contacts: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(M, C_q_dot, g, J_contact)`` for state ``(q, dq)``."""
        if self.dynamics_fn is not None:
            q_arr = np.asarray(q, dtype=np.float64).flatten()
            dq_arr = np.asarray(dq, dtype=np.float64).flatten()
            M_raw, C_raw, g_raw, J_raw = self.dynamics_fn(q_arr, dq_arr)
            M = np.asarray(M_raw, dtype=np.float64)
            if M.ndim != 2 or M.shape[0] != M.shape[1]:
                raise ValueError(f"Callback M must be square, got shape {M.shape}")
            nv = M.shape[0]
            C_arr = np.asarray(C_raw, dtype=np.float64)
            if C_arr.ndim == 2:
                C_q_dot = C_arr @ dq_arr[:nv]
            else:
                C_q_dot = C_arr.flatten()
            g_vec = np.asarray(g_raw, dtype=np.float64).flatten()
            J_mat = np.asarray(J_raw, dtype=np.float64)
            if J_mat.size == 0:
                J_mat = np.zeros((0, nv), dtype=np.float64)
            elif J_mat.ndim == 1:
                J_mat = J_mat.reshape(1, nv)
            if C_q_dot.shape[0] != nv or g_vec.shape[0] != nv or J_mat.shape[1] != nv:
                raise ValueError("Inconsistent callback dynamics shapes")
            return M, C_q_dot, g_vec, J_mat

        _q_full, dq_full, R_base, q_joints = self._normalize_q_dq(q, dq)
        I_base_world = R_base @ np.diag(self.base_inertia_diag) @ R_base.T

        M = np.zeros((self.nv, self.nv), dtype=np.float64)
        M[0:3, 0:3] = self.base_mass_kg * np.eye(3, dtype=np.float64)
        M[3:6, 3:6] = I_base_world
        if self.n_joints > 0:
            M[6:, 6:] = np.diag(self.joint_inertias)

        # Euler-Lagrange Coriolis/centrifugal bias: base gyroscopic omega x (I * omega)
        omega = dq_full[3:6]
        C_q_dot = np.zeros(self.nv, dtype=np.float64)
        C_q_dot[3:6] = np.cross(omega, I_base_world @ omega)

        # Gravity generalized force: +m*g on world +z, plus mild joint gravity coupling
        g_vec = np.zeros(self.nv, dtype=np.float64)
        g_vec[2] = self.base_mass_kg * self.gravity
        if self.n_joints > 0:
            g_vec[6:] = 0.1 * self.joint_inertias * self.gravity * np.sin(q_joints)

        # Analytical contact Jacobian J_contact of shape (3 * n_contacts, 6 + n_joints)
        if active_feet is not None:
            feet_pts = [tuple(float(v) for v in fp[:2]) for fp in active_feet]
            k_contacts = len(feet_pts)
        elif n_contacts is not None:
            k_contacts = max(0, int(n_contacts))
            feet_pts = [(0.0, 0.0) for _ in range(k_contacts)]
        else:
            k_contacts = 0
            feet_pts = []

        if k_contacts == 0:
            J_contact = np.zeros((0, self.nv), dtype=np.float64)
        else:
            J_contact = np.zeros((3 * k_contacts, self.nv), dtype=np.float64)
            joints_per_leg = self.n_joints // k_contacts if self.n_joints >= k_contacts else 0
            for k, (fx, fy) in enumerate(feet_pts):
                r_row = slice(3 * k, 3 * (k + 1))
                # v_foot = v_base + omega_base x r_k + J_leg * dq_leg
                # => -[r_k]_x multiplies omega_base
                r_k = np.array([fx, fy, -self.z_com], dtype=np.float64)
                J_contact[r_row, 0:3] = np.eye(3, dtype=np.float64)
                J_contact[r_row, 3:6] = -hat_so3(r_k)
                if joints_per_leg > 0:
                    j_start = 6 + k * joints_per_leg
                    for off in range(joints_per_leg):
                        j_idx = j_start + off
                        qj = float(q_joints[j_idx - 6])
                        # Smooth 0.25 m effective limb lever arm Jacobian entry
                        J_contact[3 * k + (off % 3), j_idx] = 0.25 * math.cos(qj)
                        J_contact[3 * k + ((off + 2) % 3), j_idx] += 0.25 * math.sin(qj)

        return M, C_q_dot, g_vec, J_contact

    def compute_torque(
        self,
        q: Sequence[float],
        dq: Sequence[float],
        qdd: Optional[Sequence[float]] = None,
        f_contact: Optional[Sequence[float]] = None,
        *,
        active_feet: Optional[Sequence[Sequence[float]]] = None,
        n_contacts: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Evaluate inverse dynamics ``tau = M(q) qdd + C(q, dq) + g(q) - J^T f_contact``."""
        M, C_q_dot, g_vec, J_contact = self.get_dynamics(
            q, dq, active_feet=active_feet, n_contacts=n_contacts
        )
        nv = M.shape[0]
        if qdd is None:
            qdd_arr = np.zeros(nv, dtype=np.float64)
        else:
            qdd_raw = np.asarray(qdd, dtype=np.float64).flatten()
            if qdd_raw.shape[0] == nv:
                qdd_arr = qdd_raw
            elif nv > 6 and qdd_raw.shape[0] == nv - 6:
                qdd_arr = np.concatenate([np.zeros(6, dtype=np.float64), qdd_raw])
            else:
                raise ValueError(f"Expected qdd length {nv} or {nv - 6}, got {qdd_raw.shape[0]}")

        nc = J_contact.shape[0]
        if nc == 0:
            f_arr = np.zeros(0, dtype=np.float64)
            contact_term = np.zeros(nv, dtype=np.float64)
        else:
            if f_contact is None:
                f_arr = np.zeros(nc, dtype=np.float64)
                if nc % 3 == 0:
                    k_c = nc // 3
                    fz = (self.base_mass_kg * self.gravity) / float(k_c)
                    for k in range(k_c):
                        f_arr[3 * k + 2] = fz
            else:
                f_arr = np.asarray(f_contact, dtype=np.float64).flatten()
                if f_arr.shape[0] != nc:
                    raise ValueError(f"Expected f_contact length {nc}, got {f_arr.shape[0]}")
            contact_term = J_contact.T @ f_arr

        tau = M @ qdd_arr + C_q_dot + g_vec - contact_term
        return tau, {
            "M": M,
            "C_q_dot": C_q_dot,
            "g": g_vec,
            "J_contact": J_contact,
            "f_contact": f_arr,
        }

    def torque_feasibility_bounds(
        self,
        q: Sequence[float],
        dq: Sequence[float],
        qdd: Optional[Sequence[float]] = None,
        f_contact: Optional[Sequence[float]] = None,
        *,
        tau_max: Optional[Union[float, Sequence[float]]] = None,
        active_feet: Optional[Sequence[Sequence[float]]] = None,
        n_contacts: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compute inverse-dynamics torques and actuator feasibility margins."""
        tau, terms = self.compute_torque(
            q,
            dq,
            qdd=qdd,
            f_contact=f_contact,
            active_feet=active_feet,
            n_contacts=n_contacts,
        )
        nv = tau.shape[0]
        has_base = nv >= 6 and self.n_joints == nv - 6
        tau_joints = tau[6:] if has_base else tau
        base_residual = tau[:6] if has_base else np.zeros(0, dtype=np.float64)

        limit_src = self.tau_max if tau_max is None else tau_max
        feasible = bool(np.all(np.isfinite(tau)))
        margin: Optional[float] = None
        tau_min_vec: Optional[np.ndarray] = None
        tau_max_vec: Optional[np.ndarray] = None

        if limit_src is not None:
            if isinstance(limit_src, (int, float)):
                lim = np.full(tau_joints.shape[0], abs(float(limit_src)), dtype=np.float64)
                target = tau_joints
            else:
                lim_raw = np.abs(np.asarray(limit_src, dtype=np.float64).flatten())
                if lim_raw.shape[0] == tau_joints.shape[0]:
                    lim = lim_raw
                    target = tau_joints
                elif lim_raw.shape[0] == nv:
                    lim = lim_raw
                    target = tau
                else:
                    raise ValueError(
                        f"tau_max length {lim_raw.shape[0]} does not match "
                        f"n_joints={tau_joints.shape[0]} or nv={nv}"
                    )
            tau_min_vec = -lim
            tau_max_vec = lim
            if target.shape[0] > 0:
                margins = lim - np.abs(target)
                margin = float(np.min(margins))
                feasible = feasible and (margin >= 0.0)

        return {
            "tau": tau,
            "tau_joints": tau_joints,
            "base_wrench_residual": base_residual,
            "tau_norm": float(np.linalg.norm(tau)),
            "joint_tau_norm": float(np.linalg.norm(tau_joints)),
            "tau_min": tau_min_vec,
            "tau_max": tau_max_vec,
            "feasible": feasible,
            "margin": margin,
            "M": terms["M"],
            "C_q_dot": terms["C_q_dot"],
            "g": terms["g"],
            "J_contact": terms["J_contact"],
        }


class WholeBodySafetyPipeline:
    """Turnkey composable safety pipeline across RIL, SysID, passivity tank, dynamics, and CBFs."""

    def __init__(
        self,
        *,
        morphology: str,
        ril: RoboticsIntelligenceLayer,
        payload_sysid: Optional[PhysicalPayloadIdentifier] = None,
        balance_cbf: Optional[SupportPolygonBalanceCBF] = None,
        bimanual_cbf: Optional[CooperativeWrenchCBF] = None,
        passivity_tank: Optional[EnergyTankPassivityFilter] = None,
        foothold_projector: Optional[Any] = None,
        dexterous_cbf: Optional[Any] = None,
        loco_manip_cbf: Optional[Any] = None,
        floating_base: Optional[FloatingBaseDynamicsAdapter] = None,
        nominal_mass_kg: float = 15.0,
        z_com: float = 0.35,
        payload_z_m: Optional[float] = None,
        foot_half_size: Tuple[float, float] = (0.04, 0.04),
        initial_feet_xy: Optional[Sequence[Sequence[float]]] = None,
        arbiter: Optional[Any] = None,
        dcm_planner: Optional[Any] = None,
    ) -> None:
        self.morphology = str(morphology)
        self.ril = ril
        self.arbiter = arbiter
        self.dcm_planner = dcm_planner
        self.payload_sysid = payload_sysid or PhysicalPayloadIdentifier()
        self.balance_cbf = balance_cbf
        self.bimanual_cbf = bimanual_cbf
        self.passivity_tank = passivity_tank or EnergyTankPassivityFilter()
        self.foothold_projector = foothold_projector
        self.dexterous_cbf = dexterous_cbf
        self.loco_manip_cbf = loco_manip_cbf
        self.floating_base = floating_base
        self.nominal_mass_kg = max(1e-3, float(nominal_mass_kg))
        self.z_com = max(0.1, float(z_com))
        self.payload_z_m: Optional[float] = float(payload_z_m) if payload_z_m is not None else None
        self.foot_half_size = foot_half_size
        if initial_feet_xy is not None:
            self.active_stance_feet: Tuple[Tuple[float, float], ...] = tuple(
                (float(fp[0]), float(fp[1])) for fp in initial_feet_xy
            )
            self.contact_feet_count: int = len(self.active_stance_feet)
        else:
            self.active_stance_feet = ()
            self.contact_feet_count = 0
        self.estimated_payload_mass_kg: float = float(self.payload_sysid.last_projected.get("mass", 0.1))

    def effective_z_com(self, payload_z_m: Optional[float] = None) -> float:
        """Return composite CoM height blending nominal robot mass and held payload mass."""
        m_p = max(0.0, float(self.estimated_payload_mass_kg))
        if m_p <= 0.0:
            return self.z_com
        if payload_z_m is not None:
            z_p = float(payload_z_m)
        elif self.payload_z_m is not None:
            z_p = float(self.payload_z_m)
        elif "humanoid" in self.morphology:
            z_p = self.z_com + 0.35
        else:
            z_p = self.z_com
        return max(0.1, (self.nominal_mass_kg * self.z_com + m_p * z_p) / (self.nominal_mass_kg + m_p))

    @classmethod
    def for_quadruped(
        cls,
        spec_name: str = "go2",
        *,
        max_state_age_ms: float = 20.0,
        z_com: float = 0.32,
        extra_constraints: Optional[Mapping[str, Any]] = None,
        floating_base: Optional[FloatingBaseDynamicsAdapter] = None,
    ) -> "WholeBodySafetyPipeline":
        ril = RoboticsIntelligenceLayer.from_unitree(
            spec_name,
            max_state_age_ms=max_state_age_ms,
            extra_constraints=extra_constraints,
        )
        feet = ((-0.19, -0.13), (-0.19, 0.13), (0.19, -0.13), (0.19, 0.13))
        bal = SupportPolygonBalanceCBF.from_feet(
            feet, foot_half_size=(0.03, 0.03), z_com=z_com, state_mode="lipm_2d"
        )
        return cls(
            morphology=f"quadruped:{spec_name.lower()}",
            ril=ril,
            balance_cbf=bal,
            floating_base=floating_base,
            nominal_mass_kg=15.0,
            z_com=z_com,
            foot_half_size=(0.03, 0.03),
            initial_feet_xy=feet,
        )

    @classmethod
    def for_humanoid(
        cls,
        spec_name: str = "g1_29dof",
        *,
        max_state_age_ms: float = 15.0,
        z_com: float = 0.72,
        extra_constraints: Optional[Mapping[str, Any]] = None,
        floating_base: Optional[FloatingBaseDynamicsAdapter] = None,
    ) -> "WholeBodySafetyPipeline":
        ril = RoboticsIntelligenceLayer.from_unitree(
            spec_name,
            max_state_age_ms=max_state_age_ms,
            extra_constraints=extra_constraints,
        )
        feet = ((0.0, -0.11), (0.0, 0.11))
        bal = SupportPolygonBalanceCBF.from_feet(
            feet, foot_half_size=(0.08, 0.04), z_com=z_com, state_mode="lipm_2d"
        )
        return cls(
            morphology=f"humanoid:{spec_name.lower()}",
            ril=ril,
            balance_cbf=bal,
            floating_base=floating_base,
            nominal_mass_kg=35.0,
            z_com=z_com,
            foot_half_size=(0.08, 0.04),
            initial_feet_xy=feet,
        )

    @classmethod
    def for_bimanual_arm(
        cls,
        *,
        f_crush_max: float = 25.0,
        max_state_age_ms: float = 25.0,
        obs_pos: Sequence[float] = (0.5, 0.0, 0.3),
        obs_radius: float = 0.12,
        floating_base: Optional[FloatingBaseDynamicsAdapter] = None,
    ) -> "WholeBodySafetyPipeline":
        ril = RoboticsIntelligenceLayer(
            {
                "braking_tube": braking_tube_obstacle_check(
                    obs_pos, obs_radius, max_decel_mps2=3.0, min_clearance=0.05, required=False
                )
            },
            max_state_age_ms=max_state_age_ms,
        )
        bim = CooperativeWrenchCBF(f_crush_max=f_crush_max)
        return cls(
            morphology="bimanual_arm",
            ril=ril,
            bimanual_cbf=bim,
            floating_base=floating_base,
            nominal_mass_kg=8.0,
        )

    def update_stance_feet(
        self,
        active_feet_xy: Sequence[Sequence[float]],
        *,
        z_com: Optional[float] = None,
        foot_half_size: Optional[Tuple[float, float]] = None,
        conformal_margin: float = 0.0,
    ) -> SupportPolygonBalanceCBF:
        """Dynamically rebuild ``self.balance_cbf`` for the current stance contact set."""
        pts = tuple((float(fp[0]), float(fp[1])) for fp in active_feet_xy)
        if len(pts) < 1:
            raise ValueError("active_feet_xy must contain at least 1 stance foot contact")
        if z_com is not None:
            self.z_com = max(0.1, float(z_com))
        if foot_half_size is not None:
            self.foot_half_size = foot_half_size

        self.active_stance_feet = pts
        self.contact_feet_count = len(pts)
        self.balance_cbf = SupportPolygonBalanceCBF.from_feet(
            pts,
            foot_half_size=self.foot_half_size,
            z_com=self.z_com,
            state_mode="lipm_2d",
            conformal_margin=max(0.0, float(conformal_margin)),
        )
        return self.balance_cbf

    def observe_payload_wrench(
        self,
        a_lin_ee: Sequence[float],
        omega_ee: Sequence[float],
        alpha_ee: Sequence[float],
        gravity_ee: Sequence[float],
        wrench_meas: Sequence[float],
    ) -> Dict[str, Any]:
        """Update online inertial payload identification and return projected inertial parameters."""
        res = self.payload_sysid.update_ee_wrench(a_lin_ee, omega_ee, alpha_ee, gravity_ee, wrench_meas)
        self.estimated_payload_mass_kg = float(res.get("mass", self.estimated_payload_mass_kg))
        return res

    def step(
        self,
        plan_step: Mapping[str, Any],
        *,
        state_observed_at_s: Optional[float],
        confidence: float = 0.9,
        packet_fresh: bool = True,
        now_s: Optional[float] = None,
        dcm_state_xy_vxy: Optional[Sequence[float]] = None,
        nominal_zmp_xy: Optional[Sequence[float]] = None,
        nominal_bimanual_wrench: Optional[Sequence[float]] = None,
        impedance_cmd: Optional[Mapping[str, Any]] = None,
        active_feet: Optional[Sequence[Sequence[float]]] = None,
        swing_foot_target_xy: Optional[Sequence[float]] = None,
        tactile_cmd: Optional[Mapping[str, Any]] = None,
        arm_q: Optional[Sequence[float]] = None,
        arm_v: Optional[Sequence[float]] = None,
        qdd: Optional[Sequence[float]] = None,
        f_contact: Optional[Sequence[float]] = None,
        payload_z_m: Optional[float] = None,
        guard_verdicts: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """Run unified RIL + closed-loop payload/contact/balance CBF + dynamics + bimanual + dexterous + passivity."""
        verdict = self.ril.review(
            [plan_step],
            state_observed_at_s=state_observed_at_s,
            confidence=confidence,
            packet_fresh=packet_fresh is True,
            now_s=now_s,
        )
        mass_ratio = self.nominal_mass_kg / (self.nominal_mass_kg + max(0.0, self.estimated_payload_mass_kg))
        eff_feet: Tuple[Tuple[float, float], ...] = (
            tuple((float(fp[0]), float(fp[1])) for fp in active_feet)
            if (active_feet is not None and len(active_feet) >= 1)
            else self.active_stance_feet
        )
        eff_contacts = len(eff_feet) if eff_feet else int(self.contact_feet_count)
        eff_z_com = self.effective_z_com(payload_z_m)
        out: Dict[str, Any] = {
            "morphology": self.morphology,
            "admitted": verdict.admitted,
            "ril_action": verdict.action,
            "ril_reason": verdict.reason,
            "estimated_payload_mass_kg": round(self.estimated_payload_mass_kg, 4),
            "payload_accel_scale": round(mass_ratio, 4),
            "effective_z_com": round(eff_z_com, 4),
            "safe_zmp": None,
            "safe_wrenches": None,
            "safe_foothold": None,
            "safe_hand_tau": None,
            "arm_balance_halfspaces": None,
            "passivity_certified": None,
            "tank_energy": self.passivity_tank.tank_energy,
            "dynamics_tau_norm": None,
            "dynamics_feasible": None,
            "contact_feet_count": eff_contacts,
        }
        if not verdict.admitted:
            return out

        # R7/R13: build step-local balance CBF non-destructively (do NOT mutate base self.balance_cbf
        # or self.active_stance_feet when per-step swing-phase active_feet or payload z_com shifts occur).
        eff_balance_cbf = self.balance_cbf
        if self.balance_cbf is not None and eff_feet and (
            active_feet is not None or self.estimated_payload_mass_kg > 0.0 or payload_z_m is not None
        ):
            eff_balance_cbf = SupportPolygonBalanceCBF.from_feet(
                eff_feet,
                foot_half_size=self.foot_half_size,
                z_com=eff_z_com,
                state_mode="lipm_2d",
                conformal_margin=max(0.0, 0.02 * (1.0 - mass_ratio)),
            )

        if self.floating_base is not None and "q" in plan_step and "dq" in plan_step:
            dyn_res = self.floating_base.torque_feasibility_bounds(
                plan_step["q"],
                plan_step["dq"],
                qdd=qdd,
                f_contact=f_contact,
                active_feet=eff_feet or None,
                n_contacts=eff_contacts,
            )
            out["dynamics_tau_norm"] = float(dyn_res["tau_norm"])
            out["dynamics_feasible"] = bool(dyn_res["feasible"])

        if self.foothold_projector is not None and swing_foot_target_xy is not None:
            out["safe_foothold"] = self.foothold_projector.project(swing_foot_target_xy)

        if self.loco_manip_cbf is not None and arm_q is not None and arm_v is not None:
            A_arm, b_arm = self.loco_manip_cbf.arm_balance_halfspaces(arm_q, arm_v)
            out["arm_balance_halfspaces"] = {"A": A_arm.tolist(), "b": b_arm.tolist()}

        if (
            self.dcm_planner is not None
            and eff_balance_cbf is not None
            and dcm_state_xy_vxy is not None
            and len(dcm_state_xy_vxy) == 4
            and eff_feet
        ):
            xs = [fp[0] for fp in eff_feet]
            ys = [fp[1] for fp in eff_feet]
            lo = [min(xs) - self.foot_half_size[0], min(ys) - self.foot_half_size[1]]
            hi = [max(xs) + self.foot_half_size[0], max(ys) + self.foot_half_size[1]]
            try:
                dcm_plan = self.dcm_planner.plan(
                    com0=[dcm_state_xy_vxy[0], dcm_state_xy_vxy[1]],
                    com_vel0=[dcm_state_xy_vxy[2], dcm_state_xy_vxy[3]],
                    dcm_ref=nominal_zmp_xy if nominal_zmp_xy is not None else [dcm_state_xy_vxy[0], dcm_state_xy_vxy[1]],
                    zmp_min=lo,
                    zmp_max=hi,
                )
                out["dcm_plan"] = dcm_plan.to_dict()
                if dcm_plan.stable:
                    nominal_zmp_xy = dcm_plan.zmp[0]
            except Exception:
                out["dcm_plan"] = {"error": "dcm_planning_failed"}

        if eff_balance_cbf is not None and dcm_state_xy_vxy is not None and nominal_zmp_xy is not None:
            bal_res = eff_balance_cbf.filter(
                np.asarray(dcm_state_xy_vxy, dtype=np.float64),
                np.asarray(nominal_zmp_xy, dtype=np.float64),
            )
            out["safe_zmp"] = [float(v) for v in bal_res["u_filtered"]]
            out["balance_verified"] = bool(bal_res.get("verified_safe", True))

        if self.bimanual_cbf is not None and nominal_bimanual_wrench is not None:
            w_arr = np.asarray(nominal_bimanual_wrench, dtype=np.float64).flatten()
            if w_arr.shape[0] != 12:
                raise ValueError(f"nominal_bimanual_wrench must have length 12, got {w_arr.shape[0]}")
            # Adjust bimanual internal squeeze/crush budget when payload mass changes
            payload_gravity_n = max(0.0, self.estimated_payload_mass_kg) * 9.81
            eff_w1 = w_arr[:6].copy()
            eff_w2 = w_arr[6:12].copy()
            eff_w1[2] += 0.5 * payload_gravity_n
            eff_w2[2] += 0.5 * payload_gravity_n
            w_res = self.bimanual_cbf.filter_wrenches(eff_w1, eff_w2)
            safe_w = w_res.get("w_safe") if w_res.get("w_safe") is not None else w_res.get("w_filtered")
            out["safe_wrenches"] = [float(v) for v in safe_w] if safe_w is not None else None
            out["grasp_verified"] = bool(w_res.get("verified_safe", w_res.get("feasible", True)))

        if self.dexterous_cbf is not None and tactile_cmd is not None:
            t_res = self.dexterous_cbf.step_tactile_and_thermal(
                tactile_cmd["tau_nom"],
                tactile_cmd["f_normal"],
                tactile_cmd["f_tan"],
                dt=float(tactile_cmd.get("dt", 0.002)),
            )
            out["safe_hand_tau"] = t_res["tau_safe"]
            out["tactile_thermal_derated"] = bool(t_res.get("thermal_derated", False))

        if impedance_cmd is not None:
            # Payload-aware stiffness scaling prevents heavy payloads from saturating passive tank
            kp_arr = np.asarray(impedance_cmd["K_p"], dtype=np.float64) * max(0.4, mass_ratio)
            kp_s, kd_s, wrench_s, tank_e, _gamma, certified = self.passivity_tank.filter(
                impedance_cmd["x"],
                impedance_cmd["dx"],
                kp_arr,
                impedance_cmd["K_d"],
                impedance_cmd["x_d"],
                F_ff=impedance_cmd.get("F_ff"),
            )
            out["passivity_certified"] = bool(certified)
            out["tank_energy"] = float(tank_e)
            out["safe_kp"] = np.asarray(kp_s).tolist()
            out["safe_kd"] = np.asarray(kd_s).tolist()
            out["safe_wrench"] = np.asarray(wrench_s).tolist()

        if self.arbiter is not None:
            from .safety_arbiter import GuardVerdict

            guards: List[Any] = [
                GuardVerdict(
                    "ril",
                    "deny" if verdict.action == "reject" else ("escalate" if verdict.action == "escalate" else "allow"),
                    verdict.reason,
                    hard=True,
                )
            ]
            if out.get("balance_verified") is not None:
                guards.append(GuardVerdict("balance_cbf", "allow" if out["balance_verified"] else "deny", "support polygon", hard=True))
            if out.get("grasp_verified") is not None:
                guards.append(GuardVerdict("wrench_cbf", "allow" if out["grasp_verified"] else "deny", "wrench cone", hard=True))
            if out.get("dynamics_feasible") is not None:
                guards.append(GuardVerdict("dynamics", "allow" if out["dynamics_feasible"] else "escalate", "torque feasibility"))
            if out.get("passivity_certified") is not None:
                guards.append(GuardVerdict("passivity", "allow" if out["passivity_certified"] else "escalate", "energy tank"))
            if out.get("tactile_thermal_derated"):
                guards.append(GuardVerdict("tactile", "escalate", "thermal derating active"))
            guards.extend(guard_verdicts or ())
            arbitration = self.arbiter.arbitrate(guards)
            out["arbitration"] = arbitration.to_dict()
            if arbitration.decision == "deny":
                out["arbitration_blocked"] = True
                out["admitted"] = False

        return out


__all__ = ["FloatingBaseDynamicsAdapter", "WholeBodySafetyPipeline"]
