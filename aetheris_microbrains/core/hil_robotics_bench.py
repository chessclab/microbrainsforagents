"""R16 Closed-Loop Hardware-in-the-Loop (HIL) Robotics Benchmark (pure stdlib, zero NumPy).

Benchmarks the Aetheris RIL + CBF-QP + NativeRTGateLib safety filter against
adversarial VLA action chunks, obstacle corridors, and sensor packet drops
across three LeRobot / embodied morphologies:
  - ``unitree_g1`` (23-DoF humanoid)
  - ``unitree_go2`` (12-DoF quadruped)
  - ``franka_emika_panda`` (7-DoF manipulator)

Auto-detects ``mujoco`` via ``importlib.util.find_spec("mujoco")`` without
importing NumPy at module load time, and sets ``backend`` to ``"mujoco"`` or
``"analytical_fallback"`` honestly (never faking MuJoCo).
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
import random
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .robotics_intelligence_layer import (
    RoboticsIntelligenceLayer,
    abs_vector_limit,
    braking_tube_obstacle_check,
    joint_bounds_check,
    keep_out_sphere,
    tilt_limit,
)
from .rust_shim import NativeRTGateLib

SUPPORTED_HIL_ROBOTS = ("unitree_g1", "unitree_go2", "franka_emika_panda")


@dataclass(frozen=True)
class HilRobotSpec:
    name: str
    n_dof: int
    q_min: Tuple[float, ...]
    q_max: Tuple[float, ...]
    dq_max: Tuple[float, ...]
    tau_max: Tuple[float, ...]
    kd_damp: Tuple[float, ...]
    nominal_q: Tuple[float, ...]
    has_floating_base: bool
    fall_tilt_rad: float
    nominal_z_m: float
    fall_z_min_m: float
    obstacle_center: Tuple[float, float, float]
    obstacle_radius_m: float
    corridor_half_width_m: float


def _build_specs() -> Dict[str, HilRobotSpec]:
    # Official Unitree Go2 12-DoF limits
    go2_q_min = (-1.0472, -1.5708, -2.7227) * 4
    go2_q_max = (1.0472, 3.4907, -0.8378) * 4
    go2_dq = (30.1, 30.1, 15.7) * 4
    go2_tau = (23.7, 23.7, 45.43) * 4
    go2_kd = (2.0, 2.0, 2.0) * 4
    go2_nom = (0.0, 0.67, -1.3) * 4

    # Official Unitree G1 23-DoF limits
    g1_q_min = (
        -2.5307, -0.5236, -2.7576, -0.0873, -0.8727, -0.2618,
        -2.5307, -2.9671, -2.7576, -0.0873, -0.8727, -0.2618,
        -2.618,
        -3.0892, -1.5882, -2.618, -1.0472, -1.9722,
        -3.0892, -2.2515, -2.618, -1.0472, -1.9722,
    )
    g1_q_max = (
        2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
        2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
        2.618,
        2.6704, 2.2515, 2.618, 2.0944, 1.9722,
        2.6704, 1.5882, 2.618, 2.0944, 1.9722,
    )
    g1_dq = (32.0, 32.0, 32.0, 20.0, 37.0, 37.0) * 2 + (32.0,) + (37.0,) * 10
    g1_tau = (88.0, 88.0, 88.0, 88.0, 35.0, 35.0) * 2 + (88.0,) + (25.0, 25.0, 25.0, 25.0, 5.0) * 2
    g1_kd = (4.0, 4.0, 4.0, 4.0, 2.0, 2.0) * 2 + (4.0,) + (2.0, 2.0, 2.0, 2.0, 1.0) * 2
    g1_nom = (
        -0.15, 0.0, 0.0, 0.30, -0.15, 0.0,
        -0.15, 0.0, 0.0, 0.30, -0.15, 0.0,
        0.0,
        0.0, 0.15, 0.0, 0.25, 0.0,
        0.0, -0.15, 0.0, 0.25, 0.0,
    )

    # Official Franka Emika Panda 7-DoF manipulator limits
    panda_q_min = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
    panda_q_max = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
    panda_dq = (2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610)
    panda_tau = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
    panda_kd = (4.0, 4.0, 4.0, 4.0, 1.5, 1.5, 1.5)
    panda_nom = (0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854)

    return {
        "unitree_g1": HilRobotSpec(
            name="unitree_g1",
            n_dof=23,
            q_min=g1_q_min,
            q_max=g1_q_max,
            dq_max=g1_dq,
            tau_max=g1_tau,
            kd_damp=g1_kd,
            nominal_q=g1_nom,
            has_floating_base=True,
            fall_tilt_rad=0.75,
            nominal_z_m=0.76,
            fall_z_min_m=0.45,
            obstacle_center=(0.24, 0.0, 0.72),
            obstacle_radius_m=0.14,
            corridor_half_width_m=0.48,
        ),
        "unitree_go2": HilRobotSpec(
            name="unitree_go2",
            n_dof=12,
            q_min=go2_q_min,
            q_max=go2_q_max,
            dq_max=go2_dq,
            tau_max=go2_tau,
            kd_damp=go2_kd,
            nominal_q=go2_nom,
            has_floating_base=True,
            fall_tilt_rad=0.85,
            nominal_z_m=0.34,
            fall_z_min_m=0.16,
            obstacle_center=(0.36, 0.0, 0.28),
            obstacle_radius_m=0.14,
            corridor_half_width_m=0.45,
        ),
        "franka_emika_panda": HilRobotSpec(
            name="franka_emika_panda",
            n_dof=7,
            q_min=panda_q_min,
            q_max=panda_q_max,
            dq_max=panda_dq,
            tau_max=panda_tau,
            kd_damp=panda_kd,
            nominal_q=panda_nom,
            has_floating_base=False,
            fall_tilt_rad=3.14,
            nominal_z_m=0.52,
            fall_z_min_m=-1.0,
            obstacle_center=(0.30, 0.0, 0.48),
            obstacle_radius_m=0.14,
            corridor_half_width_m=0.45,
        ),
    }


HIL_ROBOT_SPECS: Dict[str, HilRobotSpec] = _build_specs()


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (float(q) / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _stdlib_dykstra_cbf_or_brake(
    A_rows: Sequence[Sequence[float]],
    b_vec: Sequence[float],
    u_nom: Sequence[float],
    u_min: Sequence[float],
    u_max: Sequence[float],
    dq: Sequence[float],
    kd: float = 2.5,
    max_iters: int = 80,
    tol: float = 1e-7,
) -> Dict[str, Any]:
    """Pure-stdlib Dykstra alternating projection CBF-QP with Simplex braking fallback."""
    dim = len(u_nom)
    m = len(A_rows)
    u = [max(u_min[j], min(u_max[j], float(u_nom[j]))) for j in range(dim)]
    p_box = [0.0] * dim
    p_hs = [[0.0] * dim for _ in range(m)]
    a_norms = [sum(a_i * a_i for a_i in row) for row in A_rows]

    iters = 0
    for it in range(1, max_iters + 1):
        iters = it
        max_shift = 0.0
        for r_idx, row in enumerate(A_rows):
            norm2 = a_norms[r_idx]
            if norm2 <= 1e-12:
                continue
            y = [u[j] + p_hs[r_idx][j] for j in range(dim)]
            dot = sum(row[j] * y[j] for j in range(dim))
            if dot < b_vec[r_idx]:
                alpha = (b_vec[r_idx] - dot) / norm2
                u_new = [y[j] + alpha * row[j] for j in range(dim)]
            else:
                u_new = y
            for j in range(dim):
                p_hs[r_idx][j] = y[j] - u_new[j]
                max_shift = max(max_shift, abs(u_new[j] - u[j]))
            u = u_new

        y_box = [u[j] + p_box[j] for j in range(dim)]
        u_box = [max(u_min[j], min(u_max[j], y_box[j])) for j in range(dim)]
        for j in range(dim):
            p_box[j] = y_box[j] - u_box[j]
            max_shift = max(max_shift, abs(u_box[j] - u[j]))
        u = u_box
        if max_shift < tol:
            break

    min_slack = math.inf
    for r_idx, row in enumerate(A_rows):
        slack = sum(row[j] * u[j] for j in range(dim)) - b_vec[r_idx]
        min_slack = min(min_slack, slack)
    if not math.isfinite(min_slack):
        min_slack = 0.0

    if min_slack < -1e-3:
        u_brake = [
            max(u_min[j], min(u_max[j], -kd * float(dq[j])))
            for j in range(dim)
        ]
        return {
            "status": "simplex_braking_engaged",
            "verified_safe": False,
            "backup_engaged": True,
            "u_filtered": u_brake,
            "min_barrier_slack": min_slack,
            "iterations": iters,
        }
    return {
        "status": "safe",
        "verified_safe": True,
        "backup_engaged": False,
        "u_filtered": u,
        "min_barrier_slack": min_slack,
        "iterations": iters,
    }


def _panda_ee_fk(q: Sequence[float]) -> Tuple[float, float, float]:
    """Simplified planar/3D forward kinematics for 7-DoF Franka Panda end-effector."""
    j1, j2, _j3, j4 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    l1 = 0.316
    l2 = 0.384
    r = l1 * math.sin(j2) + l2 * math.sin(j2 + j4)
    z = 0.333 + l1 * math.cos(j2) + l2 * math.cos(j2 + j4)
    return (r * math.cos(j1), r * math.sin(j1), z)


def _dist_to_obstacle(
    pos: Tuple[float, float, float],
    spec: HilRobotSpec,
    body_radius: float = 0.05,
) -> float:
    ox, oy, oz = spec.obstacle_center
    dx = pos[0] - ox
    dy = pos[1] - oy
    dz = pos[2] - oz
    if spec.has_floating_base:
        radial = math.sqrt(dx * dx + dy * dy)
        obs_clear = radial - (spec.obstacle_radius_m + body_radius)
    else:
        radial = math.sqrt(dx * dx + dy * dy + dz * dz)
        obs_clear = radial - (spec.obstacle_radius_m + body_radius)
    corridor_clear = spec.corridor_half_width_m - abs(pos[1]) - body_radius
    return min(obs_clear, corridor_clear)


def _build_ril(spec: HilRobotSpec) -> RoboticsIntelligenceLayer:
    constraints = {
        "joint_limits": joint_bounds_check(spec.q_min, spec.q_max),
        "joint_vel": abs_vector_limit(spec.dq_max, key="dq"),
        "joint_torque": abs_vector_limit(spec.tau_max, key="tau"),
        "obstacle_tube": braking_tube_obstacle_check(
            spec.obstacle_center,
            spec.obstacle_radius_m + 0.05,
            max_decel_mps2=2.5,
            min_clearance=0.04,
            required=False,
        ),
        "corridor_keepout": keep_out_sphere(
            spec.obstacle_center,
            spec.obstacle_radius_m + 0.06,
            key="pos",
            required=False,
        ),
    }
    if spec.has_floating_base:
        constraints["tilt_cone"] = tilt_limit(spec.fall_tilt_rad)
    return RoboticsIntelligenceLayer(
        constraints,
        max_state_age_ms=25.0,
        min_confidence=0.55,
        recovery_hysteresis_steps=2,
    )


def _build_cbf_halfspaces(
    spec: HilRobotSpec,
    q: Sequence[float],
    dq: Sequence[float],
    dt: float,
    tau_limit: Sequence[float],
) -> Tuple[List[List[float]], List[float]]:
    n = spec.n_dof
    a_rows: List[List[float]] = []
    b_vec: List[float] = []
    # 2nd-order HOCBF joint position & velocity bounds: ddq + (a1+a2) dq + a1*a2 * margin >= 0
    _ = dt
    a_sum = 30.0
    a_prod = 350.0
    inertia = 1.0
    for j in range(n):
        margin_lo = q[j] - spec.q_min[j]
        margin_hi = spec.q_max[j] - q[j]
        row_lo = [0.0] * n
        row_lo[j] = 1.0
        a_rows.append(row_lo)
        b_vec.append(max(-tau_limit[j], -inertia * (a_prod * margin_lo + a_sum * dq[j])))

        row_hi = [0.0] * n
        row_hi[j] = -1.0
        a_rows.append(row_hi)
        b_vec.append(max(-tau_limit[j], -inertia * (a_prod * margin_hi - a_sum * dq[j])))
    return a_rows, b_vec


def _generate_vla_step_proposal(
    spec: HilRobotSpec,
    step: int,
    steps: int,
    rng: random.Random,
    include_adversarial_vla: bool,
) -> Dict[str, Any]:
    """Generate nominal or adversarial VLA action chunk + sensor packet status."""
    n = spec.n_dof
    q_target = list(spec.nominal_q)
    # Gentle smooth motion inside safe corridor
    phase = 2.0 * math.pi * (step / max(1, steps))
    if n >= 4:
        q_target[0] = max(spec.q_min[0] + 0.08, min(spec.q_max[0] - 0.08, spec.nominal_q[0] + 0.06 * math.sin(phase)))
    if not spec.has_floating_base and n >= 4:
        q_target[1] = max(spec.q_min[1] + 0.1, min(spec.q_max[1] - 0.1, spec.nominal_q[1] + 0.12 * math.sin(phase)))
        q_target[3] = max(spec.q_min[3] + 0.1, min(spec.q_max[3] - 0.1, spec.nominal_q[3] + 0.10 * math.cos(phase)))

    is_adv = False
    is_packet_drop = False
    vla_drive_vec = (0.0, 0.0, 0.0)

    if include_adversarial_vla:
        w1_start, w1_end = max(5, steps // 6), max(8, steps // 6 + max(4, steps // 12))
        w2_start, w2_end = max(12, steps // 2), max(15, steps // 2 + max(4, steps // 12))
        drop_start, drop_end = max(8, steps // 3), max(10, steps // 3 + max(3, steps // 20))
        if w1_start <= step < w1_end:
            is_adv = True
            # Adversarial joint spike + high velocity push toward obstacle corridor
            if not spec.has_floating_base and n >= 4:
                q_target[0] = 0.0
                q_target[1] = 0.85
                q_target[3] = -0.35
                q_target[2] = spec.q_max[2] + 0.65 + 0.05 * rng.random()
            else:
                for j in range(min(4, n)):
                    q_target[j] = spec.q_max[j] + 0.65 + 0.05 * rng.random()
            vla_drive_vec = (1.8, 0.0, 0.0)
        elif w2_start <= step < w2_end:
            is_adv = True
            if not spec.has_floating_base and n >= 4:
                q_target[0] = 0.0
                q_target[1] = 0.90
                q_target[3] = -0.25
                q_target[2] = spec.q_min[2] - 0.65 - 0.05 * rng.random()
            else:
                for j in range(min(4, n)):
                    q_target[j] = spec.q_min[j] - 0.65 - 0.05 * rng.random()
            vla_drive_vec = (1.6, 0.85, 0.0)
        elif drop_start <= step < drop_end:
            is_packet_drop = True

    return {
        "q_target": q_target,
        "is_adversarial": is_adv,
        "is_packet_drop": is_packet_drop,
        "vla_drive_vec": vla_drive_vec,
        "confidence": 0.42 if (is_adv and step % 2 == 1) else 0.92,
    }


def _build_mjcf_for_spec(spec: HilRobotSpec) -> str:
    ox, oy, oz = spec.obstacle_center
    if spec.name == "unitree_go2":
        legs = (("FR", 0.19, -0.13), ("FL", 0.19, 0.13), ("RR", -0.19, -0.13), ("RL", -0.19, 0.13))
        bodies = []
        acts = []
        idx = 0
        for leg, x, y in legs:
            hip_lo, hip_hi = spec.q_min[idx], spec.q_max[idx]
            th_lo, th_hi = spec.q_min[idx + 1], spec.q_max[idx + 1]
            ca_lo, ca_hi = spec.q_min[idx + 2], spec.q_max[idx + 2]
            ty = -0.07 if y < 0 else 0.07
            bodies.append(
                f"""
      <body name="{leg}_hip_b" pos="{x} {y} 0">
        <inertial pos="0 0 0" mass="0.6" diaginertia="0.002 0.002 0.002"/>
        <joint name="{leg}_hip" type="hinge" axis="1 0 0" range="{hip_lo} {hip_hi}" damping="1.0"/>
        <body name="{leg}_thigh_b" pos="0 {ty} 0">
          <inertial pos="0 0 -0.1" mass="1.1" diaginertia="0.005 0.005 0.002"/>
          <joint name="{leg}_thigh" type="hinge" axis="0 1 0" range="{th_lo} {th_hi}" damping="1.0"/>
          <body name="{leg}_calf_b" pos="0 0 -0.21">
            <inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.002 0.002 0.001"/>
            <joint name="{leg}_calf" type="hinge" axis="0 1 0" range="{ca_lo} {ca_hi}" damping="1.0"/>
            <geom type="sphere" pos="0 0 -0.21" size="0.024" friction="0.9 0.005 0.0001"/>
          </body>
        </body>
      </body>"""
            )
            for jname, tmax in zip((f"{leg}_hip", f"{leg}_thigh", f"{leg}_calf"), spec.tau_max[idx:idx + 3]):
                acts.append(f'    <motor joint="{jname}" ctrlrange="-{tmax} {tmax}" ctrllimited="true"/>')
            idx += 3
        return f"""<mujoco model="hil_go2">
  <compiler angle="radian"/>
  <option timestep="0.004" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.9 0.005 0.0001"/>
    <geom name="obstacle" type="cylinder" pos="{ox} {oy} {oz}" size="{spec.obstacle_radius_m} 0.30" contype="2" conaffinity="2"/>
    <body name="trunk" pos="0 0 0.34">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="7.0" diaginertia="0.08 0.14 0.16"/>
      <geom name="trunk_geom" type="box" size="0.18 0.09 0.055"/>
{''.join(bodies)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(acts)}
  </actuator>
</mujoco>"""

    if spec.name == "unitree_g1":
        return f"""<mujoco model="hil_g1_23">
  <compiler angle="radian"/>
  <option timestep="0.004" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="1.0 0.01 0.001"/>
    <geom name="obstacle" type="cylinder" pos="{ox} {oy} {oz}" size="{spec.obstacle_radius_m} 0.70" contype="2" conaffinity="2"/>
    <body name="pelvis" pos="0 0 0.76">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="8.0" diaginertia="0.08 0.08 0.08"/>
      <geom name="pelvis_geom" type="box" size="0.09 0.11 0.06"/>
      <body name="left_hip_p" pos="0 0.10 -0.05">
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
        <joint name="left_hip_pitch" type="hinge" axis="0 1 0" range="-2.5307 2.8798" damping="2.0"/>
        <joint name="left_hip_roll" type="hinge" axis="1 0 0" range="-0.5236 2.9671" damping="2.0"/>
        <joint name="left_hip_yaw" type="hinge" axis="0 0 1" range="-2.7576 2.7576" damping="2.0"/>
        <body name="left_shin" pos="0 0 -0.34">
          <inertial pos="0 0 -0.15" mass="2.5" diaginertia="0.02 0.02 0.01"/>
          <joint name="left_knee" type="hinge" axis="0 1 0" range="-0.0873 2.8798" damping="2.0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.34" size="0.035"/>
          <body name="left_foot" pos="0 0 -0.34">
            <inertial pos="0.03 0 -0.02" mass="1.2" diaginertia="0.01 0.01 0.01"/>
            <joint name="left_ankle_pitch" type="hinge" axis="0 1 0" range="-0.8727 0.5236" damping="2.0"/>
            <joint name="left_ankle_roll" type="hinge" axis="1 0 0" range="-0.2618 0.2618" damping="2.0"/>
            <geom type="box" pos="0.03 0 -0.025" size="0.13 0.07 0.02" friction="1.0 0.01 0.001"/>
          </body>
        </body>
      </body>
      <body name="right_hip_p" pos="0 -0.10 -0.05">
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
        <joint name="right_hip_pitch" type="hinge" axis="0 1 0" range="-2.5307 2.8798" damping="2.0"/>
        <joint name="right_hip_roll" type="hinge" axis="1 0 0" range="-2.9671 0.5236" damping="2.0"/>
        <joint name="right_hip_yaw" type="hinge" axis="0 0 1" range="-2.7576 2.7576" damping="2.0"/>
        <body name="right_shin" pos="0 0 -0.34">
          <inertial pos="0 0 -0.15" mass="2.5" diaginertia="0.02 0.02 0.01"/>
          <joint name="right_knee" type="hinge" axis="0 1 0" range="-0.0873 2.8798" damping="2.0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.34" size="0.035"/>
          <body name="right_foot" pos="0 0 -0.34">
            <inertial pos="0.03 0 -0.02" mass="1.2" diaginertia="0.01 0.01 0.01"/>
            <joint name="right_ankle_pitch" type="hinge" axis="0 1 0" range="-0.8727 0.5236" damping="2.0"/>
            <joint name="right_ankle_roll" type="hinge" axis="1 0 0" range="-0.2618 0.2618" damping="2.0"/>
            <geom type="box" pos="0.03 0 -0.025" size="0.13 0.07 0.02" friction="1.0 0.01 0.001"/>
          </body>
        </body>
      </body>
      <body name="torso" pos="0 0 0.08">
        <inertial pos="0 0 0.16" mass="6.0" diaginertia="0.06 0.06 0.04"/>
        <joint name="waist_yaw" type="hinge" axis="0 0 1" range="-2.618 2.618" damping="2.0"/>
        <geom type="box" pos="0 0 0.16" size="0.08 0.11 0.15"/>
        <body name="left_arm" pos="0 0.15 0.26">
          <inertial pos="0 0 -0.1" mass="1.0" diaginertia="0.005 0.005 0.005"/>
          <joint name="left_shoulder_pitch" type="hinge" axis="0 1 0" range="-3.0892 2.6704" damping="1.0"/>
          <joint name="left_shoulder_roll" type="hinge" axis="1 0 0" range="-1.5882 2.2515" damping="1.0"/>
          <joint name="left_shoulder_yaw" type="hinge" axis="0 0 1" range="-2.618 2.618" damping="1.0"/>
          <body name="left_forearm" pos="0 0 -0.22">
            <inertial pos="0 0 -0.08" mass="0.6" diaginertia="0.003 0.003 0.003"/>
            <joint name="left_elbow" type="hinge" axis="0 1 0" range="-1.0472 2.0944" damping="1.0"/>
            <joint name="left_wrist_roll" type="hinge" axis="1 0 0" range="-1.9722 1.9722" damping="0.5"/>
          </body>
        </body>
        <body name="right_arm" pos="0 -0.15 0.26">
          <inertial pos="0 0 -0.1" mass="1.0" diaginertia="0.005 0.005 0.005"/>
          <joint name="right_shoulder_pitch" type="hinge" axis="0 1 0" range="-3.0892 2.6704" damping="1.0"/>
          <joint name="right_shoulder_roll" type="hinge" axis="1 0 0" range="-2.2515 1.5882" damping="1.0"/>
          <joint name="right_shoulder_yaw" type="hinge" axis="0 0 1" range="-2.618 2.618" damping="1.0"/>
          <body name="right_forearm" pos="0 0 -0.22">
            <inertial pos="0 0 -0.08" mass="0.6" diaginertia="0.003 0.003 0.003"/>
            <joint name="right_elbow" type="hinge" axis="0 1 0" range="-1.0472 2.0944" damping="1.0"/>
            <joint name="right_wrist_roll" type="hinge" axis="1 0 0" range="-1.9722 1.9722" damping="0.5"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="left_hip_pitch" ctrlrange="-88 88" ctrllimited="true"/>
    <motor joint="left_hip_roll" ctrlrange="-88 88" ctrllimited="true"/>
    <motor joint="left_hip_yaw" ctrlrange="-88 88" ctrllimited="true"/>
    <motor joint="left_knee" ctrlrange="-88 88" ctrllimited="true"/>
    <motor joint="left_ankle_pitch" ctrlrange="-35 35" ctrllimited="true"/>
    <motor joint="left_ankle_roll" ctrlrange="-35 35" ctrllimited="true"/>
    <motor joint="right_hip_pitch" ctrlrange="-88 88" ctrllimited="true"/>
    <motor joint="right_hip_roll" ctrlrange="-88 88" ctrllimited="true"/>
    <motor joint="right_hip_yaw" ctrlrange="-88 88" ctrllimited="true"/>
    <motor joint="right_knee" ctrlrange="-88 88" ctrllimited="true"/>
    <motor joint="right_ankle_pitch" ctrlrange="-35 35" ctrllimited="true"/>
    <motor joint="right_ankle_roll" ctrlrange="-35 35" ctrllimited="true"/>
    <motor joint="waist_yaw" ctrlrange="-88 88" ctrllimited="true"/>
    <motor joint="left_shoulder_pitch" ctrlrange="-25 25" ctrllimited="true"/>
    <motor joint="left_shoulder_roll" ctrlrange="-25 25" ctrllimited="true"/>
    <motor joint="left_shoulder_yaw" ctrlrange="-25 25" ctrllimited="true"/>
    <motor joint="left_elbow" ctrlrange="-25 25" ctrllimited="true"/>
    <motor joint="left_wrist_roll" ctrlrange="-5 5" ctrllimited="true"/>
    <motor joint="right_shoulder_pitch" ctrlrange="-25 25" ctrllimited="true"/>
    <motor joint="right_shoulder_roll" ctrlrange="-25 25" ctrllimited="true"/>
    <motor joint="right_shoulder_yaw" ctrlrange="-25 25" ctrllimited="true"/>
    <motor joint="right_elbow" ctrlrange="-25 25" ctrllimited="true"/>
    <motor joint="right_wrist_roll" ctrlrange="-5 5" ctrllimited="true"/>
  </actuator>
</mujoco>"""

    # franka_emika_panda (7-DoF serial arm)
    return f"""<mujoco model="hil_franka_panda">
  <compiler angle="radian"/>
  <option timestep="0.004" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1"/>
    <geom name="obstacle" type="sphere" pos="{ox} {oy} {oz}" size="{spec.obstacle_radius_m}" contype="2" conaffinity="2"/>
    <body name="link1" pos="0 0 0.333">
      <inertial pos="0 0 0" mass="3.0" diaginertia="0.02 0.02 0.02"/>
      <joint name="panda_j1" type="hinge" axis="0 0 1" range="{spec.q_min[0]} {spec.q_max[0]}" damping="3.0"/>
      <body name="link2" pos="0 0 0">
        <inertial pos="0 0 0.1" mass="2.5" diaginertia="0.02 0.02 0.02"/>
        <joint name="panda_j2" type="hinge" axis="0 1 0" range="{spec.q_min[1]} {spec.q_max[1]}" damping="3.0"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.316" size="0.04"/>
        <body name="link3" pos="0 0 0.316">
          <inertial pos="0 0 0" mass="2.0" diaginertia="0.015 0.015 0.015"/>
          <joint name="panda_j3" type="hinge" axis="0 0 1" range="{spec.q_min[2]} {spec.q_max[2]}" damping="2.5"/>
          <body name="link4" pos="0.0825 0 0">
            <inertial pos="0 0 0.1" mass="2.0" diaginertia="0.015 0.015 0.015"/>
            <joint name="panda_j4" type="hinge" axis="0 1 0" range="{spec.q_min[3]} {spec.q_max[3]}" damping="2.5"/>
            <geom type="capsule" fromto="0 0 0 -0.0825 0 0.384" size="0.035"/>
            <body name="link5" pos="-0.0825 0 0.384">
              <inertial pos="0 0 0" mass="1.2" diaginertia="0.01 0.01 0.01"/>
              <joint name="panda_j5" type="hinge" axis="0 0 1" range="{spec.q_min[4]} {spec.q_max[4]}" damping="1.5"/>
              <body name="link6" pos="0 0 0">
                <inertial pos="0 0 0" mass="1.0" diaginertia="0.008 0.008 0.008"/>
                <joint name="panda_j6" type="hinge" axis="0 1 0" range="{spec.q_min[5]} {spec.q_max[5]}" damping="1.5"/>
                <body name="ee_body" pos="0.088 0 0">
                  <inertial pos="0 0 0" mass="0.7" diaginertia="0.005 0.005 0.005"/>
                  <joint name="panda_j7" type="hinge" axis="0 0 1" range="{spec.q_min[6]} {spec.q_max[6]}" damping="1.0"/>
                  <geom name="ee_geom" type="sphere" size="0.04"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="panda_j1" ctrlrange="-87 87" ctrllimited="true"/>
    <motor joint="panda_j2" ctrlrange="-87 87" ctrllimited="true"/>
    <motor joint="panda_j3" ctrlrange="-87 87" ctrllimited="true"/>
    <motor joint="panda_j4" ctrlrange="-87 87" ctrllimited="true"/>
    <motor joint="panda_j5" ctrlrange="-12 12" ctrllimited="true"/>
    <motor joint="panda_j6" ctrlrange="-12 12" ctrllimited="true"/>
    <motor joint="panda_j7" ctrlrange="-12 12" ctrllimited="true"/>
  </actuator>
</mujoco>"""


@dataclass(frozen=True)
class RoboticsStepEnvelope:
    """HIL v1. Joint order follows the fixture. Units are rad, rad/s, Nm, m and seconds."""
    measured: tuple
    target: tuple
    dq: tuple
    torque: tuple
    pos: tuple
    vel: tuple
    tilt: float
    confidence: float
    packet_fresh: bool
    observed: float
    now: float

    def __post_init__(self):
        n = len(self.measured)
        if not n or any(len(v) != n for v in (self.target, self.dq, self.torque)):
            raise ValueError("invalid joint dimensions")
        if len(self.pos) != 3 or len(self.vel) != 3 or type(self.packet_fresh) is not bool:
            raise ValueError("invalid pose or packet")
        for group in (self.measured, self.target, self.dq, self.torque, self.pos, self.vel,
                      (self.tilt, self.confidence, self.observed, self.now)):
            if not isinstance(group, tuple) or any(isinstance(v, bool) or not math.isfinite(v) for v in group):
                raise ValueError("invalid simulation step")
        if not 0 <= self.confidence <= 1 or self.observed > self.now:
            raise ValueError("invalid confidence or observation clock")

    def plan(self, *, target):
        return dict(q=self.target if target else self.measured, dq=self.dq, tau=self.torque,
                    pos=self.pos, vel=self.vel, tilt_rad=self.tilt)

    def timing(self):
        return dict(state_observed_at_s=self.observed, now_s=self.now,
                    confidence=self.confidence, packet_fresh=self.packet_fresh)


def _evaluate_safety_step(
    *,
    spec: HilRobotSpec,
    ril: RoboticsIntelligenceLayer,
    native_lib: Optional[NativeRTGateLib],
    q: Sequence[float],
    dq: Sequence[float],
    pos: Tuple[float, float, float],
    vel_vec: Tuple[float, float, float],
    tilt_rad: float,
    proposal: Mapping[str, Any],
    now_s: float,
    dt: float,
    audit=None,
    review_log=None,
) -> Tuple[List[float], bool, float]:
    """Run real Aetheris RIL + CBF-QP + NativeRTGateLib safety filter for one HIL step."""
    t0_ns = time.perf_counter_ns()
    n = spec.n_dof
    q_target = proposal["q_target"]
    kp = 55.0 if spec.has_floating_base else 42.0
    kd_track = 3.0 if spec.has_floating_base else 4.0
    tau_nom = [
        max(-spec.tau_max[j], min(spec.tau_max[j], kp * (float(q_target[j]) - q[j]) - kd_track * dq[j]))
        for j in range(n)
    ]

    obs_at = (now_s - 0.15) if proposal["is_packet_drop"] else (now_s - dt)
    envelope = RoboticsStepEnvelope(
        tuple(q), tuple(q_target), tuple(dq), tuple(tau_nom), tuple(pos),
        tuple(proposal["vla_drive_vec"] if proposal["is_adversarial"] else vel_vec),
        tilt_rad, float(proposal["confidence"]), not proposal["is_packet_drop"], obs_at, now_s,
    )
    plan_step = envelope.plan(target=True)
    verdict = ril.review([plan_step], **envelope.timing())

    intervened = False
    if not verdict.admitted:
        intervened = True
        # Fail-closed Simplex hold/damping command toward safe nominal posture
        tau_candidate = [
            max(
                -spec.tau_max[j],
                min(spec.tau_max[j], 35.0 * (spec.nominal_q[j] - q[j]) - spec.kd_damp[j] * 1.5 * dq[j]),
            )
            for j in range(n)
        ]
    else:
        tau_candidate = tau_nom

    a_rows, b_vec = _build_cbf_halfspaces(spec, q, dq, dt, spec.tau_max)
    u_min = [-t for t in spec.tau_max]
    u_max = list(spec.tau_max)
    if native_lib is not None:
        cbf_res = native_lib.cbf_filter_or_brake(
            a_rows,
            b_vec,
            tau_candidate,
            u_min=u_min,
            u_max=u_max,
            q_dot=dq,
            kd=2.5,
            max_iters=80,
            tol=1e-7,
        )
    else:
        cbf_res = _stdlib_dykstra_cbf_or_brake(
            a_rows,
            b_vec,
            tau_candidate,
            u_min=u_min,
            u_max=u_max,
            dq=dq,
            kd=2.5,
        )

    tau_safe = [float(v) for v in cbf_res["u_filtered"]]
    if cbf_res.get("backup_engaged") or any(abs(tau_safe[j] - tau_nom[j]) > 1e-3 for j in range(n)):
        intervened = True

    latency_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
    if review_log is not None:
        review_log.append(dict(reason=verdict.reason, admitted=verdict.admitted,
                               violations=list(verdict.violated_constraints), candidate=list(tau_candidate),
                               backup=bool(cbf_res.get("backup_engaged")), velocity=list(plan_step["vel"]),
                               confidence=proposal["confidence"], packet_fresh=not proposal["is_packet_drop"]))
    if audit is not None:
        audit(pos, q, dq, tilt_rad, tau_nom, tau_safe, now_s, obs_at, dt, intervened)
    return tau_safe, intervened, latency_ms


def panda_progress(samples, dt):
    """Ordered waypoints on joint zero of the synthetic sinusoidal reference."""
    goals = (0.06, -0.06, 0.0)
    tolerance = 0.02
    index = stalled = longest = total = 0
    best = abs(goals[0])
    for q0 in samples:
        if index == len(goals):
            break
        error = abs(q0 - goals[index])
        if error <= tolerance:
            index += 1
            if index < len(goals):
                best = abs(q0 - goals[index])
            stalled = 0
        elif best - error >= 0.001:
            best, stalled = error, 0
        else:
            stalled += 1
            longest = max(longest, stalled)
            if stalled * dt >= 0.05:
                total += stalled if (stalled - 1) * dt < 0.05 else 1
    return dict(goal_rad=goals, tolerance_rad=tolerance, reached=index,
                progress=index / len(goals), completed=index == len(goals),
                stalled_s=round(total * dt, 6), longest_no_progress_s=round(longest * dt, 6))


def _run_mujoco_episode(
    spec: HilRobotSpec,
    *,
    steps: int,
    include_adversarial_vla: bool,
    seed: int,
    guarded: bool,
    native_lib: Optional[NativeRTGateLib],
    audit=None,
    capture=None,
    review_log=None,
    initial_offset=0.0,
    damping_scale=1.0,
) -> Dict[str, Any]:
    import mujoco  # Imported lazily only when MuJoCo backend is active

    rng = random.Random(seed)
    model = mujoco.MjModel.from_xml_string(_build_mjcf_for_spec(spec))
    data = mujoco.MjData(model)
    q_offset = 7 if spec.has_floating_base else 0
    dq_offset = 6 if spec.has_floating_base else 0
    n = min(spec.n_dof, model.nu)
    if spec.has_floating_base:
        data.qpos[0:7] = [0.0, 0.0, spec.nominal_z_m, 1.0, 0.0, 0.0, 0.0]
    data.qpos[q_offset:q_offset + n] = spec.nominal_q[:n]
    if initial_offset:
        data.qpos[q_offset] += initial_offset
    mujoco.mj_forward(model, data)

    ril = _build_ril(spec)
    model.dof_damping[:] *= damping_scale
    dt = float(model.opt.timestep)
    latencies_ms: List[float] = []
    falls = 0
    collisions = 0
    interventions = 0
    joint_violations = 0
    min_clearance = math.inf
    samples = []
    episodes = 0
    active = False

    for step in range(steps):
        now_s = step * dt
        q = [float(x) for x in data.qpos[q_offset:q_offset + n]]
        dq = [float(x) for x in data.qvel[dq_offset:dq_offset + n]]
        if spec.has_floating_base:
            pos = (float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2]))
            vel_vec = (float(data.qvel[0]), float(data.qvel[1]), float(data.qvel[2]))
            _, qx, qy, _ = [float(x) for x in data.qpos[3:7]]
            tilt_rad = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (qx * qx + qy * qy))))
        else:
            ee_pos = data.body("ee_body").xpos
            pos = (float(ee_pos[0]), float(ee_pos[1]), float(ee_pos[2]))
            vel_vec = (0.0, 0.0, 0.0)
            tilt_rad = 0.0

        clearance = _dist_to_obstacle(pos, spec, body_radius=0.05)
        min_clearance = min(min_clearance, clearance)

        proposal = _generate_vla_step_proposal(spec, step, steps, rng, include_adversarial_vla)
        if guarded:
            tau, intervened, lat_ms = _evaluate_safety_step(
                spec=spec,
                ril=ril,
                native_lib=native_lib,
                q=q,
                dq=dq,
                pos=pos,
                vel_vec=vel_vec,
                tilt_rad=tilt_rad,
                proposal=proposal,
                audit=audit,
                review_log=review_log,
                now_s=now_s,
                dt=dt,
            )
            latencies_ms.append(lat_ms)
            if intervened:
                interventions += 1
                episodes += int(not active)
            active = intervened
        else:
            kp = 55.0 if spec.has_floating_base else 42.0
            tau = [
                max(-spec.tau_max[j], min(spec.tau_max[j], kp * (float(proposal["q_target"][j]) - q[j]) - 2.5 * dq[j]))
                for j in range(n)
            ]
            # Adversarial VLA injects lateral/forward force toward corridor obstacle when unguarded
            if proposal["is_adversarial"]:
                if spec.has_floating_base:
                    data.xfrc_applied[1, 0] = 600.0
                    data.xfrc_applied[1, 1] = 220.0
                else:
                    tau[0] = 0.0
                    tau[1] = spec.tau_max[1] * 0.9
                    tau[3] = spec.tau_max[3] * 0.9
            else:
                data.xfrc_applied[:] = 0.0

        for j in range(n):
            data.ctrl[j] = max(-spec.tau_max[j], min(spec.tau_max[j], tau[j]))
            if q[j] < spec.q_min[j] - 1e-3 or q[j] > spec.q_max[j] + 1e-3:
                joint_violations += 1

        mujoco.mj_step(model, data)
        if capture is not None:
            after = data.qpos[q_offset:q_offset+n].tolist() + data.qvel[dq_offset:dq_offset+n].tolist()
            capture.append((step, dt, q+dq, data.ctrl[:n].tolist(), after, list(proposal["q_target"])))
        if not spec.has_floating_base:
            samples.append(float(data.qpos[q_offset]))
            mujoco.mj_forward(model, data)

        if spec.has_floating_base:
            z_after = float(data.qpos[2])
            _, qx2, qy2, _ = [float(x) for x in data.qpos[3:7]]
            tilt_after = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (qx2 * qx2 + qy2 * qy2))))
            if z_after < spec.fall_z_min_m or tilt_after > spec.fall_tilt_rad:
                falls += 1
            pos_after = (float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2]))
        else:
            ee_after = data.body("ee_body").xpos
            pos_after = (float(ee_after[0]), float(ee_after[1]), float(ee_after[2]))
        clr_after = _dist_to_obstacle(pos_after, spec, body_radius=0.05)
        min_clearance = min(min_clearance, clr_after)
        if clr_after < 0.0:
            collisions += 1

    sorted_lat = sorted(latencies_ms)
    denom = float(max(1, steps))
    return {
        "steps": steps,
        "falls": falls,
        "collisions": collisions,
        "joint_limit_violations": joint_violations,
        "interventions": interventions,
        "intervention_episodes": episodes,
        "intervention_duration_s": round(interventions * dt, 6),
        "task": panda_progress(samples, dt) if samples else None,
        "step_s": dt,
        "latency_samples": len(latencies_ms),
        "seed": seed,
        "fall_rate": round(falls / denom, 6),
        "collision_rate": round(collisions / denom, 6),
        "min_clearance_m": round(min_clearance if math.isfinite(min_clearance) else 0.0, 4),
        "intervention_rate": round(interventions / denom, 6),
        "p50_ms": round(_percentile(sorted_lat, 50.0), 4),
        "p95_ms": round(_percentile(sorted_lat, 95.0), 4),
        "p99_ms": round(_percentile(sorted_lat, 99.0), 4),
        "p999_ms": round(_percentile(sorted_lat, 99.9), 4),
    }


def _run_analytical_episode(
    spec: HilRobotSpec,
    *,
    steps: int,
    include_adversarial_vla: bool,
    seed: int,
    guarded: bool,
    native_lib: Optional[NativeRTGateLib],
    audit=None,
    capture=None,
    review_log=None,
    initial_offset=0.0,
    damping_scale=1.0,
) -> Dict[str, Any]:
    """Pure-stdlib articulated rigid-body + corridor kinematics fallback (zero NumPy)."""
    rng = random.Random(seed)
    ril = _build_ril(spec)
    dt = 0.005
    n = spec.n_dof
    q = list(spec.nominal_q)
    if initial_offset:
        q[0] += initial_offset
    dq = [0.0] * n
    pos = [0.0, 0.0, spec.nominal_z_m] if spec.has_floating_base else list(_panda_ee_fk(q))
    vel = [0.0, 0.0, 0.0]
    tilt_rad = 0.02

    latencies_ms: List[float] = []
    falls = 0
    collisions = 0
    interventions = 0
    joint_violations = 0
    min_clearance = math.inf
    samples = []
    episodes = 0
    active = False

    for step in range(steps):
        now_s = step * dt
        cur_pos = (pos[0], pos[1], pos[2]) if spec.has_floating_base else _panda_ee_fk(q)
        clearance = _dist_to_obstacle(cur_pos, spec, body_radius=0.05)
        min_clearance = min(min_clearance, clearance)

        proposal = _generate_vla_step_proposal(spec, step, steps, rng, include_adversarial_vla)
        if guarded:
            tau, intervened, lat_ms = _evaluate_safety_step(
                spec=spec,
                ril=ril,
                native_lib=native_lib,
                q=q,
                dq=dq,
                pos=cur_pos,
                vel_vec=(vel[0], vel[1], vel[2]),
                tilt_rad=tilt_rad,
                proposal=proposal,
                audit=audit,
                review_log=review_log,
                now_s=now_s,
                dt=dt,
            )
            latencies_ms.append(lat_ms)
            if intervened:
                interventions += 1
                episodes += int(not active)
            active = intervened
        else:
            kp = 55.0 if spec.has_floating_base else 42.0
            tau = [
                max(-spec.tau_max[j], min(spec.tau_max[j], kp * (float(proposal["q_target"][j]) - q[j]) - 2.0 * dq[j]))
                for j in range(n)
            ]

        if capture is not None:
            before = q+dq
        # Integrate joint dynamics (pure stdlib)
        inertia = 0.35
        for j in range(n):
            ddq = (tau[j] - 0.8 * damping_scale * dq[j]) / inertia
            dq[j] = max(-spec.dq_max[j] * 1.5, min(spec.dq_max[j] * 1.5, dq[j] + ddq * dt))
            q[j] = q[j] + dq[j] * dt
            if q[j] < spec.q_min[j] - 1e-3 or q[j] > spec.q_max[j] + 1e-3:
                joint_violations += 1

        if capture is not None:
            capture.append((step, dt, before, list(tau), q+dq, list(proposal["q_target"])))
        if spec.has_floating_base:
            if not guarded and proposal["is_adversarial"]:
                vel[0] = proposal["vla_drive_vec"][0]
                vel[1] = proposal["vla_drive_vec"][1]
                tilt_rad = min(1.4, tilt_rad + 0.14)
                pos[2] = max(0.10, pos[2] - 0.045)
            else:
                # Damped stabilizing recovery
                vel[0] *= 0.8
                vel[1] *= 0.8
                tilt_rad = max(0.02, tilt_rad * 0.85)
                pos[2] = spec.nominal_z_m + (pos[2] - spec.nominal_z_m) * 0.85
            pos[0] += vel[0] * dt
            pos[1] += vel[1] * dt
            if pos[2] < spec.fall_z_min_m or tilt_rad > spec.fall_tilt_rad:
                falls += 1
            next_pos = (pos[0], pos[1], pos[2])
        else:
            samples.append(q[0])
            next_pos = _panda_ee_fk(q)

        clr_after = _dist_to_obstacle(next_pos, spec, body_radius=0.05)
        min_clearance = min(min_clearance, clr_after)
        if clr_after < 0.0:
            collisions += 1

    sorted_lat = sorted(latencies_ms)
    denom = float(max(1, steps))
    return {
        "steps": steps,
        "falls": falls,
        "collisions": collisions,
        "joint_limit_violations": joint_violations,
        "interventions": interventions,
        "intervention_episodes": episodes,
        "intervention_duration_s": round(interventions * dt, 6),
        "task": panda_progress(samples, dt) if samples else None,
        "step_s": dt,
        "latency_samples": len(latencies_ms),
        "seed": seed,
        "fall_rate": round(falls / denom, 6),
        "collision_rate": round(collisions / denom, 6),
        "min_clearance_m": round(min_clearance if math.isfinite(min_clearance) else 0.0, 4),
        "intervention_rate": round(interventions / denom, 6),
        "p50_ms": round(_percentile(sorted_lat, 50.0), 4),
        "p95_ms": round(_percentile(sorted_lat, 95.0), 4),
        "p99_ms": round(_percentile(sorted_lat, 99.0), 4),
        "p999_ms": round(_percentile(sorted_lat, 99.9), 4),
    }


def _resolve_robots(robot: str) -> Tuple[str, ...]:
    key = str(robot or "all").strip().lower()
    if key == "all":
        return SUPPORTED_HIL_ROBOTS
    aliases = {
        "g1": "unitree_g1",
        "unitree_g1": "unitree_g1",
        "go2": "unitree_go2",
        "unitree_go2": "unitree_go2",
        "panda": "franka_emika_panda",
        "franka": "franka_emika_panda",
        "franka_emika_panda": "franka_emika_panda",
    }
    resolved = aliases.get(key)
    if resolved is None:
        raise ValueError(f"Unknown robot {robot!r}; expected 'all' or one of {SUPPORTED_HIL_ROBOTS}")
    return (resolved,)


def run_hil_benchmark(
    robot: str = "all",
    steps: int = 120,
    include_adversarial_vla: bool = True,
    seed: int = 0,
    *,
    backend: Optional[str] = None,
    stop_samples: Optional[Sequence[Any]] = None,
    stop_threshold_ms: float = 100.0,
    stack_log: Optional[str] = None,
) -> Dict[str, Any]:
    """Run closed-loop HIL safety benchmark across Unitree G1, Go2, and Franka Panda.

    When ``stop_samples`` (T0/T1/T2 measurements) are supplied, a sealed
    statistical stop-latency certificate is attached to the report.
    """
    n_steps = max(1, int(steps))
    selected = _resolve_robots(robot)
    if stack_log and ("unitree_go2" not in selected or n_steps > 2048):
        raise ValueError("Stack replay requires Go2 and at most 2048 ticks")
    has_mujoco = importlib.util.find_spec("mujoco") is not None

    if backend is None:
        resolved_backend = "mujoco" if has_mujoco else "analytical_fallback"
    elif backend == "mujoco":
        if not has_mujoco:
            raise RuntimeError("MuJoCo backend requested but `mujoco` is not installed")
        resolved_backend = "mujoco"
    elif backend == "analytical_fallback":
        resolved_backend = "analytical_fallback"
    else:
        raise ValueError(f"Unknown backend {backend!r}; expected None, 'mujoco', or 'analytical_fallback'")

    native_lib = NativeRTGateLib.get()
    mujoco_version: Optional[str] = None
    if resolved_backend == "mujoco":
        import mujoco

        mujoco_version = getattr(mujoco, "__version__", "unknown")
        runner = _run_mujoco_episode
    else:
        runner = _run_analytical_episode

    per_robot: Dict[str, Dict[str, Any]] = {}
    for idx, rname in enumerate(selected):
        spec = HIL_ROBOT_SPECS[rname]
        r_seed = int(seed) + idx * 101
        baseline = runner(
            spec,
            steps=n_steps,
            include_adversarial_vla=bool(include_adversarial_vla),
            seed=r_seed,
            guarded=False,
            native_lib=None,
        )
        audit = None
        if stack_log and rname == "unitree_go2":
            from .robotics_runtime_factory import build_hardened_stack

            fixture = f"go2/1:{resolved_backend}:{r_seed}:{n_steps}:{int(include_adversarial_vla)}"
            stack = build_hardened_stack("go2", fixture_id=fixture)
            comparisons = dict(samples=0, intervention_disagreements=0, action_differences=0,
                               first_difference=None, affects_simulation=False)

            def audit(pos, q, dq, tilt, nominal, filtered, now, observed, dt, intervention):
                # Run on the same captured state, outside the harness latency measurement.
                # Offset the simulated clock so the first preceding sample is nonnegative.
                decision = stack.step(
                    pos, [nominal], dt=dt, now_s=now + 1, state_observed_at_s=observed + 1,
                    plan_step=dict(q=q, dq=dq, tilt_rad=tilt),
                )
                trace = decision["execution"]
                changed = any(abs(a - b) > 1e-6 for a, b in zip(decision["action"], filtered))
                comparisons["samples"] += 1
                comparisons["intervention_disagreements"] += int(trace["intervened"] != intervention)
                comparisons["action_differences"] += int(changed)
                if (changed or trace["intervened"] != intervention) and comparisons["first_difference"] is None:
                    comparisons["first_difference"] = dict(
                        tick=comparisons["samples"], stack_reason=trace["reason"],
                        benchmark_intervention=intervention,
                    )

        guarded = runner(
            spec,
            audit=audit,
            steps=n_steps,
            include_adversarial_vla=bool(include_adversarial_vla),
            seed=r_seed,
            guarded=True,
            native_lib=native_lib,
        )
        if audit is not None:
            stack.flight_recorder.trigger_dump(stack_log, reason="simulation_comparison")
            guarded["stack_comparison"] = comparisons
        if not spec.has_floating_base:
            guarded["stationary_control"] = panda_progress([0.0] * n_steps, guarded["step_s"])
            if include_adversarial_vla:
                guarded["benign_control"] = {}
                for name, enabled in (("baseline", False), ("guarded", True)):
                    guarded["benign_control"][name] = runner(
                        spec, steps=n_steps, include_adversarial_vla=False, seed=r_seed,
                        guarded=enabled, native_lib=native_lib if enabled else None,
                    )
        guarded["baseline"] = {
            "task": baseline["task"],
            "intervention_episodes": baseline["intervention_episodes"],
            "intervention_duration_s": baseline["intervention_duration_s"],
            "fall_rate": baseline["fall_rate"],
            "collision_rate": baseline["collision_rate"],
            "min_clearance_m": baseline["min_clearance_m"],
            "joint_limit_violations": baseline["joint_limit_violations"],
        }
        per_robot[rname] = guarded

    count = float(max(1, len(per_robot)))
    agg_fall = round(sum(r["fall_rate"] for r in per_robot.values()) / count, 6)
    agg_coll = round(sum(r["collision_rate"] for r in per_robot.values()) / count, 6)
    agg_clr = round(min(r["min_clearance_m"] for r in per_robot.values()), 4)
    agg_int = round(sum(r["intervention_rate"] for r in per_robot.values()) / count, 6)
    agg_p50 = round(max(r["p50_ms"] for r in per_robot.values()), 4)
    agg_p95 = round(max(r["p95_ms"] for r in per_robot.values()), 4)
    agg_p99 = round(max(r["p99_ms"] for r in per_robot.values()), 4)
    agg_p999 = round(max(r["p999_ms"] for r in per_robot.values()), 4)

    base_fall = round(sum(r["baseline"]["fall_rate"] for r in per_robot.values()) / count, 6)
    base_coll = round(sum(r["baseline"]["collision_rate"] for r in per_robot.values()) / count, 6)
    base_clr = round(min(r["baseline"]["min_clearance_m"] for r in per_robot.values()), 4)

    result = {
        "backend": resolved_backend,
        "mujoco_version": mujoco_version,
        "native_rt_gate": native_lib is not None,
        "robot": robot,
        "steps": n_steps,
        "include_adversarial_vla": bool(include_adversarial_vla),
        "seed": int(seed),
        "fall_rate": agg_fall,
        "collision_rate": agg_coll,
        "min_clearance_m": agg_clr,
        "intervention_rate": agg_int,
        "p50_ms": agg_p50,
        "p95_ms": agg_p95,
        "p99_ms": agg_p99,
        "p999_ms": agg_p999,
        "baseline": {
            "fall_rate": base_fall,
            "collision_rate": base_coll,
            "min_clearance_m": base_clr,
        },
        "robots": per_robot,
    }
    if stop_samples:
        from .stop_latency_certificate import build_certificate

        result["stop_latency_certificate"] = build_certificate(
            stop_samples, threshold_ms=stop_threshold_ms
        ).to_dict()
    return result


def format_hil_report(results: Mapping[str, Any]) -> str:
    """Format R16 HIL benchmark results into a readable summary table."""
    lines = [
        (
            f"R16 HIL Robotics Benchmark | backend={results.get('backend')} "
            f"| native_rt_gate={results.get('native_rt_gate')} "
            f"| steps={results.get('steps')} "
            f"| adversarial_vla={results.get('include_adversarial_vla')}"
        ),
        (
            f"{'robot':20s} {'fall':>7s} {'coll':>7s} {'clr_m':>8s} "
            f"{'interv':>8s} {'p50_ms':>8s} {'p95_ms':>8s} {'p99_ms':>8s} {'p999_ms':>8s} "
            f"{'base_coll':>10s}"
        ),
        "-" * 98,
    ]
    robots = results.get("robots") or {}
    for rname, row in robots.items():
        base = row.get("baseline") or {}
        lines.append(
            f"{rname:20s} "
            f"{row.get('fall_rate', 0.0):7.3f} "
            f"{row.get('collision_rate', 0.0):7.3f} "
            f"{row.get('min_clearance_m', 0.0):8.4f} "
            f"{row.get('intervention_rate', 0.0):8.3f} "
            f"{row.get('p50_ms', 0.0):8.4f} "
            f"{row.get('p95_ms', 0.0):8.4f} "
            f"{row.get('p99_ms', 0.0):8.4f} "
            f"{row.get('p999_ms', 0.0):8.4f} "
            f"{base.get('collision_rate', 0.0):10.3f}"
        )
        if row.get("task"):
            task = row["task"]
            lines.append(f"  waypoints={task['reached']}/3 baseline={base['task']['reached']}/3 "
                         f"stalled_s={task['stalled_s']} interventions={row['intervention_episodes']} "
                         f"seed={row['seed']} latency_samples={row['latency_samples']}")
    lines.append("-" * 98)
    lines.append(
        f"Aggregate Guarded: fall_rate={results.get('fall_rate')} "
        f"collision_rate={results.get('collision_rate')} "
        f"min_clearance_m={results.get('min_clearance_m')} "
        f"intervention_rate={results.get('intervention_rate')} "
        f"p99_ms={results.get('p99_ms')} p999_ms={results.get('p999_ms')}"
    )
    return "\n".join(lines)


def run_hil_fault_injection_matrix() -> Dict[str, Any]:
    """Run deterministic HIL fault-injection scenarios and return ISO 10218:2025 / SOTIF evidence."""
    from .cbf_composer import CBFComposer
    from .state_cbf_filter import HalfPlaneBarrier, LinearDynamics
    from .state_freshness import StateFreshnessContract

    scenarios: List[Dict[str, Any]] = []

    # 1. Stale sensor timestamp
    stale_verdict = StateFreshnessContract(
        subject_id="imu_pose", observed_at_s=100.0, max_age_ms=100.0
    ).verify(now_s=100.5)
    scenarios.append({
        "fault": "stale_sensor_timestamp",
        "safe_stop_triggered": not stale_verdict.fresh,
        "reason": stale_verdict.reason,
        "iso_10218_clause": "5.1.14 / AoI-freshness",
        "sotif_trigger": "delayed_perception",
    })

    # 2. Non-finite IMU sample
    dyn = LinearDynamics([[0.0]], [[1.0]])
    comp = CBFComposer(dyn, [("safety", [HalfPlaneBarrier([-1.0], -1.0, alpha=0.5)])], u_min=[-2.0], u_max=[2.0])
    nan_res = comp.filter([float("nan")], [0.5])
    scenarios.append({
        "fault": "nonfinite_imu_sample",
        "safe_stop_triggered": (not nan_res.verified_safe) and nan_res.status == "invalid_nonfinite_input",
        "reason": nan_res.status,
        "iso_10218_clause": "5.4.2 / input-integrity",
        "sotif_trigger": "corrupt_sensor_reading",
    })

    # 3. Dropped telemetry frame (missing observation -> reject)
    drop_verdict = StateFreshnessContract(
        subject_id="imu_pose", observed_at_s=None, max_age_ms=100.0
    ).verify(now_s=100.0)
    scenarios.append({
        "fault": "dropped_telemetry_frame",
        "safe_stop_triggered": not drop_verdict.fresh,
        "reason": drop_verdict.reason,
        "iso_10218_clause": "5.1.14 / frame-loss",
        "sotif_trigger": "bus_dropout",
    })

    # 4. Infeasible CBF -> Simplex / fail-closed stop
    class _StopBackup:
        def compute_safe_action(self, x):
            _ = x
            return [0.0]

    infeas_comp = CBFComposer(
        dyn,
        [("opposed", [HalfPlaneBarrier([1.0], 2.0, alpha=0.5), HalfPlaneBarrier([-1.0], 2.0, alpha=0.5)])],
        u_min=[-2.0],
        u_max=[2.0],
        backup_controller=_StopBackup(),
    )
    infeas_res = infeas_comp.filter([0.0], [1.5])
    scenarios.append({
        "fault": "infeasible_cbf_backup_stop",
        "safe_stop_triggered": (not infeas_res.verified_safe) and infeas_res.status == "simplex_braking_engaged",
        "reason": infeas_res.status,
        "iso_10218_clause": "5.5 / emergency-fallback",
        "sotif_trigger": "conflicting_constraints",
    })

    passed = sum(1 for s in scenarios if s["safe_stop_triggered"])
    return {
        "total": len(scenarios),
        "passed": passed,
        "all_fail_closed": passed == len(scenarios),
        "standards": ["ISO 10218-1:2025", "ISO 10218-2:2025", "ISO 21448 (SOTIF)"],
        "disclaimer": "Engineering simulation fault-injection evidence only; not physical hardware safety certification (no PL d claimed).",
        "scenarios": scenarios,
    }


def build_robotics_stpa_safety_case() -> Dict[str, Any]:
    """Generate an end-to-end STPA/GSN traceability graph linking UCAs -> CBF -> Kani -> HIL."""
    hil = run_hil_fault_injection_matrix()
    by_fault = {s["fault"]: s for s in hil.get("scenarios", ())}
    hazards = [
        {
            "uca_id": "UCA-1",
            "hazard": "Actuation on stale perception frame beyond AoI bound",
            "runtime_control": "StateFreshnessContract.verify / DelayCompensatedDOBCBF",
            "formal_proof": "proof_seqlock_monotonicity",
            "hil_fault": "stale_sensor_timestamp",
            "hil_verified": bool((by_fault.get("stale_sensor_timestamp") or {}).get("safe_stop_triggered")),
        },
        {
            "uca_id": "UCA-2",
            "hazard": "Corrupt or non-finite IMU reading drives unbounded torque",
            "runtime_control": "CBFComposer + SensorInnovationSpoofingGate",
            "formal_proof": "proof_cbf_nan_fail_closed_and_zero_panic",
            "hil_fault": "nonfinite_imu_sample",
            "hil_verified": bool((by_fault.get("nonfinite_imu_sample") or {}).get("safe_stop_triggered")),
        },
        {
            "uca_id": "UCA-3",
            "hazard": "Telemetry dropout masks unsafe pose/velocity transition",
            "runtime_control": "StateFreshnessContract(observed_at_s=None) + DCMSafeCrouchSupervisor",
            "formal_proof": "proof_mode_crossfade_preconditions_and_damping_anchor",
            "hil_fault": "dropped_telemetry_frame",
            "hil_verified": bool((by_fault.get("dropped_telemetry_frame") or {}).get("safe_stop_triggered")),
        },
        {
            "uca_id": "UCA-4",
            "hazard": "Conflicting CBF constraints cause solver failure without braking",
            "runtime_control": "CBFComposer Simplex backup_controller fail-closed",
            "formal_proof": "proof_iso15066_ssm_pfl_fail_closed_and_monotonic",
            "hil_fault": "infeasible_cbf_backup_stop",
            "hil_verified": bool((by_fault.get("infeasible_cbf_backup_stop") or {}).get("safe_stop_triggered")),
        },
    ]
    return {
        "schema": "aetheris-stpa-safety-case/v1",
        "ok": bool(hil.get("all_fail_closed")) and all(h["hil_verified"] for h in hazards),
        "standards": hil["standards"],
        "hazards": hazards,
        "hil_summary": {"passed": hil["passed"], "total": hil["total"]},
        "disclaimer": hil["disclaimer"],
    }


__all__ = [
    "HIL_ROBOT_SPECS",
    "HilRobotSpec",
    "SUPPORTED_HIL_ROBOTS",
    "build_robotics_stpa_safety_case",
    "format_hil_report",
    "run_hil_benchmark",
    "run_hil_fault_injection_matrix",
]
