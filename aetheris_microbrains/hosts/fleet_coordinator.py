"""Fleet coordination: assignment, bridge routing and delay-robust distributed CBF.

Ties the fleet pieces together end to end:

1. :class:`~aetheris_microbrains.hosts.rmf_fleet_adapter` assigns tasks to robots,
2. :class:`~aetheris_microbrains.hosts.zenoh_bridge` plans the ROS <-> Zenoh routes,
3. same-time-step path conflicts are detected and resolved by priority,
4. a per-robot control law adds pairwise CBF-style repulsion from a *delayed*
   neighbour snapshot, so the control remains defined under communication lag.

Pure stdlib; positions are 2-D tuples.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .rmf_fleet_adapter import (
    AssignmentResult,
    Conflict,
    Delay,
    FleetTask,
    RobotState,
    award,
    deconflict,
    resolve_conflicts,
)
from .zenoh_bridge import BridgeRoute, plan_bridge

Point = Tuple[float, float]


class DelayedNeighborBuffer:
    """Timestamped fixed-delay snapshot of fleet positions (models comm latency)."""

    def __init__(self, delay_steps: int = 0, max_age_s: Optional[float] = None):
        if delay_steps < 0:
            raise ValueError("delay_steps must be >= 0")
        if max_age_s is not None and (not math.isfinite(float(max_age_s)) or float(max_age_s) <= 0.0):
            raise ValueError("max_age_s must be a finite positive number or None")
        self.delay_steps = int(delay_steps)
        self.max_age_s = None if max_age_s is None else float(max_age_s)
        self._history: Deque[Tuple[float, Dict[str, Point]]] = deque(maxlen=self.delay_steps + 1)

    def push(self, positions: Mapping[str, Sequence[float]], now_s: Optional[float] = None) -> None:
        snapshot = {str(k): (float(v[0]), float(v[1])) for k, v in positions.items()}
        ts = time.monotonic() if now_s is None else float(now_s)
        if not math.isfinite(ts):
            raise ValueError("now_s must be finite")
        self._history.append((ts, snapshot))

    def latest_entry(self) -> Tuple[Optional[float], Dict[str, Point]]:
        if not self._history:
            return None, {}
        ts, snapshot = self._history[0]
        return ts, dict(snapshot)

    def latest(self) -> Dict[str, Point]:
        return self.latest_entry()[1]

    def age_s(self, now_s: Optional[float] = None) -> float:
        ts, _ = self.latest_entry()
        if ts is None:
            return math.inf
        now = time.monotonic() if now_s is None else float(now_s)
        return max(0.0, now - ts)


@dataclass
class FleetPlan:
    assignments: Dict[str, str] = field(default_factory=dict)
    unassigned: List[str] = field(default_factory=list)
    routes: List[BridgeRoute] = field(default_factory=list)
    conflicts: List[Conflict] = field(default_factory=list)
    delays: List[Delay] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "assignments": dict(self.assignments),
            "unassigned": list(self.unassigned),
            "routes": [r.to_dict() for r in self.routes],
            "conflicts": [{"a": c.robot_a, "b": c.robot_b, "step": c.step, "distance": c.distance} for c in self.conflicts],
            "delays": [{"robot": d.robot, "steps": d.steps, "reason": d.reason} for d in self.delays],
        }


def _project_2d(
    u_nominal: Sequence[float],
    rows: Sequence[Point],
    bounds: Sequence[float],
    lo: Point,
    hi: Point,
    *,
    iters: int = 300,
) -> Tuple[List[float], float, bool]:
    """Dykstra projection of a 2-D control onto halfspaces ``a . u >= b`` and a box."""
    u = [float(u_nominal[0]), float(u_nominal[1])]
    corrections = [[0.0, 0.0] for _ in range(len(rows) + 1)]
    for _ in range(max(1, iters)):
        for idx, (a, b) in enumerate(zip(rows, bounds)):
            z = [u[0] + corrections[idx][0], u[1] + corrections[idx][1]]
            norm2 = a[0] * a[0] + a[1] * a[1]
            if norm2 <= 0.0:
                continue
            excess = a[0] * z[0] + a[1] * z[1] - b
            y = [z[0] - excess * a[0] / norm2, z[1] - excess * a[1] / norm2] if excess < 0.0 else z
            corrections[idx] = [z[0] - y[0], z[1] - y[1]]
            u = y
        z = [u[0] + corrections[-1][0], u[1] + corrections[-1][1]]
        y = [min(hi[0], max(lo[0], z[0])), min(hi[1], max(lo[1], z[1]))]
        corrections[-1] = [z[0] - y[0], z[1] - y[1]]
        u = y
    residual = max([0.0] + [max(0.0, b - (a[0] * u[0] + a[1] * u[1])) for a, b in zip(rows, bounds)])
    feasible = residual <= 1e-6 and all(lo[i] - 1e-9 <= u[i] <= hi[i] + 1e-9 for i in range(2))
    return u, residual, feasible


class InfeasibleCBFError(RuntimeError):
    """Raised when no control satisfies the CBF constraints and the control box."""


def _finite(*values: float) -> bool:
    return all(math.isfinite(float(v)) for v in values)


def unit_vector_error_bound(distance: float, position_uncertainty: float) -> float:
    """Strict upper bound on ``||rhat_true - rhat_nominal||``.

    With ``r_true = r_nom + delta`` and ``||delta|| <= e``, the maximal angle
    between the two vectors satisfies ``sin(theta_max) = e / d`` (tangent from
    the origin to the uncertainty ball).  Therefore::

        ||rhat_true - rhat_nom|| = 2 sin(theta/2) <= sqrt(2 (1 - cos theta_max))

    with ``cos theta_max = sqrt(1 - (e/d)^2)``.  The bound is capped at 2 (the
    diameter of the unit circle) and also capped by the conservative
    ``2e/(d-e)`` estimate.  Returns 0 when ``e == 0`` and 2 when ``e >= d``
    (the true direction is then unconstrained).
    """
    d = float(distance)
    e = max(0.0, float(position_uncertainty))
    if not (math.isfinite(d) and math.isfinite(e)) or d <= 0.0:
        return 2.0
    if e <= 0.0:
        return 0.0
    if e >= d:
        return 2.0
    cos_theta = math.sqrt(max(0.0, 1.0 - (e / d) ** 2))
    exact = math.sqrt(max(0.0, 2.0 * (1.0 - cos_theta)))
    coarse = 2.0 * e / (d - e)
    return min(2.0, exact, coarse)


@dataclass(frozen=True)
class NeighborUncertainty:
    """Conservative uncertainty of one delayed neighbour state."""

    position_m: float = 0.0
    speed_mps: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.position_m) and self.position_m >= 0.0):
            raise ValueError("position_m must be finite and non-negative")
        if not (math.isfinite(self.speed_mps) and self.speed_mps >= 0.0):
            raise ValueError("speed_mps must be finite and non-negative")


@dataclass
class DistributedCBFResult:
    """Result of a delay-aware pairwise distance HOCBF projection."""

    u_safe: List[float]
    verified_safe: bool
    invariant_ok: bool
    min_barrier: float
    min_hdot: float
    min_psi1: float
    residual: float
    relative_degree: int = 2
    delayed_neighbors: Dict[str, Tuple[Point, Point]] = field(default_factory=dict)
    active_constraints: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "u_safe": list(self.u_safe),
            "verified_safe": self.verified_safe,
            "invariant_ok": self.invariant_ok,
            "min_barrier": round(self.min_barrier, 6) if math.isfinite(self.min_barrier) else None,
            "min_hdot": round(self.min_hdot, 6) if math.isfinite(self.min_hdot) else None,
            "min_psi1": round(self.min_psi1, 6) if math.isfinite(self.min_psi1) else None,
            "relative_degree": self.relative_degree,
            "residual": round(self.residual, 8),
            "delayed_neighbors": {k: [list(v[0]), list(v[1])] for k, v in self.delayed_neighbors.items()},
            "active_constraints": list(self.active_constraints),
            "reason": self.reason,
        }


@dataclass
class DistributedCBFFilter:
    """Second-order (HOCBF) pairwise distance filter for 2-D acceleration inputs.

    For ``r = p_i - p_j``, ``d = ||r||``, ``rhat = r/d`` and ``h = d - d_min``::

        hdot  = rhat . (v_i - v_j)
        hddot = rhat . (a_i - a_j) + (||v_rel||^2 - hdot^2) / d
        psi1  = hdot + k1 h
        psi2  = hddot + k1 hdot + k2 psi1  >= 0

    The decision variable is the acceleration ``a_i`` (relative degree 2), so
    the constraint row is ``rhat`` and::

        rhat . a_i >= -drift - k1 hdot - k2 psi1 + rhat . a_j

    When the neighbour acceleration ``a_j`` is unknown the last term is bounded
    by ``neighbor_accel_bound`` (worst case, conservative).  Neighbour states
    are the delayed snapshots, so any guarantee is relative to the information
    actually available (standard for networked CBFs).

    ``verified_safe`` means the projection onto the constraint intersection and
    the control box succeeded.  ``invariant_ok`` additionally requires
    ``h >= 0`` and ``psi1 >= 0``: a feasible projection can still exist after
    the invariant was already violated, in which case the filter pushes back
    but cannot certify safety.
    """

    min_separation: float = 0.5
    k1: float = 1.0
    k2: float = 1.0
    u_min: Point = (-2.0, -2.0)
    u_max: Point = (2.0, 2.0)
    neighbor_accel_bound: float = 2.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.min_separation) and self.min_separation >= 0.0):
            raise ValueError("min_separation must be finite and non-negative")
        if not (math.isfinite(self.k1) and self.k1 > 0.0 and math.isfinite(self.k2) and self.k2 > 0.0):
            raise ValueError("k1 and k2 must be finite and positive")
        if not _finite(*self.u_min, *self.u_max):
            raise ValueError("u_min/u_max must be finite")
        if self.u_min[0] > self.u_max[0] or self.u_min[1] > self.u_max[1]:
            raise ValueError("u_min must be <= u_max componentwise")
        if not (math.isfinite(self.neighbor_accel_bound) and self.neighbor_accel_bound >= 0.0):
            raise ValueError("neighbor_accel_bound must be finite and non-negative")

    def filter(
        self,
        name: str,
        position: Point,
        velocity: Point,
        neighbors: Mapping[str, Tuple[Point, ...]],
        u_nominal: Sequence[float],
        neighbor_uncertainty: Optional[Mapping[str, NeighborUncertainty]] = None,
    ) -> DistributedCBFResult:
        pos = (float(position[0]), float(position[1]))
        vel = (float(velocity[0]), float(velocity[1]))
        u_nom = [float(u_nominal[0]), float(u_nominal[1])]
        zero = [min(self.u_max[0], max(self.u_min[0], 0.0)), min(self.u_max[1], max(self.u_min[1], 0.0))]
        if not _finite(*pos, *vel, *u_nom):
            return DistributedCBFResult(zero, False, False, -math.inf, -math.inf, -math.inf, math.inf,
                                        reason="non_finite_input")
        rows: List[Point] = []
        bounds: List[float] = []
        labels: List[str] = []
        delayed: Dict[str, Tuple[Point, Point]] = {}
        min_h = math.inf
        min_hdot = math.inf
        min_psi1 = math.inf
        for other in sorted(neighbors):
            if other == name:
                continue
            entry = tuple(neighbors[other])
            if len(entry) < 2:
                return DistributedCBFResult(zero, False, False, -math.inf, -math.inf, -math.inf, math.inf,
                                            reason=f"malformed_neighbor:{other}")
            pj = (float(entry[0][0]), float(entry[0][1]))
            vj = (float(entry[1][0]), float(entry[1][1]))
            aj = None
            if len(entry) > 2 and entry[2] is not None:
                aj = (float(entry[2][0]), float(entry[2][1]))
            if not _finite(*pj, *vj) or (aj is not None and not _finite(*aj)):
                return DistributedCBFResult(zero, False, False, -math.inf, -math.inf, -math.inf, math.inf,
                                            reason=f"non_finite_neighbor:{other}")
            delayed[other] = (pj, vj)
            dx, dy = pos[0] - pj[0], pos[1] - pj[1]
            dist = math.hypot(dx, dy)
            vrx, vry = vel[0] - vj[0], vel[1] - vj[1]
            unc = None if neighbor_uncertainty is None else neighbor_uncertainty.get(other)
            pos_rad = 0.0 if unc is None else max(0.0, float(unc.position_m))
            spd_rad = 0.0 if unc is None else max(0.0, float(unc.speed_mps))
            if dist < 1e-9:
                rx, ry = ((1.0, 0.0) if name <= other else (-1.0, 0.0))
                hdot_nom = 0.0
            else:
                rx, ry = dx / dist, dy / dist
                hdot_nom = rx * vrx + ry * vry
            # Uncertainty bounds on the true state: separation in
            # [d-pos_rad, d+pos_rad], relative speed direction error bounded by
            # hdot_err. h_lo/hdot_lo/psi1_lo are the conservative (worst-case)
            # values used for reporting and invariant checking.
            h_lo = dist - pos_rad - self.min_separation
            # Strict direction-error bound: |rhat_true - rhat_nom| <= dir_err.
            dir_err = unit_vector_error_bound(dist, pos_rad)
            # |hdot_true - hdot_nom| <= dir_err ||v_rel|| + ||delta_v||.
            hdot_err = dir_err * math.hypot(vrx, vry) + spd_rad
            hdot_lo = hdot_nom - hdot_err
            psi1_lo = hdot_lo + self.k1 * h_lo
            min_h = min(min_h, h_lo)
            min_hdot = min(min_hdot, hdot_lo)
            min_psi1 = min(min_psi1, psi1_lo)
            # Sufficient second-order constraint:
            #   rhat_true . a_i >= rhat_true . a_j - centripetal - k1 hdot_true - k2 psi1_true
            # The centripetal term is non-negative and dropped; the right-hand
            # side is largest at hdot_lo/psi1_lo (negative coefficients).
            rhs = -self.k1 * hdot_lo - self.k2 * psi1_lo
            if aj is not None:
                rhs += rx * aj[0] + ry * aj[1] + dir_err * math.hypot(aj[0], aj[1])
            else:
                # |rhat_true . a_j| <= ||a_j|| <= neighbor_accel_bound for any direction.
                rhs += abs(self.neighbor_accel_bound)
            # Compensate the direction uncertainty on the decision variable:
            # rhat_true . a_i >= rhat_nom . a_i - dir_err ||a_i||, and the box
            # bounds ||a_i|| by its corner norm.
            u_norm = math.hypot(
                max(abs(self.u_min[0]), abs(self.u_max[0])),
                max(abs(self.u_min[1]), abs(self.u_max[1])),
            )
            rhs += dir_err * u_norm
            rows.append((rx, ry))
            bounds.append(rhs)
            labels.append(other)
        u, residual, feasible = _project_2d(u_nom, rows, bounds, self.u_min, self.u_max)
        active = [
            labels[i] for i, (a, b) in enumerate(zip(rows, bounds))
            if a[0] * u[0] + a[1] * u[1] - b <= 1e-6
        ]
        invariant = (min_h >= -1e-9) and (min_psi1 >= -1e-9)
        return DistributedCBFResult(
            u_safe=u,
            verified_safe=feasible,
            invariant_ok=bool(feasible and invariant),
            min_barrier=min_h,
            min_hdot=min_hdot,
            min_psi1=min_psi1,
            residual=residual,
            delayed_neighbors=delayed,
            active_constraints=active,
            reason="" if feasible else "cbf_infeasible",
        )


@dataclass
class FleetRobot:
    name: str
    position: Point
    radius: float = 0.25
    max_speed: float = 1.0
    priority: int = 0
    battery_pct: float = 100.0
    capabilities: frozenset = frozenset()

    def to_rmf(self, available: bool = True) -> RobotState:
        return RobotState(
            name=self.name,
            position=self.position,
            battery_pct=self.battery_pct,
            capabilities=set(self.capabilities),
            available=available,
            max_speed=self.max_speed,
        )


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Finite-sample split-conformal quantile (``+inf`` when empty)."""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    values = sorted(float(s) for s in scores)
    n = len(values)
    if n == 0:
        return math.inf
    rank = min(n, int(math.ceil((n + 1) * (1.0 - float(alpha)))))
    return values[rank - 1]


@dataclass
class LocalConformalState:
    """One robot's local nonconformity scores and quantile."""

    robot: str
    alpha: float = 0.1
    window: int = 100
    scores: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 < float(self.alpha) < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if int(self.window) < 1:
            raise ValueError("window must be >= 1")

    def add(self, score: float) -> float:
        """Record a score; non-finite values are kept as +inf (fail closed)."""
        value = float(score)
        if not math.isfinite(value):
            value = math.inf
        self.scores.append(value)
        if len(self.scores) > int(self.window):
            del self.scores[0]
        return value

    def local_quantile(self) -> float:
        return conformal_quantile(self.scores, self.alpha)

    def exchange_payload(self) -> Dict[str, Any]:
        """What this robot shares with its neighbours."""
        return {"robot": self.robot, "alpha": self.alpha, "scores": list(self.scores)}


@dataclass
class ConsensusConformal:
    """Neighbour-to-neighbour consensus quantile for distributed calibration.

    Robots iteratively exchange their local quantiles and adopt the median.
    The *conservative* per-robot quantile is ``max(local, consensus)`` so
    consensus can never make a robot more permissive than its own calibration.
    """

    alpha: float = 0.1
    max_rounds: int = 5
    tol: float = 1e-9

    def __post_init__(self) -> None:
        if not 0.0 < float(self.alpha) < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if int(self.max_rounds) < 1:
            raise ValueError("max_rounds must be >= 1")

    def consensus(self, states: Mapping[str, LocalConformalState]) -> Dict[str, Any]:
        if not states:
            raise ValueError("at least one local state is required")
        for state in states.values():
            if abs(float(state.alpha) - float(self.alpha)) > 1e-12:
                raise ValueError("all robots must use the same alpha")
        local = {name: state.local_quantile() for name, state in states.items()}
        n_scores = sum(len(state.scores) for state in states.values())
        if n_scores == 0:
            return {
                "consensus_quantile": math.inf,
                "conservative_by_robot": {name: math.inf for name in states},
                "per_robot_local": local,
                "converged": True,
                "rounds": 0,
                "n_scores": 0,
            }
        quantiles = dict(local)
        rounds = 0
        converged = False
        while rounds < int(self.max_rounds):
            rounds += 1
            median = float(np_median(list(quantiles.values())))
            updated = {name: median for name in quantiles}

            def _delta(old: float, new: float) -> float:
                if old == new:
                    return 0.0
                if not (math.isfinite(old) and math.isfinite(new)):
                    return math.inf  # inf - inf would be NaN
                return abs(new - old)

            delta = max(_delta(quantiles[name], updated[name]) for name in quantiles)
            quantiles = updated
            if delta <= self.tol:
                converged = True
                break
        consensus = float(np_median(list(quantiles.values())))
        conservative = {name: max(local[name], consensus) for name in states}
        return {
            "consensus_quantile": consensus,
            "conservative_by_robot": conservative,
            "per_robot_local": local,
            "converged": converged,
            "rounds": rounds,
            "n_scores": n_scores,
        }


def np_median(values: Sequence[float]) -> float:
    """Median without importing numpy (keeps this module stdlib-only)."""
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 0:
        raise ValueError("median of empty sequence")
    mid = n // 2
    return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


@dataclass
class FleetControlResult:
    """Per-robot control decision with an explicit status and stop mode."""

    u: List[float]
    status: str  # "cbf_safe" | "conflict_delay_stop" | "cbf_infeasible_stop"
    verified_safe: bool
    invariant_ok: bool
    # "none" | "brake" | "platform_stop_accepted" | "validated_stop" |
    # "zero_velocity_confirmed" | "hardware_stop_required" | "stop_hook_*"
    stop_mode: str = "none"
    cbf: Optional[DistributedCBFResult] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "u": list(self.u),
            "status": self.status,
            "verified_safe": self.verified_safe,
            "invariant_ok": self.invariant_ok,
            "stop_mode": self.stop_mode,
            "cbf": None if self.cbf is None else self.cbf.to_dict(),
        }


class FleetCoordinator:
    """Plan tasks/routes once and produce delay-robust per-robot controls."""

    def __init__(
        self,
        robots: Iterable[FleetRobot],
        *,
        zenoh_prefix: str = "fleet",
        min_separation: float = 0.5,
        delay_steps: int = 0,
        u_min: Point = (-2.0, -2.0),
        u_max: Point = (2.0, 2.0),
        stop_fn: Optional[Callable[[Point], Sequence[float]]] = None,
        stop_validated: bool = False,
        brake_dt: float = 0.05,
        max_neighbor_age_s: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
        invariant_violation_policy: str = "stop",
        conformal_alpha: float = 0.1,
    ):
        self.robots: Dict[str, FleetRobot] = {r.name: r for r in robots}
        if not self.robots:
            raise ValueError("at least one robot is required")
        if not math.isfinite(float(max_neighbor_age_s)) or float(max_neighbor_age_s) <= 0.0:
            raise ValueError("max_neighbor_age_s must be finite and positive")
        if not math.isfinite(float(brake_dt)) or float(brake_dt) <= 0.0:
            raise ValueError("brake_dt must be finite and positive")
        if invariant_violation_policy not in ("stop", "project"):
            raise ValueError("invariant_violation_policy must be 'stop' or 'project'")
        self.zenoh_prefix = str(zenoh_prefix)
        self.min_separation = float(min_separation)
        self.max_neighbor_age_s = float(max_neighbor_age_s)
        self.clock = clock
        self.invariant_violation_policy = invariant_violation_policy
        self.buffer = DelayedNeighborBuffer(delay_steps, max_age_s=self.max_neighbor_age_s)
        self.buffer.push({name: r.position for name, r in self.robots.items()}, now_s=self.clock())
        self.cbf = DistributedCBFFilter(min_separation=self.min_separation, u_min=u_min, u_max=u_max)
        self._delay_counters: Dict[str, int] = {}
        self.last_cbf_result: Optional[DistributedCBFResult] = None
        self.last_control_result: Optional[FleetControlResult] = None
        self.last_plan: Optional[FleetPlan] = None
        self.stop_fn = stop_fn
        self.stop_validated = bool(stop_validated)
        self.brake_dt = float(brake_dt)
        self.conformal = {
            name: LocalConformalState(name, alpha=conformal_alpha) for name in self.robots
        }
        self.consensus_conformal = ConsensusConformal(alpha=conformal_alpha)

    def observe_nonconformity(self, name: str, score: float) -> float:
        """Record a local nonconformity score for one robot."""
        if name not in self.conformal:
            raise KeyError(f"unknown robot {name!r}")
        return self.conformal[name].add(score)

    def conformal_consensus(self) -> Dict[str, Any]:
        """Exchange local quantiles and return the consensus calibration."""
        return self.consensus_conformal.consensus(self.conformal)

    def conformal_allows(self, name: str, score: float) -> bool:
        """True when ``score`` is covered by the conservative consensus quantile."""
        if name not in self.conformal:
            raise KeyError(f"unknown robot {name!r}")
        report = self.conformal_consensus()
        limit = float(report["conservative_by_robot"][name])
        return math.isfinite(float(score)) and float(score) <= limit + 1e-12

    def _clip(self, u: Sequence[float]) -> List[float]:
        return [
            min(self.cbf.u_max[i], max(self.cbf.u_min[i], float(u[i])))
            for i in range(2)
        ]

    @staticmethod
    def _nonneg(value: Any, field_name: str) -> float:
        val = float(value)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{field_name} must be finite and non-negative")
        return val

    def _brake(self, velocity: Point) -> Tuple[List[float], str]:
        """Bounded deceleration that provably opposes the velocity, if possible.

        Per axis only the extremum that opposes the current velocity can brake:
        ``u_min[i]`` for positive velocity, ``u_max[i]`` for negative velocity.
        If the control box cannot produce ``v . u < 0`` the result is
        ``braking_unavailable`` - software cannot stop the robot and a hardware
        stop is required. Clipping is never treated as proof of braking.
        """
        v = (float(velocity[0]), float(velocity[1]))
        speed = math.hypot(v[0], v[1])
        if speed <= 1e-9:
            return [0.0, 0.0], "zero_velocity_confirmed"
        needed = speed / max(self.brake_dt, 1e-6)
        u = [0.0, 0.0]
        for i in range(2):
            if v[i] > 0.0:
                cap = max(0.0, -self.cbf.u_min[i])
                u[i] = -min(needed * (v[i] / speed), cap)
            elif v[i] < 0.0:
                cap = max(0.0, self.cbf.u_max[i])
                u[i] = min(needed * (-v[i] / speed), cap)
        u = self._clip(u)
        dot = v[0] * u[0] + v[1] * u[1]
        if dot >= -1e-9:
            return [0.0, 0.0], "braking_unavailable"
        return u, "brake"

    def _brake_or_hardware(self, velocity: Point, prefix: str) -> Tuple[List[float], str]:
        u, mode = self._brake(velocity)
        if mode == "brake":
            return u, f"{prefix}_brake"
        return u, "hardware_stop_required"

    def _stop_command(self, velocity: Sequence[float]) -> Tuple[List[float], str]:
        """Return (acceleration command, stop_mode); never raises.

        Stop modes are explicit about their provenance:

        * ``validated_stop`` - hook passed the contract *and* the platform
          integrator asserted validation (``stop_validated=True``),
        * ``platform_stop_accepted`` - hook passed the contract (shape, finite,
          in-box); this alone does not prove a physical stop,
        * ``platform_stop_clipped`` - hook returned a finite command outside the box,
        * ``stop_hook_invalid_brake`` / ``stop_hook_error_brake`` - hook failed,
          bounded braking is used instead,
        * ``brake`` - bounded braking (not a validated emergency stop),
        * ``zero_velocity_confirmed`` - robot is already at rest,
        * ``hardware_stop_required`` - velocity is not finite, so software cannot
          compute braking: an independent hardware stop mechanism is required.
        """
        try:
            v = (float(velocity[0]), float(velocity[1]))
        except (TypeError, ValueError, IndexError):
            return [0.0, 0.0], "hardware_stop_required"
        if not _finite(*v):
            return [0.0, 0.0], "hardware_stop_required"
        if self.stop_fn is not None:
            try:
                raw = self.stop_fn(v)
                arr = [float(raw[0]), float(raw[1])]
                if not _finite(*arr):
                    return self._brake_or_hardware(v, "stop_hook_invalid")
                clipped = self._clip(arr)
                if any(abs(clipped[i] - arr[i]) > 1e-12 for i in range(2)):
                    # An out-of-box stop command violates its contract; do not
                    # send an arbitrary clipped command as if it were a stop.
                    return self._brake_or_hardware(v, "stop_hook_out_of_box")
                return arr, "validated_stop" if self.stop_validated else "platform_stop_accepted"
            except Exception:  # noqa: BLE001 - the stop mechanism must still return a result
                return self._brake_or_hardware(v, "stop_hook_error")
        u, mode = self._brake(v)
        # "braking_unavailable" is the diagnosis; the actionable policy is that
        # an independent hardware stop is required.
        return u, ("hardware_stop_required" if mode == "braking_unavailable" else mode)

    def _neighbors(
        self,
        name: str,
        neighbor_velocities: Optional[Mapping[str, Sequence[float]]],
        neighbor_accelerations: Optional[Mapping[str, Sequence[float]]],
        *,
        now_s: Optional[float] = None,
        assume_zero_velocity: bool = False,
    ) -> Tuple[Dict[str, Tuple[Point, ...]], Dict[str, str], float, Dict[str, NeighborUncertainty]]:
        """Build delayed neighbour entries with explicit data-quality problems.

        Returns ``(neighbors, problems, age_s, uncertainty)``.  ``problems``
        maps a neighbour (or ``__buffer__``/``__clock__``) to a reason such as
        ``missing_velocity``, ``invalid_velocity``, ``invalid_acceleration``,
        ``future_timestamp`` or ``invalid_now``.  Callers must apply a
        fail-safe policy when it is non-empty; nothing is silently treated as
        stationary.
        """
        ts, positions = self.buffer.latest_entry()
        problems: Dict[str, str] = {}
        try:
            now = self.clock() if now_s is None else float(now_s)
            if not math.isfinite(now):
                raise ValueError("now must be finite")
        except (TypeError, ValueError):
            problems["__clock__"] = "invalid_now"
            now = math.nan
        if ts is None:
            age = math.inf
        elif not math.isfinite(now):
            age = math.inf
        else:
            age_raw = now - ts
            if age_raw < -1e-9:
                # A future timestamp is clock skew, not a fresh measurement.
                problems["__buffer__"] = "future_timestamp"
                age = math.inf
            else:
                age = age_raw
        neighbors: Dict[str, Tuple[Point, ...]] = {}
        uncertainty: Dict[str, NeighborUncertainty] = {}
        accel_bound = abs(self.cbf.neighbor_accel_bound)
        vel_map = neighbor_velocities or {}
        accel_map = neighbor_accelerations or {}
        for other, pos in positions.items():
            if other == name:
                continue
            if other in vel_map:
                try:
                    raw = vel_map[other]
                    if raw is None or len(raw) != 2:
                        raise ValueError("velocity must be a 2-vector")
                    vel = (float(raw[0]), float(raw[1]))
                    if not _finite(*vel):
                        raise ValueError("non-finite velocity")
                except (TypeError, ValueError, IndexError, KeyError):
                    problems.setdefault(other, "invalid_velocity")
                    vel = (0.0, 0.0)
            elif assume_zero_velocity:
                vel = (0.0, 0.0)
            else:
                problems.setdefault(other, "missing_velocity")
                vel = (0.0, 0.0)
            if other in accel_map:
                try:
                    raw_a = accel_map[other]
                    if raw_a is None or len(raw_a) != 2:
                        raise ValueError("acceleration must be a 2-vector")
                    acc = (float(raw_a[0]), float(raw_a[1]))
                    if not _finite(*acc):
                        raise ValueError("non-finite acceleration")
                except (TypeError, ValueError, IndexError, KeyError):
                    problems.setdefault(other, "invalid_acceleration")
                    acc = None
            else:
                acc = None
            if acc is None:
                neighbors[other] = (pos, vel)
            else:
                neighbors[other] = (pos, vel, acc)
            speed_j = math.hypot(vel[0], vel[1])
            if math.isfinite(age):
                uncertainty[other] = NeighborUncertainty(
                    position_m=speed_j * age + 0.5 * accel_bound * age * age,
                    speed_mps=accel_bound * age,
                )
            else:
                # Unknown age is rejected before the filter is consulted.
                uncertainty[other] = NeighborUncertainty(position_m=0.0, speed_mps=0.0)
        return neighbors, problems, age, uncertainty

    def plan(self, tasks: Sequence[FleetTask], topics: Sequence[str] = ()) -> FleetPlan:
        assignment: AssignmentResult = award(tasks, [r.to_rmf() for r in self.robots.values()])
        task_by_id = {t.task_id: t for t in tasks}
        paths: Dict[str, List[Point]] = {}
        for task_id, robot_name in assignment.assignments.items():
            task = task_by_id[task_id]
            start = self.robots[robot_name].position
            steps = 20
            leg1 = [(start[0] + (task.pickup[0] - start[0]) * i / steps,
                     start[1] + (task.pickup[1] - start[1]) * i / steps) for i in range(steps)]
            leg2 = [(task.pickup[0] + (task.dropoff[0] - task.pickup[0]) * i / steps,
                     task.pickup[1] + (task.dropoff[1] - task.pickup[1]) * i / steps) for i in range(steps)]
            paths[robot_name] = leg1 + leg2
        conflicts = deconflict(paths, min_separation=self.min_separation) if len(paths) > 1 else []
        priorities = {name: r.priority for name, r in self.robots.items()}
        delays = resolve_conflicts(conflicts, priorities)
        cmd_topics = list(topics) if topics else [f"/{name}/cmd_vel" for name in sorted(self.robots)]
        routes = plan_bridge(cmd_topics, prefix=self.zenoh_prefix, command_topics=cmd_topics)
        plan = FleetPlan(
            assignments=dict(assignment.assignments),
            unassigned=list(assignment.unassigned),
            routes=routes,
            conflicts=conflicts,
            delays=delays,
        )
        self.last_plan = plan
        return plan

    def apply_plan(self, plan: Optional[FleetPlan] = None) -> Dict[str, int]:
        """Load conflict-resolution delays so subsequent controls honor them."""
        target = plan if plan is not None else self.last_plan
        if target is None:
            raise ValueError("no plan to apply")
        self._delay_counters = {d.robot: int(d.steps) for d in target.delays}
        return dict(self._delay_counters)

    def control(
        self,
        name: str,
        u_nominal: Sequence[float],
        *,
        velocity: Sequence[float] = (0.0, 0.0),
        neighbor_velocities: Optional[Mapping[str, Sequence[float]]] = None,
        neighbor_accelerations: Optional[Mapping[str, Sequence[float]]] = None,
        assume_zero_neighbor_velocity: bool = False,
        now_s: Optional[float] = None,
        self_position_uncertainty_m: float = 0.0,
        self_speed_uncertainty_mps: float = 0.0,
    ) -> FleetControlResult:
        """Delay-aware HOCBF projection with an explicit failure policy.

        The returned object always carries ``status``, ``verified_safe`` and
        ``stop_mode``.  ``cbf_safe`` is only reported when the projection is
        feasible *and* the invariant (``h >= 0``, ``psi1 >= 0``) holds.
        Missing neighbour velocities, stale neighbour state, infeasible
        projections and already-violated invariants each get their own status
        and a defined stop policy.
        """
        if name not in self.robots:
            raise KeyError(f"unknown robot {name!r}")
        try:
            vel = (float(velocity[0]), float(velocity[1]))
            u_nom = [float(u_nominal[0]), float(u_nominal[1])]
            self_pos_unc = self._nonneg(self_position_uncertainty_m, "self_position_uncertainty_m")
            self_spd_unc = self._nonneg(self_speed_uncertainty_mps, "self_speed_uncertainty_mps")
        except (TypeError, ValueError, IndexError):
            result = FleetControlResult([0.0, 0.0], "invalid_input", False, False, "hardware_stop_required")
            self.last_control_result = result
            return result
        if self._delay_counters.get(name, 0) > 0:
            self._delay_counters[name] -= 1
            u, stop_mode = self._stop_command(vel)
            result = FleetControlResult(u, "conflict_delay_stop", False, False, stop_mode)
            self.last_control_result = result
            return result
        neighbors, problems, age, uncertainty = self._neighbors(
            name,
            neighbor_velocities,
            neighbor_accelerations,
            now_s=now_s,
            assume_zero_velocity=assume_zero_neighbor_velocity,
        )
        if uncertainty and (self_pos_unc or self_spd_unc):
            # Relative-state uncertainty includes the robot's own localization error.
            uncertainty = {
                k: NeighborUncertainty(v.position_m + self_pos_unc, v.speed_mps + self_spd_unc)
                for k, v in uncertainty.items()
            }
        if problems:
            u, stop_mode = self._stop_command(vel)
            result = FleetControlResult(u, "incomplete_neighbor_state", False, False, stop_mode)
            self.last_control_result = result
            return result
        if not math.isfinite(age) or age > self.max_neighbor_age_s:
            u, stop_mode = self._stop_command(vel)
            result = FleetControlResult(u, "stale_neighbor_state", False, False, stop_mode)
            self.last_control_result = result
            return result
        res = self.cbf.filter(
            name,
            self.robots[name].position,
            vel,
            neighbors,
            u_nom,
            neighbor_uncertainty=uncertainty,
        )
        self.last_cbf_result = res
        if not res.verified_safe:
            u, stop_mode = self._stop_command(vel)
            result = FleetControlResult(u, "cbf_infeasible_stop", False, False, stop_mode, res)
        elif not res.invariant_ok:
            if self.invariant_violation_policy == "project":
                result = FleetControlResult(list(res.u_safe), "invariant_violated", False, False, "cbf_pushback", res)
            else:
                u, stop_mode = self._stop_command(vel)
                result = FleetControlResult(u, "invariant_violated", False, False, stop_mode, res)
        else:
            result = FleetControlResult(list(res.u_safe), "cbf_safe", True, True, "none", res)
        self.last_control_result = result
        return result

    def certify(
        self,
        name: str,
        *,
        velocity: Sequence[float] = (0.0, 0.0),
        u_nominal: Sequence[float] = (0.0, 0.0),
        neighbor_velocities: Optional[Mapping[str, Sequence[float]]] = None,
        neighbor_accelerations: Optional[Mapping[str, Sequence[float]]] = None,
        assume_zero_neighbor_velocity: bool = False,
        now_s: Optional[float] = None,
        self_position_uncertainty_m: float = 0.0,
        self_speed_uncertainty_mps: float = 0.0,
    ) -> Dict[str, Any]:
        """Report the second-order CBF margins, age and projection feasibility."""
        if name not in self.robots:
            raise KeyError(f"unknown robot {name!r}")
        try:
            vel = (float(velocity[0]), float(velocity[1]))
            u_nom = [float(u_nominal[0]), float(u_nominal[1])]
            self_pos_unc = self._nonneg(self_position_uncertainty_m, "self_position_uncertainty_m")
            self_spd_unc = self._nonneg(self_speed_uncertainty_mps, "self_speed_uncertainty_mps")
        except (TypeError, ValueError, IndexError):
            return {"robot": name, "invariant_ok": False, "projection_feasible": False,
                    "reason": "invalid_input", "stop_mode": "hardware_stop_required"}
        if self._delay_counters.get(name, 0) > 0:
            _, stop_mode = self._stop_command(vel)
            return {"robot": name, "min_barrier": None, "min_hdot": None, "min_psi1": None,
                    "invariant_ok": False, "projection_feasible": False, "residual": None,
                    "stop_mode": stop_mode, "reason": "conflict_delay_stop"}
        neighbors, problems, age, uncertainty = self._neighbors(
            name,
            neighbor_velocities,
            neighbor_accelerations,
            now_s=now_s,
            assume_zero_velocity=assume_zero_neighbor_velocity,
        )
        if uncertainty and (self_pos_unc or self_spd_unc):
            uncertainty = {
                k: NeighborUncertainty(v.position_m + self_pos_unc, v.speed_mps + self_spd_unc)
                for k, v in uncertainty.items()
            }
        if problems:
            return {"robot": name, "invariant_ok": False, "projection_feasible": False,
                    "reason": "incomplete_neighbor_state", "neighbor_problems": dict(problems)}
        if not math.isfinite(age) or age > self.max_neighbor_age_s:
            return {"robot": name, "invariant_ok": False, "projection_feasible": False,
                    "reason": "stale_neighbor_state", "neighbor_age_s": None if not math.isfinite(age) else round(age, 6)}
        res = self.cbf.filter(
            name,
            self.robots[name].position,
            vel,
            neighbors,
            u_nom,
            neighbor_uncertainty=uncertainty,
        )
        report = {
            "robot": name,
            "min_barrier": None if not math.isfinite(res.min_barrier) else round(res.min_barrier, 6),
            "min_hdot": None if not math.isfinite(res.min_hdot) else round(res.min_hdot, 6),
            "min_psi1": None if not math.isfinite(res.min_psi1) else round(res.min_psi1, 6),
            "invariant_ok": res.invariant_ok,
            "projection_feasible": res.verified_safe,
            "residual": res.residual,
            "relative_degree": res.relative_degree,
            "neighbor_age_s": round(age, 6),
            "reason": res.reason or ("invariant_violated" if not res.invariant_ok else "ok"),
        }
        if any(state.scores for state in self.conformal.values()):
            report["conformal"] = self.conformal_consensus()
        return report

    def heuristic_control(self, name: str, u_nominal: Sequence[float], *, gain: float = 2.0) -> List[float]:
        """Nominal control plus pairwise repulsion from delayed neighbour states.

        This is a heuristic only: it does not prove invariant separation under
        dynamics, acceleration limits or communication delay. Use
        :meth:`control` when a CBF guarantee is required.
        """
        if name not in self.robots:
            raise KeyError(f"unknown robot {name!r}")
        positions = self.buffer.latest()
        self_pos = positions.get(name, self.robots[name].position)
        u = [float(u_nominal[0]), float(u_nominal[1])]
        for other, pos in positions.items():
            if other == name:
                continue
            dx = self_pos[0] - pos[0]
            dy = self_pos[1] - pos[1]
            dist = math.hypot(dx, dy)
            if dist < self.min_separation:
                push = float(gain) * (self.min_separation - dist)
                denom = dist + 1e-9
                u[0] += push * dx / denom
                u[1] += push * dy / denom
        return u

    def step(self, positions: Mapping[str, Sequence[float]]) -> None:
        for name, pos in positions.items():
            if name not in self.robots:
                raise KeyError(f"unknown robot {name!r}")
            self.robots[name].position = (float(pos[0]), float(pos[1]))
        self.buffer.push(positions, now_s=self.clock())

    def resolve_joint_conflicts(
        self,
        proposals: Mapping[str, Sequence[float]],
        *,
        min_separation_m: Optional[float] = None,
        priority_order: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Detect pairwise target-position conflicts and yield lower-priority robots deterministically."""
        min_sep = self.min_separation if min_separation_m is None else float(min_separation_m)
        if not (math.isfinite(min_sep) and min_sep >= 0.0):
            raise ValueError("min_separation_m must be finite and non-negative")
        rank: Dict[str, int] = {}
        if priority_order is not None:
            for idx, rname in enumerate(priority_order):
                if rname not in rank:
                    rank[str(rname)] = idx
        ordered = sorted(
            proposals.keys(),
            key=lambda k: (rank.get(k, len(rank) + 1), str(k)),
        )
        parsed: Dict[str, Tuple[float, float]] = {}
        decisions: Dict[str, str] = {}
        for r in ordered:
            coords = proposals[r]
            px, py = float(coords[0]), float(coords[1])
            if not (math.isfinite(px) and math.isfinite(py)):
                decisions[r] = "yield"
                continue
            parsed[r] = (px, py)
            decisions[r] = "proceed"

        conflicts: List[Dict[str, Any]] = []
        for i in range(len(ordered)):
            r1 = ordered[i]
            if r1 not in parsed or decisions[r1] == "yield":
                continue
            p1 = parsed[r1]
            for j in range(i + 1, len(ordered)):
                r2 = ordered[j]
                if r2 not in parsed:
                    continue
                p2 = parsed[r2]
                dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                if dist < min_sep:
                    decisions[r2] = "yield"
                    conflicts.append({
                        "winner": r1,
                        "yielded": r2,
                        "distance_m": round(dist, 6),
                        "min_separation_m": min_sep,
                    })
        return {
            "decisions": decisions,
            "conflicts": conflicts,
            "conflict_free": len(conflicts) == 0,
        }
