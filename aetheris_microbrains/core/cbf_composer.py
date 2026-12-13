"""Lexicographic composition of CBF tiers with explicit relaxation.

Multiple barrier families (balance, wrench, ESDF, ISO limits, ...) often fire
at once.  Solving them as one flat QP can make the whole problem infeasible and
silently relax a lower-priority constraint.  :class:`CBFComposer` instead adds
tiers in priority order and keeps a tier only while the combined projection
stays feasible; a tier that cannot be added is reported in ``relaxed_tiers``
(never silently dropped) and the previous feasible solution is kept.

If even the highest-priority tier is infeasible, the configured Simplex backup
controller is engaged; without one the result is ``unsafe_no_solution`` with
``verified_safe=False``.  Nothing here is a physical safety guarantee.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .state_cbf_filter import BarrierConstraint, ControlAffineDynamics, StateCBFSafetyFilter


@dataclass
class ComposedFilterResult:
    """Outcome of one lexicographic composition step."""

    u_safe: np.ndarray
    verified_safe: bool
    status: str
    active_tiers: List[str] = field(default_factory=list)
    relaxed_tiers: List[str] = field(default_factory=list)
    min_slack: float = -1.0
    per_tier: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    backend: str = "python_numpy"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "u_safe": [float(v) for v in self.u_safe],
            "verified_safe": bool(self.verified_safe),
            "status": self.status,
            "active_tiers": list(self.active_tiers),
            "relaxed_tiers": list(self.relaxed_tiers),
            "min_slack": round(float(self.min_slack), 9),
            "per_tier": {k: dict(v) for k, v in self.per_tier.items()},
            "backend": self.backend,
        }


class CBFComposer:
    """Priority-ordered CBF projection with explicit relaxation reporting."""

    def __init__(
        self,
        dynamics: ControlAffineDynamics,
        tiers: Sequence[Tuple[str, Sequence[BarrierConstraint]]],
        u_min: Optional[Sequence[float]] = None,
        u_max: Optional[Sequence[float]] = None,
        backup_controller: Optional[Any] = None,
        max_iters: int = 200,
        tol: float = 1e-9,
    ):
        if not tiers:
            raise ValueError("at least one CBF tier is required")
        names: List[str] = []
        clean: List[Tuple[str, Tuple[BarrierConstraint, ...]]] = []
        for name, barriers in tiers:
            tier_name = str(name).strip()
            if not tier_name:
                raise ValueError("tier names must be non-empty")
            if tier_name in names:
                raise ValueError(f"duplicate tier name: {tier_name}")
            names.append(tier_name)
            items = tuple(barriers)
            if not items:
                raise ValueError(f"tier {tier_name!r} has no barriers")
            if not all(isinstance(b, BarrierConstraint) for b in items):
                raise TypeError(f"tier {tier_name!r} contains a non-BarrierConstraint")
            clean.append((tier_name, items))
        self.dynamics = dynamics
        self.tiers = tuple(clean)
        self.u_min = None if u_min is None else np.asarray(u_min, dtype=np.float64).flatten()
        self.u_max = None if u_max is None else np.asarray(u_max, dtype=np.float64).flatten()
        for label, bound in (("u_min", self.u_min), ("u_max", self.u_max)):
            if bound is not None and bound.shape != (dynamics.control_dim,):
                raise ValueError(
                    f"{label} must have shape ({dynamics.control_dim},), got {bound.shape}"
                )
        if self.u_min is not None and self.u_max is not None and np.any(self.u_min > self.u_max):
            raise ValueError("u_min must not exceed u_max elementwise")
        self.backup_controller = backup_controller
        self.max_iters = int(max_iters)
        self.tol = float(tol)

    def _clip(self, u: np.ndarray) -> np.ndarray:
        if self.u_min is not None:
            u = np.maximum(u, self.u_min)
        if self.u_max is not None:
            u = np.minimum(u, self.u_max)
        return u

    def filter(self, x: np.ndarray, u_nominal: Sequence[float]) -> ComposedFilterResult:
        x_arr = np.asarray(x, dtype=np.float64).flatten()
        u_nom = np.asarray(u_nominal, dtype=np.float64).flatten()
        tier_names = [name for name, _ in self.tiers]
        if (
            x_arr.shape != (self.dynamics.state_dim,)
            or u_nom.shape != (self.dynamics.control_dim,)
            or not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(u_nom)))
        ):
            return ComposedFilterResult(
                u_safe=u_nom, verified_safe=False, status="invalid_nonfinite_input",
                active_tiers=[], relaxed_tiers=tier_names, min_slack=-1.0,
                per_tier={name: {"status": "not_evaluated"} for name in tier_names},
            )

        active_barriers: List[BarrierConstraint] = []
        active_names: List[str] = []
        relaxed: List[str] = []
        per_tier: Dict[str, Dict[str, Any]] = {}
        last_safe: Optional[Dict[str, Any]] = None
        last_slack = -1.0

        for idx, (name, barriers) in enumerate(self.tiers):
            trial = active_barriers + list(barriers)
            solver = StateCBFSafetyFilter(
                self.dynamics, trial, self.u_min, self.u_max, max_iters=self.max_iters, tol=self.tol,
            )
            res = solver.filter(x_arr, u_nom)
            slack = float(res.get("min_barrier_slack", -1.0))
            per_tier[name] = {
                "status": str(res.get("status", "unknown")),
                "verified_safe": bool(res.get("verified_safe", False)),
                "min_barrier_slack": round(slack, 9) if math.isfinite(slack) else None,
                "n_barriers": len(trial),
            }
            if res.get("verified_safe"):
                active_barriers = trial
                active_names.append(name)
                last_safe = res
                last_slack = slack
            else:
                relaxed.append(name)
                # Lexicographic semantics: a lower-priority tier must never be
                # solved on its own after a higher-priority tier failed, or the
                # returned control could violate the top-priority barrier.
                for later_name, _ in self.tiers[idx + 1:]:
                    relaxed.append(later_name)
                    per_tier[later_name] = {"status": "not_evaluated"}
                break

        if last_safe is None:
            if self.backup_controller is not None:
                try:
                    raw = self.backup_controller.compute_safe_action(x_arr)
                    u_backup = np.asarray(raw, dtype=np.float64).flatten()
                except Exception as exc:  # noqa: BLE001 - a failing backup is reported, not hidden
                    u_backup = None
                    per_tier["_backup"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                if (
                    u_backup is not None
                    and u_backup.shape == (self.dynamics.control_dim,)
                    and np.all(np.isfinite(u_backup))
                ):
                    return ComposedFilterResult(
                        u_safe=self._clip(u_backup), verified_safe=False, status="simplex_braking_engaged",
                        active_tiers=[], relaxed_tiers=relaxed, min_slack=-1.0, per_tier=per_tier,
                        backend="backup_controller",
                    )
            return ComposedFilterResult(
                u_safe=self._clip(u_nom), verified_safe=False, status="unsafe_no_solution",
                active_tiers=[], relaxed_tiers=relaxed, min_slack=-1.0, per_tier=per_tier,
            )

        return ComposedFilterResult(
            u_safe=self._clip(np.asarray(last_safe["u_filtered"], dtype=np.float64).flatten()),
            verified_safe=True,
            status="composed_safe" if not relaxed else "composed_with_relaxation",
            active_tiers=active_names,
            relaxed_tiers=relaxed,
            min_slack=last_slack,
            per_tier=per_tier,
        )


class MonotonicRiskModulator:
    """Semantic risk-adaptive modulator that can only tighten (never relax) CBF safety bounds."""

    DEFAULT_RISK_DELTAS: Dict[str, Tuple[float, float]] = {
        "human_occluded": (0.15, 0.70),
        "human_nearby": (0.10, 0.80),
        "slippery_surface": (0.12, 0.75),
        "fragile_payload": (0.08, 0.85),
        "high_clutter": (0.05, 0.90),
    }

    def __init__(
        self,
        risk_table: Optional[Dict[str, Tuple[float, float]]] = None,
        *,
        min_alpha_scale: float = 0.25,
    ) -> None:
        self.risk_table = dict(self.DEFAULT_RISK_DELTAS if risk_table is None else risk_table)
        self.min_alpha_scale = max(0.05, min(1.0, float(min_alpha_scale)))

    def modulate(
        self,
        base_margin: float,
        base_alpha: float,
        risk_tags: Sequence[str],
    ) -> Dict[str, float]:
        margin_f = float(base_margin)
        alpha_f = float(base_alpha)
        if not (math.isfinite(margin_f) and math.isfinite(alpha_f) and alpha_f > 0.0):
            raise ValueError("base_margin must be finite and base_alpha must be positive/finite")
        extra_margin = 0.0
        alpha_scale = 1.0
        for raw_tag in risk_tags:
            tag = str(raw_tag or "").strip().lower()
            if tag in self.risk_table:
                dm, sc = self.risk_table[tag]
                extra_margin += max(0.0, float(dm))
                alpha_scale = min(alpha_scale, max(self.min_alpha_scale, min(1.0, float(sc))))
        return {
            "effective_margin": margin_f + extra_margin,
            "effective_alpha": alpha_f * alpha_scale,
            "margin_delta": extra_margin,
            "alpha_scale": alpha_scale,
        }


__all__ = ["CBFComposer", "ComposedFilterResult", "MonotonicRiskModulator"]
