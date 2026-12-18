"""Sim-to-real gap evaluation across simulated and real/held-out domain episodes."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field, ConfigDict

from .evaluation import _mean_rollout_rmse, _nll_of, _predict_all
from .schemas import Episode, Prediction, Transition

__all__ = ["GapReport", "compute_sim_to_real_gap"]


class GapReport(BaseModel):
    """Quantifies predictive and calibration divergence between sim and real logs."""

    model_config = ConfigDict(allow_inf_nan=False)
    horizon: int = 10
    units: list[str] = Field(default_factory=list)
    provenance: str = "unspecified"
    samples: list[int] = Field(default_factory=list)
    support_overlap: list[float] = Field(default_factory=list)
    per_dim_relative_gap: list[float | None] = Field(default_factory=list)
    sim_nll: float
    real_nll: float
    nll_gap: float
    sim_rmse_h10: float
    real_rmse_h10: float
    rmse_gap: float
    mean_sim_uncertainty: float
    mean_real_uncertainty: float
    uncertainty_ratio: float
    real_gap: float
    per_dim_rmse_gap: list[float] = Field(default_factory=list)


def _per_dim_rmse(
    predictions: list[Prediction], transitions: list[Transition]
) -> np.ndarray | None:
    if not transitions:
        return None
    preds = np.asarray([p.next_state for p in predictions], dtype=float)
    obs = np.asarray([t.next_obs.vector for t in transitions], dtype=float)
    if preds.shape != obs.shape or preds.size == 0:
        return None
    return np.sqrt(np.mean((preds - obs) ** 2, axis=0))


def compute_sim_to_real_gap(
    model,
    sim_episodes: list[Episode],
    real_episodes: list[Episode],
    *,
    horizon: int = 10,
    units=None,
    provenance="held_out",
    denominator_floor=1e-8,
) -> GapReport:
    """Measure one-step NLL, closed-loop rollout RMSE, and uncertainty shift."""
    if (
        type(horizon) is not int
        or horizon < 1
        or not sim_episodes
        or not real_episodes
        or any(len(e.transitions) < horizon for e in sim_episodes + real_episodes)
        or provenance not in ("held_out", "cross_simulator", "recorded")
        or not np.isfinite(denominator_floor)
        or denominator_floor <= 0
    ):
        raise ValueError("unsupported comparison")
    sim_transitions = [t for ep in sim_episodes for t in ep.transitions]
    real_transitions = [t for ep in real_episodes for t in ep.transitions]

    if any(
        len(t.obs.vector) != len(t.next_obs.vector)
        or not np.isfinite(t.next_obs.vector).all()
        or not np.isfinite(t.action.vector).all()
        for t in sim_transitions + real_transitions
    ):
        raise ValueError("invalid transition")
    if len({len(t.action.vector) for t in sim_transitions + real_transitions}) != 1:
        raise ValueError("action mismatch")
    x, y = [
        np.array([t.obs.vector for t in lane])
        for lane in (sim_transitions, real_transitions)
    ]
    if (
        not x.shape[1]
        or x.shape[1] != y.shape[1]
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or units is not None
        and (
            len(units) != x.shape[1] or not all(isinstance(u, str) and u for u in units)
        )
    ):
        raise ValueError("state mismatch")
    support = ((y >= x.min(0)) & (y <= x.max(0))).mean(0)
    sim_preds = _predict_all(model, sim_transitions)
    real_preds = _predict_all(model, real_transitions)

    sim_nll = _nll_of(sim_preds, sim_transitions)
    real_nll = _nll_of(real_preds, real_transitions)
    nll_gap = real_nll - sim_nll

    sim_rmse = _mean_rollout_rmse(model, sim_episodes, horizon)
    real_rmse = _mean_rollout_rmse(model, real_episodes, horizon)
    rmse_gap = real_rmse - sim_rmse
    real_gap = max(0.0, rmse_gap)

    mean_sim_unc = (
        float(np.mean([p.uncertainty for p in sim_preds])) if sim_preds else 0.0
    )
    mean_real_unc = (
        float(np.mean([p.uncertainty for p in real_preds])) if real_preds else 0.0
    )
    uncertainty_ratio = (
        mean_real_unc / max(mean_sim_unc, 1e-8) if sim_preds and real_preds else 0.0
    )

    sim_dim = _per_dim_rmse(sim_preds, sim_transitions)
    real_dim = _per_dim_rmse(real_preds, real_transitions)
    if sim_dim is not None and real_dim is not None and sim_dim.shape == real_dim.shape:
        per_dim_gap = [float(x) for x in (real_dim - sim_dim)]
    else:
        raise ValueError("missing per-coordinate predictions")

    return GapReport(
        horizon=horizon,
        units=units or ["unknown"] * x.shape[1],
        provenance=provenance,
        samples=[len(x), len(y)],
        support_overlap=support.tolist(),
        per_dim_relative_gap=[
            d / b if b > denominator_floor else None
            for d, b in zip(per_dim_gap, sim_dim)
        ],
        sim_nll=sim_nll,
        real_nll=real_nll,
        nll_gap=nll_gap,
        sim_rmse_h10=sim_rmse,
        real_rmse_h10=real_rmse,
        rmse_gap=rmse_gap,
        mean_sim_uncertainty=mean_sim_unc,
        mean_real_uncertainty=mean_real_unc,
        uncertainty_ratio=uncertainty_ratio,
        real_gap=real_gap,
        per_dim_rmse_gap=per_dim_gap,
    )
