"""Sim-to-real gap evaluation across simulated and real/held-out domain episodes."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from .evaluation import _mean_rollout_rmse, _nll_of, _predict_all
from .schemas import Episode, Prediction, Transition

__all__ = ["GapReport", "compute_sim_to_real_gap"]


class GapReport(BaseModel):
    """Quantifies predictive and calibration divergence between sim and real logs."""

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
) -> GapReport:
    """Measure one-step NLL, closed-loop rollout RMSE, and uncertainty shift."""
    sim_transitions = [t for ep in sim_episodes for t in ep.transitions]
    real_transitions = [t for ep in real_episodes for t in ep.transitions]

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
        per_dim_gap = []

    return GapReport(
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
