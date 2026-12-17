"""Paired bootstrap comparisons for model promotion.

Aggregate metrics can hide episode-level noise: a candidate that looks better
on the mean may not be better on most paired episodes. This module compares two
models episode-by-episode on the same data and reports a bootstrap confidence
interval for the mean difference (lower is better for NLL and RMSE).

A promotion is only statistically justified when the CI for (candidate - parent)
lies entirely below zero.
"""

from __future__ import annotations

import numpy as np

from .evaluation import one_step_nll, rollout_rmse
from .models.base import WorldModel
from .schemas import Episode


def paired_bootstrap_ci(
    diffs: list[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI of the mean paired difference: (mean, low, high)."""
    values = np.asarray(diffs, dtype=float)
    if values.size == 0:
        raise ValueError("need at least one paired difference")
    if not np.all(np.isfinite(values)):
        raise ValueError("paired differences must be finite")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(values.mean()), float(low), float(high)


def per_episode_nll(model: WorldModel, episodes: list[Episode]) -> list[float]:
    return [one_step_nll(model, episode.transitions) for episode in episodes]


def per_episode_rmse(
    model: WorldModel, episodes: list[Episode], horizon: int = 10
) -> list[float]:
    return [rollout_rmse(model, episode, horizon) for episode in episodes]


def paired_comparison(
    candidate: WorldModel,
    parent: WorldModel,
    episodes: list[Episode],
    metric: str = "nll",
    horizon: int = 10,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap CI for candidate - parent on the same episodes."""
    if metric == "nll":
        candidate_values = per_episode_nll(candidate, episodes)
        parent_values = per_episode_nll(parent, episodes)
    elif metric == "rmse":
        candidate_values = per_episode_rmse(candidate, episodes, horizon)
        parent_values = per_episode_rmse(parent, episodes, horizon)
    else:
        raise ValueError(f"unknown metric: {metric}")
    diffs = [
        candidate - parent for candidate, parent in zip(candidate_values, parent_values)
    ]
    mean, low, high = paired_bootstrap_ci(diffs, seed=seed)
    return {"mean": mean, "ci_low": low, "ci_high": high}
