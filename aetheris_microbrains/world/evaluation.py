"""Scoring a world model: likelihood, closed-loop rollout, calibration, gates.

All metrics are NumPy-based and dimension-agnostic: observations are flat
vectors and each metric is averaged over every transition (or rollout step) it
sees.  Empty inputs score ``0.0`` (or ``None`` for baseline fields) instead of
raising, so an evaluator can run on an empty episode set or a fresh model
without special-casing.

Definitions used here:

- ``nll``: mean per-dimension Gaussian negative log-likelihood, with the
  standard deviation taken from ``Prediction.uncertainty`` and floored at
  ``STD_FLOOR`` so a zero-uncertainty prediction stays finite.
- ``rmse_h10``: closed-loop rollout error.  Starting from the episode's first
  observation, the model's predicted next state is fed back as the next
  observation; each step contributes the RMSE over observation dimensions and
  the episode score is the mean over steps (up to ``horizon``).  ``evaluate``
  averages that over all non-empty episodes.
- ``ece`` / ``brier``: calibration of ``terminated_prob`` against the recorded
  ``terminated`` flag.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel

from .schemas import Episode, Observation, Prediction, Transition

STD_FLOOR = 1e-6
"""Uncertainties below this are treated as this value (std, not variance)."""


class EvalReport(BaseModel):
    """Everything a P0 gate needs to accept or reject a model version."""

    nll: float
    rmse_h10: float
    ece: float
    brier: float
    baseline_nll: float | None = None
    baseline_rmse: float | None = None
    beats_baseline: bool | None = None


def gaussian_nll(mean: np.ndarray, std: np.ndarray, target: np.ndarray) -> float:
    """Mean Gaussian NLL per dimension: ``0.5*log(2*pi*var) + err^2/(2*var)``."""
    mean_arr = np.asarray(mean, dtype=float)
    std_arr = np.asarray(std, dtype=float)
    target_arr = np.asarray(target, dtype=float)
    if mean_arr.size == 0:
        return 0.0
    std_arr = np.maximum(std_arr, STD_FLOOR)
    var = std_arr * std_arr
    values = 0.5 * np.log(2.0 * math.pi * var) + (target_arr - mean_arr) ** 2 / (
        2.0 * var
    )
    return float(np.mean(values))


def _predict_all(model, transitions: list[Transition]) -> list[Prediction]:
    return [
        model.predict(transition.obs, transition.action) for transition in transitions
    ]


def _nll_of(predictions: list[Prediction], transitions: list[Transition]) -> float:
    if not transitions:
        return 0.0
    scores = [
        gaussian_nll(
            prediction.next_state, prediction.uncertainty, transition.next_obs.vector
        )
        for prediction, transition in zip(predictions, transitions)
    ]
    return float(np.mean(scores))


def one_step_nll(model, transitions: list[Transition]) -> float:
    """Mean Gaussian NLL of the model's one-step predictions over transitions."""
    return _nll_of(_predict_all(model, transitions), transitions)


def rollout_rmse(model, episode: Episode, horizon: int = 10) -> float:
    """Closed-loop rollout RMSE: predicted states are fed back as observations."""
    steps = min(max(int(horizon), 0), len(episode.transitions))
    if steps == 0:
        return 0.0
    observation = episode.transitions[0].obs
    errors: list[float] = []
    for transition in episode.transitions[:steps]:
        prediction = model.predict(observation, transition.action)
        predicted = np.asarray(prediction.next_state, dtype=float)
        observed = np.asarray(transition.next_obs.vector, dtype=float)
        errors.append(float(np.sqrt(np.mean((predicted - observed) ** 2))))
        observation = Observation(vector=list(prediction.next_state))
    return float(np.mean(errors))


def ece(probs: list[float], outcomes: list[bool], bins: int = 10) -> float:
    """Expected calibration error over equal-width probability bins."""
    if bins < 1:
        raise ValueError(f"bins must be >= 1, got {bins}")
    probs_arr = np.asarray(probs, dtype=float)
    outcomes_arr = np.asarray(outcomes, dtype=float)
    if probs_arr.shape != outcomes_arr.shape:
        raise ValueError(
            f"probs and outcomes must have the same shape, "
            f"got {probs_arr.shape} vs {outcomes_arr.shape}"
        )
    if probs_arr.size == 0:
        return 0.0
    indices = np.clip(np.floor(probs_arr * bins).astype(int), 0, bins - 1)
    total = 0.0
    for index in range(bins):
        mask = indices == index
        count = int(np.count_nonzero(mask))
        if count:
            gap = abs(
                float(np.mean(probs_arr[mask])) - float(np.mean(outcomes_arr[mask]))
            )
            total += count * gap
    return float(total / probs_arr.size)


def brier(probs: list[float], outcomes: list[bool]) -> float:
    """Mean squared error of probability forecasts (Brier score)."""
    probs_arr = np.asarray(probs, dtype=float)
    outcomes_arr = np.asarray(outcomes, dtype=float)
    if probs_arr.shape != outcomes_arr.shape:
        raise ValueError(
            f"probs and outcomes must have the same shape, "
            f"got {probs_arr.shape} vs {outcomes_arr.shape}"
        )
    if probs_arr.size == 0:
        return 0.0
    return float(np.mean((probs_arr - outcomes_arr) ** 2))


def _mean_rollout_rmse(model, episodes: list[Episode], horizon: int = 10) -> float:
    scores = [
        rollout_rmse(model, episode, horizon)
        for episode in episodes
        if len(episode.transitions) > 0
    ]
    return float(np.mean(scores)) if scores else 0.0


def evaluate(model, episodes: list[Episode], baseline=None) -> EvalReport:
    """Score ``model`` on episodes, optionally against a ``baseline`` model.

    ``beats_baseline`` follows the P0 rule literally: lower one-step NLL and no
    worse rollout error than the baseline.  With a baseline and no data both
    sides score zero, so the comparison is ``False`` rather than a claim.
    """
    transitions = [
        transition for episode in episodes for transition in episode.transitions
    ]
    predictions = _predict_all(model, transitions)
    nll = _nll_of(predictions, transitions)
    rmse_h10 = _mean_rollout_rmse(model, episodes, 10)
    labeled = [
        (p, t) for p, t in zip(predictions, transitions) if t.terminated is not None
    ]
    probs = [float(p.terminated_prob) for p, t in labeled]
    outcomes = [t.terminated for p, t in labeled]
    calibration_ece = ece(probs, outcomes)
    calibration_brier = brier(probs, outcomes)

    baseline_nll: float | None = None
    baseline_rmse: float | None = None
    beats_baseline: bool | None = None
    if baseline is not None:
        baseline_nll = one_step_nll(baseline, transitions)
        baseline_rmse = _mean_rollout_rmse(baseline, episodes, 10)
        beats_baseline = bool(nll < baseline_nll and rmse_h10 <= baseline_rmse)

    return EvalReport(
        nll=nll,
        rmse_h10=rmse_h10,
        ece=calibration_ece,
        brier=calibration_brier,
        baseline_nll=baseline_nll,
        baseline_rmse=baseline_rmse,
        beats_baseline=beats_baseline,
    )


def passes_p0(report: EvalReport, max_ece: float = 0.1) -> bool:
    """The P0 exit gate: beat the baseline and stay calibrated."""
    return report.beats_baseline is True and report.ece <= max_ece


__all__ = [
    "EvalReport",
    "STD_FLOOR",
    "brier",
    "ece",
    "evaluate",
    "gaussian_nll",
    "one_step_nll",
    "passes_p0",
    "rollout_rmse",
]
