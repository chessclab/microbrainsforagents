"""Planning in a learned world model: MPPI and CEM over imagined rollouts.

The planner owns the imagination loop. For every candidate action sequence it
starts from the real observation and feeds each prediction back in as the next
observation - ``Observation(vector=prediction.next_state, meta=obs.meta)`` -
rather than relying on ``model.rollout`` semantics. A model therefore cannot
leak its own internal state into planning.

Scoring
-------
Per candidate, the discounted reward is accumulated with a survival weight::

    survival_0 = 1
    return_t   = return_{t-1} + discount**t * reward_t * survival_t
    survival_{t+1} = survival_t * (1 - terminated_prob_t)

so rewards after a likely termination fade out instead of being invented, and
a deterministic termination (``terminated_prob == 1``) stops the rollout
immediately. The optimisation score adds an uncertainty penalty::

    score = return - uncertainty_penalty * mean(uncertainty_t)

Search
------
:class:`MPPIPlanner` weights every sample by ``softmax(score / temperature)``
and updates the sampling mean, keeping the sampling std (with a small floor).
:class:`CEMPlanner` keeps the top ``elites`` samples and refits mean and std
each iteration. Both are seeded from :attr:`PlanConfig.seed` and therefore
deterministic, and both return the best-scoring sequence seen across all
iterations together with its raw return and mean uncertainty.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .models.base import WorldModel
from .schemas import Action, Observation

#: Hard box on sampled actions; purely a numerical guard, not a task space.
_ACTION_LIMIT = 10.0
#: Initial sampling std of the Gaussian over action sequences.
_INITIAL_STD = 1.0
#: Lower bound on the sampling std so a collapsed distribution can still move.
_STD_FLOOR = 1e-3


@dataclass(frozen=True)
class PlanConfig:
    """Hyperparameters shared by :class:`MPPIPlanner` and :class:`CEMPlanner`."""

    horizon: int = 10
    samples: int = 256
    iterations: int = 3
    elites: int = 32
    temperature: float = 1.0
    discount: float = 0.99
    uncertainty_penalty: float = 0.0
    abstain_threshold: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.samples < 1:
            raise ValueError(f"samples must be >= 1, got {self.samples}")
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if self.elites < 1:
            raise ValueError(f"elites must be >= 1, got {self.elites}")
        if not np.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(
                f"temperature must be finite and > 0, got {self.temperature}"
            )
        if not 0.0 <= self.discount <= 1.0:
            raise ValueError(f"discount must be in [0, 1], got {self.discount}")
        if not np.isfinite(self.uncertainty_penalty) or self.uncertainty_penalty < 0.0:
            raise ValueError(
                f"uncertainty_penalty must be finite and >= 0, got {self.uncertainty_penalty}"
            )
        if self.abstain_threshold is not None and (
            not np.isfinite(self.abstain_threshold) or self.abstain_threshold < 0.0
        ):
            raise ValueError(
                f"abstain_threshold must be finite and >= 0, got {self.abstain_threshold}"
            )


@dataclass
class PlanResult:
    """The chosen action sequence and what the model expected of it."""

    actions: list[Action]
    predicted_return: float
    predicted_uncertainty: float
    abstained: bool = False


@runtime_checkable
class Planner(Protocol):
    """A planner that searches an action sequence inside a world model."""

    def plan(
        self, model: WorldModel, obs: Observation, action_dim: int
    ) -> PlanResult: ...


class _SamplingPlanner:
    """Shared imagination, scoring and improvement loop for sampling planners."""

    def __init__(self, config: PlanConfig = PlanConfig()) -> None:
        self._config = config
        self._last_mean: np.ndarray | None = None

    @property
    def config(self) -> PlanConfig:
        return self._config

    @property
    def last_mean(self) -> np.ndarray | None:
        """Sampling mean after the most recent plan (a copy; diagnostics)."""
        return None if self._last_mean is None else self._last_mean.copy()

    def plan(self, model: WorldModel, obs: Observation, action_dim: int) -> PlanResult:
        """Search ``horizon`` actions for ``action_dim``-wide controls."""
        if action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {action_dim}")
        config = self._config
        rng = np.random.default_rng(config.seed)
        mean = np.zeros((config.horizon, action_dim))
        std = np.full((config.horizon, action_dim), _INITIAL_STD)

        best_score = -np.inf
        best_sequence = np.zeros((config.horizon, action_dim))
        best_return = 0.0
        best_uncertainty = 0.0

        batch_fn = getattr(model, "predict_step_batch", None)
        use_batch = callable(batch_fn)

        for _ in range(config.iterations):
            candidates = np.clip(
                rng.normal(
                    mean, std, size=(config.samples, config.horizon, action_dim)
                ),
                -_ACTION_LIMIT,
                _ACTION_LIMIT,
            )
            if use_batch:
                scores, returns, uncertainties = self._evaluate_batch(
                    model, obs, candidates
                )
            else:
                scores = np.empty(config.samples)
                returns = np.empty(config.samples)
                uncertainties = np.empty(config.samples)
                for index in range(config.samples):
                    scores[index], returns[index], uncertainties[index] = self._score(
                        model, obs, candidates[index]
                    )
            best = int(np.argmax(scores))
            if scores[best] > best_score:
                best_score = float(scores[best])
                best_sequence = candidates[best].copy()
                best_return = float(returns[best])
                best_uncertainty = float(uncertainties[best])

            mean, std = self._update(candidates, scores, mean, std)
            mean = np.clip(mean, -_ACTION_LIMIT, _ACTION_LIMIT)
            std = np.maximum(std, _STD_FLOOR)

        self._last_mean = mean
        abstained = bool(
            config.abstain_threshold is not None
            and best_uncertainty > config.abstain_threshold
        )
        return PlanResult(
            actions=[Action(vector=row.tolist()) for row in best_sequence],
            predicted_return=best_return,
            predicted_uncertainty=best_uncertainty,
            abstained=abstained,
        )

    def _evaluate_batch(
        self, model: WorldModel, obs: Observation, candidates: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized closed-loop imagination across all candidate sequences."""
        n_samples, horizon, _ = candidates.shape
        current = np.repeat(
            np.asarray(obs.vector, dtype=float)[None, :], n_samples, axis=0
        )
        total = np.zeros(n_samples, dtype=float)
        survival = np.ones(n_samples, dtype=float)
        discount = 1.0
        uncertainty_sum = np.zeros(n_samples, dtype=float)
        steps = np.zeros(n_samples, dtype=float)

        for step in range(horizon):
            active = survival > 0.0
            if not np.any(active):
                break
            next_state, reward, terminated_prob, uncertainty = model.predict_step_batch(  # type: ignore[attr-defined]
                current, candidates[:, step, :]
            )
            active_f = active.astype(float)
            total += active_f * discount * reward * survival
            uncertainty_sum += active_f * uncertainty
            steps += active_f
            clipped_term = np.clip(terminated_prob, 0.0, 1.0)
            survival = np.where(active, survival * (1.0 - clipped_term), 0.0)
            current = next_state
            discount *= self._config.discount

        mean_uncertainty = np.divide(
            uncertainty_sum,
            steps,
            out=np.zeros_like(uncertainty_sum),
            where=steps > 0,
        )
        scores = total - self._config.uncertainty_penalty * mean_uncertainty
        return scores, total, mean_uncertainty

    def _score(
        self, model: WorldModel, obs: Observation, actions: np.ndarray
    ) -> tuple[float, float, float]:
        total, uncertainty = self._evaluate(model, obs, actions)
        score = total - self._config.uncertainty_penalty * uncertainty
        return score, total, uncertainty

    def _evaluate(
        self, model: WorldModel, obs: Observation, actions: np.ndarray
    ) -> tuple[float, float]:
        """Closed-loop imagination of one sequence: ``(return, mean uncertainty)``."""
        current = obs
        total = 0.0
        survival = 1.0
        discount = 1.0
        uncertainty = 0.0
        steps = 0
        for action in actions:
            prediction = model.predict(current, Action(vector=action.tolist()))
            total += discount * prediction.reward * survival
            uncertainty += prediction.uncertainty
            steps += 1
            survival *= 1.0 - min(1.0, max(0.0, prediction.terminated_prob))
            if survival <= 0.0:
                break
            current = Observation(vector=list(prediction.next_state), meta=obs.meta)
            discount *= self._config.discount
        return total, uncertainty / steps if steps else 0.0

    def _update(
        self,
        candidates: np.ndarray,
        scores: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class MPPIPlanner(_SamplingPlanner):
    """Model-predictive path integral control: softmax-weighted samples.

    The sampling std is held fixed across iterations (MPPI smooths the mean,
    it does not anneal the exploration); only the mean is updated from the
    exponentially weighted samples.
    """

    def _update(
        self,
        candidates: np.ndarray,
        scores: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        weights = _softmax(scores / self._config.temperature)
        updated = np.tensordot(weights, candidates, axes=1)
        return updated, std


class CEMPlanner(_SamplingPlanner):
    """Cross-entropy method: refit the Gaussian to the top ``elites`` samples."""

    def _update(
        self,
        candidates: np.ndarray,
        scores: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        elite_count = min(self._config.elites, len(candidates))
        elites = candidates[np.argsort(scores)[-elite_count:]]
        return elites.mean(axis=0), elites.std(axis=0)


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    weights = np.exp(shifted)
    return weights / np.sum(weights)


@dataclass
class SafeControlResult:
    """Action selected by :class:`SafeController` with fallback telemetry."""

    action: Action
    plan: PlanResult
    used_fallback: bool
    reason: str


class SafeController:
    """Uncertainty-gated wrapper around a world-model planner and reactive fallback."""

    def __init__(
        self,
        model: WorldModel,
        planner: Planner,
        fallback_policy: Callable[[Observation], Action],
        *,
        abstain_threshold: float | None = None,
    ) -> None:
        self.model = model
        self.planner = planner
        self.fallback_policy = fallback_policy
        self.abstain_threshold = abstain_threshold

    def act(self, obs: Observation, action_dim: int) -> SafeControlResult:
        """Plan an action, falling back when predicted uncertainty exceeds threshold."""
        plan = self.planner.plan(self.model, obs, action_dim)
        exceeded = (
            self.abstain_threshold is not None
            and plan.predicted_uncertainty > self.abstain_threshold
        )
        if plan.abstained or exceeded:
            return SafeControlResult(
                action=self.fallback_policy(obs),
                plan=plan,
                used_fallback=True,
                reason=f"uncertainty {plan.predicted_uncertainty:.4f} exceeded threshold",
            )
        return SafeControlResult(
            action=plan.actions[0],
            plan=plan,
            used_fallback=False,
            reason="within uncertainty threshold",
        )
