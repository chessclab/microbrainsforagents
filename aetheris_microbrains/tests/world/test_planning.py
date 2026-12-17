from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from aetheris_microbrains.world.adapters import ToyLinearEnv, collect_episodes
from aetheris_microbrains.world.models.ensemble import EnsembleConfig
from aetheris_microbrains.world.models.persistence import PersistenceBaseline
from aetheris_microbrains.world.planning import (
    CEMPlanner,
    MPPIPlanner,
    PlanConfig,
    PlanResult,
    Planner,
    SafeController,
)
from aetheris_microbrains.world.training import train_ensemble
from aetheris_microbrains.world.schemas import Action, Observation, Prediction

TINY = PlanConfig(
    horizon=3,
    samples=32,
    iterations=4,
    elites=8,
    temperature=0.5,
    discount=1.0,
    seed=0,
)


class AnalyticModel:
    """1-D integrator with known optimum: next = position + action, reward = -next^2.

    Starting from position 1.0 the optimal first action is -1.0 (drive the
    state to the origin) followed by zeros.
    """

    model_id = "analytic"
    version = "1"

    def __init__(
        self, uncertainty_scale: float = 0.0, terminated_prob: float = 0.0
    ) -> None:
        self.uncertainty_scale = uncertainty_scale
        self.terminated_prob = terminated_prob

    def predict(self, obs: Observation, action: Action) -> Prediction:
        position = obs.vector[0] + action.vector[0]
        return Prediction(
            next_state=[position],
            reward=-(position * position),
            terminated_prob=self.terminated_prob,
            uncertainty=self.uncertainty_scale * abs(action.vector[0]),
            model_id=self.model_id,
            version=self.version,
        )

    def rollout(self, obs: Observation, actions: list[Action]) -> list[Prediction]:
        raise AssertionError(
            "planners must imagine closed-loop with predict, not rollout"
        )


class ConstantRewardModel:
    """Every step pays the same reward and keeps the state; termination is fixed."""

    model_id = "constant"
    version = "1"

    def __init__(self, reward: float = 1.0, terminated_prob: float = 0.0) -> None:
        self.reward = reward
        self.terminated_prob = terminated_prob

    def predict(self, obs: Observation, action: Action) -> Prediction:
        return Prediction(
            next_state=list(obs.vector),
            reward=self.reward,
            terminated_prob=self.terminated_prob,
            uncertainty=0.0,
            model_id=self.model_id,
            version=self.version,
        )


class GreedyModel:
    """Pays the first action component without bound, to exercise the clamp."""

    model_id = "greedy"
    version = "1"

    def predict(self, obs: Observation, action: Action) -> Prediction:
        return Prediction(
            next_state=[0.0],
            reward=action.vector[0],
            terminated_prob=0.0,
            uncertainty=0.0,
            model_id=self.model_id,
            version=self.version,
        )


def _analytic_return(
    actions: np.ndarray, start: float = 1.0, discount: float = 1.0
) -> float:
    """Ground-truth return of an action sequence under :class:`AnalyticModel`."""
    position = start
    total = 0.0
    weight = 1.0
    for action in actions:
        position += float(action)
        total += weight * -(position**2)
        weight *= discount
    return total


@pytest.mark.parametrize("planner_cls", [MPPIPlanner, CEMPlanner])
def test_implements_the_planner_protocol(planner_cls) -> None:
    assert isinstance(planner_cls(TINY), Planner)


@pytest.mark.parametrize("planner_cls", [MPPIPlanner, CEMPlanner])
def test_returns_a_well_formed_plan(planner_cls) -> None:
    result = planner_cls(TINY).plan(
        AnalyticModel(), Observation(vector=[1.0]), action_dim=1
    )
    assert isinstance(result, PlanResult)
    assert len(result.actions) == TINY.horizon
    assert all(len(action.vector) == 1 for action in result.actions)
    assert np.isfinite(result.predicted_return)
    assert np.isfinite(result.predicted_uncertainty)


def test_mppi_beats_random_sampling_and_improves_with_iterations() -> None:
    obs = Observation(vector=[1.0])
    model = AnalyticModel()
    config = replace(TINY, horizon=3, samples=32, iterations=5)

    one_iteration = MPPIPlanner(replace(config, iterations=1)).plan(
        model, obs, action_dim=1
    )
    five_iterations = MPPIPlanner(config).plan(model, obs, action_dim=1)

    rng = np.random.default_rng(1234)
    random_best = max(_analytic_return(rng.normal(0.0, 1.0, size=3)) for _ in range(32))

    assert five_iterations.predicted_return > one_iteration.predicted_return
    assert five_iterations.predicted_return > random_best
    assert five_iterations.actions[0].vector[0] < 0.0  # moves toward the origin


def test_cem_mean_converges_toward_the_better_direction() -> None:
    obs = Observation(vector=[1.0])
    model = AnalyticModel()
    config = replace(TINY, horizon=1, samples=32, elites=8)

    one = CEMPlanner(replace(config, iterations=1))
    one.plan(model, obs, action_dim=1)
    five = CEMPlanner(replace(config, iterations=5))
    five.plan(model, obs, action_dim=1)

    assert one.last_mean is not None and five.last_mean is not None
    assert five.last_mean[0, 0] < 0.0
    # The refitted mean ends up closer to the analytic optimum -1.0.
    assert abs(five.last_mean[0, 0] + 1.0) < abs(one.last_mean[0, 0] + 1.0)


@pytest.mark.parametrize("planner_cls", [MPPIPlanner, CEMPlanner])
def test_deterministic_given_the_seed(planner_cls) -> None:
    obs = Observation(vector=[1.0])
    first = planner_cls(TINY).plan(AnalyticModel(), obs, action_dim=1)
    second = planner_cls(TINY).plan(AnalyticModel(), obs, action_dim=1)
    assert first.actions == second.actions
    assert first.predicted_return == second.predicted_return
    assert first.predicted_uncertainty == second.predicted_uncertainty


def test_deterministic_termination_short_circuits_the_return() -> None:
    config = PlanConfig(
        horizon=5, samples=8, iterations=2, elites=2, discount=1.0, seed=0
    )
    obs = Observation(vector=[0.0])

    terminating = MPPIPlanner(config).plan(
        ConstantRewardModel(reward=1.0, terminated_prob=1.0), obs, action_dim=1
    )
    # The episode ends after the first step: one reward, i.e. the horizon-1 return.
    assert terminating.predicted_return == pytest.approx(1.0)

    surviving = MPPIPlanner(config).plan(
        ConstantRewardModel(reward=1.0), obs, action_dim=1
    )
    assert surviving.predicted_return == pytest.approx(5.0)


def test_termination_probability_discounts_future_reward() -> None:
    config = PlanConfig(
        horizon=3, samples=4, iterations=1, elites=2, discount=1.0, seed=0
    )
    result = MPPIPlanner(config).plan(
        ConstantRewardModel(reward=1.0, terminated_prob=0.5),
        Observation(vector=[0.0]),
        action_dim=1,
    )
    # survival: 1, 0.5, 0.25 -> 1 + 0.5 + 0.25
    assert result.predicted_return == pytest.approx(1.75)


def test_uncertainty_penalty_steers_away_from_risky_actions() -> None:
    obs = Observation(vector=[1.0])
    model = AnalyticModel(uncertainty_scale=10.0)
    config = replace(TINY, horizon=2, samples=32, iterations=4)

    free = MPPIPlanner(config).plan(model, obs, action_dim=1)
    cautious = MPPIPlanner(replace(config, uncertainty_penalty=5.0)).plan(
        model, obs, action_dim=1
    )

    assert cautious.predicted_uncertainty < free.predicted_uncertainty
    assert cautious.actions[0].vector[0] > free.actions[0].vector[0]


@pytest.mark.parametrize("planner_cls", [MPPIPlanner, CEMPlanner])
def test_persistence_baseline_plans_without_crashing(planner_cls) -> None:
    config = PlanConfig(horizon=3, samples=8, iterations=2, elites=2, seed=1)
    result = planner_cls(config).plan(
        PersistenceBaseline(), Observation(vector=[0.5, -0.5]), action_dim=2
    )
    assert len(result.actions) == 3
    assert all(len(action.vector) == 2 for action in result.actions)
    assert np.isfinite(result.predicted_return)
    assert np.isfinite(result.predicted_uncertainty)


def test_extreme_samples_are_clamped() -> None:
    config = PlanConfig(horizon=1, samples=8, iterations=20, elites=2, seed=0)
    result = MPPIPlanner(config).plan(
        GreedyModel(), Observation(vector=[0.0]), action_dim=1
    )
    assert all(abs(action.vector[0]) <= 10.0 for action in result.actions)
    assert np.isfinite(result.predicted_return)


@pytest.mark.parametrize(
    "kwargs", [{"horizon": 0}, {"samples": 0}, {"iterations": 0}, {"elites": 0}]
)
def test_plan_config_validates_positive_counts(kwargs) -> None:
    with pytest.raises(ValueError):
        PlanConfig(**kwargs)


def test_plan_rejects_empty_action_dim() -> None:
    with pytest.raises(ValueError):
        MPPIPlanner(TINY).plan(AnalyticModel(), Observation(vector=[1.0]), action_dim=0)


def test_vectorized_ensemble_planning_matches_scalar() -> None:
    episodes = collect_episodes(ToyLinearEnv(seed=0), n_episodes=6, steps=20, seed=0)
    model, _ = train_ensemble(
        episodes,
        EnsembleConfig(members=2, hidden=16, epochs=15, seed=0),
        val_fraction=0.0,
    )
    obs = episodes[0].transitions[0].obs
    action_dim = len(episodes[0].transitions[0].action.vector)
    cfg = PlanConfig(
        horizon=4, samples=16, iterations=2, seed=7, uncertainty_penalty=0.5
    )

    batched = MPPIPlanner(cfg).plan(model, obs, action_dim=action_dim)

    class ScalarOnlyProxy:
        def predict(self, o: Observation, a: Action) -> Prediction:
            return model.predict(o, a)

    scalar = MPPIPlanner(cfg).plan(ScalarOnlyProxy(), obs, action_dim=action_dim)
    assert batched.predicted_return == pytest.approx(
        scalar.predicted_return, rel=1e-6, abs=1e-6
    )
    assert batched.predicted_uncertainty == pytest.approx(
        scalar.predicted_uncertainty, rel=1e-6, abs=1e-6
    )
    assert np.allclose(
        [a.vector for a in batched.actions],
        [a.vector for a in scalar.actions],
        atol=1e-6,
    )


def test_abstain_threshold_and_safe_controller() -> None:
    obs = Observation(vector=[1.0])
    fallback_action = Action(vector=[0.0])

    high_unc_model = AnalyticModel(uncertainty_scale=5.0)
    abstain_cfg = replace(TINY, abstain_threshold=0.05)
    plan = MPPIPlanner(abstain_cfg).plan(high_unc_model, obs, action_dim=1)
    assert plan.abstained is True

    controller_fallback = SafeController(
        high_unc_model,
        MPPIPlanner(TINY),
        lambda _obs: fallback_action,
        abstain_threshold=0.05,
    )
    res_fb = controller_fallback.act(obs, action_dim=1)
    assert res_fb.used_fallback is True
    assert res_fb.action == fallback_action

    low_unc_model = AnalyticModel(uncertainty_scale=0.0)
    controller_ok = SafeController(
        low_unc_model,
        MPPIPlanner(TINY),
        lambda _obs: fallback_action,
        abstain_threshold=0.5,
    )
    res_ok = controller_ok.act(obs, action_dim=1)
    assert res_ok.used_fallback is False
    assert res_ok.action == res_ok.plan.actions[0]
