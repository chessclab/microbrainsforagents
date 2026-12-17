from __future__ import annotations

from pathlib import Path

import pytest

from aetheris_microbrains.world.adapters import ToyLinearEnv, collect_episodes
from aetheris_microbrains.world.models import PersistenceBaseline

from aetheris_microbrains.world.schemas import Action, Observation, Prediction
from aetheris_microbrains.world.stats import (
    paired_bootstrap_ci,
    paired_comparison,
    per_episode_nll,
    per_episode_rmse,
)

GOOD = {"nll": -4.0, "rmse_h10": 0.003, "ece": 0.001, "beats_baseline": 1.0}


class OffsetModel:
    """Persistence plus a fixed offset - strictly worse on every episode."""

    model_id = "offset"
    version = "0"

    def __init__(self, offset: float) -> None:
        self.offset = offset

    def predict(self, obs: Observation, action: Action) -> Prediction:
        return Prediction(
            next_state=[value + self.offset for value in obs.vector],
            reward=0.0,
            terminated_prob=0.0,
            uncertainty=1.0,
            model_id=self.model_id,
            version=self.version,
        )

    def rollout(self, obs: Observation, actions: list[Action]) -> list[Prediction]:
        return [self.predict(obs, action) for action in actions]

    def save(self, path: Path) -> None:  # pragma: no cover - not used
        raise NotImplementedError


def test_ci_brackets_the_mean() -> None:
    mean, low, high = paired_bootstrap_ci([0.1, 0.2, 0.3, 0.4])
    assert low <= mean <= high


def test_zero_differences_are_not_significant() -> None:
    mean, low, high = paired_bootstrap_ci([0.0] * 10)
    assert mean == 0.0
    assert low == 0.0
    assert high == 0.0


def test_clear_improvement_has_upper_below_zero() -> None:
    _, _, high = paired_bootstrap_ci([-1.0, -1.1, -0.9, -1.05, -0.95])
    assert high < 0.0


def test_bootstrap_is_deterministic_per_seed() -> None:
    diffs = [0.3, -0.2, 0.5, 0.1, -0.4]
    assert paired_bootstrap_ci(diffs, seed=3) == paired_bootstrap_ci(diffs, seed=3)


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci([])


def test_per_episode_metrics_have_one_value_per_episode() -> None:
    episodes = collect_episodes(ToyLinearEnv(), n_episodes=3, steps=10, seed=0)
    baseline = PersistenceBaseline()
    assert len(per_episode_nll(baseline, episodes)) == 3
    assert len(per_episode_rmse(baseline, episodes)) == 3


def test_paired_comparison_detects_a_worse_model() -> None:
    episodes = collect_episodes(ToyLinearEnv(), n_episodes=4, steps=10, seed=0)
    # RMSE, not NLL: the persistence baseline has zero predictive std, so its
    # NLL is dominated by the std floor and is not comparable across models.
    result = paired_comparison(
        OffsetModel(0.5), PersistenceBaseline(), episodes, metric="rmse"
    )
    assert result["ci_low"] > 0.0  # worse everywhere, CI entirely above zero


def test_paired_comparison_same_model_is_inconclusive() -> None:
    episodes = collect_episodes(ToyLinearEnv(), n_episodes=4, steps=10, seed=0)
    result = paired_comparison(PersistenceBaseline(), PersistenceBaseline(), episodes)
    assert result["mean"] == 0.0
    assert result["ci_low"] == 0.0


def test_inconclusive_interval_is_not_evidence():
    from aetheris_microbrains.world.registry import eligible

    assert not eligible({**GOOD, "nll_delta_ci_low": -0.5})
