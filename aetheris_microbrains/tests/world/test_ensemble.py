from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from aetheris_microbrains.world.adapters import ToyLinearEnv, collect_episodes
from aetheris_microbrains.world.models import WorldModel
from aetheris_microbrains.world.models.ensemble import (
    EnsembleConfig,
    ProbabilisticEnsemble,
)
from aetheris_microbrains.world.schemas import Action, Observation, Transition

SMALL = EnsembleConfig(members=3, hidden=16, epochs=25, batch_size=32, lr=0.01, seed=0)


def _transitions(
    n_episodes: int = 4, steps: int = 20, seed: int = 0
) -> list[Transition]:
    env = ToyLinearEnv(seed=0)
    episodes = collect_episodes(env, n_episodes=n_episodes, steps=steps, seed=seed)
    return [transition for episode in episodes for transition in episode.transitions]


@pytest.fixture(scope="module")
def fitted() -> ProbabilisticEnsemble:
    model = ProbabilisticEnsemble(SMALL)
    model.fit(_transitions())
    return model


def test_fit_returns_finite_nll_metrics(fitted: ProbabilisticEnsemble) -> None:
    metrics = fitted.fit(_transitions())
    assert {"train_nll", "val_nll"} <= set(metrics)
    assert all(np.isfinite(value) for value in metrics.values())


def test_version_is_deterministic_and_weights_sensitive() -> None:
    first = ProbabilisticEnsemble(SMALL)
    first.fit(_transitions())
    second = ProbabilisticEnsemble(SMALL)
    second.fit(_transitions())
    assert first.version == second.version

    other = ProbabilisticEnsemble(replace(SMALL, seed=1))
    other.fit(_transitions())
    assert other.version != first.version


def test_unfitted_model_is_lazy_and_fails_loudly(tmp_path) -> None:
    model = ProbabilisticEnsemble(SMALL)
    assert model.version == "unfitted"
    with pytest.raises(RuntimeError):
        model.predict(Observation(vector=[0.0] * 4), Action(vector=[0.0] * 2))
    with pytest.raises(RuntimeError):
        model.save(tmp_path / "nope")
    with pytest.raises(ValueError):
        model.fit([])


def test_predict_contract(fitted: ProbabilisticEnsemble) -> None:
    obs = Observation(vector=[0.1, -0.2, 0.3, 0.0])
    action = Action(vector=[0.5, -0.5])
    prediction = fitted.predict(obs, action)

    assert isinstance(fitted, WorldModel)
    assert len(prediction.next_state) == 4
    assert np.isfinite(prediction.next_state).all()
    assert prediction.uncertainty >= 0.0
    assert np.isfinite(prediction.reward)
    assert 0.0 <= prediction.terminated_prob <= 1.0
    assert prediction.model_id == "ensemble"
    assert prediction.version == fitted.version


def test_predict_batch_matches_predict(fitted: ProbabilisticEnsemble) -> None:
    rng = np.random.default_rng(0)
    obs = rng.normal(0.0, 0.2, (5, 4))
    actions = rng.uniform(-1.0, 1.0, (5, 2))

    mean, variance = fitted.predict_batch(obs, actions)
    assert mean.shape == (5, 4)
    assert variance.shape == (5, 4)
    assert np.all(variance >= 0.0)
    for index in range(5):
        single = fitted.predict(
            Observation(vector=obs[index].tolist()),
            Action(vector=actions[index].tolist()),
        )
        np.testing.assert_allclose(
            single.next_state, mean[index], rtol=1e-12, atol=1e-12
        )


def test_predict_batch_validates_shapes(fitted: ProbabilisticEnsemble) -> None:
    with pytest.raises(ValueError):
        fitted.predict_batch(np.zeros((2, 3)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        fitted.predict_batch(np.zeros((2, 4)), np.zeros((3, 2)))


def test_rollout_feeds_predictions_back(fitted: ProbabilisticEnsemble) -> None:
    actions = [
        Action(vector=[0.1, 0.1]),
        Action(vector=[-0.2, 0.0]),
        Action(vector=[0.0, 0.3]),
    ]
    predictions = fitted.rollout(Observation(vector=[0.0, 0.1, -0.1, 0.2]), actions)
    assert len(predictions) == len(actions)
    assert all(len(prediction.next_state) == 4 for prediction in predictions)
    assert fitted.rollout(Observation(vector=[0.0] * 4), []) == []


def test_save_load_roundtrip(tmp_path, fitted: ProbabilisticEnsemble) -> None:
    path = tmp_path / "ensemble"
    fitted.save(path)
    assert (path / "weights.npz").is_file()
    assert (path / "meta.json").is_file()

    restored = ProbabilisticEnsemble.load(path)
    assert restored.version == fitted.version
    assert restored.config == fitted.config
    assert restored.obs_dim == fitted.obs_dim
    assert restored.action_dim == fitted.action_dim

    obs = Observation(vector=[0.3, -0.1, 0.2, 0.0])
    action = Action(vector=[0.2, -0.4])
    original = fitted.predict(obs, action)
    reloaded = restored.predict(obs, action)
    np.testing.assert_array_equal(original.next_state, reloaded.next_state)
    assert original.uncertainty == reloaded.uncertainty

    val = _transitions(n_episodes=1, steps=10, seed=9)
    assert restored.nll(val) == fitted.nll(val)
