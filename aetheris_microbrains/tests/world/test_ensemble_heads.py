"""P1: reward and termination heads on the probabilistic ensemble."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aetheris_microbrains.world.models.ensemble import (
    EnsembleConfig,
    ProbabilisticEnsemble,
)
from aetheris_microbrains.world.schemas import Action, Observation, Transition

HEAD_KEYS = ("reward_W", "reward_b", "termination_W", "termination_b")

SMALL = EnsembleConfig(members=3, hidden=16, epochs=30, batch_size=32, lr=0.01, seed=0)
HEAD_CONFIG = EnsembleConfig(
    members=4, hidden=32, epochs=120, batch_size=64, lr=0.01, seed=0
)


def _synthetic(n: int = 240, seed: int = 0) -> list[Transition]:
    """Transitions with a deterministic reward and a linear termination rule."""
    rng = np.random.default_rng(seed)
    transitions: list[Transition] = []
    for _ in range(n):
        obs = rng.normal(0.0, 1.0, 3)
        action = rng.normal(0.0, 1.0, 2)
        next_obs = 0.5 * obs + np.array([action[0], -action[1], 0.25 * action[0]])
        transitions.append(
            Transition(
                obs=Observation(vector=obs.tolist()),
                action=Action(vector=action.tolist()),
                reward=float(2.0 * obs[0] - 0.5 * action[1] + 1.0),
                next_obs=Observation(vector=next_obs.tolist()),
                terminated=bool(obs[0] + obs[1] > 0.0),
            )
        )
    return transitions


@pytest.fixture(scope="module")
def head_model() -> ProbabilisticEnsemble:
    model = ProbabilisticEnsemble(HEAD_CONFIG)
    model.fit(_synthetic(240, seed=0))
    return model


# ------------------------------------------------------------------ config


def test_head_weights_default_and_are_configurable() -> None:
    default = EnsembleConfig()
    assert default.reward_weight == 1.0
    assert default.termination_weight == 0.5
    custom = EnsembleConfig(reward_weight=0.25, termination_weight=2.0)
    assert (custom.reward_weight, custom.termination_weight) == (0.25, 2.0)


# ------------------------------------------------------------------ metrics


def test_fit_keeps_existing_metric_keys_and_adds_head_metrics() -> None:
    model = ProbabilisticEnsemble(SMALL)
    metrics = model.fit(_synthetic(60))

    assert {"train_nll", "val_nll"} <= set(metrics)
    assert {
        "train_reward_mse",
        "val_reward_mse",
        "train_termination_bce",
        "val_termination_bce",
    } <= set(metrics)
    assert all(np.isfinite(value) for value in metrics.values())


# ------------------------------------------------------------------- reward


def test_reward_head_learns_deterministic_reward(
    head_model: ProbabilisticEnsemble,
) -> None:
    held = _synthetic(80, seed=1)
    predicted = np.asarray([head_model.predict(t.obs, t.action).reward for t in held])
    target = np.asarray([t.reward for t in held])

    train_mean = float(np.mean([t.reward for t in _synthetic(240, seed=0)]))
    mean_baseline_mse = float(np.mean((target - train_mean) ** 2))
    mse = float(np.mean((predicted - target) ** 2))

    assert np.isfinite(mse)
    assert mse < 0.5 * mean_baseline_mse
    assert np.corrcoef(predicted, target)[0, 1] > 0.8


# -------------------------------------------------------------- termination


def test_termination_head_learns_separable_pattern(
    head_model: ProbabilisticEnsemble,
) -> None:
    held = _synthetic(80, seed=1)
    probs = np.asarray(
        [head_model.predict(t.obs, t.action).terminated_prob for t in held]
    )
    labels = np.asarray([float(t.terminated) for t in held])

    rate = float(np.clip(labels.mean(), 1e-9, 1.0 - 1e-9))
    base_bce = float(-np.mean(labels * np.log(rate) + (1 - labels) * np.log(1 - rate)))
    clipped = np.clip(probs, 1e-12, 1.0 - 1e-12)
    held_bce = float(
        -np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1 - clipped))
    )

    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert held_bce < base_bce
    assert probs[labels == 1].mean() > probs[labels == 0].mean()

    metrics = head_model.fit(_synthetic(240, seed=0))
    assert metrics["train_termination_bce"] < base_bce


# ---------------------------------------------------------------- prediction


def test_prediction_fields_are_populated_and_finite(
    head_model: ProbabilisticEnsemble,
) -> None:
    prediction = head_model.predict(
        Observation(vector=[0.2, -0.1, 0.3]), Action(vector=[0.1, -0.2])
    )
    assert len(prediction.next_state) == 3
    assert np.isfinite(prediction.next_state).all()
    assert np.isfinite(prediction.reward)
    assert np.isfinite(prediction.terminated_prob)
    assert 0.0 <= prediction.terminated_prob <= 1.0
    assert np.isfinite(prediction.uncertainty)
    assert prediction.uncertainty >= 0.0
    assert prediction.model_id == "ensemble"
    assert prediction.version == head_model.version


def test_state_predictions_do_not_depend_on_head_weights() -> None:
    model = ProbabilisticEnsemble(SMALL)
    model.fit(_synthetic(80))
    obs = Observation(vector=[0.2, -0.3, 0.1])
    action = Action(vector=[0.5, -0.2])
    before = model.predict(obs, action)
    before_mean, before_var = model.predict_batch(
        np.asarray([obs.vector]), np.asarray([action.vector])
    )

    # Perturb only the head read-outs: state mean/variance must not move.
    for member in model._members:
        member.reward_W = member.reward_W + 1.0
        member.reward_b = member.reward_b + 1.0
        member.termination_W = member.termination_W - 1.0
        member.termination_b = member.termination_b + 1.0

    after = model.predict(obs, action)
    after_mean, after_var = model.predict_batch(
        np.asarray([obs.vector]), np.asarray([action.vector])
    )
    np.testing.assert_array_equal(before.next_state, after.next_state)
    assert before.uncertainty == after.uncertainty
    np.testing.assert_array_equal(before_mean, after_mean)
    np.testing.assert_array_equal(before_var, after_var)
    assert before.reward != after.reward
    assert before.terminated_prob != after.terminated_prob


# --------------------------------------------------------------- persistence


def test_save_load_roundtrip_preserves_heads_and_version(
    tmp_path, head_model: ProbabilisticEnsemble
) -> None:
    path = tmp_path / "model"
    head_model.save(path)

    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    assert meta["format"] == "worldmodeller.ensemble/2"
    with np.load(path / "weights.npz") as data:
        for index in range(head_model.config.members):
            for key in HEAD_KEYS:
                assert f"m{index}_{key}" in data.files

    restored = ProbabilisticEnsemble.load(path)
    assert restored.version == head_model.version

    for transition in _synthetic(20, seed=5):
        original = head_model.predict(transition.obs, transition.action)
        reloaded = restored.predict(transition.obs, transition.action)
        np.testing.assert_array_equal(original.next_state, reloaded.next_state)
        assert original.reward == reloaded.reward
        assert original.terminated_prob == reloaded.terminated_prob
        assert original.uncertainty == reloaded.uncertainty


def test_old_format_without_heads_loads_with_zero_defaults(tmp_path) -> None:
    model = ProbabilisticEnsemble(SMALL)
    model.fit(_synthetic(60))
    path = tmp_path / "new"
    model.save(path)

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    with np.load(path / "weights.npz") as data:
        stripped = {
            key: data[key]
            for key in data.files
            if not any(key.endswith(f"_{head}") for head in HEAD_KEYS)
        }
    np.savez(legacy / "weights.npz", **stripped)

    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    meta["format"] = "worldmodeller.ensemble/1"
    meta.pop("reward_mean", None)
    meta.pop("reward_std", None)
    meta["config"].pop("reward_weight", None)
    meta["config"].pop("termination_weight", None)
    (legacy / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    restored = ProbabilisticEnsemble.load(legacy)
    # Missing config fields fall back to the documented defaults.
    assert restored.config.reward_weight == 1.0
    assert restored.config.termination_weight == 0.5

    obs = Observation(vector=[0.3, -0.2, 0.1])
    action = Action(vector=[0.4, -0.1])
    prediction = restored.predict(obs, action)
    original = model.predict(obs, action)

    # State behaviour is untouched by the missing heads.
    np.testing.assert_array_equal(prediction.next_state, original.next_state)
    assert prediction.uncertainty == original.uncertainty
    assert restored.nll(_synthetic(10, seed=3)) == model.nll(_synthetic(10, seed=3))

    # Documented legacy default: zero reward and exactly 0.0 termination
    # probability (a -inf logit), never 0.5.
    assert prediction.reward == 0.0
    assert prediction.terminated_prob == 0.0

    # Deterministic: loading twice gives the same version.
    assert ProbabilisticEnsemble.load(legacy).version == restored.version
