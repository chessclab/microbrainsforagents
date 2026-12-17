from __future__ import annotations

import json
import sys

import numpy as np
import pytest


from aetheris_microbrains.world.adapters import EnvironmentAdapter
from aetheris_microbrains.world.adapters.gym import (
    GymAdapter,
    _json_safe_info,
    collect_gym_episodes,
)
from aetheris_microbrains.world.schemas import Action, Episode, Transition

gymnasium = pytest.importorskip("gymnasium")

ENV_IDS = ("InvertedPendulum-v5", "InvertedPendulum-v4")


def make_adapter(**kwargs) -> GymAdapter:
    errors = []
    for env_id in ENV_IDS:
        try:
            return GymAdapter(env_id, **kwargs)
        except Exception as exc:  # missing MuJoCo backend or unavailable env id
            errors.append(f"{env_id}: {type(exc).__name__}: {exc}")
    pytest.skip("could not create InvertedPendulum-v5 or -v4: " + "; ".join(errors))


@pytest.fixture()
def env():
    adapter = make_adapter(seed=0, max_episode_steps=10)
    try:
        yield adapter
    finally:
        adapter.close()


def test_dimensions_match_spaces(env: GymAdapter) -> None:
    assert isinstance(env, EnvironmentAdapter)
    observation = env.reset(seed=0)
    assert env.observation_dim() > 0
    assert env.action_dim() > 0
    assert len(observation.vector) == env.observation_dim()
    assert len(env.sample_action().vector) == env.action_dim()


def test_reset_is_deterministic_for_same_seed(env: GymAdapter) -> None:
    first = env.reset(seed=123)
    first_action = env.sample_action()
    second = env.reset(seed=123)
    second_action = env.sample_action()
    assert first.vector == second.vector
    assert first_action.vector == second_action.vector


def test_step_returns_transition(env: GymAdapter) -> None:
    observation = env.reset(seed=7)
    action = env.sample_action()
    transition = env.step(action)

    assert isinstance(transition, Transition)
    assert transition.obs.vector == observation.vector
    assert len(transition.next_obs.vector) == env.observation_dim()
    assert np.allclose(transition.action.vector, action.vector)
    assert np.isfinite(transition.reward)
    assert isinstance(transition.terminated, bool)
    assert isinstance(transition.truncated, bool)
    assert isinstance(transition.info, dict)


def test_step_before_reset_raises() -> None:
    adapter = make_adapter(max_episode_steps=5)
    try:
        with pytest.raises(RuntimeError, match="reset"):
            adapter.step(Action(vector=[0.0] * adapter.action_dim()))
    finally:
        adapter.close()


def test_action_is_clipped_to_space(env: GymAdapter) -> None:
    env.reset(seed=0)
    space = env._env.action_space
    huge = Action(vector=[1e6] * env.action_dim())
    transition = env.step(huge)

    clipped = np.asarray(transition.action.vector)
    expected = np.clip(np.full(env.action_dim(), 1e6), space.low, space.high).ravel()
    assert np.allclose(clipped, expected)
    assert np.all(clipped <= np.asarray(space.high).ravel())
    assert np.all(clipped >= np.asarray(space.low).ravel())


def test_discrete_action_space_is_rejected() -> None:
    with pytest.raises(ValueError, match="Box"):
        GymAdapter("CartPole-v1", max_episode_steps=5)


def test_missing_gymnasium_raises_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "gymnasium", None)
    with pytest.raises(ImportError, match="gymnasium"):
        GymAdapter("InvertedPendulum-v5")


def test_collect_gym_episodes() -> None:
    adapter = make_adapter(max_episode_steps=5)
    try:
        episodes = collect_gym_episodes(adapter, n_episodes=1, max_steps=10, seed=3)
        name = adapter.name
    finally:
        adapter.close()

    assert len(episodes) == 1
    episode = episodes[0]
    assert isinstance(episode, Episode)
    assert episode.env == name
    assert episode.seed == 3
    assert len(episode.episode_id) == 32
    assert 1 <= len(episode) <= 10
    last = episode.transitions[-1]
    assert last.terminated or last.truncated or len(episode) == 10


def test_close_releases_environment() -> None:
    adapter = make_adapter(max_episode_steps=5)
    adapter.close()
    adapter.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        adapter.reset()


def test_info_is_filtered_to_json_safe_values() -> None:
    info = {
        "steps": 3,
        "done": True,
        "label": "ok",
        "score": 0.5,
        "missing": None,
        "np_int": np.int64(2),
        "np_float": np.float32(0.25),
        "array": np.zeros(3),
        "object": object(),
        "nan": float("nan"),
        "nested": {"x": 1, "bad": np.ones(2)},
        "mixed_list": [1, "two"],
    }
    safe = _json_safe_info(info)

    assert safe == {
        "steps": 3,
        "done": True,
        "label": "ok",
        "score": 0.5,
        "missing": None,
        "np_int": 2,
        "np_float": 0.25,
        "mixed_list": [1, "two"],
    }
    assert json.loads(json.dumps(safe)) == safe
