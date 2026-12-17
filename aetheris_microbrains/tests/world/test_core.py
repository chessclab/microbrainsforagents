from __future__ import annotations

from aetheris_microbrains.world.adapters import ToyLinearEnv, collect_episodes
from aetheris_microbrains.world.models import PersistenceBaseline
from aetheris_microbrains.world.schemas import Action, Observation


def test_toy_env_shapes_and_determinism() -> None:
    env = ToyLinearEnv(obs_dim=4, action_dim=2, seed=7)
    first = env.reset(seed=3)
    assert len(first.vector) == 4

    action = Action(vector=[0.1, -0.2])
    step_a = env.step(action)
    env.reset(seed=3)
    step_b = env.step(action)
    assert step_a.next_obs.vector == step_b.next_obs.vector
    assert len(step_a.obs.vector) == 4


def test_collect_episodes_roundtrip() -> None:
    env = ToyLinearEnv()
    episodes = collect_episodes(env, n_episodes=2, steps=10, seed=1)
    assert len(episodes) == 2
    assert all(len(episode) == 10 for episode in episodes)


def test_persistence_predicts_current_state(tmp_path) -> None:
    model = PersistenceBaseline()
    obs = Observation(vector=[1.0, 2.0, 3.0])
    prediction = model.predict(obs, Action(vector=[0.5]))
    assert prediction.next_state == [1.0, 2.0, 3.0]
    assert prediction.uncertainty == 0.0

    model.save(tmp_path / "persistence")
    assert (tmp_path / "persistence" / "model.txt").is_file()
