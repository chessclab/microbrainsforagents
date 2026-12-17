from __future__ import annotations

import numpy as np

from aetheris_microbrains.world.adapters import ToyLinearEnv, collect_episodes
from aetheris_microbrains.world.models.ensemble import EnsembleConfig
from aetheris_microbrains.world.training import (
    split_episodes,
    train_ensemble,
    transitions_of,
)

SMALL = EnsembleConfig(members=3, hidden=16, epochs=25, batch_size=32, lr=0.01, seed=0)


def _episodes(n_episodes: int = 6, steps: int = 20, seed: int = 0):
    return collect_episodes(ToyLinearEnv(seed=0), n_episodes, steps=steps, seed=seed)


def test_split_episodes_is_deterministic_and_disjoint() -> None:
    episodes = _episodes(n_episodes=5)
    train_a, val_a = split_episodes(episodes, val_fraction=0.4, seed=0)
    train_b, val_b = split_episodes(episodes, val_fraction=0.4, seed=0)

    assert [e.episode_id for e in train_a] == [e.episode_id for e in train_b]
    assert [e.episode_id for e in val_a] == [e.episode_id for e in val_b]
    assert len(val_a) == 2
    assert len(train_a) == 3

    train_ids = {e.episode_id for e in train_a}
    val_ids = {e.episode_id for e in val_a}
    assert not train_ids & val_ids
    assert train_ids | val_ids == {e.episode_id for e in episodes}


def test_split_episodes_edge_cases() -> None:
    assert split_episodes([]) == ([], [])

    single = _episodes(n_episodes=1, steps=5)
    train, val = split_episodes(single, val_fraction=0.5)
    assert len(train) == 1 and val == []

    episodes = _episodes(n_episodes=4, steps=5)
    train, val = split_episodes(episodes, val_fraction=0.0)
    assert len(train) == 4 and val == []

    train, val = split_episodes(episodes, val_fraction=0.9)
    assert len(train) == 1 and len(val) == 3


def test_transitions_of_flattens_in_order() -> None:
    episodes = _episodes(n_episodes=3, steps=7)
    transitions = transitions_of(episodes)
    assert len(transitions) == 21
    assert transitions[0] is episodes[0].transitions[0]
    assert transitions[7] is episodes[1].transitions[0]


def test_train_ensemble_returns_fitted_model_and_metrics() -> None:
    episodes = _episodes(n_episodes=6, steps=20)
    model, metrics = train_ensemble(episodes, config=SMALL, val_fraction=0.2)

    assert model.version != "unfitted"
    assert {"train_nll", "val_nll", "n_train_transitions", "n_val_transitions"} <= set(
        metrics
    )
    assert all(np.isfinite(value) for value in metrics.values())
    assert metrics["n_train_transitions"] > 0
    assert metrics["n_val_transitions"] > 0


def test_p0_exit_criterion_ensemble_nll_beats_persistence() -> None:
    """P0 gate: held-out one-step NLL < persistence baseline NLL."""
    episodes = _episodes(n_episodes=10, steps=40, seed=5)
    train_episodes, val_episodes = split_episodes(episodes, val_fraction=0.2, seed=0)
    config = EnsembleConfig(
        members=3, hidden=16, epochs=100, batch_size=32, lr=0.01, seed=0
    )

    model, _ = train_ensemble(train_episodes, config=config)

    val = transitions_of(val_episodes)
    assert val
    ensemble_nll = model.nll(val)

    # Persistence baseline: mean = current obs, variance = empirical variance
    # of deltas, estimated on the *training* transitions only.
    train = transitions_of(train_episodes)
    train_obs = np.asarray([t.obs.vector for t in train])
    train_next = np.asarray([t.next_obs.vector for t in train])
    delta_var = np.var(train_next - train_obs, axis=0) + 1e-6

    val_obs = np.asarray([t.obs.vector for t in val])
    val_next = np.asarray([t.next_obs.vector for t in val])
    persistence_nll = float(
        np.mean(
            0.5
            * np.sum(
                np.log(2.0 * np.pi * delta_var) + (val_next - val_obs) ** 2 / delta_var,
                axis=1,
            )
        )
    )

    assert ensemble_nll < persistence_nll
