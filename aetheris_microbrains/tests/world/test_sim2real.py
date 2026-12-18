from __future__ import annotations

from pathlib import Path

import pytest

from aetheris_microbrains.world.adapters import ToyLinearEnv, collect_episodes

from aetheris_microbrains.world.models.ensemble import EnsembleConfig

from aetheris_microbrains.world.schemas import Episode, Observation, Transition
from aetheris_microbrains.world.sim2real import compute_sim_to_real_gap
from aetheris_microbrains.world.training import train_ensemble


def _shift_episodes(episodes: list[Episode], bias: float) -> list[Episode]:
    shifted: list[Episode] = []
    for ep in episodes:
        transitions = [
            Transition(
                obs=t.obs,
                action=t.action,
                reward=t.reward,
                next_obs=Observation(vector=[v + bias for v in t.next_obs.vector]),
                terminated=t.terminated,
                truncated=t.truncated,
            )
            for t in ep.transitions
        ]
        shifted.append(
            Episode(
                episode_id=f"{ep.episode_id}-real",
                env="real",
                seed=ep.seed,
                transitions=transitions,
            )
        )
    return shifted


def test_sim_to_real_gap_detects_domain_shift_and_cli(tmp_path: Path) -> None:
    sim_eps = collect_episodes(ToyLinearEnv(seed=0), n_episodes=6, steps=15, seed=0)
    model, _ = train_ensemble(
        sim_eps,
        EnsembleConfig(members=2, hidden=16, epochs=15, seed=0),
        val_fraction=0.0,
    )
    real_eps = _shift_episodes(sim_eps, bias=1.5)

    same_report = compute_sim_to_real_gap(model, sim_eps, sim_eps, horizon=5)
    assert same_report.horizon == 5
    assert same_report.samples == [90, 90]
    assert all(value == 1 for value in same_report.support_overlap)
    for bad in ([], sim_eps):
        with pytest.raises(ValueError):
            compute_sim_to_real_gap(model, sim_eps, bad, horizon=16 if bad else 5)
    assert same_report.real_gap == 0.0
    assert same_report.nll_gap == 0.0

    shifted_report = compute_sim_to_real_gap(model, sim_eps, real_eps, horizon=5)
    assert shifted_report.real_rmse_h10 > shifted_report.sim_rmse_h10
    assert shifted_report.real_gap > 0.5
    assert shifted_report.nll_gap > 0.0
    assert len(shifted_report.per_dim_rmse_gap) == len(
        sim_eps[0].transitions[0].obs.vector
    )

    from aetheris_microbrains.world.cli import gap

    assert gap(model, None, [], []) == {"available": False}
