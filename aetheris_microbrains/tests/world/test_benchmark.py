from __future__ import annotations

from aetheris_microbrains.world.adapters import ToyLinearEnv
from aetheris_microbrains.world.benchmark import run_mpc_benchmark
from aetheris_microbrains.world.models import PersistenceBaseline
from aetheris_microbrains.world.planning import MPPIPlanner, PlanConfig


def test_benchmark_smoke() -> None:
    planner = MPPIPlanner(PlanConfig(horizon=3, samples=8, iterations=1, seed=0))
    result = run_mpc_benchmark(
        ToyLinearEnv(),
        PersistenceBaseline(),
        episodes=1,
        max_steps=3,
        planner=planner,
        seed=0,
    )
    assert result.episodes == 1
    assert result.steps >= 1
    assert result.to_dict()["env"] == "toy-linear"
    assert len(result.mpc_episode_returns) == 1
    assert len(result.random_episode_returns) == 1


def test_benchmark_is_paired_and_deterministic() -> None:
    planner = MPPIPlanner(PlanConfig(horizon=3, samples=8, iterations=1, seed=7))
    first = run_mpc_benchmark(
        ToyLinearEnv(),
        PersistenceBaseline(),
        episodes=2,
        max_steps=3,
        planner=planner,
        seed=7,
    )
    second = run_mpc_benchmark(
        ToyLinearEnv(),
        PersistenceBaseline(),
        episodes=2,
        max_steps=3,
        planner=planner,
        seed=7,
    )
    assert first.mpc_episode_returns == second.mpc_episode_returns
    assert first.random_episode_returns == second.random_episode_returns
