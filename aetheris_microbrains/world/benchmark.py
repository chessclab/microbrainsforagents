"""MPC benchmark: does planning in the learned model beat a reactive baseline?

The reactive baseline is a uniformly random policy. Both policies run on the
same environment with the same seeds, so the comparison is paired.

This is the P1 exit test in miniature: a world model is only useful if acting
through it improves return without needing more information than the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

from .adapters.base import EnvironmentAdapter
from .models.base import WorldModel
from .planning import MPPIPlanner, PlanConfig, Planner


@dataclass
class BenchmarkResult:
    env: str
    episodes: int
    steps: int
    mpc_return: float
    random_return: float
    improved: bool
    mean_uncertainty: float
    mpc_episode_returns: list[float]
    random_episode_returns: list[float]

    def to_dict(self) -> dict:
        return {
            "env": self.env,
            "episodes": self.episodes,
            "steps": self.steps,
            "mpc_return": round(self.mpc_return, 4),
            "random_return": round(self.random_return, 4),
            "improved": self.improved,
            "mean_uncertainty": round(self.mean_uncertainty, 4),
            "mpc_episode_returns": [round(r, 4) for r in self.mpc_episode_returns],
            "random_episode_returns": [
                round(r, 4) for r in self.random_episode_returns
            ],
        }


def _run_policy(
    env: EnvironmentAdapter,
    seed: int,
    max_steps: int,
    planner: Planner | None,
    model: WorldModel | None,
) -> tuple[float, int, list[float]]:
    """Run one episode; returns (return, steps, per-step uncertainties)."""
    obs = env.reset(seed=seed)
    total = 0.0
    steps = 0
    uncertainties: list[float] = []
    for _ in range(max_steps):
        if planner is not None and model is not None:
            plan = planner.plan(model, obs, env.action_dim())
            action = plan.actions[0]
            uncertainties.append(plan.predicted_uncertainty)
        else:
            action = env.sample_action()
        transition = env.step(action)
        total += transition.reward
        obs = transition.next_obs
        steps += 1
        if transition.terminated or transition.truncated:
            break
    return total, steps, uncertainties


def run_mpc_benchmark(
    env: EnvironmentAdapter,
    model: WorldModel,
    *,
    episodes: int = 3,
    max_steps: int = 100,
    planner: Planner | None = None,
    seed: int = 0,
) -> BenchmarkResult:
    """Compare MPC-through-the-model against a random policy, paired by seed."""
    # The uncertainty penalty is not optional in practice: the ensemble is
    # accurate on-distribution but optimistic off it, and MPPI will exploit
    # that unless imagined states that disagree between members are penalized.
    planner = planner or MPPIPlanner(
        PlanConfig(
            horizon=8, samples=64, iterations=2, uncertainty_penalty=20.0, seed=seed
        )
    )
    mpc_returns: list[float] = []
    random_returns: list[float] = []
    uncertainties: list[float] = []
    steps = 0
    for episode in range(episodes):
        mpc_return, mpc_steps, ep_uncertainty = _run_policy(
            env, seed + episode, max_steps, planner, model
        )
        random_return, _, _ = _run_policy(env, seed + episode, max_steps, None, None)
        mpc_returns.append(mpc_return)
        random_returns.append(random_return)
        uncertainties.extend(ep_uncertainty)
        steps += mpc_steps

    mpc_mean = sum(mpc_returns) / len(mpc_returns)
    random_mean = sum(random_returns) / len(random_returns)
    return BenchmarkResult(
        env=getattr(env, "name", type(env).__name__),
        episodes=episodes,
        steps=steps,
        mpc_return=mpc_mean,
        random_return=random_mean,
        improved=mpc_mean > random_mean,
        mean_uncertainty=(sum(uncertainties) / len(uncertainties))
        if uncertainties
        else 0.0,
        mpc_episode_returns=mpc_returns,
        random_episode_returns=random_returns,
    )
