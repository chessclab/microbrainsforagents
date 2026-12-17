"""A small controllable linear environment - the unit-test world.

x_{t+1} = A x_t + B a_t + noise, with a stable A so episodes do not explode.
It exists to give training and evaluation a known ground truth: a model that
cannot beat persistence here is not ready for MuJoCo or a real robot.
"""

from __future__ import annotations

import uuid

import numpy as np

from ..schemas import Action, Episode, Observation, Transition


class ToyLinearEnv:
    name = "toy-linear"

    def __init__(
        self,
        obs_dim: int = 4,
        action_dim: int = 2,
        noise: float = 0.01,
        seed: int = 0,
    ) -> None:
        self._obs_dim = obs_dim
        self._action_dim = action_dim
        self._noise = noise
        self._rng = np.random.default_rng(seed)
        generator = np.random.default_rng(1234)
        # Stable dynamics: eigenvalues of A inside the unit circle.
        self._A = generator.normal(0.0, 0.2, (obs_dim, obs_dim))
        self._A = 0.8 * self._A / max(np.max(np.abs(np.linalg.eigvals(self._A))), 1e-6)
        self._B = generator.normal(0.0, 0.5, (obs_dim, action_dim))
        self._state = np.zeros(obs_dim)

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = self._rng.normal(0.0, 0.1, self._obs_dim)
        return Observation(vector=self._state.tolist())

    def step(self, action: Action) -> Transition:
        a = np.asarray(action.vector, dtype=float)
        if a.shape != (self._action_dim,):
            raise ValueError(
                f"expected action of shape ({self._action_dim},), got {a.shape}"
            )
        prev = self._state
        self._state = (
            self._A @ prev
            + self._B @ a
            + self._rng.normal(0.0, self._noise, self._obs_dim)
        )
        return Transition(
            obs=Observation(vector=prev.tolist()),
            action=action,
            reward=float(-np.sum(prev**2) * 0.1),
            next_obs=Observation(vector=self._state.tolist()),
            terminated=False,
        )

    def action_dim(self) -> int:
        return self._action_dim

    def observation_dim(self) -> int:
        return self._obs_dim

    def sample_action(self) -> Action:
        return Action(vector=self._rng.uniform(-1.0, 1.0, self._action_dim).tolist())


def collect_episodes(
    env: ToyLinearEnv,
    n_episodes: int,
    steps: int = 50,
    seed: int = 0,
) -> list[Episode]:
    """Roll the environment with random actions and record full episodes."""
    episodes: list[Episode] = []
    for index in range(n_episodes):
        env.reset(seed=seed + index)
        transitions: list[Transition] = []
        for _ in range(steps):
            transitions.append(env.step(env.sample_action()))
        episodes.append(
            Episode(
                episode_id=uuid.uuid4().hex,
                env=env.name,
                seed=seed + index,
                transitions=transitions,
            )
        )
    return episodes
