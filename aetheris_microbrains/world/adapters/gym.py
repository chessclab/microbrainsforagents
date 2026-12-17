"""EnvironmentAdapter over a gymnasium environment (MuJoCo Box spaces).

``gymnasium`` is imported lazily: only this adapter needs it (plus a MuJoCo
backend for MuJoCo environments), so the rest of the package keeps working
without it.
"""

from __future__ import annotations

import math
import uuid
from typing import Any

import numpy as np

from ..schemas import Action, Episode, Observation, Transition

_MAX_INFO_DEPTH = 2


def _json_safe_value(value: Any, depth: int = 0) -> tuple[bool, Any]:
    """Return ``(keep, converted)`` for one ``info`` value.

    Scalars that JSON can represent are kept, numpy scalars are converted to
    Python scalars, and small lists/tuples/dicts are kept when everything
    inside them is safe. Arrays, arbitrary objects and non-finite floats are
    dropped.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return True, value
    if isinstance(value, float):
        return (True, value) if math.isfinite(value) else (False, None)
    if depth >= _MAX_INFO_DEPTH:
        return False, None
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for item in value:
            keep, converted = _json_safe_value(item, depth + 1)
            if not keep:
                return False, None
            items.append(converted)
        return True, items
    if isinstance(value, dict):
        mapping: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                return False, None
            keep, converted = _json_safe_value(item, depth + 1)
            if not keep:
                return False, None
            mapping[key] = converted
        return True, mapping
    return False, None


def _json_safe_info(info: dict[str, Any]) -> dict[str, Any]:
    """Filter an environment ``info`` dict down to small JSON-safe entries."""
    safe: dict[str, Any] = {}
    for key, value in info.items():
        keep, converted = _json_safe_value(value)
        if keep:
            safe[key] = converted
    return safe


class GymAdapter:
    """EnvironmentAdapter over a gymnasium environment (MuJoCo Box spaces).

    Only environments with a ``Box`` action space are supported. ``seed`` is
    the default seed used by :meth:`reset` when no explicit seed is given; each
    implicit reset advances it by one so consecutive episodes differ but a run
    is reproducible. ``max_episode_steps=None`` keeps the environment's
    registered time limit.
    """

    name: str

    def __init__(
        self,
        env_id: str = "InvertedPendulum-v5",
        seed: int | None = None,
        max_episode_steps: int | None = 200,
    ) -> None:
        try:
            import gymnasium as gym
        except ImportError as exc:  # pragma: no cover - depends on install
            raise ImportError(
                "GymAdapter requires gymnasium (and a MuJoCo backend for MuJoCo "
                'environments): pip install "gymnasium[mujoco]"'
            ) from exc

        self.name = f"gym:{env_id}"
        self._seed = seed
        self._max_episode_steps = max_episode_steps
        # No rendering: render_mode stays at its default of None.
        self._env: Any = gym.make(env_id, max_episode_steps=max_episode_steps)

        action_space = self._env.action_space
        if not isinstance(action_space, gym.spaces.Box):
            self._env.close()
            self._env = None
            raise ValueError(
                f"{self.name} has a {type(action_space).__name__} action space; "
                "GymAdapter supports Box (continuous) action spaces only. "
                "Wrap the environment to expose a Box action space."
            )
        self._low = np.asarray(action_space.low, dtype=float)
        self._high = np.asarray(action_space.high, dtype=float)

        observation_space = self._env.observation_space
        if isinstance(observation_space, gym.spaces.Box):
            self._observation_dim: int | None = int(np.prod(observation_space.shape))
        else:
            self._observation_dim = None

        self._last_obs: Observation | None = None

    def _require_env(self) -> Any:
        if self._env is None:
            raise RuntimeError(f"{self.name}: environment is closed")
        return self._env

    def _to_observation(self, obs: Any) -> Observation:
        try:
            vector = np.asarray(obs, dtype=float).ravel()
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{self.name}: cannot flatten observation of type "
                f"{type(obs).__name__} to a float vector; only Box-like "
                "observation spaces are supported"
            ) from exc
        return Observation(vector=vector.tolist())

    def reset(self, seed: int | None = None) -> Observation:
        env = self._require_env()
        effective = seed if seed is not None else self._seed
        if effective is not None:
            if seed is None:
                self._seed = effective + 1
            obs, _info = env.reset(seed=effective)
            # gymnasium only seeds the env RNG; seed the action space too so
            # sample_action() is reproducible for a given episode seed.
            env.action_space.seed(effective)
        else:
            obs, _info = env.reset()
        observation = self._to_observation(obs)
        self._last_obs = observation
        return observation

    def step(self, action: Action) -> Transition:
        env = self._require_env()
        if self._last_obs is None:
            raise RuntimeError(f"{self.name}: reset() must be called before step()")

        vector = np.asarray(action.vector, dtype=float).ravel()
        if vector.size != self._low.size:
            raise ValueError(
                f"{self.name}: expected {self._low.size} action values, got {vector.size}"
            )
        clipped = np.clip(vector.reshape(self._low.shape), self._low, self._high)

        obs, reward, terminated, truncated, info = env.step(clipped)
        previous = self._last_obs
        next_observation = self._to_observation(obs)
        self._last_obs = next_observation
        return Transition(
            obs=previous,
            action=Action(vector=np.asarray(clipped).ravel().tolist()),
            reward=float(reward),
            next_obs=next_observation,
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=_json_safe_info(info),
        )

    def action_dim(self) -> int:
        return int(self._low.size)

    def observation_dim(self) -> int:
        if self._observation_dim is None:
            raise ValueError(
                f"{self.name}: only Box observation spaces are supported by observation_dim()"
            )
        return self._observation_dim

    def sample_action(self) -> Action:
        env = self._require_env()
        sample = np.asarray(env.action_space.sample(), dtype=float).ravel()
        return Action(vector=sample.tolist())

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None


def collect_gym_episodes(
    env: GymAdapter,
    n_episodes: int,
    max_steps: int = 200,
    seed: int = 0,
) -> list[Episode]:
    """Roll the environment with random actions and record full episodes."""
    episodes: list[Episode] = []
    for index in range(n_episodes):
        episode_seed = seed + index
        env.reset(seed=episode_seed)
        transitions: list[Transition] = []
        for _ in range(max_steps):
            transition = env.step(env.sample_action())
            transitions.append(transition)
            if transition.terminated or transition.truncated:
                break
        episodes.append(
            Episode(
                episode_id=uuid.uuid4().hex,
                env=env.name,
                seed=episode_seed,
                transitions=transitions,
            )
        )
    return episodes
