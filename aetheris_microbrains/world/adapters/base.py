"""The adapter contract every environment must satisfy."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..schemas import Action, Observation, Transition


@runtime_checkable
class EnvironmentAdapter(Protocol):
    """A steppable environment.

    Implementations must be deterministic given the same seed and action
    sequence, so recorded episodes can be replayed and compared.
    """

    name: str

    def reset(self, seed: int | None = None) -> Observation:
        """Start a new episode and return the first observation."""
        ...

    def step(self, action: Action) -> Transition:
        """Apply an action and return the transition that resulted."""
        ...

    def action_dim(self) -> int: ...

    def observation_dim(self) -> int: ...

    def sample_action(self) -> Action: ...
