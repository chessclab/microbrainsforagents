"""The world-model contract: predict, imagine, persist."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from ..schemas import Action, Observation, Prediction


@runtime_checkable
class WorldModel(Protocol):
    """A predictive model of one environment's dynamics.

    ``predict`` must always return an uncertainty; callers refuse to plan on a
    prediction whose uncertainty exceeds their own threshold.
    """

    model_id: str
    version: str

    def predict(self, obs: Observation, action: Action) -> Prediction: ...

    def rollout(self, obs: Observation, actions: list[Action]) -> list[Prediction]: ...

    def save(self, path: Path) -> None: ...
