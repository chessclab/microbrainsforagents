"""Shared data contract: the event vocabulary of a world-modelling episode."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Observation(BaseModel):
    """What the agent sees: a flat numeric vector plus optional metadata."""

    vector: list[float]
    meta: dict[str, Any] = Field(default_factory=dict)


class Action(BaseModel):
    """What the agent does: a flat numeric vector."""

    vector: list[float]


class Transition(BaseModel):
    """One recorded step: (obs, action) -> (reward, next_obs, terminated)."""

    obs: Observation
    action: Action
    reward: float | None = None
    next_obs: Observation
    terminated: bool | None = None
    truncated: bool | None = None
    info: dict[str, Any] = Field(default_factory=dict)


class Prediction(BaseModel):
    """A model's guess about the step, with its own uncertainty."""

    next_state: list[float]
    reward: float
    terminated_prob: float
    uncertainty: float
    model_id: str
    version: str


class Episode(BaseModel):
    """A contiguous run of transitions from one environment instance."""

    episode_id: str
    env: str
    seed: int
    transitions: list[Transition] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.transitions)
