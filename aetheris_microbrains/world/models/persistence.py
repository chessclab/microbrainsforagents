"""The do-nothing baseline: next state equals current state.

Any learned model that cannot beat this is not a world model. It is also the
floor for the P0 exit criterion.
"""

from __future__ import annotations

from pathlib import Path

from ..schemas import Action, Observation, Prediction


class PersistenceBaseline:
    model_id = "persistence"
    version = "0"

    def predict(self, obs: Observation, action: Action) -> Prediction:
        return Prediction(
            next_state=list(obs.vector),
            reward=0.0,
            terminated_prob=0.0,
            uncertainty=0.0,
            model_id=self.model_id,
            version=self.version,
        )

    def rollout(self, obs: Observation, actions: list[Action]) -> list[Prediction]:
        return [self.predict(obs, action) for action in actions]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.txt").write_text("persistence-v0\n", encoding="utf-8")
