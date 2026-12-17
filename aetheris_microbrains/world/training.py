"""Dataset splitting and fitting for the P0 probabilistic ensemble.

Episodes are split as whole units (never individual transitions), so a
validation episode cannot leak its neighbours' transitions into training.
"""

from __future__ import annotations

import numpy as np

from .models.ensemble import EnsembleConfig, ProbabilisticEnsemble
from .schemas import Episode, Transition


def split_episodes(
    episodes: list[Episode], val_fraction: float = 0.2, seed: int = 0
) -> tuple[list[Episode], list[Episode]]:
    """Deterministically split episodes into ``(train, val)``.

    At least one episode stays in each split when ``val_fraction > 0`` and
    there are two or more episodes; a single episode always goes to training.
    Splits preserve the input order.
    """
    if not 0.0 <= val_fraction <= 1.0:
        raise ValueError(f"val_fraction must be in [0, 1], got {val_fraction}")
    if not episodes:
        return [], []
    if val_fraction <= 0.0 or len(episodes) < 2:
        return list(episodes), []

    order = np.random.default_rng(seed).permutation(len(episodes))
    n_val = int(round(len(episodes) * val_fraction))
    n_val = max(1, min(n_val, len(episodes) - 1))
    val_indices = set(order[:n_val].tolist())
    train = [
        episode for index, episode in enumerate(episodes) if index not in val_indices
    ]
    val = [episode for index, episode in enumerate(episodes) if index in val_indices]
    return train, val


def transitions_of(episodes: list[Episode]) -> list[Transition]:
    """Flatten episodes into their transitions, preserving order."""
    return [transition for episode in episodes for transition in episode.transitions]


def train_ensemble(
    episodes: list[Episode],
    config: EnsembleConfig = EnsembleConfig(),
    val_fraction: float = 0.2,
) -> tuple[ProbabilisticEnsemble, dict[str, float]]:
    """Split episodes, fit the ensemble on the training split, score validation.

    ``val_nll`` in the returned metrics is the mixture NLL on the held-out
    episodes when there are any; otherwise it falls back to the model's own
    internal split of the training transitions.
    """
    train_episodes, val_episodes = split_episodes(
        episodes, val_fraction=val_fraction, seed=config.seed
    )
    train_transitions = transitions_of(train_episodes)
    if not train_transitions:
        raise ValueError("no training transitions: episodes are empty")

    model = ProbabilisticEnsemble(config)
    metrics = model.fit(train_transitions)

    val_transitions = transitions_of(val_episodes)
    if val_transitions:
        metrics["val_nll"] = model.nll(val_transitions)
    metrics["n_train_transitions"] = float(len(train_transitions))
    metrics["n_val_transitions"] = float(len(val_transitions))
    return model, metrics
