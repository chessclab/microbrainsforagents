from __future__ import annotations

import numpy as np
import pytest

from aetheris_microbrains.world.adapters import ToyLinearEnv, collect_episodes
from aetheris_microbrains.world.evaluation import (
    EvalReport,
    brier,
    ece,
    evaluate,
    gaussian_nll,
    one_step_nll,
    passes_p0,
    rollout_rmse,
)
from aetheris_microbrains.world.models import PersistenceBaseline
from aetheris_microbrains.world.schemas import (
    Action,
    Episode,
    Observation,
    Prediction,
    Transition,
)


class FakeModel:
    """Always returns the same next state, uncertainty and termination prob."""

    model_id = "fake"
    version = "0"

    def __init__(
        self,
        next_state: list[float],
        uncertainty: float = 0.5,
        terminated_prob: float = 0.0,
    ) -> None:
        self._next_state = list(next_state)
        self._uncertainty = uncertainty
        self._terminated_prob = terminated_prob

    def predict(self, obs: Observation, action: Action) -> Prediction:
        return Prediction(
            next_state=list(self._next_state),
            reward=0.0,
            terminated_prob=self._terminated_prob,
            uncertainty=self._uncertainty,
            model_id=self.model_id,
            version=self.version,
        )

    def rollout(self, obs: Observation, actions: list[Action]) -> list[Prediction]:
        return [self.predict(obs, action) for action in actions]

    def save(self, path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.txt").write_text("fake\n", encoding="utf-8")


class OffsetModel(FakeModel):
    """Predicts ``obs + delta`` - makes closed-loop feedback observable."""

    model_id = "offset"

    def __init__(self, delta: float, uncertainty: float = 0.5) -> None:
        super().__init__(next_state=[], uncertainty=uncertainty)
        self._delta = delta

    def predict(self, obs: Observation, action: Action) -> Prediction:
        return Prediction(
            next_state=[value + self._delta for value in obs.vector],
            reward=0.0,
            terminated_prob=0.0,
            uncertainty=self._uncertainty,
            model_id=self.model_id,
            version=self.version,
        )


def make_transition(
    obs: list[float],
    next_obs: list[float],
    terminated: bool = False,
    action: list[float] | None = None,
) -> Transition:
    return Transition(
        obs=Observation(vector=list(obs)),
        action=Action(vector=list(action) if action is not None else [0.0]),
        reward=0.0,
        next_obs=Observation(vector=list(next_obs)),
        terminated=terminated,
    )


def make_episode(transitions: list[Transition]) -> Episode:
    return Episode(episode_id="ep", env="toy-linear", seed=0, transitions=transitions)


# ------------------------------------------------------------------ gaussian_nll


def test_gaussian_nll_matches_closed_form() -> None:
    value = gaussian_nll(
        np.array([0.0, 1.0]), np.array([1.0, 2.0]), np.array([0.0, 3.0])
    )
    # dim 0: 0.5*ln(2*pi); dim 1: 0.5*ln(8*pi) + 4/8
    assert value == pytest.approx(1.5155121234846453)


def test_gaussian_nll_floors_zero_std() -> None:
    floored = gaussian_nll(np.array([0.0]), np.array([0.0]), np.array([1.0]))
    explicit = gaussian_nll(np.array([0.0]), np.array([1e-6]), np.array([1.0]))
    assert floored == pytest.approx(explicit)
    assert np.isfinite(floored)


def test_gaussian_nll_empty_is_zero() -> None:
    assert gaussian_nll(np.array([]), np.array([]), np.array([])) == 0.0


# ---------------------------------------------------------------- one_step_nll


def test_one_step_nll_empty_transitions() -> None:
    assert one_step_nll(FakeModel([0.0]), []) == 0.0


def test_one_step_nll_averages_per_transition() -> None:
    model = FakeModel([2.0], uncertainty=0.5)
    transitions = [make_transition([0.0], [1.0]), make_transition([0.0], [2.5])]
    expected = (gaussian_nll([2.0], 0.5, [1.0]) + gaussian_nll([2.0], 0.5, [2.5])) / 2
    assert one_step_nll(model, transitions) == pytest.approx(expected)
    assert one_step_nll(model, transitions) == pytest.approx(1.4757913526447274)


# ----------------------------------------------------------------- rollout_rmse


def test_rollout_rmse_feeds_predictions_back() -> None:
    # True observations advance by 1, the model advances by 2.
    model = OffsetModel(delta=2.0)
    episode = make_episode(
        [
            make_transition([0.0], [1.0]),
            make_transition([1.0], [2.0]),
        ]
    )
    # Step 0: |2-1| = 1. Step 1 (closed loop, obs fed back = 2): |4-2| = 2.
    # Mean = 1.5. Replaying the true observations instead would give 1.0.
    assert rollout_rmse(model, episode) == pytest.approx(1.5)


def test_rollout_rmse_clamps_horizon() -> None:
    model = FakeModel([0.0])
    transitions = [make_transition([0.0], [0.0]) for _ in range(2)]
    transitions += [make_transition([0.0], [10.0]) for _ in range(3)]
    episode = make_episode(transitions)

    assert rollout_rmse(model, episode, horizon=2) == pytest.approx(0.0)
    assert rollout_rmse(model, episode, horizon=10) == pytest.approx(6.0)
    assert rollout_rmse(model, episode, horizon=0) == 0.0
    assert rollout_rmse(model, episode, horizon=-3) == 0.0


def test_rollout_rmse_empty_episode() -> None:
    assert rollout_rmse(FakeModel([0.0]), make_episode([])) == 0.0


# -------------------------------------------------------------------------- ece


def test_ece_perfectly_calibrated_is_zero() -> None:
    assert ece([0.2] * 5, [True, False, False, False, False]) == pytest.approx(0.0)
    assert ece([0.0, 1.0], [False, True]) == pytest.approx(0.0)


def test_ece_all_wrong_is_high() -> None:
    assert ece([0.9] * 10, [False] * 10) == pytest.approx(0.9)


def test_ece_respects_bins() -> None:
    probs = [0.1, 0.3]
    outcomes = [True, False]
    assert ece(probs, outcomes, bins=2) == pytest.approx(0.3)
    assert ece(probs, outcomes, bins=10) == pytest.approx(0.6)


def test_ece_empty_and_invalid_inputs() -> None:
    assert ece([], []) == 0.0
    with pytest.raises(ValueError):
        ece([], [], bins=0)
    with pytest.raises(ValueError):
        ece([0.5], [True, False])


# ------------------------------------------------------------------------ brier


def test_brier_perfect_and_worst() -> None:
    assert brier([1.0, 0.0], [True, False]) == pytest.approx(0.0)
    assert brier([0.0, 1.0], [True, False]) == pytest.approx(1.0)
    assert brier([0.5], [True]) == pytest.approx(0.25)


def test_brier_empty_and_shape_mismatch() -> None:
    assert brier([], []) == 0.0
    with pytest.raises(ValueError):
        brier([0.5, 0.5], [True])


# --------------------------------------------------------------------- evaluate


def test_evaluate_persistence_on_toy_episodes() -> None:
    env = ToyLinearEnv(seed=0)
    episodes = collect_episodes(env, n_episodes=2, steps=10, seed=0)
    report = evaluate(PersistenceBaseline(), episodes)

    assert isinstance(report, EvalReport)
    assert np.isfinite(report.nll) and report.nll > 0
    assert report.rmse_h10 > 0
    # Persistence always says "not terminated" and the toy env never terminates.
    assert report.ece == pytest.approx(0.0)
    assert report.brier == pytest.approx(0.0)
    assert report.baseline_nll is None
    assert report.baseline_rmse is None
    assert report.beats_baseline is None
    assert passes_p0(report) is False


def test_evaluate_beats_persistence_baseline() -> None:
    transitions = [make_transition([0.0, 0.0], [1.0, 1.0]) for _ in range(2)]
    episodes = [make_episode(transitions)]
    good = FakeModel([1.0, 1.0], uncertainty=0.5)

    report = evaluate(good, episodes, baseline=PersistenceBaseline())

    assert report.beats_baseline is True
    assert report.baseline_nll is not None and report.baseline_nll > report.nll
    assert report.baseline_rmse == pytest.approx(1.0)
    assert report.rmse_h10 == pytest.approx(0.0)
    assert passes_p0(report) is True


def test_evaluate_does_not_beat_baseline_on_rollout() -> None:
    transitions = [make_transition([0.0, 0.0], [1.0, 1.0]) for _ in range(2)]
    episodes = [make_episode(transitions)]
    bad = FakeModel([-1.0, -1.0], uncertainty=0.5)

    report = evaluate(bad, episodes, baseline=PersistenceBaseline())

    assert report.rmse_h10 == pytest.approx(2.0)
    assert report.baseline_rmse == pytest.approx(1.0)
    assert report.beats_baseline is False
    assert passes_p0(report) is False


def test_evaluate_empty_inputs() -> None:
    report = evaluate(FakeModel([0.0]), [])
    assert report == EvalReport(nll=0.0, rmse_h10=0.0, ece=0.0, brier=0.0)
    assert report.baseline_nll is None
    assert report.beats_baseline is None

    with_baseline = evaluate(FakeModel([0.0]), [], baseline=PersistenceBaseline())
    assert with_baseline.baseline_nll == 0.0
    assert with_baseline.baseline_rmse == 0.0
    assert with_baseline.beats_baseline is False


# -------------------------------------------------------------------- passes_p0


def make_report(beats: bool | None, ece_value: float) -> EvalReport:
    return EvalReport(
        nll=0.0,
        rmse_h10=0.0,
        ece=ece_value,
        brier=0.0,
        baseline_nll=0.0 if beats is not None else None,
        baseline_rmse=0.0 if beats is not None else None,
        beats_baseline=beats,
    )


def test_passes_p0_requires_baseline_and_calibration() -> None:
    assert passes_p0(make_report(None, 0.0)) is False
    assert passes_p0(make_report(False, 0.0)) is False
    assert passes_p0(make_report(True, 0.05)) is True
    assert passes_p0(make_report(True, 0.2)) is False
    assert passes_p0(make_report(True, 0.2), max_ece=0.3) is True
