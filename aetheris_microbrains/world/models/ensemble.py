"""Probabilistic ensemble of small MLPs - the world model.

Design
------
- Input is ``concat(obs.vector, action.vector)`` z-score normalized with
  statistics estimated on the training split; state targets are
  ``next_obs.vector``, also z-score normalized. Both statistics are persisted
  with the model and re-applied on ``predict`` and ``load``.
- Each member is a 2-hidden-layer tanh MLP with three output heads sharing the
  trunk: a state head emitting ``2 * d`` outputs (a mean and a log-variance per
  target dimension), a scalar reward head and a scalar termination logit.
  Members are trained with Adam on::

      state NLL + reward_weight * reward MSE + termination_weight * termination BCE

  each on its own bootstrap sample of the training transitions and with its
  own initialization seed.
- Predictive uncertainty combines the members: the mean predicted variance
  across members (aleatoric) plus the variance of the members' means
  (epistemic). ``predict_batch`` returns their sum per dimension.

Heads (P1)
----------
- ``reward``: scalar linear read-out of the trunk, trained with mean-squared
  error on ``Transition.reward``. Reward targets are z-scored with training
  statistics for optimization; predictions are unnormalized back to reward
  units.
- ``terminated_prob``: scalar logit read-out, trained with binary
  cross-entropy on ``float(Transition.terminated)``. The ensemble reports the
  mean of the members' sigmoid probabilities.

``Prediction.uncertainty`` still describes only the state distribution: it is
the root-mean-square predictive standard deviation across state dimensions, in
observation units, so it is directly comparable to a caller's abstain
threshold. Termination uncertainty (Bernoulli entropy or ensemble disagreement
over the logits) and reward uncertainty are deliberately *not* folded in.

Backward compatibility
----------------------
Format ``worldmodeller.ensemble/1`` checkpoints have no head arrays. They load
with a zero reward head and a termination logit of ``-inf``, so ``reward`` is
exactly ``0.0`` and ``terminated_prob`` is exactly ``0.0``
(``sigmoid(-inf) == 0``). A logit of 0 would have meant 0.5, which the P0
contract never promised; ``-inf`` is the deterministic way to say "never
terminates". Re-saving such a model writes those sentinels explicitly under the
new format.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..schemas import Action, Observation, Prediction, Transition

_LOGVAR_MIN = -8.0
_LOGVAR_MAX = 4.0
_ADAM_BETAS = (0.9, 0.999)
_ADAM_EPS = 1e-8
_GRAD_CLIP = 10.0
_INTERNAL_VAL_FRACTION = 0.1
_FORMAT = "worldmodeller.ensemble/2"
_LEGACY_FORMAT = "worldmodeller.ensemble/1"
_FORMATS = (_LEGACY_FORMAT, _FORMAT)
_STATE_PARAM_NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")
_HEAD_PARAM_NAMES = ("reward_W", "reward_b", "termination_W", "termination_b")
_PARAM_NAMES = _STATE_PARAM_NAMES + _HEAD_PARAM_NAMES
_SUBUNIT_STD = 1e-6
_PROB_EPS = 1e-12
_MISSING_TERMINATION_LOGIT = -np.inf
"""Logit used when a checkpoint has no termination head: sigmoid -> exactly 0."""


@dataclass(frozen=True)
class EnsembleConfig:
    """Hyperparameters for :class:`ProbabilisticEnsemble`."""

    members: int = 5
    hidden: int = 64
    epochs: int = 200
    batch_size: int = 64
    lr: float = 1e-3
    seed: int = 0
    reward_weight: float = 1.0
    termination_weight: float = 0.5


@dataclass
class _Member:
    """One MLP: x -> tanh -> tanh -> (state, reward, termination) heads."""

    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    W3: np.ndarray
    b3: np.ndarray
    reward_W: np.ndarray
    reward_b: np.ndarray
    termination_W: np.ndarray
    termination_b: np.ndarray

    def params(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in _PARAM_NAMES}

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        out = h2 @ self.W3 + self.b3
        return h1, h2, out


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function (``sigmoid(-inf) == 0.0``)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def _default_head_params(hidden: int) -> dict[str, np.ndarray]:
    """Head weights for legacy checkpoints: zero reward, never-terminate logit."""
    return {
        "reward_W": np.zeros(hidden),
        "reward_b": np.zeros(1),
        "termination_W": np.zeros(hidden),
        "termination_b": np.full(1, _MISSING_TERMINATION_LOGIT),
    }


class ProbabilisticEnsemble:
    """A deep ensemble of Gaussian transition heads over normalized vectors.

    ``fit`` learns ``p(next_obs, reward, terminated | obs, action)`` as a
    mixture of ``members`` diagonal Gaussians for the state plus one reward
    read-out and one termination logit per member. ``predict``/
    ``predict_batch`` report the state mixture's moment-matched mean and
    variance (aleatoric + epistemic); ``predict`` also reports the ensemble
    mean reward and the mean termination probability.
    """

    model_id = "ensemble"

    def __init__(self, config: EnsembleConfig = EnsembleConfig()) -> None:
        self._config = config
        self._members: list[_Member] = []
        self._obs_dim = 0
        self._action_dim = 0
        self._input_mean = np.zeros(0)
        self._input_std = np.ones(0)
        self._output_mean = np.zeros(0)
        self._output_std = np.ones(0)
        self._reward_mean = 0.0
        self._reward_std = 1.0
        self._version: str | None = None

    # ------------------------------------------------------------------ props

    @property
    def config(self) -> EnsembleConfig:
        return self._config

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def version(self) -> str:
        """Short deterministic hash of the weights and metadata."""
        if self._version is None:
            self._version = self._compute_version() if self._members else "unfitted"
        return self._version

    # -------------------------------------------------------------- training

    def fit(
        self, transitions: list[Transition], *, internal_validation: bool = True
    ) -> dict[str, float]:
        """Train every member; return loss metrics for the state and the heads.

        Keys: ``train_nll``/``val_nll`` for the state mixture NLL, plus
        ``train_reward_mse``/``val_reward_mse`` and
        ``train_termination_bce``/``val_termination_bce``. Validation values
        are ``nan`` when there is no internal validation split. NLLs are in
        observation space (nats per transition); reward MSE is in reward units;
        termination BCE is the cross-entropy of the ensemble probability.
        """
        if not transitions:
            raise ValueError("fit requires at least one transition")
        cfg = self._config
        if (
            cfg.members < 1
            or cfg.hidden < 1
            or cfg.epochs < 0
            or cfg.batch_size < 1
            or cfg.lr <= 0
        ):
            raise ValueError(f"invalid EnsembleConfig: {cfg}")
        if cfg.reward_weight < 0.0 or cfg.termination_weight < 0.0:
            raise ValueError(f"invalid EnsembleConfig: {cfg}")

        obs = np.asarray([t.obs.vector for t in transitions], dtype=float)
        actions = np.asarray([t.action.vector for t in transitions], dtype=float)
        next_obs = np.asarray([t.next_obs.vector for t in transitions], dtype=float)
        rewards = np.asarray([t.reward for t in transitions], dtype=float)
        terminated = np.asarray([t.terminated for t in transitions], dtype=float)
        if obs.ndim != 2 or actions.ndim != 2 or next_obs.ndim != 2:
            raise ValueError("obs, action and next_obs must be flat numeric vectors")
        if obs.shape[1] == 0 or actions.shape[1] == 0:
            raise ValueError("observation and action vectors must be non-empty")
        if not (obs.shape[0] == actions.shape[0] == next_obs.shape[0]):
            raise ValueError("transitions disagree on vector dimensions")

        self._obs_dim = obs.shape[1]
        self._action_dim = actions.shape[1]
        features = np.concatenate([obs, actions], axis=1)
        targets = next_obs

        rng = np.random.default_rng(cfg.seed)
        order = rng.permutation(len(features))
        n_val = 0
        if internal_validation and len(features) >= 2:
            n_val = max(1, int(round(_INTERNAL_VAL_FRACTION * len(features))))
            n_val = min(n_val, len(features) - 1)
        val_idx, train_idx = order[:n_val], order[n_val:]

        x_train = features[train_idx]
        y_train = targets[train_idx]

        self._input_mean = x_train.mean(axis=0)
        input_std = x_train.std(axis=0)
        self._input_std = np.where(input_std < _SUBUNIT_STD, 1.0, input_std)
        self._output_mean = y_train.mean(axis=0)
        output_std = y_train.std(axis=0)
        self._output_std = np.where(output_std < _SUBUNIT_STD, 1.0, output_std)

        reward_train = rewards[train_idx]
        known = reward_train[np.isfinite(reward_train)]
        self._reward_mean = float(known.mean()) if known.size else 0.0
        reward_std = float(known.std()) if known.size else 1.0
        self._reward_std = reward_std if reward_std >= _SUBUNIT_STD else 1.0

        x_norm = (x_train - self._input_mean) / self._input_std
        y_norm = (y_train - self._output_mean) / self._output_std
        r_norm = (reward_train - self._reward_mean) / self._reward_std
        d_train = terminated[train_idx]

        out_dim = targets.shape[1]
        self._members = []
        for index in range(cfg.members):
            member_rng = np.random.default_rng(cfg.seed + 1009 * (index + 1))
            member = self._init_member(
                member_rng, features.shape[1], cfg.hidden, out_dim
            )
            bootstrap = member_rng.integers(0, len(x_norm), size=len(x_norm))
            self._train_member(
                member,
                x_norm[bootstrap],
                y_norm[bootstrap],
                r_norm[bootstrap],
                d_train[bootstrap],
                member_rng,
            )
            self._members.append(member)

        self._version = None
        metrics = {"train_nll": self._raw_nll(x_norm, y_norm)}
        train_reward_mse, train_termination_bce = self._head_scores(
            x_norm, reward_train, d_train
        )
        metrics["train_reward_mse"] = train_reward_mse
        metrics["train_termination_bce"] = train_termination_bce
        if n_val:
            x_val = (features[val_idx] - self._input_mean) / self._input_std
            y_val = (targets[val_idx] - self._output_mean) / self._output_std
            metrics["val_nll"] = self._raw_nll(x_val, y_val)
            val_reward_mse, val_termination_bce = self._head_scores(
                x_val, rewards[val_idx], terminated[val_idx]
            )
            metrics["val_reward_mse"] = val_reward_mse
            metrics["val_termination_bce"] = val_termination_bce
        else:
            metrics["val_nll"] = float("nan")
            metrics["val_reward_mse"] = float("nan")
            metrics["val_termination_bce"] = float("nan")
        return metrics

    @staticmethod
    def _init_member(
        rng: np.random.Generator, in_dim: int, hidden: int, out_dim: int
    ) -> _Member:
        def glorot(fan_in: int, fan_out: int) -> np.ndarray:
            limit = float(np.sqrt(6.0 / (fan_in + fan_out)))
            return rng.uniform(-limit, limit, (fan_in, fan_out))

        return _Member(
            W1=glorot(in_dim, hidden),
            b1=np.zeros(hidden),
            W2=glorot(hidden, hidden),
            b2=np.zeros(hidden),
            W3=rng.normal(0.0, 0.01, (hidden, 2 * out_dim)),
            b3=np.zeros(2 * out_dim),
            reward_W=np.zeros(hidden),
            reward_b=np.zeros(1),
            termination_W=np.zeros(hidden),
            termination_b=np.zeros(1),
        )

    def _train_member(
        self,
        member: _Member,
        x: np.ndarray,
        y: np.ndarray,
        reward: np.ndarray,
        terminated: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        cfg = self._config
        params = member.params()
        first = {name: np.zeros_like(value) for name, value in params.items()}
        second = {name: np.zeros_like(value) for name, value in params.items()}
        beta1, beta2 = _ADAM_BETAS
        step = 0
        batch = min(cfg.batch_size, len(x))
        for _ in range(cfg.epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                idx = order[start : start + batch]
                grads = self._loss_grads(
                    member, x[idx], y[idx], reward[idx], terminated[idx]
                )
                norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
                if norm > _GRAD_CLIP:
                    scale = _GRAD_CLIP / norm
                    grads = {name: g * scale for name, g in grads.items()}
                step += 1
                bias1 = 1.0 - beta1**step
                bias2 = 1.0 - beta2**step
                for name, grad in grads.items():
                    first[name] = beta1 * first[name] + (1.0 - beta1) * grad
                    second[name] = beta2 * second[name] + (1.0 - beta2) * grad * grad
                    params[name] -= (
                        cfg.lr
                        * (first[name] / bias1)
                        / (np.sqrt(second[name] / bias2) + _ADAM_EPS)
                    )

    def _loss_grads(
        self,
        member: _Member,
        x: np.ndarray,
        y: np.ndarray,
        reward: np.ndarray,
        terminated: np.ndarray,
    ) -> dict[str, np.ndarray]:
        n, d = y.shape
        h1, h2, out = member.forward(x)

        # --- state head: Gaussian NLL (same loss as P0) -------------------
        mean = out[:, :d]
        raw_logvar = out[:, d:]
        logvar = np.clip(raw_logvar, _LOGVAR_MIN, _LOGVAR_MAX)
        inv_var = np.exp(-logvar)
        error = y - mean
        sq = error * error
        scale = 1.0 / (n * d)
        d_mean = -error * inv_var * scale
        d_logvar = 0.5 * (1.0 - sq * inv_var) * scale
        d_logvar = np.where(
            (raw_logvar > _LOGVAR_MIN) & (raw_logvar < _LOGVAR_MAX), d_logvar, 0.0
        )
        d_out = np.concatenate([d_mean, d_logvar], axis=1)
        g_w3 = h2.T @ d_out
        g_b3 = d_out.sum(axis=0)
        d_a2 = (d_out @ member.W3.T) * (1.0 - h2 * h2)

        # --- reward head: weighted MSE on normalized rewards ---------------
        reward_pred = h2 @ member.reward_W + member.reward_b[0]
        d_reward = (
            (2.0 / max(1, np.isfinite(reward).sum()))
            * np.where(np.isfinite(reward), reward_pred - reward, 0.0)
            * self._config.reward_weight
        )
        g_reward_w = h2.T @ d_reward
        g_reward_b = np.array([d_reward.sum()])
        d_h2 = np.outer(d_reward, member.reward_W)

        # --- termination head: weighted BCE-with-logits --------------------
        logit = h2 @ member.termination_W + member.termination_b[0]
        d_logit = (
            np.where(np.isfinite(terminated), _sigmoid(logit) - terminated, 0.0)
            / max(1, np.isfinite(terminated).sum())
            * self._config.termination_weight
        )
        g_termination_w = h2.T @ d_logit
        g_termination_b = np.array([d_logit.sum()])
        d_h2 += np.outer(d_logit, member.termination_W)

        # --- trunk (heads read h2 post-activation, so pass tanh') ----------
        d_a2 += d_h2 * (1.0 - h2 * h2)
        d_h1 = (d_a2 @ member.W2.T) * (1.0 - h1 * h1)
        g_w1 = x.T @ d_h1
        g_b1 = d_h1.sum(axis=0)
        g_w2 = h1.T @ d_a2
        g_b2 = d_a2.sum(axis=0)
        return {
            "W1": g_w1,
            "b1": g_b1,
            "W2": g_w2,
            "b2": g_b2,
            "W3": g_w3,
            "b3": g_b3,
            "reward_W": g_reward_w,
            "reward_b": g_reward_b,
            "termination_W": g_termination_w,
            "termination_b": g_termination_b,
        }

    # ------------------------------------------------------------ likelihood

    @staticmethod
    def _member_log_prob(member: _Member, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        _, _, out = member.forward(x)
        d = y.shape[1]
        mean = out[:, :d]
        logvar = np.clip(out[:, d:], _LOGVAR_MIN, _LOGVAR_MAX)
        return -0.5 * np.sum(
            np.log(2.0 * np.pi) + logvar + (y - mean) ** 2 * np.exp(-logvar), axis=1
        )

    def _mixture_log_prob(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        stacked = np.stack(
            [self._member_log_prob(member, x, y) for member in self._members]
        )
        top = stacked.max(axis=0)
        return top + np.log(np.mean(np.exp(stacked - top), axis=0))

    def _raw_nll(self, x: np.ndarray, y: np.ndarray) -> float:
        """Mixture NLL in observation space (undoes the target normalization)."""
        log_prob = self._mixture_log_prob(x, y)
        return float(-np.mean(log_prob) + np.sum(np.log(self._output_std)))

    def nll(self, transitions: list[Transition]) -> float:
        """Mean one-step negative log-likelihood of ``next_obs`` (mixture NLL)."""
        self._require_fitted()
        if not transitions:
            raise ValueError("nll requires at least one transition")
        x, y = self._encode(transitions)
        return self._raw_nll(x, y)

    def _encode(self, transitions: list[Transition]) -> tuple[np.ndarray, np.ndarray]:
        obs = np.asarray([t.obs.vector for t in transitions], dtype=float)
        actions = np.asarray([t.action.vector for t in transitions], dtype=float)
        next_obs = np.asarray([t.next_obs.vector for t in transitions], dtype=float)
        if obs.shape[1] != self._obs_dim or actions.shape[1] != self._action_dim:
            raise ValueError(
                f"expected obs width {self._obs_dim} and action width {self._action_dim}, "
                f"got {obs.shape[1]} and {actions.shape[1]}"
            )
        x = (
            np.concatenate([obs, actions], axis=1) - self._input_mean
        ) / self._input_std
        y = (next_obs - self._output_mean) / self._output_std
        return x, y

    # ------------------------------------------------------------ inference

    def predict_batch(
        self, obs: np.ndarray, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict state means and variances for a batch, in observation units.

        Returns ``(mean, variance)``, each of shape ``(n, obs_dim)``. Variance
        is the mixture's moment-matched variance: mean member variance
        (aleatoric) plus variance of member means (epistemic). Reward and
        termination are intentionally not part of this tuple; see
        :meth:`predict`.
        """
        self._require_fitted()
        obs = np.asarray(obs, dtype=float)
        actions = np.asarray(actions, dtype=float)
        if obs.ndim == 1:
            obs = obs[None, :]
        if actions.ndim == 1:
            actions = actions[None, :]
        if obs.ndim != 2 or actions.ndim != 2:
            raise ValueError("obs and actions must be 1-D or 2-D arrays")
        if obs.shape[0] != actions.shape[0]:
            raise ValueError("obs and actions must have the same number of rows")
        if obs.shape[1] != self._obs_dim:
            raise ValueError(
                f"expected obs of width {self._obs_dim}, got {obs.shape[1]}"
            )
        if actions.shape[1] != self._action_dim:
            raise ValueError(
                f"expected actions of width {self._action_dim}, got {actions.shape[1]}"
            )

        x = self._normalize_inputs(obs, actions)
        d = self._output_mean.shape[0]
        means = []
        variances = []
        for member in self._members:
            _, _, out = member.forward(x)
            means.append(out[:, :d])
            variances.append(np.exp(np.clip(out[:, d:], _LOGVAR_MIN, _LOGVAR_MAX)))
        mean_stack = np.stack(means)  # (members, n, d)
        var_stack = np.stack(variances)
        mean_norm = mean_stack.mean(axis=0)
        var_norm = var_stack.mean(axis=0) + mean_stack.var(axis=0)
        mean = mean_norm * self._output_std + self._output_mean
        variance = var_norm * (self._output_std**2)
        return mean, variance

    def _normalize_inputs(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        return (
            np.concatenate([obs, actions], axis=1) - self._input_mean
        ) / self._input_std

    def _head_predictions(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ensemble reward mean (reward units) and mean termination probability."""
        rewards = []
        probabilities = []
        for member in self._members:
            _, h2, _ = member.forward(x)
            rewards.append(h2 @ member.reward_W + member.reward_b[0])
            probabilities.append(
                _sigmoid(h2 @ member.termination_W + member.termination_b[0])
            )
        reward = np.mean(rewards, axis=0) * self._reward_std + self._reward_mean
        return reward, np.mean(probabilities, axis=0)

    def _head_scores(
        self, x: np.ndarray, rewards: np.ndarray, terminated: np.ndarray
    ) -> tuple[float, float]:
        reward_pred, terminated_prob = self._head_predictions(x)
        reward_mse = (
            float(np.nanmean((reward_pred - rewards) ** 2))
            if np.isfinite(rewards).any()
            else float("nan")
        )
        mask = np.isfinite(terminated)
        if not mask.any():
            return reward_mse, float("nan")
        terminated, terminated_prob = terminated[mask], terminated_prob[mask]
        probs = np.clip(terminated_prob, _PROB_EPS, 1.0 - _PROB_EPS)
        termination_bce = float(
            -np.mean(
                terminated * np.log(probs) + (1.0 - terminated) * np.log(1.0 - probs)
            )
        )
        return reward_mse, termination_bce

    def predict_step_batch(
        self, obs: np.ndarray, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized one-step prediction returning ``(mean, reward, terminated_prob, uncertainty)``."""
        self._require_fitted()
        obs = np.asarray(obs, dtype=float)
        actions = np.asarray(actions, dtype=float)
        if obs.ndim == 1:
            obs = obs[None, :]
        if actions.ndim == 1:
            actions = actions[None, :]
        if obs.ndim != 2 or actions.ndim != 2:
            raise ValueError("obs and actions must be 1-D or 2-D arrays")
        if obs.shape[0] != actions.shape[0]:
            raise ValueError("obs and actions must have the same number of rows")
        if obs.shape[1] != self._obs_dim:
            raise ValueError(
                f"expected obs of width {self._obs_dim}, got {obs.shape[1]}"
            )
        if actions.shape[1] != self._action_dim:
            raise ValueError(
                f"expected actions of width {self._action_dim}, got {actions.shape[1]}"
            )

        x = self._normalize_inputs(obs, actions)
        d = self._output_mean.shape[0]
        means = []
        variances = []
        rewards = []
        probabilities = []
        for member in self._members:
            _, h2, out = member.forward(x)
            means.append(out[:, :d])
            variances.append(np.exp(np.clip(out[:, d:], _LOGVAR_MIN, _LOGVAR_MAX)))
            rewards.append(h2 @ member.reward_W + member.reward_b[0])
            probabilities.append(
                _sigmoid(h2 @ member.termination_W + member.termination_b[0])
            )

        mean_stack = np.stack(means)
        var_stack = np.stack(variances)
        mean_norm = mean_stack.mean(axis=0)
        var_norm = var_stack.mean(axis=0) + mean_stack.var(axis=0)
        next_state = mean_norm * self._output_std + self._output_mean
        variance = var_norm * (self._output_std**2)
        uncertainty = np.sqrt(np.mean(variance, axis=1))
        reward = np.mean(rewards, axis=0) * self._reward_std + self._reward_mean
        terminated_prob = np.mean(probabilities, axis=0)
        return next_state, reward, terminated_prob, uncertainty

    def predict(self, obs: Observation, action: Action) -> Prediction:
        obs_arr = np.asarray(obs.vector, dtype=float)[None, :]
        action_arr = np.asarray(action.vector, dtype=float)[None, :]
        mean, variance = self.predict_batch(obs_arr, action_arr)
        x = self._normalize_inputs(obs_arr, action_arr)
        reward, terminated_prob = self._head_predictions(x)
        return Prediction(
            next_state=mean[0].tolist(),
            reward=float(reward[0]),
            terminated_prob=float(terminated_prob[0]),
            uncertainty=float(np.sqrt(np.mean(variance[0]))),
            model_id=self.model_id,
            version=self.version,
        )

    def rollout(self, obs: Observation, actions: list[Action]) -> list[Prediction]:
        """Autoregressive imagination: each prediction feeds the next step."""
        predictions: list[Prediction] = []
        current = obs
        for action in actions:
            prediction = self.predict(current, action)
            predictions.append(prediction)
            current = Observation(vector=list(prediction.next_state))
        return predictions

    # ------------------------------------------------------------ persistence

    def _meta(self) -> dict[str, Any]:
        return {
            "format": _FORMAT,
            "model_id": self.model_id,
            "config": asdict(self._config),
            "obs_dim": self._obs_dim,
            "action_dim": self._action_dim,
            "input_mean": self._input_mean.tolist(),
            "input_std": self._input_std.tolist(),
            "output_mean": self._output_mean.tolist(),
            "output_std": self._output_std.tolist(),
            "reward_mean": self._reward_mean,
            "reward_std": self._reward_std,
        }

    def _compute_version(self) -> str:
        digest = hashlib.sha256()
        for index, member in enumerate(self._members):
            for name, value in sorted(member.params().items()):
                array = np.ascontiguousarray(value)
                digest.update(f"m{index}.{name}".encode())
                digest.update(str(array.dtype).encode())
                digest.update(array.tobytes())
        canonical = json.dumps(self._meta(), sort_keys=True, separators=(",", ":"))
        digest.update(canonical.encode())
        return digest.hexdigest()[:12]

    def save(self, path: Path) -> None:
        """Write ``weights.npz`` + ``meta.json`` under ``path``."""
        self._require_fitted()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        for index, member in enumerate(self._members):
            for name, value in member.params().items():
                arrays[f"m{index}_{name}"] = value
        np.savez(path / "weights.npz", **arrays)
        meta = self._meta()
        meta["version"] = self.version
        (path / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> "ProbabilisticEnsemble":
        """Restore a model saved by :meth:`save` (configuration included).

        Format ``/1`` checkpoints (no head arrays) load with zero reward and a
        termination logit of ``-inf``, i.e. reward ``0.0`` and termination
        probability exactly ``0.0``.
        """
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        if meta.get("format") not in _FORMATS:
            raise ValueError(f"unsupported ensemble format: {meta.get('format')!r}")
        model = cls(EnsembleConfig(**meta["config"]))
        model._obs_dim = int(meta["obs_dim"])
        model._action_dim = int(meta["action_dim"])
        model._input_mean = np.asarray(meta["input_mean"], dtype=float)
        model._input_std = np.asarray(meta["input_std"], dtype=float)
        model._output_mean = np.asarray(meta["output_mean"], dtype=float)
        model._output_std = np.asarray(meta["output_std"], dtype=float)
        model._reward_mean = float(meta.get("reward_mean", 0.0))
        model._reward_std = float(meta.get("reward_std", 1.0))
        members: list[_Member] = []
        with np.load(path / "weights.npz") as data:
            available = set(data.files)
            for index in range(model._config.members):
                try:
                    params = {
                        name: np.array(data[f"m{index}_{name}"])
                        for name in _STATE_PARAM_NAMES
                    }
                except KeyError as exc:
                    raise ValueError(
                        f"corrupt ensemble weights: missing {exc}"
                    ) from exc
                heads = {
                    name: np.array(data[f"m{index}_{name}"])
                    for name in _HEAD_PARAM_NAMES
                    if f"m{index}_{name}" in available
                }
                if not heads:
                    heads = _default_head_params(model._config.hidden)
                elif len(heads) != len(_HEAD_PARAM_NAMES):
                    missing = [name for name in _HEAD_PARAM_NAMES if name not in heads]
                    raise ValueError(
                        f"corrupt ensemble weights: incomplete head arrays {missing}"
                    )
                members.append(_Member(**params, **heads))
        model._members = members
        model._version = None  # recomputed from arrays + meta, deterministically
        return model

    # ---------------------------------------------------------------- helpers

    def _require_fitted(self) -> None:
        if not self._members:
            raise RuntimeError(
                "ProbabilisticEnsemble is not fitted; call fit() or load() first"
            )
