"""Matched rolling-origin forecasts. Actions are known inputs, never inferred."""

from time import perf_counter

import numpy as np

from ..core.predictive_ril import LinearLatentModel
from .stats import paired_bootstrap_ci
from .evaluation import evaluate, ece
from .models.persistence import PersistenceBaseline
from .evidence import encode


def arrays(records):
    ts = [t for r in records for t in r.episode.transitions]
    return (
        np.array([t.obs.vector for t in ts]),
        np.array([t.action.vector for t in ts]),
        np.array([t.next_obs.vector for t in ts]),
    )


def conditioned_linear(training, ridge=1.0):
    """Fit standardized state increments with an unpenalized intercept on train only."""
    x, u, y = arrays(training)
    features = np.hstack((x, u))
    delta = y - x
    if (
        not np.isfinite(ridge)
        or ridge <= 0
        or not np.isfinite(features).all()
        or not np.isfinite(delta).all()
    ):
        raise ValueError("invalid calibration inputs")
    center, offset = features.mean(0), delta.mean(0)
    scale, output_scale = features.std(0), delta.std(0)
    scale[scale < 1e-10] = 1.0
    output_scale[output_scale < 1e-10] = 1.0
    z = (features - center) / scale
    target = (delta - offset) / output_scale
    weights = np.linalg.lstsq(
        np.vstack((z, np.sqrt(ridge) * np.eye(z.shape[1]))),
        np.vstack((target, np.zeros((z.shape[1], target.shape[1])))),
        rcond=None,
    )[0]

    def predict(state, action):
        values = (np.hstack((state, action)) - center) / scale
        return state + offset + (values @ weights) * output_scale

    metadata = dict(
        ridge=ridge,
        center=center.tolist(),
        scale=scale.tolist(),
        delta_mean=offset.tolist(),
        delta_scale=output_scale.tolist(),
        weights=weights.tolist(),
        rank=int(np.linalg.matrix_rank(z)),
    )
    return predict, metadata


def predictors(contract, training, model):
    linear = LinearLatentModel.fit(*arrays(training))
    methods = dict(
        persistence=lambda x, u: x,
        linear=lambda x, u: x @ linear.A.T + u @ linear.B.T,
        ensemble=lambda x, u: model.predict_batch(x, u)[0],
    )
    n = len(contract.joints)
    if (
        n
        and contract.state
        == ["q." + j for j in contract.joints] + ["dq." + j for j in contract.joints]
        and (contract.units == ["rad"] * n + ["rad/s"] * n)
    ):

        def velocity(x, u):
            return np.hstack((x[:, :n] + contract.dt * x[:, n:], x[:, n:]))

        methods["velocity"] = velocity
    return methods


def forecast(fn, record, h, *, fallback=None):
    x, u, y = arrays([record])
    n = len(x) - h + 1
    state = x[:n]
    used = np.zeros(n, dtype=bool)
    for i in range(h):
        if fallback is not None and hasattr(fn, "with_mask"):
            state, mask = fn.with_mask(state, u[i : i + n])
            used |= mask
        else:
            state = fn(state, u[i : i + n])
    if fallback is not None:
        fallback.append(int(used.sum()))
    if state.shape != y[h - 1 :].shape or not np.isfinite(state).all():
        raise ValueError("invalid forecast")
    return state - y[h - 1 :]


def score(fn, calibration, evaluation, h):
    cal = [forecast(fn, r, h) for r in calibration if r.count >= h]
    if not cal:
        return None
    scale = np.maximum(1e-12, np.mean(np.vstack(cal) ** 2, axis=0))
    start = perf_counter()
    fallback = []
    residual = [
        forecast(fn, r, h, fallback=fallback) for r in evaluation if r.count >= h
    ]
    elapsed = perf_counter() - start
    if not residual:
        return None
    errors = np.vstack(residual)
    return dict(
        windows=len(errors),
        **(
            dict(
                fallback_windows=sum(fallback),
                direct_coverage=1 - sum(fallback) / len(errors),
            )
            if hasattr(fn, "with_mask")
            else {}
        ),
        episodes=len(residual),
        abstained=sum(fallback),
        coverage=1.0,
        batch_us_per_window=elapsed * 1e6 / len(errors),
        episode_rmse=[float(np.sqrt(np.mean(e**2))) for e in residual],
        coordinate_rmse=np.sqrt(np.mean(errors**2, axis=0)).tolist(),
        calibrated_sd=np.sqrt(scale).tolist(),
        marginal_95=float(np.mean(abs(errors) <= 1.96 * np.sqrt(scale))),
        gaussian_nll=float(np.mean(np.log(2 * np.pi * scale) + errors**2 / scale) / 2),
    )


def compare(model, contract, groups, parent=None):
    train, cal, test = (groups[k] for k in ("train", "calibration", "evaluation"))
    methods = predictors(contract, train, model)
    if parent is not None:
        methods["parent"] = lambda x, u: parent.predict_batch(x, u)[0]
    scores = {
        str(h): {k: score(f, cal, test, h) for k, f in methods.items()}
        for h in (1, 5, 10)
    }
    intervals = {}
    primary = scores["10"]
    for key, result in primary.items():
        if key != "ensemble" and result and primary["ensemble"]:
            differences = np.subtract(
                primary["ensemble"]["episode_rmse"], result["episode_rmse"]
            )
            intervals[key] = paired_bootstrap_ci(differences.tolist())
    x, u, y = arrays(test)
    mean, var = model.predict_batch(x, u)
    _, rewards, probs, _ = model.predict_step_batch(x, u)
    ts = [t for r in test for t in r.episode.transitions]
    labels = [i for i, t in enumerate(ts) if t.terminated is not None]
    reward = [
        (rewards[i] - t.reward) ** 2 for i, t in enumerate(ts) if t.reward is not None
    ]
    outcomes = [ts[i].terminated for i in labels]
    trained = [t for r in train for t in r.episode.transitions]
    known = any(t.terminated is not None for t in trained)
    sd = np.sqrt(var)
    actual = abs(mean - y)
    legacy = evaluate(
        model, [r.episode for r in test], PersistenceBaseline()
    ).model_dump()
    if not known or not labels:
        legacy["ece"] = legacy["brier"] = None
    from ..blackbox.judge.gates import paired_profile

    def metrics(values):
        if not values:
            return {}
        return dict(
            rmse=float(np.mean(values["episode_rmse"])), coverage=values["coverage"]
        )

    metric_review = {
        k: paired_profile(
            metrics(primary["ensemble"]),
            metrics(v),
            dict(rmse=("lower", "mixed_state"), coverage=("higher", "fraction")),
        )
        for k, v in primary.items()
        if k != "ensemble"
    }
    result = dict(
        metric_review=metric_review,
        state=contract.state,
        units=contract.units,
        primary="episode_rmse_h10",
        horizons=scores,
        paired95=intervals,
        legacy_prefix=legacy,
        reward_count=len(reward),
        reward_mse=float(np.mean(reward))
        if reward and any(t.reward is not None for t in trained)
        else None,
        termination_count=len(labels),
        positives=sum(outcomes),
        termination_ece=ece(probs[labels].tolist(), outcomes)
        if known and labels
        else None,
        native_marginal_95=float(np.mean(actual <= 1.96 * sd)),
        uncertainty_error_correlation=float(
            np.corrcoef(sd.flatten(), actual.flatten())[0, 1]
        )
        if sd.std() and actual.std()
        else None,
    )
    encode(result)
    return result


class SampledRollout:
    """Offline reviewer shape adapter. Each particle retains one member."""

    def __init__(self, model, contract, particles=128, seed=0):
        if (
            particles < 2
            or model.obs_dim != len(contract.state)
            or model.action_dim != len(contract.actions)
        ):
            raise ValueError("model axes or particle count")
        self.model, self.contract, self.particles, self.seed = (
            model,
            contract,
            particles,
            seed,
        )

    def paths(self, x0, actions):
        from .models.ensemble import _LOGVAR_MIN, _LOGVAR_MAX

        m = self.model
        rng = np.random.default_rng(self.seed)
        x, u = np.asarray(x0, float), np.asarray(actions, float)
        if (
            x.shape != (m.obs_dim,)
            or u.ndim != 2
            or u.shape[1] != m.action_dim
            or not np.isfinite(x).all()
            or not np.isfinite(u).all()
        ):
            raise ValueError("invalid rollout axes")
        state = np.tile(x, (self.particles, 1))
        history = [state.copy()]
        for action in u:
            z = m._normalize_inputs(state, np.tile(action, (len(state), 1)))
            for i, member in enumerate(m._members):
                idx = slice(i, None, len(m._members))
                _, _, out = member.forward(z[idx])
                mu, lv = np.split(out, 2, axis=1)
                sd = np.exp(0.5 * np.clip(lv, _LOGVAR_MIN, _LOGVAR_MAX))
                state[idx] = (
                    mu + sd * rng.normal(size=mu.shape)
                ) * m._output_std + m._output_mean
            history.append(state.copy())
        paths = np.stack(history, axis=1)
        if not np.isfinite(paths).all():
            raise ValueError("nonfinite path")
        return paths

    def rollout(self, x0, action_chunk):
        paths = self.paths(x0, action_chunk)
        mean, sd = paths.mean(axis=0), paths.std(axis=0)
        mean[0], sd[0] = x0, 0
        return mean, sd


def residual_predictor(methods, groups):
    """Choose a simple predictor on development episodes, fit train-only corrections."""
    lanes = [
        set(r.family for r in groups[k]) for k in ("train", "calibration", "evaluation")
    ]
    if not all(lanes) or sum(map(len, lanes)) != len(set.union(*lanes)):
        raise ValueError("empty or overlapping regimes")
    train, cal = groups["train"], groups["calibration"]
    if any(r.count < 10 for r in train + cal):
        raise ValueError("insufficient development windows")
    choices = {
        k: float(np.mean([np.mean(forecast(methods[k], r, 10) ** 2) for r in train]))
        for k in ("velocity", "persistence")
        if k in methods
    }
    key = min(choices, key=choices.get)
    base = methods[key]
    x, u, y = arrays(train)
    features = np.hstack((x, u))
    center = features.mean(0)
    scale = np.maximum(features.std(0), 1e-6)
    z = (features - center) / scale
    offset = (y - base(x, u)).mean(0)
    w = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - base(x, u) - offset))
    cx, cu, _ = arrays(cal)
    bound = float(
        np.quantile(np.max(abs((np.hstack((cx, cu)) - center) / scale), axis=1), 0.95)
    )

    def prediction(x, u):
        raw = base(x, u)
        features = (np.hstack((x, u)) - center) / scale
        outside = np.max(abs(features), axis=1) > bound
        return np.where(outside[:, None], raw, raw + offset + features @ w), outside

    def predict(x, u):
        return prediction(x, u)[0]

    predict.with_mask = prediction
    return predict, dict(base=key, development_mse=choices, threshold=bound)
