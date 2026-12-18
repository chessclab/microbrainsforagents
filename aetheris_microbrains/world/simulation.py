"""Synthetic fixtures, offline dispatch and fixed-budget toy experiments."""

import math
from time import perf_counter

import numpy as np

from ..core import hil_robotics_bench as hil
from .adapters.toy import ToyLinearEnv, collect_episodes
from .schemas import Action, Episode, Transition
from .evidence import Contract, Record, SPLITS, digest, encode, save_split
from .experiment import SampledRollout
from .planning import CEMPlanner, MPPIPlanner, PlanConfig


def toy(seed, steps):
    (ep,) = collect_episodes(ToyLinearEnv(), 1, steps, seed)
    ep.episode_id = f"toy-{seed}"
    c = Contract(
        version=1,
        env=ep.env,
        revision="1",
        robot="toy",
        joints=[],
        state=list("xyzw"),
        units=["1"] * 4,
        actions=["u", "v"],
        action_units=["1"] * 2,
        clock="tick",
        dt=1.0,
        policy="uniform-v1",
        semantics="simulator_input",
    )
    for i, t in enumerate(ep.transitions):
        t.info.update(step=i, time=i, applied=c.semantics)
        t.truncated = False
    return Record(
        contract=c,
        episode=ep,
        count=steps,
        family=f"reset-{seed}",
        source=digest(encode(ep.model_dump())),
    )


def collect(
    robot,
    seed=0,
    steps=120,
    *,
    backend="analytical",
    disturbed=True,
    guarded=True,
    offset=0.0,
    damping_scale=1.0,
):
    if not math.isfinite(damping_scale) or damping_scale <= 0:
        raise ValueError("invalid simulated damping")
    (name,) = hil._resolve_robots(robot)
    spec = hil.HIL_ROBOT_SPECS[name]
    runner = {
        "analytical": hil._run_analytical_episode,
        "mujoco": hil._run_mujoco_episode,
    }[backend]
    frames, audit, review_log = [], [], []

    def observe(pos, q, dq, tilt, nominal, filtered, now, observed, dt, intervention):
        audit.append(
            dict(
                nominal=list(nominal),
                filtered=list(filtered),
                intervened=intervention,
                pos=list(pos),
                tilt=tilt,
                age=now - observed,
            )
        )

    outcome = runner(
        spec,
        steps=steps,
        include_adversarial_vla=disturbed,
        seed=seed,
        guarded=guarded,
        native_lib=None,
        audit=observe,
        capture=frames,
        review_log=review_log,
        initial_offset=offset,
        damping_scale=damping_scale,
    )
    n = spec.n_dof
    joints = [f"joint{i}" for i in range(n)]
    c = Contract(
        version=1,
        env=backend,
        revision="hil-1",
        robot=name,
        joints=joints,
        state=[p + j for p in ("q.", "dq.") for j in joints],
        units=["rad"] * n + ["rad/s"] * n,
        actions=["tau." + j for j in joints],
        action_units=["Nm"] * n,
        clock="sim_s",
        dt=frames[0][1],
        policy="guarded" if guarded else "baseline",
        semantics="simulator_input",
    )
    ts = []
    for i, dt, x, u, y, target in frames:
        details = dict(audit[i], review=review_log[i]) if guarded else {}
        ts.append(
            Transition(
                obs=dict(vector=x),
                action=dict(vector=u),
                next_obs=dict(vector=y),
                info=dict(
                    step=i, time=i * dt, target=target, applied=c.semantics, **details
                ),
            )
        )
    ts[0].info["scenario"] = dict(
        version=1,
        initial_offset=offset,
        disturbed=disturbed,
        outcomes={
            k: outcome[k]
            for k in (
                "falls",
                "collisions",
                "joint_limit_violations",
                "min_clearance_m",
            )
        },
    )
    family = ("disturbed" if disturbed else "healthy") + f"-offset-{offset}"
    if damping_scale != 1.0:
        family += f"-damping-{damping_scale}"
        ts[0].info["scenario"]["damping_scale"] = damping_scale
    ep = Episode(
        episode_id=f"{name}-{c.policy}-{seed}", env=c.env, seed=seed, transitions=ts
    )
    return Record(
        contract=c,
        episode=ep,
        count=steps,
        family=family,
        source=digest(encode(ep.model_dump())),
    )


def fixtures(path, scenario, size, steps, backend):
    if size < 1 or steps < 10:
        raise ValueError("need at least one episode per split and ten steps")
    groups = {}
    for i, name in enumerate(SPLITS):
        groups[name] = []
        for seed in range(i * size, (i + 1) * size):
            r = (
                toy(seed, steps)
                if scenario == "toy"
                else collect(
                    scenario,
                    seed,
                    steps,
                    backend=backend,
                    disturbed=seed % 2 == 0,
                    offset=0.0
                    if seed == 0
                    else float(np.random.default_rng(seed).uniform(-0.04, 0.04)),
                )
            )
            groups[name].append(r)
    if scenario in ("panda", "go2"):
        from .coverage import design

        return save_split(path, groups, coverage=design(scenario, backend, steps))
    return save_split(path, groups)


def advance(progress, q):
    goal, best, ticks = progress
    goals = (0.06, -0.06, 0.0)
    if goal == len(goals):
        return progress
    error = abs(q - goals[goal])
    if error <= 0.02:
        goal += 1
        return goal, abs(q - goals[goal]) if goal < len(goals) else 0.0, 0
    return (goal, error, 0) if best - error >= 0.001 else (goal, best, ticks + 1)


def panda_warnings(record, adapter, eligible, residual=None):
    # Hold the last known input. Never peek at future recorded actions.
    dt = record.contract.dt
    limit = math.ceil(0.05 / dt)
    ts = record.episode.transitions
    h = min(limit, 10)
    progress = (0, 0.06, 0)
    warnings, onsets = [], []
    fallback_windows = 0
    for i, t in enumerate(ts):
        x = t.obs.vector
        goal, _, ticks = progress
        if goal < 3 and ticks < limit and i + h <= len(ts) and i in eligible:
            target = (0.06, -0.06, 0.0)[goal]
            if residual is None:
                paths = adapter.paths(x, [t.action.vector] * h)[:, 1:, 0]
            else:
                state = np.array([x])
                trace = []
                fallback = False
                for _ in range(h):
                    state, mask = residual.with_mask(state, np.array([t.action.vector]))
                    fallback |= bool(mask[0])
                    trace.append(state[0, 0])
                paths = np.array([trace])
                fallback_windows += int(fallback)
            stationary = np.full((1, h), x[0])
            velocity = stationary + np.arange(1, h + 1) * dt * x[len(x) // 2]
            for key, series in (
                ("current_error", stationary),
                ("velocity", velocity),
                ("ensemble", paths),
                ("timer", stationary),
            ):

                def stall(path):
                    state = progress
                    for value in path:
                        state = advance(state, value)
                        if state[2] >= limit:
                            return True
                    return False

                p = float(np.mean([stall(path) for path in series]))
                if key == "timer":
                    p = float(ticks >= max(1, limit // 2))
                warnings.append(
                    (i, key, target, float(np.mean(abs(series[:, -1] - target))), p)
                )
        progress = advance(progress, t.next_obs.vector[0])
        if progress[2] == limit:
            onsets.append(i)
    results = {}
    for key in ("current_error", "velocity", "ensemble", "timer"):
        rows = [w for w in warnings if w[1] == key]
        alarms = [i for i, _, _, _, p in rows if p >= 0.5]
        leads = [
            max([j - i + 1 for i in alarms if i <= j < i + h], default=0)
            for j in onsets
        ]
        errors = [
            abs(dist - abs(ts[i + h - 1].next_obs.vector[0] - target))
            for i, _, target, dist, p in rows
        ]
        results[key] = dict(
            fallback_windows=fallback_windows if key == "ensemble" else 0,
            calibration_error=sum(
                abs(
                    sum(
                        p - int(any(i <= j < i + h for j in onsets))
                        for i, _, _, _, p in rows
                        if min(9, int(10 * p)) == b
                    )
                )
                for b in range(10)
            )
            / len(rows)
            if rows
            else None,
            windows=len(rows),
            stalls=len(onsets),
            missed=leads.count(0),
            lead_s=[v * dt for v in leads if v],
            lead_by_stall_s=[v * dt for v in leads],
            coverage=len(rows) / (len(ts) - h + 1),
            false_alarms=sum(not any(i <= j < i + h for j in onsets) for i in alarms),
            distance_mae=float(np.mean(errors)) if errors else None,
            brier=float(
                np.mean(
                    [
                        (p - any(i <= j < i + h for j in onsets)) ** 2
                        for i, _, _, _, p in rows
                    ]
                )
            )
            if rows
            else None,
        )
    if residual is not None:
        results["residual"] = results.pop("ensemble")
    return results


def shadow(model, records, timeout_s=1.0):
    counters = dict(
        requested=0, evaluated=0, stale=0, failed=0, unsupported=0, abstained=0
    )
    errors, warnings, frozen, comparisons = [], [], [], []
    for r in records:
        c = r.contract
        predictions = []
        for t in r.episode.transitions:
            counters["requested"] += 1
            if model is None or c.semantics != "simulator_input":
                counters["unsupported"] += 1
                continue
            if t.info.get("age", 0) > 2 * c.dt:
                counters["stale"] += 1
                continue
            try:
                start = perf_counter()
                p = model.predict(
                    t.obs.model_copy(deep=True), t.action.model_copy(deep=True)
                )
                if perf_counter() - start > timeout_s:
                    counters["abstained"] += 1
                    continue
                values = tuple(p.next_state)
                if len(values) != len(c.state) or not np.isfinite(values).all():
                    raise ValueError
                predictions.append((t.info["step"], values))
                counters["evaluated"] += 1
            except Exception:
                counters["failed"] += 1
        frozen.append(digest(encode(predictions)))
        for i, values in predictions:
            errors.append(
                np.mean(
                    (np.array(values) - r.episode.transitions[i].next_obs.vector) ** 2
                )
            )
        if c.robot == "unitree_go2" and c.semantics == "simulator_input":
            try:
                comparisons.append(go2_comparison(r))
            except Exception:
                comparisons.append(dict(unavailable=True))
        if c.robot == "franka_emika_panda" and predictions:
            try:
                adapter = SampledRollout(model, c, particles=32, seed=r.episode.seed)
                warnings.append(panda_warnings(r, adapter, {i for i, _ in predictions}))
            except Exception:
                warnings.append(dict(unavailable=True))
    stationary = None
    if warnings and any("ensemble" in item for item in warnings):
        try:
            stationary = stationary_control(
                SampledRollout(model, records[0].contract, particles=32)
            )
        except Exception:
            stationary = dict(unavailable=True)
    return dict(
        counters=counters,
        stationary=stationary,
        forecasts=frozen,
        rmse=float(np.sqrt(np.mean(errors))) if errors else None,
        panda=warnings,
        go2=comparisons,
        affects_simulation=False,
    )


def planning_trial(model, seeds, steps=20):
    rows = []
    budget = dict(horizon=5, samples=32, iterations=2, elites=4)
    for noise in (0.01, 0.3):
        for seed in seeds:
            for policy in ("zero", "random", "cem", "mppi"):
                try:
                    env = ToyLinearEnv(noise=noise)
                    obs = env.reset(seed=seed)
                    rng = np.random.default_rng(seed + 10000)
                    planner = None
                    if policy in ("cem", "mppi"):
                        cls = CEMPlanner if policy == "cem" else MPPIPlanner
                        planner = cls(
                            PlanConfig(**budget, seed=seed, uncertainty_penalty=20.0)
                        )
                    total = 0.0
                    for _ in range(steps):
                        if planner:
                            action = planner.plan(model, obs, 2).actions[0]
                        else:
                            action = Action(
                                vector=[0.0, 0.0]
                                if policy == "zero"
                                else rng.uniform(-1, 1, 2).tolist()
                            )
                        t = env.step(action)
                        total += t.reward
                        obs = t.next_obs
                    if not math.isfinite(total):
                        raise ValueError
                    rows.append(
                        dict(noise=noise, seed=seed, policy=policy, total=total)
                    )
                except Exception as exc:
                    rows.append(
                        dict(
                            noise=noise,
                            seed=seed,
                            policy=policy,
                            failure=type(exc).__name__,
                        )
                    )
    return dict(
        budget=budget,
        penalty=20.0,
        steps=steps,
        rows=rows,
        failures=sum("failure" in row for row in rows),
    )


def go2_comparison(record):
    """Replay the stack on captured inputs, keeping proposals out of the training rows."""
    from ..core.robotics_runtime_factory import build_hardened_stack

    c = record.contract
    n = len(c.joints)
    stack = build_hardened_stack("go2", fixture_id="world-go2-" + record.source)
    proposals = []
    differences = []
    for i, t in enumerate(record.episode.transitions):
        info = t.info
        now = info["time"] + 1
        decision = stack.step(
            list(info["pos"]),
            [list(info["nominal"])],
            dt=c.dt,
            now_s=now,
            state_observed_at_s=now - info["age"],
            plan_step=dict(
                q=t.obs.vector[:n], dq=t.obs.vector[n:], tilt_rad=info["tilt"]
            ),
        )
        action = decision["action"]
        changed = any(
            abs(a - b) > 1e-6 for a, b in zip(action, info["filtered"], strict=True)
        )
        disagreement = decision["execution"]["intervened"] != info["intervened"]
        proposals.append(digest(encode(action)))
        if changed or disagreement:
            differences.append(
                dict(tick=i + 1, action=changed, intervention=disagreement)
            )
    return dict(
        first_difference=differences[0] if differences else None,
        action_differences=sum(d["action"] for d in differences),
        intervention_disagreements=sum(d["intervention"] for d in differences),
        proposal_digest=digest(encode(proposals)),
        samples=len(proposals),
    )


def stationary_control(adapter, steps=120):
    """Synthetic fixed joint trace for warning analysis only. Never persisted for fitting."""
    c = adapter.contract
    n = len(c.joints)
    fixed = [0.0] * (2 * n)
    ts = [
        Transition(
            obs=dict(vector=fixed),
            next_obs=dict(vector=fixed),
            action=dict(vector=[0.0] * n),
        )
        for _ in range(steps)
    ]
    ep = Episode(episode_id="stationary", env=c.env, seed=0, transitions=ts)
    from types import SimpleNamespace

    return panda_warnings(
        SimpleNamespace(episode=ep, contract=c), adapter, set(range(steps))
    )
