"""Offline one-factor diagnostics. Never forward a replayed command."""

from . import simulation as sim
from .evidence import digest, encode
from ..core.robotics_runtime_factory import build_hardened_stack


def go2(record):
    spec = sim.hil.HIL_ROBOT_SPECS["unitree_go2"]
    n = spec.n_dof
    stacks = {
        key: build_hardened_stack("go2", fixture_id="matched-v1")
        for key in (
            "original",
            "target",
            "timestamp",
            "velocity",
            "confidence",
            "position_mode",
            "aligned",
        )
    }
    ril = sim.hil._build_ril(spec)
    rows = []
    for tick, t in enumerate(record.episode.transitions, 1):
        info = t.info
        now = info["time"] + 1
        review = info["review"]
        q, dq = t.obs.vector[:n], t.obs.vector[n:]
        nominal = info["nominal"]
        variants = {}
        for name, stack in stacks.items():
            plan = dict(
                q=list(info["target"] if name in ("target", "aligned") else q),
                dq=list(dq),
                tilt_rad=info["tilt"],
                control_mode="position" if name == "position_mode" else "torque",
            )
            if name in ("velocity", "aligned"):
                plan.update(pos=list(info["pos"]), vel=list(review["velocity"]))
            result = stack.step(
                list(info["pos"]),
                [list(nominal)],
                dt=record.contract.dt,
                now_s=now,
                state_observed_at_s=now
                - (record.contract.dt if name == "timestamp" else info["age"]),
                plan_step=plan,
                pipeline_kwargs=dict(confidence=review["confidence"])
                if name in ("confidence", "aligned")
                else {},
            )
            trace = result["execution"]
            variants[name] = dict(
                reason=trace["reason"],
                allowed=result["allowed"],
                stage=trace["decision_stage"],
                changes=trace["changes"],
                intervened=trace["intervened"],
                action=result["action"],
                revision=trace["config_digest"],
            )
        # Replay the exact benchmark RIL inputs separately before the CBF stage.
        replay = ril.review(
            [
                dict(
                    q=info["target"],
                    dq=dq,
                    tau=nominal,
                    pos=info["pos"],
                    vel=review["velocity"],
                    tilt_rad=info["tilt"],
                )
            ],
            state_observed_at_s=info["time"] - info["age"],
            now_s=info["time"],
            confidence=review["confidence"],
            packet_fresh=review["packet_fresh"],
        )
        if (replay.admitted, replay.reason) != (review["admitted"], review["reason"]):
            raise ValueError("benchmark replay mismatch")
        base = variants["original"]
        delta = any(
            abs(a - b) > 1e-6
            for a, b in zip(base["action"], info["filtered"], strict=True)
        )
        disagreement = base["intervened"] != info["intervened"]
        unmatched = []
        if q != info["target"]:
            unmatched.append("joint_state_vs_target")
        if not review["packet_fresh"]:
            unmatched.append("packet_flag")
        if review["confidence"] != 0.9:
            unmatched.append("confidence")
        unmatched.append("position_velocity_context")
        rows.append(
            dict(
                tick=tick,
                disposition="unmatched" if unmatched else "matched",
                input_differences=unmatched,
                age_s=info["age"],
                q=q,
                dq=dq,
                target=info["target"],
                nominal=nominal,
                filtered=info["filtered"],
                simulator_input=t.action.vector,
                benchmark=review,
                variants=variants,
                action_difference=delta,
                disagreement=disagreement,
                first_decision_difference=(
                    "review"
                    if review["admitted"] != base["allowed"]
                    else "filtered_output"
                    if delta or disagreement
                    else None
                ),
            )
        )
    return dict(
        traces=rows,
        first_difference=next(
            (x["tick"] for x in rows if x["action_difference"] or x["disagreement"]),
            None,
        ),
        action_differences=sum(x["action_difference"] for x in rows),
        intervention_disagreements=sum(x["disagreement"] for x in rows),
        benchmark_revision=record.contract.revision,
        unsupported=["packet_flag in stack", "position control"],
        trace_digest=digest(encode(rows)),
    )


def progress(record):
    ts = record.episode.transitions
    dt = record.contract.dt
    q = [t.next_obs.vector[0] for t in ts]
    result = sim.hil.panda_progress(q, dt)
    reached = []
    for i, x in enumerate(q, 1):
        if (
            len(reached) < 3
            and abs(x - result["goal_rad"][len(reached)]) <= result["tolerance_rad"]
        ):
            reached.append(round(i * dt, 6))
    result.update(ts[0].info["scenario"]["outcomes"])
    result.update(
        waypoint_times_s=reached,
        interventions=sum(t.info.get("intervened", False) for t in ts),
    )
    result["blocked"] = bool(
        result["falls"]
        or result["collisions"]
        or result["joint_limit_violations"]
        or result["min_clearance_m"] < 0
    )
    return result


def panda(backend):
    pairs = []
    for seed, offset in enumerate((0.0, -0.025, 0.025)):
        for disturbed in (False, True):
            a, b = [
                sim.collect(
                    "panda",
                    seed,
                    1500,
                    backend=backend,
                    disturbed=disturbed,
                    guarded=guarded,
                    offset=offset,
                )
                for guarded in (False, True)
            ]
            if a.episode.transitions[0].obs != b.episode.transitions[0].obs or any(
                x.info["target"] != y.info["target"]
                for x, y in zip(
                    a.episode.transitions, b.episode.transitions, strict=True
                )
            ):
                raise ValueError("unmatched initial conditions")
            pairs.append(
                dict(
                    seed=seed,
                    offset=offset,
                    disturbed=disturbed,
                    baseline=progress(a),
                    guarded=progress(b),
                )
            )
    return dict(
        pairs=pairs,
        steps=1500,
        stationary=sim.hil.panda_progress([0.0] * 1500, a.contract.dt),
        blocked=any(p["guarded"]["blocked"] for p in pairs),
        control_authority=False,
    )


def run(robot, backend, tick=None):
    if robot == "panda":
        if tick is not None:
            raise ValueError("tick explanation requires go2")
        result = panda(backend)
    else:
        result = go2(sim.collect("go2", 0, 120, backend=backend))
        if tick is not None:
            if not 1 <= tick <= len(result["traces"]):
                raise ValueError("tick out of range")
            result["explanation"] = result.pop("traces")[tick - 1]
    return dict(robot=robot, backend=backend, simulation_only=True, **result)
