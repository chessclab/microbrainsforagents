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
    matched = build_hardened_stack("go2", fixture_id="matched-v2")
    recovery = build_hardened_stack("go2", fixture_id="recovery-ablation")
    recovery.pipeline.ril.recovery_hysteresis_steps = ril.recovery_hysteresis_steps
    measured_guard = sim.hil._build_ril(spec)
    full_stack = build_hardened_stack("go2", fixture_id="packet-context")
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
        envelope = sim.hil.RoboticsStepEnvelope(
            tuple(q),
            tuple(info["target"]),
            tuple(dq),
            tuple(nominal),
            tuple(info["pos"]),
            tuple(review["velocity"]),
            info["tilt"],
            review["confidence"],
            review["packet_fresh"],
            info["time"] - info["age"],
            info["time"],
        )
        replay = ril.review([envelope.plan(target=True)], **envelope.timing())
        measured = measured_guard.review(
            [envelope.plan(target=False)], **envelope.timing()
        )
        # Compare actual target review inputs before later stack stages alter the command.
        candidate = matched.pipeline.ril.review(
            [envelope.plan(target=True)], **envelope.timing()
        )
        ablation = recovery.pipeline.ril.review(
            [envelope.plan(target=True)], **envelope.timing()
        )
        # Run the existing stack with measured state. The target review is an independent veto.
        state = envelope.plan(target=False)
        state.pop("tau")
        state["control_mode"] = "torque"
        full = full_stack.step(
            list(envelope.pos),
            [list(envelope.torque)],
            dt=record.contract.dt,
            now_s=envelope.now + 1,
            state_observed_at_s=envelope.observed + 1,
            plan_step=state,
            pipeline_kwargs=dict(
                confidence=envelope.confidence, packet_fresh=envelope.packet_fresh
            ),
        )
        comparison = dict(
            stack_execution_reason=full["execution"]["reason"],
            stack_execution_stage=full["execution"]["decision_stage"],
            stack_action=full["action"],
            benchmark_recovery_steps=ril.recovery_hysteresis_steps,
            stack_recovery_steps=matched.pipeline.ril.recovery_hysteresis_steps,
            recovery_reason=ablation.reason,
            recovery_disagreement=(ablation.admitted, ablation.reason)
            != (replay.admitted, replay.reason),
            stage="target_review",
            disposition="matched",
            measured_reason=measured.reason,
            benchmark_reason=replay.reason,
            stack_reason=candidate.reason,
            disagreement=(candidate.admitted, candidate.reason)
            != (replay.admitted, replay.reason),
            both_checks_passed=bool(measured.admitted and candidate.admitted),
            combined_admission=bool(
                measured.admitted and candidate.admitted and full["allowed"]
            ),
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
                shared_review=comparison,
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
        recovery_disagreements=sum(
            r["shared_review"]["recovery_disagreement"] for r in rows
        ),
        shared_review_disagreements=sum(
            r["shared_review"]["disagreement"] for r in rows
        ),
        first_difference=next(
            (x["tick"] for x in rows if x["action_difference"] or x["disagreement"]),
            None,
        ),
        action_differences=sum(x["action_difference"] for x in rows),
        intervention_disagreements=sum(x["disagreement"] for x in rows),
        benchmark_revision=record.contract.revision,
        unsupported=["position control"],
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
