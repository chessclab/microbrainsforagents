"""Read-only coverage of pinned simulated scenarios. No controller output."""

from collections import Counter
import json
import math
from pathlib import Path

from . import evidence as ev
from . import simulation as sim


def design(robot, backend, steps):
    if (
        robot not in ("panda", "go2")
        or backend not in ("analytical", "mujoco")
        or type(steps) is not int
        or steps < 10
    ):
        raise ValueError("invalid design")
    cells = []
    for mode in ("healthy", "disturbed"):
        bands = (
            ["negative", "center", "positive"]
            if robot == "panda"
            else ["delayed" if mode == "disturbed" else "fresh"]
        )
        cells.extend(f"{backend}/{mode}/{band}" for band in bands)
    return dict(version=1, robot=robot, steps=steps, backend=backend, cells=cells)


def describe(record, grid):
    ts = record.episode.transitions
    scenario = ts[0].info.get("scenario")
    if scenario is None:
        return None
    if (
        scenario["version"] != 1
        or type(scenario["disturbed"]) is not bool
        or len(ts) != grid["steps"]
    ):
        raise ValueError("unsupported scenario")
    x = scenario["initial_offset"]
    if type(x) not in (int, float) or not -0.04 <= x <= 0.04:
        raise ValueError("invalid offset")
    mode = "disturbed" if scenario["disturbed"] else "healthy"
    robot = grid["robot"]
    spec = sim.hil.HIL_ROBOT_SPECS[record.contract.robot]
    if not math.isclose(ts[0].obs.vector[0], spec.nominal_q[0] + x, abs_tol=1e-8):
        raise ValueError("offset does not match observation")
    ages = [t.info["age"] for t in ts]
    if any(not 0 <= age <= 0.151 for age in ages):
        raise ValueError("invalid age")
    stale = sum(a > 2 * record.contract.dt for a in ages)
    if robot == "panda":
        band = "negative" if x < -0.01 else "positive" if x > 0.01 else "center"
    else:
        band = "delayed" if stale else "fresh"
    cell = f"{record.contract.env}/{mode}/{band}"
    if cell not in grid["cells"]:
        raise ValueError("infeasible cell")
    metrics = dict(scenario["outcomes"])
    if any(
        type(metrics[key]) is not int or metrics[key] < 0
        for key in ("falls", "collisions", "joint_limit_violations")
    ):
        raise ValueError("invalid simulator counts")
    metrics.update(stale=stale, interventions=sum(t.info["intervened"] for t in ts))
    if robot == "panda":
        metrics.update(
            sim.hil.panda_progress(
                [t.next_obs.vector[0] for t in ts], record.contract.dt
            )
        )
    else:
        metrics.update(sim.go2_comparison(record))
    # A proposal difference is diagnostic, never a physical failure label.
    severity = (
        metrics["falls"],
        metrics["collisions"],
        metrics["joint_limit_violations"],
        int(not metrics.get("completed", True)),
        metrics.get("stalled_s", 0),
    )
    return cell, metrics, severity


def archive(grid, groups, model=None):
    seen = set()
    cells = {name: dict(count=0, passing=None, failure=None) for name in grid["cells"]}
    counts = Counter()
    traces = []
    for split, records in groups.items():
        for r in records:
            counts["requested"] += 1
            if (
                r.contract.robot != sim.hil._resolve_robots(grid["robot"])[0]
                or r.contract.semantics != "simulator_input"
                or r.contract.policy != "guarded"
                or r.contract.env != grid["backend"]
            ):
                counts["unsupported"] += 1
                continue
            trace = ev.digest(
                ev.encode([t.model_dump() for t in r.episode.transitions])
            )
            if trace in seen:
                counts["duplicates"] += 1
                continue
            seen.add(trace)
            details = describe(r, grid)
            if not details:
                counts["unknown"] += 1
                continue
            cell, metrics, severity = details
            if model is not None:
                result = sim.shadow(model, [r])
                metrics["matched_rmse"] = result["rmse"]
                metrics["warnings"] = result["panda"]
            ref = dict(
                trace=trace,
                split=split,
                id=r.episode.episode_id,
                source=r.source,
                seed=r.episode.seed,
            )
            traces.append(dict(ref, cell=cell, metrics=metrics))
            counts["classified"] += 1
            bucket = cells[cell]
            bucket["count"] += 1
            key = "failure" if any(severity) else "passing"
            previous = bucket[key]
            if (
                previous is None
                or severity > previous["severity"]
                or (severity == previous["severity"] and trace < previous["trace"])
            ):
                bucket[key] = dict(ref, severity=severity)
    occupied = sum(b["count"] > 0 for b in cells.values())
    return dict(
        counts={
            k: counts[k]
            for k in ("requested", "classified", "unsupported", "unknown", "duplicates")
        },
        occupied=occupied,
        feasible=len(cells),
        coverage=occupied / len(cells),
        cells=cells,
        traces=traces,
    )


def report(path, robot, model_path=None):
    raw = Path(path).read_bytes()
    split, contract, groups = ev.load_split(path)
    grid = json.loads(raw).get("coverage")
    if (
        ev.digest(raw) != split
        or not grid
        or ev.encode(grid) != ev.encode(design(robot, contract.env, grid["steps"]))
    ):
        raise ValueError("missing or changed coverage design")
    model = None
    if model_path:
        from .registry import read

        model, _ = read(model_path.parent, model_path.name, split)
    # Forecast metrics are held-out only. The scenario inventory includes all splits.
    result = archive(grid, groups)
    if model:
        result["evaluation"] = archive(
            grid, {"evaluation": groups["evaluation"]}, model
        )
    return dict(manifest=split, design=grid, affects_simulation=False, **result)


def sampling_probe(traces, budget, seed=0):
    """Retrospective equal-step comparison. No evaluation outcomes drive selection."""
    import random

    pool = sorted((r for r in traces if r["split"] == "train"), key=lambda r: r["id"])
    held = [r for r in traces if r["split"] == "evaluation"]
    if type(budget) is not int or budget < 1 or budget > len(pool) or not held:
        raise ValueError("need a feasible train budget and held-out traces")
    random.Random(seed).shuffle(pool)
    cells = {}
    for row in pool:
        cells.setdefault(row["cell"], []).append(row)
    balanced = [
        group[i]
        for i in range(max(map(len, cells.values())))
        for group in cells.values()
        if i < len(group)
    ]

    def failures(rows):
        signatures = set()
        for row in rows:
            m = row["metrics"]
            for key in ("falls", "collisions", "joint_limit_violations", "stalled_s"):
                if m.get(key, 0) > 0:
                    signatures.add((row["cell"], key))
            if m.get("completed") is False:
                signatures.add((row["cell"], "incomplete"))
        return signatures

    def score(order):
        chosen = order[:budget]
        found = failures(chosen)
        return dict(
            cells=len({r["cell"] for r in chosen}),
            signatures=len(found),
            repeated_on_evaluation=sorted(found & failures(held)),
            selected=[r["trace"] for r in chosen],
        )

    return dict(
        budget=budget,
        seed=seed,
        random=score(pool),
        balanced=score(balanced),
        exploratory=True,
    )
