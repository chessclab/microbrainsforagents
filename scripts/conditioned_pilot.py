"""Run from the checkout with python -m scripts.conditioned_pilot."""

import json
import tempfile
from pathlib import Path
from statistics import median
from aetheris_microbrains.world import simulation, registry, experiment


def warning_gate(rows, candidate="ensemble"):
    if not rows:
        return None
    methods = ("timer", "velocity", candidate)
    if any(
        any(m not in r for m in methods) or len({r[m]["windows"] for m in methods}) != 1
        for r in rows
    ):
        return dict(passed=False, reason="unmatched_coverage")
    shared = [
        triple
        for r in rows
        for triple in zip(*(r[m]["lead_by_stall_s"] for m in methods), strict=True)
        if all(triple)
    ]
    lead = {
        m: median(t[i] for t in shared) if shared else None
        for i, m in enumerate(methods)
    }
    counts = {
        m: {k: sum(r[m][k] for r in rows) for k in ("missed", "false_alarms", "stalls")}
        for m in methods
    }
    passed = bool(shared) and all(
        lead[candidate] > lead[m]
        and all(
            counts[candidate][k] <= counts[m][k] for k in ("missed", "false_alarms")
        )
        for m in methods[:2]
    )
    return dict(
        shared_stalls=len(shared), median_lead_s=lead, counts=counts, passed=passed
    )


def evaluate(robot, backend, size, regimes=False):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        if regimes:
            # Allocate whole regimes before seeds. Ten offsets are repeats within each regime.
            groups = {}
            for lane, start, damping, disturbed, origin in [
                ("train", 0, 1.0, False, -0.04),
                ("calibration", 100, 0.95, False, -0.02),
                ("evaluation", 200, 1.25, True, 0.02),
            ]:
                groups[lane] = [
                    simulation.collect(
                        robot,
                        start + i,
                        120,
                        backend=backend,
                        offset=origin + 0.01 * i / size,
                        disturbed=disturbed,
                        damping_scale=damping,
                    )
                    for i in range(size)
                ]
            manifest = simulation.save_split(root / "data", groups)
        else:
            manifest = simulation.fixtures(root / "data", robot, size, 120, backend)
        split, contract, groups = registry.load_split(manifest)
        held = groups["evaluation"]
        families = [r.family for rows in groups.values() for r in rows]
        if len(set(families)) != len(families):
            raise ValueError("family overlap")
        key = registry.train(
            root / "models", manifest, registry.EnsembleConfig(epochs=10)
        )
        model, _ = registry.read(root / "models", key, split)
        methods = experiment.predictors(contract, groups["train"], model)
        methods["conditioned"], fit = experiment.conditioned_linear(groups["train"])
        from aetheris_microbrains.blackbox.judge.gates import paired_profile

        methods["residual"], policy = experiment.residual_predictor(methods, groups)
        warnings = (
            [
                simulation.panda_warnings(
                    r, None, set(range(r.count)), methods["residual"]
                )
                for r in held
            ]
            if robot == "panda"
            else []
        )
        scores = {}
        for name, method in methods.items():
            scores[name] = {}
            for h in (1, 5, 10):
                result = experiment.score(method, groups["calibration"], held, h)
                scores[name][h] = dict(
                    median_rmse=median(result["episode_rmse"]), **result
                )
        shadow = simulation.shadow(model, held)
        return dict(
            scores=scores,
            residual_policy=policy,
            residual_warnings=warnings,
            residual_gate=warning_gate(warnings, "residual"),
            metric_review=paired_profile(
                scores["residual"][10],
                scores[policy["base"]][10],
                {
                    "median_rmse": ("lower", "state_mixed"),
                    "coverage": ("higher", "fraction"),
                },
            ),
            warning_gate=warning_gate(shadow["panda"]),
            coverage=shadow["counters"],
            regimes=regimes,
            paired_episode_ci95_vs_persistence={
                name: experiment.paired_bootstrap_ci(
                    [
                        a - b
                        for a, b in zip(
                            results[10]["episode_rmse"],
                            scores["persistence"][10]["episode_rmse"],
                            strict=True,
                        )
                    ]
                )
                for name, results in scores.items()
            },
            manifests={k: [r.source for r in group] for k, group in groups.items()},
            fit=fit,
            units=contract.units,
            evaluation=[r.family for r in held],
            warnings=shadow["panda"],
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--regimes", action="store_true")
    args = parser.parse_args()
    reports = {}
    for backend in ("analytical", "mujoco"):
        for robot in ("go2", "panda"):
            for size in (10,) if args.regimes else (2, 10):
                key = f"{backend}-{robot}-{size}"
                report = evaluate(robot, backend, size, args.regimes)
                print(
                    key,
                    {
                        k: round(v[10]["median_rmse"], 6)
                        for k, v in report["scores"].items()
                    },
                    flush=True,
                )
                reports[key] = report
    args.out.write_text(json.dumps(reports, allow_nan=False), encoding="utf8")
