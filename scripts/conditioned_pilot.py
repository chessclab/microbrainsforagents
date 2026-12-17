"""Run from the checkout with python -m scripts.conditioned_pilot."""

import json
import tempfile
from pathlib import Path
from statistics import median
from aetheris_microbrains.world import simulation, registry, experiment


def evaluate(robot, backend, size):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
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
            fit=fit,
            units=contract.units,
            evaluation=[r.family for r in held],
            warnings=shadow["panda"],
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = {}
    for backend in ("analytical", "mujoco"):
        for robot in ("go2", "panda"):
            for size in (2, 10):
                key = f"{backend}-{robot}-{size}"
                report = evaluate(robot, backend, size)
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
