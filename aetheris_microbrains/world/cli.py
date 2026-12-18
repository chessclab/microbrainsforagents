"""Local-only world model experiments."""

import argparse
import math
import sys
from pathlib import Path

from . import evidence as ev
from . import registry, simulation
from .models.ensemble import EnsembleConfig
from .sim2real import compute_sim_to_real_gap


def gap(model, contract, sim, real, horizon=10):
    if not sim or not real or horizon < 1:
        return dict(available=False)

    # A measured clock/environment can differ. Axes, units, dt and policy must match.
    def signature(c):
        return c.model_dump(exclude={"env", "clock", "revision", "semantics"})

    cross = all(
        r.contract.semantics == "simulator_input" and r.contract.env != contract.env
        for r in real
    )
    if (
        contract.semantics != "simulator_input"
        or any(r.contract != contract for r in sim)
        or any(
            (not cross and r.contract.semantics != "confirmed_applied")
            or signature(r.contract) != signature(contract)
            for r in real
        )
        or {r.source for r in real} & {r.source for r in sim}
    ):
        return dict(available=False)
    report = compute_sim_to_real_gap(
        model,
        [r.episode for r in sim],
        [r.episode for r in real],
        horizon=horizon,
        units=contract.units,
        provenance="cross_simulator" if cross else "recorded",
    )
    result = report.model_dump()
    for prefix in ("sim", "real"):
        result[prefix + "_rmse"] = result[prefix + "_rmse_h10"]
        if horizon != 10:
            del result[prefix + "_rmse_h10"]
    return dict(available=True, **result)


def execute(a):
    op = a.op
    if op == "fixtures":
        return dict(
            manifest=str(
                simulation.fixtures(a.out, a.scenario, a.size, a.steps, a.backend)
            )
        )
    if op == "coverage":
        from .coverage import report, sampling_probe

        result = report(a.manifest, a.scenario, a.model)
        if a.budget is not None:
            if a.model is not None:
                raise ValueError("sampling probe requires model-free inventory")
            result["sampling"] = sampling_probe(result["traces"], a.budget)
        return result
    if op == "inspect":
        rows = ev.parse(a.episodes.read_bytes())
        return dict(
            contract=rows[0].contract.model_dump(),
            episodes=len(rows),
            transitions=sum(r.count for r in rows),
        )
    if op == "import":
        row = ev.adjacent(
            a.source,
            ev.Contract.model_validate_json(a.contract.read_bytes()),
            a.seed,
            a.family,
        )
        with a.out.open("xb") as f:
            f.write(ev.encode(row.model_dump()))
        return dict(count=row.count)
    if op == "restore":
        run, rows = ev.restore(a.run)
        with a.out.open("xb") as f:
            for row in rows:
                f.write(ev.encode(row.model_dump()) + bytes([10]))
        return dict(run=run, episodes=len(rows))
    if op == "train":
        key = registry.train(
            a.out, a.manifest, EnsembleConfig(epochs=a.epochs, seed=a.seed), a.parent
        )
        return dict(candidate=key, model=str(a.out / key))
    if op == "current":
        return registry.current(a.registry)
    path = a.model
    if op in ("evaluate", "compare"):
        result = registry.evaluate_candidate(path.parent, path.name, a.manifest)
        if op == "compare":
            if a.baseline not in result["paired95"]:
                raise ValueError("unsupported comparison")
            result["selected_delta95"] = result["paired95"][a.baseline]
        return result
    if op in ("activate", "rollback"):
        return registry.move(
            path.parent, path.name, a.manifest, a.generation, rollback=op == "rollback"
        )
    split, c, groups = ev.load_split(a.manifest)
    model, _ = registry.read(path.parent, path.name, split)
    test = groups["evaluation"]
    if op == "export":
        return dict(run=ev.export(a.run, test, raw=a.raw, model=model))
    if op == "shadow":
        if c.robot != simulation.hil._resolve_robots(a.scenario)[0]:
            raise ValueError("scenario mismatch")
        return simulation.shadow(model, test)
    if op == "plan":
        if c != simulation.toy(0, 1).contract or not all(
            t.reward is not None and t.terminated is not None
            for r in groups["train"]
            for t in r.episode.transitions
        ):
            raise ValueError("toy simulation only")
        return simulation.planning_trial(model, [r.episode.seed for r in test])
    if op == "gap":
        if not a.real:
            return dict(available=False)
        return gap(model, c, test, ev.parse(a.real.read_bytes()), a.horizon)
    raise ValueError("unsupported command")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aetheris world")
    subs = parser.add_subparsers(dest="op", required=True)
    for name in (
        "fixtures",
        "coverage",
        "inspect",
        "import",
        "restore",
        "train",
        "current",
        "evaluate",
        "compare",
        "activate",
        "rollback",
        "export",
        "shadow",
        "plan",
        "gap",
    ):
        p = subs.add_parser(name)

        def path(key, required=True):
            p.add_argument("--" + key, type=Path, required=required)

        if name in ("fixtures", "restore", "train", "import"):
            path("out")
        if name in ("fixtures", "shadow", "coverage"):
            p.add_argument(
                "--scenario",
                choices=["panda", "go2"] + (["toy"] if name == "fixtures" else []),
                required=True,
            )
        if name == "fixtures":
            p.add_argument("--size", type=int, default=3, help="episodes per split")
            p.add_argument("--steps", type=int, default=120)
            p.add_argument(
                "--backend", choices=["analytical", "mujoco"], default="analytical"
            )
        if name == "inspect":
            path("episodes")
        if name == "import":
            path("contract")
            path("source")
            p.add_argument("--family", required=True)
            p.add_argument("--seed", type=int, required=True)
        if name in ("export", "restore"):
            path("run")
        if name == "export":
            p.add_argument("--raw", action="store_true")
        if name == "current":
            path("registry")
        if name == "train":
            p.add_argument("--epochs", type=int, default=50)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--parent")
        if name not in ("fixtures", "inspect", "import", "restore", "current"):
            path("manifest")
            if name == "coverage":
                p.add_argument("--budget", type=int)
                path("model", False)
            elif name != "train":
                path("candidate" if name == "compare" else "model")
        if name in ("activate", "rollback"):
            p.add_argument("--generation", type=int, required=True)
        if name == "compare":
            p.add_argument("--baseline", default="linear")
        if name == "gap":
            path("real", False)
            p.add_argument("--horizon", type=int, default=10)
            p.add_argument("--max-real-gap", type=float)
    a = parser.parse_args(argv)
    if a.op == "compare":
        a.model = a.candidate
    try:
        result = execute(a)
        print(ev.encode(result).decode())
        if a.op == "gap" and (
            not result["available"]
            or (
                a.max_real_gap is not None
                and (
                    not math.isfinite(a.max_real_gap)
                    or result["real_gap"] > a.max_real_gap
                )
            )
        ):
            return 1
        return 0
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError) as exc:
        print(f"world {a.op} rejected ({type(exc).__name__})", file=sys.stderr)
        return 2
