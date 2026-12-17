"""Local lab artifacts. Only explicit CAS operations can move the research pointer."""

import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ..blackbox.events import EventKind
from ..blackbox.failuredb import FailureDB
from ..blackbox.recorder import Recorder
from ..core.runtime_paths import file_lock
from .evidence import digest, encode, load_split
from .experiment import compare
from .models.ensemble import EnsembleConfig, ProbabilisticEnsemble

FILES = ("weights.npz", "meta.json", "origin.json")
MIN_EPISODES = 10


def revision():
    root = Path(__file__).parent
    return digest(
        encode(
            {
                p.relative_to(root).as_posix(): digest(p.read_bytes())
                for p in root.rglob("*.py")
            }
        )
    )


def identity(data):
    return digest(encode({k: digest(v) for k, v in data.items()}))


def read(root, key, split):
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("invalid digest")
    data = {k: (Path(root) / key / k).read_bytes() for k in FILES}
    origin = json.loads(data["origin.json"])
    if identity(data) != key or origin["split"] != split:
        raise ValueError("corrupt or incompatible candidate")
    with TemporaryDirectory() as temp:
        for name, raw in data.items():
            (Path(temp) / name).write_bytes(raw)
        model = ProbabilisticEnsemble.load(Path(temp))
    return model, origin


def train(root, manifest, config=EnsembleConfig(), parent=None):
    split, _, groups = load_split(manifest)
    root = Path(root)
    if parent is not None:
        read(root, parent, split)
    model = ProbabilisticEnsemble(config)
    model.fit(
        [t for r in groups["train"] for t in r.episode.transitions],
        internal_validation=False,
    )
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "artifact"
        model.save(stage)
        (stage / "origin.json").write_bytes(
            encode(dict(split=split, parent=parent, revision=revision()))
        )
        key = identity({name: (stage / name).read_bytes() for name in FILES})
        with file_lock(root / "current.json"):
            if not (root / key).exists():
                stage.rename(root / key)
            read(root, key, split)
    return key


def eligible(report, parent=False):
    try:
        encode(report)
        if (
            report["primary"] != "episode_rmse_h10"
            or not 0 <= report["native_marginal_95"] <= 1
            or type(report["reward_count"]) is not int
            or report["reward_count"] < 0
            or (
                report["reward_count"]
                and (report["reward_mse"] is None or report["reward_mse"] < 0)
            )
        ):
            return False
        methods = {"linear", "persistence"} | ({"parent"} if parent else set())
        if "velocity" in report["horizons"]["10"]:
            methods.add("velocity")
        if set(report["paired95"]) != methods:
            return False
        for h in ("1", "5", "10"):
            scores = report["horizons"][h]
            for k in methods | {"ensemble"}:
                row = scores[k]
                n = row["episodes"]
                if (
                    type(n) is not int
                    or n < MIN_EPISODES
                    or n != len(row["episode_rmse"])
                    or type(row["windows"]) is not int
                    or row["windows"] < n
                    or row["windows"] != scores["ensemble"]["windows"]
                    or len(row["coordinate_rmse"]) != len(report["state"])
                    or len(row["calibrated_sd"]) != len(report["state"])
                    or any(sd <= 0 for sd in row["calibrated_sd"])
                    or any(error < 0 for error in row["coordinate_rmse"])
                    or row["coverage"] != 1
                    or not 0 <= row["marginal_95"] <= 1
                    or type(row["gaussian_nll"]) not in (int, float)
                    or any(
                        type(v) not in (int, float) or v < 0
                        for v in row["episode_rmse"]
                    )
                ):
                    return False
        from .stats import paired_bootstrap_ci

        for method in methods:
            delta = [
                a - b
                for a, b in zip(
                    scores["ensemble"]["episode_rmse"],
                    scores[method]["episode_rmse"],
                    strict=True,
                )
            ]
            ci = paired_bootstrap_ci(delta)
            if tuple(report["paired95"][method]) != ci or ci[2] >= 0:
                return False
        count, pos, ece = (
            report["termination_count"],
            report["positives"],
            report["termination_ece"],
        )
        return (
            type(count) is int
            and type(pos) is int
            and 0 <= pos <= count
            and ((count == 0 and ece is None) or (count > 0 and 0 <= ece <= 1))
        )
    except (ValueError, KeyError, TypeError, OverflowError):
        return False


def evaluate_candidate(root, key, manifest):
    raw = Path(manifest).read_bytes()
    split, contract, groups = load_split(manifest)
    if digest(raw) != split:
        raise ValueError("manifest changed")
    model, origin = read(root, key, split)
    parent = origin["parent"]
    baseline = read(root, parent, split)[0] if parent else None
    report = compare(model, contract, groups, baseline)
    report.update(
        candidate=key,
        split=split,
        parent=parent,
        revision=revision(),
        eligible=eligible(report, bool(parent)),
    )
    path = Path(root) / "runs" / uuid4().hex
    path.mkdir(parents=True)
    with Recorder.open(
        path, agent="world-evaluation", metadata=dict(candidate=key, **origin)
    ) as rec:
        report_ref = rec.blob(encode(report))
        manifest_ref = rec.blob(raw)
        rec.record(
            EventKind.EVAL_RESULT,
            dict(
                suite="world-dynamics",
                passed=report["eligible"],
                candidate=key,
                split=split,
                parent=parent,
            ),
            refs=[report_ref, manifest_ref],
        )
        if not report["eligible"]:
            summary = f"world candidate {key[:12]} failed eligibility on split {split[:12]}"
            detail = dict(
                candidate=key,
                split=split,
                parent=parent,
                revision=report["revision"],
                primary=report.get("primary"),
                paired95=report.get("paired95"),
            )
            failure_event = rec.record(
                EventKind.FAILURE,
                dict(
                    taxonomy="world.insufficient_evidence",
                    key_fields={"candidate": key},
                    reason="world.insufficient_evidence",
                    failure_class="world.insufficient_evidence",
                    summary=summary,
                    detail=detail,
                    **detail,
                ),
                refs=[report_ref],
            )
            FailureDB(rec.index).record(
                taxonomy="world.insufficient_evidence",
                summary=summary,
                detail=detail,
                key_fields={"candidate": key},
                run_id=rec.run_id,
                event_hash=failure_event.hash,
            )
        report["run_id"] = rec.run_id
        report["run"] = path.name
    return report


def current(root):
    path = Path(root) / "current.json"
    if not path.exists():
        return dict(candidate=None, generation=0, split=None)
    state = json.loads(path.read_bytes())
    if type(state["generation"]) is not int or state["generation"] <= 0:
        raise ValueError("invalid generation")
    read(root, state["candidate"], state["split"])
    return state


def move(root, key, manifest, generation, *, rollback=False):
    root = Path(root)
    path = root / "current.json"
    split = digest(Path(manifest).read_bytes())
    _, origin = read(root, key, split)
    report = None if rollback else evaluate_candidate(root, key, manifest)
    if report and (not report["eligible"] or report["split"] != split):
        raise ValueError("insufficient evidence")
    with file_lock(path):
        old = current(root)
        if old["generation"] != generation or old["split"] not in (None, split):
            raise ValueError("stale writer or incompatible split")
        if rollback:
            if (
                not old["candidate"]
                or read(root, old["candidate"], split)[1]["parent"] != key
            ):
                raise ValueError("rollback requires direct parent")
        elif origin["parent"] != old["candidate"]:
            raise ValueError("wrong parent")
        read(root, key, split)
        state = dict(
            candidate=key,
            generation=generation + 1,
            split=split,
            run=report["run"] if report else None,
        )
        with TemporaryDirectory(dir=root) as temp:
            temp_path = Path(temp) / "new.json"
            temp_path.write_bytes(encode(state))
            os.replace(temp_path, path)
        return state
