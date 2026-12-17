from copy import deepcopy
import json

import numpy as np
import pytest

from aetheris_microbrains.blackbox.judge.prediction import score_run
from aetheris_microbrains.blackbox.log import EventLog
from aetheris_microbrains.world import evidence as ev, registry, simulation as sim
from aetheris_microbrains.world.cli import gap, main
from aetheris_microbrains.world.experiment import SampledRollout
from aetheris_microbrains.world.models.ensemble import (
    EnsembleConfig,
    ProbabilisticEnsemble,
)

CFG = EnsembleConfig(epochs=3, members=2, hidden=8)


def fitted(rows):
    model = ProbabilisticEnsemble(CFG)
    model.fit([t for r in rows for t in r.episode.transitions])
    return model


def test_chain(tmp_path):
    rows = [sim.toy(i, 5) for i in range(13, 16)]
    run = tmp_path / "run"
    uid = ev.export(run, rows, raw=True, model=fitted(rows))
    file = run / "events.jsonl"
    raw = file.read_bytes()
    assert EventLog(file).verify() == 17
    assert score_run(run).pairs == 15
    assert ev.restore(run) == (uid, rows)
    assert ev.export(tmp_path / "another", rows) != uid
    with pytest.raises(ValueError):
        ev.restore(tmp_path / "another")
    with pytest.raises(FileExistsError):
        ev.export(run, rows)
    assert file.read_bytes() == raw
    for bad in (
        raw.replace(b'"step":', b'"extra":', 1),
        b"\n".join(raw.splitlines()[:-1]),
    ):
        assert bad != raw
        file.write_bytes(bad)
        with pytest.raises(ValueError):
            ev.restore(run)
    file.write_bytes(raw)
    next((run / "blobs").glob("*/*")).write_bytes(b"{}")
    with pytest.raises(ValueError):
        ev.restore(run)


@pytest.mark.parametrize(
    "change",
    [
        "step",
        "requested",
        "missing",
        "clock",
        "width",
        "nan",
        "terminal",
        "discontinuity",
    ],
)
def test_invalid(change):
    row = sim.toy(0, 5)
    t = row.episode.transitions[1]
    if change == "step":
        t.info["step"] = 0
    if change == "requested":
        t.info["applied"] = "requested"
    if change == "missing":
        t.info.clear()
    if change == "clock":
        t.info["time"] = 0
    if change == "width":
        t.action.vector.append(0.0)
    if change == "nan":
        t.reward = float("nan")
    if change == "terminal":
        t.truncated = True
    if change == "discontinuity":
        t.obs.vector[0] += 1
    with pytest.raises(ValueError):
        ev.Record.model_validate(row.model_dump(), strict=True)


def test_adjacent(tmp_path):
    c = sim.toy(1, 2).contract
    data = [
        dict(
            episode_index=1,
            frame_index=i,
            timestamp=i,
            action=[0.0, 0.0],
            episode_end=i == 4,
            **{"observation.state": [float(i)] * 4},
        )
        for i in range(5)
    ]
    path = tmp_path / "rows.jsonl"

    def ingest():
        path.write_text("\n".join(map(json.dumps, data)))
        return ev.adjacent(path, c, 3, "sample")

    with pytest.raises(ValueError):
        ingest()
    for row in data:
        row["applied"] = c.semantics
    r = ingest()
    assert r.count == 4
    assert all(
        t.reward is t.terminated is t.truncated is None for t in r.episode.transitions
    )
    assert np.isfinite(fitted([r]).nll(r.episode.transitions))
    data[-1]["episode_end"] = False
    with pytest.raises(ValueError):
        ingest()


def test_split(tmp_path):
    path = sim.fixtures(tmp_path / "data", "toy", 2, 12, "analytical")
    _, _, groups = ev.load_split(path)
    groups["train"][0].episode.seed = groups["evaluation"][0].episode.seed
    with pytest.raises(ValueError):
        ev.save_split(tmp_path / "other", groups)
    (path.parent / "train.jsonl").write_bytes(b"")
    with pytest.raises(ValueError):
        ev.load_split(path)


def test_lab(tmp_path):
    path = sim.fixtures(tmp_path / "data", "toy", 2, 12, "analytical")
    key = registry.train(tmp_path, path, CFG)
    report = registry.evaluate_candidate(tmp_path, key, path)
    assert not report["eligible"]
    run_dir = tmp_path / "runs" / report["run"]
    from aetheris_microbrains.blackbox.consolidate import consolidate_run
    from aetheris_microbrains.blackbox.events import EventKind
    from aetheris_microbrains.blackbox.failuredb import FailureDB
    from aetheris_microbrains.blackbox.store import Index

    failure_events = [
        ev_item
        for ev_item in EventLog(run_dir / "events.jsonl").iter_events()
        if ev_item.kind == EventKind.FAILURE
    ]
    assert len(failure_events) == 1
    assert failure_events[0].payload["candidate"] == key

    # Consolidating the same run repeatedly must not duplicate into an 'unknown' entry
    consolidate_run(run_dir)
    consolidate_run(run_dir)
    with Index(run_dir / "index.db") as idx:
        fdb = FailureDB(idx)
        all_records = fdb.all()
        assert len(all_records) == 1
        assert all_records[0].count == 1
        matches = fdb.search(key)
        assert len(matches) == 1
        assert matches[0].taxonomy == "world.insufficient_evidence"
        assert matches[0].summary
        assert matches[0].detail["candidate"] == key
        assert matches[0].detail["split"] == report["split"]
    assert report["horizons"]["10"]["linear"]["windows"] == 6
    assert report["termination_count"] == 24 and report["positives"] == 0
    assert set(report["paired95"]) == {"linear", "persistence"}
    with pytest.raises(ValueError):
        registry.move(tmp_path, key, path, 0)
    assert not (tmp_path / "current.json").exists()
    assert (
        main(["compare", "--candidate", str(tmp_path / key), "--manifest", str(path)])
        == 0
    )
    split, c, g = ev.load_split(path)
    model, _ = registry.read(tmp_path, key, split)
    trial = sim.planning_trial(model, [1], steps=2)
    assert trial["failures"] == 0 and len(trial["rows"]) == 8
    test = g["evaluation"]
    assert not gap(model, c, test, test)["available"]
    measured = deepcopy(g["train"])
    for row in measured:
        row.contract.semantics = "confirmed_applied"
        for t in row.episode.transitions:
            t.info["applied"] = "confirmed_applied"
    assert gap(model, c, test, measured)["available"]
    measured[0].contract.units[0] = "cm"
    assert not gap(model, c, test, measured)["available"]


def test_rehearsal(tmp_path, monkeypatch):
    path = sim.fixtures(tmp_path / "data", "toy", 10, 12, "analytical")
    a = registry.train(tmp_path, path, CFG)
    b = registry.train(tmp_path, path, CFG, parent=a)
    original = registry.compare

    def controlled(*args):
        report = original(*args)
        for k in report["paired95"]:
            report["horizons"]["10"][k]["episode_rmse"] = [
                v + 1 for v in report["horizons"]["10"]["ensemble"]["episode_rmse"]
            ]
            from aetheris_microbrains.world.stats import paired_bootstrap_ci

            report["paired95"][k] = paired_bootstrap_ci(
                [
                    x - (x + 1)
                    for x in report["horizons"]["10"]["ensemble"]["episode_rmse"]
                ]
            )
        return report

    monkeypatch.setattr(registry, "compare", controlled)
    assert registry.move(tmp_path, a, path, 0)["generation"] == 1
    with pytest.raises(ValueError):
        registry.move(tmp_path, b, path, 0)
    with monkeypatch.context() as m:
        m.setattr(registry.os, "replace", lambda *a: (_ for _ in ()).throw(OSError()))
        with pytest.raises(OSError):
            registry.move(tmp_path, b, path, 1)
    assert registry.current(tmp_path)["candidate"] == a
    assert registry.move(tmp_path, b, path, 1)["candidate"] == b
    report = registry.evaluate_candidate(tmp_path, b, path)
    assert report["eligible"]
    for field, value in (
        ("termination_ece", float("nan")),
        ("positives", -1),
        ("paired95", {}),
    ):
        assert not registry.eligible({**report, field: value}, True)
    report["paired95"]["linear"] = (-1.0, -2.0, 0.1)
    assert not registry.eligible(report, True)
    assert registry.move(tmp_path, a, path, 2, rollback=True)["generation"] == 3
    (tmp_path / b / "weights.npz").write_bytes(b"bad")
    with pytest.raises(ValueError):
        registry.move(tmp_path, b, path, 3)
    assert registry.current(tmp_path)["candidate"] == a


def test_robotics(tmp_path):
    r = sim.collect("panda", steps=30)
    raw = ev.encode(r.model_dump())
    model = fitted([r])
    t = r.episode.transitions[0]
    adapter = SampledRollout(model, r.contract)
    mean, sd = adapter.rollout(t.obs.vector, [t.action.vector] * 3)
    assert mean.shape == sd.shape == (4, 14)
    assert np.all(sd[0] == 0) and np.all(sd[1] > 0)
    assert sim.shadow(None, [r])["counters"]["unsupported"] == 30
    assert sim.shadow(object(), [r])["counters"]["failed"] > 0
    assert sim.shadow(model, [r], timeout_s=0)["counters"]["abstained"] > 0
    result = sim.shadow(model, [r])
    counts = result["counters"]
    assert counts["evaluated"] + counts["stale"] == 30
    assert "ensemble" in result["panda"][0]
    assert ev.encode(r.model_dump()) == raw
    go = sim.collect("go2")
    first = go.episode.transitions[0]
    assert first.info["filtered"] == first.action.vector
    assert {"target", "nominal", "filtered"} <= first.info.keys()
    replay = sim.go2_comparison(go)
    assert replay["first_difference"]["tick"] == 21
    assert (
        replay["action_differences"] == 29
        and replay["intervention_disagreements"] == 23
    )
    other = sim.collect("go2", guarded=False)
    assert first.obs == other.episode.transitions[0].obs
    report = sim.hil.run_hil_benchmark(
        "go2", backend="analytical_fallback", stack_log=str(tmp_path / "log")
    )
    assert (
        report["robots"]["unitree_go2"]["stack_comparison"]["first_difference"]["tick"]
        == 21
    )
