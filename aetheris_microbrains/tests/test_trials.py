from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from aetheris_microbrains.trials import registry as reg, analysis
from aetheris_microbrains.recall.benchmark import paired

ROOT = Path(__file__).resolve().parents[2]


def plan(root, n=1, **kw):
    tasks = []
    for i in range(n):
        (root / f"{i}.txt").write_text(f"task input {i}")
        tasks.append(dict(id=str(i), path=f"{i}.txt", seed=0, family=f"family{i}"))
    spec = dict(
        name="trial",
        lane="confirmation",
        hypothesis="better recall",
        baseline="v1",
        recall="v2",
        environment="test",
        scorer=reg.SCORER,
        min_effect=0.1,
        tokens=400,
        time_ms=2000,
        cutoff=int(time.time()) - 10,
        tasks=tasks,
    )
    return {**spec, **kw}


def recorder():
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.recorder import Recorder

    return Recorder


def evidence(root, pid, *, change=None, omit=False, resume=False):
    registered = reg.explain(root, pid)["registration"]
    for arm in reg.ARMS:
        with recorder().open(root / "evidence") as rec:
            for task in registered["sealed"]["units"]:
                if omit and arm == "baseline":
                    continue
                params = dict(
                    status="complete",
                    success=arm == "recall",
                    critical=False,
                    scope_violation=False,
                    tokens=30,
                    ms=5,
                )
                if change and arm == "recall":
                    params.update(change)
                reg.record_arm(rec, registered, task, arm, **params)
    path = root / "evidence" / "events.jsonl"
    return [dict(run="evidence", run_id=rec.run_id, head=reg.digest(path.read_bytes()))]


def test_label_only():
    rows = [
        dict(
            id=str(i),
            family=str(i),
            seed=1,
            baseline=False,
            recall=True,
            baseline_tokens=0,
            recall_tokens=0,
            critical=False,
            scope_violation=False,
        )
        for i in range(30)
    ]
    assert not paired(rows)["verified"] and not paired(rows)["review_candidate"]


def test_freeze(tmp_path):
    p = plan(tmp_path, 2)
    p["tasks"][1]["path"] = "0.txt"
    with pytest.raises(ValueError):
        reg.register(tmp_path, p)
    p["tasks"][1]["seed"] = 2
    with pytest.raises(ValueError):
        reg.register(tmp_path, p)
    p["tasks"][1]["family"] = "family0"
    a = reg.register(tmp_path, p)
    assert a == reg.register(tmp_path, p)
    with pytest.raises(ValueError):
        reg.register(tmp_path, dict(p, name="other"))
    with pytest.raises(ValueError):
        reg.register(tmp_path, dict(p, scorer="other"))
    with pytest.raises(ValueError):
        reg.decide(tmp_path, "unknown", [])
    (tmp_path / "0.txt").write_text("changed")
    with pytest.raises(ValueError):
        reg.decide(tmp_path, a["plan_id"], [])


def test_lanes_and_concurrency(tmp_path):
    p = plan(tmp_path, lane="release")
    with pytest.raises(ValueError):
        reg.register(tmp_path, p)
    p["lane"] = "development"
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = list(
            pool.map(
                lambda name: reg.register(tmp_path, dict(p, name=name)), ["a", "b"]
            )
        )
    assert all(reg.explain(tmp_path, v["plan_id"]) for v in (a, b))
    with pytest.raises(ValueError):
        reg.register(tmp_path, dict(p, lane="release"), release=True)


def test_minimal_processes(tmp_path):
    p = plan(tmp_path, lane="development")
    procs = []
    for i in range(2):
        file = tmp_path / f"{i}.json"
        file.write_text(json.dumps(dict(p, name=str(i))))
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-S",
                    "-m",
                    "aetheris_microbrains.cli",
                    "lab",
                    "trial",
                    "register",
                    "--workspace",
                    str(tmp_path),
                    "--plan",
                    file.name,
                ],
                cwd=ROOT,
            )
        )
    assert [proc.wait(timeout=60) for proc in procs] == [0, 0]
    with reg.ledger(tmp_path) as (db, _):
        assert db.execute("select count(*) from plans").fetchone()[0] == 2


def test_rebuild_and_tamper(tmp_path):
    pid = reg.register(tmp_path, plan(tmp_path))["plan_id"]
    result = reg.decide(tmp_path, pid, [])
    assert result["verdict"] == "INCONCLUSIVE" and len(result["missing"]) == 2
    folder = tmp_path / ".aetheris" / "trials"
    (folder / "trials.db").unlink()
    assert reg.explain(tmp_path, pid)["decision"]["report"] == result
    next((folder / "receipts").glob("*.json")).write_bytes(b"{}")
    with pytest.raises(ValueError):
        reg.explain(tmp_path, pid)


def test_registered_trial(tmp_path):
    pid = reg.register(tmp_path, plan(tmp_path, 30))["plan_id"]
    cases = evidence(tmp_path, pid)
    file = tmp_path / "cases.jsonl"
    file.write_text(json.dumps(cases[0]))
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "aetheris_microbrains.cli",
            "recall",
            "trial",
            "--workspace",
            str(tmp_path),
            "--plan-id",
            pid,
            "--cases",
            file.name,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    stats = json.loads(result.stdout)
    assert stats["verified"] and stats["review_candidate"] and stats["attempted"] == 60
    assert reg.decide(tmp_path, pid, cases) == stats
    assert stats["cost"]["recall"]["tokens"] == 900
    with pytest.raises(ValueError):
        reg.decide(tmp_path, pid, [])
    next((tmp_path / "evidence" / "blobs").glob("*/*")).write_bytes(b"tamper")
    with pytest.raises(ValueError):
        reg.decide(tmp_path, pid, cases)


@pytest.mark.parametrize(
    "change,verdict",
    [
        ({"critical": True}, "BLOCKED"),
        ({"tokens": 401}, "BLOCKED"),
        ({"ms": 2001}, "BLOCKED"),
        ({"status": "stale", "success": False}, "INCONCLUSIVE"),
    ],
)
def test_accounting(tmp_path, change, verdict):
    pid = reg.register(tmp_path, plan(tmp_path))["plan_id"]
    cases = evidence(tmp_path, pid, change=change)
    assert reg.decide(tmp_path, pid, cases)["verdict"] == verdict


def test_concurrent_close(tmp_path):
    pid = reg.register(tmp_path, plan(tmp_path))["plan_id"]
    cases = evidence(tmp_path, pid, omit=True)
    with pytest.raises(ValueError):
        reg.decide(tmp_path, pid, cases + cases)

    def close(batch):
        try:
            return reg.decide(tmp_path, pid, batch)["verdict"]
        except ValueError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(close, [cases, []])) == ["INCONCLUSIVE", "conflict"]


def test_priorities_and_sweep():
    data = dict(
        prerequisites={"x": ["y", "z"], "y": ["z"], "z": []},
        tasks=[
            dict(id="1", capability="x", failed=True, tokens=20, critical=True),
            dict(id="2", capability="z", failed=True, tokens=30, critical=False),
        ],
    )
    result = analysis.priorities(data)
    assert result["missing"] == ["y"] and result["mandatory"] == ["1"]
    assert result["ranked"][0]["demand"] == 2
    data["prerequisites"]["z"] = ["x"]
    with pytest.raises(ValueError):
        analysis.priorities(data)
    corpus = (ROOT / "docs/RECALL_CASES.jsonl").read_bytes()
    assert not analysis.sweep(corpus, [100, 200])["recommendation"]
    with pytest.raises(ValueError):
        analysis.sweep(corpus, [0, 100])


def test_rehearsal(tmp_path):
    pid = reg.register(tmp_path, plan(tmp_path))["plan_id"]
    reg.decide(tmp_path, pid, evidence(tmp_path, pid))
    with recorder().open(tmp_path / "checks") as rec:
        for name in analysis.CHECKS:
            ref = rec.blob(
                reg.encode(
                    dict(
                        plan_id=pid,
                        revision="v2",
                        check=name,
                        passed=name != "rollback",
                        cases=1,
                    )
                )
            )
            rec.record(
                reg.EventKind.EVAL_RESULT,
                dict(suite="regression-v1", check=name),
                refs=[ref],
                actor=reg.Actor.JUDGE,
            )
    result = analysis.rehearse(tmp_path, pid, "checks")
    assert result["safety"] == "BLOCKED" and not result["recommend_review"]


def test_interrupted_receipt(tmp_path, monkeypatch):
    p = plan(tmp_path)

    def interrupt(*args):
        raise OSError("interrupted")

    with monkeypatch.context() as m:
        m.setattr(reg.os, "replace", interrupt)
        with pytest.raises(OSError):
            reg.register(tmp_path, p)
    pid = reg.register(tmp_path, p)["plan_id"]
    monkeypatch.setattr(reg, "scoring_revision", lambda: "different")
    with pytest.raises(ValueError, match="scoring implementation changed"):
        reg.decide(tmp_path, pid, [])
    assert not reg.explain(tmp_path, pid)["decision"]


def test_binding_and_frozen_head(tmp_path, monkeypatch):
    pid = reg.register(tmp_path, plan(tmp_path))["plan_id"]
    real = reg.bindings

    def swapped(registration, task, arm):
        return real(registration, task, "baseline" if arm == "recall" else "recall")

    with monkeypatch.context() as m:
        m.setattr(reg, "bindings", swapped)
        cases = evidence(tmp_path, pid)
    with pytest.raises(ValueError, match="binding"):
        reg.decide(tmp_path, pid, cases)
    assert not reg.explain(tmp_path, pid)["decision"]
