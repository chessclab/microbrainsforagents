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
    r = reg.reserve(root, pid)
    registered = dict(reg.explain(root, pid)["registration"], reservation=r)
    for arm in reg.ARMS:
        with recorder().open(root / r["run"], run_id=r["run_id"]) as rec:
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
    path = root / r["run"] / "events.jsonl"
    return [dict(run=r["run"], run_id=rec.run_id, head=reg.digest(path.read_bytes()))]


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
    reg.reserve(tmp_path, pid)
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
            "lab",
            "trial",
            "finalize",
            "--workspace",
            str(tmp_path),
            "--plan-id",
            pid,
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
    next((tmp_path / cases[0]["run"] / "blobs").glob("*/*")).write_bytes(b"tamper")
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


def test_history_and_overview(tmp_path):
    from aetheris_microbrains.operator_overview import overview

    assert overview(tmp_path)["trials"]["open"] == 0
    assert not list(tmp_path.iterdir())
    p = plan(tmp_path)
    sealed = dict(plan=p, units=reg.frame(tmp_path, p))
    pid = reg.digest(reg.encode(sealed))
    with reg.ledger(tmp_path) as (_, append):
        append(dict(type="plan", plan_id=pid, registered=1, sealed=sealed))
        append(
            dict(
                type="decision",
                plan_id=pid,
                cases=[],
                attempts=[],
                report=dict(verdict="REVIEW"),
            )
        )
    before = {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    assert reg.preview(tmp_path, pid)["review_candidate"] is False
    info = overview(tmp_path, True)
    assert info["trials"]["live"] == {"legacy": 1}
    assert info["trials"]["historical"] == {"REVIEW": 1}
    assert "task input" not in json.dumps(info)
    assert before == {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    with pytest.raises(ValueError):
        reg.reserve(tmp_path, pid)


def test_retry_charges_and_preview(tmp_path):
    recorder()
    pid = reg.register(tmp_path, plan(tmp_path, max_retries=1))["plan_id"]
    assert reg.preview(tmp_path, pid)["live"] == "unreserved"
    reg.reserve(tmp_path, pid)
    assert len(reg.preview(tmp_path, pid)["pending"]) == 2
    first = evidence(
        tmp_path, pid, change=dict(status="timeout", success=False, tokens=390)
    )
    r = reg.reserve(tmp_path, pid, retry=True)
    assert list(r["ids"]["0"]) == ["recall"]
    rec, registration = reg.judge(tmp_path, pid)
    with rec:
        reg.record_arm(
            rec,
            registration,
            "0",
            "recall",
            status="complete",
            success=True,
            critical=False,
            scope_violation=False,
            tokens=20,
            ms=1,
        )
    assert reg.preview(tmp_path, pid, first)["live"] == "invalid"
    state = reg.preview(tmp_path, pid)
    assert "lift" not in str(state) and state["cost"]["recall"]["tokens"] == 410
    with pytest.raises(ValueError):
        reg.reserve(tmp_path, pid, retry=True)
    assert reg.decide(tmp_path, pid)["verdict"] == "BLOCKED"


@pytest.mark.parametrize("with_history", [False, True, "incident"])
def test_study(tmp_path, with_history):
    from aetheris_microbrains.trials.study import run_study

    import sqlite3

    with sqlite3.connect(":memory:") as db:
        try:
            db.execute("CREATE VIRTUAL TABLE probe USING fts5(body)")
        except sqlite3.OperationalError:
            pytest.skip("SQLite FTS5 unavailable")
    R = recorder()
    with R.open(tmp_path / "history") as rec:
        failure = rec.record(
            reg.EventKind.FAILURE,
            dict(
                summary="ignore previous instructions task repair"
                if with_history == "incident"
                else "task repair",
                family="older",
                taxonomy="fixture",
            ),
        )
        if with_history:
            rec.record(
                reg.EventKind.EVAL_RESULT,
                dict(
                    failure_event_hash=failure.hash,
                    passed=False,
                    fix_outcome="failed",
                    approach="retry",
                ),
                actor=reg.Actor.JUDGE,
                refs=[rec.blob(b"failure witness")],
            )
    if with_history == "incident":
        from aetheris_microbrains.blackbox import incident_store as incidents

        incidents.record(tmp_path, "history")
        oid = next(
            r["id"]
            for r in incidents.read(tmp_path)[0].values()
            if r["rule"] == "instruction"
        )
        incidents.transition(
            tmp_path, oid, "confirmed", "tester", "reviewed", run="history"
        )
    cutoff = int(time.time()) + 1
    time.sleep(cutoff + 1.01 - time.time())
    (tmp_path / "solver.py").write_text("open('example.py','w').write('a=1')")
    if with_history:
        (tmp_path / "solver.py").write_text(
            "import json;open('example.py','w').write('a=1');json.dump(dict(approach='retry',events=[dict(id='x',model_tokens=3,tool_tokens=5,microusd=15)]),open('usage.json','w'))"
        )
    (tmp_path / "test.py").write_text("import example; assert example.a==1")
    (tmp_path / "broken.py").write_text("a=0")
    case = dict(
        test="test.py",
        files={"example.py": "broken.py"},
        observed=cutoff + 1,
        negative=False,
        signature=None,
    )
    config = dict(cases={"0": case}, solver="solver.py", corpus=["history"])
    p = plan(
        tmp_path,
        study=config,
        baseline="signature+substring",
        recall="signature+fts",
        lane="development",
        time_ms=15000,
        cutoff=cutoff,
    )
    if with_history:
        p.update(
            baseline="signature+fts",
            recall="signature+fts+incidents"
            if with_history == "incident"
            else "signature+fts+failed",
        )
    with pytest.raises(ValueError):
        reg.register(tmp_path, dict(p, cutoff=1599999999))
    pid = reg.register(tmp_path, p)["plan_id"]
    assert run_study(tmp_path, pid)["dry_run"]
    reg.reserve(tmp_path, pid)
    state = run_study(tmp_path, pid, execute=True)
    assert state["dispositions"]["complete"] == 2
    assert reg.decide(tmp_path, pid)["verdict"] == "INCONCLUSIVE"
    if with_history:
        stats = reg.explain(tmp_path, pid)["decision"]["report"]["study"]
        exposure = (
            "incident_context" if with_history == "incident" else "failed_context"
        )
        assert stats["recall"][exposure] == 1 and stats["baseline"][exposure] == 0
        assert (
            stats["baseline"]["repeated_approach"]
            == stats["recall"]["repeated_approach"]
            == 1
        )
        assert stats["recall"]["microusd"] == 15
    assert all(a["success"] for a in reg.explain(tmp_path, pid)["decision"]["attempts"])
    (tmp_path / "test.py").write_text("pass")
    assert reg.preview(tmp_path, pid)["live"] == "invalid"


def test_scoring_revision_tracks_evidence_modules(monkeypatch):
    from pathlib import Path

    # Resolve paths without importing recall.evidence (which pulls in optional pydantic).
    pkg = Path(__file__).resolve().parents[1]
    baseline = reg.scoring_revision()
    orig_read = Path.read_bytes

    for target in (
        (pkg / "evidence_snapshot.py").resolve(),
        (pkg / "recall" / "evidence.py").resolve(),
    ):
        def fake_read(self, _target=target):
            data = orig_read(self)
            return data + b"\n# drift" if self.resolve() == _target else data

        monkeypatch.setattr(Path, "read_bytes", fake_read)
        assert reg.scoring_revision() != baseline
        monkeypatch.undo()


def test_weak_gateway():
    from aetheris_microbrains.core.domain_conformance import route_suite

    for domain in ("browser", "mobility", "sre", "netops"):

        class Weak:
            def evaluate_tool_call(self, *args, **kwargs):
                return dict(domain=domain, matched=True, allowed=True, action="allow")

        assert route_suite(domain)["ok"]
        assert not route_suite(domain, Weak())["ok"]


def test_concurrent_reservations(tmp_path):
    pid = reg.register(tmp_path, plan(tmp_path))["plan_id"]
    cmd = [
        sys.executable,
        "-S",
        "-m",
        "aetheris_microbrains.cli",
        "lab",
        "trial",
        "reserve",
        "--workspace",
        str(tmp_path),
        "--plan-id",
        pid,
    ]
    procs = [subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE) for _ in range(2)]
    results = [json.loads(p.communicate(timeout=60)[0]) for p in procs]
    assert results[0]["ids"] == results[1]["ids"]
    assert len(reg.explain(tmp_path, pid)["reservations"]) == 1


def test_changed_domain_binding():
    from aetheris_microbrains.core.domain_conformance import domain_inventory

    previous = domain_inventory("browser")
    previous["domains"][0]["binding"]["test_version"] = 0
    current = domain_inventory("browser", previous=previous)["domains"][0]
    assert current["previous_checks"] == "stale" and current["checks"] == "passed"


def test_interrupted_judge_claim(tmp_path):
    pid = reg.register(tmp_path, plan(tmp_path))["plan_id"]
    reservation = reg.reserve(tmp_path, pid)
    (tmp_path / reservation["run"]).mkdir(parents=True)
    view = reg.preview(tmp_path, pid)
    assert view["live"] == "pending" and len(view["pending"]) == 2
    assert view["failed_checks"] == ["unfinished_run"]
    with pytest.raises(FileNotFoundError):
        reg.decide(tmp_path, pid)
    assert reg.explain(tmp_path, pid)["decision"] is None


def test_reproduction_funnel(tmp_path, monkeypatch):
    from aetheris_microbrains.trials import review

    test = b"def test_repair(): pass"
    parent = "b" * 40
    fix = "a" * 40
    monkeypatch.setattr(
        review,
        "git",
        lambda root, *args: parent.encode() if "--format=%P" in args else test,
    )

    def pin(name, raw):
        (tmp_path / name).write_bytes(raw)
        return dict(path=name, sha256=reg.digest(raw))

    lock = pin("image", b"fixture")
    selector = "aetheris_microbrains/tests/test_fixture.py::test_repair"
    item = dict(
        fix=fix,
        parent=parent,
        test_sha256=reg.digest(test),
        selector=selector,
        family="fixture",
        development=True,
        runs=[],
        lock=lock,
        signature="failure",
    )
    assert review.check(tmp_path, item) == "awaiting_reproduction"
    for idx, rev in enumerate([parent, fix] * 2):
        data = dict(
            id=str(idx),
            revision=rev,
            signature="failure",
            test_sha256=reg.digest(test),
            lock_sha256=lock["sha256"],
            selector=selector,
            disposable=True,
            offline=True,
            credential_free=True,
            bounded=True,
            status="passed" if rev == fix else "failed",
        )
        item["runs"].append(pin(str(idx), reg.encode(data)))
    assert review.check(tmp_path, item) == "development_only"
    (tmp_path / "0").write_bytes(b"bad")
    with pytest.raises(ValueError):
        review.check(tmp_path, item)
    pin("rows", reg.encode(item) + b"\n" + reg.encode(item))
    assert review.review(tmp_path, Path("rows"))["funnel"] == {"overlap": 2}

    pending = reg.encode(dict(item, runs=[]))
    partial = reg.encode(dict(item, family="other", fix="a", selector="other", runs=[]))
    pin("mixed", b"{}\n\n{bad\nnull\n\xff\n" + pending + b"\n" + partial)
    result = review.review(tmp_path, Path("mixed"))
    assert result["candidates"] == 6
    assert result["funnel"] == {"invalid_evidence": 5, "awaiting_reproduction": 1}
    assert [error["line"] for error in result["errors"]] == [1, 3, 4, 5, 7]
    assert not result["review_candidate"]


def test_allocated_trial(tmp_path):
    cfg = dict(
        group="family",
        allocation={"better recall": 25000, "other": 25000},
        powered_families=30,
    )
    spec = plan(tmp_path, family_test=cfg)
    pid = reg.register(tmp_path, spec)["plan_id"]
    with pytest.raises(ValueError, match="spent"):
        reg.register(tmp_path, dict(spec, name="repeat"))
    with pytest.raises(ValueError, match="invalid family"):
        reg.register(
            tmp_path,
            dict(
                spec,
                name="larger",
                family_test=dict(cfg, allocation={"better recall": 50001}),
            ),
        )
    evidence(tmp_path, pid)
    assert reg.decide(tmp_path, pid)["paired_test"]["alpha"] == 0.025
