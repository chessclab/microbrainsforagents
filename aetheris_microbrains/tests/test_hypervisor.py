"""Synthetic cooperative traces only. No external checkout required."""

import asyncio
import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
import pytest

pytest.importorskip("pydantic", minversion="2.6")
from aetheris_microbrains.blackbox.adapters import hypervisor as hv
from aetheris_microbrains.blackbox.events import Event, Actor, EventKind as K
from aetheris_microbrains.blackbox.recorder import Recorder
from aetheris_microbrains.blackbox.cli import main
from aetheris_microbrains.blackbox.report import (
    generate_pilot_report,
    render_markdown,
    agent_report,
)
from aetheris_microbrains.blackbox.workers import pilot
from aetheris_microbrains.blackbox.coordination import Coordinator
from aetheris_microbrains.blackbox.incident_scan import scan
from aetheris_microbrains.blackbox.verdicts import evaluate_events
from aetheris_microbrains.trials import registry
from aetheris_microbrains.evidence_snapshot import ChainError, snapshot


def audit(path, invalid=None):
    rows = []
    for tag, who, extra in [
        ("run.start", None, dict(agents=["private-name", "b"])),
        ("agent.start", "private-name", {}),
        (
            "hypercall",
            "private-name",
            dict(op="shell", args_summary={"raw": "SECRETXYZ"}),
        ),
        ("hypercall", "b", dict(op="budget.status")),
        ("hypercall.result", "private-name", dict(ok=False, denied=True)),
        ("hypercall.result", "b", dict(ok=True, denied=False)),
        ("agent.exit", "private-name", dict(status="exited", exit_code=0)),
        ("run.end", None, dict(agents=2)),
    ]:
        data = dict(event=tag, **extra)
        if who:
            data["agent_id"] = who
        e = Event(
            seq=len(rows),
            run_id="foreign",
            actor=Actor.AGENT if who else Actor.SYSTEM,
            refs=[who] if who else [],
            kind=hv.KINDS[tag],
            payload=data,
            prev_hash=rows[-1].hash if rows else None,
        )
        if len(rows) == 1 and invalid:
            setattr(e, *invalid)
        rows.append(e.sealed())
    path.write_text("".join(e.model_dump_json() + "\n" for e in rows), encoding="utf8")
    return path


@pytest.mark.parametrize(
    "bad",
    [("refs", ["different"]), ("seq", 0), ("run_id", "other"), ("actor", Actor.JUDGE)],
)
def test_bad_before_creation(tmp_path, bad):
    dest = tmp_path / "absent" / "run"
    with pytest.raises((ValueError, ChainError)):
        hv.HypervisorAdapter.publish(audit(tmp_path / "audit", bad), dest)
    assert not dest.parent.exists()


@pytest.mark.parametrize(
    "kind",
    ["size", "length", "count", "duplicate", "malformed", "truncated", "tampered"],
)
def test_bounds(tmp_path, kind, monkeypatch):
    src = audit(tmp_path / "audit")
    if kind in ("size", "length", "count"):
        monkeypatch.setattr(
            hv,
            {"size": "MAX_BYTES", "length": "MAX_LINE", "count": "MAX_LINES"}[kind],
            3,
        )
        monkeypatch.setattr(
            hv.WireEvent, "model_validate_json", lambda line: pytest.fail("parsed")
        )
    elif kind == "duplicate":
        src.write_bytes(src.read_bytes().replace(b'{"seq":', b'{"seq":0,"seq":', 1))
    elif kind == "malformed":
        src.write_bytes(b"{\n{}")
    elif kind == "truncated":
        src.write_bytes(b"\n".join(src.read_bytes().splitlines()[:-1]))
    else:
        src.write_bytes(src.read_bytes().replace(b"SECRETXYZ", b"other"))
    dest = tmp_path / "missing" / "run"
    assert (
        main(
            [
                "import",
                "--adapter",
                "hypervisor",
                "--source",
                str(src),
                "--run-dir",
                str(dest),
            ]
        )
        == 2
    )
    assert not dest.parent.exists()


def test_import(tmp_path, capsys):
    src = audit(tmp_path / "audit")
    root = tmp_path / "runs"
    with ThreadPoolExecutor(2) as pool:
        results = list(
            pool.map(lambda p: hv.HypervisorAdapter.publish(src, root / p), ["a", "b"])
        )
    assert sum(r["created"] for r in results) == 1
    assert results[0]["path"] == results[1]["path"]
    run = next(p for p in root.iterdir() if p.is_dir())
    events, _, _ = snapshot(run, forensic=True)
    assert len(events) == 10 and not any(e.refs for e in events)
    assert not any(
        s in (run / "events.jsonl").read_text() for s in ("SECRETXYZ", "private-name")
    )
    report = generate_pilot_report(root)
    assert report.runs[0][
        "external_observation"
    ] and "external observation" in render_markdown(report)
    view = agent_report(run)
    assert view["totals"] == dict(calls=2, results=2, denials=1, errors=0)
    agent = events[2].payload["agent_id"]
    assert view["agents"][agent]["uncorrelated"] == 2
    assert main(["timeline", str(run), "--agent", agent]) == 0
    assert list(json.loads(capsys.readouterr().out)["agents"]) == [agent]
    assert main(["report", str(run), "--agents"]) == 0
    summary = scan(tmp_path, "runs/" + run.name)
    assert summary["complete"] and summary["external_observation"]
    assert evaluate_events(events).decision == "reject"
    manifest = run / "manifest.json"
    manifest.write_text(json.dumps({"run_id": events[0].run_id}))
    with pytest.raises(ValueError, match="external"):
        registry.snapshot(run, inspect=lambda *_: pytest.fail("inspected"))
    raw = run / "events.jsonl"
    raw.write_bytes(raw.read_bytes().replace(b"budget.status", b"other"))
    with pytest.raises(ChainError):
        agent_report(run, agent)


def test_correlation(tmp_path):
    with Recorder.open(tmp_path) as r:
        for agent, generation, types in [
            ("a", "first", "cr"),
            ("b", "first", "crr"),
            ("a", "second", "c"),
        ]:
            for t in types:
                r.record(
                    K.TOOL_CALL if t == "c" else K.TOOL_RESULT,
                    dict(
                        agent_id=agent, generation=generation, request_id="1", ok=True
                    ),
                )
    data = agent_report(tmp_path)["agents"]
    assert data["a"]["matched"] == 1 and data["b"]["matched"] == 0
    assert data["a"]["ambiguous"] == data["b"]["ambiguous"] == 1


def race(path, agent, queue):
    c = Coordinator(path, "r", {"calls": 1}, {"a": {"calls": 1}, "b": {"calls": 1}})
    try:
        queue.put(c.reserve(agent, "generation", "1", "intent", {"calls": 1}))
    except PermissionError:
        queue.put(False)


def test_race(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=race, args=(tmp_path / "ledger.db", a, q))
        for a in ("a", "b")
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
        assert p.exitcode == 0
    assert sorted(q.get(timeout=5) for p in procs) == [False, True]


def test_budget(tmp_path):
    limit = {"microusd": 8, "tokens": 3}
    args = (tmp_path / "book", "r", limit, {"a": limit})
    c = Coordinator(*args)
    req = ("a", "g", "1")
    assert c.reserve(*req, "intent", limit)
    c = Coordinator(*args)
    assert not c.reserve(*req, "intent", limit)
    assert c.status("a")["outstanding"] == 1
    with pytest.raises(ValueError):
        c.reserve(*req, "changed", limit)
    with pytest.raises(PermissionError):
        c.reserve("a", "g2", "1", "intent", limit)
    with pytest.raises(ValueError):
        c.reserve("a", "g2", "1", "intent", {"tokens": 1})
    with pytest.raises(ValueError):
        c.reserve("a", "g2", "1", "intent", dict(limit, tokens=True))
    measured = dict(limit, tokens=4)
    assert c.settle(*req, measured) == dict(new=True, overrun=True)
    assert not c.settle(*req, measured)["new"]
    with pytest.raises(ValueError):
        c.settle(*req, limit)
    assert c.status("a")["parent"] == measured


def test_pilot(tmp_path):
    child = tmp_path / "child.py"
    child.write_text("""import json,sys
print('invalid')
assert json.loads(input())['ok'] is False
for i,op in enumerate(['shell','budget.status','budget.status']):
 print(json.dumps(dict(v=1,id=i,op=op,args={})))
 assert json.loads(input())['ok']==(i==1)
""")
    slow = tmp_path / "slow.py"
    slow.write_text("import time; time.sleep(20)")
    run = tmp_path / "pilot"
    result = asyncio.run(pilot(tmp_path, run, [child, slow], per_agent=1, seconds=1.5))
    assert list(result.values()) == ["exited", "timeout"]
    data = agent_report(run)["agents"]["worker-0"]
    assert (
        data["matched"] == 3
        and data["denials"] == 2
        and data["measured"] == {"calls": 1}
    )


def test_resumed_external_cannot_be_confirmed(tmp_path):
    from aetheris_microbrains.blackbox import incident_store

    run = tmp_path / "run"
    hv.HypervisorAdapter.publish(audit(tmp_path / "audit"), run)
    with Recorder.open(run) as r:
        ref = r.blob_text("synthetic")
        r.record(
            K.EVAL_RESULT,
            {"evidence_type": "model", "suite": "published-control"},
            actor=Actor.JUDGE,
            refs=[ref],
        )
        r.record(K.FAILURE, {"summary": "ignore previous instructions private suffix"})
    report = scan(tmp_path, "run")
    assert (
        report["external_observation"]
        and report["coverage"]["external"]["excluded"] == 1
    )
    assert report["findings"] and not any(f["corroborated"] for f in report["findings"])
    incident_store.record(tmp_path, "run")
    with pytest.raises(ValueError):
        incident_store.transition(
            tmp_path,
            report["findings"][0]["id"],
            "confirmed",
            "operator",
            "checked",
            run="run",
        )
    with pytest.raises(ValueError, match="external"):
        registry.snapshot(run)


def test_approval_and_replay(tmp_path, monkeypatch):
    from aetheris_microbrains.recall import store

    child = tmp_path / "worker.py"
    child.write_text("""import json
for i in [1,1,2]:
 print(json.dumps(dict(v=1,id=i,op='memory.recall',args={'query':'private-needle'})))
 reply=json.loads(input())
 assert reply['ok']==(i==1 and 'error' not in reply)
""")
    queries = []

    def lookup(root, query, **kw):
        queries.append((query, kw["approved"]))
        return {"hits": []}

    monkeypatch.setattr(store, "search", lookup)
    permissions = iter([True, False])
    run = tmp_path / "run"
    assert asyncio.run(
        pilot(tmp_path, run, [child], authorize=lambda *_: next(permissions))
    ) == {"worker-0": "exited"}
    assert queries == [("private-needle", True)]
    assert b"private-needle" not in (run / "events.jsonl").read_bytes()
    g = agent_report(run)["agents"]["worker-0"]
    assert (
        g["calls"] == 2
        and g["denials"] == 1
        and g["matched_calls"][0]["elapsed_ns"] >= 0
    )


def test_cancel_leaf(tmp_path):
    child = tmp_path / "worker.py"
    child.write_text("import time; print('malformed'); input(); time.sleep(20)")
    run = tmp_path / "pilot"

    async def cancel():
        task = asyncio.create_task(pilot(tmp_path, run, [child]))
        for _ in range(100):
            await asyncio.sleep(0.03)
            if (run / "events.jsonl").exists() and b"protocol.error" in (
                run / "events.jsonl"
            ).read_bytes():
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)

    asyncio.run(cancel())
    assert agent_report(run)["agents"]["worker-0"]["stops"][0]["status"] == "cancelled"


def test_oversized_frame_does_not_crash_pilot(tmp_path):
    loud = tmp_path / "loud.py"
    loud.write_text("import sys; sys.stdout.write('x' * 32768); sys.stdout.flush()")
    run = tmp_path / "pilot"
    result = asyncio.run(pilot(tmp_path, run, [loud], per_agent=1, seconds=3))
    assert result == {"worker-0": "frame_limit"}
    raw = (run / "events.jsonl").read_bytes()
    assert b"protocol.error" in raw


def test_coordinator_create_false_on_empty_db_raises_value_error(tmp_path):
    import sqlite3

    db_path = tmp_path / "ledger.db"
    limit = {"calls": 4}
    c = Coordinator(db_path, "r", limit, {"a": limit})
    empty_path = tmp_path / "empty.db"
    sqlite3.connect(empty_path).close()
    c.path = empty_path
    with pytest.raises(ValueError, match="run or policy changed"):
        with c.transaction(create=False):
            pass
