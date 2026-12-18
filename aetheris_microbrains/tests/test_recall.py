"""Lexical tests run even with neither NumPy nor Pydantic installed."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time

import pytest

from aetheris_microbrains.recall import benchmark, ranking, store
from aetheris_microbrains.recall.cli import main


def make(root, name="run", summary="Windows lock failed", **fields):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.recorder import Recorder, EventKind, Actor

    with Recorder.open(root / name) as rec:
        event = rec.record(
            EventKind.FAILURE,
            dict(summary=summary, taxonomy="fixture", **fields),
            refs=[rec.blob(b"evidence")],
        )
        rec.record(EventKind.GATE_DECISION, dict(decision="accept"), actor=Actor.JUDGE)
    return event


def test_minimal():
    source = """import sys
from aetheris_microbrains.recall.benchmark import replay
assert replay([dict(id='x',body='windows lock',signature='s'),dict(query='lock',family='f',expected=['x'])])['methods']['substring']['hit_at_5']==1
assert not {'numpy','pydantic'} & set(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-S", "-c", source],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )


def test_packing():
    hits = [
        dict(body=body, id=str(i), signature="same", status="verified")
        for i, body in enumerate(["x" * 400, "<ok>", "<ok>"])
    ]
    result = ranking.pack(hits, 55)
    assert len(result["hits"]) == 1
    assert "&lt;ok>" in result["context"]
    assert result["estimated_tokens"] <= 55
    assert not ranking.pack(hits, 1)["hits"]


def test_replay_and_trials():
    docs = [dict(id="one", body="file_lock", signature="s")]
    cases = [dict(query="fileLock", family="a", signature="s", expected=["one"])]
    with pytest.raises(ValueError):
        benchmark.replay(cases + docs)
    report = benchmark.replay(docs + cases)
    assert report["methods"]["signature"]["hit_at_5"] == 1
    if "fts" in report["methods"]:
        assert report["methods"]["fts"]["hit_at_5"] == 1
    rows = [
        dict(
            family=str(i),
            id=str(i),
            baseline=False,
            recall=True,
            baseline_tokens=4,
            recall_tokens=6,
            critical=False,
            scope_violation=False,
        )
        for i in range(30)
    ]
    assert benchmark.paired(rows)["verified"] is False
    assert not benchmark.paired(rows)["review_candidate"]
    rows[0]["critical"] = True
    assert not benchmark.paired(rows)["review_candidate"]
    assert benchmark.paired([dict(r, family="same") for r in rows])["ci95"] is None
    with pytest.raises(ValueError):
        benchmark.paired(rows + rows)


def test_projection(tmp_path):
    e = make(tmp_path)
    root = tmp_path / "run"
    file = root / "events.jsonl"
    original = file.read_bytes()
    from aetheris_microbrains.blackbox.store import Index

    with Index(root / "index.db") as index:
        index.record_failure(
            "index-only", "other", time.time(), dict(summary="invented")
        )
    assert store.index(tmp_path, "run", dry_run=True)["available"] == 1
    assert not (tmp_path / ".aetheris").exists()
    report = store.index(tmp_path, "run")
    assert report["indexed"] == report["quarantined"] == 1
    assert store.index(tmp_path, "run")["deduplicated"] == 1
    assert not store.search(tmp_path, "invented")["hits"]
    (item,) = store.search(tmp_path, "lock")["hits"]
    assert item["event_hashes"] == [e.hash] and item["status"] == "verified"
    assert item["signature"] != e.hash
    assert store.search(tmp_path, item["signature"])["backend"] == "signature"
    assert file.read_bytes() == original
    file.write_bytes(original.replace(b"Windows", b"Changed"))
    assert store.index(tmp_path, "run")["reason"] == "unverified_source"
    assert store.search(tmp_path, "lock")["invalid"] == 1
    assert store.maintain(tmp_path)["stale_sources"] == 1
    assert store.maintain(tmp_path, apply=True)["removed"] == 1
    assert file.read_bytes() != original
    file.write_bytes(original)
    store.index(tmp_path, "run")
    next((root / "blobs").glob("*/*")).write_bytes(b"bad")
    assert not store.search(tmp_path, "lock")["hits"]


@pytest.mark.parametrize(
    "damage", ["duplicate", "missing", "malformed", "identity", "post"]
)
def test_source_rejections(tmp_path, damage):
    make(tmp_path)
    root = tmp_path / "run"
    path = root / "events.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    if damage == "identity":
        (root / "manifest.json").write_text('{"run_id":"wrong"}')
    elif damage == "post":
        from aetheris_microbrains.blackbox.events import Actor, Event, EventKind
        from aetheris_microbrains.blackbox.log import EventLog

        log = EventLog(path)
        log.append(
            Event(
                seq=0,
                run_id=log.run_id,
                kind=EventKind.NOTE,
                actor=Actor.AGENT,
                payload={"message": "unexpected late note"},
            )
        )
    else:
        changes = dict(
            duplicate=lines + [lines[-1]], missing=lines[:-1], malformed=lines + [b"{"]
        )
        path.write_bytes(b"".join(changes[damage]))
    assert store.index(tmp_path, root)["verified"] == 0


def test_reviews(tmp_path):
    make(tmp_path, revision="a" * 64, robot="panda", key_fields={"subject": "a"})
    store.index(tmp_path, "run")
    (item,) = store.search(tmp_path, "lock", scope={"robot": "panda"})["hits"]
    assert not store.search(tmp_path, "lock", scope={"robot": "go2"})["hits"]
    key = item["id"]
    store.review(tmp_path, key, "approved")
    store.workspace(tmp_path)[1].unlink()
    store.index(tmp_path, "run")
    assert store.search(tmp_path, "lock", approved=True)["hits"]
    store.review(tmp_path, key, "expire", until=0)
    assert not store.search(tmp_path, "lock")["hits"]
    store.review(tmp_path, key, "verified")
    make(
        tmp_path,
        "new",
        "lock updated",
        revision="a" * 64,
        robot="panda",
        key_fields={"subject": "a"},
    )
    store.index(tmp_path, "new")
    (new,) = store.search(tmp_path, "updated")["hits"]
    with pytest.raises(ValueError):
        store.review(tmp_path, key, "superseded", successor=new["id"])
    store.review(tmp_path, new["id"], "approved")
    store.review(tmp_path, key, "superseded", successor=new["id"])
    assert len(store.search(tmp_path, "lock")["hits"]) == 1
    store.review(tmp_path, new["id"], "revoked")
    assert not store.search(tmp_path, "lock")["hits"]
    assert store.explain(tmp_path, key)["successor"] == new["id"]


def test_concurrent(tmp_path):
    make(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        stats = list(pool.map(lambda _: store.index(tmp_path, "run"), range(8)))
    assert sum(s["indexed"] for s in stats) == 1
    assert len(store.search(tmp_path, "lock")["hits"]) == 1
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError):
        store.index(other, tmp_path / "run")
    shutil.copytree(tmp_path / ".aetheris", other / ".aetheris")
    with pytest.raises(ValueError):
        store.search(other, "lock")


def test_post_decision_and_scrub(tmp_path):
    secret = "sk-" + "a" * 40
    make(tmp_path, summary="lock token=" + secret)
    from aetheris_microbrains.blackbox.verdicts import (
        evaluate_evolution_run,
        record_decision,
    )

    run = tmp_path / "run"
    record_decision(run, evaluate_evolution_run(run))
    assert main(["index", "--workspace", str(tmp_path), "--run", "run"]) == 0
    file = store.workspace(tmp_path)[1]
    assert secret.encode() not in file.read_bytes()
    with closing(sqlite3.connect(file)) as db:
        db.execute("DROP TABLE IF EXISTS words")
    result = store.search(tmp_path, "lock")
    assert result["backend"] == "substring" and len(result["hits"]) == 1


def test_atomic_replace(tmp_path, monkeypatch):
    make(tmp_path)
    store.index(tmp_path, "run")

    def fail(*args):
        raise sqlite3.OperationalError()

    monkeypatch.setattr(ranking, "add", fail)
    with pytest.raises(sqlite3.Error):
        store.index(tmp_path, "run")
    assert store.search(tmp_path, "lock")["hits"]


@pytest.mark.parametrize("match", [True, False])
def test_subject_support_and_procedure(tmp_path, match):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.recorder import Recorder, EventKind, Actor

    with Recorder.open(tmp_path / "run") as rec:
        event = rec.record(
            EventKind.FAILURE,
            dict(summary="failing build", candidate="b" * 64, revision="a" * 64),
        )
        rec.record(
            EventKind.EVAL_RESULT,
            dict(
                suite="evolution",
                verdict="IMPROVED",
                passed=True,
                fix_outcome="succeeded",
                failure_event_hash=event.hash,
                revision="a" * 64,
                subject=("b" if match else "c") * 64,
            ),
            actor=Actor.JUDGE,
            refs=[rec.blob(b"report")],
        )
        for task in ["one", "two"]:
            rec.record(EventKind.TOOL_CALL, dict(tool="check_tests", task_id=task))
            rec.record(
                EventKind.TOOL_RESULT, dict(tool="check_tests", task_id=task, ok=True)
            )
    assert store.index(tmp_path, "run")["indexed"] == 2
    (hit,) = store.search(tmp_path, "build")["hits"]
    assert bool(hit["supported_fix"]) is match
    if match:
        assert hit["supported_fix"][0]["evidence_level"] == "local_test"
        assert hit["supported_fix"][0]["split"] is None
    assert hit["status"] == "verified"
    (skill,) = store.search(tmp_path, "check_tests")["hits"]
    assert skill["kind"] == "procedure_candidate" and len(skill["event_hashes"]) == 2


def test_world_fixture(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    pytest.importorskip("numpy")
    from aetheris_microbrains.world import registry, simulation

    manifest = simulation.fixtures(tmp_path / "toy", "toy", 2, 12, "analytical")
    key = registry.train(tmp_path, manifest, registry.EnsembleConfig(epochs=1))
    result = registry.evaluate_candidate(tmp_path, key, manifest)
    assert store.index(tmp_path, Path("runs") / result["run"])["quarantined"] == 0
    (hit,) = store.search(tmp_path, "eligibility")["hits"]
    assert hit["subject"] == key and hit["split"] == result["split"]
    assert hit["split"] in hit["artifacts"] and not hit["supported_fix"]
    assert hit["run_verdict"] is None


def test_process_writers(tmp_path):
    make(tmp_path)
    source = """import sys
from aetheris_microbrains.recall.store import index
assert index(sys.argv[1],"run")["verified"]==1
assert "numpy" not in sys.modules
"""
    children = [
        subprocess.Popen(
            [sys.executable, "-c", source, str(tmp_path)],
            cwd=Path(__file__).resolve().parents[2],
        )
        for _ in range(2)
    ]
    assert [p.wait(timeout=60) for p in children] == [0, 0]
    assert len(store.search(tmp_path, "lock")["hits"]) == 1


def test_resumed_runs_stale_crowding_and_split_fix_levels(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.events import Actor, EventKind
    from aetheris_microbrains.blackbox.recorder import Recorder

    # 1. Properly closed resumed run indexes cleanly; unclosed resumed run is rejected
    make(tmp_path, name="resumed", summary="first lock failure")
    resumed_dir = tmp_path / "resumed"
    with Recorder.open(resumed_dir) as rec:
        rec.record(
            EventKind.FAILURE,
            dict(summary="second lock failure", taxonomy="fixture"),
            refs=[rec.blob(b"evidence-2")],
        )
    resumed_stats = store.index(tmp_path, "resumed")
    assert resumed_stats["verified"] == 1 and resumed_stats["indexed"] == 2
    assert len(store.search(tmp_path, "lock")["hits"]) == 2

    open_rec = Recorder.open(resumed_dir)
    open_rec.record(EventKind.FAILURE, dict(summary="unclosed segment", taxonomy="fixture"))
    open_rec.index.close()
    assert store.index(tmp_path, "resumed")["verified"] == 0

    # 2. 128 stale projections with identical signature must not hide 1 valid projection
    stale_ws = tmp_path / "stale_ws"
    stale_ws.mkdir()
    for idx in range(128):
        name = f"stale_{idx:03d}"
        make(stale_ws, name=name, summary="shared lock failure")
        assert store.index(stale_ws, name)["indexed"] == 1
        shutil.rmtree(stale_ws / name)
    make(stale_ws, name="valid_run", summary="shared lock failure")
    assert store.index(stale_ws, "valid_run")["indexed"] == 1
    found = store.search(stale_ws, "lock")
    assert len(found["hits"]) == 1
    assert found["hits"][0]["run_id"]
    assert found["invalid"] == 128

    # 3. supported_fix distinguishes dataset_split (with matching split digest) from local_test
    split_ws = tmp_path / "split_ws"
    split_ws.mkdir()
    split_hex = "d" * 64
    cand_hex = "b" * 64
    rev_hex = "a" * 64
    with Recorder.open(split_ws / "run") as rec:
        ev = rec.record(
            EventKind.FAILURE,
            dict(
                summary="split build failure",
                candidate=cand_hex,
                revision=rev_hex,
                split=split_hex,
            ),
        )
        rec.record(
            EventKind.EVAL_RESULT,
            dict(
                suite="evolution",
                verdict="IMPROVED",
                passed=True,
                fix_outcome="succeeded",
                failure_event_hash=ev.hash,
                revision=rev_hex,
                subject=cand_hex,
                split=split_hex,
            ),
            actor=Actor.JUDGE,
            refs=[rec.blob(b"split report")],
        )
    assert store.index(split_ws, "run")["indexed"] == 1
    (split_hit,) = store.search(split_ws, "build")["hits"]
    assert len(split_hit["supported_fix"]) == 1
    assert split_hit["supported_fix"][0]["evidence_level"] == "declared_split"
    assert split_hit["supported_fix"][0]["split_artifact_verified"] is False
    assert split_hit["supported_fix"][0]["split"] == split_hex

    # Attached split blob upgrades evidence_level from declared_split to dataset_split
    with Recorder.open(split_ws / "run_with_split_blob") as rec:
        real_split = rec.blob(b'{"split":"eval"}')
        ev2 = rec.record(
            EventKind.FAILURE,
            dict(
                summary="verified split build failure",
                candidate=cand_hex,
                revision=rev_hex,
                split=real_split,
            ),
        )
        rec.record(
            EventKind.EVAL_RESULT,
            dict(
                suite="evolution",
                verdict="IMPROVED",
                passed=True,
                fix_outcome="succeeded",
                failure_event_hash=ev2.hash,
                revision=rev_hex,
                subject=cand_hex,
                split=real_split,
            ),
            actor=Actor.JUDGE,
            refs=[rec.blob(b"verified split report"), real_split],
        )
    assert store.index(split_ws, "run_with_split_blob")["indexed"] == 1
    (verified_hit,) = [
        h
        for h in store.search(split_ws, "verified split build failure")["hits"]
        if h["split"] == real_split
    ]
    assert verified_hit["supported_fix"][0]["evidence_level"] == "dataset_split"
    assert verified_hit["supported_fix"][0]["split_artifact_verified"] is True

    # 4. Stale exact signature must not block lexical fallback to another valid hit
    fallback_ws = tmp_path / "stale_sig_fallback"
    fallback_ws.mkdir()
    make(fallback_ws, name="stale_sig_run", summary="lock stale error", reason="stale_only")
    make(fallback_ws, name="live_lex_run", summary="lock live error", reason="live_other")
    assert store.index(fallback_ws, "stale_sig_run")["indexed"] == 1
    assert store.index(fallback_ws, "live_lex_run")["indexed"] == 1
    stale_sig = store.search(fallback_ws, "stale_only")["hits"][0]["signature"]
    shutil.rmtree(fallback_ws / "stale_sig_run")
    res_fallback = store.search(fallback_ws, "lock", signature=stale_sig)
    assert res_fallback["backend"] in ("fts", "substring")
    assert len(res_fallback["hits"]) == 1
    assert "live error" in res_fallback["hits"][0]["body"]
    assert res_fallback["invalid"] == 1


def test_batch_revalidates_all_blobs(tmp_path):
    make(tmp_path)
    store.index(tmp_path,"run")
    queries=["Windows","lock"]
    expected=[store.search(tmp_path,q)["hits"] for q in queries]
    assert all(expected)
    assert [r["hits"] for r in store.batch_search(tmp_path,queries)]==expected
    blob=next(p for p in (tmp_path/"run"/"blobs").rglob("*") if p.is_file())
    blob.write_bytes(b"changed")
    assert all(not r["hits"] for r in store.batch_search(tmp_path,queries))
