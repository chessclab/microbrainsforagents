"""Integration tests for the absorbed Black Box subsystem inside Aetheris Microbrains."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_core_isolation_has_zero_pydantic_or_numpy():
    code = (
        "import sys\n"
        "from aetheris_microbrains.core.packaging_manifest import verify_core_isolation\n"
        "rep = verify_core_isolation(strict=True)\n"
        "assert rep['ok'] is True, rep\n"
        "assert rep['unclassified_modules'] == [], rep\n"
        "assert rep['numpy_violations'] == [], rep\n"
        "assert 'pydantic' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_blackbox_lossless_r37_go2_flight_import_and_blob(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.adapters.microbrains import MicrobrainsAdapter
    from aetheris_microbrains.blackbox.events import EventKind
    from aetheris_microbrains.blackbox.log import EventLog
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.blackbox.verdicts import evaluate_evolution_run
    from aetheris_microbrains.core.robotics_runtime_factory import build_hardened_stack

    stack = build_hardened_stack("go2", enable_reachability=False, fixture_id="bb-go2/1")
    stack.pipeline = SimpleNamespace(
        morphology="quadruped:go2",
        step=lambda *a, **kw: {"admitted": True, "min_barrier_slack": 0.42},
    )
    for t in (1.0, 1.02):
        res = stack.step([0.0, 0.0, 0.3], [[0.1] * 12] * 2, state_observed_at_s=t, now_s=t, task_progress=0.5)
        assert res["allowed"] is True

    flight_log = tmp_path / "go2_flight.jsonl"
    stack.flight_recorder.trigger_dump(flight_log)
    raw_bytes = flight_log.read_bytes()

    run_dir = tmp_path / "bb_run"
    with Recorder.open(run_dir, agent="microbrains") as rec:
        report = MicrobrainsAdapter().import_run(flight_log, rec)

    assert report.skipped == 0
    assert report.events >= 6

    log = EventLog(run_dir / "events.jsonl")
    assert log.verify() >= 6
    events = list(log.iter_events())

    obs = [e for e in events if e.kind == EventKind.OBSERVATION]
    assert len(obs) == 2
    assert obs[0].payload["barrier_slack_measured"] is True
    assert obs[0].payload["measured_barrier_slack"] == 0.42
    assert obs[0].payload["execution_reason"] == "admitted"
    assert obs[0].payload["task_progress"] == 0.5
    assert "profile_revision" in obs[0].payload
    assert len(obs[0].refs) == 1

    notes = [e for e in events if e.kind == EventKind.NOTE and e.payload.get("event") == "flight_log_import_summary"]
    assert len(notes) == 1
    assert notes[0].payload["source_integrity_ok"] is True
    blob_hash = notes[0].payload["source_blob"]
    assert rec.blobs.get(blob_hash) == raw_bytes

    gate_ok = evaluate_evolution_run(run_dir)
    assert gate_ok.integrity_verified is True
    assert gate_ok.source_integrity_verified is True


def test_blackbox_verdicts_fail_closed_on_tampered_flight_or_event_log(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.adapters.microbrains import MicrobrainsAdapter
    from aetheris_microbrains.blackbox.events import Actor, EventKind
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.blackbox.verdicts import evaluate_evolution_run
    from aetheris_microbrains.core.robotics_runtime_factory import build_hardened_stack

    stack = build_hardened_stack("go2", enable_reachability=False, fixture_id="bb-tamper/1")
    stack.step([0.0, 0.0, 0.3], [[0.1] * 12] * 2)
    flight_log = tmp_path / "tampered.jsonl"
    stack.flight_recorder.trigger_dump(flight_log)
    tampered_bytes = flight_log.read_bytes().replace(b"stack:allow:admitted", b"stack:allow:fakedddd")
    flight_log.write_bytes(tampered_bytes)

    run_dir = tmp_path / "run_tampered_source"
    with Recorder.open(run_dir, agent="microbrains") as rec:
        MicrobrainsAdapter().import_run(flight_log, rec)
        # Even if a subsequent eval claims improvement, source integrity failure must reject
        rec.record(
            EventKind.EVAL_RESULT,
            {
                "verdict": "IMPROVED",
                "suite": "evolution",
                "tests_passed_before": 5,
                "tests_passed_after": 6,
                "tests_failed_before": 0,
                "tests_failed_after": 0,
            },
            actor=Actor.JUDGE,
        )

    verdict = evaluate_evolution_run(run_dir)
    assert verdict.integrity_verified is True
    assert verdict.source_integrity_verified is False
    assert verdict.decision == "reject"
    assert any("source evidence integrity" in r for r in verdict.reasons)

    # Now tamper directly with Black Box's own events.jsonl
    bb_events = run_dir / "events.jsonl"
    bb_events.write_text(
        bb_events.read_text(encoding="utf-8").replace("IMPROVED", "TAMPERED"),
        encoding="utf-8",
    )
    tampered_bb = evaluate_evolution_run(run_dir)
    assert tampered_bb.integrity_verified is False
    assert tampered_bb.rollback_recommended is True
    assert tampered_bb.decision == "reject"


def test_blackbox_failuredb_and_cli_passthrough(tmp_path, capsys):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.failuredb import FailureDB
    from aetheris_microbrains.blackbox.store import Index
    from aetheris_microbrains.cli import main

    db_path = tmp_path / "workspace.db"
    with Index(db_path) as index:
        fdb = FailureDB(index)
        rec = fdb.record(
            "robotics_stall",
            "franka_emika_panda task_progress_stall: 0/3 waypoints reached over 48 intervention ticks",
            detail={"robot": "franka_emika_panda", "waypoints_reached": 0},
        )
        fdb.add_fix_attempt(rec.signature, "reduce_cbf_conservatism_alpha", "failed")
        hits = fdb.search("task_progress_stall")
        assert len(hits) == 1
        assert hits[0].taxonomy == "robotics_stall"
        assert fdb.has_fix_already_failed(rec.signature, "reduce_cbf_conservatism_alpha") is True

    assert main(["blackbox", "redteam"]) == 0
    out = capsys.readouterr().out
    assert "caught" in out and "0 missed" in out
    assert main(["bb", "failures", str(db_path), "task_progress_stall"]) == 0
    assert "robotics_stall" in capsys.readouterr().out


def test_blackbox_prune_and_rollover_preserve_chains_and_memory(tmp_path, capsys):
    pytest.importorskip("pydantic", minversion="2.6")
    import json
    from aetheris_microbrains.blackbox.events import Actor, EventKind
    from aetheris_microbrains.blackbox.failuredb import FailureDB
    from aetheris_microbrains.blackbox.log import EventLog
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.blackbox.signing import generate_key, load_key, verify_epochs
    from aetheris_microbrains.blackbox.store import Index
    from aetheris_microbrains.blackbox.workspace import prune_runs
    from aetheris_microbrains.cli import main

    runs_root = tmp_path / "runs"
    for i, ts in enumerate((100.0, 200.0, 300.0)):
        rdir = runs_root / f"run_{i}"
        with Recorder.open(rdir, agent="panda", run_id=f"run-{i}") as rec:
            rec.record_blob(
                EventKind.OBSERVATION,
                {"step": i},
                f"raw telemetry payload {i} " * 20,
            )
            if i == 0:
                rec.record(
                    EventKind.FAILURE,
                    {"reason": "panda task_progress_stall", "failure_class": "robotics_stall"},
                    actor=Actor.SYSTEM,
                )
        mpath = rdir / "manifest.json"
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        manifest["created_at"] = ts
        mpath.write_text(json.dumps(manifest), encoding="utf-8")

    # 1. Dry-run never removes blobs or directories
    dry = prune_runs(runs_root, older_than="1s", keep_last=1, dry_run=True, now=300.0)
    assert dry.dry_run is True
    assert set(dry.pruned_run_ids) == {"run-0", "run-1"}
    assert dry.kept_run_ids == ["run-2"]
    assert (runs_root / "run_0").is_dir()

    # 2. Blobs-only eviction reclaims blob space while EventLog.verify() remains intact
    blobs_rep = prune_runs(runs_root, older_than="50s", keep_last=2, blobs_only=True, now=300.0)
    assert blobs_rep.blobs_only is True
    assert blobs_rep.blobs_pruned == 1 and blobs_rep.bytes_reclaimed > 0
    assert blobs_rep.runs_pruned == 0
    assert (runs_root / "run_0").is_dir()
    assert EventLog(runs_root / "run_0" / "events.jsonl").verify() >= 3

    # 3. Consolidate-then-prune deletes old run dirs while keeping FailureDB memory & lineage
    ws_db = tmp_path / "workspace.db"
    assert main([
        "bb", "prune", str(runs_root),
        "--db", str(ws_db),
        "--keep-last", "1",
        "--max-mb", "0",
    ]) == 0
    cli_rep = json.loads(capsys.readouterr().out)
    assert cli_rep["consolidated"] is True
    assert set(cli_rep["pruned_run_ids"]) == {"run-0", "run-1"}
    assert cli_rep["kept_run_ids"] == ["run-2"]
    assert not (runs_root / "run_0").exists()
    assert not (runs_root / "run_1").exists()
    assert (runs_root / "run_2").is_dir()
    with Index(ws_db) as idx:
        assert any("task_progress_stall" in r.summary for r in FailureDB(idx).all())
        assert idx.lineage("run-0") == ["run-0"]

    # 4. Epoch rollover verifies parent, signs epoch, links child, and prunes parent blobs
    key_file = tmp_path / "epoch.key"
    generate_key(key_file)
    child_dir = runs_root / "run_3"
    assert main([
        "bb", "rollover", str(runs_root / "run_2"), str(child_dir),
        "--key-file", str(key_file),
        "--prune-parent-blobs",
        "--db", str(ws_db),
    ]) == 0
    roll_rep = json.loads(capsys.readouterr().out)
    assert roll_rep["parent_run_id"] == "run-2"
    assert roll_rep["signed_epoch"]
    assert roll_rep["bytes_reclaimed"] > 0
    assert verify_epochs(runs_root / "run_2", load_key(key_file)) == 1
    assert EventLog(child_dir / "events.jsonl").verify() >= 2
    with Index(ws_db) as idx:
        assert idx.lineage(roll_rep["child_run_id"]) == [roll_rep["child_run_id"], "run-2"]


def test_idempotent_failure_counts_across_consolidate_prune_and_resync(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    import json
    from aetheris_microbrains.blackbox.consolidate import consolidate_run
    from aetheris_microbrains.blackbox.events import Actor, EventKind
    from aetheris_microbrains.blackbox.failuredb import FailureDB
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.blackbox.store import Index
    from aetheris_microbrains.blackbox.workspace import prune_runs, sync_workspace

    runs_root = tmp_path / "runs"
    for i, ts in enumerate((100.0, 200.0)):
        rdir = runs_root / f"run_{i}"
        with Recorder.open(rdir, agent="panda", run_id=f"run-{i}") as rec:
            rec.record(
                EventKind.FAILURE,
                {"reason": "identical_stall", "failure_class": "robotics_stall"},
                actor=Actor.SYSTEM,
            )
        mpath = rdir / "manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8"))
        m["created_at"] = ts
        mpath.write_text(json.dumps(m), encoding="utf-8")
        # Consolidating the same run repeatedly must not inflate count
        consolidate_run(rdir)
        consolidate_run(rdir)
        consolidate_run(rdir)
        with Index(rdir / "index.db") as idx:
            recs = FailureDB(idx).all()
            assert len(recs) == 1 and recs[0].count == 1

    ws_db = tmp_path / "workspace.db"
    sync_workspace(runs_root, ws_db)
    with Index(ws_db) as idx:
        recs = FailureDB(idx).all()
        assert len(recs) == 1 and recs[0].count == 2

    # Prune old run 0; historical count must remain 2 (never 3, never 1)
    prune_runs(runs_root, db_path=ws_db, keep_last=1, max_mb=0)
    assert not (runs_root / "run_0").exists()
    with Index(ws_db) as idx:
        assert FailureDB(idx).all()[0].count == 2

    sync_workspace(runs_root, ws_db)
    with Index(ws_db) as idx:
        assert FailureDB(idx).all()[0].count == 2


def test_prune_skips_active_running_run_and_eventlog_serializes_concurrent_writes(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    import json
    from concurrent.futures import ThreadPoolExecutor
    from aetheris_microbrains.blackbox.events import Actor, Event, EventKind
    from aetheris_microbrains.blackbox.log import EventLog
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.blackbox.workspace import prune_runs

    # 1. Active running run (not closed -> status='running', no RUN_END) must be protected
    runs_root = tmp_path / "runs"
    active_dir = runs_root / "active_run"
    active_rec = Recorder.open(active_dir, agent="agent", run_id="active-1")
    active_rec.record(EventKind.NOTE, {"msg": "still working"}, actor=Actor.AGENT)
    active_rec.index.close()
    mpath = active_dir / "manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["created_at"] = 1.0  # very old timestamp
    mpath.write_text(json.dumps(m), encoding="utf-8")

    rep = prune_runs(runs_root, older_than="1s", keep_last=0, max_mb=0, dry_run=False, now=10_000.0)
    assert "active-1" in rep.skipped_active_run_ids
    assert "active-1" in rep.kept_run_ids
    assert rep.runs_pruned == 0
    assert active_dir.is_dir()

    # 2. Two independent EventLog instances (and concurrent threads) keep a valid chain
    log_path = tmp_path / "shared" / "events.jsonl"
    log_a = EventLog(log_path, run_id="shared-run")
    log_b = EventLog(log_path, run_id="shared-run")
    log_a.append(Event(seq=0, run_id="shared-run", kind=EventKind.NOTE, payload={"i": 0}))
    log_b.append(Event(seq=0, run_id="shared-run", kind=EventKind.NOTE, payload={"i": 1}))
    log_a.append(Event(seq=0, run_id="shared-run", kind=EventKind.NOTE, payload={"i": 2}))

    def _worker(n: int) -> None:
        inst = EventLog(log_path, run_id="shared-run")
        inst.append(Event(seq=0, run_id="shared-run", kind=EventKind.NOTE, payload={"worker": n}))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(12)))

    assert EventLog(log_path).verify() == 15


def test_archive_preserves_full_verifiable_anchor_and_verdicts_separate_availability(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.events import Actor, EventKind
    from aetheris_microbrains.blackbox.log import EventLog
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.blackbox.signing import EpochAnchor, generate_key, load_key, verify_anchor
    from aetheris_microbrains.blackbox.verdicts import evaluate_evolution_run
    from aetheris_microbrains.blackbox.workspace import load_archived_anchors, prune_runs, rollover_run

    # 1. Signed epoch rollover with archive_parent=True keeps full verifiable EpochAnchor
    runs_root = tmp_path / "runs"
    parent_dir = runs_root / "p1"
    with Recorder.open(parent_dir, agent="go2", run_id="parent-1") as rec:
        rec.record(EventKind.NOTE, {"msg": "epoch step"}, actor=Actor.AGENT)

    key_file = tmp_path / "hmac.key"
    generate_key(key_file)
    secret = load_key(key_file)
    ws_db = tmp_path / "workspace.db"
    child_dir = runs_root / "c1"

    roll = rollover_run(
        parent_dir,
        child_dir,
        key_file=key_file,
        key_id="k1",
        archive_parent=True,
        workspace_db=ws_db,
    )
    assert not parent_dir.exists()
    assert roll.epoch_anchor is not None
    child_anchor = EpochAnchor.model_validate(roll.epoch_anchor)
    assert verify_anchor(child_anchor, secret) is True

    archived = load_archived_anchors(ws_db, "parent-1")
    assert len(archived) == 1
    assert archived[0] == child_anchor
    assert verify_anchor(archived[0], secret) is True

    child_notes = [
        e for e in EventLog(child_dir / "events.jsonl").iter_events()
        if e.kind == EventKind.NOTE and e.payload.get("event") == "rollover_checkpoint"
    ]
    assert len(child_notes) == 1
    assert verify_anchor(EpochAnchor.model_validate(child_notes[0].payload["epoch_anchor"]), secret) is True

    # 2. Deleting blobs preserves EventLog integrity, while separating evidence availability & replayability
    eval_root = tmp_path / "eval_runs"
    ev_dir = eval_root / "r1"
    with Recorder.open(ev_dir, agent="panda", run_id="ev-1") as rec:
        blob_ref = rec.blob_text("full robotics frame payload")
        rec.record(
            EventKind.EVAL_RESULT,
            {
                "verdict": "IMPROVED",
                "suite": "evolution",
                "tests_passed_before": 4,
                "tests_passed_after": 5,
                "tests_failed_before": 0,
                "tests_failed_after": 0,
            },
            actor=Actor.JUDGE,
            refs=[blob_ref],
        )

    before = evaluate_evolution_run(ev_dir)
    assert before.integrity_verified is True
    assert before.artifacts_verified is True
    assert before.evidence_available is True
    assert before.replayable is True
    assert before.missing_artifacts == []

    prune_runs(eval_root, blobs_only=True, max_mb=0)
    after = evaluate_evolution_run(ev_dir)
    assert after.decision == "accept"
    assert after.integrity_verified is True
    assert after.source_integrity_verified is True
    assert after.artifacts_verified is True
    assert after.evidence_available is False
    assert after.missing_artifacts == [blob_ref]
    assert after.replayable is False

    strict_after = evaluate_evolution_run(ev_dir, require_evidence=True)
    assert strict_after.decision == "reject"
    assert strict_after.evidence_available is False
    assert strict_after.replayable is False
    assert any("unavailable" in r for r in strict_after.reasons)


def test_direct_failuredb_resync_resumed_run_truncated_log_and_mixed_run_id(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    import json
    from aetheris_microbrains.blackbox.events import Actor, Event, EventKind
    from aetheris_microbrains.blackbox.failuredb import FailureDB
    from aetheris_microbrains.blackbox.log import ChainError, EventLog
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.blackbox.store import Index
    from aetheris_microbrains.blackbox.verdicts import evaluate_evolution_run
    from aetheris_microbrains.blackbox.workspace import prune_runs, sync_workspace

    # 1. Direct FailureDB.record() without run_id/event_hash propagates count increments on re-sync
    runs_root = tmp_path / "runs"
    rdir = runs_root / "r1"
    with Recorder.open(rdir, agent="go2", run_id="direct-1"):
        pass
    ws_db = tmp_path / "workspace.db"
    with Index(rdir / "index.db") as idx:
        FailureDB(idx).record("stall", "same stall", detail={"k": 1})
    sync_workspace(runs_root, ws_db)
    with Index(ws_db) as idx:
        assert FailureDB(idx).all()[0].count == 1
    with Index(rdir / "index.db") as idx:
        rec2 = FailureDB(idx).record("stall", "same stall", detail={"k": 1})
        assert rec2.count == 2
    sync_workspace(runs_root, ws_db)
    with Index(ws_db) as idx:
        assert FailureDB(idx).all()[0].count == 2

    # 2. Resumed run (run.start -> run.end -> run.start) is active and protected from prune
    mpath = rdir / "manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["created_at"] = 1.0
    mpath.write_text(json.dumps(m), encoding="utf-8")
    resumed = Recorder.open(rdir, agent="go2", run_id="direct-1")
    resumed.index.close()
    prune_rep = prune_runs(runs_root, db_path=ws_db, older_than="1s", keep_last=0, max_mb=0, now=10_000.0)
    assert "direct-1" in prune_rep.skipped_active_run_ids
    assert rdir.is_dir()

    # 3. Truncated last line in events.jsonl returns structured reject (no uncaught ChainError)
    trunc_dir = tmp_path / "truncated_run"
    with Recorder.open(trunc_dir, agent="go2", run_id="trunc-1") as rec:
        rec.record(EventKind.NOTE, {"msg": "ok"}, actor=Actor.AGENT)
    ev_file = trunc_dir / "events.jsonl"
    ev_file.write_text(ev_file.read_text(encoding="utf-8") + '{"seq":99,"broken', encoding="utf-8")
    trunc_rep = evaluate_evolution_run(trunc_dir)
    assert trunc_rep.decision == "reject"
    assert trunc_rep.rollback_recommended is True
    assert trunc_rep.integrity_verified is False

    # 4. Two distinct run_ids in one valid-hash chain fail EventLog.verify()
    mixed_path = tmp_path / "mixed" / "events.jsonl"
    log = EventLog(mixed_path, run_id="run-A")
    e0 = log.append(Event(seq=0, run_id="run-A", kind=EventKind.NOTE, payload={"n": 0}))
    e1 = Event(seq=1, run_id="run-B", kind=EventKind.NOTE, payload={"n": 1}, prev_hash=e0.hash).sealed()
    with mixed_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(e1.model_dump(mode="json")) + "\n")
    with pytest.raises(ChainError, match="run_id mismatch"):
        EventLog(mixed_path).verify()


def test_legacy_failuredb_migration_regressions_reject_and_strict_evidence_sufficiency(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    import json
    from aetheris_microbrains.blackbox.events import Actor, EventKind
    from aetheris_microbrains.blackbox.failuredb import FailureDB
    from aetheris_microbrains.blackbox.failuredb.taxonomy import signature_of
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.blackbox.store import Index
    from aetheris_microbrains.blackbox.verdicts import evaluate_evolution_run
    from aetheris_microbrains.blackbox.workspace import sync_workspace

    # 1. Legacy FailureDB (count=3 without failure_occurrences) preserves 3 + 1 = 4 across upgrade & sync
    runs_root = tmp_path / "runs"
    rdir = runs_root / "r1"
    with Recorder.open(rdir, agent="panda", run_id="legacy-run-1"):
        pass
    ws_db = tmp_path / "workspace.db"
    sig = signature_of("stall", {"k": 1})
    legacy_payload = json.dumps({"summary": "legacy stall", "detail": {"k": 1}, "fix_attempts": []})
    for db_p in (rdir / "index.db", ws_db):
        with Index(db_p) as idx:
            idx.connection.execute(
                "INSERT INTO failures(signature, taxonomy, first_seen, last_seen, count, payload) "
                "VALUES (?, 'stall', 100.0, 200.0, 3, ?)",
                (sig, legacy_payload),
            )
            if db_p == ws_db:
                idx.add_run("legacy-run-1", "panda", 100.0, str(rdir), status="completed")
            idx.connection.commit()

    with Index(rdir / "index.db") as idx:
        rec = FailureDB(idx).record("stall", "legacy stall", detail={"k": 1})
        assert rec.count == 4
    sync_workspace(runs_root, ws_db)
    with Index(ws_db) as idx:
        assert FailureDB(idx).all()[0].count == 4
    sync_workspace(runs_root, ws_db)
    with Index(ws_db) as idx:
        assert FailureDB(idx).all()[0].count == 4

    # 2. regressions > 0 must reject even when tests_passed_after > tests_passed_before
    reg_dir = tmp_path / "reg_run"
    with Recorder.open(reg_dir, agent="go2", run_id="reg-1") as rec:
        rec.record(
            EventKind.EVAL_RESULT,
            {
                "verdict": "IMPROVED",
                "suite": "evolution",
                "tests_passed_before": 5,
                "tests_passed_after": 6,
                "tests_failed_before": 0,
                "tests_failed_after": 0,
                "regressions": 2,
            },
            actor=Actor.JUDGE,
        )
    reg_rep = evaluate_evolution_run(reg_dir)
    assert reg_rep.decision == "reject"
    assert any("regression" in r for r in reg_rep.reasons)

    # 3. require_evidence=True must reject IMPROVED run with zero artifact refs
    no_ev_dir = tmp_path / "no_ev_run"
    with Recorder.open(no_ev_dir, agent="go2", run_id="noev-1") as rec:
        rec.record(
            EventKind.EVAL_RESULT,
            {"verdict": "IMPROVED", "suite": "evolution"},
            actor=Actor.JUDGE,
        )
    assert evaluate_evolution_run(no_ev_dir, require_evidence=False).decision == "accept"
    strict_rep = evaluate_evolution_run(no_ev_dir, require_evidence=True)
    assert strict_rep.decision == "reject"
    assert strict_rep.evidence_available is False
    assert strict_rep.replayable is False
    assert any("no evidence artifacts" in r for r in strict_rep.reasons)


def test_archived_legacy_migration_with_new_failure_and_verdict_bound_evidence(tmp_path):
    pytest.importorskip("pydantic", minversion="2.6")
    import json
    from aetheris_microbrains.blackbox.events import Actor, EventKind
    from aetheris_microbrains.blackbox.failuredb import FailureDB
    from aetheris_microbrains.blackbox.failuredb.taxonomy import signature_of
    from aetheris_microbrains.blackbox.recorder import Recorder
    from aetheris_microbrains.blackbox.store import Index
    from aetheris_microbrains.blackbox.verdicts import evaluate_evolution_run
    from aetheris_microbrains.blackbox.workspace import prune_runs, sync_workspace

    # 1. Two legacy runs (2 errors each -> 4 in workspace.db), archive one, upgrade & add 1 -> 5
    runs_root = tmp_path / "runs"
    for name, rid, created in (("r1", "leg-1", 100.0), ("r2", "leg-2", 200.0)):
        rdir = runs_root / name
        with Recorder.open(rdir, agent="panda", run_id=rid):
            pass
        mpath = rdir / "manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8"))
        m["created_at"] = created
        mpath.write_text(json.dumps(m), encoding="utf-8")

    ws_db = tmp_path / "workspace.db"
    sig = signature_of("stall", {"k": 1})
    legacy_payload = json.dumps({"summary": "legacy stall", "detail": {"k": 1}, "fix_attempts": []})
    for db_p, count in (
        (runs_root / "r1" / "index.db", 2),
        (runs_root / "r2" / "index.db", 2),
        (ws_db, 4),
    ):
        with Index(db_p) as idx:
            idx.connection.execute(
                "INSERT INTO failures(signature, taxonomy, first_seen, last_seen, count, payload) "
                "VALUES (?, 'stall', 100.0, 200.0, ?, ?)",
                (sig, count, legacy_payload),
            )
            if db_p == ws_db:
                idx.add_run("leg-1", "panda", 100.0, str(runs_root / "r1"), status="completed")
                idx.add_run("leg-2", "panda", 200.0, str(runs_root / "r2"), status="completed")
            idx.connection.commit()

    # Archive r1 (before upgrade, workspace.db has only legacy count=4 and no failure_occurrences rows)
    prune_runs(runs_root, db_path=ws_db, keep_last=1, max_mb=0)
    assert not (runs_root / "r1").exists()

    # Upgrade & add one new occurrence to surviving run r2
    with Index(runs_root / "r2" / "index.db") as idx:
        rec = FailureDB(idx).record("stall", "legacy stall", detail={"k": 1})
        assert rec.count == 3

    sync_workspace(runs_root, ws_db)
    with Index(ws_db) as idx:
        assert FailureDB(idx).all()[0].count == 5

    # Re-sync remains idempotent at 5
    sync_workspace(runs_root, ws_db)
    with Index(ws_db) as idx:
        assert FailureDB(idx).all()[0].count == 5

    # 2. Unrelated NOTE artifact in the same run must not satisfy require_evidence=True for unbacked EVAL_RESULT
    ev_dir = tmp_path / "unrelated_blob_run"
    with Recorder.open(ev_dir, agent="go2", run_id="unrelated-1") as rec:
        note_blob = rec.blob_text("unrelated note payload")
        rec.record(EventKind.NOTE, {"msg": "unrelated artifact"}, actor=Actor.AGENT, refs=[note_blob])
        rec.record(
            EventKind.EVAL_RESULT,
            {"verdict": "IMPROVED", "suite": "evolution"},
            actor=Actor.JUDGE,
        )

    assert evaluate_evolution_run(ev_dir, require_evidence=False).decision == "accept"
    strict_unrelated = evaluate_evolution_run(ev_dir, require_evidence=True)
    assert strict_unrelated.decision == "reject"
    assert strict_unrelated.evidence_available is False
    assert strict_unrelated.replayable is False
    assert any("bound to verdict event" in r for r in strict_unrelated.reasons)

    # 3. Aggregate totals improving in Suite B must not hide a regression in Suite A
    multi_dir = tmp_path / "multi_suite_run"
    with Recorder.open(multi_dir, agent="go2", run_id="multi-1") as rec:
        rec.record(
            EventKind.EVAL_RESULT,
            {
                "suite": "suite_a",
                "verdict": "IMPROVED",
                "tests_passed_before": 10,
                "tests_passed_after": 9,
                "tests_failed_before": 0,
                "tests_failed_after": 1,
            },
            actor=Actor.JUDGE,
        )
        rec.record(
            EventKind.EVAL_RESULT,
            {
                "suite": "suite_b",
                "verdict": "IMPROVED",
                "tests_passed_before": 10,
                "tests_passed_after": 12,
                "tests_failed_before": 2,
                "tests_failed_after": 0,
            },
            actor=Actor.JUDGE,
        )

    multi_rep = evaluate_evolution_run(multi_dir)
    assert multi_rep.decision == "reject"
    assert any("suite_a" in r and "test failures increased" in r for r in multi_rep.reasons)
    assert any("suite_a" in r and "passing tests decreased" in r for r in multi_rep.reasons)
