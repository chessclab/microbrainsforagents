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
    pytest.importorskip("pydantic")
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
    pytest.importorskip("pydantic")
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
    pytest.importorskip("pydantic")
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
    pytest.importorskip("pydantic")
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
