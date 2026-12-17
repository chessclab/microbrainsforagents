"""Regression cases for measured contracts and strictly offline robotics workflows."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from aetheris_microbrains.cli import main
from aetheris_microbrains.core.flight_recorder import (
    compare_flights, replay_flight_log, replay_mcap_flight_log,
)
from aetheris_microbrains.core.hil_robotics_bench import panda_progress, run_hil_benchmark
from aetheris_microbrains.core.robotics_runtime_factory import build_hardened_stack
from aetheris_microbrains.hosts.rmf_fleet_adapter import replay_corridor
from aetheris_microbrains.trajectory_lab import inspect_trajectory


def measured():
    stack = build_hardened_stack("go2", transport="ros2", enable_reachability=False,
                                 enable_power_cbf=True, fixture_id="incident/1")
    plan = dict(control_mode="torque", frame="joint", source="measured", clock="monotonic",
                units="rad,rad/s,Nm", joint_order=stack.joint_order, q=stack.nominal_q,
                dq=[0.0] * 12, tilt_rad=0.0)
    return stack, plan


def step(stack, plan, stamp=1., now=1., **kwargs):
    return stack.step([0., 0., .3], [[.1] * 12] * 2, state_observed_at_s=stamp,
                      now_s=now, plan_step=plan, **kwargs)


@pytest.mark.parametrize("change,reason", [
    ({"control_mode": "position"}, "unsupported_command_semantics"),
    ({"frame": "map"}, "unsupported_command_semantics"),
    ({"joint_order": ["bad"]}, "joint_order_mismatch"),
    ({"q": [float("nan")] * 12}, "invalid_joint_state"),
    ({"dq": []}, "invalid_joint_state"),
    ({"tilt_rad": float("inf")}, "invalid_joint_state"),
    ({"u": [4.] * 12}, "plan_mismatch:u"),
    ({"tau": [4.] * 12}, "plan_mismatch:tau"),
    ({"source": "simulation"}, "invalid_state_contract"),
])
def test_bad_measured_input(change, reason):
    stack, plan = measured()
    result = step(stack, dict(plan, **change))
    assert not result["allowed"] and result["action"] is None
    assert result["execution"]["reason"] == reason
    assert result["execution"]["emitted"] is None


def test_measurement_timing_and_required_components():
    stack, plan = measured()
    assert step(stack, plan)["allowed"]
    for stamp, now, reason in [(None, 1., "missing_observation_time"),
                               (2., 1., "invalid_observation_time"), (.5, .5, "clock_reversal"),
                               (0., 1., "stale_state")]:
        result = step(stack, plan, stamp, now)
        assert not result["allowed"] and result["execution"]["reason"] == reason
    del plan["dq"]
    assert step(stack, plan)["execution"]["reason"] == "missing_measured_state"
    stack, plan = measured()
    stack.power_cbf.joint_params = []
    assert step(stack, plan)["execution"]["reason"] == "invalid_power_inputs"
    stack.power_cbf = None
    assert step(stack, plan)["execution"]["reason"] == "missing_power_filter"
    stack.pipeline = None
    assert step(stack, plan)["execution"]["reason"] == "invalid_pipeline_missing_step"


def test_final_command_identity_and_recovery():
    stack, plan = measured()
    calls = []

    def spy(command, **kw):
        calls.append(command)
        return dict(admitted=True)

    stack.pipeline.step = spy
    stack.power_cbf.filter_torques = lambda *a, **k: dict(ok=True, tau_safe=[.05]*12, intervened=True)
    result = step(stack, plan)
    assert result["allowed"] and result["action"] == calls[0]["u"] == calls[0]["tau"]
    assert result["execution"]["assessed"] == result["execution"]["returned"]
    assert "tau" not in plan
    stack.rta_simplex = SimpleNamespace(step=lambda *a: SimpleNamespace(mode="recovery", action=[.1]*12))
    result = step(stack, plan)
    assert not result["allowed"] and result["action"] is None and len(calls) == 2
    assert result["execution"]["reason"] == "rta_recovery"


def test_aligned_replay_and_integrity(tmp_path):
    logs = []
    for i in range(2):
        stack, plan = measured()
        step(stack, plan, task_progress=0.)
        step(stack, plan, stamp=0. if i else 1., task_progress=.5)
        path = tmp_path / f"{i}.jsonl"
        stack.flight_recorder.trigger_dump(path)
        logs.append(path)
    mcap = tmp_path / "test.mcap"
    stack.flight_recorder.export_mcap(mcap)
    a = replay_flight_log(logs[1], explain_at=2)
    b = replay_mcap_flight_log(mcap, tick=2)
    assert a["explanation"] == b["explanation"]
    assert a["explanation"]["execution"]["reason"] == "stale_state"
    result = compare_flights(logs[0], mcap)
    assert result["first_change"]["tick"] == 2
    assert result["candidate"]["intervention_s"] == .02
    assert result["candidate"]["final_progress"] == .5
    stack.fixture_id = "other"
    step(stack, plan)
    stack.flight_recorder.trigger_dump(logs[0])
    with pytest.raises(ValueError):
        compare_flights(logs[0], logs[1])
    logs[1].write_bytes(logs[1].read_bytes().replace(b"stale_state", b"changed"))
    assert "explanation" not in replay_flight_log(logs[1], explain_at=2)
    with pytest.raises(ValueError):
        compare_flights(logs[1], mcap)


def test_panda_controls_and_units():
    assert panda_progress([.06, -.06, 0.], .005)["completed"]
    negative = panda_progress([0.] * 100, .005)
    assert not negative["completed"] and negative["stalled_s"] == .5
    name = "franka_emika_panda"
    data = run_hil_benchmark(name, steps=60, seed=7, backend="analytical_fallback")["robots"][name]
    assert data["latency_samples"] == 60 and data["seed"] == 7
    assert data["interventions"] >= data["intervention_episodes"] > 0
    assert data["benign_control"]["baseline"]["seed"] == 7
    assert data["stationary_control"]["progress"] == 0


def trajectory_rows():
    return [dict(episode_index=i, frame_index=j, timestamp=j * .5, action=[float(i + j)],
                 **{"observation.state": [1., 2.]}) for i in range(2) for j in range(3)]


def test_split_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = trajectory_rows()
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps(dict(
        codebase_version="v3.0", total_frames=6, total_episodes=2,
    )))
    chunk = tmp_path / "data/chunk-000"
    chunk.mkdir(parents=True)
    for i, batch in enumerate((rows[:2], rows[2:])):
        pq.write_table(pa.Table.from_pylist(batch), chunk / f"file-{i}.parquet")
    assert inspect_trajectory(path) == inspect_trajectory(tmp_path)


@pytest.mark.parametrize("change", [{"action": []}, {"frame_index": 3}, {"timestamp": 0.},
                                    {"action": [float("inf")]}, {"action": [1., 2.]}])
def test_trajectory_rejects_bad_rows(tmp_path, change):
    rows = trajectory_rows()
    rows[1].update(change)
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="Row 2"):
        inspect_trajectory(path)


@pytest.mark.parametrize("sample", ["stale", "healthy"])
def test_fleet_replay(sample, capsys):
    path = Path(__file__).resolve().parents[2] / "examples" / f"corridor_{sample}.json"
    scenario = json.loads(path.read_text())
    out = replay_corridor(scenario)
    assert main(["fleet-gate", "--scenario-file", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == out
    assert out["final_owner"] is None and not out["dispatch"]
    reasons = [event["reason"] for event in out["events"]]
    assert reasons.count("reserved") == reasons.count("released") == 2
    if sample == "stale":
        assert {"door_unavailable", "duplicate", "uncertain_occupancy"} <= set(reasons)
        assert all(e["owner"] == "r1" for e in out["events"] if e["reason"] == "uncertain_occupancy")
    scenario["event_schema"] = "future"
    with pytest.raises(ValueError):
        replay_corridor(scenario)


def test_cli_readiness_and_flight(tmp_path, capsys):
    def run(*args):
        assert main([*args, "--json"]) == 0
        return json.loads(capsys.readouterr().out)

    rows = run("domains", "list", "--local")
    assert rows["total"] == 35 and rows["validated"] == 15
    assert all(r["routed"] for r in rows["domains"])
    row = run("domains", "doctor", "mobility")["domains"][0]
    assert row["readiness"] == "REGISTERED" and row["checks"] == "unsupported"
    assert run("domains", "doctor", "bms")["domains"][0]["conformance"]["ok"]
    log = str(tmp_path / "stand.jsonl")
    assert "timestamp" not in run("hardened-stack", "--dump", log)["step"]["execution"]["defaults"]
    assert run("robo-replay", "--log", log, "--explain-tick", "1")["explanation"]["tick"] == 1
    assert run("robo-replay", "--compare", log, log)["first_change"] is None


def test_go2_audit_is_observational(tmp_path):
    path = tmp_path / "shadow.jsonl"
    args = dict(robot="unitree_go2", steps=32, backend="analytical_fallback", seed=9)
    original = run_hil_benchmark(**args)
    replay = run_hil_benchmark(**args, stack_log=path)
    assert replay["robots"]["unitree_go2"]["stack_comparison"]["samples"] == 32
    assert replay_flight_log(path)["total_frames"] == 32
    for field in ("fall_rate", "collision_rate", "min_clearance_m", "intervention_rate"):
        assert original[field] == replay[field]
    with pytest.raises(ValueError):
        run_hil_benchmark("franka_emika_panda", stack_log=path)


def test_same_length_unaligned_flights(tmp_path):
    paths = []
    for fixture in ("test-a", "test-b"):
        stack, plan = measured()
        stack.fixture_id = fixture
        step(stack, plan)
        path = tmp_path / (fixture + ".jsonl")
        stack.flight_recorder.trigger_dump(path)
        paths.append(path)
    with pytest.raises(ValueError, match="Unaligned"):
        compare_flights(*paths)


def test_minimal_offline_cli_without_site_packages(tmp_path):
    import subprocess
    import sys

    rows = tmp_path / "trace.jsonl"
    rows.write_text("\n".join(map(json.dumps, trajectory_rows())))
    source = """
import sys
from aetheris_microbrains.cli import main
assert main(["domains", "doctor", "mobility"]) == 0
assert main(["verify-core", "--strict"]) == 0
assert main(["robo-replay", "--trajectory", sys.argv[1]]) == 0
assert main(["robo-replay", "--trajectory", "missing.parquet"]) == 2
assert "pyarrow" not in sys.modules and "numpy" not in sys.modules
"""
    out = subprocess.run([sys.executable, "-S", "-c", source, str(rows)], text=True,
                         capture_output=True, cwd=Path(__file__).resolve().parents[2], timeout=30)
    assert out.returncode == 0, out.stderr
    assert "optional pyarrow" in out.stderr


def test_fleet_release_requires_new_measurement():
    path = Path(__file__).resolve().parents[2] / "examples/corridor_healthy.json"
    data = json.loads(path.read_text())
    data["events"] = data["events"][:4]
    data["events"].append(dict(id="premature", kind="release", robot="r1", time_s=.15))
    result = replay_corridor(data)
    assert result["final_owner"] == "r1" and result["events"][-1]["reason"] == "release_denied"


def test_trajectory_natural_chunk_order(tmp_path):
    from aetheris_microbrains.trajectory_lab import _natural_key

    unordered = [
        Path("data/chunk-10/file-0.parquet"),
        Path("data/chunk-2/file-10.parquet"),
        Path("data/chunk-2/file-2.parquet"),
    ]
    assert sorted(unordered, key=_natural_key) == [
        Path("data/chunk-2/file-2.parquet"),
        Path("data/chunk-2/file-10.parquet"),
        Path("data/chunk-10/file-0.parquet"),
    ]

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = trajectory_rows()
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps(dict(
        codebase_version="v3.0", total_frames=6, total_episodes=2,
    )))
    (tmp_path / "data/chunk-2").mkdir(parents=True)
    (tmp_path / "data/chunk-10").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows[:3]), tmp_path / "data/chunk-2/file-0.parquet")
    pq.write_table(pa.Table.from_pylist(rows[3:]), tmp_path / "data/chunk-10/file-0.parquet")
    out = inspect_trajectory(tmp_path)
    assert out["episodes"] == 2 and out["frames"] == 6


def test_flight_recorder_separates_measured_slack_from_binary_admission(tmp_path):
    # 1. Exact reproduction: 2 frames with binary pipeline admission only (no barrier slack measurement)
    stack, plan = measured()
    decisions = iter([{"admitted": True}, {"admitted": False}])
    stack.pipeline = SimpleNamespace(morphology="quadruped:go2", step=lambda *a, **kw: next(decisions))
    r1 = step(stack, plan, stamp=1.0, now=1.0)
    r2 = step(stack, plan, stamp=1.02, now=1.02)
    assert r1["allowed"] is True and r2["allowed"] is False
    assert r1["execution"]["barrier_slack_measured"] is False
    assert r1["execution"]["measured_barrier_slack"] is None
    assert r2["execution"]["barrier_slack_measured"] is False
    assert r2["execution"]["measured_barrier_slack"] is None

    jsonl_unmeasured = tmp_path / "unmeasured.jsonl"
    mcap_unmeasured = tmp_path / "unmeasured.mcap"
    stack.flight_recorder.trigger_dump(jsonl_unmeasured)
    stack.flight_recorder.export_mcap(mcap_unmeasured)

    for margin in (0.0, 0.5, 1.1):
        rep = replay_flight_log(jsonl_unmeasured, conformal_margin=margin, explain_at=1)
        assert rep["verified_integrity"] is True
        assert rep["total_frames"] == 2
        assert rep["would_intervene"] == 0
        assert rep["violations"] == []
        assert rep["slack_measured_frames"] == 0
        assert rep["slack_unmeasured_frames"] == 2
        assert rep["slack_analysis_status"] == "insufficient_data"
        assert "measured_barrier_slack" in rep["explanation"]["missing"]

    mcap_rep = replay_mcap_flight_log(mcap_unmeasured, tick=1)
    assert mcap_rep["verified"] is True
    assert mcap_rep["min_observed_slack"] is None
    assert mcap_rep["near_miss_count"] == 0
    assert mcap_rep["slack_measured_frames"] == 0
    assert mcap_rep["slack_unmeasured_frames"] == 2
    assert mcap_rep["slack_analysis_status"] == "insufficient_data"

    # 2. Frames with real measured barrier slack support quantitative counterfactual analysis
    stack_m, plan_m = measured()
    measured_decisions = iter([
        {"admitted": True, "min_barrier_slack": 0.8},
        {"admitted": True, "min_barrier_slack": 0.3},
    ])
    stack_m.pipeline = SimpleNamespace(morphology="quadruped:go2", step=lambda *a, **kw: next(measured_decisions))
    rm1 = step(stack_m, plan_m, stamp=1.0, now=1.0)
    rm2 = step(stack_m, plan_m, stamp=1.02, now=1.02)
    assert rm1["execution"]["barrier_slack_measured"] is True
    assert rm1["execution"]["measured_barrier_slack"] == 0.8
    assert rm2["execution"]["measured_barrier_slack"] == 0.3

    jsonl_measured = tmp_path / "measured.jsonl"
    mcap_measured = tmp_path / "measured.mcap"
    stack_m.flight_recorder.trigger_dump(jsonl_measured)
    stack_m.flight_recorder.export_mcap(mcap_measured)

    for margin, expected_intervene in ((0.0, 0), (0.5, 1), (1.1, 2)):
        rep = replay_flight_log(jsonl_measured, conformal_margin=margin, explain_at=2)
        assert rep["verified_integrity"] is True
        assert rep["slack_measured_frames"] == 2
        assert rep["slack_unmeasured_frames"] == 0
        assert rep["slack_analysis_status"] == "measured"
        assert rep["would_intervene"] == expected_intervene
        assert "measured_barrier_slack" not in rep["explanation"]["missing"]

    mcap_m_rep = replay_mcap_flight_log(mcap_measured, slack_warning_threshold=0.5)
    assert mcap_m_rep["min_observed_slack"] == 0.3
    assert mcap_m_rep["near_miss_ticks"] == [2]
    assert mcap_m_rep["slack_measured_frames"] == 2
    assert mcap_m_rep["slack_analysis_status"] == "measured"
