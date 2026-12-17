"""Tests covering the 8 robotics roadmap proposals (R28 unified stack, VLA chunk verifier, C-ABI/ROS2, MCAP replay, RT bench, fleet-gate, CI)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest


def test_proposal1_unified_hardened_robotics_stack_and_step(tmp_path):
    from aetheris_microbrains.core.flight_recorder import verify_mcap_flight_log
    from aetheris_microbrains.core.robotics_runtime_factory import build_hardened_stack

    stack = build_hardened_stack(
        "go2",
        morphology="quadruped",
        enable_mpc=True,
        enable_reachability=False,
        enable_power_cbf=True,
        enable_rta_simplex=True,
        enable_conformal_margin=True,
        enable_flight_recorder=True,
        transport="canopen",
        execution_profile="simulation",
    )
    desc = stack.describe()
    assert desc["contracts_ok"] is True
    assert desc["power_cbf_installed"] is True
    assert desc["rta_simplex_installed"] is True
    assert desc["conformal_filter_installed"] is True
    assert desc["flight_recorder_installed"] is True
    assert desc["transport_adapter_installed"] is True

    chunk = [[0.2] * 12 for _ in range(4)]
    step_res = stack.step([0.0, 0.0, 0.3], chunk, safety_score=0.5)
    assert step_res["allowed"] is True
    assert len(step_res["action"]) == 12
    assert step_res["frame_hash"]

    mcap_out = tmp_path / "stack.mcap"
    stack.flight_recorder.export_mcap(mcap_out)
    assert verify_mcap_flight_log(mcap_out)["verified"] is True


def test_proposal2_rust_c_abi_header_and_optional_parity():
    repo_root = Path(__file__).resolve().parents[2]
    hdr = repo_root / "rust" / "aetheris-rt-core" / "include" / "aetheris_rt_core.h"
    assert hdr.is_file()
    txt = hdr.read_text(encoding="utf-8")
    for sym in (
        "aetheris_rt_cbf_watchdog_scale",
        "aetheris_rt_bus_current",
        "aetheris_rt_iso15066_ssm_speed",
        "aetheris_rt_iso15066_pfl_speed",
        "aetheris_rt_raised_cosine_blend",
    ):
        assert sym in txt

    from aetheris_microbrains.core.rust_shim import NativeRTGateLib

    lib = NativeRTGateLib.get(repo_root=repo_root)
    if lib is not None and hasattr(lib._lib, "aetheris_rt_iso15066_ssm_speed"):
        v = lib.iso15066_ssm_speed(2.0, 1.6, 0.05, 0.15, 5.0)
        assert 0.0 < v < 10.0
        assert lib.raised_cosine_blend(0, 10) == pytest.approx(0.0)
        assert lib.raised_cosine_blend(10, 10) == pytest.approx(1.0)


def test_proposal3_ros2_safety_controller_package_zero_heap_rt_hook():
    repo_root = Path(__file__).resolve().parents[2]
    pkg_dir = repo_root / "ros2_ws" / "src" / "aetheris_safety_controller"
    for rel in (
        "package.xml",
        "CMakeLists.txt",
        "aetheris_safety_controller_plugins.xml",
        "include/aetheris_safety_controller/aetheris_safety_controller.hpp",
        "src/aetheris_safety_controller.cpp",
        "launch/aetheris_safety_controller.launch.py",
    ):
        assert (pkg_dir / rel).is_file(), f"Missing ROS2 package file: {rel}"

    cpp = (pkg_dir / "src" / "aetheris_safety_controller.cpp").read_text(encoding="utf-8")
    rt_match = re.search(r"update_and_write_commands\([^)]*\)\s*\{(.*?)\n\}", cpp, re.S)
    assert rt_match is not None
    rt_body = rt_match.group(1)
    assert "new " not in rt_body and "malloc(" not in rt_body and "push_back(" not in rt_body


def test_proposal4_action_chunk_verifier_latency_continuity_and_variance():
    from aetheris_microbrains.core.vla_gating import ActionChunkVerifier

    class _SimpleDyn:
        def f(self, x):
            return [x[1], 0.0]

        def g(self, _x):
            return [[0.0], [1.0]]

    class _Backup:
        def compute_safe_action(self, _x):
            return [-0.5]

    verifier = ActionChunkVerifier(
        max_step_delta=0.4,
        max_accel_delta=0.5,
        crossfade_steps=3,
        variance_scale_threshold=0.2,
        max_variance_abort=0.8,
    )

    # Latency compensation advances x0 by dt * f(x0)
    res_ok = verifier.verify_chunk(
        [0.0, 1.0],
        [[2.0], [2.0], [2.0], [2.0]],
        dt=0.05,
        inference_latency_s=0.10,
        prev_action=[0.0],
        chunk_variance=[0.5],
        dynamics=_SimpleDyn(),
    )
    assert res_ok["verified_safe"] is True
    assert res_ok["compensated_x0"][0] == pytest.approx(0.1)
    assert res_ok["crossfade_applied"] is True
    assert res_ok["clamped_steps"] >= 1
    assert 0.25 <= res_ok["speed_scale"] < 1.0

    # Excess OOD variance aborts and engages backup controller
    res_abort = verifier.verify_chunk(
        [0.0, 0.0],
        [[1.0], [1.0]],
        chunk_variance=[0.95],
        backup_controller=_Backup(),
    )
    assert res_abort["verified_safe"] is False and res_abort["aborted"] is True
    assert res_abort["reason"] == "vla_variance_abort"
    assert res_abort["fallback_engaged"] is True and res_abort["fallback_action"] == [-0.5]

    # Non-finite input fails closed
    res_nan = verifier.verify_chunk([0.0, 0.0], [[float("nan")]])
    assert res_nan["verified_safe"] is False and res_nan["aborted"] is True


def test_proposal5_ci_has_headless_mujoco_job():
    repo_root = Path(__file__).resolve().parents[2]
    ci_txt = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "robotics-mujoco:" in ci_txt
    assert "MUJOCO_GL: osmesa" in ci_txt


def test_proposal6_mcap_forensic_verify_and_counterfactual_replay_cli(tmp_path, capsys):
    from aetheris_microbrains.cli import main as cli_main
    from aetheris_microbrains.core.flight_recorder import (
        FlightDataRecorder,
        replay_mcap_flight_log,
        verify_mcap_flight_log,
    )

    rec = FlightDataRecorder(capacity=16)
    rec.record(
        tick=1,
        timestamp_ns=1000,
        state={"x": 0.0},
        u_nominal={"u": [1.0]},
        u_filtered={"u": [1.0]},
        min_barrier_slack=0.2,
        aci_q_hat=0.0,
        token_id=None,
        status="ok",
    )
    rec.record(
        tick=2,
        timestamp_ns=2000,
        state={"x": 0.1},
        u_nominal={"u": [2.5]},
        u_filtered={"u": [2.5]},
        min_barrier_slack=0.01,
        aci_q_hat=0.0,
        token_id=None,
        status="near_miss",
    )
    mcap_path = tmp_path / "run.mcap"
    rec.export_mcap(mcap_path)

    v_rep = verify_mcap_flight_log(mcap_path)
    assert v_rep["verified"] is True and v_rep["frame_count"] == 2

    r_ok = replay_mcap_flight_log(mcap_path, slack_warning_threshold=0.05, hard_limits={"max_effort": 2.0})
    assert r_ok["verified"] is True
    assert r_ok["near_miss_count"] == 1 and r_ok["near_miss_ticks"] == [2]
    assert len(r_ok["hard_limit_violations"]) == 1
    assert r_ok["policy_passed"] is False

    rc_fail = cli_main(["replay-mcap", str(mcap_path), "--max-effort", "2.0", "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["near_miss_count"] == 1

    rc_ok = cli_main(["replay-mcap", str(mcap_path), "--max-effort", "3.0", "--json"])
    assert rc_ok == 0


def test_proposal7_realtime_jitter_benchmark_and_doctor_flag(capsys):
    from aetheris_microbrains.doctor import main as doctor_main, run_realtime_jitter_benchmark

    bench = run_realtime_jitter_benchmark(iterations=12, period_ms=0.5)
    assert bench["iterations"] == 12
    assert bench["exec_wcet_us"] >= bench["exec_p99_us"] >= bench["exec_p50_us"] >= 0.0
    assert bench["jitter_max_us"] >= bench["jitter_p50_us"] >= 0.0

    rc = doctor_main(["--rt", "--bench", "--bench-iters", "10", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert "benchmark" in out and out["benchmark"]["iterations"] == 10
    assert rc in (0, 1)


def test_proposal8_fleet_gate_cli_plans_and_checks_separation(capsys):
    from aetheris_microbrains.cli import main as cli_main

    rc = cli_main(["fleet-gate", "--min-separation", "0.5", "--zenoh-prefix", "aetheris/test", "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True
    assert rep["plan"]["assignments"]["t1"] in {"r1", "r2"}
    assert "r1" in rep["controls"] and "r2" in rep["controls"]


def test_factory_resolves_optional_cbf_protocol_and_rl_extensions():
    from aetheris_microbrains.core.robotics_runtime_factory import (
        ROBOTICS_EXTENSION_NAMES,
        build_hardened_stack,
        list_robotics_extensions,
        resolve_robotics_extension,
    )

    assert list_robotics_extensions() == ROBOTICS_EXTENSION_NAMES
    assert len(ROBOTICS_EXTENSION_NAMES) == 11
    for ext_name in ROBOTICS_EXTENSION_NAMES:
        cls = resolve_robotics_extension(ext_name)
        assert callable(cls)

    stack = build_hardened_stack(
        extensions=("safety_protocols", "shielded_rl", "cvar_multimodal_cbf")
    )
    desc = stack.describe()
    assert desc["extensions"] == ["cvar_multimodal_cbf", "safety_protocols", "shielded_rl"]
    assert "resolved cvar_multimodal_cbf" in desc["notes"]["extensions"]

    with pytest.raises(ValueError, match="unknown robotics extension"):
        resolve_robotics_extension("nonexistent_cbf")


def test_factory_all_transports_assemble_cleanly():
    from aetheris_microbrains.core.robotics_runtime_factory import build_hardened_stack

    for transport_name in ("canopen", "ethercat", "ros2", "unitree"):
        stack = build_hardened_stack(transport=transport_name, enable_reachability=False)
        assert stack.transport_adapter is not None
        assert stack.describe()["transport_adapter_installed"] is True

    ros2_stack = build_hardened_stack(transport="ros2", enable_reachability=False)
    assert ros2_stack.transport_adapter["protocol"] == "ros2"
    assert callable(ros2_stack.transport_adapter["evaluator"])


def test_hardened_stack_step_invokes_pipeline_and_enforces_denial():
    from aetheris_microbrains.core.robotics_runtime_factory import build_hardened_stack

    stack = build_hardened_stack("go2", enable_reachability=False)
    calls = []
    orig_step = stack.pipeline.step

    def _spy_step(plan_step, **kwargs):
        res = orig_step(plan_step, **kwargs)
        calls.append(res)
        return res

    frames = []
    record = stack.flight_recorder.record

    def record_after_pipeline(**kwargs):
        assert len(calls) == len(frames) + 1
        frames.append((kwargs["status"], list(kwargs["u_filtered"]["u"])))
        return record(**kwargs)

    stack.flight_recorder.record = record_after_pipeline
    stack.pipeline.step = _spy_step
    chunk = [[0.1] * 12 for _ in range(2)]
    ok_res = stack.step([0.0, 0.0, 0.3], chunk)
    assert len(calls) == 1
    assert ok_res["allowed"] is True
    assert ok_res["pipeline_result"] is not None
    assert ok_res["pipeline_result"]["admitted"] is True

    # Stale observation causes WholeBodySafetyPipeline to reject and stack must deny + zero action
    stale_res = stack.step([0.0, 0.0, 0.3], chunk, state_observed_at_s=0.0, now_s=10.0)
    assert len(calls) == 2
    assert stale_res["allowed"] is False
    assert stale_res["pipeline_result"]["admitted"] is False
    assert all(v == 0.0 for v in stale_res["action"])
    assert [s.split(":")[1] for s, _ in frames] == ["allow", "safe_halt"]
    assert [u for _, u in frames] == [ok_res["action"], stale_res["action"]]


def test_contract_book_rejects_cyclic_and_self_loop_guarantees():
    from aetheris_microbrains.core.component_contract import (
        Contract,
        ContractBook,
        ContractCompositionError,
    )

    # Ungrounded cycle A(y->x) and B(x->y) with empty environment must fail
    cyclic = ContractBook(environment=set())
    cyclic.register(Contract("a", assumptions=frozenset({"y"}), guarantees=frozenset({"x"})))
    cyclic.register(Contract("b", assumptions=frozenset({"x"}), guarantees=frozenset({"y"})))
    ok, missing = cyclic.check()
    assert ok is False
    assert missing == {"a": ["y"], "b": ["x"]}
    with pytest.raises(ContractCompositionError):
        cyclic.require_composed()

    # 3-node ungrounded cycle P(w->u), Q(u->v), R(v->w) must also fail
    tri = ContractBook(environment=set())
    tri.register(Contract("p", assumptions=frozenset({"w"}), guarantees=frozenset({"u"})))
    tri.register(Contract("q", assumptions=frozenset({"u"}), guarantees=frozenset({"v"})))
    tri.register(Contract("r", assumptions=frozenset({"v"}), guarantees=frozenset({"w"})))
    assert tri.check() == (False, {"p": ["w"], "q": ["u"], "r": ["v"]})
    # Single-contract self-loop is rejected at Contract construction
    with pytest.raises(ValueError, match="assume what it guarantees"):
        Contract("c", assumptions=frozenset({"z"}), guarantees=frozenset({"z"}))

    # Acyclic chain grounded in environment passes
    grounded = ContractBook(environment={"init"})
    grounded.register(Contract("a", assumptions=frozenset({"init"}), guarantees=frozenset({"mid"})))
    grounded.register(Contract("b", assumptions=frozenset({"mid"}), guarantees=frozenset({"done"})))
    assert grounded.check() == (True, {})


def test_hardened_stack_step_fails_closed_on_invalid_pipeline_result():
    from types import SimpleNamespace
    from aetheris_microbrains.core.robotics_runtime_factory import build_hardened_stack

    chunk = [[0.1] * 12 for _ in range(2)]

    for bad_return in (None, {}, {"admitted": "false"}, {"admitted": 1}, {"admitted": None}, ("ok",)):
        stack = build_hardened_stack("go2", enable_reachability=False)
        stack.pipeline = SimpleNamespace(morphology="unitree:go2", step=lambda *a, **kw: bad_return)
        res = stack.step([0.0, 0.0, 0.3], chunk)
        assert res["allowed"] is False
        assert all(v == 0.0 for v in res["action"])
        assert res["pipeline_result"]["admitted"] is False
        assert res["pipeline_result"]["error"] == "invalid_pipeline_result_contract"

    stack_exc = build_hardened_stack("go2", enable_reachability=False)

    def _boom(*args, **kwargs):
        raise RuntimeError("planner crashed")

    stack_exc.pipeline = SimpleNamespace(morphology="unitree:go2", step=_boom)
    res_exc = stack_exc.step([0.0, 0.0, 0.3], chunk)
    assert res_exc["allowed"] is False
    assert all(v == 0.0 for v in res_exc["action"])
    assert res_exc["pipeline_result"] == {"admitted": False, "error": "pipeline_step_exception:RuntimeError"}

    stack_nostep = build_hardened_stack("go2", enable_reachability=False)
    stack_nostep.pipeline = SimpleNamespace(morphology="unitree:go2")
    res_nostep = stack_nostep.step([0.0, 0.0, 0.3], chunk)
    assert res_nostep["allowed"] is False
    assert all(v == 0.0 for v in res_nostep["action"])
    assert res_nostep["pipeline_result"] == {"admitted": False, "error": "invalid_pipeline_missing_step"}
