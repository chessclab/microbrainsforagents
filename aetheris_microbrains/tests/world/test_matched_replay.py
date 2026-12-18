import pytest

pytest.importorskip("numpy")
pytest.importorskip("pydantic", minversion="2.6")
from aetheris_microbrains.world import simulation, replay


def test_matched_go2():
    record = simulation.collect("go2", 0, 120, backend="analytical")
    report = replay.go2(record)
    assert report == replay.go2(record)
    assert len(report["traces"]) == 120
    assert [
        r["tick"] for r in report["traces"] if r["shared_review"]["disagreement"]
    ] == [31, 47, 71]
    assert report["recovery_disagreements"] == 0
    assert report["action_difference_counts"] == {
        "damping_vs_zero": 16,
        "obstacle_tube": 2,
        "tube_and_dwell_independently_block": 8,
        "recovery_dwell": 3,
    }
    assert report["unattributed_ticks"] == []
    assert report["comparison_counts"]["shared_target_review"]["mismatched"] == 3
    assert report["comparison_counts"]["simulator_input"]["matched"] == 120
    assert report["comparison_counts"]["cbf"]["unavailable"] == 120
    assert replay.vector_match([1.0], [1.00001]) == "mismatched"
    assert (
        report["first_difference"],
        report["action_differences"],
        report["intervention_disagreements"],
    ) == (21, 29, 23)
    tick = report["traces"][20]
    assert tick["variants"]["original"]["reason"] == "admitted"
    assert tick["variants"]["target"]["reason"] == "constraint_violation"
    assert tick["disposition"] == "unmatched"


def test_panda_controls():
    report = replay.panda("analytical")
    assert len(report["pairs"]) == 6 and not report["control_authority"]
    assert not report["stationary"]["completed"]
    for pair in report["pairs"]:
        for arm in ("baseline", "guarded"):
            metrics = pair[arm]
            assert sum(s["duration_s"] for s in metrics["segments"]) == pytest.approx(
                metrics["waypoint_times_s"][-1]
            )
    assert all("waypoint_times_s" in p["guarded"] for p in report["pairs"])


def test_audit_does_not_change_controller():
    hil = simulation.hil
    spec = hil.HIL_ROBOT_SPECS["unitree_go2"]
    traces = []
    log = []
    for observer in (None, log):
        frames = []
        hil._run_analytical_episode(
            spec,
            steps=120,
            include_adversarial_vla=True,
            seed=0,
            guarded=True,
            native_lib=None,
            capture=frames,
            review_log=observer,
        )
        traces.append(frames)
    assert len(log) == 120 and traces[0] == traces[1]


def test_conditioned_linear_train_only():
    from aetheris_microbrains.world.experiment import conditioned_linear, forecast
    import numpy as np

    train = simulation.collect("panda", 0, 120, backend="analytical")
    held = simulation.collect("panda", 1, 120, backend="analytical", offset=0.02)
    predictor, params = conditioned_linear([train])
    assert np.isfinite(forecast(predictor, held, 10)).all()
    assert all(v > 0 for v in params["scale"])
    with pytest.raises(ValueError):
        conditioned_linear([train], ridge=0)
