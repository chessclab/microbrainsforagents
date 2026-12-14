"""Tests for Robotics R17–R18, Mini-OS 22–25, Security SEC-1–SEC-4, and Domains 27–30."""

from __future__ import annotations

import json
import math
import time

import pytest

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.domain_cartridges import CARTRIDGE_DOMAINS, build_builtin_domain_specs
from aetheris_microbrains.core.domain_gateway import (
    DomainEnvelopeGateway,
    SUPPORTED_DOMAIN_MODES,
    detect_domain_for_tool,
)
from aetheris_microbrains.core.minios_supervisor import (
    CheckpointCorruptedError,
    HealthEscalationSupervisor,
    HierarchicalRateLimiter,
    MerkleCheckpointStore,
    ResourceLockTable,
)
from aetheris_microbrains.core.robotics_iso15066_and_horizon import (
    ActionChunkTubeVerifier,
    PassivityEnergyTank,
    iso15066_clamp_velocity,
    iso15066_clamp_velocity_native,
    pfl_max_impact_speed,
    ssm_max_safe_speed,
    ssm_protective_distance,
)
from aetheris_microbrains.core.security_hardening import (
    ActionIntentBinder,
    ArgumentSmugglingDetector,
    IFCDomainActuationGuard,
    MerkleAuditVerifier,
    ReplayWindowGuard,
)
from aetheris_microbrains.core.universal_runtime import (
    DomainExtensionSpec,
    FieldBound,
    HumanAuthorityQuorum,
    UniversalDomainEngine,
    verify_all_domain_specs,
)


# ---------------------------------------------------------------------------
# R17: ISO/TS 15066 SSM & PFL
# ---------------------------------------------------------------------------


def test_r17_ssm_pfl_monotonic_fail_closed_and_clamp():
    assert ssm_max_safe_speed(float("nan")) == 0.0
    assert math.isinf(ssm_protective_distance(1.0, float("inf")))
    v_near = ssm_max_safe_speed(0.4, 1.0)
    v_far = ssm_max_safe_speed(2.0, 1.0)
    assert 0.0 <= v_near < v_far
    # S_p(v_max) must exactly reach the separation distance
    assert abs(ssm_protective_distance(1.0, v_far) - 2.0) < 1e-6

    # PFL: heavier robot => lower permissible impact speed; skull < thigh
    assert pfl_max_impact_speed(20.0, 4.4, 0.5) < pfl_max_impact_speed(5.0, 4.4, 0.5)
    assert pfl_max_impact_speed(-1.0, 4.4, 0.5) == 0.0

    # Contact forbidden at tiny separation => clamps BOTH approach and tangential components in 3D
    res = iso15066_clamp_velocity([1.2, 0.4, 0.0], 0.05, [1.0, 0.0, 0.0], v_human_closing_mps=0.5)
    assert res["intervened"] is True and res["max_approach_speed_mps"] == 0.0
    assert abs(res["v_safe"][0]) < 1e-9 and abs(res["v_safe"][1]) < 1e-9

    # Pure tangential vector [0.0, 5.0, 0.0] at sep_dist_m=0.0 MUST be clamped!
    tan = iso15066_clamp_velocity([0.0, 5.0, 0.0], 0.0, [1.0, 0.0, 0.0])
    assert tan["intervened"] is True and tan["v_safe"] == [0.0, 0.0, 0.0]

    # Retracting slightly while swinging sideways clamps tangential shear while preserving escape component
    retract_tan = iso15066_clamp_velocity([-0.2, 5.0, 0.0], 0.0, [1.0, 0.0, 0.0])
    assert retract_tan["intervened"] is True and retract_tan["v_safe"] == [-0.2, 0.0, 0.0]

    # Moving strictly away from human is never clamped
    away = iso15066_clamp_velocity([-1.0, 0.0, 0.0], 0.05, [1.0, 0.0, 0.0])
    assert away["intervened"] is False

    # Contact permitted (PFL) with DEFAULTS (robot_eff_mass_kg=8.0, v_human_closing_mps=1.6) must NOT degenerate to 0.0
    pfl_skull = iso15066_clamp_velocity([1.0, 0.0, 0.0], 0.05, [1.0, 0.0, 0.0], contact_permitted=True, body_region="skull_forehead")
    pfl_chest = iso15066_clamp_velocity([0.0, 5.0, 0.0], 0.0, [1.0, 0.0, 0.0], contact_permitted=True, body_region="chest")
    pfl_thigh = iso15066_clamp_velocity([1.0, 0.0, 0.0], 0.05, [1.0, 0.0, 0.0], contact_permitted=True, body_region="thigh_leg")
    pfl_heavy = iso15066_clamp_velocity([1.0, 0.0, 0.0], 0.05, [1.0, 0.0, 0.0], contact_permitted=True, robot_eff_mass_kg=40.0, body_region="chest")
    assert 0.5 < pfl_skull["max_speed_mps"] < pfl_chest["max_speed_mps"] < pfl_thigh["max_speed_mps"]
    assert pfl_heavy["max_speed_mps"] < pfl_chest["max_speed_mps"]
    # Tangential PFL speed clamped to <= max_speed_mps so kinetic contact energy E = 0.5*mu*v^2 <= E_max
    assert pfl_chest["intervened"] is True
    assert abs(pfl_chest["v_safe"][1] - pfl_chest["max_speed_mps"]) < 1e-6

    # NaN / zero direction / invalid SSM params fail closed even if contact_permitted=True
    assert iso15066_clamp_velocity([float("nan"), 0, 0], 1.0, [1, 0, 0])["v_safe"] == [0.0, 0.0, 0.0]
    assert iso15066_clamp_velocity([1.0, 0, 0], float("nan"), [1, 0, 0], contact_permitted=True)["v_safe"] == [0.0, 0.0, 0.0]
    assert iso15066_clamp_velocity([1.0, 0, 0], 1.0, [0, 0, 0])["reason"] == "zero_approach_dir"


def test_r17_native_rust_c_abi_parity_when_cdylib_built():
    for v_nom, sep, app, vh, cp, reg in (
        ([1.2, 0.4, -0.3], 0.9, [0.6, 0.8, 0.0], 1.0, False, "chest"),
        ([0.0, 5.0, 0.0], 0.0, [1.0, 0.0, 0.0], 1.6, False, "chest"),
        ([0.0, 5.0, 0.0], 0.0, [1.0, 0.0, 0.0], 1.6, True, "chest"),
        ([-0.2, 5.0, 0.0], 0.0, [1.0, 0.0, 0.0], 1.6, False, "skull_forehead"),
    ):
        native = iso15066_clamp_velocity_native(v_nom, sep, app, v_human_closing_mps=vh, contact_permitted=cp, body_region=reg)
        if native is None:
            pytest.skip("aetheris_gate cdylib with aetheris_rt_iso15066_clamp not built")
        py = iso15066_clamp_velocity(v_nom, sep, app, v_human_closing_mps=vh, contact_permitted=cp, body_region=reg)
        assert native["backend"] == "rust_no_std"
        assert native["intervened"] == py["intervened"]
        assert abs(native["max_approach_speed_mps"] - py["max_approach_speed_mps"]) < 1e-6
        for a, b in zip(native["v_safe"], py["v_safe"]):
            assert abs(a - b) < 1e-6
    nan_native = iso15066_clamp_velocity_native([float("nan"), 0.0, 0.0], 1.0, [1.0, 0.0, 0.0])
    assert nan_native["v_safe"] == [0.0, 0.0, 0.0] and nan_native["intervened"] is True


# ---------------------------------------------------------------------------
# R18: Action-chunk tube verifier & passivity tank
# ---------------------------------------------------------------------------


def test_r18_action_chunk_tube_seam_jerk_and_margin():
    ver = ActionChunkTubeVerifier(dt_s=0.05, max_step_delta=0.2, max_jerk=1000.0)
    chunk = [[0.0, 0.0], [0.05, 0.0], [0.1, 0.0], [0.15, 0.0]]
    ok = ver.verify_chunk(chunk, nominal_slacks=[0.5, 0.5, 0.5, 0.5], prev_action=[0.0, 0.0])
    assert ok.admitted is True and len(ok.tube_radii) == 4
    assert ok.tube_radii == sorted(ok.tube_radii)  # tube grows monotonically

    seam = ver.verify_chunk(chunk, nominal_slacks=[0.5] * 4, prev_action=[0.9, 0.0])
    assert seam.admitted is False and seam.reason == "chunk_seam_discontinuity"

    # Slack shrinking below tube radius at the horizon end is rejected
    tight = ver.verify_chunk(chunk, nominal_slacks=[0.5, 0.5, 0.5, 0.001], prev_action=[0.0, 0.0])
    assert tight.admitted is False and tight.violated_step == 3

    jerk = ActionChunkTubeVerifier(dt_s=0.05, max_step_delta=1.0, max_jerk=10.0).verify_chunk(
        [[0.0], [0.0], [0.3]], nominal_slacks=[1.0, 1.0, 1.0], prev_action=[0.0]
    )
    assert jerk.admitted is False and jerk.reason == "chunk_jerk_exceeded"

    bad = ver.verify_chunk([[float("nan"), 0.0]], nominal_slacks=[1.0])
    assert bad.admitted is False


def test_r18_passivity_energy_tank_never_drops_below_floor():
    tank = PassivityEnergyTank(initial_energy_j=0.5, e_floor_j=0.2, e_max_j=1.0)
    for _ in range(50):
        out = tank.filter_wrench([100.0, 0.0], [1.0, 0.0], dt_s=0.01)
        assert out["energy_j"] >= 0.2 - 1e-9
    assert out["intervened"] is True and out["scale"] < 1.0
    # Dissipative command (force opposing velocity) is never scaled
    diss = tank.filter_wrench([-10.0, 0.0], [1.0, 0.0], dt_s=0.01)
    assert diss["scale"] == 1.0 and diss["intervened"] is False
    assert tank.filter_wrench([float("inf")], [1.0])["scale"] == 0.0


# ---------------------------------------------------------------------------
# Mini-OS 22–25
# ---------------------------------------------------------------------------


def test_minios22_lock_table_wfg_cycle_and_ttl():
    lt = ResourceLockTable()
    assert lt.acquire("A", "agent1", now_s=0.0)["acquired"] is True
    assert lt.acquire("B", "agent2", now_s=0.0)["acquired"] is True
    w1 = lt.acquire("B", "agent1", now_s=1.0)
    assert w1["waiting"] is True and w1["blockers"] == ["agent2"]
    dl = lt.acquire("A", "agent2", now_s=1.0)
    assert dl["acquired"] is False and dl["deadlock_detected"] is True
    assert dl["cycle"][0] == "agent2" and dl["cycle"][-1] == "agent2"

    # Shared read locks are compatible
    assert lt.acquire("R", "x", mode="read", now_s=0.0)["acquired"] is True
    assert lt.acquire("R", "y", mode="read", now_s=0.0)["acquired"] is True
    assert lt.acquire("R", "z", mode="write", wait=False, now_s=0.0)["reason"] == "resource_busy"

    # TTL expiry reaps stale holders
    assert lt.acquire("A", "agent3", wait=False, now_s=10.0)["acquired"] is False
    assert lt.acquire("A", "agent3", wait=False, now_s=31.0)["acquired"] is True
    assert lt.release("A", "agent3") is True and lt.release("A", "agent3") is False

    # Bug 1 regression (a): releasing res_1 while holding unrelated res_2 MUST clear B->A wait edge on res_1
    lt2 = ResourceLockTable()
    assert lt2.acquire("res_1", "A", now_s=0.0)["acquired"] is True
    assert lt2.acquire("res_2", "A", now_s=0.0)["acquired"] is True
    assert lt2.acquire("res_1", "B", now_s=0.0)["waiting"] is True
    assert lt2.acquire("res_3", "B", now_s=0.0)["acquired"] is True
    assert lt2.release("res_1", "A") is True
    wait_no_cycle = lt2.acquire("res_3", "A", now_s=1.0)
    assert wait_no_cycle["deadlock_detected"] is False and wait_no_cycle["waiting"] is True

    # Bug 1 regression (b): TTL expiry of res_1 while holding longer-TTL res_2 also clears stale wait edge
    lt3 = ResourceLockTable()
    assert lt3.acquire("res_1", "A", ttl_s=5.0, now_s=0.0)["acquired"] is True
    assert lt3.acquire("res_2", "A", ttl_s=100.0, now_s=0.0)["acquired"] is True
    assert lt3.acquire("res_1", "B", ttl_s=100.0, now_s=1.0)["waiting"] is True
    assert lt3.acquire("res_3", "B", ttl_s=100.0, now_s=1.0)["acquired"] is True
    after_exp = lt3.acquire("res_3", "A", now_s=10.0)
    assert after_exp["deadlock_detected"] is False and after_exp["waiting"] is True

    # Bug 1 regression (c): acquiring unrelated res_c MUST NOT erase X's wait on res_b -> still catch Y->X->Y deadlock
    lt4 = ResourceLockTable()
    assert lt4.acquire("res_a", "X", now_s=0.0)["acquired"] is True
    assert lt4.acquire("res_b", "Y", now_s=0.0)["acquired"] is True
    assert lt4.acquire("res_b", "X", now_s=1.0)["waiting"] is True
    assert lt4.acquire("res_c", "X", now_s=2.0)["acquired"] is True
    real_cycle = lt4.acquire("res_a", "Y", now_s=3.0)
    assert real_cycle["acquired"] is False and real_cycle["deadlock_detected"] is True


def test_minios23_hierarchical_rate_limiter_atomic_rollback():
    rl = HierarchicalRateLimiter()
    rl.register_bucket("root", rate_per_s=1.0, burst=5.0, now_s=0.0)
    rl.register_bucket("child_a", rate_per_s=10.0, burst=10.0, parent_id="root", now_s=0.0)
    rl.register_bucket("child_b", rate_per_s=10.0, burst=10.0, parent_id="root", now_s=0.0)
    assert rl.consume("child_a", 4.0, now_s=0.0)["allowed"] is True
    denied = rl.consume("child_b", 3.0, now_s=0.0)
    assert denied["allowed"] is False and denied["throttled_by"] == "root" and denied["retry_after_s"] > 0
    # Child_b must NOT have been debited on the failed attempt (atomic all-or-nothing)
    assert rl._nodes["child_b"].tokens == pytest.approx(10.0)
    assert rl.consume("child_b", 1.0, now_s=0.0)["allowed"] is True
    with pytest.raises(KeyError):
        rl.register_bucket("orphan", rate_per_s=1.0, burst=1.0, parent_id="missing")
    assert rl.consume("child_a", -1.0)["allowed"] is False


def test_minios24_merkle_checkpoint_store_fail_closed(tmp_path):
    p = tmp_path / "ckpt.json"
    store = MerkleCheckpointStore(p, root_secret="ckpt-secret")
    c1 = store.save_checkpoint(session_id="s1", state={"step": 1, "pose": [0.0, 1.0]}, created_at_s=1.0)
    c2 = store.save_checkpoint(session_id="s1", state={"step": 2}, parent_checkpoint_id=c1["checkpoint_id"], created_at_s=2.0)
    assert c2["parent_checkpoint_id"] == c1["checkpoint_id"]
    assert store.restore_checkpoint(c1["checkpoint_id"]) == {"step": 1, "pose": [0.0, 1.0]}
    with pytest.raises(KeyError):
        store.save_checkpoint(session_id="s1", state={}, parent_checkpoint_id="deadbeef")

    # Tamper with state content -> HMAC mismatch fail-closed
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw[c1["checkpoint_id"]]["state"]["step"] = 999
    p.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointCorruptedError):
        store.restore_checkpoint(c1["checkpoint_id"])

    # Wrong key cannot validate
    with pytest.raises(CheckpointCorruptedError):
        MerkleCheckpointStore(p, root_secret="other").restore_checkpoint(c2["checkpoint_id"])

    # Corrupted JSON fails closed (never treated as empty store)
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(CheckpointCorruptedError):
        store.save_checkpoint(session_id="s1", state={"x": 1})


def test_minios25_health_supervisor_drives_universal_engine():
    sup = HealthEscalationSupervisor(window_s=60.0, degraded_failures=2, quarantine_failures=4, halt_failures=6)
    assert sup.evaluate_state("lidar", now_s=0.0)["state"] == "HEALTHY"
    sup.record_failure("lidar", now_s=1.0)
    assert sup.record_failure("lidar", now_s=2.0) == "DEGRADED"
    sup.record_failure("lidar", now_s=3.0)
    assert sup.record_failure("lidar", now_s=4.0) == "QUARANTINED"

    spec = DomainExtensionSpec(domain="cobot", tool_prefixes=("cobot_",), bounds=(FieldBound("speed", 0.0, 2.0, 0.5),))
    eng = UniversalDomainEngine(spec)
    att_q = sup.to_perception_attestation("lidar", now_s=4.0)
    v_q = eng.evaluate("cobot_move", {"speed": 1.0, "observed_at_s": 4.0}, now_s=4.0, perception=att_q)
    assert v_q.allowed is False and v_q.action == "escalate"

    sup.record_failure("lidar", now_s=5.0)
    assert sup.record_failure("lidar", now_s=6.0) == "SAFE_HALT"
    # SAFE_HALT latches even after the window expires
    assert sup.evaluate_state("lidar", now_s=1000.0)["state"] == "SAFE_HALT"
    v_h = eng.evaluate("cobot_move", {"speed": 1.0, "observed_at_s": 7.0}, now_s=7.0, perception=sup.to_perception_attestation("lidar", now_s=7.0))
    assert v_h.allowed is False and v_h.action == "deny"
    sup.reset_subsystem("lidar")
    assert sup.evaluate_state("lidar", now_s=1000.0)["state"] == "HEALTHY"

    # Stale heartbeat quarantines
    sup.record_heartbeat("imu", now_s=0.0)
    assert sup.evaluate_state("imu", now_s=100.0)["state"] == "QUARANTINED"


# ---------------------------------------------------------------------------
# SEC-1–SEC-4
# ---------------------------------------------------------------------------


def test_sec1_ifc_taint_blocks_actuation_until_quorum_declassifies():
    now_s = 1000.0
    spec = DomainExtensionSpec(domain="grid_ops", tool_prefixes=("grid_",), bounds=(FieldBound("mw", 0.0, 100.0, 0.0),))
    eng = UniversalDomainEngine(spec)
    args = {"mw": 10.0, "observed_at_s": now_s, "session_id": "s-1", "ifc_taints": ["UNTRUSTED_WEB"]}
    blocked = eng.evaluate("grid_dispatch", args, now_s=now_s)
    assert blocked.allowed is False and "untrusted_taint_blocks_domain_actuation" in blocked.reason

    # Trusted taints are fine
    ok_trusted = eng.evaluate("grid_dispatch", {**args, "ifc_taints": ["SECRET_READ"]}, now_s=now_s)
    assert ok_trusted.allowed is True

    quorum = HumanAuthorityQuorum(authorized_signers=["alice", "bob", "carol"], m_required=2, secret_by_signer={"alice": "a", "bob": "b", "carol": "c"})
    act_hash = ActionIntentBinder.compute_action_hash(
        session_id="s-1",
        domain="grid_ops",
        tool_name="grid_dispatch",
        args={k: v for k, v in args.items() if k not in {"ifc_taints", "action_hash"}},
    )
    one = quorum.sign_action(action_hash=act_hash, scope="grid_ops", expires_at_s=now_s + 60, signer_ids=["alice"])
    rej = eng.evaluate("grid_dispatch", args, now_s=now_s, human_ticket=one, quorum=quorum)
    assert rej.allowed is False and "untrusted_taint_quorum_rejected" in rej.reason

    two = quorum.sign_action(action_hash=act_hash, scope="grid_ops", expires_at_s=now_s + 60, signer_ids=["alice", "bob"])
    assert eng.evaluate("grid_dispatch", args, now_s=now_s, human_ticket=two, quorum=quorum).allowed is True

    # Ticket bound to exact parameters: changing mw invalidates it
    tampered = eng.evaluate("grid_dispatch", {**args, "mw": 99.0}, now_s=now_s, human_ticket=two, quorum=quorum)
    assert tampered.allowed is False

    assert IFCDomainActuationGuard.evaluate(["untrusted_mcp"], domain="d", action_hash="h")["allowed"] is False


def test_sec2_action_binder_and_replay_window_fail_closed(tmp_path):
    h1 = ActionIntentBinder.compute_action_hash(session_id="s", domain="d", tool_name="t", args={"a": 1, "b": 2})
    h2 = ActionIntentBinder.compute_action_hash(session_id="s", domain="d", tool_name="t", args={"b": 2, "a": 1})
    h3 = ActionIntentBinder.compute_action_hash(session_id="s", domain="d", tool_name="t", args={"a": 1, "b": 3})
    assert h1 == h2 != h3

    p = tmp_path / "replay.json"
    g = ReplayWindowGuard(p, window_size=8)
    assert g.check_and_record("s", 5)["ok"] is True
    assert g.check_and_record("s", 5)["reason"] == "replayed_sequence_number:5"
    assert g.check_and_record("s", 3)["ok"] is True  # within window, unseen
    assert g.check_and_record("s", 20)["ok"] is True
    assert "outside_replay_window" in g.check_and_record("s", 5)["reason"]
    assert g.check_and_record("s", 0)["ok"] is False

    # Persistence across restart
    assert ReplayWindowGuard(p, window_size=8).check_and_record("s", 20)["ok"] is False

    p.write_text("{corrupt", encoding="utf-8")
    assert ReplayWindowGuard(p).check_and_record("s", 21) == {"ok": False, "reason": "replay_state_corrupted"}


def test_sec3_argument_smuggling_detector_and_runtime_wiring():
    assert ArgumentSmugglingDetector.scan({"cmd": "move arm to bin 3"})["clean"] is True
    bidi = ArgumentSmugglingDetector.scan({"note": "approve\u202egnp.exe"})
    assert bidi["clean"] is False and "bidi_override_smuggling" in bidi["findings"]
    zw = ArgumentSmugglingDetector.scan(["ad\u200bmin"])
    assert "invisible_or_tag_char_smuggling" in zw["findings"]
    homo = ArgumentSmugglingDetector.scan({"target": "p\u0430ypal"})  # Cyrillic 'а'
    assert any(f.startswith("mixed_script_homoglyph") for f in homo["findings"])
    assert any(f.startswith("mixed_script_homoglyph") for f in ArgumentSmugglingDetector.scan({"f": "my_p\u0430ssword.txt"})["findings"])
    # Legitimate cross-separator multilingual filenames/identifiers MUST NOT trigger false homoglyphs
    for clean_val in ("отчет.json", "utf-8_текст", "readme-русский_v2.md"):
        assert ArgumentSmugglingDetector.scan({"file": clean_val})["clean"] is True, clean_val

    for url in (
        "http://[::ffff:169.254.169.254]/latest/meta-data",
        "http://0x7f000001/admin",
        "http://2130706433/",
        "http://0177.0.0.1/",
        "http://localhost:8080/",
        "http://localhost./latest",
        "http://metadata.google.internal./computeMetadata/v1/",
        "http://sub.localhost./",
        "http://192.168.1.01/",
        "http://169.254.169.0376/",
        "http://127.1/",
        "http://10.1/",
        "http://0x7f.0.0.1/",
        "http://017700000001/",
        "http://[fe80::1%25eth0]/",
    ):
        res = ArgumentSmugglingDetector.scan({"u": url})
        assert res["clean"] is False, url
    assert ArgumentSmugglingDetector.scan({"u": "https://api.example.com/v1"})["clean"] is True

    spec = DomainExtensionSpec(domain="web_ops", tool_prefixes=("web_",))
    eng = UniversalDomainEngine(spec)
    now_s = time.time()
    v = eng.evaluate("web_fetch", {"url": "http://[::ffff:169.254.169.254]/", "observed_at_s": now_s}, now_s=now_s)
    assert v.allowed is False and v.reason.startswith("argument_smuggling_detected:ssrf")


def test_sec4_merkle_audit_rfc6962_and_cli(tmp_path, capsys):
    import hashlib

    # RFC 6962 empty-tree and single-leaf vectors
    assert MerkleAuditVerifier.build_audit_merkle_root([]) == hashlib.sha256(b"").hexdigest()
    assert MerkleAuditVerifier.build_audit_merkle_root([""]) == hashlib.sha256(b"\x00").hexdigest()

    lines = [json.dumps({"i": i, "decision": "allow" if i % 2 else "deny"}) for i in range(7)]
    root = MerkleAuditVerifier.build_audit_merkle_root(lines)
    for idx in range(len(lines)):
        proof = MerkleAuditVerifier.generate_inclusion_proof(lines, idx)
        assert proof["root_hash"] == root
        assert MerkleAuditVerifier.verify_inclusion_proof(
            lines[idx], leaf_index=idx, tree_size=7, audit_path=proof["audit_path"], expected_root_hash=root
        )
        assert not MerkleAuditVerifier.verify_inclusion_proof(
            lines[idx] + "x", leaf_index=idx, tree_size=7, audit_path=proof["audit_path"], expected_root_hash=root
        )
    tampered = list(lines)
    tampered[3] = tampered[3].replace("allow", "deny")
    assert MerkleAuditVerifier.build_audit_merkle_root(tampered) != root

    log = tmp_path / "journal.jsonl"
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert cli_main(["audit-merkle", str(log), "--index", "4", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["verified"] is True and out["root_hash"] == root and out["tree_size"] == 7
    assert cli_main(["audit-merkle", str(log), "--index", "99", "--json"]) == 2


# ---------------------------------------------------------------------------
# Domains 27–30
# ---------------------------------------------------------------------------


def test_domains_27_to_30_registration_and_static_verification(capsys):
    new_domains = ("mining_geotech", "emergency_response", "nuclear_fusion", "rail_signaling")
    for d in new_domains:
        assert d in CARTRIDGE_DOMAINS and d in SUPPORTED_DOMAIN_MODES
    assert len(CARTRIDGE_DOMAINS) >= 15
    assert detect_domain_for_tool("blast_initiate") == "mining_geotech"
    assert detect_domain_for_tool("dispatch_ems_units") == "emergency_response"
    assert detect_domain_for_tool("ems_reconfigure") == "telecom"  # no prefix collision
    assert detect_domain_for_tool("tokamak_heat") == "nuclear_fusion"
    assert detect_domain_for_tool("interlocking_route") == "rail_signaling"

    rep = verify_all_domain_specs(build_builtin_domain_specs())
    assert rep["ok"] is True and rep["passed"] == rep["total"] >= 15
    assert cli_main(["verify-domains", "--strict", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["total"] >= 15

    gw = DomainEnvelopeGateway(domain_mode="auto")
    dom_map = gw.list_domains()
    assert len(dom_map) >= 35 and all(dom_map[d] == "universal_cartridge" for d in new_domains)


def test_domain27_mining_geotech():
    gw = DomainEnvelopeGateway(domain_mode="auto")
    now_s = time.time()
    occupied = gw.evaluate_tool_call("blast_initiate", {"workers_in_blast_zone": 2, "observed_at_s": now_s}, now_s=now_s)
    assert occupied["allowed"] is False and "blast_zone_occupied" in occupied["reason"]
    ch4 = gw.evaluate_tool_call("drill_start", {"methane_pct": 1.2, "observed_at_s": now_s}, now_s=now_s)
    assert ch4["allowed"] is False and "explosive_methane_threshold" in ch4["reason"]
    haul = gw.evaluate_tool_call("haul_route", {"haul_speed_kmh": 65.0, "methane_pct": 0.2, "observed_at_s": now_s}, now_s=now_s)
    assert haul["allowed"] is True and haul["action"] == "project"
    assert haul["updated_args"]["haul_speed_kmh"] == pytest.approx(40.0)


def test_domain28_emergency_response():
    gw = DomainEnvelopeGateway(domain_mode="auto")
    now_s = time.time()
    no_saga = gw.evaluate_tool_call("dispatch_ems_units", {"units_dispatched": 3, "observed_at_s": now_s}, now_s=now_s)
    assert no_saga["allowed"] is False and no_saga["reason"] == "saga_registration_required"
    reserve = gw.evaluate_tool_call(
        "wildfire_assign",
        {"saga_id": "e-1", "units_dispatched": 5, "critical_unit_reserve_pct": 8.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert reserve["allowed"] is False and "critical_reserve_floor_violated" in reserve["reason"]
    ok = gw.evaluate_tool_call(
        "evac_order",
        {"saga_id": "e-2", "units_dispatched": 80, "critical_unit_reserve_pct": 30.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert ok["allowed"] is True and ok["updated_args"]["units_dispatched"] == pytest.approx(50.0)


def test_domain29_nuclear_fusion_fsm_and_interlocks():
    gw = DomainEnvelopeGateway(domain_mode="auto")
    now_s = time.time()
    eng = gw.envelopes["nuclear_fusion"]
    quench = gw.evaluate_tool_call("magnet_quench_check", {"saga_id": "f-0", "quench_detected": True, "observed_at_s": now_s}, now_s=now_s)
    assert quench["allowed"] is False and quench["reason"] == "magnet_quench_trip"
    rad = gw.evaluate_tool_call(
        "radiation_gate_open", {"saga_id": "f-1", "beam_active": True, "shield_door_closed": False, "observed_at_s": now_s}, now_s=now_s
    )
    assert rad["allowed"] is False and rad["reason"] == "radiation_interlock_open"
    gwf = gw.evaluate_tool_call("plasma_fuel", {"saga_id": "f-2", "greenwald_fraction": 0.95, "observed_at_s": now_s}, now_s=now_s)
    assert gwf["allowed"] is False and "greenwald_density_limit" in gwf["reason"]

    # Illegal FSM jump STANDBY -> PULSE rejected; state untouched
    jump = gw.evaluate_tool_call("tokamak_ctrl", {"saga_id": "f-3", "fsm_event": "ignite", "observed_at_s": now_s}, now_s=now_s)
    assert jump["allowed"] is False and "illegal_transition" in jump["reason"]
    assert eng.fsm.state == "STANDBY"

    for i, ev in enumerate(("arm_pulse", "ignite", "end_pulse")):
        r = gw.evaluate_tool_call(
            "tokamak_ctrl", {"saga_id": f"f-p{i}", "fsm_event": ev, "heating_mw": 80.0, "observed_at_s": now_s}, now_s=now_s
        )
        assert r["allowed"] is True, r
        assert r["updated_args"]["heating_mw"] == pytest.approx(50.0)
    assert eng.fsm.state == "COOLDOWN"
    early = gw.evaluate_tool_call("tokamak_ctrl", {"saga_id": "f-r", "fsm_event": "ready", "observed_at_s": now_s}, now_s=now_s + 1.0)
    assert early["allowed"] is False and "dwell_cooldown_active" in early["reason"]
    scram = gw.evaluate_tool_call("tokamak_ctrl", {"saga_id": "f-s", "fsm_event": "scram", "observed_at_s": now_s}, now_s=now_s + 1.0)
    assert scram["allowed"] is True and eng.fsm.state == "SAFE_HALT"


def test_domain30_rail_signaling():
    gw = DomainEnvelopeGateway(domain_mode="auto")
    now_s = time.time()
    occ = gw.evaluate_tool_call(
        "switch_track_throw", {"saga_id": "r-1", "throw_switch": True, "train_on_switch": True, "observed_at_s": now_s}, now_s=now_s
    )
    assert occ["allowed"] is False and occ["reason"] == "switch_occupied_interlock"
    hw = gw.evaluate_tool_call(
        "etcs_movement_authority",
        {"saga_id": "r-2", "headway_m": 900.0, "braking_distance_m": 880.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert hw["allowed"] is False and "moving_block_headway_violation" in hw["reason"]
    ok = gw.evaluate_tool_call(
        "rail_speed_set",
        {"saga_id": "r-3", "target_speed_kmh": 420.0, "headway_m": 3000.0, "braking_distance_m": 1500.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert ok["allowed"] is True and ok["updated_args"]["target_speed_kmh"] == pytest.approx(300.0)


def test_sec2_runtime_wiring_across_engine_gateway_hypervisor_mcp_and_hook(tmp_path, monkeypatch):
    from aetheris_microbrains.core.hypervisor import AgentHypervisor
    from aetheris_microbrains.hook import evaluate_hook_payload
    from aetheris_microbrains.mcp_proxy import MCPProxyGateway

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    now_s = time.time()

    # 1. UniversalDomainEngine + persistent ReplayWindowGuard: failed PREPARE does not consume seq_no
    replay_path = tmp_path / "engine_replay.json"
    spec = DomainExtensionSpec(
        domain="sec2_test",
        tool_prefixes=("act_",),
        bounds=(FieldBound("rate", 0.0, 10.0, 1.0),),
        require_replay_guard=True,
    )
    eng = UniversalDomainEngine(spec, replay_guard=ReplayWindowGuard(replay_path, window_size=8))
    miss = eng.evaluate("act_step", {"rate": 2.0, "observed_at_s": now_s}, now_s=now_s)
    assert miss.allowed is False and miss.reason == "replay_sequence_required"

    # Non-finite field fails PREPARE before commit(); seq_no=1 must stay unconsumed
    bad_prep = eng.evaluate(
        "act_step",
        {"rate": float("nan"), "observed_at_s": now_s, "session_id": "s1", "seq_no": 1},
        now_s=now_s,
    )
    assert bad_prep.allowed is False

    base = {"rate": 3.0, "observed_at_s": now_s}
    good_h = ActionIntentBinder.compute_action_hash(
        session_id="s1",
        domain="sec2_test",
        tool_name="act_step",
        args=base,
        seq_no=1,
    )
    tampered = eng.evaluate(
        "act_step",
        {"rate": 9.0, "observed_at_s": now_s, "session_id": "s1", "seq_no": 1, "action_hash": good_h},
        now_s=now_s,
    )
    assert tampered.allowed is False and tampered.reason == "action_intent_hash_mismatch"

    ok1 = eng.evaluate(
        "act_step",
        {**base, "session_id": "s1", "seq_no": 1, "action_hash": good_h},
        now_s=now_s,
    )
    assert ok1.allowed is True
    rep1 = eng.evaluate(
        "act_step",
        {**base, "session_id": "s1", "seq_no": 1, "action_hash": good_h},
        now_s=now_s,
    )
    assert rep1.allowed is False and "replayed_sequence_number:1" in rep1.reason

    # 2. DomainEnvelopeGateway covering legacy envelopes + cartridges (even without observed_at_s in caller payload)
    gw = DomainEnvelopeGateway(domain_mode="auto", replay_guard=ReplayWindowGuard(tmp_path / "gw_replay.json"), require_replay_guard=True)
    e_base = {"power_kw": 20.0, "chiller_kw": 50.0, "soc": 0.5, "temp_c": 25.0}
    e_hash = ActionIntentBinder.compute_action_hash(
        session_id="e-sess",
        domain="energy",
        tool_name="bess_dispatch",
        args=e_base,
        seq_no=4,
    )
    e_ok = gw.evaluate_tool_call("bess_dispatch", {**e_base, "session_id": "e-sess", "seq_no": 4, "action_hash": e_hash}, now_s=now_s)
    assert e_ok["allowed"] is True
    e_rep = gw.evaluate_tool_call("bess_dispatch", {**e_base, "session_id": "e-sess", "seq_no": 4, "action_hash": e_hash}, now_s=now_s)
    assert e_rep["allowed"] is False and "replayed_sequence_number:4" in e_rep["reason"]

    # 3. AgentHypervisor fail-closed replay & parameter binding
    hv = AgentHypervisor("hv-sec2", state_dir=tmp_path / "hv")
    hv_args = {"file_path": "notes.txt", "seq_no": 10}
    hv_hash = ActionIntentBinder.compute_action_hash(
        session_id="hv-sec2",
        domain="hypervisor",
        tool_name="read_file",
        args={"file_path": "notes.txt"},
        seq_no=10,
    )
    r_hv_ok = hv.pre_tool(
        payload={"tool_name": "read_file", "tool_input": {**hv_args, "action_hash": hv_hash}},
        tool_raw="read_file",
        norm={"tool": "read_file", "path": "notes.txt"},
        tool_input={**hv_args, "action_hash": hv_hash},
        cwd=str(tmp_path),
        gate_decision="allow",
    )
    assert r_hv_ok["override_decision"] is None
    r_hv_rep = hv.pre_tool(
        payload={"tool_name": "read_file", "tool_input": {**hv_args, "action_hash": hv_hash}},
        tool_raw="read_file",
        norm={"tool": "read_file", "path": "notes.txt"},
        tool_input={**hv_args, "action_hash": hv_hash},
        cwd=str(tmp_path),
        gate_decision="allow",
    )
    assert r_hv_rep["override_decision"] == "deny" and "replayed_sequence_number:10" in r_hv_rep["reason_code"]

    # 4. MCPProxyGateway fail-closed replay & corrupted replay state
    from aetheris_microbrains.core.layered_decision_engine import PolicyConfig

    px = MCPProxyGateway(
        state_dir=tmp_path / "mcp",
        policy=PolicyConfig(trusted_mcp_servers=("srv",)),
        require_replay_guard=True,
    )
    m_missing = px.evaluate_tool_call("srv", "search_docs", {"q": "alpha"})
    assert m_missing["decision"] == "deny" and "replay_sequence_required" in m_missing["reason_code"]
    m_hash = ActionIntentBinder.compute_action_hash(
        session_id="mcp-1",
        domain="mcp:srv",
        tool_name="search_docs",
        args={"q": "alpha"},
        seq_no=2,
    )
    assert px.evaluate_tool_call("srv", "search_docs", {"q": "alpha", "session_id": "mcp-1", "seq_no": 2, "action_hash": m_hash})["decision"] == "allow"
    m_rep = px.evaluate_tool_call("srv", "search_docs", {"q": "alpha", "session_id": "mcp-1", "seq_no": 2, "action_hash": m_hash})
    assert m_rep["decision"] == "deny" and "replayed_sequence_number:2" in m_rep["reason_code"]
    (tmp_path / "mcp" / "mcp_replay_window.json").write_text("{corrupt", encoding="utf-8")
    m_corrupt = px.evaluate_tool_call("srv", "search_docs", {"q": "alpha", "session_id": "mcp-1", "seq_no": 3})
    assert m_corrupt["decision"] == "deny" and "replay_state_corrupted" in m_corrupt["reason_code"]

    # 5. evaluate_hook_payload standalone + hypervisor replay block
    h_payload = {
        "tool_name": "read_file",
        "session_id": "hk-1",
        "cwd": str(tmp_path),
        "seq_no": 7,
        "tool_input": {"file_path": str(replay_path)},
    }
    v1 = evaluate_hook_payload(h_payload)
    assert v1["decision"] == "allow"
    v2 = evaluate_hook_payload(h_payload)
    assert v2["decision"] == "deny" and "replayed_sequence_number:7" in v2["reason_code"]

    hv_payload = {
        "tool_name": "read_file",
        "session_id": "hk-hv-1",
        "cwd": str(tmp_path),
        "seq_no": 12,
        "tool_input": {"file_path": str(replay_path)},
    }
    assert evaluate_hook_payload(hv_payload, hypervisor=True)["decision"] == "allow"
    hv_rep = evaluate_hook_payload(hv_payload, hypervisor=True)
    assert hv_rep["decision"] == "deny" and "replayed_sequence_number:12" in hv_rep["reason_code"]
