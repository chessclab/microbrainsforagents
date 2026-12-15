"""Regression tests for AET-54 through AET-58."""

from __future__ import annotations

import time

import pytest


def test_aet54_fsm_entered_at_s_persists_dwell_cooldown_across_restart():
    from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
    from aetheris_microbrains.core.universal_runtime import (
        DomainExtensionSpec,
        FieldBound,
        StateMachineSpec,
    )

    spec = DomainExtensionSpec(
        domain="aet54_fsm",
        tool_prefixes=("f54_",),
        bounds=(FieldBound("v", 0.0, 10.0, 1.0),),
        fsm=StateMachineSpec(
            states=("INIT", "ACTIVE", "SAFE_HALT"),
            initial_state="INIT",
            safe_halt_state="SAFE_HALT",
            transitions={
                "INIT": {"arm": "ACTIVE", "halt": "SAFE_HALT"},
                "ACTIVE": {"disarm": "INIT", "halt": "SAFE_HALT"},
                "SAFE_HALT": {},
            },
            min_dwell_s={"ACTIVE": 30.0},
        ),
    )

    t0 = 1_700_000_000.0
    gw1 = DomainEnvelopeGateway(domain_mode="auto")
    gw1.register_domain_spec(spec)
    gw1.envelopes["aet54_fsm"].fsm.entered_at_s = t0
    res_arm = gw1.evaluate_tool_call(
        "f54_go", {"fsm_event": "arm", "v": 2.0, "observed_at_s": t0 + 1.0}, now_s=t0 + 1.0
    )
    assert res_arm["allowed"] is True
    assert gw1.envelopes["aet54_fsm"].fsm.state == "ACTIVE"
    assert gw1.envelopes["aet54_fsm"].fsm.entered_at_s == pytest.approx(t0 + 1.0)

    snap = gw1.export_state()
    assert snap["universal_domains"]["aet54_fsm"]["fsm_entered_at_s"] == pytest.approx(t0 + 1.0)

    # Restore into a fresh gateway at t0 + 26.0 (25s after entering ACTIVE):
    # dwell=30s has NOT elapsed at +26s (must deny), HAS elapsed at +32s (must allow).
    gw2 = DomainEnvelopeGateway(domain_mode="auto")
    gw2.register_domain_spec(spec)
    gw2.load_state(snap)
    assert gw2.envelopes["aet54_fsm"].fsm.entered_at_s == pytest.approx(t0 + 1.0)

    early = gw2.evaluate_tool_call(
        "f54_go", {"fsm_event": "disarm", "v": 2.0, "observed_at_s": t0 + 26.0}, now_s=t0 + 26.0
    )
    assert early["allowed"] is False and "dwell_cooldown" in early["reason"]

    ready = gw2.evaluate_tool_call(
        "f54_go", {"fsm_event": "disarm", "v": 2.0, "observed_at_s": t0 + 32.0}, now_s=t0 + 32.0
    )
    assert ready["allowed"] is True
    assert gw2.envelopes["aet54_fsm"].fsm.state == "INIT"


def test_aet55_load_state_is_two_phase_atomic_on_validation_error():
    from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway

    gw = DomainEnvelopeGateway(domain_mode="auto")
    orig_q = float(gw.envelopes["quant"].vol_monitor.q_hat)
    orig_g = float(gw.envelopes["gpu"].loss_monitor.q_hat)
    gw.envelopes["secops"].state_store["flag"] = "initial"
    gw.envelopes["secops"]._state_version = 3
    if gw.envelopes["bms"].fsm is not None:
        bms_initial = gw.envelopes["bms"].fsm.state
    else:
        bms_initial = None

    bad_snap = {
        "snapshot_version": 2,
        "quant_vol_q_hat": 0.42,
        "gpu_loss_q_hat": 0.99,
        "universal_domains": {
            "secops": {"state_store": {"flag": "mutated"}, "state_version": 99},
            "bms": {"fsm_state": "NON_EXISTENT_FSM_STATE"},
        },
    }
    if gw.envelopes["bms"].fsm is None:
        # Fallback if a custom domain had no FSM; trigger invalid type on secops or another FSM domain
        bad_snap["universal_domains"]["secops"]["state_version"] = "not-an-int"

    with pytest.raises(ValueError):
        gw.load_state(bad_snap)

    # Zero partial mutation across monitors and earlier domains in universal_domains
    assert float(gw.envelopes["quant"].vol_monitor.q_hat) == orig_q
    assert float(gw.envelopes["gpu"].loss_monitor.q_hat) == orig_g
    assert gw.envelopes["secops"].state_store == {"flag": "initial"}
    assert gw.envelopes["secops"]._state_version == 3
    if bms_initial is not None:
        assert gw.envelopes["bms"].fsm.state == bms_initial


def test_aet56_commit_rejects_legacy_lease_registry_without_claim_nonce():
    from aetheris_microbrains.core.universal_runtime import (
        DomainExtensionSpec,
        FieldBound,
        UniversalDomainEngine,
        mint_offline_lease,
    )

    class _LegacyOnlyRegistry:
        def has_nonce(self, _nonce: str) -> bool:
            return False

        def get_min_valid_issued_at(self) -> float:
            return 0.0

        def get_last_contact(self, _domain: str):
            return None

        def record_nonce(self, *_a, **_kw) -> int:
            raise AssertionError("unsafe record_nonce fallback must not be called")

        def remove_nonce(self, *_a, **_kw) -> bool:
            return False

    spec = DomainExtensionSpec(
        domain="aet56_dom",
        tool_prefixes=("l56_",),
        bounds=(FieldBound("v", 0.0, 10.0, 1.0),),
    )
    now_s = time.time()
    lease = mint_offline_lease(
        lease_id="l-56",
        domain="aet56_dom",
        issued_at_s=now_s,
        expires_at_s=now_s + 300.0,
        root_secret="sec-56",
    )
    eng = UniversalDomainEngine(spec, lease_root_secret="sec-56", lease_registry=_LegacyOnlyRegistry())
    prep = eng.prepare("l56_go", {"v": 2.0, "observed_at_s": now_s}, now_s=now_s, offline_lease=lease)
    assert prep.allowed is True
    with pytest.raises(RuntimeError, match="lease_registry_missing_atomic_claim_nonce"):
        prep.commit()


def test_aet57_flight_recorder_idempotency_lifecycle_matches_ring_capacity():
    from aetheris_microbrains.core.flight_recorder import FlightDataRecorder

    rec = FlightDataRecorder(capacity=3)
    assert rec.idempotency_horizon == 3

    for i in range(1, 4):
        rec.record(
            tick=i,
            timestamp_ns=i * 1000,
            state={"i": i},
            u_nominal={},
            u_filtered={},
            min_barrier_slack=1.0,
            aci_q_hat=0.0,
            token_id=None,
            status="ok",
            idempotency_key=f"k-{i}",
        )
    assert set(rec._seen_idempotency_keys.keys()) == {"k-1", "k-2", "k-3"}

    # Pushing k-4 evicts frame 1 and its key k-1 in lockstep.
    rec.record(
        tick=4,
        timestamp_ns=4000,
        state={"i": 4},
        u_nominal={},
        u_filtered={},
        min_barrier_slack=1.0,
        aci_q_hat=0.0,
        token_id=None,
        status="ok",
        idempotency_key="k-4",
    )
    assert len(rec._frames) == 3
    assert len(rec._frame_idempotency_keys) == 3
    assert set(rec._seen_idempotency_keys.keys()) == {"k-2", "k-3", "k-4"}


def test_aet58_replay_restore_session_uses_bitmap_in_cas(tmp_path):
    from aetheris_microbrains.core.security_hardening import ReplayWindowGuard

    guard = ReplayWindowGuard(path=tmp_path / "replay_cas.json", window_size=64)
    r1 = guard.check_and_record("sess-cas", 10)
    assert r1["ok"] is True and r1["max_seq"] == 10

    prev = guard.snapshot_session("sess-cas")
    # Concurrent writer records in-window seq=8 (max_seq stays 10, bitmap flips bit 2!)
    r_concurrent = guard.check_and_record("sess-cas", 8)
    assert r_concurrent["ok"] is True and r_concurrent["max_seq"] == 10
    assert r_concurrent["bitmap"] != prev["bitmap"]

    # Stale rollback checking expected_bitmap == prev["bitmap"] must fail so seq=8 is NOT erased.
    assert (
        guard.restore_session(
            "sess-cas",
            prev,
            expected_max_seq=10,
            expected_bitmap=r1["bitmap"],
        )
        is False
    )
    assert guard.peek("sess-cas", 8)["ok"] is False  # seq=8 remains protected against replay

    # Exact (max_seq, bitmap) match succeeds.
    assert (
        guard.restore_session(
            "sess-cas",
            prev,
            expected_max_seq=10,
            expected_bitmap=r_concurrent["bitmap"],
        )
        is True
    )
