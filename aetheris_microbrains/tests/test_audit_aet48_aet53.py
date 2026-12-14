"""Regression tests for AET-48 through AET-53."""

from __future__ import annotations

import json
import shutil
import subprocess
import time

import pytest


def test_aet48_atomic_claim_nonce_prevents_concurrent_double_commit(tmp_path):
    from aetheris_microbrains.core.universal_runtime import (
        DomainExtensionSpec,
        FieldBound,
        PersistentLeaseRegistry,
        UniversalDomainEngine,
        mint_offline_lease,
    )

    spec = DomainExtensionSpec(
        domain="aet48_dom",
        tool_prefixes=("d48_",),
        bounds=(FieldBound("v", 0.0, 10.0, 1.0),),
    )
    reg_path = tmp_path / "leases.json"
    reg1 = PersistentLeaseRegistry(reg_path)
    reg2 = PersistentLeaseRegistry(reg_path)

    now_s = time.time()
    lease = mint_offline_lease(
        lease_id="l-race",
        domain="aet48_dom",
        issued_at_s=now_s,
        expires_at_s=now_s + 300.0,
        root_secret="race-secret",
        reusable_until_expiry=False,
    )

    claimed1, ver1 = reg1.claim_nonce(
        "direct-n1", issued_at_s=now_s, expires_at_s=now_s + 300.0, now_s=now_s, owner_tx_id="tx-1"
    )
    claimed2, ver2 = reg2.claim_nonce(
        "direct-n1", issued_at_s=now_s, expires_at_s=now_s + 300.0, now_s=now_s, owner_tx_id="tx-2"
    )
    assert claimed1 is True
    assert claimed2 is False and ver2 == ver1

    eng1 = UniversalDomainEngine(spec, lease_root_secret="race-secret", lease_registry=reg1)
    eng2 = UniversalDomainEngine(spec, lease_root_secret="race-secret", lease_registry=reg2)

    # Both engines run PREPARE before either commits.
    prep1 = eng1.prepare("d48_go", {"v": 3.0, "observed_at_s": now_s}, now_s=now_s, offline_lease=lease)
    prep2 = eng2.prepare("d48_go", {"v": 4.0, "observed_at_s": now_s}, now_s=now_s, offline_lease=lease)
    assert prep1.allowed is True and prep2.allowed is True

    # First commit claims the one-time nonce; second commit must fail and NOT remove the claimed nonce.
    res1 = prep1.commit()
    assert res1["execution_committed"] is True
    with pytest.raises(RuntimeError, match="lease_nonce_already_claimed"):
        prep2.commit()
    assert reg1.has_nonce(lease.nonce) is True
    assert reg2.has_nonce(lease.nonce) is True


def test_aet49_from_policy_file_preserves_profile_and_readiness(tmp_path):
    from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway

    replay_path = tmp_path / "replay_gw.json"
    pol_no_replay = tmp_path / "prod_no_replay.json"
    pol_no_replay.write_text(
        json.dumps({"profile": "production", "enforce_startup_readiness": True}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="readiness"):
        DomainEnvelopeGateway.from_policy_file(pol_no_replay, saga_verifier=lambda s, d: True)

    pol_ready = tmp_path / "prod_ready.json"
    pol_ready.write_text(
        json.dumps(
            {
                "profile": "production",
                "replay_guard_path": str(replay_path),
                "enforce_startup_readiness": True,
            }
        ),
        encoding="utf-8",
    )
    gw = DomainEnvelopeGateway.from_policy_file(pol_ready, saga_verifier=lambda s, d: True)
    assert gw.profile == "production"
    assert gw.replay_guard.path == replay_path
    assert gw.validate_readiness()["ready"] is True

    pol_bad_prof = tmp_path / "bad_prof.json"
    pol_bad_prof.write_text(json.dumps({"profile": "bogus_tier"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported DomainEnvelopeGateway profile"):
        DomainEnvelopeGateway.from_policy_file(pol_bad_prof)


def test_aet50_idempotent_recorder_sink_and_delivery_contract():
    from aetheris_microbrains.core.flight_recorder import FlightDataRecorder
    from aetheris_microbrains.core.universal_runtime import (
        DomainExtensionSpec,
        FieldBound,
        UniversalDomainEngine,
    )

    rec = FlightDataRecorder(capacity=16)
    f1 = rec.record(
        tick=1,
        timestamp_ns=1000,
        state={"decision_id": "dec-1"},
        u_nominal={},
        u_filtered={},
        min_barrier_slack=1.0,
        aci_q_hat=0.0,
        token_id=None,
        status="ok",
        idempotency_key="COMMITTED:dec-1",
    )
    f2 = rec.record(
        tick=2,
        timestamp_ns=2000,
        state={"decision_id": "dec-1"},
        u_nominal={},
        u_filtered={},
        min_barrier_slack=1.0,
        aci_q_hat=0.0,
        token_id=None,
        status="ok",
        idempotency_key="COMMITTED:dec-1",
    )
    assert f1 == f2
    assert rec.total_recorded == 1 and len(rec) == 1

    spec = DomainExtensionSpec(
        domain="aet50_dom",
        tool_prefixes=("d50_",),
        bounds=(FieldBound("v", 0.0, 10.0, 1.0),),
    )
    eng = UniversalDomainEngine(spec)
    assert eng.AUDIT_DELIVERY_CONTRACT == "at_least_once_with_idempotent_sink"
    now_s = time.time()
    prep = eng.prepare("d50_run", {"v": 2.0, "observed_at_s": now_s}, now_s=now_s)
    status = prep.commit()
    assert status["delivery_contract"] == "at_least_once_with_idempotent_sink"


def test_aet51_uncovered_policy_strict_sets_full_strict_flags(tmp_path):
    from aetheris_microbrains.core.project_scanner import scan_project

    (tmp_path / "app.dart").write_text("void main() {}\n", encoding="utf-8")
    (tmp_path / "script.bat").write_text("@echo off\n", encoding="utf-8")

    rep = scan_project(tmp_path, criticality="medium", uncovered_policy="strict")
    assert rep["recommended_profile"] == "strict"
    assert rep["starter_policy"]["profile"] == "strict"
    assert rep["starter_policy"]["strict_ast_allowlist"] is True
    assert rep["starter_policy"]["allow_inline_suppression"] is False


def test_aet52_octal_unicode_escape_avoids_hex_runon(tmp_path):
    from aetheris_microbrains.core.ebpf_policy_compiler import compile_capability_policy, escape_c_string

    escaped = escape_c_string("/opt/тестa0f")
    assert "\\x" not in escaped
    assert escaped.endswith("a0f")

    pol = compile_capability_policy({"file_allow": ["/opt/тестa0f"]})
    header = pol.to_c_header()
    compiler = shutil.which("gcc") or shutil.which("clang")
    if compiler:
        c_file = tmp_path / "aet52_unicode.c"
        c_file.write_text(
            header
            + "#include <string.h>\n"
            + 'int main(void) { return strcmp(AETHERIS_FILE_ALLOW[0], "/opt/тестa0f") == 0 ? 0 : 1; }\n',
            encoding="utf-8",
        )
        proc = subprocess.run([compiler, "-fsyntax-only", "-Wall", "-Werror", str(c_file)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def test_aet53_export_and_load_state_roundtrips_universal_domains():
    from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway

    gw1 = DomainEnvelopeGateway(domain_mode="auto")
    secops = gw1.envelopes["secops"]
    with secops._lock:
        secops.state_store["quarantined"] = True
        secops._state_version = 7
        secops._tick = 42
        if secops.fsm is not None and len(secops.fsm.spec.states) > 1:
            target_fsm = secops.fsm.spec.states[-1]
            secops.fsm.state = target_fsm
        else:
            target_fsm = None

    snap = gw1.export_state()
    assert snap["snapshot_version"] == 2
    assert "secops" in snap["universal_domains"]

    gw2 = DomainEnvelopeGateway(domain_mode="auto")
    gw2.load_state(snap)
    secops2 = gw2.envelopes["secops"]
    assert secops2.state_store.get("quarantined") is True
    assert secops2._state_version == 7
    assert secops2._tick == 42
    if target_fsm is not None:
        assert secops2.fsm.state == target_fsm

    with pytest.raises(ValueError, match="snapshot_version"):
        gw2.load_state({"snapshot_version": 999})
