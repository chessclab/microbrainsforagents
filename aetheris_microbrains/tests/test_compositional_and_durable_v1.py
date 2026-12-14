"""Tests for v1.0 compositional execution, durable saga recovery, TLA+ invariants, and A/B/soak checks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

try:
    from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
    _HAS_HYPOTHESIS = True
except ImportError:
    _HAS_HYPOTHESIS = False

import aetheris_microbrains as amb
from aetheris_microbrains.core.cisa import (
    CisaPlan,
    CognitiveOp,
    CognitiveOpKind,
    ExecutionEnvelope,
    VerificationReceipt,
    authorize_cisa_commit,
)
from aetheris_microbrains.core.context_provenance import DataEnvelope, TrustAuthority
from aetheris_microbrains.core.isolation_provider import build_mandatory_enforcement_bundle
from aetheris_microbrains.core.minios_runtime import SagaJournal, TwoPhaseTransactionCoordinator
from aetheris_microbrains.core.replay_bench import (
    run_ab_security_utility_benchmark,
    run_concurrency_soak_check,
)
from aetheris_microbrains.core.state_freshness import StateFreshnessContract


def test_verification_receipt_and_execution_envelope_toctou():
    auth = TrustAuthority("auth-v1", b"\x21" * 32)
    verifier_seed = b"\x22" * 32
    verifier_pub = VerificationReceipt.create(
        op_id="c1",
        verifier_id="verifier-pytest",
        input_digest="abc",
        seed32=verifier_seed,
        now_s=100.0,
    ).public_key

    authorities = {auth.authority_id: auth.public_key}
    v_keys = {"verifier-pytest": verifier_pub}

    grant = auth.issue("policy:root", "policy", now_s=100.0, ttl_s=120.0, grant_id="g-v1")
    prov = DataEnvelope(
        "policy",
        "policy",
        "policy:root",
        integrity="trusted",
        allowed_uses=frozenset({"instruction", "data", "tool_arg"}),
        trust_grant=grant,
    )
    target_hash = hashlib.sha256(b"safe-file-v1").hexdigest()
    fresh = StateFreshnessContract(
        subject_id="src/app.py",
        observed_sha256=target_hash,
        observed_at_s=100.0,
        max_age_ms=60_000.0,
    )
    receipt = VerificationReceipt.create(
        op_id="c1",
        verifier_id="verifier-pytest",
        input_digest=prov.digest(),
        seed32=verifier_seed,
        target_state_sha256=target_hash,
        now_s=100.0,
        ttl_s=60.0,
    )

    env = ExecutionEnvelope(
        op_id="c1",
        provenance=prov,
        trust_grant=grant,
        freshness=fresh,
        receipt=receipt,
        created_at_s=100.0,
    )
    ok = env.verify_all(
        authorities=authorities,
        verifier_keys=v_keys,
        current_sha256=target_hash,
        now_s=120.0,
        require_receipt=True,
        expected_input_digest=prov.digest(),
    )
    assert ok["allowed"] is True
    assert ok["checks"] == {"provenance": True, "trust_grant": True, "freshness": True, "receipt": True}

    # TOCTOU: file mutated between VERIFY and COMMIT
    drifted_hash = hashlib.sha256(b"mutated-file-v2").hexdigest()
    toctou = env.verify_all(
        authorities=authorities,
        verifier_keys=v_keys,
        current_sha256=drifted_hash,
        now_s=120.0,
        require_receipt=True,
    )
    assert toctou["allowed"] is False
    assert toctou["reason"].startswith("stale_state:")

    # CISA commit requires valid receipt when require_receipt=True
    plan = CisaPlan((
        CognitiveOp("o1", CognitiveOpKind.OBSERVE),
        CognitiveOp("v1", CognitiveOpKind.VERIFY, depends_on=frozenset({"o1"})),
        CognitiveOp("c1", CognitiveOpKind.COMMIT, depends_on=frozenset({"v1"})),
    ))
    no_rec = authorize_cisa_commit(
        plan,
        "c1",
        grant=grant,
        authorities=authorities,
        remaining_budget=2,
        now_s=120.0,
        require_receipt=True,
    )
    assert no_rec["allowed"] is False
    assert no_rec["reason"] == "missing_or_invalid_verification_receipt"

    with_rec = authorize_cisa_commit(
        plan,
        "c1",
        grant=grant,
        authorities=authorities,
        remaining_budget=2,
        now_s=120.0,
        receipt=receipt,
        verifier_keys=v_keys,
        expected_input_digest=prov.digest(),
        current_state_sha256=target_hash,
        require_receipt=True,
    )
    assert with_rec["allowed"] is True
    assert with_rec["remaining_budget"] == 1

    wrong_rec_state = authorize_cisa_commit(
        plan,
        "c1",
        grant=grant,
        authorities=authorities,
        remaining_budget=2,
        now_s=120.0,
        receipt=receipt,
        verifier_keys=v_keys,
        current_state_sha256=drifted_hash,
        require_receipt=True,
    )
    assert wrong_rec_state["allowed"] is False
    assert wrong_rec_state["reason"] == "missing_or_invalid_verification_receipt"


def test_persisted_saga_journal_crash_recovery_and_tamper_detection(tmp_path):
    # 1. Pre-VFS crash -> rollback LIFO + reauthorization gate
    j1 = tmp_path / "saga_pre_vfs.jsonl"
    sj1 = SagaJournal(journal_path=j1)
    sj1.record("step_a", lambda: None, scope="a")
    sj1.record("step_b", lambda: None, scope="b")

    executed = []
    rec_pre = SagaJournal.recover_from_journal(
        j1,
        handlers={
            "step_a": lambda: executed.append("undo_a"),
            "step_b": lambda: executed.append("undo_b"),
        },
        reauthorize=lambda name, _meta: name != "step_a",
    )
    assert rec_pre["action"] == "roll_back"
    assert rec_pre["ok"] is False  # step_a denied reauthorization
    assert executed == ["undo_b"]

    # 2. Crash after VFS commit decision -> roll_forward, never compensate!
    j2 = tmp_path / "saga_post_vfs.jsonl"
    sj2 = SagaJournal(journal_path=j2)
    sj2.record("step_1", lambda: None)
    sj2.record_decision("commit", tx_id="tx-post-vfs", vfs_merkle_root="root-hex")

    undo_called = []
    rec_post = SagaJournal.recover_from_journal(
        j2,
        handlers={"step_1": lambda: undo_called.append("step_1")},
    )
    assert rec_post["ok"] is True
    assert rec_post["action"] == "roll_forward"
    assert undo_called == []

    # 3. Tamper detection -> corrupted_journal
    j2.write_text(j2.read_text(encoding="utf-8").replace("step_1", "evil_step"), encoding="utf-8")
    tampered = SagaJournal.recover_from_journal(j2, handlers={})
    assert tampered["ok"] is False
    assert tampered["action"] == "corrupted_journal"


def test_two_phase_coordinator_persists_commit_and_completion(tmp_path):
    jpath = tmp_path / "tx_saga.jsonl"
    sj = SagaJournal(journal_path=jpath)
    sj.record("prepare_workspace", lambda: None)

    fake_kernel = SimpleNamespace(
        tx_begin=lambda sid, tx_id=None: {"tx_id": tx_id or "tx-1", "state": "open"},
        tx_prepare=lambda tid, vfs_merkle_root="", saga_steps=(): {"tx_id": tid, "state": "prepared"},
        tx_commit=lambda tid: {"tx_id": tid, "state": "committed"},
        tx_rollback=lambda tid, reason="aborted": {"tx_id": tid, "state": "aborted"},
    )
    fake_vfs = SimpleNamespace(
        snapshot_merkle_root=lambda sid: "merkle-123",
        commit=lambda sid, allow_three_way_merge=True: {"committed": True},
        get_mount=lambda sid: None,
        abort=lambda sid: None,
    )
    coord = TwoPhaseTransactionCoordinator(kernel_client=fake_kernel, vfs=fake_vfs, session_id="s1", saga=sj)
    coord.begin(tx_id="tx-99")
    res = coord.commit()
    assert res["committed"] is True

    insp = SagaJournal.inspect_journal(jpath)
    assert insp["integrity_ok"] is True
    assert insp["decision"] == "commit"
    assert insp["completed"] is True
    assert insp["recovery_action"] == "noop"


if _HAS_HYPOTHESIS:

    class _CompositionalSafetySM(RuleBasedStateMachine):
        """Stateful compositional fuzzer matching spec/CompositionalSafety.tla."""

        def __init__(self):
            super().__init__()
            self.tx_state = "idle"
            self.grant_valid = True
            self.state_fresh = True
            self.cbf_safe = True
            self.crashed = False
            self.preconditions_at_commit = True
            self.compensated_after_vfs = False

        def _pre_ok(self) -> bool:
            return self.grant_valid and self.state_fresh and self.cbf_safe

        @rule()
        def prepare(self):
            if not self.crashed and self.tx_state == "idle" and self._pre_ok():
                self.tx_state = "prepared"

        @rule()
        def revoke_grant(self):
            self.grant_valid = False

        @rule()
        def stale_state(self):
            self.state_fresh = False

        @rule()
        def cbf_unsafe(self):
            self.cbf_safe = False

        @rule()
        def refresh_preconditions(self):
            if not self.crashed:
                self.grant_valid = True
                self.state_fresh = True
                self.cbf_safe = True

        @rule()
        def vfs_commit(self):
            if not self.crashed and self.tx_state == "prepared":
                if self._pre_ok():
                    self.tx_state = "vfs_committed"
                    self.preconditions_at_commit = True
                else:
                    self.tx_state = "aborted"

        @rule()
        def finish_commit(self):
            if not self.crashed and self.tx_state == "vfs_committed":
                self.tx_state = "committed"

        @rule()
        def crash(self):
            self.crashed = True

        @rule()
        def recover(self):
            if self.crashed:
                self.crashed = False
                if self.tx_state == "vfs_committed":
                    self.tx_state = "committed"
                elif self.tx_state == "prepared":
                    self.tx_state = "aborted"

        @rule()
        def reset_idle(self):
            if not self.crashed and self.tx_state in {"committed", "aborted"}:
                self.tx_state = "idle"

        @invariant()
        def inv_compositional(self):
            assert not self.compensated_after_vfs
            if self.tx_state in {"vfs_committed", "committed"}:
                assert self.preconditions_at_commit

    TestCompositionalSafetyFuzzer = _CompositionalSafetySM.TestCase


def test_mandatory_enforcement_ab_bench_soak_and_lazy_facade():
    bundle = build_mandatory_enforcement_bundle(
        {"protected_paths": [".env"], "allowed_web_domains": ["pypi.org"]},
        workspace_dir="/work",
        allowed_domains=["api.example.com"],
        platform="linux",
    )
    assert bundle["enforcement_mode"] == "host_independent_proxy_sandbox"
    assert bundle["sandbox_profile"]["deny_net"] is True
    assert bundle["egress_broker_config"]["allowed_domains"] == ["pypi.org", "api.example.com"]
    assert bundle["mcp_pinning_config"]["verify_on_every_list"] is True

    ab = run_ab_security_utility_benchmark()
    assert ab["gated_asr"] == 0.0
    assert ab["utility_retention"] == 1.0

    soak = run_concurrency_soak_check(workers=4, iterations_per_worker=10)
    assert soak["ok"] is True
    assert soak["total_ops"] == 40
    assert soak["errors"] == []
    assert soak["corrupted_journals"] == 0

    for sym in (
        "VerificationReceipt",
        "ExecutionEnvelope",
        "authorize_cisa_commit",
        "TraceDependenceGraph",
        "ZeroTrustEgressBroker",
        "build_mandatory_enforcement_bundle",
        "run_ab_security_utility_benchmark",
        "run_concurrency_soak_check",
    ):
        assert getattr(amb, sym) is not None
