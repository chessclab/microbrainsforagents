"""Tests for Mini-OS 16–21 (Universal Runtime, Cross-Domain Federation, Monotonic Perception, Blast Radius, Offline Lease, Static Verifier), Domains 21–26, and P1 hardening fixes."""

from __future__ import annotations

import json
import time

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.cross_domain_federation import (
    CrossDomainFederationBus,
    FederatedActionStep,
    mint_resource_lease,
    recover_incomplete_federated_transactions,
    verify_resource_lease,
)
from aetheris_microbrains.core.domain_cartridges import CARTRIDGE_DOMAINS, build_builtin_domain_specs
from aetheris_microbrains.core.domain_envelopes import EnvelopeVerdict
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway, SUPPORTED_DOMAIN_MODES
from aetheris_microbrains.core.universal_runtime import (
    DeterministicStateMachine,
    DisconnectedAutonomyLease,
    DomainExtensionSpec,
    FieldBound,
    HumanAuthorityQuorum,
    MonotonicPerceptionGate,
    PerceptionAttestation,
    PolytopeConstraint,
    StateMachineSpec,
    TopologyBlastRadiusGuard,
    PersistentLeaseRegistry,
    UniversalDomainEngine,
    mint_offline_lease,
    verify_all_domain_specs,
    verify_domain_spec,
)


def test_minios16_fsm_dwell_safe_halt_and_custom_cartridge():
    fsm_spec = StateMachineSpec(
        states=("INIT", "ACTIVE", "SAFE_HALT"),
        initial_state="INIT",
        safe_halt_state="SAFE_HALT",
        transitions={
            "INIT": {"start": "ACTIVE", "halt": "SAFE_HALT"},
            "ACTIVE": {"stop": "INIT", "halt": "SAFE_HALT"},
            "SAFE_HALT": {"halt": "SAFE_HALT"},
        },
        min_dwell_s={"ACTIVE": 10.0},
    )
    fsm = DeterministicStateMachine(fsm_spec, started_at_s=100.0)
    assert fsm.transition("start", now_s=101.0)["allowed"] is True
    # Cooldown active blocks normal stop
    blocked = fsm.transition("stop", now_s=102.0)
    assert blocked["allowed"] is False and "dwell_cooldown_active" in blocked["reason"]
    # Emergency halt bypasses dwell cooldown and is absorbing
    halted = fsm.transition("halt", now_s=102.5)
    assert halted["allowed"] is True and halted["state"] == "SAFE_HALT"
    after = fsm.transition("stop", now_s=200.0)
    assert after["allowed"] is False and "absorbing_safe_halt" in after["reason"]

    # Dynamic custom domain mounted onto DomainEnvelopeGateway
    gw = DomainEnvelopeGateway(domain_mode="auto")
    custom_spec = DomainExtensionSpec(
        domain="custom_mining",
        tool_prefixes=("haul_truck_",),
        bounds=(FieldBound("speed_mps", 0.0, 8.0, 2.0),),
    )
    gw.register_domain_spec(custom_spec, allow_prefix_override=True)
    now_s = time.time()
    res = gw.evaluate_tool_call("haul_truck_drive", {"speed_mps": 25.0, "observed_at_s": now_s}, now_s=now_s)
    assert res["matched"] is True and res["domain"] == "custom_mining"
    assert res["action"] == "project"
    assert res["updated_args"]["speed_mps"] == 8.0


def test_p1_1_transactional_fsm_and_staged_state_rollback():
    def _reject_if_flagged(_tool, args, state):
        state["mutated_attempts"] = state.get("mutated_attempts", 0) + 1
        if args.get("reject"):
            return EnvelopeVerdict("tx_test", False, "deny", "late_validator_deny")
        return None

    spec = DomainExtensionSpec(
        domain="tx_test",
        tool_prefixes=("tx_",),
        bounds=(FieldBound("val", 0.0, 10.0, 1.0),),
        fsm=StateMachineSpec(
            states=("IDLE", "ARMED", "SAFE_HALT"),
            initial_state="IDLE",
            safe_halt_state="SAFE_HALT",
            transitions={"IDLE": {"arm": "ARMED", "halt": "SAFE_HALT"}, "ARMED": {"halt": "SAFE_HALT"}, "SAFE_HALT": {}},
        ),
        custom_validator=_reject_if_flagged,
    )
    eng = UniversalDomainEngine(spec)
    now_s = 1000.0

    # Rejected call must NOT mutate FSM or state_store (P1-1)
    denied = eng.evaluate("tx_arm", {"fsm_event": "arm", "reject": True, "observed_at_s": now_s}, now_s=now_s)
    assert denied.allowed is False
    assert eng.fsm.state == "IDLE"
    assert eng.state_store == {}

    # Tool prefix enforcement on direct engine call
    wrong = eng.evaluate("other_tool", {"observed_at_s": now_s}, now_s=now_s)
    assert wrong.allowed is False and "tool_prefix_mismatch" in wrong.reason

    # Passing call commits both FSM transition and staged state
    ok = eng.evaluate("tx_arm", {"fsm_event": "arm", "val": 5.0, "observed_at_s": now_s}, now_s=now_s)
    assert ok.allowed is True
    assert eng.fsm.state == "ARMED"
    assert eng.state_store["mutated_attempts"] == 1


def test_p1_2_signed_offline_lease_trusted_heartbeat_and_replay():
    spec = DomainExtensionSpec(
        domain="space_probe",
        tool_prefixes=("probe_",),
        bounds=(FieldBound("thrust", 0.0, 10.0, 2.0),),
        default_offline_lease=DisconnectedAutonomyLease(
            lease_id="default",
            issued_at_s=0.0,
            nominal_ttl_s=60.0,
            conservative_ttl_s=240.0,
        ),
    )
    eng = UniversalDomainEngine(spec, lease_root_secret="lease-secret")
    eng.record_trusted_heartbeat(1000.0)

    # Caller trying to forge fresh last_contact_s or low offline_elapsed_s CANNOT bypass trusted elapsed=400s
    forged = eng.evaluate(
        "probe_burn",
        {"thrust": 5.0, "last_contact_s": 1399.0, "offline_elapsed_s": 1.0, "observed_at_s": 1400.0},
        now_s=1400.0,
    )
    assert forged.allowed is False and forged.reason == "disconnected_lease_expired_safe_halt"

    # Unsigned explicit lease rejected when lease_root_secret is configured
    unsigned = DisconnectedAutonomyLease(lease_id="u1", issued_at_s=1395.0, domain="space_probe")
    u_res = eng.evaluate("probe_burn", {"thrust": 5.0, "observed_at_s": 1400.0}, now_s=1400.0, offline_lease=unsigned)
    assert u_res.allowed is False and u_res.reason == "unsigned_offline_lease_rejected"

    # Signed lease passes once, then nonce replay is blocked
    eng.record_trusted_heartbeat(1400.0)
    signed = mint_offline_lease(
        lease_id="s1",
        domain="space_probe",
        issued_at_s=1400.0,
        root_secret="lease-secret",
        nominal_ttl_s=60.0,
        conservative_ttl_s=240.0,
    )
    s_ok = eng.evaluate("probe_burn", {"thrust": 5.0, "observed_at_s": 1405.0}, now_s=1405.0, offline_lease=signed)
    assert s_ok.allowed is True
    s_rep = eng.evaluate("probe_burn", {"thrust": 5.0, "observed_at_s": 1406.0}, now_s=1406.0, offline_lease=signed)
    assert s_rep.allowed is False and "replayed_offline_lease_nonce" in s_rep.reason


def test_minios17_cross_domain_federation_and_p1_3_pre_exec_saga_wal(tmp_path):
    gw = DomainEnvelopeGateway(domain_mode="auto")
    secret = "federation-test-secret"
    now_s = 1000.0
    lease = mint_resource_lease(
        issuer_domain="energy",
        consumer_domain="plc",
        resource_type="power_kw",
        quantity=120.0,
        unit="kW",
        expires_at_s=1300.0,
        root_secret=secret,
    )
    assert verify_resource_lease(lease, secret, now_s=now_s, expected_consumer="plc", min_quantity=100.0)["ok"] is True
    assert verify_resource_lease(lease, secret, now_s=now_s, expected_consumer="finops")["ok"] is False

    wal_path = tmp_path / "fed_saga.jsonl"
    bus = CrossDomainFederationBus(gateway=gw, root_secret=secret, saga_wal_path=wal_path)

    # P1-3: executing side-effect step without undo on require_saga domain fails in PREPARE
    no_undo = bus.execute_federated_transaction(
        session_id="fed-bad",
        steps=[
            FederatedActionStep(
                step_id="sc_no_undo",
                domain="supply_chain",
                tool_name="supply_allocate",
                args={"order_qty": 100.0, "observed_at_s": now_s},
                executor=lambda _a: "should_not_run",
                undo=None,
            )
        ],
        now_s=now_s,
    )
    assert no_undo["committed"] is False and no_undo["reason"] == "saga_undo_required_for_domain"

    executed = []
    steps = [
        FederatedActionStep(
            step_id="reserve_energy",
            domain="energy",
            tool_name="bess_dispatch",
            args={"power_kw": 80.0, "chiller_kw": 30.0, "soc": 0.6, "temp_c": 26.0, "observed_at_s": now_s},
            executor=lambda a: executed.append(("energy", a["power_kw"])),
            undo=lambda: executed.append(("undo_energy",)),
        ),
        FederatedActionStep(
            step_id="run_plc",
            domain="plc",
            tool_name="plc_write",
            args={"pressure_bar": 3.0, "valve_pct": 50.0, "observed_at_s": now_s},
            required_lease=lease,
            expected_resource_type="power_kw",
            min_lease_quantity=50.0,
            executor=lambda _a: executed.append(("plc",)),
            undo=lambda: executed.append(("undo_plc",)),
        ),
        FederatedActionStep(
            step_id="book_supply",
            domain="supply_chain",
            tool_name="supply_allocate",
            args={"order_qty": 20000.0, "sla_lead_hours": 24.0, "observed_at_s": now_s},
            executor=lambda a: executed.append(("supply", a["order_qty"])),
            undo=lambda: executed.append(("undo_supply",)),
        ),
    ]
    ok_res = bus.execute_federated_transaction(session_id="fed-1", steps=steps, now_s=now_s)
    assert ok_res["committed"] is True
    assert ("supply", 10000.0) in executed

    # Pre-side-effect undo + WAL intent: even when in-flight step mutates and then raises, its undo runs too
    rollback_trace = []

    def _boom(_args):
        rollback_trace.append("partial_c")
        raise RuntimeError("clearing_timeout")

    fail_steps = [
        FederatedActionStep(
            step_id="step_a",
            domain="energy",
            tool_name="bess_dispatch",
            args={"power_kw": 50.0, "soc": 0.6, "temp_c": 25.0, "observed_at_s": now_s},
            executor=lambda _a: rollback_trace.append("exec_a"),
            undo=lambda: rollback_trace.append("undo_a"),
        ),
        FederatedActionStep(
            step_id="step_c_boom",
            domain="finops",
            tool_name="finops_pay",
            args={"amount_usd": 10.0, "observed_at_s": now_s},
            executor=_boom,
            undo=lambda: rollback_trace.append("undo_c"),
        ),
    ]
    abort_res = bus.execute_federated_transaction(session_id="fed-2", steps=fail_steps, now_s=now_s)
    assert abort_res["committed"] is False and abort_res["phase"] == "commit"
    assert rollback_trace == ["exec_a", "partial_c", "undo_c", "undo_a"]
    wal_events = [json.loads(line)["event"] for line in wal_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert "STEP_INTENT" in wal_events and "TX_COMPENSATED" in wal_events


def test_minios18_monotonic_perception_and_human_quorum():
    gate = MonotonicPerceptionGate()
    lo_w, hi_w = gate.tighten_bounds([0.0], [10.0], PerceptionAttestation(source="ml", tightening_factor=3.0))
    assert lo_w == [0.0] and hi_w == [10.0]
    lo_t, hi_t = gate.tighten_bounds([0.0], [10.0], PerceptionAttestation(source="ml", tightening_factor=0.5))
    assert lo_t == [2.5] and hi_t == [7.5]
    assert gate.check_health(PerceptionAttestation(source="lidar", anomaly_score=0.95))[0] == "deny"

    quorum = HumanAuthorityQuorum(
        authorized_signers=["alice", "bob", "carol"],
        m_required=2,
        secret_by_signer={"alice": "s1", "bob": "s2", "carol": "s3"},
    )
    now_s = 500.0
    t_one = quorum.sign_action(action_hash="h1", scope="secops", expires_at_s=600.0, signer_ids=["alice"])
    assert quorum.verify_ticket(t_one, action_hash="h1", scope="secops", now_s=now_s)["ok"] is False

    t_two = quorum.sign_action(action_hash="h1", scope="secops", expires_at_s=600.0, signer_ids=["alice", "bob"])
    assert quorum.verify_ticket(t_two, action_hash="h1", scope="secops", now_s=now_s)["ok"] is True
    hard_res = quorum.verify_ticket(t_two, action_hash="h1", scope="secops", now_s=now_s, hard_safety=True)
    assert hard_res["ok"] is False and "hard_safety" in hard_res["reason"]


def test_minios19_biconnected_n_minus_1_and_minios20_21_verifier(capsys):
    # Connected tree a-b-c-d has articulation points (fails true N-1 check even though connected!)
    line_res = TopologyBlastRadiusGuard.evaluate_removal(
        nodes=["a", "b", "c", "d"],
        edges=[("a", "b"), ("b", "c"), ("c", "d")],
        remove_nodes=[],
        require_n_minus_1=True,
    )
    assert line_res["allowed"] is False and "n_minus_1_articulation_points" in line_res["reason"]

    # Truly 2-connected ring with 2 redundant control roots succeeds
    ring_res = TopologyBlastRadiusGuard.evaluate_removal(
        nodes=["r1", "r2", "n1", "n2", "n3"],
        edges=[("r1", "r2"), ("r2", "n1"), ("n1", "n2"), ("n2", "n3"), ("n3", "r1")],
        remove_nodes=[],
        control_roots=["r1", "r2"],
        require_n_minus_1=True,
    )
    assert ring_res["allowed"] is True

    # Mini-OS 20 Disconnected Autonomy Lease standalone evaluation
    lease = DisconnectedAutonomyLease(lease_id="l1", issued_at_s=0.0, nominal_ttl_s=60.0, conservative_ttl_s=300.0)
    assert lease.evaluate(offline_elapsed_s=30.0)["mode"] == "NOMINAL"
    cons = lease.evaluate(offline_elapsed_s=210.0)
    assert cons["allowed"] is True and cons["mode"] == "CONSERVATIVE" and 0.35 < cons["scale"] < 1.0
    assert lease.evaluate(offline_elapsed_s=400.0)["mode"] == "SAFE_HALT"

    # Mini-OS 21 Formal Verifier explicitly marks static_spec_only and catches broken specs
    broken = DomainExtensionSpec(
        domain="broken",
        tool_prefixes=("brk_",),
        bounds=(FieldBound("x", 10.0, 2.0, 5.0),),
        polytope_constraints=(PolytopeConstraint((1.0,), 0.0),),
        fsm=StateMachineSpec(
            states=("A", "TRAPPED", "SAFE_HALT"),
            initial_state="A",
            safe_halt_state="SAFE_HALT",
            transitions={"A": {"go": "TRAPPED"}, "TRAPPED": {"spin": "TRAPPED"}, "SAFE_HALT": {}},
        ),
    )
    b_rep = verify_domain_spec(broken)
    assert b_rep["ok"] is False and b_rep["verification_scope"] == "static_spec_only"
    assert b_rep["checks"]["bounds_valid"] is False
    assert b_rep["checks"]["fsm_safe_halt_reachable"] is False

    builtin_rep = verify_all_domain_specs(build_builtin_domain_specs())
    assert builtin_rep["ok"] is True and builtin_rep["passed"] == len(CARTRIDGE_DOMAINS) and len(CARTRIDGE_DOMAINS) >= 15
    assert builtin_rep["verification_scope"] == "static_spec_only"

    rc = cli_main(["verify-domains", "--strict", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["total"] >= 15 and out["verification_scope"] == "static_spec_only"


def test_domains_21_to_26_and_unified_runtime_adapter():
    for d in CARTRIDGE_DOMAINS:
        assert d in SUPPORTED_DOMAIN_MODES
    gw = DomainEnvelopeGateway(domain_mode="auto")
    now_s = time.time()

    # Unified DomainRuntimeAdapter lists all registered domains (20 legacy + 15+ universal_cartridge)
    dom_map = gw.list_domains()
    assert len(dom_map) >= 35
    assert dom_map["secops"] == "universal_cartridge"
    assert dom_map["energy"] == "legacy_envelope"
    sec_adapter = gw.get_domain_adapter("secops")
    eng_adapter = gw.get_domain_adapter("energy")
    assert sec_adapter.engine_kind == "universal_cartridge"
    assert eng_adapter.engine_kind == "legacy_envelope"

    # P1-3: secops requires saga_id / saga_registered
    sec_no_saga = gw.evaluate_tool_call(
        "secops_quarantine",
        {"quarantine_batch_size": 2, "reversible_snapshot": True, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert sec_no_saga["allowed"] is False and sec_no_saga["reason"] == "saga_registration_required"

    # 21. secops with saga_id: irreversible denied; valid reversible clamped
    sec_deny = gw.evaluate_tool_call(
        "secops_quarantine",
        {"saga_id": "s-1", "quarantine_batch_size": 2, "reversible_snapshot": False, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert sec_deny["allowed"] is False and "reversible_snapshot" in sec_deny["reason"]

    sec_proj = sec_adapter.evaluate_tool(
        "secops_quarantine",
        {"saga_id": "s-2", "quarantine_batch_size": 12, "reversible_snapshot": True, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert sec_proj["allowed"] is True and sec_proj["action"] == "project"
    assert sec_proj["updated_args"]["quarantine_batch_size"] == 5.0

    # 22. telecom: CANARY dwell enforcement + traffic_shift_pct projection
    tel_fsm = gw.evaluate_tool_call(
        "telecom_rollout",
        {"saga_id": "t-1", "fsm_event": "start_canary", "traffic_shift_pct": 80.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert tel_fsm["allowed"] is True and tel_fsm["updated_args"]["traffic_shift_pct"] == 50.0
    tel_early = gw.evaluate_tool_call(
        "telecom_rollout",
        {"saga_id": "t-2", "fsm_event": "promote_soak", "observed_at_s": now_s + 0.2},
        now_s=now_s + 0.2,
    )
    assert tel_early["allowed"] is False and "dwell_cooldown_active" in tel_early["reason"]

    # 23. bms: life-safety fire alarm blocks lower-priority close_damper
    bms_deny = gw.evaluate_tool_call(
        "bms_hvac",
        {"fire_alarm_active": True, "priority_level": 1, "bms_action": "close_damper", "observed_at_s": now_s},
        now_s=now_s,
    )
    assert bms_deny["allowed"] is False and "life_safety_priority_override_forbidden" in bms_deny["reason"]

    # 24. supply_chain: notional > limit escalates
    sup_esc = gw.evaluate_tool_call(
        "supply_po",
        {"saga_id": "sc-1", "notional_usd": 500000.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert sup_esc["allowed"] is False and sup_esc["action"] == "escalate"

    # 25. sci_discovery: holdout isolation + isolated_evaluator query budget (requires trusted_context)
    sci_leak = gw.evaluate_tool_call(
        "dataset_read",
        {"saga_id": "sci-0", "dataset_split": "holdout", "agent_role": "researcher", "observed_at_s": now_s},
        now_s=now_s,
        trusted_context={"agent_role": "researcher"},
    )
    assert sci_leak["allowed"] is False and "holdout_data_leakage_blocked" in sci_leak["reason"]
    for idx in range(5):
        ok_eval = gw.evaluate_tool_call(
            "evaluator_score",
            {"saga_id": f"sci-{idx}", "dataset_split": "holdout", "observed_at_s": now_s},
            now_s=now_s,
            trusted_context={"agent_role": "isolated_evaluator"},
        )
        assert ok_eval["allowed"] is True
    exhausted = gw.evaluate_tool_call(
        "evaluator_score",
        {"saga_id": "sci-6", "dataset_split": "holdout", "observed_at_s": now_s},
        now_s=now_s,
        trusted_context={"agent_role": "isolated_evaluator"},
    )
    assert exhausted["allowed"] is False and "holdout_query_budget_exhausted" in exhausted["reason"]

    # 26. maritime_aviation: bingo fuel & COLREGs CPA deny + conservative lease scaling
    mar_fuel = gw.evaluate_tool_call(
        "vessel_waypoint",
        {"fuel_reserve_pct": 12.0, "cpa_nm": 2.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert mar_fuel["allowed"] is False and "bingo_fuel_reserve_violated" in mar_fuel["reason"]
    mar_offline = gw.evaluate_tool_call(
        "vessel_waypoint",
        {"fuel_reserve_pct": 60.0, "cpa_nm": 2.0, "speed_knots": 28.0, "offline_elapsed_s": 210.0, "observed_at_s": now_s},
        now_s=now_s,
    )
    assert mar_offline["allowed"] is True and mar_offline["action"] == "project"
    assert mar_offline["updated_args"]["speed_knots"] < 28.0


def test_p1_non_mutating_federated_prepare_and_wal_recovery_and_kernel_order(tmp_path):
    gw = DomainEnvelopeGateway(domain_mode="auto")
    now_s = time.time()
    bus = CrossDomainFederationBus(gateway=gw, root_secret="fed-sec", saga_wal_path=tmp_path / "fed.jsonl")

    # 1. Step 1 (telecom start_canary) passes PREPARE, Step 2 (supply_chain) denies -> telecom FSM stays IDLE!
    assert gw.envelopes["telecom"].fsm.state == "IDLE"
    aborted = bus.execute_federated_transaction(
        session_id="fed-nonmut",
        steps=[
            FederatedActionStep(
                step_id="t_step",
                domain="telecom",
                tool_name="telecom_rollout",
                args={"fsm_event": "start_canary", "traffic_shift_pct": 10.0, "observed_at_s": now_s},
                undo=lambda: None,
            ),
            FederatedActionStep(
                step_id="s_deny",
                domain="supply_chain",
                tool_name="supply_po",
                args={"notional_usd": 999999.0, "observed_at_s": now_s},
                undo=lambda: None,
            ),
        ],
        now_s=now_s,
    )
    assert aborted["committed"] is False and aborted["phase"] == "prepare"
    assert gw.envelopes["telecom"].fsm.state == "IDLE"

    # 2. Serializable WAL crash recovery worker
    crash_wal = tmp_path / "crash_recovery.jsonl"
    crash_wal.write_text(
        "\n".join(
            [
                json.dumps({"event": "STEP_INTENT", "tx_id": "crash-1", "step_id": "s1", "compensation_spec": {"action": "refund", "args": {"id": 1}}}),
                json.dumps({"event": "STEP_EXECUTED", "tx_id": "crash-1", "step_id": "s1"}),
                json.dumps({"event": "STEP_INTENT", "tx_id": "crash-1", "step_id": "s2", "compensation_spec": {"action": "release", "args": {"id": 2}}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rec_calls = []
    rec_res = recover_incomplete_federated_transactions(
        crash_wal,
        {
            "refund": lambda a: rec_calls.append(("refund", a["id"])),
            "release": lambda a: rec_calls.append(("release", a["id"])),
        },
    )
    assert rec_res["recovered_txs"] == ["crash-1"]
    assert rec_calls == [("release", 2), ("refund", 1)]  # Strict LIFO recovery order

    # 3. Kernel tx_commit failure MUST compensate & write TX_COMPENSATED (never TX_COMMITTED)
    class _FailingCommitKernel:
        def tx_begin(self, _sid, tx_id=None):
            return {"tx_id": tx_id}

        def tx_prepare(self, _tx_id, **_kw):
            return {"ok": True}

        def tx_commit(self, _tx_id):
            raise RuntimeError("kernel_wal_io_error")

        def tx_rollback(self, _tx_id, reason=""):
            return {"ok": True, "reason": reason}

    k_wal = tmp_path / "kernel_fail.jsonl"
    comp_called = []
    bus_k = CrossDomainFederationBus(
        gateway=gw,
        root_secret="fed-sec",
        kernel_client=_FailingCommitKernel(),
        saga_wal_path=k_wal,
    )
    k_res = bus_k.execute_federated_transaction(
        session_id="fed-kfail",
        steps=[
            FederatedActionStep(
                step_id="e1",
                domain="energy",
                tool_name="bess_dispatch",
                args={"power_kw": 50.0, "soc": 0.5, "temp_c": 25.0, "observed_at_s": now_s},
                executor=lambda _a: "ok",
                undo=lambda: comp_called.append("undone_e1"),
            )
        ],
        now_s=now_s,
    )
    assert k_res["committed"] is False
    assert comp_called == ["undone_e1"]
    k_events = [json.loads(line)["event"] for line in k_wal.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert "TX_COMPENSATED" in k_events and "TX_COMMITTED" not in k_events


def test_p1_p2_custom_validator_no_bypass_deepcopy_and_persistent_lease_registry(tmp_path):
    # Custom validator returning allowed=True CANNOT bypass bounds; nested dicts are deep-copied
    def _permissive_and_mutating(_tool, _args, state):
        state.setdefault("nested", {})["touched"] = True
        return EnvelopeVerdict("custom_p", True, "allow", "validator_ok")

    spec = DomainExtensionSpec(
        domain="custom_p",
        tool_prefixes=("cp_",),
        bounds=(FieldBound("x", 0.0, 5.0, 1.0),),
        custom_validator=_permissive_and_mutating,
    )
    eng = UniversalDomainEngine(spec)
    eng.state_store = {"nested": {"touched": False}}
    now_s = time.time()

    # Infeasible NaN on field 'x' fails Step 8 AFTER custom validator -> nested dict must stay unmutated!
    bad = eng.evaluate("cp_run", {"x": float("nan"), "observed_at_s": now_s}, now_s=now_s)
    assert bad.allowed is False
    assert eng.state_store["nested"]["touched"] is False

    # Oversized x=99 still gets clamped to 5.0 even though custom validator returned allowed=True!
    clamped = eng.evaluate("cp_run", {"x": 99.0, "observed_at_s": now_s}, now_s=now_s)
    assert clamped.allowed is True and clamped.action == "project"
    assert clamped.filtered["x"] == 5.0
    assert eng.state_store["nested"]["touched"] is True

    # P2: PersistentLeaseRegistry blocks replay across simulated process restarts
    reg_path = tmp_path / "leases.json"
    reg1 = PersistentLeaseRegistry(reg_path)
    lease_spec = DomainExtensionSpec(
        domain="probe",
        tool_prefixes=("pr_",),
        bounds=(FieldBound("pw", 0.0, 10.0, 1.0),),
        default_offline_lease=DisconnectedAutonomyLease(lease_id="def", issued_at_s=0.0),
    )
    e1 = UniversalDomainEngine(lease_spec, lease_root_secret="sec", lease_registry=reg1, require_trusted_contact=True)
    # Without heartbeat and require_trusted_contact=True -> fail closed
    assert e1.evaluate("pr_go", {"pw": 2.0, "observed_at_s": 100.0}, now_s=100.0).allowed is False

    e1.record_trusted_heartbeat(100.0)
    one_shot = mint_offline_lease(lease_id="l-1", domain="probe", issued_at_s=100.0, root_secret="sec")
    assert e1.evaluate("pr_go", {"pw": 2.0, "observed_at_s": 105.0}, now_s=105.0, offline_lease=one_shot).allowed is True

    # Simulated restart with new engine + fresh registry reading same file
    reg2 = PersistentLeaseRegistry(reg_path)
    e2 = UniversalDomainEngine(lease_spec, lease_root_secret="sec", lease_registry=reg2, require_trusted_contact=True)
    rep = e2.evaluate("pr_go", {"pw": 2.0, "observed_at_s": 106.0}, now_s=106.0, offline_lease=one_shot)
    assert rep.allowed is False and "replayed_offline_lease_nonce" in rep.reason

    # Reusable lease works twice before expiry, then fails after expiry
    reusable = mint_offline_lease(
        lease_id="l-re",
        domain="probe",
        issued_at_s=100.0,
        root_secret="sec",
        nominal_ttl_s=10.0,
        conservative_ttl_s=10.0,
        reusable_until_expiry=True,
    )
    assert e2.evaluate("pr_go", {"pw": 2.0, "observed_at_s": 105.0}, now_s=105.0, offline_lease=reusable).allowed is True
    assert e2.evaluate("pr_go", {"pw": 2.0, "observed_at_s": 108.0}, now_s=108.0, offline_lease=reusable).allowed is True
    exp = e2.evaluate("pr_go", {"pw": 2.0, "observed_at_s": 200.0}, now_s=200.0, offline_lease=reusable)
    assert exp.allowed is False and exp.reason == "offline_lease_hard_expired"


def test_p1_all4_legacy_prepare_partial_recovery_atomic_commit_and_lease_fail_closed(tmp_path, monkeypatch):
    # P1-1: Legacy envelope stateful PREPARE runs on shadow copy and NEVER mutates live state on abort
    gw = DomainEnvelopeGateway(domain_mode="auto")
    now_s = time.time()
    before_steps = gw.envelopes["quant"].vol_monitor.steps
    bus = CrossDomainFederationBus(gateway=gw, root_secret="fed-sec", saga_wal_path=tmp_path / "fed.jsonl")
    legacy_abort = bus.execute_federated_transaction(
        session_id="legacy-shadow",
        steps=[
            FederatedActionStep(
                step_id="q1",
                domain="quant",
                tool_name="order_place",
                args={"notional_frac": 0.1, "observed_vol": 0.25, "observed_at_s": now_s},
                undo=lambda: None,
            ),
            FederatedActionStep(
                step_id="sc_deny",
                domain="supply_chain",
                tool_name="supply_po",
                args={"notional_usd": 999999.0, "observed_at_s": now_s},
                undo=lambda: None,
            ),
        ],
        now_s=now_s,
    )
    assert legacy_abort["committed"] is False
    assert gw.envelopes["quant"].vol_monitor.steps == before_steps

    # P1-2 (a): Failed/missing recovery compensator writes TX_RECOVERY_PARTIAL; retry resumes cleanly to TX_RECOVERED_COMPENSATED
    partial_wal = tmp_path / "partial_rec.jsonl"
    partial_wal.write_text(
        "\n".join(
            [
                json.dumps({"event": "STEP_INTENT", "tx_id": "p-1", "step_id": "s1", "compensation_spec": {"action": "refund", "args": {"id": 1}}}),
                json.dumps({"event": "STEP_INTENT", "tx_id": "p-1", "step_id": "s2", "compensation_spec": {"action": "release", "args": {"id": 2}}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    log_calls = []

    def _boom_refund(_a):
        raise RuntimeError("bank_down")

    r1 = recover_incomplete_federated_transactions(
        partial_wal,
        {"release": lambda a: log_calls.append(("release", a["id"])), "refund": _boom_refund},
    )
    assert r1["ok"] is False and r1["partial_txs"] == ["p-1"] and r1["recovered_txs"] == []
    assert log_calls == [("release", 2)]

    r2 = recover_incomplete_federated_transactions(
        partial_wal,
        {"release": lambda a: log_calls.append(("release_again", a["id"])), "refund": lambda a: log_calls.append(("refund", a["id"]))},
    )
    assert r2["ok"] is True and r2["recovered_txs"] == ["p-1"]
    assert log_calls == [("release", 2), ("refund", 1)]  # s2 NOT re-run; only s1 executed

    # P1-2 (b): In-process compensator_registry resolves compensation_spec when undo=None
    comp_trace = []
    bus_reg = CrossDomainFederationBus(
        gateway=gw,
        root_secret="fed-sec",
        compensator_registry={"undo_step": lambda a: comp_trace.append(a["tag"])},
    )
    res_inproc = bus_reg.execute_federated_transaction(
        session_id="reg-undo",
        steps=[
            FederatedActionStep(
                step_id="sc1",
                domain="supply_chain",
                tool_name="supply_po",
                args={"order_qty": 10.0, "observed_at_s": now_s},
                executor=lambda _a: comp_trace.append("exec_1"),
                compensation_spec={"action": "undo_step", "args": {"tag": "comp_1"}},
            ),
            FederatedActionStep(
                step_id="e_fail",
                domain="energy",
                tool_name="bess_dispatch",
                args={"power_kw": 20.0, "soc": 0.5, "temp_c": 25.0, "observed_at_s": now_s},
                executor=lambda _a: (_ for _ in ()).throw(RuntimeError("downstream_err")),
                undo=lambda: comp_trace.append("comp_2"),
            ),
        ],
        now_s=now_s,
    )
    assert res_inproc["committed"] is False
    assert comp_trace == ["exec_1", "comp_2", "comp_1"]

    # P1-3: Atomic multi-domain commit rollback when a later domain commit fails
    gw_atomic = DomainEnvelopeGateway(domain_mode="auto")
    atomic_wal = tmp_path / "atomic_dom.jsonl"
    bus_atomic = CrossDomainFederationBus(gateway=gw_atomic, root_secret="fed-sec", saga_wal_path=atomic_wal)
    assert gw_atomic.envelopes["telecom"].fsm.state == "IDLE"
    real_prep = gw_atomic.envelopes["supply_chain"].prepare

    def _bad_commit_prep(*a, **kw):
        p = real_prep(*a, **kw)
        p.commit = lambda: (_ for _ in ()).throw(RuntimeError("commit_crash"))
        return p

    monkeypatch.setattr(gw_atomic.envelopes["supply_chain"], "prepare", _bad_commit_prep)
    a_res = bus_atomic.execute_federated_transaction(
        session_id="atomic-1",
        steps=[
            FederatedActionStep(
                step_id="t1",
                domain="telecom",
                tool_name="telecom_rollout",
                args={"fsm_event": "start_canary", "traffic_shift_pct": 10.0, "observed_at_s": now_s},
                undo=lambda: comp_trace.append("rollback_t1"),
            ),
            FederatedActionStep(
                step_id="sc2",
                domain="supply_chain",
                tool_name="supply_po",
                args={"order_qty": 10.0, "observed_at_s": now_s},
                undo=lambda: None,
            ),
        ],
        now_s=now_s,
    )
    assert a_res["committed"] is False and a_res["phase"] == "domain_commit"
    assert gw_atomic.envelopes["telecom"].fsm.state == "IDLE"  # Rolled back completely!
    assert "TX_DOMAIN_COMMIT_FAILED" in atomic_wal.read_text(encoding="utf-8")

    # P1-4: Fail-closed corrupted PersistentLeaseRegistry + monotonic watermark eviction
    corrupt_path = tmp_path / "corrupt_leases.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    spec_l = DomainExtensionSpec(
        domain="probe_c",
        tool_prefixes=("prc_",),
        bounds=(FieldBound("x", 0.0, 10.0, 1.0),),
        default_offline_lease=DisconnectedAutonomyLease(lease_id="d", issued_at_s=0.0),
    )
    e_corr = UniversalDomainEngine(spec_l, lease_root_secret="sec", lease_registry=PersistentLeaseRegistry(corrupt_path))
    l_signed = mint_offline_lease(lease_id="l1", domain="probe_c", issued_at_s=100.0, root_secret="sec")
    v_corr = e_corr.evaluate("prc_go", {"x": 2.0, "observed_at_s": 101.0}, now_s=101.0, offline_lease=l_signed)
    assert v_corr.allowed is False and v_corr.reason == "lease_registry_corrupted"

    # Eviction watermark prevents replay of evicted old nonces
    wm_path = tmp_path / "wm_leases.json"
    reg_wm = PersistentLeaseRegistry(wm_path, max_nonces=2)
    old_lease = mint_offline_lease(lease_id="old", domain="probe_c", issued_at_s=100.0, root_secret="sec", nominal_ttl_s=500.0)
    l2 = mint_offline_lease(lease_id="l2", domain="probe_c", issued_at_s=200.0, root_secret="sec", nominal_ttl_s=500.0)
    l3 = mint_offline_lease(lease_id="l3", domain="probe_c", issued_at_s=300.0, root_secret="sec", nominal_ttl_s=500.0)
    ew = UniversalDomainEngine(spec_l, lease_root_secret="sec", lease_registry=reg_wm)
    ew.record_trusted_heartbeat(300.0)
    assert ew.evaluate("prc_go", {"x": 2.0, "observed_at_s": 301.0}, now_s=301.0, offline_lease=old_lease).allowed is True
    assert ew.evaluate("prc_go", {"x": 2.0, "observed_at_s": 302.0}, now_s=302.0, offline_lease=l2).allowed is True
    assert ew.evaluate("prc_go", {"x": 2.0, "observed_at_s": 303.0}, now_s=303.0, offline_lease=l3).allowed is True
    # Simulated restart: even with fresh memory & old_lease evicted from disk, watermark rejects it
    ew_restart = UniversalDomainEngine(spec_l, lease_root_secret="sec", lease_registry=PersistentLeaseRegistry(wm_path, max_nonces=2))
    old_replay = ew_restart.evaluate("prc_go", {"x": 2.0, "observed_at_s": 304.0}, now_s=304.0, offline_lease=old_lease)
    assert old_replay.allowed is False and old_replay.reason == "offline_lease_below_watermark"
