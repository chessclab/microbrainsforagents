import random

import pytest

from aetheris_microbrains.core.meta_compute_router import (
    MetaComputeRouter,
    MetaOrchestrator,
    static_ladder_tier,
)


def test_deny_spends_nothing_and_never_consults_posterior():
    r = MetaComputeRouter()
    d = r.route("agent:d0", risk="low", gate_decision="deny")
    assert d.action == "deny" and d.tier is None and d.cost == 0.0 and r.spent == 0.0
    assert r.policy_table() == {}


@pytest.mark.parametrize("gate", ["escalate", "weird", ""])
def test_non_allow_gate_fails_closed_to_escalation(gate):
    d = MetaComputeRouter().route("x", risk="low", gate_decision=gate)
    assert d.action == "escalate" and d.tier == "human" and d.cost == 0.0


def test_risk_floor_is_never_violated():
    r = MetaComputeRouter(seed=3)
    for _ in range(500):
        d = r.route("robot:d0", risk="high", gate_decision="allow")
        assert d.tier in ("ensemble", "frontier")
        r.update("robot:d0", d.tier, True)
    # unknown risk -> only the most capable tier
    assert r.route("c", risk="unknown", gate_decision="allow").tier == "frontier"


def test_bad_floor_config_rejected():
    with pytest.raises(ValueError):
        MetaComputeRouter(risk_floors={"low": "nope"})


def test_learns_cheap_tier_for_easy_and_strong_tier_for_hard():
    # value=5: on "hard", frontier utility 0.95*5-1.0=3.75 beats ensemble 0.5*5-0.3=2.2
    r = MetaComputeRouter(seed=0, value_of_success=5.0)
    rng = random.Random(0)
    skill = {"local": 0.97, "specialist": 0.98, "ensemble": 0.99, "frontier": 0.99}
    hard = {"local": 0.05, "specialist": 0.2, "ensemble": 0.5, "frontier": 0.95}
    for _ in range(3000):
        for ctx, tab in (("easy", skill), ("hard", hard)):
            d = r.route(ctx, risk="low", gate_decision="allow")
            r.update(ctx, d.tier, rng.random() < tab[d.tier])
    easy = r.route("easy", risk="low", gate_decision="allow", explore=False).tier
    hardt = r.route("hard", risk="low", gate_decision="allow", explore=False).tier
    assert easy == "local" and hardt == "frontier"


def test_prefers_cheaper_tier_when_utility_says_so():
    # value=1: on "hard", ensemble 0.5-0.3=0.2 beats frontier 0.95-1.0=-0.05
    r = MetaComputeRouter(seed=1)
    rng = random.Random(1)
    hard = {"local": 0.05, "specialist": 0.2, "ensemble": 0.5, "frontier": 0.95}
    for _ in range(3000):
        d = r.route("hard", risk="low", gate_decision="allow")
        r.update("hard", d.tier, rng.random() < hard[d.tier])
    assert r.route("hard", risk="low", gate_decision="allow", explore=False).tier == "ensemble"


def test_static_ladder_respects_floor():
    r = MetaComputeRouter()
    assert static_ladder_tier(0, "high", r) == "ensemble"
    assert static_ladder_tier(1, "low", r) == "specialist"


def test_sync_from_economics_ledger(tmp_path):
    ledger = tmp_path / "economics_ledger.jsonl"
    writer = MetaComputeRouter(seed=2)
    for _ in range(8):
        writer.record_outcome("agent:read", "local", True, model_id="qwen-7b", ledger_path=ledger)
    for _ in range(8):
        writer.record_outcome("agent:refactor", "local", False, model_id="qwen-7b", ledger_path=ledger)
        writer.record_outcome("agent:refactor", "frontier", True, model_id="claude-sonnet", ledger_path=ledger)

    reader = MetaComputeRouter(seed=2, value_of_success=3.0)
    n = reader.sync_from_ledger(ledger_path=ledger, tier_map={"qwen-7b": "local", "claude-sonnet": "frontier"})
    assert n == 24
    assert reader.route("agent:read", risk="low", gate_decision="allow", explore=False).tier == "local"
    assert reader.route("agent:refactor", risk="low", gate_decision="allow", explore=False).tier == "frontier"


def test_meta_orchestrator_end_to_end_dispatch_and_ledger_learning(tmp_path):
    ledger = tmp_path / "orch_ledger.jsonl"
    calls = {"local": 0, "specialist": 0, "ensemble": 0, "frontier": 0}

    def _make_exec(tier_name, ok_val):
        def _run(task):
            calls[tier_name] += 1
            return ok_val
        return _run

    router = MetaComputeRouter(seed=0, value_of_success=3.0)
    orch = MetaOrchestrator(
        router,
        {
            "local": _make_exec("local", "ok_easy"),
            "specialist": _make_exec("specialist", "ok_easy"),
            "ensemble": _make_exec("ensemble", "ok_easy"),
            "frontier": _make_exec("frontier", "ok_easy"),
        },
        ledger_path=ledger,
    )
    # Deterministic core deny/escalate never invoke any executor
    d_deny = orch.execute("agent:rm", risk="low", gate_decision="deny", task="x", verify_outcome=lambda o: True)
    d_esc = orch.execute("agent:weird", risk="low", gate_decision="escalate", task="x", verify_outcome=lambda o: True)
    assert not d_deny["executed"] and not d_esc["executed"] and sum(calls.values()) == 0

    for _ in range(30):
        orch.execute("agent:easy", risk="low", gate_decision="allow", task="read", verify_outcome=lambda o: o == "ok_easy")
    assert router.route("agent:easy", risk="low", gate_decision="allow", explore=False).tier == "local"
    assert ledger.exists() and router.sync_from_ledger(ledger_path=ledger) == 30


def test_drift_report_flags_regime_change():
    router = MetaComputeRouter(seed=0, window=10)
    for _ in range(30):
        router.update("agent:x", "local", True)
    assert router.drift_report() == {}
    for _ in range(10):
        router.update("agent:x", "local", False)
    report = router.drift_report()
    assert "agent:x|local" in report
    assert report["agent:x|local"]["direction"] == "degrading"
    assert report["agent:x|local"]["samples"] == 10


def test_drift_report_silent_for_stationary_cell():
    router = MetaComputeRouter(seed=0, window=10)
    for _ in range(40):
        router.update("agent:y", "local", True)
    assert router.drift_report() == {}


def test_sync_from_ledger_treats_abstention_as_not_success(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    writer = MetaComputeRouter(seed=0)
    writer.record_outcome("agent:q", "local", True, abstained=True, model_id="m1", ledger_path=ledger)
    reader = MetaComputeRouter(seed=0)
    assert reader.sync_from_ledger(ledger_path=ledger, tier_map={"m1": "local"}) == 1
    _a, b = reader._cell("agent:q", "local")
    assert b == 2.0  # prior 1 + one failure: an abstention is never a success
