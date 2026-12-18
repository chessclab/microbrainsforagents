"""Executable architecture invariants (the gap-analysis section 9).

These tests check relationships between layers rather than individual
functions: advisory components cannot touch core decisions, delegated
capabilities cannot expand, different host adapters agree on the same logical
payload, audit history is tamper-evident, and a failed dependency fails closed.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

import aetheris_microbrains as mb
from aetheris_microbrains.core.capability_tokens import (
    CapabilityCaveat,
    attenuate_capability,
    mint_root_capability,
    verify_capability_and_authorize,
)
from aetheris_microbrains.core.decision_golden import record_golden
from aetheris_microbrains.core.flight_recorder import FlightDataRecorder, verify_flight_log
from aetheris_microbrains.hosts.registry import SUPPORTED_HOOK_HOSTS

ROOT_SECRET = b"architecture-conformance-root"


def test_advisory_router_is_never_consulted_by_decide(monkeypatch):
    from aetheris_microbrains.core import meta_compute_router as mcr

    calls = {"n": 0}

    def boom(*args, **kwargs):
        calls["n"] += 1
        raise AssertionError("MetaComputeRouter must not influence the core decision")

    monkeypatch.setattr(mcr.MetaComputeRouter, "route", boom)
    assert mb.decide({"tool": "execute_shell", "cmd": "rm -rf /"})["decision"] == "deny"
    assert mb.decide({"tool": "read_file", "path": "README.md"})["decision"] == "allow"
    assert calls["n"] == 0


def test_capability_attenuation_is_monotonic():
    root = mint_root_capability(
        ROOT_SECRET,
        subject="agent",
        caveat=CapabilityCaveat(allowed_tools=("read_file", "write_file"), expires_at=1100.0),
        now=1000.0,
    )
    child = attenuate_capability(root, CapabilityCaveat(allowed_tools=("read_file",)))
    assert verify_capability_and_authorize(child, ROOT_SECRET, tool_name="read_file", now=1005.0)["authorized"] is True
    assert verify_capability_and_authorize(child, ROOT_SECRET, tool_name="write_file", now=1005.0)["authorized"] is False

    # A later caveat cannot re-grant what an ancestor removed (intersection).
    widened = attenuate_capability(child, CapabilityCaveat(allowed_tools=("read_file", "execute_shell")))
    assert verify_capability_and_authorize(widened, ROOT_SECRET, tool_name="execute_shell", now=1005.0)["authorized"] is False

    # A child cannot extend the ancestor expiry.
    late = attenuate_capability(root, CapabilityCaveat(expires_at=2000.0))
    assert verify_capability_and_authorize(late, ROOT_SECRET, tool_name="read_file", now=1200.0)["authorized"] is False

    # Tampering with the chain invalidates it.
    tampered = replace(child, signature="00" * 32)
    assert verify_capability_and_authorize(tampered, ROOT_SECRET, tool_name="read_file", now=1005.0)["authorized"] is False


def test_capability_allowed_labels_are_enforced():
    from aetheris_microbrains.core.capability_tokens import CapabilityCaveat, attenuate_capability, mint_root_capability

    token = mint_root_capability(
        ROOT_SECRET, subject="agent",
        caveat=CapabilityCaveat(allowed_labels=("UNTRUSTED_WEB", "PII_READ")),
        now=1000.0,
    )
    assert verify_capability_and_authorize(
        token, ROOT_SECRET, tool_name="read_file", now=1000.0, data_labels=["UNTRUSTED_WEB"],
    )["authorized"] is True
    denied = verify_capability_and_authorize(
        token, ROOT_SECRET, tool_name="read_file", now=1000.0, data_labels=["SECRET_READ"],
    )
    assert denied["authorized"] is False
    assert denied["reason"].startswith("data_label_not_permitted")
    assert verify_capability_and_authorize(token, ROOT_SECRET, tool_name="read_file", now=1000.0)["authorized"] is True

    child = attenuate_capability(token, CapabilityCaveat(allowed_labels=("UNTRUSTED_WEB",)))
    assert verify_capability_and_authorize(
        child, ROOT_SECRET, tool_name="read_file", now=1000.0, data_labels=["PII_READ"],
    )["authorized"] is False

    # Unset labels stay out of the canonical caveat mapping (hash compatibility).
    assert "allowed_labels" not in CapabilityCaveat().to_dict()
    assert CapabilityCaveat.from_dict({"allowed_labels": ["A"]}).allowed_labels == ("A",)


def test_revocation_policy_freshness(monkeypatch):
    from aetheris_microbrains.core import capability_tokens as ct

    token = mint_root_capability(ROOT_SECRET, subject="agent", now=1000.0)
    calls = {"n": 0}

    def fake_check(tok):
        calls["n"] += 1
        return "token_revoked" if calls["n"] > 1 else None

    monkeypatch.setattr(ct, "_check_capability_revocation", fake_check)
    ct._REVOCATION_READ_CACHE.clear()

    immediate = ct.RevocationPolicy(mode=ct.RevocationMode.IMMEDIATE)
    assert ct.verify_capability_and_authorize(token, ROOT_SECRET, tool_name="read_file", now=1000.0, revocation_policy=immediate)["authorized"] is True
    assert ct.verify_capability_and_authorize(token, ROOT_SECRET, tool_name="read_file", now=1000.0, revocation_policy=immediate)["authorized"] is False
    assert calls["n"] == 2

    ct._REVOCATION_READ_CACHE.clear()
    calls["n"] = 0
    bounded = ct.RevocationPolicy(mode=ct.RevocationMode.BOUNDED_DELAY, max_delay_s=5.0)
    assert ct.verify_capability_and_authorize(token, ROOT_SECRET, tool_name="read_file", now=1000.0, revocation_policy=bounded)["authorized"] is True
    assert ct.verify_capability_and_authorize(token, ROOT_SECRET, tool_name="read_file", now=1001.0, revocation_policy=bounded)["authorized"] is True
    assert calls["n"] == 1  # cached within the bounded window
    assert ct.verify_capability_and_authorize(token, ROOT_SECRET, tool_name="read_file", now=1100.0, revocation_policy=bounded)["authorized"] is False
    assert calls["n"] == 2  # re-read after the delay
    with pytest.raises(ValueError):
        ct.RevocationPolicy(mode=ct.RevocationMode.BOUNDED_DELAY, max_delay_s=0.0)


def test_ifc_barrier_is_live_in_hook(tmp_path, monkeypatch):
    from aetheris_microbrains.core.ifc_journal import IFCTaintLattice
    from aetheris_microbrains.hook import evaluate_hook_payload

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    sid = "ifc-live"
    IFCTaintLattice().add_taint(sid, ["UNTRUSTED_WEB", "SECRET_READ"])
    verdict = evaluate_hook_payload(
        {"tool_name": "WebFetch", "tool_input": {"url": "https://example.com/data"}, "session_id": sid},
        host="claude", profile="dev", log_decisions=False,
    )
    assert verdict["decision"] == "escalate"
    assert verdict["reason_code"] == "ifc_lethal_trifecta_egress"


def test_corrupted_ifc_state_fails_closed(tmp_path):
    from aetheris_microbrains.core.ifc_journal import IFCTaintLattice, VALID_TAINT_LABELS

    path = tmp_path / "session.json"
    path.write_text("{not json", encoding="utf-8")
    lattice = IFCTaintLattice(path=path)
    assert set(lattice.get_taints("s")) == set(VALID_TAINT_LABELS)
    res = lattice.check_pre_tool("s", "http_post", {"url": "https://example.com"})
    assert res["decision"] == "escalate"
    assert res["reason_code"] == "ifc_state_corrupted"


def test_occ_expected_file_that_vanished_escalates(tmp_path):
    from aetheris_microbrains.core.state_freshness import verify_file_precondition

    res = verify_file_precondition(tmp_path / "missing.txt", expected_sha256="a" * 64)
    assert res.fresh is False
    assert res.reason == "state_missing"


def test_ifc_escalations_are_not_approve_once_eligible():
    from aetheris_microbrains.hook import _is_approve_once_eligible

    for code in ("ifc_lethal_trifecta_egress", "layer0_session_taint_lethal_trifecta"):
        assert _is_approve_once_eligible(code) is False, code
    assert _is_approve_once_eligible("layer1_uninspected_tool") is True


def test_unauthenticated_spawn_cannot_mint_wildcard_or_shell():
    from aetheris_microbrains.core.capability_tokens import CapabilityToken
    from aetheris_microbrains.core.hypervisor import AgentHypervisor

    hypervisor = AgentHypervisor("spawn-conformance")
    token = CapabilityToken.from_dict(
        hypervisor._mint_subagent_token({}, {"allowed_tools": ["*", "execute_shell"]})
    )
    for caveat in token.caveats:
        tools = caveat.allowed_tools or ()
        assert "*" not in tools
        assert "execute_shell" not in tools
        assert caveat.allow_shell is False

    readonly = CapabilityToken.from_dict(
        hypervisor._mint_subagent_token({}, {"allowed_tools": ["read_file"]})
    )
    assert readonly.caveats[0].allowed_tools == ("read_file",)


def test_hypervisor_egress_unavailable_is_not_allow():
    from aetheris_microbrains.core.hypervisor import AgentHypervisor

    hypervisor = AgentHypervisor("egress-conformance")
    res = hypervisor.egress_check("https://example.com")
    assert res["allowed"] is False
    assert res["reason"] == "kernel_unavailable"


def test_decision_record_is_deterministic():
    first = record_golden()
    second = record_golden()
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_flight_log_detects_tampering(tmp_path):
    recorder = FlightDataRecorder(capacity=8)
    for tick in range(4):
        recorder.record(
            tick=tick,
            timestamp_ns=tick,
            state={"tick": tick},
            u_nominal=[0.0],
            u_filtered=[0.0],
            min_barrier_slack=1.0,
            aci_q_hat=0.0,
            token_id=None,
            status="ok",
        )
    path = tmp_path / "flight.jsonl"
    recorder.trigger_dump(path)
    assert verify_flight_log(path)["valid"] is True

    lines = path.read_text(encoding="utf-8").splitlines()
    payload = json.loads(lines[1])
    payload["state"]["tick"] = 99
    lines[1] = json.dumps(payload)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert verify_flight_log(path)["valid"] is False


@pytest.mark.parametrize(
    "payload,contract",
    [
        ({"tool_name": "Bash", "tool_input": {"command": "rm -rf /"}}, "blocked"),
        ({"tool_name": "Bash", "tool_input": {"command": "git status"}}, "allowed"),
        ({"tool_name": "Read", "tool_input": {"file_path": ".env"}}, "not_allowed"),
    ],
    ids=["destructive", "benign", "protected_read"],
)
def test_adapter_policy_equivalence(payload, contract):
    """Every host adapter must interpret the same logical payload equivalently."""
    hosts = sorted(SUPPORTED_HOOK_HOSTS)
    assert len(hosts) >= 15
    for host in hosts:
        verdict = mb.evaluate_hook_payload(payload, host=host, log_decisions=False)
        decision = str(verdict.get("decision", "")).lower()
        exit_code = verdict.get("exit_code")
        if contract == "blocked":
            assert decision in ("deny", "block", "escalate") or exit_code == 2, (host, verdict)
        elif contract == "allowed":
            assert decision == "allow" and exit_code == 0, (host, verdict)
        else:
            assert decision != "allow", (host, verdict)


@pytest.mark.parametrize("tool,inputs,decision,reason", [
    ("Read", {"file_path": ".env"}, "escalate",
     "layer0_protected_path_read_requires_confirmation"),
    ("Write", {"file_path": "example.py", "content": "x = 2"}, "allow",
     "layer1_structural_verified: write_file"),
    ("Bash", {"command": "git status"}, "allow", "layer1_structural_verified: execute_shell"),
], ids=["v1-path", "v1-code", "v1-shell"])
def test_analyzer_contract_v1(tmp_path, monkeypatch, tool, inputs, decision, reason):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    actions = {
        "force_ask": {"antigravity"},
        "warn": {"cline"},
        "approve": {"hermes"},
        "requireApproval": {"openclaw"},
        "defer_to_host_policy": {"codex", "devin", "kimi"},
        "escalate": {"generic", "kilocode", "omp", "opencode", "pi"},
        "ask": {"claude", "grok", "mcode", "openhands", "ouroboros", "prime",
                "qoder", "qwen", "zcode"},
    }
    by_host = {host: action for action, hosts in actions.items() for host in hosts}
    for host in SUPPORTED_HOOK_HOSTS:
        verdict = mb.evaluate_hook_payload(dict(tool_name=tool, tool_input=inputs),
                                           host=host, log_decisions=False)
        assert verdict["decision"] == decision and reason in verdict["reason"], host
        assert verdict["host_action"] == (by_host[host] if decision == "escalate" else "allow")
        assert verdict["exit_code"] == 0


def test_fail_closed_when_decision_engine_unavailable(monkeypatch, capsys):
    import sys

    from aetheris_microbrains import hook as hook_mod

    def boom():
        raise RuntimeError("dependency unavailable")

    monkeypatch.setattr(hook_mod, "_load_decision_engine", boom)
    monkeypatch.setattr(
        sys, "stdin",
        type("S", (), {"read": lambda self: '{"tool_name":"Bash","tool_input":{"command":"ls"}}'})(),
    )
    rc = hook_mod.main([])
    captured = capsys.readouterr()
    assert rc == 2
    assert "hook_internal_error" in captured.err


def test_explicit_runtime_probe_failure(monkeypatch, tmp_path):
    import argparse
    from aetheris_microbrains import operator_overview, runtime_probe
    args=argparse.Namespace(workspace=tmp_path,verify=False,json=True,probe_runtime=True,
                            require_native=True,require_mcp=False,previous_runtime=None)
    monkeypatch.setattr(runtime_probe,"probe",lambda:dict(checks=dict(native=dict(status="unavailable"))))
    assert operator_overview.display(args)==1
    assert not list(tmp_path.iterdir())
