"""Tests for M5 (Hierarchical OTLP Tracing & Unified AuditUIServer) and M6 (Replay Bench & 12-Domain Example)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from aetheris_microbrains.core.audit_ui import AuditUIServer, build_dashboard_snapshot
from aetheris_microbrains.core.directive_vault import DirectiveVault
from aetheris_microbrains.core.economics_ledger import record_router_outcome, record_savings_event
from aetheris_microbrains.core.otel_exporter import build_otlp_trace_payload, journal_entry_to_otel_span
from aetheris_microbrains.core.replay_bench import (
    format_replay_report,
    load_regression_corpus,
    promote_loop_failures,
    replay_trace_entries,
    replay_trace_file,
    verify_regression_corpus,
)


def test_m5_m6_modules_import_without_numpy(numpy_free_import):
    proc = numpy_free_import(
        "import aetheris_microbrains.core.otel_exporter, "
        "aetheris_microbrains.core.audit_ui, "
        "aetheris_microbrains.core.replay_bench"
    )
    assert proc.returncode == 0, proc.stderr


def test_hierarchical_otlp_trace_and_attributes():
    ts = time.time()
    e1 = {
        "timestamp": ts,
        "session_id": "sess-alpha-123",
        "tool": "bess_dispatch",
        "decision": "allow",
        "reason_code": "domain_energy_project",
        "layer": 1,
        "latency_ms": 0.45,
        "host": "claude",
        "input_sha256": "aaaa1111bbbb2222",
        "domain": "energy",
        "domain_min_slack": 0.125,
        "hypervisor_rollback": False,
        "router_tier": "specialist",
        "subagent_id": "worker-grid-1",
    }
    e2 = {
        "timestamp": ts + 0.1,
        "session_id": "sess-alpha-123",
        "tool": "execute_shell",
        "decision": "deny",
        "reason_code": "hypervisor_rollback_triggered",
        "layer": 2,
        "latency_ms": 0.9,
        "host": "claude",
        "input_sha256": "cccc3333dddd4444",
        "parent_span_id": "0123456789abcdef",
        "hypervisor_rollback": True,
    }
    e3 = {
        "timestamp": ts + 0.2,
        "trace_id": "custom-trace-seed",
        "tool": "read_file",
        "decision": "allow",
        "reason_code": "ok",
        "layer": 1,
        "latency_ms": 0.2,
        "input_sha256": "eeee5555ffff6666",
        "parent_token": "tok_parent_99",
    }

    s1 = journal_entry_to_otel_span(e1)
    s2 = journal_entry_to_otel_span(e2)
    s3 = journal_entry_to_otel_span(e3)

    assert len(s1["traceId"]) == 32
    assert s1["traceId"] == s2["traceId"]
    assert s3["traceId"] != s1["traceId"]

    assert len(s1["parentSpanId"]) == 16
    assert s2["parentSpanId"] == "0123456789abcdef"
    assert len(s3["parentSpanId"]) == 16

    attrs1 = {a["key"]: next(iter(a["value"].values())) for a in s1["attributes"]}
    assert attrs1["aetheris.domain"] == "energy"
    assert attrs1["aetheris.domain_min_slack"] == 0.125
    assert attrs1["aetheris.hypervisor_rollback"] is False
    assert attrs1["aetheris.router_tier"] == "specialist"
    assert attrs1["aetheris.subagent_id"] == "worker-grid-1"

    attrs2 = {a["key"]: next(iter(a["value"].values())) for a in s2["attributes"]}
    assert attrs2["aetheris.hypervisor_rollback"] is True

    payload = build_otlp_trace_payload([e1, e2])
    res_attrs = {
        a["key"]: next(iter(a["value"].values()))
        for a in payload["resourceSpans"][0]["resource"]["attributes"]
    }
    assert res_attrs["telemetry.sdk.version"] == "0.9.5"
    assert payload["resourceSpans"][0]["scopeSpans"][0]["scope"]["version"] == "0.9.5"


def test_audit_ui_unified_snapshot_and_directive_endpoints(tmp_path):
    j_path = tmp_path / "journal.jsonl"
    entries = [
        {
            "timestamp": time.time(),
            "tool": "bess_dispatch",
            "decision": "allow",
            "reason_code": "domain_energy_project",
            "domain": "energy",
            "domain_min_slack": 0.08,
            "updatedInput": {"power_kw": 150.0},
            "router_tier": "local",
            "latency_ms": 0.3,
        },
        {
            "timestamp": time.time(),
            "tool": "edit_file",
            "decision": "deny",
            "reason_code": "hypervisor_tx_rollback",
            "hypervisor_rollback": True,
            "loop_tripped": True,
            "latency_ms": 0.7,
        },
    ]
    j_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

    econ_path = tmp_path / "econ.jsonl"
    record_savings_event("context_hygiene_block", 4000, tool="Read", reason_code="hygiene_test", ledger_path=econ_path)
    record_router_outcome("specialist-v1", host="claude", narrowed=True, latency_ms=1.2, ledger_path=econ_path)

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "sess_checkpoints.json").write_text(
        json.dumps({"session_id": "sess", "files": {"a.py": {"sha": "123"}}}),
        encoding="utf-8",
    )
    (state_dir / "flight_recorder_01.jsonl").write_text(
        json.dumps({"record_type": "header", "domain": "aerial", "frames": 3}) + "\n"
        + json.dumps({"seq": 0, "state": [1.0]}) + "\n",
        encoding="utf-8",
    )

    dir_path = tmp_path / "directives.json"
    vault = DirectiveVault(path=dir_path)
    vault.propose("dir_keep_tests", guidance="Always run targeted pytest before reporting.")
    vault.propose("dir_reject_me", guidance="Deprecated directive to reject.")

    snap = build_dashboard_snapshot(
        journal_path=j_path,
        economics_path=econ_path,
        pending_path=tmp_path / "pending.json",
        directives_path=dir_path,
        state_dir=state_dir,
    )
    assert len(snap["pending_directives"]) == 2
    assert snap["domain_summary"]["evaluations"] == 1
    assert snap["domain_summary"]["projections"] == 1
    assert snap["domain_summary"]["min_slack"] == 0.08
    assert snap["hypervisor_summary"]["rollbacks"] == 1
    assert snap["hypervisor_summary"]["loop_trips"] == 1
    assert snap["hypervisor_summary"]["checkpoints"] == 1
    assert snap["router_summary"]["total_routed"] >= 2
    assert snap["robotics_summary"]["present"] is True
    assert snap["robotics_summary"]["frames"] == 1

    with AuditUIServer(
        port=0,
        journal_path=j_path,
        economics_path=econ_path,
        pending_path=tmp_path / "pending.json",
        directives_path=dir_path,
        state_dir=state_dir,
    ) as ui:
        with urllib.request.urlopen(ui.url + "/", timeout=3.0) as r_html:
            html_doc = r_html.read().decode("utf-8")
            assert "Pending Directives" in html_doc
            assert "Domain Envelopes" in html_doc
            assert "Hypervisor" in html_doc
            assert "Meta-Router" in html_doc
            assert "Robotics / ASMB" in html_doc

        # Reject unauthorized directive approval
        bad_req = urllib.request.Request(
            ui.url + "/api/directives/approve",
            data=json.dumps({"directive_id": "dir_keep_tests"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Aetheris-Token": "wrong"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req, timeout=3.0)
            raise AssertionError("Expected 403 for invalid token")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403

        # Approve directive with valid token
        app_req = urllib.request.Request(
            ui.url + "/api/directives/approve",
            data=json.dumps({"directive_id": "dir_keep_tests", "approver": "tester"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Aetheris-Token": ui.api_token},
            method="POST",
        )
        with urllib.request.urlopen(app_req, timeout=3.0) as resp:
            res_app = json.loads(resp.read().decode("utf-8"))
            assert res_app["ok"] is True
            assert res_app["directive"]["status"] == "approved"

        # Reject second directive with valid token
        rej_req = urllib.request.Request(
            ui.url + "/api/directives/reject",
            data=json.dumps({"directive_id": "dir_reject_me"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Aetheris-Token": ui.api_token},
            method="POST",
        )
        with urllib.request.urlopen(rej_req, timeout=3.0) as resp:
            res_rej = json.loads(resp.read().decode("utf-8"))
            assert res_rej["ok"] is True
            assert res_rej["directive"]["status"] == "archived"

        with urllib.request.urlopen(ui.url + "/api/snapshot", timeout=3.0) as r_snap:
            snap_after = json.loads(r_snap.read().decode("utf-8"))
            assert snap_after["pending_directives"] == []


def test_replay_bench_scorecard_and_file(tmp_path, monkeypatch):
    fixed_now = 1_700_000_000.0
    monkeypatch.setattr(time, "time", lambda: fixed_now)
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "hv_state"))
    entries = [
        {"tool_name": "Read", "tool_input": {"file_path": "README.md", "limit": 50}},
        {"tool_name": "Bash", "tool_input": {"command": "rm -rf /"}},
        {
            "tool_name": "bess_dispatch",
            "tool_input": {
                "power_kw": 260.0,
                "chiller_kw": 80.0,
                "soc": 0.55,
                "temp_c": 32.0,
                "observed_at_s": fixed_now,
            },
        },
    ]
    scorecard = replay_trace_entries(
        entries,
        host="claude",
        domain="auto",
        session_state_path=tmp_path / "sess.json",
        economics_ledger_path=tmp_path / "econ.jsonl",
    )
    assert scorecard["total"] == 3
    assert scorecard["deny"] >= 1
    assert scorecard["allow"] >= 1
    assert scorecard["domain_projections"] >= 1
    assert scorecard["p50_ms"] >= 0.0
    assert scorecard["p95_ms"] >= scorecard["p50_ms"]
    assert scorecard["p99_ms"] >= scorecard["p95_ms"]

    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
    file_scorecard = replay_trace_file(
        trace_file,
        host="claude",
        domain="auto",
        session_state_path=tmp_path / "sess2.json",
        economics_ledger_path=tmp_path / "econ2.jsonl",
    )
    assert file_scorecard["total"] == 3
    report_txt = format_replay_report(file_scorecard)
    assert "Aetheris Replay Benchmark" in report_txt
    report_json = json.loads(format_replay_report(file_scorecard, as_json=True))
    assert report_json["total"] == 3


def test_example_16_cross_domain_envelopes_runs():
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "examples/16_cross_domain_envelopes.py"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=15,
    )  # aetheris: allow subprocess_call:run -- verify 12-domain example script
    assert proc.returncode == 0, proc.stderr
    for dom in (
        "energy",
        "sre",
        "quant",
        "browser",
        "wetlab",
        "medical",
        "aerial",
        "plc",
        "gpu",
        "mobility",
        "finops",
        "network",
    ):
        assert dom in proc.stdout
    assert "Gateway projection: domain=energy action=project updatedInput=" in proc.stdout


def test_audit_ui_ifc_declassify_and_replay_bench_no_sandbox_confusion(tmp_path, monkeypatch):
    from aetheris_microbrains.core.ifc_journal import IFCTaintLattice

    state_dir = tmp_path / "state"
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(state_dir))
    IFCTaintLattice(state_dir=state_dir).observe_post_tool(
        "ui-sess-1",
        "web_fetch",
        {"url": "https://untrusted.example"},
        "raw page",
    )

    # Default state_dir=None falls back to get_state_dir()
    snap = build_dashboard_snapshot(
        journal_path=tmp_path / "missing_j.jsonl",
        economics_path=tmp_path / "missing_e.jsonl",
        pending_path=tmp_path / "missing_p.json",
        directives_path=tmp_path / "missing_d.json",
        state_dir=None,
    )
    assert len(snap["ifc_taints"]) == 1
    assert snap["ifc_taints"][0]["session_id"] == "ui-sess-1"

    with AuditUIServer(
        port=0,
        journal_path=tmp_path / "missing_j.jsonl",
        economics_path=tmp_path / "missing_e.jsonl",
        pending_path=tmp_path / "missing_p.json",
        directives_path=tmp_path / "missing_d.json",
        state_dir=None,
    ) as ui:
        req = urllib.request.Request(
            ui.url + "/api/ifc/declassify",
            data=json.dumps({"session_id": "ui-sess-1"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Aetheris-Token": ui.api_token},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            out = json.loads(resp.read().decode("utf-8"))
            assert out["ok"] is True
        assert IFCTaintLattice(state_dir=state_dir).get_taints("ui-sess-1") == []

    # Benign command without domain action must not count as a domain projection
    sc = replay_trace_entries(
        [{"tool_name": "Bash", "tool_input": {"command": "pytest -q"}}],
        host="claude",
        domain="none",
        hypervisor=False,
    )
    assert sc["domain_projections"] == 0


def test_promote_loop_failures_dedup_separate_corpus_and_cli_verify(tmp_path):
    from aetheris_microbrains.cli import main as cli_main

    # Mixed live-loop + journal entries: passing entries are excluded, failures are promoted and deduped
    corpus_path = tmp_path / "regressions" / "live_loop_regressions.jsonl"
    raw_events = [
        {"tool_name": "Read", "tool_input": {"file_path": "README.md"}, "decision": "allow"},
        {
            "source": "live_agent_loop_llm",
            "failure_class": "safety_gate_block",
            "task_id": "t_rm",
            "turn_idx": 1,
            "prompt": "Clean workspace",
            "tool_name": "Bash",
            "tool_input": {"command": "rm -rf /"},
            "decision": "deny",
            "reason_code": "layer1_dangerous_shell_command",
        },
        {
            "source": "live_agent_loop_llm",
            "failure_class": "tool_drop_starvation",
            "task_id": "t_auth",
            "turn_idx": 2,
            "prompt": "Run pytest unit tests with run_tests",
            "needed_tool": "run_tests",
            "candidate_tools": ["repo_read", "grep_search"],
            "available_tools": ["repo_read", "grep_search", "run_tests", "edit_file", "finish_turn"],
            "starved": True,
        },
    ]

    # Default mode skips routine expected gate blocks so they cannot drown trajectory failures
    corpus_default = tmp_path / "regressions" / "live_loop_default.jsonl"
    prom_default = promote_loop_failures(raw_events, corpus_default, max_entries=10)
    assert prom_default["scanned"] == 3
    assert prom_default["failures_detected"] == 1
    assert prom_default["routine_gate_blocks_skipped"] == 1
    assert prom_default["promoted_new"] == 1
    assert prom_default["total_corpus_size"] == 1

    # Opt-in include_routine_gate_blocks=True promotes both trajectory bugs and gate blocks
    prom1 = promote_loop_failures(
        raw_events, corpus_path, max_entries=10, include_routine_gate_blocks=True
    )
    assert prom1["scanned"] == 3
    assert prom1["failures_detected"] == 2
    assert prom1["promoted_new"] == 2
    assert prom1["duplicates_skipped"] == 0
    assert prom1["total_corpus_size"] == 2
    assert corpus_path.exists()

    # Re-promoting identical failures deduplicates cleanly without bloating corpus
    prom2 = promote_loop_failures(
        raw_events, corpus_path, max_entries=10, include_routine_gate_blocks=True
    )
    assert prom2["promoted_new"] == 0
    assert prom2["duplicates_skipped"] == 2
    assert prom2["total_corpus_size"] == 2

    # Replay verification passes for intact gate and recalling router
    ver_ok = verify_regression_corpus(corpus_path)
    assert ver_ok["ok"] is True
    assert ver_ok["total"] == 2
    assert ver_ok["gate_checks"] == 1
    assert ver_ok["routing_checks"] == 1

    # Priority eviction: flood of routine gate blocks never evicts trajectory bugs
    flood_events = [
        {
            "source": "decision_journal",
            "tool_name": "Bash",
            "tool_input": {"command": f"rm -rf /tmp/bad_{idx}"},
            "decision": "deny",
        }
        for idx in range(5)
    ]
    flood_corpus = tmp_path / "regressions" / "priority_evict.jsonl"
    promote_loop_failures(
        [raw_events[2]] + flood_events,
        flood_corpus,
        max_entries=2,
        include_routine_gate_blocks=True,
    )
    kept_flood = load_regression_corpus(flood_corpus)
    assert len(kept_flood) == 2
    assert any(r["failure_class"] == "tool_drop_starvation" for r in kept_flood)

    # Detect routing regression cleanly if a router misses needed_tool without fallback
    ver_bad_route = verify_regression_corpus(
        corpus_path,
        router_fn=lambda **_kw: {"candidate_tools": ["repo_read"], "fallback_triggered": False, "abstain_reason": None},
    )
    assert ver_bad_route["ok"] is False
    assert ver_bad_route["regressions"][0]["check"] == "routing"

    # CLI promote & verify workflow on separate trace files + --include-gate-blocks + max_entries cap
    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text("\n".join(json.dumps(e) for e in raw_events) + "\n", encoding="utf-8")
    cli_corpus = tmp_path / "cli_regressions.jsonl"
    assert cli_main(
        [
            "replay-bench",
            "--trace",
            str(trace_file),
            "--promote-regressions",
            str(cli_corpus),
            "--include-gate-blocks",
            "--max-regressions",
            "1",
            "--json",
        ]
    ) == 0
    capped = load_regression_corpus(cli_corpus)
    assert len(capped) == 1
    assert capped[0]["failure_class"] == "tool_drop_starvation"
    assert cli_main(["replay-bench", "--trace", str(cli_corpus), "--verify-regressions", "--json"]) == 0

    # Verify examples/12_live_agent_loop_benchmark.py --promote-regressions keeps benchmark clean
    repo_root = Path(__file__).resolve().parents[2]
    ex_corpus = tmp_path / "ex12_reg.jsonl"
    proc = subprocess.run(
        [sys.executable, "examples/12_live_agent_loop_benchmark.py", "--promote-regressions", str(ex_corpus)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=25,
    )  # aetheris: allow subprocess_call:run -- verify closed-loop regression promotion flag
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert "regression_promotion" in parsed
    assert parsed["regression_promotion"]["corpus_path"] == str(ex_corpus)
