"""Regression tests for AET-64 through AET-69."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest


def test_aet64_policy_config_centralized_validation_in_python_api_and_from_dict():
    from aetheris_microbrains.core.layered_decision_engine import PolicyConfig

    for bad_kwargs in (
        {"profile": "invalid"},
        {"strict_ast_allowlist": "yes"},
        {"require_approval_for_external": 1},
        {"max_cmd_bytes": 0},
        {"max_payload_bytes": True},
        {"escalation_timeout_sec": -5},
        {"default_on_escalation_timeout": "allow"},
        {"allowed_web_domains": "example.com"},
        {"allowed_web_domains": [123]},
        {"custom_rules": ["not_a_dict"]},
    ):
        with pytest.raises(ValueError):
            PolicyConfig(**bad_kwargs)
        with pytest.raises(ValueError):
            PolicyConfig.from_dict(bad_kwargs)

    # Collections in direct API are normalized to tuples cleanly.
    cfg = PolicyConfig(allowed_web_domains=["docs.python.org"])
    assert cfg.allowed_web_domains == ("docs.python.org",)


def test_aet65_scan_project_rejects_missing_or_non_directory_and_tracks_walk_errors(tmp_path):
    from aetheris_microbrains.cli import main as cli_main
    from aetheris_microbrains.core.project_scanner import scan_project

    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        scan_project(missing)

    regular = tmp_path / "file.txt"
    regular.write_text("hi", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        scan_project(regular)

    assert cli_main(["init", "--scan", "--project-dir", str(missing)]) == 1


def test_aet66_scan_project_strict_encoding_flags_malformed_bytes_without_silent_ignore(tmp_path):
    from aetheris_microbrains.core.project_scanner import scan_project

    (tmp_path / "good_utf8.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "good_utf16.py").write_bytes("y = 2\n".encode("utf-16"))
    (tmp_path / "bad_bytes.py").write_bytes(b"print('hi')\n\xff\xfe\xfd\n")

    rep = scan_project(tmp_path, criticality="low")
    assert rep["scanned_code_files"] == 2
    assert rep["skipped_encoding_files"] == 1
    reasons = {item["path"]: item["reason"] for item in rep["uncovered_executable_sample"]}
    assert reasons.get("bad_bytes.py") == "unsupported_encoding"


def test_aet67_scan_project_quotes_paths_with_spaces_and_exposes_argv(tmp_path):
    import shlex
    from aetheris_microbrains.core.project_scanner import format_cli_cmd, scan_project

    spaced = tmp_path / "my agent project"
    spaced.mkdir()
    (spaced / "main.py").write_text("x = 1\n", encoding="utf-8")

    rep = scan_project(spaced, criticality="low")
    assert isinstance(rep["recommended_install_argv"], list)
    idx = rep["recommended_install_argv"].index("--project-dir")
    assert rep["recommended_install_argv"][idx + 1] == str(spaced.resolve())
    assert shlex.split(rep["recommended_install_cmds"]["posix"]) == rep["recommended_install_argv"]
    assert shlex.split(rep["recommended_shadow_cmds"]["posix"]) == rep["recommended_shadow_argv"]
    assert rep["recommended_install_cmd"] == format_cli_cmd(rep["recommended_install_argv"], shell="auto")
    assert rep["recommended_shadow_cmd"] == format_cli_cmd(rep["recommended_shadow_argv"], shell="auto")
    assert "%%" in format_cli_cmd(["python", r"C:\100% safe\dir"], shell="cmd")


def test_aet68_aet69_flight_recorder_thread_safe_and_concurrent_unique_temp_exports(tmp_path):
    from aetheris_microbrains.core.flight_recorder import FlightDataRecorder, verify_flight_log

    rec = FlightDataRecorder(capacity=200)
    errors = []

    def _writer(tid: int) -> None:
        try:
            for step in range(40):
                rec.record(
                    tick=tid * 100 + step,
                    timestamp_ns=(tid * 100 + step) * 1000,
                    state={"tid": tid, "step": step},
                    u_nominal={"u": 1.0},
                    u_filtered={"u": 1.0},
                    min_barrier_slack=0.5,
                    aci_q_hat=0.0,
                    token_id=None,
                    status="ok",
                )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert rec.total_recorded == 160
    assert len(rec) == 160

    dump_path = tmp_path / "flight.jsonl"
    mcap_path = tmp_path / "flight.mcap"
    export_errs = []

    def _exporter(idx: int) -> None:
        try:
            for _ in range(5):
                rec.trigger_dump(dump_path, reason=f"t{idx}")
                rec.export_mcap(mcap_path)
        except Exception as exc:  # pragma: no cover
            export_errs.append(exc)

    exp_threads = [threading.Thread(target=_exporter, args=(i,)) for i in range(4)]
    for t in exp_threads:
        t.start()
    for t in exp_threads:
        t.join()
    assert not export_errs
    v_res = verify_flight_log(dump_path)
    assert v_res["verified"] is True and v_res["valid"] is True
    assert list(tmp_path.glob("*.tmp")) == []


def test_aet70_unified_custom_rules_validation():
    from aetheris_microbrains.core.layered_decision_engine import PolicyConfig

    for bad_rules in (
        [{"action": "deny"}],  # missing id
        [{"id": "r1", "action": "allow_all"}],  # invalid action
        [{"id": "r2", "action": "deny", "cmd_regex": "[unclosed"}],  # bad regex
    ):
        with pytest.raises(ValueError):
            PolicyConfig(custom_rules=bad_rules)
        with pytest.raises(ValueError):
            PolicyConfig.from_dict({"custom_rules": bad_rules})

    with pytest.warns(UserWarning):
        cfg_direct = PolicyConfig(custom_rules=[{"id": "allow_safe", "tool": "execute_shell", "cmd_regex": r"^echo ok$", "action": "allow"}])
    with pytest.warns(UserWarning):
        cfg_dict = PolicyConfig.from_dict({"custom_rules": [{"id": "allow_safe", "tool": "execute_shell", "cmd_regex": r"^echo ok$", "action": "allow"}]})
    assert cfg_direct.custom_rules == cfg_dict.custom_rules

    norm_cfg = PolicyConfig(custom_rules=[{"id": "  my_rule  ", "action": "  DENY  ", "tool": "execute_shell"}])
    assert norm_cfg.custom_rules[0]["id"] == "my_rule"
    assert norm_cfg.custom_rules[0]["action"] == "deny"


def test_aet72_flight_recorder_returns_defensive_copies(tmp_path):
    from aetheris_microbrains.core.flight_recorder import FlightDataRecorder, verify_flight_log

    rec = FlightDataRecorder(capacity=16)
    f = rec.record(
        tick=1,
        timestamp_ns=1000,
        state={"mode": "nominal"},
        u_nominal={"u": 1.0},
        u_filtered={"u": 1.0},
        min_barrier_slack=0.5,
        aci_q_hat=0.0,
        token_id=None,
        status="ok",
        idempotency_key="k1",
    )
    f["state"]["mode"] = "TAMPERED"
    f["frame_hash"] = "0" * 64

    hit = rec.record(
        tick=2,
        timestamp_ns=2000,
        state={"other": 1},
        u_nominal={},
        u_filtered={},
        min_barrier_slack=0.5,
        aci_q_hat=0.0,
        token_id=None,
        status="ok",
        idempotency_key="k1",
    )
    assert hit["state"]["mode"] == "nominal"
    hit["state"]["mode"] = "MUTATED_HIT"

    snap = rec.frames
    assert snap[0]["state"]["mode"] == "nominal"
    snap[0]["state"]["mode"] = "MUTATED_FRAMES"
    assert rec.frames[0]["state"]["mode"] == "nominal"

    dump = tmp_path / "clean.jsonl"
    rec.trigger_dump(dump)
    assert verify_flight_log(dump)["verified"] is True

    import copy as _copy

    cloned = _copy.deepcopy(rec)
    assert cloned._lock is not rec._lock
    assert cloned.total_recorded == rec.total_recorded == 1
    assert cloned.frames[0]["state"]["mode"] == "nominal"


def test_aet73_per_shell_cli_formatting(tmp_path):
    from aetheris_microbrains.core.project_scanner import format_cli_cmd, scan_project

    spaced = tmp_path / "dir with $quote's"
    spaced.mkdir()
    (spaced / "app.py").write_text("x = 1\n", encoding="utf-8")

    rep = scan_project(spaced, criticality="low")
    cmds = rep["recommended_install_cmds"]
    assert set(cmds.keys()) == {"posix", "powershell", "cmd"}
    assert "'" in cmds["posix"]
    assert "''" in cmds["powershell"]
    assert f'"{spaced.resolve()}"' in cmds["cmd"]
    with pytest.raises(ValueError):
        format_cli_cmd(["python"], shell="unknown_shell")
