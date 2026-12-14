"""Regression tests for AET-41 through AET-47."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest


def _load_lint_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "dead_modules_lint.py"
    spec = importlib.util.spec_from_file_location("dead_modules_lint", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dead_modules_lint"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_aet41_ebpf_c_header_escaping_and_optional_compiler_syntax(tmp_path):
    from aetheris_microbrains.core.ebpf_policy_compiler import (
        BpfPolicy,
        BpfPolicyError,
        BpfRule,
        compile_capability_policy,
        escape_c_string,
    )

    assert escape_c_string(r'/opt/"quoted"\path??=1') == r'/opt/\"quoted\"\\path\?\?=1'
    escaped_unicode = escape_c_string("/opt/тестa0")
    assert "\\x" not in escaped_unicode
    assert escaped_unicode.endswith("a0")
    assert "\\321" in escaped_unicode or "\\320" in escaped_unicode

    for bad in ("/opt/evil\nline", "/opt/evil\rline", "/opt/evil\x00nul"):
        with pytest.raises(BpfPolicyError):
            escape_c_string(bad)
        pol_bad = BpfPolicy((BpfRule("file", bad, "allow"),))
        verdict = pol_bad.verify()
        assert verdict["ok"] is False
        assert any("invalid_control_char" in p for p in verdict["problems"])
        with pytest.raises(BpfPolicyError):
            pol_bad.to_c_header()

    pol = compile_capability_policy({
        "file_allow": [r'/workspace/"special"\dir??!'],
        "process_deny": ["/usr/bin/curl"],
    })
    header = pol.to_c_header()
    assert r'    "/workspace/\"special\"\\dir\?\?!",' in header

    compiler = shutil.which("gcc") or shutil.which("clang")
    if compiler:
        c_file = tmp_path / "policy_check.c"
        c_file.write_text(header + "\nint main(void) { return AETHERIS_FILE_ALLOW_COUNT; }\n", encoding="utf-8")
        proc = subprocess.run([compiler, "-fsyntax-only", "-Wall", "-Werror", str(c_file)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def test_aet44_production_readiness_requires_persistent_replay_guard(tmp_path):
    from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway
    from aetheris_microbrains.core.universal_runtime import ReplayWindowGuard

    for prof in ("production", "safety_critical"):
        gw_mem = DomainEnvelopeGateway(domain_mode="auto", profile=prof, saga_verifier=lambda s, d: True)
        rep = gw_mem.validate_readiness()
        assert rep["ready"] is False
        assert "in_memory_replay_guard_without_persistence" in rep["errors"]
        with pytest.raises(ValueError, match="readiness"):
            DomainEnvelopeGateway(
                domain_mode="auto",
                profile=prof,
                saga_verifier=lambda s, d: True,
                enforce_startup_readiness=True,
            )

        gw_opt_out = DomainEnvelopeGateway(
            domain_mode="auto",
            profile=prof,
            saga_verifier=lambda s, d: True,
            allow_in_memory_replay=True,
            enforce_startup_readiness=True,
        )
        rep_opt = gw_opt_out.validate_readiness()
        assert rep_opt["ready"] is True
        assert "in_memory_replay_guard_without_persistence" in rep_opt["warnings"]

        gw_persist = DomainEnvelopeGateway(
            domain_mode="auto",
            profile=prof,
            saga_verifier=lambda s, d: True,
            replay_guard=ReplayWindowGuard(path=tmp_path / f"{prof}_replay.json"),
            enforce_startup_readiness=True,
        )
        assert gw_persist.validate_readiness()["ready"] is True


def test_aet45_durable_decision_id_dedup_across_restart(tmp_path):
    from aetheris_microbrains.core.universal_runtime import (
        DomainExtensionSpec,
        FieldBound,
        UniversalDomainEngine,
    )

    spec = DomainExtensionSpec(
        domain="aet45_ob",
        tool_prefixes=("ob45_",),
        bounds=(FieldBound("v", 0.0, 10.0, 1.0),),
    )
    outbox_path = tmp_path / "outbox.json"
    eng1 = UniversalDomainEngine(spec, audit_outbox_path=outbox_path, strict_audit_durability=False)

    orig_record = eng1.recorder.record

    def _boom_rec(*_a, **_kw):
        raise OSError("sink_down")

    now_s = time.time()
    prep = eng1.prepare("ob45_go", {"v": 2.0, "observed_at_s": now_s}, now_s=now_s)
    eng1.recorder.record = _boom_rec
    prep.commit()
    assert len(eng1.audit_outbox) == 1

    # Recorder succeeds on retry, but _save_audit_outbox crashes before clearing outbox file.
    eng1.recorder.record = orig_record
    recorded_ids = []

    def _capture_rec(*a, **kw):
        recorded_ids.append(kw.get("decision_id") or (a[1].get("decision_id") if len(a) > 1 and isinstance(a[1], dict) else None))
        return orig_record(*a, **kw)

    eng1.recorder.record = _capture_rec
    eng1._save_audit_outbox = lambda entries=None: (_ for _ in ()).throw(OSError("disk_crash_before_trim"))
    eng1.flush_audit_outbox()
    assert len(recorded_ids) == 1
    assert outbox_path.with_name("outbox.json.acked.json").is_file()

    # Simulated process restart: fresh engine instance loads both stale outbox and durable ack journal.
    eng2 = UniversalDomainEngine(spec, audit_outbox_path=outbox_path, strict_audit_durability=False)
    restarted_calls = []
    eng2.recorder.record = lambda *a, **kw: restarted_calls.append(a) or orig_record(*a, **kw)
    eng2.flush_audit_outbox()
    assert restarted_calls == []
    assert eng2.audit_outbox == []


def test_aet46_export_ebpf_structured_input_errors(tmp_path, capsys):
    from aetheris_microbrains.cli import main as cli_main

    # Missing file
    rc = cli_main(["export-ebpf", "--scope-file", str(tmp_path / "missing.json")])
    assert rc == 1
    assert "ERROR:" in capsys.readouterr().err

    # Corrupt JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    rc = cli_main(["export-ebpf", "--scope-file", str(bad_json)])
    assert rc == 1
    assert "ERROR:" in capsys.readouterr().err

    # Non-list scalar value inside JSON object
    bad_schema = tmp_path / "scalar.json"
    bad_schema.write_text(json.dumps({"file_allow": 123}), encoding="utf-8")
    rc = cli_main(["export-ebpf", "--scope-file", str(bad_schema)])
    assert rc == 1
    assert "ERROR:" in capsys.readouterr().err


def test_aet42_aet43_root_origins_and_dynamic_manifest(tmp_path):
    lint = _load_lint_module()
    pkg = tmp_path / "aetheris_microbrains"
    (pkg / "tests").mkdir(parents=True)
    (tmp_path / "scripts").mkdir(parents=True)

    (tmp_path / "pyproject.toml").write_text(
        '[project.scripts]\naetheris = "aetheris_microbrains.cli:main"\n',
        encoding="utf-8",
    )
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "cli.py").write_text("VALUE = 1\n", encoding="utf-8")
    (pkg / "plugin_impl.py").write_text("PLUGIN = True\n", encoding="utf-8")
    (pkg / "helper_cli.py").write_text(
        "if __name__ == '__main__':\n    print('ok')\n", encoding="utf-8"
    )
    (tmp_path / "scripts" / "maint.py").write_text(
        "from aetheris_microbrains import maint_target\n", encoding="utf-8"
    )
    (pkg / "maint_target.py").write_text("M = 1\n", encoding="utf-8")

    manifest = tmp_path / "dynamic.json"
    manifest.write_text(
        json.dumps({"aetheris_microbrains.cli": ["aetheris_microbrains.plugin_impl"]}),
        encoding="utf-8",
    )

    rep = lint.scan(pkg, include_experimental=True, dynamic_manifest=manifest)
    assert "aetheris_microbrains.cli" in rep["root_origins"]["installed_entrypoint"]
    assert "aetheris_microbrains.helper_cli" in rep["root_origins"]["main_guard"]
    assert "scripts.maint" in rep["root_origins"]["maintenance_script"]
    assert "origin:installed_entrypoint" in rep["live"]["aetheris_microbrains.plugin_impl"]
    assert "origin:maintenance_script" in rep["live"]["aetheris_microbrains.maint_target"]


def test_aet47_project_scanner_reports_uncovered_executables_and_strict_policy(tmp_path):
    from aetheris_microbrains.core.project_scanner import format_scan_report, scan_project

    (tmp_path / "app.dart").write_text("void main() {}\n", encoding="utf-8")
    (tmp_path / "deploy.bat").write_text("@echo off\n", encoding="utf-8")
    (tmp_path / "huge.py").write_text("x = 1\n" * 60_000, encoding="utf-8")  # > 256 KiB

    rep_warn = scan_project(tmp_path, criticality="medium", uncovered_policy="warn")
    assert rep_warn["recommended_profile"] == "dev"
    assert rep_warn["uncovered_executable_count"] >= 2
    reasons = {item["path"]: item["reason"] for item in rep_warn["uncovered_executable_sample"]}
    assert reasons.get("deploy.bat") == "unsupported_ext"
    assert reasons.get("huge.py") == "oversized"
    assert "Uncovered executables/scripts" in format_scan_report(rep_warn)

    rep_strict = scan_project(tmp_path, criticality="medium", uncovered_policy="strict")
    assert rep_strict["recommended_profile"] == "strict"
    assert rep_strict["recommendation_confidence"] == "partial_uncovered_executables"
