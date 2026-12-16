import json
import time
from pathlib import Path

import pytest

from aetheris_microbrains import audit, cli, experience, model_registry, sdk, text_lab
from aetheris_microbrains.tools import microbrain


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))


@pytest.mark.parametrize("domain", text_lab.DOMAINS)
def test_smoke(domain, tmp_path):
    result = text_lab.experiment(domain)
    assert result["smoke"] and not result["promotion_allowed"]
    assert result["fitted"]["accuracy"] > result["fitted"]["baseline"]
    assert result["text"]["samples"] == 12
    assert result["text"]["accuracy"] > result["text"]["baseline"]
    assert result["text"]["calibration_error"] is None
    assert text_lab.lookup(result["id"]) == result
    assert text_lab.compare(result["id"], result["id"])["text"]["accuracy"] == 0
    with pytest.raises(ValueError, match="changed"):
        text_lab.experiment(domain, expected={"wrong": True})
    fitted = text_lab.FeatureTransformer(domain, text_lab.load_data(domain))
    assert fitted.predict("I like parallel lines")[0] is None
    model = text_lab.TextBrain(domain, text_lab.load_data(domain))
    assert model.predict("zzqxv 988898")[0] is None
    assert model.predict("")[0] is None
    assert model.predict("What is the weather today")[0] is None
    assert model.explain("unknown")["calibrated"] is False
    assert b"read the contents" not in (tmp_path / "performance.sqlite").read_bytes()


def test_split_overlap(tmp_path):
    data = text_lab.load_data("tool_routing")
    data["test"][0]["text"] = data["train"][0]["text"].upper() + "!"
    path = tmp_path / "data.json"
    path.write_text(json.dumps({"tool_routing": data}))
    with pytest.raises(ValueError, match="repeated"):
        text_lab.load_data("tool_routing", path)


def test_features():
    assert "файл" in text_lab._STOP
    assert "action:modify" in text_lab.specialist_features("tool_routing", "Обнови модуль")
    assert not text_lab.specialist_features("tool_routing", "не изменяй файл")
    assert "diagnostic:expiry" in text_lab.specialist_features("error_classification", "таймаут")
    feats = text_lab.features("FileNotFoundError: setup.py")
    assert "g:file_not_found" in feats and "s:file" in feats
    assert "s:sequence" in text_lab.features("Сначала тесты, затем отчёт")


def test_russian_aliases(monkeypatch):
    from aetheris_microbrains.core.analytical_micro_transformer import AnalyticalMicroTransformer

    def inspect(self, tokens):
        assert tokens[0] == "intent_search"
        return {"abstained": True}

    monkeypatch.setattr(AnalyticalMicroTransformer, "infer_conformal", inspect)
    model = text_lab.transformer("tool_routing", enhanced=True)
    for query in ("найди в сети", "поищи в интернете"):
        assert model.predict(query)[0] is None


def test_challenge(tmp_path, capsys):
    path = tmp_path / "challenge.jsonl"
    rows = [
        {"text": "прочитай файл client.py", "label": "tool_repo_read"},
        {"text": "найди определение в проекте", "label": None},
        {"text": "show git history", "label": None},
    ]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    assert cli.main(["lab", "challenge", "tool_routing", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    for mode in ("fitted", "text"):
        result = report["models"][mode]
        assert result["accuracy"] == 1
        assert result["false_answer_rate"] == 0
        assert result["rejected"] == 2
    assert "client.py" not in json.dumps(report)
    assert not (tmp_path / "performance.sqlite").exists()
    with pytest.raises(ValueError, match="repeated"):
        text_lab.challenge("tool_routing", rows + [rows[0]])
    with pytest.raises(ValueError, match="Unknown label"):
        text_lab.challenge("tool_routing", [dict(rows[0], label="typo")])
    with pytest.raises(ValueError, match="Expected text and label"):
        text_lab.challenge("tool_routing", [{"text": "no label"}])


def test_challenge_empty_category():
    report = text_lab.challenge("task_decomposer", [{"text": "weather forecast", "label": None}])
    assert all(r["accuracy"] is None for r in report["models"].values())


def test_outcome_scope_and_retention(tmp_path, monkeypatch):
    now = time.time()
    for _ in range(3):
        experience.record(
            "demo",
            "v1",
            "abstained",
            workspace=tmp_path,
            session="private",
            estimated_tokens=12,
            measured_tokens=2,
        )
    assert experience.economics()["observations"] == 0
    totals = experience.economics(tmp_path)
    assert totals["estimated_tokens_saved"] == 36
    assert totals["reported_measured_tokens_saved"] == 6
    assert experience.retirement_reviews(tmp_path, minimum=3)[0]["model"] == "demo"
    assert (
        b"private" not in next((tmp_path / "workspaces").glob("*/performance.sqlite")).read_bytes()
    )
    with pytest.raises(ValueError):
        experience.record("demo", "v1", "wrong", latency_ms=float("nan"))
    assert experience.workflow("edit", "test", tmp_path)[0]["count"] == 1
    assert not experience.workflow("edit")
    monkeypatch.setattr(time, "time", lambda: now + 40 * 86400)
    assert experience.prune(tmp_path, "30d")["removed"] == 3


def test_council_shadow():
    first = sdk.Adapter("first", "v1", lambda _: ("a", 1.0), "letters")
    second = sdk.Adapter("second", "v1", lambda _: ("b", 1.0), "letters")
    experience.record("second", "v1", "confirmed", task="test")
    shadow = sdk.council([first, second], "?", task="test", budget=1, shadow=True)
    assert shadow["ranked"][0] == "second" and shadow["prediction"] == "a"
    assert sdk.council([first, second], "?", task="test", budget=1)["prediction"] == "b"
    second.label_space = "different"
    with pytest.raises(ValueError):
        sdk.council([first, second], "?")


def test_model_lifecycle():
    from aetheris_microbrains.core.analytical_micro_transformer import AnalyticalMicroTransformer

    name = "neuro_text_lifecycle"
    brain = AnalyticalMicroTransformer(name=name, d_model=16, n_heads=2, d_mlp=32)
    brain.compile_logic_association("ping", "pong")
    with pytest.raises(ValueError, match="read-only"):
        brain.save(model_registry.BUNDLED)
    brain.save()
    parent = brain.revision_id
    brain.save()
    assert model_registry.lineage(name)[-1]["parent_revision"] == parent
    assert microbrain._load_brain(name)
    model_registry.set_retired(name, True)
    assert microbrain._load_brain(name) is None
    model_registry.set_retired(name, False)
    assert microbrain._load_brain(name)
    brain.save(model_registry.store() / "_candidates")
    assert model_registry.candidates()[0]["revision"] == brain.revision_id
    assert not model_registry.shadow(name, [{"text": "ping", "label": "pong"}])["eligible"]
    repeated = [{"text": f"ping {i}", "label": "pong"} for i in range(100)]
    evidence = model_registry.shadow(name, repeated)
    assert evidence["distinct_candidate_inputs"] == 1
    assert not evidence["eligible"]
    with pytest.raises(ValueError, match="Stale"):
        model_registry.promote(name, "stale", [])


def test_rotated_filter(tmp_path, capsys):
    path = tmp_path / "decisions"
    entry = dict(host="codex", brain="x", timestamp=time.time(), session_id="s", revision="r1")
    Path(str(path) + ".1").write_text(json.dumps(entry))
    path.write_text(json.dumps(dict(entry, host="other")))
    assert list(
        audit.query_journal(path, host="codex", brain="x", session="s", since="24h", rotated=True)
    ) == [entry]
    assert audit.main(["--journal-path", str(path), "--host", "codex", "--rotated", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [entry]


def test_hosts_and_cli(capsys):
    assert cli.main(["hosts", "matrix"]) == 0
    assert {x["name"] for x in json.loads(capsys.readouterr().out)} == set(cli.SUPPORTED_HOSTS) - {
        "auto"
    }
    assert cli.main(["outcomes", "record", "demo", "r1", "confirmed"]) == 0
    capsys.readouterr()
    assert cli.main(["economics"]) == 0
    assert json.loads(capsys.readouterr().out)["confirmed"] == 1


def test_field_feedback_atomic(tmp_path):
    now = time.time() - 15
    a = dict(timestamp=now, text="please show the code of cli.py", label="tool_repo_read")
    b = dict(timestamp=now + 1, text="please edit example.py", label="tool_repo_write")
    report = text_lab.field_check("tool_routing", [a, b], tmp_path)
    assert len(report["chronological_windows"]) == 2
    assert experience.economics(tmp_path)["observations"] == 2
    with pytest.raises(ValueError, match="already recorded"):
        text_lab.field_check("tool_routing", [dict(a, text="a different text"), b], tmp_path)
    assert experience.economics(tmp_path)["observations"] == 2
    assert len(sdk.runs(tmp_path)) == 2
    with pytest.raises(ValueError, match="chronological"):
        text_lab.field_check("tool_routing", [b, a], tmp_path)


@pytest.mark.parametrize("host", ["codex", "claude", "hermes"])
def test_self_test_never_installs(tmp_path, host):
    assert cli.main(["hosts", "--workspace", str(tmp_path), "self-test", host]) == 0
    assert not list(tmp_path.rglob("hooks.json"))
    assert not list(tmp_path.rglob("settings.local.json"))


def test_managed_install(tmp_path):
    from aetheris_microbrains.hosts.installers import MANAGED, managed_host

    for host in sorted(MANAGED):
        result = managed_host("install", host, tmp_path)
        path = tmp_path / result["installed"]
        initial = path.read_bytes()
        path.write_bytes(initial + b"changed")
        with pytest.raises(ValueError, match="changed"):
            managed_host("uninstall", host, tmp_path)
        path.write_bytes(initial)
        managed_host("uninstall", host, tmp_path)
        assert not path.exists()
        path.write_bytes(b"existing")
        with pytest.raises(FileExistsError):
            managed_host("install", host, tmp_path)
        assert path.read_bytes() == b"existing"


def test_offset_index_invalidation(tmp_path):
    path = tmp_path / "events.jsonl"
    event = {
        "host": "codex",
        "session_id": "private-key",
        "model": "demo",
        "timestamp": time.time(),
    }
    path.write_text(json.dumps(event) + "\n")
    filters = dict(host="codex", session="private-key", brain="demo", since="1h")
    assert list(audit.query_journal(path, indexed=True, **filters)) == [event]
    path.write_text(json.dumps(event) + "\n" + json.dumps(event))
    assert list(audit.query_journal(path, indexed=True, **filters)) == [event, event]
    assert b"private-key" not in next((tmp_path / "journal-index").glob("*.sqlite")).read_bytes()


def test_remote_mcp_excludes_local_tools():
    pytest.importorskip("mcp")
    from aetheris_microbrains.mcp_server import build_mcp_server

    remote = build_mcp_server(profile="manus")
    local = build_mcp_server()
    protected = {"microbrain_council", "microbrain_consult", "microbrain_evaluation_summary"}
    assert protected.isdisjoint(remote._tool_manager._tools)
    assert protected <= set(local._tool_manager._tools)
    assert "microbrain_record_outcome" not in local._tool_manager._tools
    assert (
        "microbrain_record_outcome"
        in build_mcp_server(enable_local_tools=True)._tool_manager._tools
    )


def test_bundled_identity_and_dynamic_store(monkeypatch, tmp_path):
    from aetheris_microbrains.core.analytical_micro_transformer import (
        AnalyticalMicroTransformer as Model,
    )
    import hashlib

    for name in text_lab.DOMAINS.values():
        assert name in model_registry.bundled_names()
        expected = hashlib.sha256(
            (model_registry.BUNDLED / (name + "_weights.npz")).read_bytes()
        ).hexdigest()
        assert (
            Model.load(name, model_registry.BUNDLED, strict_directory=True).weights_sha256
            == expected
        )
    from aetheris_microbrains.core.continual_learning_pipeline import ContinualLearningPipeline

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "second"))
    assert ContinualLearningPipeline().store_dir == model_registry.store()


def test_aet84_specialist_revision_attribution_is_immutable(monkeypatch):
    spec = sdk.Specialist("neuro_tool_routing_v2")
    init_rev = spec.revision
    assert init_rev

    revisions = iter(["rev_runtime_2", "rev_runtime_2", "rev_runtime_3"])

    def _fake_consult(text="", domain=""):
        return {
            "success": True,
            "abstained": False,
            "revision": next(revisions),
            "expert_prediction": {"predicted_token": "tool_repo_read", "confidence": 0.9},
        }

    monkeypatch.setattr(microbrain, "microbrain_consult", _fake_consult)
    explained = spec.explain("show file")
    assert explained["revision"] == "rev_runtime_2"
    assert explained["configured_revision"] == init_rev
    assert spec.revision == init_rev

    with pytest.raises(ValueError, match="Model changed during evaluation"):
        sdk._measure(
            spec,
            [
                {"text": "first", "label": "tool_repo_read"},
                {"text": "second", "label": "tool_repo_read"},
            ],
        )
    assert spec.revision == init_rev


def test_aet85_experiment_rejects_revision_mismatch_against_identity(monkeypatch, tmp_path):
    orig_measure = sdk._measure

    def _tampered_measure(brain, examples):
        report = orig_measure(brain, examples)
        if report["model"] == text_lab.DOMAINS["tool_routing"]:
            report["revision"] = "tampered_revision_xyz"
        return report

    monkeypatch.setattr(sdk, "_measure", _tampered_measure)
    with pytest.raises(ValueError, match="do not match experiment identity"):
        text_lab.experiment("tool_routing", workspace=tmp_path)
    assert sdk.runs(tmp_path) == []


def test_aet86_experiment_records_runs_and_experiment_atomically(monkeypatch, tmp_path):
    from contextlib import contextmanager

    orig_database = text_lab.database

    class _FailingExpConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, params=()):
            if "INSERT INTO experiments" in sql:
                raise RuntimeError("injected_experiments_failure")
            return self._inner.execute(sql, params)

        def executemany(self, sql, seq):
            return self._inner.executemany(sql, seq)

    @contextmanager
    def _wrapped_database(workspace):
        with orig_database(workspace) as db:
            yield _FailingExpConn(db)

    monkeypatch.setattr(text_lab, "database", _wrapped_database)
    with pytest.raises(RuntimeError, match="injected_experiments_failure"):
        text_lab.experiment("tool_routing", workspace=tmp_path)
    assert sdk.runs(tmp_path) == []


def test_aet87_field_check_validates_mode_and_labels(tmp_path):
    now = time.time() - 10
    valid_row = {"timestamp": now, "text": "please show client.py", "label": "tool_repo_read"}
    with pytest.raises(ValueError, match="Unsupported mode"):
        text_lab.field_check("tool_routing", [valid_row], tmp_path, mode="bogus")

    bad_label_row = {
        "timestamp": now,
        "text": "please show server.py",
        "label": "invented_class",
    }
    with pytest.raises(ValueError, match="Unknown label"):
        text_lab.field_check("tool_routing", [bad_label_row], tmp_path)


def test_aet88_adapter_score_type_controls_calibration_error(tmp_path):
    rows = [{"text": "x", "label": "a"}, {"text": "y", "label": "b"}]
    sim = sdk.Adapter("sim", "r1", lambda _: ("a", 0.7), "letters", score_type="cosine_similarity")
    prob = sdk.Adapter("prob", "r1", lambda _: ("a", 0.7), "letters", score_type="probability")

    sim_exp = sim.explain("x")
    assert sim_exp["score_type"] == "cosine_similarity"
    assert sim_exp["calibrated"] is False

    sim_eval = sdk.evaluate(sim, rows, workspace=tmp_path)
    assert sim_eval["score_type"] == "cosine_similarity"
    assert sim_eval["calibrated"] is False
    assert sim_eval["calibration_error"] is None

    prob_eval = sdk.evaluate(prob, rows, workspace=tmp_path)
    assert prob_eval["score_type"] == "probability"
    assert prob_eval["calibrated"] is True
    assert isinstance(prob_eval["calibration_error"], float)
