import json
import pytest

from aetheris_microbrains import audit, cli, sdk, model_registry
from aetheris_microbrains.tools import microbrain


def test_tail(tmp_path):
    p = tmp_path / "events"
    p.write_bytes(b'{"a":1}\r\n\n' + json.dumps({"a": "x"*90000}).encode() + b'\n{"a":3}')
    assert [r["a"] for r in audit.get_journal_entries(p, 2)] == ["x"*90000, 3]
    assert len(audit.get_journal_entries(p, None)) == 3


def test_model_lifecycle(tmp_path, monkeypatch):
    from aetheris_microbrains.core import analytical_micro_transformer as amt
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    name = "neuro_check_lifecycle"
    brain = amt.AnalyticalMicroTransformer(name=name, d_model=16, n_heads=2, d_mlp=32)
    brain.compile_logic_association("ping", "pong")
    brain.save()
    first = brain.revision_id
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "other"))
    assert amt.AnalyticalMicroTransformer.load(name) is None
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    assert amt.AnalyticalMicroTransformer.load(name).revision_id == first
    brain.compile_logic_association("a", "b")
    brain.save()
    assert len(model_registry.history(name)) == 2
    assert microbrain._load_brain(name).revision_id == brain.revision_id
    model_registry.activate(name, first)
    assert microbrain._load_brain(name).revision_id == first
    model_registry.transfer(name, model_registry.store(), tmp_path / "copy")
    assert amt.AnalyticalMicroTransformer.load(name, tmp_path / "copy", strict_directory=True)
    with pytest.raises(ValueError):
        model_registry.activate(name, "../bad")


class Echo:
    name = "echo"
    revision = "v1"

    def predict(self, context):
        return context, 1.


class Silent(Echo):
    name = "silent"

    def predict(self, context):
        return None, 0.


def test_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    rows = [{"text": str(i), "label": str(i)} for i in range(10)]
    report = sdk.compare(Silent(), Echo(), rows, tmp_path)
    assert report["eligible"]
    assert report["champion"]["abstention"] == 1
    assert sdk.runs(tmp_path / "other") == []
    assert len(sdk.runs(tmp_path)) == 2
    result = sdk.council([Echo(), Silent()], "ok", workspace=tmp_path)
    assert result["consulted"] == ["echo"]
    assert result["prediction"] == "ok"
    assert sdk.council([Silent(), Echo()], "ok", budget=1)["prediction"] is None


def test_failed_comparison_preserves_history(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))

    class Broken(Echo):
        def predict(self, context):
            return context, float("nan")

    rows = [{"text": "a", "label": "a"}]
    sdk.evaluate(Silent(), rows)
    before = sdk.runs()
    with pytest.raises(ValueError, match="Invalid confidence"):
        sdk.compare(Echo(), Broken(), iter(rows))
    assert sdk.runs() == before


def test_invalid_example():
    with pytest.raises(ValueError, match="example 2"):
        sdk.evaluate(Echo(), [{"text": "a", "label": "a"}, {}])


def test_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    assert cli.main(["capabilities"]) == 0
    assert "codex" in json.loads(capsys.readouterr().out)["hosts"]
    target = tmp_path / "studio.html"
    assert cli.main(["studio", "--output", str(target)]) == 0
    assert "Evaluation history" in target.read_text("utf-8")
    target.write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        cli.main(["studio", "--output", str(target)])
    assert error.value.code == 2
    assert "--overwrite" in capsys.readouterr().err
    assert target.read_text("utf-8") == "keep"
    assert cli.main(["studio", "--output", str(target), "--overwrite"]) == 0
    assert "Evaluation history" in target.read_text("utf-8")


@pytest.mark.parametrize("action", ["inspect", "export"])
def test_unknown_model(action, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    args = ["models", action, "missing_model"]
    with pytest.raises(SystemExit) as error:
        cli.main(args + ([str(tmp_path)] if action == "export" else []))
    assert error.value.code == 2
    assert "Unknown model: missing_model" in capsys.readouterr().err
