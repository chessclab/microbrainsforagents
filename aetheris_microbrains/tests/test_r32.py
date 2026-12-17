import json
from argparse import ArgumentParser

import pytest

from aetheris_microbrains import fleet_cli, r30, r30_shadow, r32_bench as bench


@pytest.fixture
def model():
    rows = [("timeout waiting", "timeout", "en"), ("missing file", "missing", "en")]
    model = r30.fit(rows, "centroid")
    model.update(threshold=0.1, domain="error_diagnosis")
    model["revision"] = r30.VERSION + "-" + r30.digest(model)[:20]
    return model


@pytest.mark.parametrize("kind", bench.FORMATS)
def test_round_trip_and_integrity(model, kind):
    restored = bench._decode(bench._encode(model, kind), kind)
    assert json.dumps(restored) == json.dumps(model)
    restored["threshold"] = 0.9
    with pytest.raises(ValueError, match="revision"):
        r30_shadow.validate_snapshot(restored)


def test_dense_weights_and_trailing_data(model):
    model["weights"]["timeout"] = dict.fromkeys(model["idf"], -0.0)
    blob = bench._encode(model, "indexed")
    assert json.dumps(bench._decode(blob, "indexed")) == json.dumps(model)
    with pytest.raises(ValueError, match="trailing"):
        bench._decode(blob + b"x", "indexed")


def test_offline_profile(tmp_path, model, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(state))
    cases = ["timeout waiting", "missing file", "private-sentinel"]
    result = bench._profile(tmp_path, model, cases, bench.FORMATS, 1, 2, 32, 0, 2)
    assert not state.exists()
    assert result["verified_writes"] == 8
    assert "private-sentinel" not in json.dumps(result)
    for entry in result["formats"].values():
        assert entry["parity_cases"] == 3
        assert entry["cold_ms"] is None
        assert entry["warm_ms"]["validate"]["p50"] >= 0


def test_runtime_cli(monkeypatch):
    parser = ArgumentParser()
    fleet_cli.register(parser.add_subparsers(dest="command"))
    args = parser.parse_args("lab runtime --mode profile --rows 1 --json".split())
    monkeypatch.setattr(bench, "benchmark", lambda *args: args)
    assert fleet_cli.run(args) == ("profile", 3, 1, 32, 0)


@pytest.mark.parametrize("kwargs", [{"rows": 0}, {"repeats": -1}, {"cold": -1}])
def test_limits(kwargs):
    with pytest.raises(ValueError):
        bench.benchmark(**kwargs)
