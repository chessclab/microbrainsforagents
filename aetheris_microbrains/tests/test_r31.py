import hashlib
import json
from argparse import ArgumentParser

import pytest

from aetheris_microbrains import (
    experience,
    fleet_cli,
    r30,
    r30_shadow as shadow,
    r31,
    r31_stats as stats,
)


def reviewed(n=30):
    return [(str(i % n), "timeout", None, "timeout") for i in range(100)] + [
        (str(i % n), None, None, "ambiguous") for i in range(30)
    ]


def test_shared_scoring(monkeypatch):
    data = r30.dataset()
    cases, _ = r31.contrasts(data)
    models = [r31.fit(data[r31.DOMAIN], arch) for arch in ("centroid", "linear")]
    expected = [[r30.rank(m, row[0]) for row in cases] for m in models]
    original = r30.features
    calls = []

    def counted(text):
        calls.append(text)
        return original(text)

    monkeypatch.setattr(r30, "features", counted)
    columns = r31._score_pair(models, cases)
    assert list(columns) == expected
    r31.paired_cases(models, cases, columns)
    assert calls == [row[0] for row in cases]


def test_gate():
    assert stats.gate(reviewed(4), True)["status"] == "UNVERIFIED"
    for n in (5, 29):
        assert stats.gate(reviewed(n), True)["status"] == "PROVISIONAL"
    assert stats.gate(reviewed(), False)["failed_checks"] == ["window_closed"]
    assert stats.gate(reviewed(), True)["status"] == "VERIFIED"
    assert stats.gate([(s, p, p, t) for s, p, b, t in reviewed()], True)["failed_checks"] == [
        "paired_gain"
    ]
    rows = reviewed()
    rows[0] = ("", *rows[0][1:])
    result = stats.gate(rows, True)
    assert result["missing_session"] == 1 and "supported" in result["failed_checks"]


def test_clusters():
    rows = reviewed()
    result = stats.paired(rows)
    assert result == stats.paired(rows[::-1])
    assert result["clusters"] == 30 and result["reference_risk"]["ci95"] is None
    assert stats.paired(reviewed(5))["verdict"] == "INCONCLUSIVE"
    assert stats.paired([])["verdict"] == "INCONCLUSIVE"


def test_contrasts_and_challenge(tmp_path):
    data = r30.dataset()
    cases, guard = r31.contrasts(data)
    assert len(cases) + r30.statistics(data)["samples"] == 1000
    assert len({c[3] for c in cases}) == 22 and len({c[4] for c in cases}) == 110
    path = tmp_path / "test.jsonl"
    row = dict(
        text="Fixture solely for validating the reader",
        label="ambiguous",
        lang="en",
        family="a",
        kind="ci",
        independent=True,
        source_id="fixture",
        redacted=True,
        reuse_cleared=True,
    )

    def write():
        path.write_text(json.dumps(row))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    digest = write()
    with pytest.raises(ValueError, match="SHA-256"):
        r31.challenge(path, "wrong", guard)
    assert len(r31.challenge(path, digest, guard)) == 1
    row["independent"] = False
    with pytest.raises(ValueError, match="provenance"):
        r31.challenge(path, write(), guard)
    row.update(text=cases[0][0], independent=True)
    with pytest.raises(ValueError, match="repeated"):
        r31.challenge(path, write(), guard)


def test_logistic_never_increases_coverage():
    report = r31.logistic("centroid")
    assert report["rejection"]["coverage"] <= report["baseline"]["coverage"]
    assert 0 <= report["brier"] <= 1 and not report["promotion_allowed"]


def test_trial_and_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    parser = ArgumentParser()
    fleet_cli.register(parser.add_subparsers(dest="command"))

    def cli(*args):
        return fleet_cli.run(parser.parse_args(args))

    status = shadow.start(tmp_path)
    assert shadow.start(tmp_path)["trial"] == status["trial"]
    text = "SyntaxError: invalid syntax"
    expected = cli("lab", "diagnose", text)
    shadow.observe(dict(cwd=str(tmp_path), stderr=text, session_id="hidden"), failure=True)
    with experience.database(tmp_path) as db:
        event, pred, reason, rev = db.execute(
            "SELECT event,prediction,reason,revision FROM shadow_observations"
        ).fetchone()
    assert (pred, reason, rev) == (expected["prediction"], expected["reason"], expected["revision"])
    shadow.confirm(tmp_path, event, "syntax_error")
    report = cli("shadow", "report", "--workspace", str(tmp_path))["field_review"]
    assert report["reviewed"] == 1 and report["review_fraction"] == 1.0
    with experience.database(tmp_path) as db:
        db.execute("UPDATE shadow_reviews SET reviewed_at=?", (status["trial"]["end"] + 1,))
    assert shadow.field_review(tmp_path)["reviewed"] == 0
    path = shadow.marker(tmp_path)
    model = json.loads(path.read_bytes())
    model["trial"]["end"] += 1
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="window"):
        shadow.load_snapshot(path)
    model["threshold"] = 2
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="revision"):
        shadow.load_snapshot(path)


def test_rollback_rehearsal():
    result = r31.rehearse()
    assert result["stale_rejected"] and not result["production_changes"]
    assert [(r["generation"], r["bank"]) for r in result["history"]] == [
        (1, "A"),
        (2, "B"),
        (3, "A"),
    ]


def test_shadow_baseline_reference_binds_outcome_classifier(tmp_path, monkeypatch):
    import inspect

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    ref_before = shadow.baseline_reference()
    shadow.start(tmp_path)
    assert shadow.status(tmp_path)["trial"]["reference"] == ref_before

    orig_getsource = inspect.getsource

    def _modified_source(obj):
        src = orig_getsource(obj)
        if getattr(obj, "__name__", "") == "OutcomeClassifier":
            return src + "\n# modified classifier logic"
        return src

    monkeypatch.setattr(inspect, "getsource", _modified_source)
    ref_after = shadow.baseline_reference()
    assert ref_after != ref_before
    review = shadow.field_review(tmp_path)
    assert review["status"] == "UNVERIFIED"
    assert review["failed_checks"] == ["no_matching_trial"]


def test_shadow_baseline_reference_caches_getsource_until_changed(monkeypatch):
    import inspect

    orig_getsource = inspect.getsource
    calls = []

    def _counting_getsource(obj):
        calls.append(obj)
        return orig_getsource(obj)

    monkeypatch.setattr(inspect, "getsource", _counting_getsource)
    first = shadow.baseline_reference()
    second = shadow.baseline_reference()
    assert first == second
    assert len(calls) == 1

    def _updated_getsource(obj):
        calls.append(obj)
        return orig_getsource(obj) + "\n# v2"

    monkeypatch.setattr(inspect, "getsource", _updated_getsource)
    third = shadow.baseline_reference()
    assert third != first
    assert len(calls) == 2
