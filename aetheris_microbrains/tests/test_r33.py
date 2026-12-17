import json
from argparse import ArgumentParser
from collections import Counter

import pytest

from aetheris_microbrains import (
    experience, fleet_cli, r30, r30_shadow as shadow, r32_bench, r33, r34,
)


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    status = shadow.start(tmp_path)
    return status, json.loads(shadow.marker(tmp_path).read_bytes())


def test_protocol_matrix(trial, monkeypatch, tmp_path):
    status, snapshot = trial
    for kind in r32_bench.FORMATS:
        decoded = r32_bench._decode(r32_bench._encode(snapshot, kind), kind)
        model, window = shadow.validate_snapshot(decoded)
        assert window == status["trial"] and shadow.matches_trial(window)
        assert model["revision"] == status["revision"]
    assert not shadow.matches_trial(None)
    assert not shadow.matches_trial(dict(reference=r30.digest(shadow.BASELINE)))
    for attr, value in [("BASELINE", {}), ("SHADOW_PROTOCOL_VERSION", "next")]:
        with monkeypatch.context() as patch:
            patch.setattr(shadow, attr, value)
            assert not shadow.matches_trial(window)
            assert shadow.field_review(tmp_path)["failed_checks"] == ["no_matching_trial"]
            counts = Counter()
            shadow.observe(dict(cwd=str(tmp_path), stderr="timeout"), failure=True, counts=counts)
            assert counts == {"obsolete": 1}

    def unavailable(*args):
        raise OSError("no source")

    monkeypatch.setattr(shadow.inspect, "getsource", unavailable)
    assert not shadow.matches_trial(window)
    assert shadow.matches_trial(shadow.make_trial(model["revision"], 0))


def test_funnel_and_blind_exclusion(trial, tmp_path, monkeypatch):
    counts = Counter()
    payload = dict(cwd=str(tmp_path), session_id="hidden", tool_use_id="1", stderr="timeout")
    shadow.observe(payload, counts=counts)
    assert not counts
    statements = []
    ledger = experience.sdk.ledger

    def trace(*args, **kwargs):
        db = ledger(*args, **kwargs)
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(experience.sdk, "ledger", trace)
    for i in ("1", "1", "2", "3"):
        shadow.observe(dict(payload, tool_use_id=i), failure=True, counts=counts)
    assert counts == {"inserted": 3, "duplicate": 1}
    writes = [s for s in statements if s.strip().upper().startswith(("INSERT", "UPDATE", "DELETE"))]
    assert len(writes) == 4 and all("shadow_observations" in s for s in writes)
    events = shadow.report(tmp_path, pending=True)
    shadow.confirm(tmp_path, events[0]["event"], "unreviewable")
    shadow.confirm(tmp_path, events[1]["event"], "timeout")
    with pytest.raises(ValueError):
        shadow.confirm(tmp_path, events[0]["event"], "timeout")
    card = shadow.scorecard(tmp_path)
    assert card["research_gates"]["r35"] == card["research_gates"]["r36"] == "hold_for_field_evidence"
    field = card["diagnostic_shadow"]
    f = field["funnel"]
    assert f["linked_sessions"] == f["paired_rows"] == f["unreviewable"] == 1
    assert f["recorded"] == 3 and f["duplicates"] is None
    assert f["predicted"]["total"] + f["abstained"]["total"] == 3
    assert field["reviewed"] == field["rolling_report"]["reviewed"] == 1
    assert "hidden" not in json.dumps(card)
    assert len(shadow.report(tmp_path, pending=True)) == 1


def test_minimal_disabled_and_isolated_replay(tmp_path, monkeypatch):
    state = tmp_path / "untouched"
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(state))
    report = r33.replay(2)
    assert not state.exists()
    assert report["modes"]["disabled"]["imports"] == []
    assert report["modes"]["indexed"]["recorded"] == 2
    assert report["modes"]["json"]["counts"] == {"inserted": 2, "duplicate": 1}
    assert str(tmp_path) not in json.dumps(report)


def test_strategy_short_circuit(monkeypatch):
    def forbidden(*args):
        pytest.fail("unexpected model call")

    monkeypatch.setattr(r30, "infer", forbidden)
    assert r34.decide("C", "SyntaxError: invalid syntax", {}, {}) == (
        "syntax_error", None, (), False
    )


def test_abstention_and_disagreement(monkeypatch):
    first = dict(domain="diagnosis", labels=["a", "b"], threshold=.5, revision="a")
    second = dict(first, revision="b")
    monkeypatch.setattr(r30, "rank_features", lambda m, *a, **kw: (m["revision"], .9, None))
    assert r34.decide("D", "test", first, second) == (
        None, "DISAGREEMENT", ("a", "b"), True
    )
    with pytest.raises(ValueError):
        r34.decide("D", "test", first, first)
    assert r34.decide("C", "!!!", first, second)[:3] == ("a", None, ("a",))
    result = r34.compare([("!!!", "a", "en", "one", "one")], first, second)
    assert result["D"]["risk"] is None and result["D"]["calls_per_event"] == 2
    assert result["B"]["utility_per_100"] == 100


def test_cli(monkeypatch):
    parser = ArgumentParser()
    fleet_cli.register(parser.add_subparsers(dest="command"))
    monkeypatch.setattr(r33, "replay", lambda *args: args)
    monkeypatch.setattr(r34, "benchmark", lambda: "strategies")
    assert fleet_cli.run(parser.parse_args("lab observer --rows 3".split())) == (3, 33)
    assert fleet_cli.run(parser.parse_args(["lab", "strategies"])) == "strategies"


def test_observe_rejects_cross_trial_race_and_isolates_field_review(trial, tmp_path, monkeypatch):
    first_status, _ = trial
    first_tid = first_status["trial"]["id"]
    orig_infer = r30.infer
    restarted = []

    def racing_infer(model, text):
        res = orig_infer(model, text)
        if not restarted:
            restarted.append(True)
            shadow.stop(tmp_path)
            shadow.start(tmp_path)
        return res

    monkeypatch.setattr(r30, "infer", racing_infer)
    counts = Counter()
    shadow.observe(
        dict(cwd=str(tmp_path), session_id="s1", tool_use_id="race-1", stderr="timeout"),
        failure=True,
        counts=counts,
    )
    assert counts == {"trial_changed": 1}

    second_status = shadow.status(tmp_path)
    assert second_status["trial"]["id"] != first_tid
    assert shadow.field_review(tmp_path)["observations"] == 0

    # Even if an old-trial row has a timestamp inside the new trial window, field_review excludes it
    with experience.database(tmp_path) as db:
        db.execute(
            """INSERT INTO shadow_observations
               (event,ts,session,revision,architecture,prediction,reason,baseline,latency,trial_id)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                "stale-row",
                second_status["trial"]["start"] + 1.0,
                "s1",
                second_status["revision"],
                second_status["architecture"],
                "timeout",
                "TEST",
                "timeout",
                1.0,
                first_tid,
            ),
        )
    assert shadow.field_review(tmp_path)["observations"] == 0
