import json
import pytest
from aetheris_microbrains import r30, r30_shadow as shadow, experience
from aetheris_microbrains.core.lifecycle_engine import evaluate_post_tool_failure
from aetheris_microbrains.hook import evaluate_post_tool_use_payload


def test_bilingual_split_and_leaks(tmp_path):
    data = r30.dataset()
    assert r30.statistics(data)["samples"] == 560
    for parts in data.values():
        for rows in parts.values():
            assert [r[1] for r in rows if r[2] == "ru"] == [r[1] for r in rows if r[2] == "en"]
    raw = json.loads(r30.DATA.read_bytes())
    pairs = raw["error_diagnosis"]["timeout"]
    pairs[0] = "Timeout after 123!|" + pairs[0].split("|")[1]
    pairs[-1] = "TIMEOUT after 456|" + pairs[-1].split("|")[1]
    path = tmp_path / "leak.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="repeated"):
        r30.dataset(path)
    pairs[0] = (
        "The request exceeded the specified timeout on this machine|" + pairs[0].split("|")[1]
    )
    pairs[-1] = (
        "The request exceeded the specified timeout on this machine again|"
        + pairs[-1].split("|")[1]
    )
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Near duplicate"):
        r30.dataset(path)


def test_tournament_is_blind_to_test_labels():
    data = r30.dataset()
    domain = shadow.DOMAIN
    report, model = r30.tournament(domain, data)
    assert set(report["architectures"]) == set(r30.ARCHITECTURES)
    for result in report["architectures"].values():
        assert result["test"]["samples"] == 108
        assert result["test"]["supported"] == 96
        assert set(result["languages"]) == {"en", "ru"}
        assert result["risk_coverage"][-1]["coverage"] == 0
    del data[domain]["test"]
    _, blind = r30.tournament(domain, data, with_test=False)
    assert blind["revision"] == model["revision"]
    assert r30.rank(model, "!!!")[2] == "UNKNOWN_VOCABULARY"


def test_rejection_cost():
    predictions = [
        (("timeout", 0.6, None), label, "en")
        for label in ("timeout", "unsupported", "ambiguous", "permission")
    ]
    result = r30.evaluate(predictions, 0.5)
    assert result["utility"] == -5 and result["risk"] == 0.75 and result["false_answer_rate"] == 1
    rejected = r30.evaluate(predictions, 0.7)
    assert rejected["risk"] is None and rejected["reasons"] == {"INSUFFICIENT_EVIDENCE": 4}


def test_shadow_hooks(tmp_path, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setenv("AETHERIS_STATE_DIR", str(state))
    payload = dict(
        cwd=str(tmp_path),
        tool_name="Bash",
        tool_use_id="opaque-call",
        session_id="hidden-session",
        stderr="SyntaxError: invalid syntax in private_xyz.py",
    )
    evaluate_post_tool_failure(payload, state_dir=state)
    assert not list(state.rglob("performance.sqlite"))
    assert shadow.start(tmp_path)["enabled"]
    evaluate_post_tool_failure(payload, state_dir=state)
    evaluate_post_tool_failure(payload, state_dir=state)
    nested = dict(payload, tool_use_id="second", tool_response={"exit_code": 0})
    evaluate_post_tool_use_payload(nested)
    shadow.observe(dict(payload, cwd=str(state)), failure=True)
    pending = shadow.report(tmp_path, pending=True)
    assert len(pending) == 1 and set(pending[0]) == {"event", "timestamp"}
    event = pending[0]["event"]
    with experience.database(tmp_path) as db:
        row = db.execute("select * from shadow_observations").fetchone()
        assert all(
            secret not in str(row)
            for secret in ("private_xyz", "opaque-call", "hidden-session", str(tmp_path))
        )
        assert not db.execute("select * from outcomes").fetchall()
    with pytest.raises(ValueError):
        shadow.confirm(tmp_path, event, "invalid")
    shadow.confirm(tmp_path, event, "syntax_error")
    with pytest.raises(ValueError):
        shadow.confirm(tmp_path, event, "syntax_error")
    nested["tool_response"]["exit_code"] = 1
    evaluate_post_tool_use_payload(nested)
    result = shadow.report(tmp_path)
    assert result["pending"] == 1 and result["observed"] == 2
    assert result["revisions"][0]["heuristic_baseline"]["correct"] == 1
    card = shadow.scorecard(tmp_path)
    assert len(card["bundled"]) == 41 and card["counts"]["UNVERIFIED"] == 3
    assert card["diagnostic_shadow"]["status"] == "UNVERIFIED"
    shadow.stop(tmp_path)
    shadow.observe(dict(payload, tool_use_id="third"), failure=True)
    assert shadow.report(tmp_path)["observed"] == 2
    with experience.database(tmp_path) as db:
        db.execute("update shadow_observations set ts=0")
    assert experience.prune(tmp_path, "30d")["shadow_removed"] == 2


def test_cli(tmp_path, monkeypatch):
    from argparse import ArgumentParser
    from aetheris_microbrains import fleet_cli

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path / "state"))
    parser = ArgumentParser()
    fleet_cli.register(parser.add_subparsers(dest="command"))

    def run(*args):
        return fleet_cli.run(parser.parse_args(args))

    assert run("dataset", "validate")["samples"] == 560
    assert not run("shadow", "status", "--workspace", str(tmp_path))["enabled"]
    assert run("shadow", "--workspace", str(tmp_path), "pending") == []
    assert run("fleet", "scorecard", "--workspace", str(tmp_path))["counts"]["INTERNAL_ONLY"] == 38
