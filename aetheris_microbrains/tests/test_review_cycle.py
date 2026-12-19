"""Regression tests for the offline review and simulation cycle."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest


def test_metric_direction():
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.blackbox.judge.gates import compare_metrics

    rule = dict(
        id="quality",
        metric="m",
        unit="fraction",
        relative=True,
        tolerance=0,
        direction="lower",
    )

    def score(y, **changes):
        return compare_metrics(
            dict(version=2, gates=[dict(rule, **changes)]),
            dict(m=dict(value=0.8, unit="fraction")),
            dict(m=dict(value=y, unit="fraction")),
        )

    assert not score(0.9)["accepted"]
    assert score(0.9, direction="higher")["accepted"]
    assert score(0.9, tolerance=0.1)["accepted"]
    assert score(0.8)["accepted"]
    for value in (float("nan"), float("inf"), False, None):
        assert score(value)["rules"]["quality"]["status"] == "invalid"
    assert not score(1, unit="meter")["accepted"]
    for rules in (
        [],
        [rule, rule],
        [dict(rule, tolerance=-1)],
        [dict(rule, relative=False)],
    ):
        with pytest.raises(ValueError):
            compare_metrics(dict(version=2, gates=rules), {}, {})
    assert compare_metrics(
        dict(gates=[dict(name="quality", metric="m")]), {"m": 1}, {"m": 2}
    )["accepted"]


@pytest.mark.parametrize("fail_at", [None, "manifest", "completion"])
def test_versioned_publication(tmp_path, monkeypatch, fail_at):
    pytest.importorskip("numpy")
    from aetheris_microbrains import model_registry as registry
    from aetheris_microbrains.core.analytical_micro_transformer import (
        AnalyticalMicroTransformer as Model,
    )

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("AETHERIS_REVIEW_KEY", "k" * 32)
    name = "neuro_offline"
    model = Model(name=name, d_model=16, n_heads=2, d_mlp=32)
    model.compile_logic_association("ping", "pong")
    model.save()
    old = model.revision_id
    target = registry.store() / (name + ".manifest.json")
    original = target.read_bytes()
    model.compile_logic_association("other", "token")
    model.save(registry.store() / "_candidates")
    new = model.revision_id

    # Stub only the costly holdout and subprocess measurements.
    def measured(name, rows, workspace, **kwargs):
        a, b = registry._pair(name)
        binding = dict(
            champion=a[0], candidate=b[0], workspace=str(workspace), corpus=rows
        )
        return dict(eligible=True, binding=binding, review_id=registry._digest(binding))

    monkeypatch.setattr(registry, "review", measured)
    rid = measured(name, [], tmp_path)["review_id"]

    def approve(scope):
        registry.authorize_review(name, [], tmp_path, rid, "local", scope)

    def publish():
        return registry.promote(name, new, [], tmp_path)

    approve("promotion")
    summary = registry._approval_summary(name, rid)
    assert summary["auth_model"] == "shared_hmac_key"
    assert summary["independent_reviewers"] is False
    with pytest.raises(ValueError):
        publish()
    approve("release")
    with pytest.raises(ValueError):
        registry.promote(name, new, [], tmp_path / "other")
    approve("revoked")
    with pytest.raises(ValueError):
        publish()
    assert target.read_bytes() == original
    approve("promotion")
    approve("release")
    if fail_at:
        original_replace = registry._replace

        def crash(path, data):
            if (fail_at == "manifest" and path == target) or (
                fail_at == "completion" and path.name == "completed.json"
            ):
                raise OSError("interrupted")
            original_replace(path, data)

        monkeypatch.setattr(registry, "_replace", crash)
        with pytest.raises(OSError, match="interrupted"):
            publish()
        (transaction,) = registry.publication(name)["transactions"]
        assert not transaction["completed"]
        assert transaction["active"] == (fail_at == "completion")
        if fail_at == "manifest":
            assert target.read_bytes() == original
            with pytest.raises(ValueError, match="already used"):
                publish()
            with pytest.raises(ValueError, match="Incomplete"):
                registry.activate(name, new, expected=old)
        else:
            assert registry._pair(name)[0][0]["revision"] == new
            registry.activate(name, old, expected=new)
        return
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(publish) for _ in range(2)]
    assert sum(f.exception() is None for f in futures) == 1, [
        f.exception() for f in futures
    ]
    assert registry.publication(name)["transactions"][0]["active"]
    assert json.loads(target.read_bytes())["revision_id"] == new
    with pytest.raises(ValueError):
        registry.activate(name, old, expected=old)
    registry.activate(name, old, expected=new)
    assert registry._pair(name)[0][0]["revision"] == old


def test_history_pack():
    from aetheris_microbrains.trials.study import augment

    hit = dict(
        id="doc", event_hashes=["h"], signature="s", body="summary", status="failure"
    )
    extra = dict(id="judge", signature="h", body="prior attempt", status="failed")
    result, added, displaced = augment(dict(hits=[hit]), {"h": [extra]}, 400)
    assert (added, displaced) == (1, 0)
    assert "prior attempt" in result["context"] and result["estimated_tokens"] <= 400
    assert augment(dict(hits=[hit]), {"other": [extra]}, 400)[1] == 0


def test_go2_closed_loop():
    pytest.importorskip("numpy")
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.world.replay import fallback_trial

    report = fallback_trial("analytical")
    assert report["control_authority"] is False
    a, b = report["arms"].values()
    assert a["denied"] == b["denied"] == 29
    assert a["tracking_mae_rad"] != b["tracking_mae_rad"]
    assert a["stopping_distance_m"] is None


def test_solver_charges(tmp_path):
    from aetheris_microbrains.trials.study import _usage

    path = tmp_path / "usage.json"
    assert _usage(path, set())["usage_missing"] == 1
    cost = dict(id="same", model_tokens=1, tool_tokens=2, microusd=3)
    path.write_text(json.dumps(dict(approach="retry", events=[cost, cost])))
    with pytest.raises(ValueError, match="charge"):
        _usage(path, set())


def test_advisory_votes():
    from aetheris_microbrains.model_registry import _advice

    yes = dict(reviewer="a", vote="approve")
    assert _advice([yes, yes]) == "invalid"
    assert _advice([yes, dict(reviewer="b", vote="abstain")]) == "not_unanimous"
    assert _advice([]) == "absent"
    assert _advice([dict(yes, vote="approve maybe")]) == "invalid"


def test_legacy_bytes(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from aetheris_microbrains import model_registry as registry

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    name = next(
        k
        for k in sorted(registry.bundled_names())
        if not json.loads(registry.artifacts(registry.BUNDLED, k)[0].read_bytes()).get(
            "revision_id"
        )
    )
    identity, files = registry._snapshot(registry.BUNDLED, name)
    assert identity["revision"].startswith("rev_legacy_")
    registry._stage(name, identity, files)
    registry.activate(name, identity["revision"])
    assert registry._snapshot(registry.store(), name)[1] == files


def test_residual_fallback():
    np = pytest.importorskip("numpy")
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains.world import experiment, simulation

    groups = {
        key: [simulation.collect("go2", seed, 40, offset=0.01 * seed)]
        for seed, key in enumerate(("train", "calibration", "evaluation"))
    }
    methods = {"persistence": lambda x, u: x}
    fn, _ = experiment.residual_predictor(methods, groups)
    x, u, _ = experiment.arrays(groups["evaluation"])
    raw = x + 1e6
    prediction, mask = fn.with_mask(raw, u)
    assert mask.all() and np.array_equal(prediction, raw)
    with pytest.raises(ValueError):
        experiment.residual_predictor(methods, dict(groups, evaluation=groups["train"]))


def test_review_does_not_record(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("pydantic", minversion="2.6")
    from aetheris_microbrains import model_registry as registry, runtime_probe, sdk
    from aetheris_microbrains.core.analytical_micro_transformer import (
        AnalyticalMicroTransformer as Model,
    )

    monkeypatch.setenv("AETHERIS_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(sdk, "_record", lambda *a: pytest.fail("unexpected write"))
    n = "neuro_probe"
    model = Model(name=n, d_model=16, n_heads=2, d_mlp=32)
    model.compile_logic_association("ping", "pong")
    model.save()
    old = model.revision_id
    model.save(registry.store() / "_candidates")
    monkeypatch.setattr(
        runtime_probe,
        "probe",
        lambda candidate: dict(
            package_sha256="fixture",
            checks=dict(
                candidate=dict(
                    status="passed", revision=old, weights=model.weights_sha256
                )
            ),
        ),
    )
    rows = [dict(text="ping", label="pong", case="critical")]
    report = registry.review(n, rows, tmp_path)
    assert report["checks"]["host"] == "failed" and report["safety"] == "blocked"
    assert report["checks"]["benign"] == "unavailable" and not report["eligible"]
    assert report["review_id"] == registry.review(n, rows, tmp_path)["review_id"]
    assert not registry._approval_path(n).exists()
