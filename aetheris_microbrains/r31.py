"""R31 offline comparisons. No candidate promotion or hook writes."""

import hashlib
import json
from pathlib import Path
from collections import defaultdict

from . import r30, r31_stats

DOMAIN = "error_diagnosis"
CONTRASTS = Path(__file__).with_name("r31_contrasts.json")


def contrasts(data):
    guard = r30.SplitGuard()
    for parts in data.values():
        for rows in parts.values():
            for text, _, _ in rows:
                guard.check(text, "published", "R30")
    cases = []
    groups = set()
    for group, names, a, en, ru, b, other_en, other_ru in json.loads(CONTRASTS.read_bytes()):
        if group in groups or a == b or len(names.split()) != 5:
            raise ValueError("Invalid contrast family")
        groups.add(group)
        for name in names.split():
            family = group + "/" + name
            for label, english, russian in ((a, en, ru), (b, other_en, other_ru)):
                if label not in r30.CHECKS and label not in r30.NEGATIVE:
                    raise ValueError("Unknown diagnosis")
                for lang, pattern in (("en", english), ("ru", russian)):
                    text = pattern.replace("@", name)
                    guard.check(text, "stress", family)
                    cases.append((text, label, lang, group, family))
    return cases, guard


def challenge(path, expected, guard):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Challenge SHA-256 mismatch")
    cases = []
    for i, line in enumerate(payload.splitlines()):
        row = json.loads(line)
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("text", "label", "lang", "family", "source_id", "kind")
        ):
            raise ValueError(f"Missing challenge fields at line {i + 1}")
        if (
            row["kind"] not in ("ci", "stderr", "issue")
            or row["lang"] not in ("en", "ru", "mixed")
            or row["label"] not in (*r30.CHECKS, *r30.NEGATIVE)
            or any(row.get(k) is not True for k in ("independent", "redacted", "reuse_cleared"))
        ):
            raise ValueError(f"Invalid challenge provenance or label at line {i + 1}")
        guard.check(row["text"], "challenge", f"challenge line {i + 1}")
        cases.append((row["text"], row["label"], row["lang"], row["family"], row["family"]))
    if not cases:
        raise ValueError("Empty challenge")
    return cases


def fit(parts, arch):
    return r30.tuned_model(DOMAIN, parts, arch)


def evaluate_cases(model, cases):
    return _summarize(model, cases, (r30.rank(model, case[0]) for case in cases))


def _summarize(model, cases, rankings):
    predictions = []
    families = defaultdict(list)
    for (_, truth, lang, _, family), ranked in zip(cases, rankings):
        predictions.append((ranked, truth, lang))
        label = r30.decide(ranked, model["threshold"])["prediction"]
        families[family].append(label == (None if truth in r30.NEGATIVE else truth))
    return dict(
        metrics=r30.evaluate(predictions, model["threshold"]),
        languages={
            lang: r30.evaluate([p for p in predictions if p[2] == lang], model["threshold"])
            for lang in sorted({p[2] for p in predictions})
        },
        families=len(families),
        fully_correct=sum(all(x) for x in families.values()),
        consistency=sum(all(x) for x in families.values()) / len(families),
        clusters=len({c[3] for c in cases}),
        fingerprint=r30.digest(cases),
    )


def _score_pair(models, cases):
    """Share extraction within one case. Keep only the two compact rankings."""
    columns = ([], [])
    for text, *_ in cases:
        raw = r30.features(text)
        for model, column in zip(models, columns):
            column.append(r30.rank_features(model, raw, text_length=len(text)))
    return columns


def paired_cases(models, cases, rankings=None):
    if rankings is None:
        rankings = _score_pair(models, cases)
    return r31_stats.paired(
        [
            (group, *(r30.decide(rank, m["threshold"])["prediction"]
                      for m, rank in zip(models, row)), truth)
            for (_, truth, _, group, _), *row in zip(cases, *rankings)
        ]
    )


def benchmark():
    data = r30.dataset()
    parts = data[DOMAIN]
    stress, _ = contrasts(data)
    test = [(*row, str(i // 2), str(i // 2)) for i, row in enumerate(parts["test"])]
    models = [fit(parts, arch) for arch in ("centroid", "linear")]
    rankings = _score_pair(models, stress)
    return dict(
        samples=r30.statistics(data)["samples"] + len(stress),
        source="authored_stress_and_r30_regression",
        promotion_allowed=False,
        contrasts={
            m["architecture"]: _summarize(m, stress, column)
            for m, column in zip(models, rankings)
        },
        centroid_minus_linear=dict(
            regression=paired_cases(models, test), stress=paired_cases(models, stress, rankings)
        ),
    )


def run_challenge(path, expected, architecture):
    data = r30.dataset()
    _, guard = contrasts(data)
    cases = challenge(path, expected, guard)
    model = fit(data[DOMAIN], architecture)
    return dict(
        evaluate_cases(model, cases),
        architecture=architecture,
        revision=model["revision"],
        sha256=expected,
        promotion_allowed=False,
    )


def parity():
    from tempfile import TemporaryDirectory
    from . import r30_shadow

    data = r30.dataset()
    _, model = r30.tournament(DOMAIN, data, with_test=False)
    fixtures = [text for text, _, _ in data[DOMAIN]["test"]] + [
        "",
        "!!!",
        "x" * 8192,
        "Traceback\nSyntaxError",
    ]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.json"
        path.write_text(json.dumps(model), encoding="utf8")
        snapshot, _ = r30_shadow.load_snapshot(path)
        failed = [
            i
            for i, text in enumerate(fixtures)
            if r30.decide(r30.rank(model, text), model["threshold"]) != r30.infer(snapshot, text)
        ]
    if failed:
        raise ValueError(f"Decision mismatches at {failed}")
    return dict(revision=model["revision"], fixtures=len(fixtures), mismatches=0)


def proposals(model, rows):
    for text, truth, lang in rows:
        features = []
        ranked = r30.rank(model, text, diagnostics=features)
        out = r30.decide(ranked, model["threshold"])
        yield (out["prediction"], truth, lang, features if out["prediction"] else None)


def logistic(architecture):
    """Fit on grouped out-of-fold errors, choose cutoff on selection, report test once."""
    import numpy as np

    parts = r30.dataset()[DOMAIN]
    train = parts["train"]
    examples = []
    for fold in range(5):
        # The two adjacent language rows share a family. Each label has five pairs.
        held = [r for i, r in enumerate(train) if i // 2 % 5 == fold]
        rest = [r for i, r in enumerate(train) if i // 2 % 5 != fold]
        for pred, truth, _, features in proposals(fit(dict(parts, train=rest), architecture), held):
            if pred:
                examples.append((features, int(pred != truth)))
    errors = sum(y for _, y in examples)
    report = dict(
        architecture=architecture, proposals=len(examples), errors=errors, promotion_allowed=False
    )
    if min(errors, len(examples) - errors) < 5:
        return dict(report, status="INSUFFICIENT_ERRORS_OR_HITS")
    x = np.array([v for v, _ in examples])
    y = np.array([y for _, y in examples])
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-8)
    x = np.column_stack([np.ones(len(y)), (x - mean) / scale])
    w = np.zeros(5)

    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -40, 40)))

    for _ in range(500):
        gradient = x.T @ (sigmoid(x @ w) - y) / len(y)
        gradient[1:] += 0.05 * w[1:]
        w -= 0.2 * gradient
    model = fit(parts, architecture)

    def estimate(rows):
        return [
            (p, t, lang, float(sigmoid(w[0] + ((v - mean) / scale) @ w[1:])) if v else None)
            for p, t, lang, v in proposals(model, rows)
        ]

    def metrics(rows, cutoff):
        return r30.evaluate(
            [
                (
                    (
                        p if prob is not None and prob <= cutoff else None,
                        1.0,
                        "LOGISTIC_REJECTION" if p else "BASE_ABSTENTION",
                    ),
                    t,
                    lang,
                )
                for p, t, lang, prob in rows
            ],
            0,
        )

    selection = estimate(parts["select"])
    cutoff = max(
        (1.0, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.0),
        key=lambda c: r30.objective(metrics(selection, c)),
    )
    test = estimate(parts["test"])
    scored = [(prob, int(p != t)) for p, t, _, prob in test if p]
    bins = []
    for i in range(5):
        bucket = [(prob, e) for prob, e in scored if min(4, int(prob * 5)) == i]
        if bucket:
            bins.append(
                dict(
                    count=len(bucket),
                    mean_error_probability=sum(p for p, _ in bucket) / len(bucket),
                    observed_error=sum(e for _, e in bucket) / len(bucket),
                )
            )
    return dict(
        report,
        status="EXPERIMENTAL",
        cutoff=cutoff,
        baseline=metrics(test, 1.0),
        rejection=metrics(test, cutoff),
        bins=bins,
        brier=sum((p - e) ** 2 for p, e in scored) / len(scored) if scored else None,
    )


def witness(directory):
    """Read the active manifest from scratch. No access to the caller's in-memory model."""
    from . import r30_shadow

    manifest = json.loads((directory / "active.json").read_bytes())
    if manifest["bank"] not in ("A", "B"):
        raise ValueError("Invalid bank")
    path = directory / (manifest["bank"] + ".json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Active snapshot digest mismatch")
    model, _ = r30_shadow.load_snapshot(path)
    cases = r30.dataset()[DOMAIN]["test"]
    return dict(
        manifest,
        revision=model["revision"],
        decisions=r30.digest([r30.infer(model, t) for t, _, _ in cases]),
    )


def rehearse():
    """Single-writer simulation on disposable banks. Never activates a registry model."""
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    from . import r30_shadow

    parts = r30.dataset()[DOMAIN]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        active = root / "active.json"
        expected = {}
        for bank, arch in (("A", "centroid"), ("B", "linear")):
            model = fit(parts, arch)
            path = root / (bank + ".json")
            path.write_text(json.dumps(model), encoding="utf8")
            expected[bank] = dict(
                bank=bank,
                revision=model["revision"],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                decisions=r30.digest([r30.infer(model, t) for t, _, _ in parts["test"]]),
            )

        def activate(bank, generation):
            current = json.loads(active.read_bytes())["generation"] if active.exists() else 0
            if generation != current:
                return False
            path = root / (bank + ".json")
            verified, _ = r30_shadow.load_snapshot(path)
            candidate = expected[bank]
            if (
                hashlib.sha256(path.read_bytes()).hexdigest() != candidate["sha256"]
                or r30.digest([r30.infer(verified, t) for t, _, _ in parts["test"]])
                != candidate["decisions"]
            ):
                raise ValueError("Failed pre-activation verification")
            pending = root / "pending.json"
            pending.write_text(
                json.dumps(dict(generation=current + 1, bank=bank, sha256=candidate["sha256"]))
            )
            pending.replace(active)
            return True

        history = []
        for generation, bank in enumerate(("A", "B", "A")):
            if not activate(bank, generation):
                raise ValueError("Stale rehearsal generation")
            output = subprocess.run(
                [sys.executable, "-m", "aetheris_microbrains.r31", tmp],
                check=True,
                capture_output=True,
                timeout=60,
            )
            observed = json.loads(output.stdout)
            if observed != dict(expected[bank], generation=generation + 1):
                raise ValueError("Witness mismatch")
            history.append(observed)
        if activate("B", 1) or witness(root) != history[-1]:
            raise ValueError("Stale writer accepted")
        return dict(
            history=history,
            stale_rejected=True,
            exercise_only=True,
            independent_approval=False,
            production_changes=False,
        )


if __name__ == "__main__":
    import sys

    print(json.dumps(witness(Path(sys.argv[1]))))
