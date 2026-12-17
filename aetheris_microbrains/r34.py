"""Paired offline diagnosis experiments. No policy authority or field writes."""
from collections import Counter
from time import perf_counter_ns

from . import r30, r30_shadow as shadow, r31, r31_stats
from .core.lifecycle_engine import OutcomeClassifier
from .r32_bench import _summary

STRATEGIES = ("A", "B", "C", "D")


def decide(strategy, text, primary, secondary):
    """C short-circuits on heuristic answers. D requires two affirmative votes."""
    if strategy not in STRATEGIES:
        raise ValueError("Unknown strategy")
    if strategy in ("A", "C"):
        category = OutcomeClassifier.classify({"stderr": text})["category"]
        label = shadow.BASELINE.get(category)
        if label or strategy == "A":
            return label, None if label else "NO_MAPPING", (), False
    used = (primary["revision"],)
    if strategy == "D":
        if (primary["domain"] != secondary["domain"] or primary["labels"] != secondary["labels"]
                or primary["revision"] == secondary["revision"]):
            raise ValueError("Expected distinct revisions with the same label space")
        raw = r30.features(text)
        votes = [r30.decide(r30.rank_features(m, raw, text_length=len(text)), m["threshold"])
                 for m in (primary, secondary)]
        used += (secondary["revision"],)
        if votes[0]["prediction"] != votes[1]["prediction"]:
            return None, "DISAGREEMENT", used, True
        result = votes[0]
    else:
        result = r30.infer(primary, text)
    return result["prediction"], result["reason"], used, False


def compare(cases, primary, secondary):
    records = {key: [] for key in STRATEGIES}
    for i, (text, truth, _, group, _) in enumerate(cases):
        # Rotate evaluation order. No strategy receives another strategy's answer.
        for j in range(len(STRATEGIES)):
            key = STRATEGIES[(i + j) % len(STRATEGIES)]
            start = perf_counter_ns()
            label, reason, used, disagree = decide(key, text, primary, secondary)
            elapsed = (perf_counter_ns() - start) / 1e6
            records[key].append((group, label, truth, reason, used, disagree, elapsed))

    result = {}
    for key, batch in records.items():
        pairs = [(r[0], r[1], a[1], r[2]) for r, a in zip(batch, records["A"])]
        calls = Counter(rev for row in batch for rev in row[4])
        utility, answered, errors = map(sum, zip(*(
            r31_stats.contribution(p, t) for _, p, _, t in pairs
        )))
        result[key] = dict(
            samples=len(batch), utility_per_100=100 * utility / len(batch),
            coverage=answered / len(batch), risk=errors / answered if answered else None,
            calls_per_event=sum(calls.values()) / len(batch), consulted=dict(calls),
            latency_ms=_summary([r[6] for r in batch]),
            abstentions=dict(Counter(r[3] for r in batch if r[1] is None)),
            member_disagreements=sum(r[5] for r in batch),
            changed_vs_A=sum(p != a for _, p, a, _ in pairs),
            corrected_errors=sum(a is not None and a != t and p == t for _, p, a, t in pairs),
            new_errors=sum(p is not None and p != t and a in (None, t) for _, p, a, t in pairs),
            useful_lost=sum(a == t and p != t for _, p, a, t in pairs),
            extra_abstentions=sum(a is not None and p is None for _, p, a, t in pairs),
            paired_vs_A=r31_stats.paired(pairs) if key != "A" else None,
        )
    return result


def benchmark():
    data = r30.dataset()
    parts = data[r31.DOMAIN]
    _, primary = r30.tournament(r31.DOMAIN, data, with_test=False)
    secondary = r31.fit(parts, "linear" if primary["architecture"] != "linear" else "centroid")
    stress, _ = r31.contrasts(data)
    test = [(*row, str(i // 2), str(i // 2)) for i, row in enumerate(parts["test"])]
    return dict(
        schema_version=1, primary_comparison="B vs A", exploratory=["C", "D"],
        source="authored", promotion_allowed=False, fixtures=r30.digest([test, stress]),
        baseline_reference=shadow.baseline_reference(),
        models=[{key: m[key] for key in ("architecture", "revision", "threshold")}
                for m in (primary, secondary)],
        regression=compare(test, primary, secondary), stress=compare(stress, primary, secondary),
    )
