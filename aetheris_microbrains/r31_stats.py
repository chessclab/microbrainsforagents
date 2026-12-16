"""Paired cluster evaluation and field review criteria. No scoring dependencies."""

from collections import defaultdict
from random import Random

REPLICATES = 2000
SEED = 3105
WINDOW = 30 * 86400


def contribution(pred, truth):
    if pred is None:
        return 0, 0, 0
    return (1, 1, 0) if pred == truth else (-2, 1, 1)


def paired(rows):
    """Each row is (cluster, candidate decision, reference decision, truth)."""
    groups = defaultdict(lambda: [0] * 7)
    for cluster, a, b, truth in rows:
        if not cluster:
            raise ValueError("Missing cluster ID")
        group = groups[cluster]
        for j, value in enumerate((1, *contribution(a, truth), *contribution(b, truth))):
            group[j] += value
    blocks = [groups[k] for k in sorted(groups)]
    n = len(blocks)
    result = dict(
        clusters=n, seed=SEED, replicates=REPLICATES if n >= 2 else 0, verdict="INCONCLUSIVE"
    )
    if n < 2:
        return result

    def metrics(sample):
        count, u, a, e, v, b, f = map(sum, zip(*sample))
        return (
            100 * (u - v) / count,
            a / count,
            e / a if a else None,
            b / count,
            f / b if b else None,
        )

    rng = Random(SEED)
    estimates = metrics(blocks)
    draws = [metrics(rng.choices(blocks, k=n)) for _ in range(REPLICATES)]
    for j, key in enumerate(
        ("utility_gain_per_100", "coverage", "risk", "reference_coverage", "reference_risk")
    ):
        values = sorted(row[j] for row in draws if row[j] is not None)
        bounds = None
        if len(values) == REPLICATES:
            bounds = [values[49], values[1950]]
        result[key] = dict(estimate=estimates[j], ci95=bounds, defined=len(values))
    low, high = result["utility_gain_per_100"]["ci95"]
    if n >= 30:
        if low > 0:
            result["verdict"] = "BETTER"
        elif high < 0:
            result["verdict"] = "WORSE"
    return result


def gate(rows, closed):
    """Use only session-linked, independently labelled observations in one trial."""
    from . import r30

    linked = [row for row in rows if row[0]]
    stats = paired(linked)
    counts = r30.evaluate([((a, 1.0, "ABSTAIN"), truth, "") for _, a, _, truth in linked], 0)
    checks = dict(
        window_closed=closed,
        sessions=stats["clusters"] >= 30,
        supported=counts["supported"] >= 100,
        negatives=counts["samples"] - counts["supported"] >= 30,
        accuracy=(counts["accuracy"] or 0) >= 0.70,
        risk=counts["risk"] is not None and counts["risk"] <= 0.10,
        false_answers=counts["false_answer_rate"] is not None
        and counts["false_answer_rate"] <= 0.05,
        paired_gain=stats["verdict"] == "BETTER",
    )
    status = "VERIFIED" if all(checks.values()) else "UNVERIFIED"
    if 5 <= stats["clusters"] < 30:
        status = "PROVISIONAL"
    return dict(
        status=status,
        insufficient_for_promotion=status != "VERIFIED",
        failed_checks=[k for k, v in checks.items() if not v],
        metrics=counts,
        missing_session=len(rows) - len(linked),
        paired=stats,
    )
