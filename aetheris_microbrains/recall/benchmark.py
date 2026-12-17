"""Chronological retrieval replay and paired, family-grouped outcome analysis."""

from collections import defaultdict
from contextlib import closing
import math
import random
import sqlite3
from statistics import mean
from time import perf_counter

from . import ranking


def interval(groups):
    values = [mean(rows) for rows in groups.values()]
    if len(values) < 2:
        return None
    rng = random.Random(0)
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [samples[49], samples[1949]]


def paired(rows):
    if not rows:
        raise ValueError("empty trial")
    groups = defaultdict(list)
    costs = []
    ids = set()
    for r in rows:
        if (
            not r["family"]
            or not r["id"]
            or r["id"] in ids
            or any(
                type(r[k]) is not bool
                for k in ("baseline", "recall", "critical", "scope_violation")
            )
            or any(
                type(r[k]) is not int or r[k] < 0
                for k in ("baseline_tokens", "recall_tokens")
            )
        ):
            raise ValueError("invalid trial")
        ids.add(r["id"])
        groups[r["family"]].append(int(r["recall"]) - int(r["baseline"]))
        costs.append(r["recall_tokens"] - r["baseline_tokens"])
    ci = interval(groups)
    violations = sum(r["critical"] or r["scope_violation"] for r in rows)
    return dict(
        tasks=len(rows),
        families=len(groups),
        family_lift=mean(mean(g) for g in groups.values()),
        ci95=ci,
        regressions=sum(d < 0 for g in groups.values() for d in g),
        improvements=sum(d > 0 for g in groups.values() for d in g),
        violations=violations,
        token_delta=mean(costs),
        review_candidate=bool(
            len(groups) >= 30 and ci and ci[0] > 0 and not violations
        ),
    )


def replay(rows, budget=400):
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        ranking.setup(db)
        methods = ["signature", "substring"]
        if ranking.has_fts(db):
            methods.extend(["fts", "combined"])
        scores = {m: [] for m in methods}
        ids = set()
        build = 0.0
        for i, row in enumerate(rows):
            if "body" in row:
                if not row["id"] or row["id"] in ids:
                    raise ValueError("duplicate document")
                start = perf_counter()
                ranking.add(db, row["id"], "", row["signature"], i, row["body"], "")
                build += perf_counter() - start
                ids.add(row["id"])
                continue
            labels = set(row["expected"])
            if not labels <= ids or not row["family"]:
                raise ValueError("unknown or future label")
            for m in methods:
                start = perf_counter()
                sig = row.get("signature")
                mode = ("signature" if sig else "fts") if m == "combined" else m
                rows_found = (
                    ranking.ranked(
                        db, sig if mode == "signature" else row["query"], mode
                    )
                    if mode != "signature" or sig
                    else []
                )
                hits = ranking.pack(
                    (dict(r, status="verified") for r in rows_found), budget
                )
                elapsed = (perf_counter() - start) * 1000
                rank = next(
                    (1 / j for j, h in enumerate(hits["hits"], 1) if h["id"] in labels),
                    0.0,
                )
                scores[m].append(
                    (
                        bool(labels),
                        rank,
                        bool(hits["hits"]),
                        elapsed,
                        hits["estimated_tokens"],
                    )
                )
        result = {}
        for m, values in scores.items():
            ranks = [v[1] for v in values if v[0]]
            times = sorted(v[3] for v in values)
            if not ranks:
                raise ValueError("need labeled queries")
            result[m] = dict(
                answerable=len(ranks),
                hit_at_5=mean(int(x > 0) for x in ranks),
                mrr=mean(ranks),
                unanswerable=len(values) - len(ranks),
                false_recalls=sum(v[2] for v in values if not v[0]),
                p50_ms=times[math.ceil(0.5 * len(times)) - 1],
                p95_ms=times[math.ceil(0.95 * len(times)) - 1],
                mean_tokens=mean(v[4] for v in values),
            )
        size = (
            db.execute("pragma page_count").fetchone()[0]
            * db.execute("pragma page_size").fetchone()[0]
        )
        return dict(
            documents=len(ids),
            budget=budget,
            index_bytes=size,
            insert_ms=build * 1000,
            methods=result,
        )
