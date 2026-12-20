"""Read-only prioritization, bounded development sweeps and regression checks."""

from collections import defaultdict
import json
import math
from .registry import (
    Actor,
    EventKind,
    digest,
    inside,
    integer,
    require,
    snapshot,
    text,
    close,
    explain,
)


def priorities(data):
    graph = data["prerequisites"]
    require(
        isinstance(graph, dict) and graph and all(text(k) for k in graph),
        "invalid graph",
    )
    ancestors = {}

    def visit(name, path):
        require(name in graph and name not in path, "unknown dependency or cycle")
        if name not in ancestors:
            deps = graph[name]
            require(
                isinstance(deps, list)
                and all(text(x) for x in deps)
                and len(set(deps)) == len(deps),
                "bad dependency",
            )
            ancestors[name] = {name}.union(*(visit(x, path | {name}) for x in deps))
        return ancestors[name]

    for name in graph:
        visit(name, set())
    volume = defaultdict(set)
    observations = defaultdict(list)
    critical = []
    seen = set()
    for task in data["tasks"]:
        name = task["capability"]
        key = task["id"]
        require(
            text(key)
            and key not in seen
            and name in graph
            and type(task["critical"]) is bool
            and type(task["failed"]) is bool
            and integer(task["tokens"]),
            "invalid or duplicate task",
        )
        seen.add(key)
        observations[name].append(task)
        if task["critical"]:
            critical.append(key)
        for requirement in ancestors[name]:
            volume[requirement].add(key)
    rows = []
    for name, obs in observations.items():
        n = len(obs)
        rate = sum(t["failed"] for t in obs) / n
        z = 1.96
        radius = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
        ci = [
            (rate + z * z / (2 * n) + sign * radius) / (1 + z * z / n)
            for sign in (-1, 1)
        ]
        rows.append(
            dict(
                capability=name,
                samples=n,
                demand=len(volume[name]),
                error_rate=rate,
                interval=ci,
                priority=len(volume[name]) * rate,
                mean_tokens=sum(t["tokens"] for t in obs) / n,
            )
        )
    return dict(
        mandatory=sorted(critical),
        missing=sorted(set(graph) - set(observations)),
        ranked=sorted(rows, key=lambda x: (-x["priority"], x["capability"])),
    )


def sweep(raw, budgets):
    from ..recall.benchmark import replay

    require(
        2 <= len(budgets) <= 8
        and len(set(budgets)) == len(budgets)
        and all(integer(b) and 32 <= b <= 2048 for b in budgets),
        "only 2-8 unique token caps between 32 and 2048",
    )
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    reports = []
    for cap in sorted(budgets):
        methods = replay(rows, cap)["methods"]
        baseline = max(
            ("signature", "substring"),
            key=lambda m: (methods[m]["hit_at_5"], -methods[m]["false_recalls"]),
        )
        reports.append(dict(tokens=cap, baseline=baseline, metrics=methods))
    return dict(
        lane="development",
        corpus=digest(raw),
        surface="tokens",
        reports=reports,
        recommendation=False,
    )


CHECKS = {"known_failures", "workspace", "redaction", "stale_evidence", "rollback"}


def rehearse(root, pid, run):
    """Replay the registered result and require a separate, bound judge suite."""
    state = explain(root, pid)
    require(state["protocol"]==2,"historical v1 decision cannot authorize review")
    decision = state["decision"]
    require(decision, "trial not closed")
    close(root, pid, preview=True, submitted=decision["cases"])
    report = decision["report"]
    registration = state["registration"]
    candidate = registration["sealed"]["plan"]["recall"]
    results = {}

    def inspect(folder, events):
        require(
            events[0].ts >= registration["registered"]
            and all(
                e.payload["status"] == "completed"
                for e in events
                if e.kind == EventKind.RUN_END
            ),
            "invalid rehearsal lifecycle",
        )
        for e in events:
            if e.kind != EventKind.EVAL_RESULT:
                continue
            name = e.payload["check"]
            require(
                e.actor == Actor.JUDGE
                and e.payload["suite"] == "regression-v1"
                and name in CHECKS
                and name not in results
                and len(e.refs) == 1,
                "invalid check",
            )
            ref = e.refs[0]
            data = json.loads((folder / "blobs" / ref[:2] / ref[2:]).read_bytes())
            require(
                data["plan_id"] == pid
                and data["revision"] == candidate
                and data["check"] == name
                and type(data["passed"]) is bool
                and integer(data["cases"])
                and data["cases"] > 0,
                "unbound result",
            )
            results[name] = dict(passed=data["passed"], event=e.hash, artifact=ref)

    _, head, _ = snapshot(inside(root, run), inspect=inspect)
    missing = sorted(CHECKS - set(results))
    safe = not missing and all(r["passed"] for r in results.values())
    return dict(
        plan_id=pid,
        head=head,
        capability=report["verdict"],
        safety="CLEAR" if safe else "BLOCKED",
        checks=results,
        missing=missing,
        recommend_review=bool(report["review_candidate"] and safe),
        activated=False,
    )
