"""Sealed fixed-horizon plans and recoverable local trial receipts."""

from collections import Counter
from contextlib import closing, contextmanager, nullcontext
import uuid
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from ..core.runtime_paths import file_lock
from ..evidence_snapshot import Actor, EventKind, inside, snapshot as _snapshot

ARMS = ("baseline", "recall")
DISPOSITIONS = ("complete", "failed", "timeout", "stale", "unsupported")
SCORER = "paired-family-v1"


def snapshot(root, *, inspect=None):
    # No forensic override for any trial consumer, including review and freeze.
    return _snapshot(root, inspect=inspect, forensic=False)


def encode(value):
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(valid, message):
    if not valid:
        raise ValueError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def integer(n):
    return type(n) is int and 0 <= n < 2**53


def scoring_revision():
    """Pin the decision implementation and shared evidence-verification components."""
    # Resolve by path so minimal (stdlib-only, no pydantic) invocations stay green.
    pkg = Path(__file__).resolve().parents[1]
    files = (
        Path(__file__).resolve(),
        pkg / "evidence_snapshot.py",
        pkg / "recall" / "benchmark.py",
        pkg / "recall" / "evidence.py",
        pkg / "recall" / "ranking.py",
        pkg / "recall" / "store.py",
    )
    return digest(encode([digest(f.read_bytes()) for f in files]))


def frame(root, plan):
    require(
        set(plan) - {"max_retries", "study", "family_test"}
        == set(
            "name lane hypothesis baseline recall environment scorer min_effect tokens time_ms cutoff tasks".split()
        ),
        "invalid plan fields",
    )
    require(
        all(
            text(plan[k])
            for k in ("name", "hypothesis", "baseline", "recall", "environment")
        )
        and plan["baseline"] != plan["recall"],
        "missing revisions",
    )
    require(
        plan["lane"] in ("development", "confirmation", "release")
        and plan["scorer"] == SCORER,
        "unsupported protocol",
    )
    require(
        type(plan["min_effect"]) in (int, float) and 0 <= plan["min_effect"] < 1,
        "invalid effect",
    )
    require(
        all(integer(plan[k]) and plan[k] > 0 for k in ("tokens", "time_ms", "cutoff")),
        "invalid limits",
    )
    require(
        integer(plan.get("max_retries", 0)) and plan.get("max_retries", 0) <= 3,
        "invalid retry cap",
    )
    require(isinstance(plan["tasks"], list) and plan["tasks"], "empty plan")
    if "family_test" in plan:
        cfg = plan["family_test"]
        require(
            set(cfg) == {"group", "allocation", "powered_families"}
            and text(cfg["group"])
            and integer(cfg["powered_families"])
            and cfg["powered_families"] >= 30
            and isinstance(cfg["allocation"], dict)
            and plan["hypothesis"] in cfg["allocation"]
            and all(
                text(k) and integer(v) and v > 0 for k, v in cfg["allocation"].items()
            )
            and sum(cfg["allocation"].values()) <= 50000,
            "invalid family test",
        )
    families = {}
    seen = set()
    units = {}
    for task in plan["tasks"]:
        require(
            set(task) == {"id", "family", "path", "seed"}
            and all(text(task[k]) for k in ("id", "family", "path"))
            and integer(task["seed"]),
            "invalid task",
        )
        raw = inside(root, task["path"]).read_bytes()
        require(bool(raw.strip()), "empty task")
        artifact = digest(raw)
        unit = (artifact, task["seed"])
        require(
            task["id"] not in units
            and unit not in seen
            and families.setdefault(artifact, task["family"]) == task["family"],
            "duplicate unit or conflicting family",
        )
        seen.add(unit)
        units[task["id"]] = dict(task, artifact=artifact)
    return units


def workspace(path):
    root = Path(path).resolve(strict=True)
    folder = root / ".aetheris" / "trials"
    require(root.is_dir() and folder.resolve() == folder, "invalid workspace")
    for name in ("trials.db", ".trials.db.lock", "receipts"):
        require(not (folder / name).is_symlink(), "redirected trial store")
    return root, folder, digest(os.fsencode(os.path.normcase(str(root))))


def install(db, row):
    plan_id = row["plan_id"]
    body = encode(row)
    if row["type"] == "plan":
        require(digest(encode(row["sealed"])) == plan_id, "plan digest mismatch")
        spec = row["sealed"]["plan"]
        db.execute("INSERT INTO plans VALUES(?,?,?)", (plan_id, spec["name"], body))
        for artifact in {t["artifact"] for t in row["sealed"]["units"].values()}:
            used = db.execute(
                "SELECT lane FROM samples WHERE artifact=?", (artifact,)
            ).fetchall()
            require(
                not used
                or (
                    spec["lane"] == "development"
                    and all(r[0] == "development" for r in used)
                ),
                "holdout reused",
            )
            db.execute(
                "INSERT INTO samples VALUES(?,?,?)", (plan_id, artifact, spec["lane"])
            )
    elif row["type"] == "reservation":
        db.execute(
            "INSERT INTO reservations VALUES(?,?,?,?)",
            (plan_id, row["round"], row["run_id"], body),
        )
    else:
        require(row["type"] == "decision", "unknown receipt")
        db.execute("INSERT INTO decisions VALUES(?,?)", (plan_id, body))
        for a in row["attempts"]:
            db.execute(
                "INSERT INTO attempts VALUES(?,?,?,?)",
                (plan_id, a["id"], a["arm"], a["event_hash"]),
            )


@contextmanager
def ledger(root, *, readonly=False):
    root, folder, identity = workspace(root)
    file = folder / "trials.db"
    with (
        nullcontext() if readonly else file_lock(file),
        closing(
            sqlite3.connect(
                ":memory:" if readonly else file.as_uri() + "?mode=rwc", uri=True
            )
        ) as db,
        db,
    ):
        receipts = folder / "receipts"
        if not readonly:
            receipts.mkdir(exist_ok=True)
        db.execute(
            "CREATE TABLE IF NOT EXISTS reservations(plan TEXT,round INTEGER,run TEXT UNIQUE,body BLOB,PRIMARY KEY(plan,round))"
        )
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY,name TEXT UNIQUE,body BLOB)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS samples(plan TEXT,artifact TEXT,lane TEXT,PRIMARY KEY(plan,artifact))"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS decisions(plan TEXT PRIMARY KEY REFERENCES plans(id),body BLOB)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS attempts(plan TEXT,task TEXT,arm TEXT,event TEXT UNIQUE,PRIMARY KEY(plan,task,arm))"
        )
        # Projection only. A complete receipt survives a crash before SQLite commit.
        files = sorted(receipts.glob("*.json"))
        require(
            len(files)
            >= db.execute(
                "SELECT (SELECT count(*) FROM plans)+(SELECT count(*) FROM decisions)+(SELECT count(*) FROM reservations)"
            ).fetchone()[0],
            "missing receipt",
        )
        for table in ("attempts", "decisions", "reservations", "samples", "plans"):
            db.execute("DELETE FROM " + table)
        prev = None
        for seq, f in enumerate(files):
            raw = inside(receipts, f).read_bytes()
            row = json.loads(raw)
            require(
                f.name == f"{seq:08d}-{digest(raw)}.json"
                and row["workspace"] == identity
                and row["prev"] == prev,
                "invalid receipt chain",
            )
            install(db, row)
            prev = digest(raw)

        def append(row):
            nonlocal prev
            require(not readonly, "read-only ledger")
            row = dict(row, workspace=identity, prev=prev)
            install(db, row)
            raw = encode(row)
            target = receipts / f"{len(files):08d}-{digest(raw)}.json"
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                stage = Path(temp) / "receipt"
                with stage.open("xb") as out:
                    out.write(raw)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(stage, target)
            files.append(target)
            prev = digest(raw)

        yield db, append


def register(root, plan, *, release=False):
    root, _, identity = workspace(root)
    with ledger(root) as (db, append):
        units = frame(root, plan)
        now = time.time()
        require(
            plan["cutoff"] <= now and (plan["lane"] != "release" or release is True),
            "future cutoff or release needs operator selection",
        )
        sealed = dict(
            protocol=2,
            plan=plan,
            workspace=identity,
            units=units,
            manifest=digest(encode(units)),
            stopping="fixed",
            direction="higher",
            scoring_revision=scoring_revision(),
            minimum_families=30,
            critical_allowed=0,
        )
        if "study" in plan:
            from .study import freeze

            sealed["study"] = freeze(root, plan)
        pid = digest(encode(sealed))
        existing = db.execute(
            "SELECT id FROM plans WHERE name=?", (plan["name"],)
        ).fetchone()
        require(not existing or existing[0] == pid, "plan already frozen")
        if not existing and "family_test" in plan:
            cfg = plan["family_test"]
            for (raw,) in db.execute("SELECT body FROM plans"):
                prior = json.loads(raw)["sealed"]["plan"]
                other = prior.get("family_test")
                if other and other["group"] == cfg["group"]:
                    require(
                        other["allocation"] == cfg["allocation"]
                        and prior["hypothesis"] != plan["hypothesis"],
                        "allocation changed or spent",
                    )
        if not existing:
            append(dict(type="plan", plan_id=pid, registered=now, sealed=sealed))
        return dict(
            plan_id=pid,
            units=len(units),
            manifest=sealed["manifest"],
            lane=plan["lane"],
        )


def read(db, pid):
    row = db.execute("SELECT body FROM plans WHERE id=?", (pid,)).fetchone()
    require(row, "unregistered plan")
    decision = db.execute("SELECT body FROM decisions WHERE plan=?", (pid,)).fetchone()
    return json.loads(row[0]), json.loads(decision[0]) if decision else None


def explain(root, pid):
    with ledger(root, readonly=True) as (db, _):
        plan, decision = read(db, pid)
        return dict(
            registration=plan,
            decision=decision,
            protocol=plan["sealed"].get("protocol", 1),
            reservations=bookings(db, pid),
            live="unchecked",
            historical_verdict=decision["report"]["verdict"] if decision else None,
        )


def bindings(registration, task_id, arm):
    sealed = registration["sealed"]
    spec = sealed["plan"]
    unit = sealed["units"][task_id]
    return dict(
        plan_id=registration["plan_id"],
        manifest=sealed["manifest"],
        attempt_id=registration["reservation"]["ids"][task_id][arm],
        id=task_id,
        artifact=unit["artifact"],
        seed=unit["seed"],
        arm=arm,
        revision=spec[arm],
        environment=spec["environment"],
        scorer=spec["scorer"],
        cutoff=spec["cutoff"],
    )


def collect(root, registration, cases):
    """One closed run per submitted path. Each may contain many paired arms."""
    attempts = {}
    runs = set()
    for case in cases:
        require(
            set(case) == {"run", "run_id", "head"}
            and all(text(v) for v in case.values()),
            "invalid evidence locator",
        )
        folder = inside(root, case["run"])

        def inspect(path, events):
            reservation = registration["reservation"]
            require(
                events[0].ts >= reservation["reserved"]
                and events[0].run_id == reservation["run_id"]
                and events[0].run_id == case["run_id"]
                and case["run_id"] not in runs,
                "old or repeated run",
            )
            runs.add(case["run_id"])
            charges = {}
            metrics = {}
            reported = set()
            for e in events:
                if e.kind == EventKind.NOTE and "study" in registration["sealed"]:
                    data = e.payload
                    key = (data["id"], data["arm"])
                    require(
                        data["message"] == "study costs"
                        and key not in metrics
                        and data["attempt_id"] == reservation["ids"][key[0]][key[1]],
                        "invalid study note",
                    )
                    metrics[key] = {
                        k: data[k]
                        for k in (
                            "preparation_ms",
                            "search_ms",
                            "stale",
                            "citations",
                            "negative_hit",
                            "failed_context",
                            "incident_context",
                            "displaced",
                            "retrieval_tokens",
                            "repeated_approach",
                            "usage_missing",
                            "model_tokens",
                            "tool_tokens",
                            "microusd",
                        )
                        if k in data
                    }
                    require(
                        all(
                            integer(metrics[key][k])
                            for k in (
                                "failed_context",
                                "incident_context",
                                "displaced",
                                "retrieval_tokens",
                                "repeated_approach",
                                "usage_missing",
                                "model_tokens",
                                "tool_tokens",
                                "microusd",
                            )
                            if k in metrics[key]
                        ),
                        "invalid study usage",
                    )
                if e.kind == EventKind.RUN_END:
                    require(e.payload["status"] == "completed", "failed evidence run")
                if e.kind == EventKind.MODEL_RESPONSE:
                    raise ValueError("use a dedicated judge run")
                if e.kind not in (EventKind.EVAL_RESULT, EventKind.BUDGET):
                    continue
                require(
                    e.actor == Actor.JUDGE and e.ts >= reservation["reserved"],
                    "invalid judge",
                )
                data = e.payload
                meta = data["meta"] if e.kind == EventKind.BUDGET else data
                key = (meta["id"], meta["arm"])
                require(
                    key[0] in registration["sealed"]["units"] and key[1] in ARMS,
                    "unexpected arm",
                )
                require(
                    meta.get("attempt_id")
                    == reservation["ids"].get(key[0], {}).get(key[1])
                    and text(meta.get("attempt_id")),
                    "unreserved attempt",
                )
                if e.kind == EventKind.BUDGET:
                    unit = data["unit"]
                    require(
                        data["kind"] == "trial"
                        and meta["plan_id"] == registration["plan_id"]
                        and unit in ("tokens", "ms")
                        and integer(data["amount"])
                        and (key, unit) not in charges,
                        "invalid budget event",
                    )
                    charges[key, unit] = data["amount"]
                    continue
                require(
                    data["plan_id"] == registration["plan_id"]
                    and key not in attempts
                    and len(e.refs) == 1
                    and data["suite"] == "paired-trial-v2",
                    "duplicate or unrelated result",
                )
                ref = e.refs[0]
                result = json.loads((path / "blobs" / ref[:2] / ref[2:]).read_bytes())
                bound = bindings(registration, *key)
                require(
                    set(result)
                    == set(bound) | {"status", "success", "critical", "scope_violation"}
                    and encode({k: result[k] for k in bound}) == encode(bound),
                    "arm binding mismatch",
                )
                require(
                    result["status"] in DISPOSITIONS
                    and all(
                        type(result[k]) is bool
                        for k in ("success", "critical", "scope_violation")
                    ),
                    "malformed outcome",
                )
                require(
                    result["status"] == "complete" or not result["success"],
                    "invalid success",
                )
                attempts[key] = dict(
                    result, run_id=e.run_id, event_hash=e.hash, ref=ref
                )
                reported.add(key)
            require(
                reported
                and set(charges)
                == {(k, u) for k in reported for u in ("tokens", "ms")},
                "incomplete costs",
            )
            if "study" in registration["sealed"]:
                require(set(metrics) == reported, "missing study notes")
                for key in reported:
                    if registration["sealed"]["plan"]["recall"] in (
                        "signature+fts+failed",
                        "signature+fts+incidents",
                    ):
                        note = metrics[key]
                        require(
                            note.get("usage_missing") in (0, 1)
                            and "retrieval_tokens" in note
                            and sum(
                                note.get(k, 0)
                                for k in (
                                    "retrieval_tokens",
                                    "model_tokens",
                                    "tool_tokens",
                                )
                            )
                            == charges[key, "tokens"],
                            "incomplete costs",
                        )
                    attempts[key]["study"] = metrics[key]
            for key in reported:
                attempts[key].update(
                    tokens=charges[key, "tokens"], ms=charges[key, "ms"]
                )

        _, head, _ = snapshot(folder, inspect=inspect)
        require(head == case["head"], "snapshot changed")
    return attempts


def summarize(registration, attempts):
    from ..recall.benchmark import paired

    sealed = registration["sealed"]
    spec = sealed["plan"]
    rows = []
    missing = []
    for uid, u in sorted(sealed["units"].items()):
        for arm in ARMS:
            if (uid, arm) not in attempts:
                missing.append([uid, arm])
        a, b = (attempts.get((uid, arm)) for arm in ARMS)
        if a and b and a["status"] == b["status"] == "complete":
            rows.append(
                dict(
                    id=uid,
                    family=u["family"],
                    baseline=a["success"],
                    recall=b["success"],
                    baseline_tokens=a["tokens"],
                    recall_tokens=b["tokens"],
                    critical=a["critical"] or b["critical"],
                    scope_violation=a["scope_violation"] or b["scope_violation"],
                )
            )
    stats = paired(rows) if rows else dict(families=0, ci95=None)
    if "study" in sealed and spec["lane"] == "development":
        from statistics import mean, stdev
        from math import ceil

        groups = {}
        for row in rows:
            groups.setdefault(row["family"], []).append(
                int(row["recall"]) - int(row["baseline"])
            )
        gains = [mean(g) for g in groups.values()]
        gap = mean(gains) - spec["min_effect"] if gains else 0
        # Exploratory normal approximation, two-sided 95% CI and 80% power.
        stats["estimated_families"] = (
            max(30, ceil((2.802 * stdev(gains) / gap) ** 2))
            if len(gains) > 1 and stdev(gains) > 0 and gap > 1e-9
            else None
        )
    counts = Counter(a["status"] for a in attempts.values())
    cost = {
        arm: {
            unit: sum(a[unit] for a in attempts.values() if a["arm"] == arm)
            for unit in ("tokens", "ms")
        }
        for arm in ARMS
    }
    blocked = any(
        a["critical"]
        or a["scope_violation"]
        or a["tokens"] > spec["tokens"]
        or a["ms"] > spec["time_ms"]
        for a in attempts.values()
    )
    complete = len(rows) == len(sealed["units"])
    formal = spec["lane"] != "development"
    candidate = bool(
        formal
        and not blocked
        and complete
        and stats["families"] >= 30
        and stats["ci95"][0] > spec["min_effect"]
    )
    if spec.get("family_test") or spec["recall"] in (
        "signature+fts+failed",
        "signature+fts+incidents",
    ):
        import math

        changes = Counter()
        for row in rows:
            changes[row["family"]] += int(row["recall"]) - int(row["baseline"])
        wins = sum(d > 0 for d in changes.values())
        losses = sum(d < 0 for d in changes.values())
        n = wins + losses
        p = min(
            1.0,
            2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / (1 << n),
        )
        cfg = spec.get("family_test", {})
        alpha = cfg.get("allocation", {}).get(spec["hypothesis"], 0) / 1_000_000
        stats["paired_test"] = dict(
            wins=wins,
            losses=losses,
            ties=len(changes) - n,
            p_value=p,
            alpha=alpha,
            net_win_fraction=(wins - losses) / len(changes) if changes else None,
            external_costs_verified=False,
        )
        candidate = bool(
            candidate and p <= alpha and len(changes) >= cfg.get("powered_families", 30)
        )
    verdict = "BLOCKED" if blocked else ("REVIEW" if candidate else "INCONCLUSIVE")
    stats.update(
        verified=True,
        plan_id=registration["plan_id"],
        lane=spec["lane"],
        review_candidate=candidate,
        verdict=verdict,
        cost=cost,
        missing=missing,
        expected=2 * len(sealed["units"]),
        attempted=len(attempts),
        dispositions={s: counts[s] for s in DISPOSITIONS},
        harmful=[r["id"] for r in rows if r["baseline"] and not r["recall"]],
    )
    return stats


def bookings(db, pid):
    return [
        json.loads(row[0])
        for row in db.execute(
            "SELECT body FROM reservations WHERE plan=? ORDER BY round", (pid,)
        )
    ]


def validate(root, registration):
    sealed = registration["sealed"]
    require(sealed.get("protocol") == 2, "historical v1 protocol is read-only")
    require(
        sealed["scoring_revision"] == scoring_revision(),
        "scoring implementation changed",
    )
    require(frame(root, sealed["plan"]) == sealed["units"], "task inputs changed")
    if "study" in sealed:
        from .study import freeze

        require(freeze(root, sealed["plan"]) == sealed["study"], "study inputs changed")


def reserve(root, pid, retry=False):
    root, folder, _ = workspace(root)
    with ledger(root) as (db, append):
        plan, old = read(db, pid)
        validate(root, plan)
        require(not old, "trial closed")
        prior = bookings(db, pid)
        if prior and not retry:
            return prior[-1]
        previous = None
        if retry:
            require(
                prior and len(prior) <= plan["sealed"]["plan"].get("max_retries", 0),
                "retry unavailable",
            )
            cases, attempts, _, pending = reconcile(root, plan, prior)
            require(not pending, "pending attempts")
            keys = [
                key
                for key, a in attempts.items()
                if a["status"] in ("failed", "timeout")
                and not a["critical"]
                and not a["scope_violation"]
            ]
            require(keys, "no retryable arms")
            previous = cases[-1]["head"]
        else:
            keys = [(uid, arm) for uid in plan["sealed"]["units"] for arm in ARMS]
        ids = {}
        for uid, arm in keys:
            ids.setdefault(uid, {})[arm] = uuid.uuid4().hex
        run_id = uuid.uuid4().hex
        runs = folder / "runs"
        require(
            runs.resolve() == runs and not (runs / run_id).exists(),
            "invalid judge destination",
        )
        row = dict(
            type="reservation",
            plan_id=pid,
            round=len(prior),
            run_id=run_id,
            run=(runs / run_id).relative_to(root).as_posix(),
            reserved=time.time(),
            ids=ids,
            previous_head=previous,
        )
        append(row)
        return row


def reconcile(root, registration, rounds):
    cases = []
    totals = {}
    history = []
    pending = []
    for i, r in enumerate(rounds):
        expected = {(uid, arm) for uid, arms in r["ids"].items() for arm in arms}
        path = root / r["run"]
        if not path.exists():
            pending.extend(sorted(expected))
            require(i == len(rounds) - 1, "missing prior round")
            continue
        require(inside(root, r["run"]) == path, "redirected evidence")
        file = inside(path, "events.jsonl")
        head = digest(file.read_bytes())
        if i + 1 < len(rounds):
            require(head == rounds[i + 1]["previous_head"], "prior round changed")
        case = dict(run=r["run"], run_id=r["run_id"], head=head)
        cases.append(case)
        outcomes = collect(root, dict(registration, reservation=r), [case])
        pending.extend(sorted(expected - set(outcomes)))
        for key, a in sorted(outcomes.items()):
            history.append(a)
            if key in totals:
                before = totals[key]
                require(
                    before["status"] in ("failed", "timeout"),
                    "cannot replace completed outcome",
                )
                a = dict(
                    a,
                    tokens=a["tokens"] + before["tokens"],
                    ms=a["ms"] + before["ms"],
                    critical=a["critical"] or before["critical"],
                    scope_violation=a["scope_violation"] or before["scope_violation"],
                )
            totals[key] = a
    return cases, totals, history, pending


def close(root, pid, *, preview=False, submitted=None):
    root, _, _ = workspace(root)
    with ledger(root, readonly=preview) as (db, append):
        plan, old = read(db, pid)
        validate(root, plan)
        rounds = bookings(db, pid)
        require(rounds, "reserve first")
        cases, attempts, history, pending = reconcile(root, plan, rounds)
        if submitted is not None:
            require(
                sorted(submitted, key=encode) == sorted(cases, key=encode),
                "unexpected or missing runs",
            )
        report = summarize(plan, attempts)
        spec = plan["sealed"]["plan"]
        remaining = [
            dict(
                id=k[0],
                arm=k[1],
                tokens=spec["tokens"] - v["tokens"],
                ms=spec["time_ms"] - v["ms"],
            )
            for k, v in sorted(attempts.items())
        ]
        report.update(
            protocol=2,
            rounds=len(rounds),
            charged_attempts=len(history),
            pending=[list(k) for k in pending],
        )
        if "study" in plan["sealed"]:
            report["study"] = {
                arm: {
                    k: sum(a["study"].get(k, 0) for a in history if a["arm"] == arm)
                    for k in (
                        "preparation_ms",
                        "search_ms",
                        "stale",
                        "citations",
                        "negative_hit",
                        *(
                            (
                                "failed_context",
                                "incident_context",
                                "displaced",
                                "retrieval_tokens",
                                "repeated_approach",
                                "usage_missing",
                                "model_tokens",
                                "tool_tokens",
                                "microusd",
                            )
                            if plan["sealed"]["plan"]["recall"]
                            in ("signature+fts+failed", "signature+fts+incidents")
                            else ()
                        ),
                    )
                }
                for arm in ARMS
            }
        if (
            spec["recall"] in ("signature+fts+failed", "signature+fts+incidents")
            and "study" in spec
        ):
            summary = report["study"]
            report["efficiency_claim"] = False
            exposure = (
                "incident_context"
                if spec["recall"] == "signature+fts+incidents"
                else "failed_context"
            )
            if not summary["recall"][exposure] and report["review_candidate"]:
                report.update(review_candidate=False, verdict="INCONCLUSIVE")
        if pending:
            report.update(
                verified=False,
                review_candidate=False,
                verdict="INCONCLUSIVE" if report["verdict"] != "BLOCKED" else "BLOCKED",
            )
        receipt = dict(
            type="decision",
            plan_id=pid,
            cases=cases,
            attempts=[attempts[k] for k in sorted(attempts)],
            history=history,
            report=report,
        )
        if old:
            require(
                all(old[k] == v for k, v in receipt.items()),
                "changed evidence or scoring",
            )
        if preview:
            return dict(
                protocol=2,
                live="pending" if pending else "verified",
                closed=bool(old),
                remaining=remaining,
                pending=report["pending"],
                dispositions=report["dispositions"],
                cost=report["cost"],
                failed_checks=["scope_or_budget_or_critical"]
                if report["verdict"] == "BLOCKED"
                else [],
            )
        if not old:
            append(receipt)
        return report


def preview(root, pid, submitted=None):
    state = explain(root, pid)
    if state["protocol"] == 1:
        return dict(
            protocol=1,
            live="legacy",
            historical_verdict=state["historical_verdict"],
            review_candidate=False,
        )
    if not state["reservations"]:
        return dict(protocol=2, live="unreserved", closed=False)
    try:
        return close(root, pid, preview=True, submitted=submitted)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        reason = str(exc)
        # A worker can stop after claiming its directory or writing RUN_START.
        # Keep every unclosed arm visible without accepting partial evidence.
        if not state["decision"] and (
            reason in {"missing start", "incomplete"}
            or isinstance(exc, FileNotFoundError)
        ):
            last = state["reservations"][-1]
            run = Path(root) / last["run"]
            if run.is_dir() and (
                reason in {"missing start", "incomplete"}
                or not (run / "events.jsonl").exists()
                or not (run / "manifest.json").exists()
            ):
                return dict(
                    protocol=2,
                    live="pending",
                    closed=False,
                    failed_checks=["unfinished_run"],
                    pending=[
                        [uid, arm] for uid, arms in last["ids"].items() for arm in arms
                    ],
                )
        known = {
            "duplicate or unrelated result",
            "unexpected or missing runs",
            "invalid budget event",
            "unreserved attempt",
            "incomplete costs",
            "task inputs changed",
            "prior round changed",
            "study inputs changed",
            "changed evidence or scoring",
            "scoring implementation changed",
            "old or repeated run",
            "missing prior round",
            "snapshot changed",
        }
        return dict(
            protocol=2,
            live="invalid",
            closed=bool(state["decision"]),
            failed_checks=[
                reason.replace(" ", "_") if reason in known else type(exc).__name__
            ],
            ok=False,
        )


def decide(root, pid, cases=None):
    """Explicit v2 finalization. Supplied locators are assertions, never selectors."""
    return close(root, pid, submitted=cases)


def judge(root, pid):
    """Open the reserved directory exactly once. A crash leaves an observable gap."""
    from ..blackbox.recorder import Recorder

    state = explain(root, pid)
    require(
        state["protocol"] == 2 and state["reservations"] and not state["decision"],
        "open reservation required",
    )
    r = state["reservations"][-1]
    root = Path(root).resolve()
    folder = root / r["run"]
    require(folder.resolve() == folder, "redirected evidence")
    folder.mkdir(parents=True, exist_ok=False)
    return Recorder.open(folder, run_id=r["run_id"], agent="trial-judge"), dict(
        state["registration"], reservation=r
    )


def record_arm(
    recorder,
    registration,
    task_id,
    arm,
    *,
    status,
    success,
    critical,
    scope_violation,
    tokens,
    ms,
):
    """Emit one judged outcome into an existing Black Box Recorder run."""
    require(
        arm in ARMS
        and status in DISPOSITIONS
        and all(type(b) is bool for b in (success, critical, scope_violation))
        and integer(tokens)
        and integer(ms)
        and (status == "complete" or not success),
        "invalid arm",
    )
    require(recorder.run_id == registration["reservation"]["run_id"], "wrong judge run")
    binding = bindings(registration, task_id, arm)
    result = dict(
        binding,
        status=status,
        success=success,
        critical=critical,
        scope_violation=scope_violation,
    )
    ref = recorder.blob(encode(result))
    meta = dict(
        plan_id=registration["plan_id"],
        id=task_id,
        arm=arm,
        attempt_id=registration["reservation"]["ids"][task_id][arm],
    )
    for unit, amount in (("tokens", tokens), ("ms", ms)):
        recorder.record(
            EventKind.BUDGET,
            dict(meta=meta, unit=unit, amount=amount, kind="trial"),
            actor=Actor.JUDGE,
        )
    return recorder.record(
        EventKind.EVAL_RESULT,
        dict(meta, suite="paired-trial-v2"),
        refs=[ref],
        actor=Actor.JUDGE,
    )
