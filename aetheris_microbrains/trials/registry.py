"""Sealed fixed-horizon plans and recoverable local trial receipts."""

from collections import Counter
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from ..core.runtime_paths import file_lock
from ..evidence_snapshot import Actor, EventKind, inside, snapshot

ARMS = ("baseline", "recall")
DISPOSITIONS = ("complete", "failed", "timeout", "stale", "unsupported")
SCORER = "paired-family-v1"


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
    """Pin the decision implementation as well as the human-readable protocol."""
    from ..recall import benchmark

    return digest(
        encode([digest(Path(f).read_bytes()) for f in (__file__, benchmark.__file__)])
    )


def frame(root, plan):
    require(
        set(plan)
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
    require(isinstance(plan["tasks"], list) and plan["tasks"], "empty plan")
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
    else:
        require(row["type"] == "decision", "unknown receipt")
        db.execute("INSERT INTO decisions VALUES(?,?)", (plan_id, body))
        for a in row["attempts"]:
            db.execute(
                "INSERT INTO attempts VALUES(?,?,?,?)",
                (plan_id, a["id"], a["arm"], a["event_hash"]),
            )


@contextmanager
def ledger(root):
    root, folder, identity = workspace(root)
    file = folder / "trials.db"
    with (
        file_lock(file),
        closing(sqlite3.connect(file.as_uri() + "?mode=rwc", uri=True)) as db,
        db,
    ):
        receipts = folder / "receipts"
        receipts.mkdir(exist_ok=True)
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
                "SELECT (SELECT count(*) FROM plans)+(SELECT count(*) FROM decisions)"
            ).fetchone()[0],
            "missing receipt",
        )
        for table in ("attempts", "decisions", "samples", "plans"):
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
        pid = digest(encode(sealed))
        existing = db.execute(
            "SELECT id FROM plans WHERE name=?", (plan["name"],)
        ).fetchone()
        require(not existing or existing[0] == pid, "plan already frozen")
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
    with ledger(root) as (db, _):
        plan, decision = read(db, pid)
        return dict(registration=plan, decision=decision)


def bindings(registration, task_id, arm):
    sealed = registration["sealed"]
    spec = sealed["plan"]
    unit = sealed["units"][task_id]
    return dict(
        plan_id=registration["plan_id"],
        manifest=sealed["manifest"],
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
            require(
                events[0].ts >= registration["registered"]
                and events[0].run_id == case["run_id"]
                and case["run_id"] not in runs,
                "old or repeated run",
            )
            runs.add(case["run_id"])
            charges = {}
            reported = set()
            for e in events:
                if e.kind == EventKind.RUN_END:
                    require(e.payload["status"] == "completed", "failed evidence run")
                if e.kind == EventKind.MODEL_RESPONSE:
                    raise ValueError("use a dedicated judge run")
                if e.kind not in (EventKind.EVAL_RESULT, EventKind.BUDGET):
                    continue
                require(
                    e.actor == Actor.JUDGE and e.ts >= registration["registered"],
                    "invalid judge",
                )
                data = e.payload
                meta = data["meta"] if e.kind == EventKind.BUDGET else data
                key = (meta["id"], meta["arm"])
                require(
                    key[0] in registration["sealed"]["units"] and key[1] in ARMS,
                    "unexpected arm",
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
                    and data["suite"] == "paired-trial-v1",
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


def decide(root, pid, cases):
    root, _, _ = workspace(root)
    with ledger(root) as (db, append):
        registration, old = read(db, pid)
        cases = sorted(cases, key=encode)
        require(not old or cases == old["cases"], "already decided")
        sealed = registration["sealed"]
        require(
            sealed["scoring_revision"] == scoring_revision(),
            "scoring implementation changed",
        )
        require(frame(root, sealed["plan"]) == sealed["units"], "task inputs changed")
        attempts = collect(root, registration, cases)
        report = summarize(registration, attempts)
        receipt = dict(
            type="decision",
            plan_id=pid,
            cases=cases,
            attempts=[attempts[k] for k in sorted(attempts)],
            report=report,
        )
        if old:
            require(
                all(old[k] == v for k, v in receipt.items()),
                "changed evidence or scoring",
            )
        else:
            append(receipt)
        return report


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
    binding = bindings(registration, task_id, arm)
    result = dict(
        binding,
        status=status,
        success=success,
        critical=critical,
        scope_violation=scope_violation,
    )
    ref = recorder.blob(encode(result))
    meta = dict(plan_id=registration["plan_id"], id=task_id, arm=arm)
    for unit, amount in (("tokens", tokens), ("ms", ms)):
        recorder.record(
            EventKind.BUDGET,
            dict(meta=meta, unit=unit, amount=amount, kind="trial"),
            actor=Actor.JUDGE,
        )
    return recorder.record(
        EventKind.EVAL_RESULT,
        dict(meta, suite="paired-trial-v1"),
        refs=[ref],
        actor=Actor.JUDGE,
    )
