"""Local review receipts. Only explicit writes take the workspace file lock."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from ..core.runtime_paths import file_lock
from ..recall.store import workspace
from .incident_scan import check, digest, scan, text, VERSION

REVIEW = {
    "open": {"confirmed", "dismissed"},
    "reopened": {"confirmed", "dismissed"},
    "confirmed": {"resolved", "dismissed"},
    "resolved": {"reopened"},
    "dismissed": {"reopened"},
}
ACTIONS = {
    "none": {"recommended"},
    "recommended": {"applied", "failed"},
    "applied": {"reverted"},
    "failed": {"recommended"},
    "reverted": {"recommended"},
}


def paths(root):
    root, _, owner = workspace(root)
    folder = root / ".aetheris" / "incidents"
    db = folder / "index.db"
    receipts = folder / "receipts"
    for p in (
        db,
        receipts,
        folder / ".index.db.lock",
        folder / "index.db-journal",
        folder / "index.db-wal",
        folder / "index.db-shm",
    ):
        check(p.resolve() == p and not p.is_symlink())
    return owner, db, receipts


def read(root, *, cutoff=None):
    owner, _, folder = paths(root)
    chain = "0" * 64
    rows = {}
    files = sorted(folder.glob("*.json"))
    for i, path in enumerate(files):
        check(path.name == f"{i:012d}.json" and path.resolve() == path)
        receipt = json.loads(path.read_bytes())
        body = receipt["body"]
        check(
            body["workspace"] == owner
            and body["previous"] == chain
            and receipt["digest"] == digest(body)
        )
        chain = receipt["digest"]
        for change in body["changes"]:
            key = change["id"]
            if cutoff is not None and change["last"] > cutoff:
                continue
            prior = rows.get(key)
            if prior:
                check(change["pattern"] == prior["pattern"])
            rows[key] = change
    return rows, chain, len(files)


def _project(db, rows, head):
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS incidents(id TEXT PRIMARY KEY,pattern TEXT,state TEXT,head TEXT)"
        )
        conn.execute("DELETE FROM incidents")
        conn.executemany(
            "INSERT INTO incidents VALUES(?,?,?,?)",
            [(r["id"], r["pattern"], r["state"], head) for r in rows.values()],
        )


def _write(root, callback):
    # Resolve each parent only after creation. On Windows resolving a missing
    # child concurrently with mkdir can transiently return a different path.
    parent = Path(root).resolve(strict=True)
    for name in (".aetheris", "incidents", "receipts"):
        parent = parent / name
        parent.mkdir(exist_ok=True)
        check(parent.resolve(strict=True) == parent and not parent.is_symlink())
    owner, db, folder = paths(root)
    with file_lock(db, timeout_s=90):
        rows, head, n = read(root)
        changes = callback(rows)
        if changes:
            folder.mkdir(parents=True, exist_ok=True)
            body = dict(workspace=owner, previous=head, changes=changes, at=time.time())
            head = digest(body)
            target = folder / f"{n:012d}.json"
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
                handle.write(
                    json.dumps(dict(body=body, digest=head), allow_nan=False).encode()
                )
                handle.flush()
                os.fsync(handle.fileno())
            tmp = Path(handle.name)
            try:
                check(not target.exists())
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
            rows.update({c["id"]: c for c in changes})
        _project(db, rows, head)
        return dict(head=head, changed=len(changes), occurrences=len(rows))


def rebuild(root):
    return _write(root, lambda rows: [])


def record(root, run, **options):
    def collect(rows):
        report = scan(root, run, **options)
        check(report["complete"])
        closed = {
            r["pattern"]
            for r in rows.values()
            if r["state"] in ("resolved", "dismissed")
        }
        updates = []
        now = time.time()
        for finding in report["findings"]:
            old = rows.get(finding["id"])
            if old and all(old[k] == finding[k] for k in finding):
                continue
            state = "reopened" if old or finding["pattern"] in closed else "open"
            updates.append(
                dict(
                    finding,
                    scan_coverage=report["coverage"],
                    external_observation=report["external_observation"],
                    state=state,
                    action="none",
                    first=old["first"] if old else now,
                    last=now,
                    operator=None,
                    reason=None,
                    until=None,
                )
            )
        return updates

    return _write(root, collect)


def transition(root, key, status, operator, reason, *, run=None, until=None, **options):
    def change(rows):
        row = rows[key]
        row = dict(row, state=effective(row))
        now = time.time()
        if status in REVIEW:
            check(status in REVIEW[row["state"]])
            if status == "confirmed":
                check(run is not None)
                report = scan(root, run, **options)
                check(
                    report["complete"]
                    and not report["external_observation"]
                    and report["head"] == row["head"]
                    and any(
                        all(row[k] == v for k, v in finding.items())
                        for finding in report["findings"]
                    )
                )
            if status == "dismissed":
                check(until is not None and now < until <= now + 90 * 86400)
            else:
                check(until is None)
            row = dict(row, state=status, until=until)
            if status == "confirmed":
                row.update(
                    confirmed_at=now,
                    review_delay_s=now - row["first"],
                    reviewer=digest(text(operator)),
                )
        else:
            check(
                status in ACTIONS[row["action"]]
                and row["state"] == "confirmed"
                and until is None
            )
            row = dict(row, action=status)
        # Keep raw operator names and free-form notes out of the evidence projection.
        return [
            dict(
                row,
                operator=digest(text(operator)),
                reason=digest(text(reason)),
                last=now,
            )
        ]

    return _write(root, change)


def effective(row, *, at=None):
    now = time.time() if at is None else at
    if row["state"] == "dismissed" and (
        row["until"] <= now or row["version"] != VERSION
    ):
        return "reopened"
    return row["state"]


def summary(root, *, details=False):
    rows, head, _ = read(root)
    groups = {}
    for row in rows.values():
        groups.setdefault(row["pattern"], []).append(row)
    result = dict(
        head=head,
        patterns=len(groups),
        occurrences=len(rows),
        states=dict(Counter(effective(row) for row in rows.values())),
        runs=len({row["run"] for row in rows.values()}),
        review_delay_s=sum(r.get("review_delay_s", 0) for r in rows.values()),
        outstanding=sum(effective(r) in ("open", "reopened") for r in rows.values()),
        authority=False,
    )
    if details:
        result["items"] = [
            dict(
                {k: v for k, v in r.items() if k != "features"},
                state=effective(r),
                inspect="recall explain"
                if r.get("item_id")
                else "model publication"
                if r["kind"] == "model"
                else "blackbox incidents scan",
                recurrence=len(groups[r["pattern"]]),
                independent_runs=len({x["run"] for x in groups[r["pattern"]]}),
            )
            for r in rows.values()
        ]
    return result


def register(sub):
    parser = sub.add_parser("incidents", help="Review verified offline incidents")
    commands = parser.add_subparsers(dest="op", required=True)
    for op in (
        "scan",
        "record",
        "list",
        "rebuild",
        "confirm",
        "review",
        "export-case",
        "replay",
        "matrix",
    ):
        action = commands.add_parser(op)
        action.set_defaults(func=command)
        action.add_argument("--json", action="store_true", help="JSON is the default")
        if op not in ("matrix", "replay"):
            action.add_argument("--workspace", type=Path, required=True)
        if op in ("scan", "record", "confirm"):
            action.add_argument("--run", required=True)
            action.add_argument("--memory", action="append", default=[])
            action.add_argument("--marker", action="append", default=[])
            action.add_argument(
                "--limits", default="{}", help="JSON object of limits by unit"
            )
            action.add_argument("--window", type=float, default=300)
        if op in ("confirm", "review", "export-case"):
            action.add_argument("--id", required=True)
        if op in ("confirm", "review"):
            action.add_argument("--operator", required=True)
            action.add_argument("--reason", required=True)
        if op == "review":
            action.add_argument(
                "--status",
                required=True,
                choices=[
                    "resolved",
                    "reopened",
                    "dismissed",
                    "recommended",
                    "applied",
                    "failed",
                    "reverted",
                ],
            )
            action.add_argument("--until", type=float)
        if op == "replay":
            action.add_argument("--workspace", type=Path)
        if op in ("export-case", "replay"):
            action.add_argument("--run")
            action.add_argument("--case", type=Path, required=True)


def command(args):
    from pydantic.version import VERSION

    if tuple(map(int, VERSION.split(".")[:2])) < (2, 6):
        print(json.dumps({"complete": False, "error": "requires pydantic>=2.6"}))
        return 2
    from . import incident_cases as cases

    try:
        op = args.op
        root = getattr(args, "workspace", None)
        options = {}
        if op in ("scan", "record", "confirm"):
            options = dict(
                memory=args.memory,
                markers=args.marker,
                limits=json.loads(args.limits),
                window=args.window,
            )
        if op == "scan":
            result = scan(root, args.run, **options)
        elif op == "record":
            result = record(root, args.run, **options)
        elif op == "list":
            result = summary(root, details=True)
        elif op == "rebuild":
            result = rebuild(root)
        elif op == "confirm":
            result = transition(
                root,
                args.id,
                "confirmed",
                args.operator,
                args.reason,
                run=args.run,
                **options,
            )
        elif op == "review":
            result = transition(
                root, args.id, args.status, args.operator, args.reason, until=args.until
            )
        elif op == "export-case":
            result = cases.export(root, args.id, args.case, args.run)
        elif op == "replay":
            result = cases.replay_file(args.case, root, args.run)
        else:
            result = cases.matrix()
        print(json.dumps(result, allow_nan=False))
        return result.get("exit_code", int(result.get("passed") is False))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RuntimeError,
        ImportError,
        sqlite3.Error,
        OverflowError,
    ) as exc:
        print(
            json.dumps(dict(complete=False, reason=type(exc).__name__, authority=False))
        )
        return 2
