"""Explicit, read-only workspace diagnostics with no global ledger discovery."""

from collections import Counter
import importlib.util
import json
from pathlib import Path
import sqlite3


def overview(workspace, verify=False):
    from .trials import registry as reg
    from .recall import store

    root = Path(workspace).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("directory required")
    result = dict(
        verified_requested=verify,
        extras={
            name: importlib.util.find_spec(name) is not None
            for name in ("numpy", "mujoco", "pyarrow", "pydantic")
        },
        next_commands=[
            "aetheris lab trial migration-report --workspace .",
            "aetheris recall maintain --workspace .",
            "aetheris domains list --json",
        ],
    )
    errors = (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OSError,
        RuntimeError,
        ImportError,
        sqlite3.Error,
    )
    try:
        counts = Counter()
        historical = Counter()
        live = Counter()
        with reg.ledger(root, readonly=True) as (db, _):
            for (pid,) in db.execute("SELECT id FROM plans"):
                plan, decision = reg.read(db, pid)
                counts["closed" if decision else "open"] += 1
                if decision:
                    verdict = decision["report"]["verdict"]
                    historical[
                        verdict
                        if verdict in ("INCONCLUSIVE", "BLOCKED", "REVIEW")
                        else "other"
                    ] += 1
                if plan["sealed"].get("protocol", 1) == 1:
                    live["legacy"] += 1
                elif verify:
                    state = reg.preview(root, pid)
                    live[state["live"]] += 1
                    if state["live"] == "unreserved":
                        counts["missing"] += 2 * len(plan["sealed"]["units"])
                    counts["missing"] += len(state.get("pending", []))
                else:
                    live["unchecked"] += 1
        result["trials"] = dict(
            open=counts["open"],
            closed=counts["closed"],
            historical=dict(historical),
            live=dict(live),
            missing_arms=counts["missing"] if verify and not live["invalid"] else None,
        )
    except errors:
        result["trials"] = dict(reason="unreadable")
    try:
        _, path, identity = store.workspace(root)
        recall = dict(sources=0, stale_sources=None, expired=None)
        if path.exists():
            with store.connection(path, identity) as db:
                recall["sources"] = db.execute(
                    "SELECT count(*) FROM sources"
                ).fetchone()[0]
            if verify:
                recall.update(store.maintain(root))
        result["recall"] = recall
    except errors:
        result["recall"] = dict(reason="unavailable")
    result["domains"] = dict(reason="unchecked")
    if verify:
        from .core.domain_conformance import domain_inventory

        inventory = domain_inventory()
        result["domains"] = dict(
            total=inventory["total"],
            checks=dict(Counter(row["checks"] for row in inventory["domains"])),
        )
    return result


def display(args):
    try:
        report = overview(args.workspace, args.verify)
    except (OSError, ValueError, RuntimeError):
        print(json.dumps(dict(reason="invalid_workspace_or_checks")))
        return 2
    if args.json:
        print(json.dumps(report))
    else:
        for name, value in report.items():
            print(name, json.dumps(value))
    return int(any("reason" in report[k] for k in ("trials", "recall")))
