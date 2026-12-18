"""Commands under aetheris lab trial."""

import argparse
import json
from pathlib import Path
import sqlite3


def register(actions):
    sub = actions.add_parser(
        "trial", help="Offline fixed-horizon evaluation"
    ).add_subparsers(dest="operation", required=True)
    for op in (
        "register",
        "reserve",
        "preview",
        "finalize",
        "migration-report",
        "explain",
        "rebuild",
        "prioritize",
        "sweep",
        "rehearse",
        "study",
        "mine",
        "review-cases",
    ):
        parser = sub.add_parser(op)
        parser.add_argument("--workspace", type=Path, default=argparse.SUPPRESS)
        if op == "register":
            parser.add_argument("--plan", type=Path, required=True)
            parser.add_argument("--release", action="store_true")
        if op == "mine":
            parser.add_argument("--out", type=Path, required=True)
        if op == "reserve":
            parser.add_argument("--retry", action="store_true")
        if op == "explain":
            parser.add_argument("--verify", action="store_true")
        if op == "study":
            parser.add_argument("--execute-reviewed-tests", action="store_true")
        if op in ("explain", "rehearse", "reserve", "preview", "finalize", "study"):
            parser.add_argument("--plan-id", required=True)
        if op == "rehearse":
            parser.add_argument("--run", type=Path, required=True)
        if op in ("prioritize", "sweep", "review-cases"):
            parser.add_argument("--cases", type=Path, required=True)
        if op == "sweep":
            parser.add_argument("--tokens", nargs="+", type=int, required=True)


def run(args):
    from . import registry, analysis

    if not args.workspace:
        raise ValueError("specify --workspace")
    root = args.workspace.resolve(strict=True)
    op = args.operation
    try:
        if op == "register":
            plan = json.loads(registry.inside(root, args.plan).read_bytes())
            return registry.register(root, plan, release=args.release)
        if op == "mine":
            from .study import mine
            return mine(root, args.out)
        if op == "review-cases":
            from .review import review
            return review(root,args.cases)
        if op == "migration-report":
            with registry.ledger(root, readonly=True) as (db, _):
                return {
                    "dry_run": True,
                    "plans": [
                        dict(
                            plan_id=pid,
                            protocol=json.loads(body)["sealed"].get("protocol", 1),
                        )
                        for pid, body in db.execute("SELECT id,body FROM plans")
                    ],
                }
        if op == "study":
            from .study import run_study

            return run_study(root, args.plan_id, execute=args.execute_reviewed_tests)
        if op == "reserve":
            return registry.reserve(root, args.plan_id, args.retry)
        if op == "preview":
            return registry.preview(root, args.plan_id)
        if op == "finalize":
            return registry.decide(root, args.plan_id)
        if op == "explain":
            state = registry.explain(root, args.plan_id)
            if args.verify:
                state["live"] = registry.preview(root, args.plan_id)
            return state
        if op == "rehearse":
            return analysis.rehearse(root, args.plan_id, args.run)
        if op == "rebuild":
            with registry.ledger(root) as (db, _):
                return dict(
                    plans=db.execute("SELECT COUNT(*) FROM plans").fetchone()[0],
                    decisions=db.execute("SELECT COUNT(*) FROM decisions").fetchone()[
                        0
                    ],
                )
        raw = registry.inside(root, args.cases).read_bytes()
        if op == "prioritize":
            return analysis.priorities(json.loads(raw))
        return analysis.sweep(raw, args.tokens)
    except (sqlite3.Error, RuntimeError, OverflowError, AttributeError) as exc:
        raise ValueError("trial operation rejected") from exc
