"""Commands under aetheris lab trial."""

import argparse
import json
from pathlib import Path
import sqlite3


def register(actions):
    sub = actions.add_parser(
        "trial", help="Offline fixed-horizon evaluation"
    ).add_subparsers(dest="operation", required=True)
    for op in ("register", "explain", "rebuild", "prioritize", "sweep", "rehearse"):
        parser = sub.add_parser(op)
        parser.add_argument("--workspace", type=Path, default=argparse.SUPPRESS)
        if op == "register":
            parser.add_argument("--plan", type=Path, required=True)
            parser.add_argument("--release", action="store_true")
        if op in ("explain", "rehearse"):
            parser.add_argument("--plan-id", required=True)
        if op == "rehearse":
            parser.add_argument("--run", type=Path, required=True)
        if op in ("prioritize", "sweep"):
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
        if op == "explain":
            return registry.explain(root, args.plan_id)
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
