"""Explicit local recall operations. No workspace discovery."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

from . import benchmark, store


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aetheris recall")
    sub = parser.add_subparsers(dest="op", required=True)
    for name in (
        "index",
        "search",
        "batch",
        "explain",
        "review",
        "maintain",
        "benchmark",
        "trial",
    ):
        p = sub.add_parser(name)
        p.add_argument("--workspace", type=Path, required=True)
        if name == "index":
            p.add_argument("--run", type=Path, required=True)
            p.add_argument("--dry-run", action="store_true")
        if name == "trial":
            p.add_argument("--plan-id")
        if name in ("benchmark", "trial"):
            p.add_argument("--cases", type=Path, required=True)
        if name == "batch":
            p.add_argument("--query", action="append", required=True)
        if name in ("search", "benchmark", "batch"):
            p.add_argument("--tokens", type=int, default=400)
        if name == "search":
            p.add_argument("--query", required=True)
            p.add_argument("--limit", type=int, default=5)
            p.add_argument("--approved", action="store_true")
            for key in ("robot", "backend", "scenario", "units", "controller-revision"):
                p.add_argument("--" + key)
        if name in ("review", "explain"):
            p.add_argument("--id", required=True)
        if name == "review":
            p.add_argument(
                "--action",
                choices=("approved", "revoked", "verified", "superseded", "expire"),
                required=True,
            )
            p.add_argument("--until", type=float, help="expiry in Unix seconds")
            p.add_argument("--successor")
        if name == "maintain":
            group = p.add_mutually_exclusive_group()
            group.add_argument("--dry-run", action="store_true")
            group.add_argument("--apply", action="store_true")
    a = parser.parse_args(argv)
    try:
        root = a.workspace.resolve(strict=True)
        if a.op == "index":
            result = store.index(root, a.run, dry_run=a.dry_run)
        elif a.op == "batch":
            result = dict(results=store.batch_search(root, a.query, tokens=a.tokens))
        elif a.op == "search":
            scope = {
                k: getattr(a, k)
                for k in (
                    "robot",
                    "backend",
                    "scenario",
                    "units",
                    "controller_revision",
                )
                if getattr(a, k)
            }
            result = store.search(
                root,
                a.query,
                tokens=a.tokens,
                limit=a.limit,
                approved=a.approved,
                scope=scope,
            )
        elif a.op == "explain":
            result = store.explain(root, a.id)
        elif a.op == "review":
            result = store.review(
                root, a.id, a.action, until=a.until, successor=a.successor
            )
        elif a.op == "maintain":
            result = store.maintain(root, apply=a.apply)
        else:
            file = (root / a.cases).resolve(strict=True)
            if not file.is_relative_to(root):
                raise ValueError("outside workspace")
            rows = [
                json.loads(line)
                for line in file.read_text(encoding="utf8").splitlines()
                if line.strip()
            ]
            if a.op == "trial" and a.plan_id:
                from ..trials.registry import preview

                result = preview(root, a.plan_id, rows)
            else:
                result = (
                    benchmark.replay(rows, a.tokens)
                    if a.op == "benchmark"
                    else benchmark.paired(rows)
                )
        print(json.dumps(result, allow_nan=False))
        return 1 if result.get("reason") or result.get("ok") is False else 0
    except ImportError:
        print(
            "Install aetheris-microbrains[recall] to verify Black Box records.",
            file=sys.stderr,
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        sqlite3.Error,
        OverflowError,
        AttributeError,
    ) as exc:
        print(f"Recall {a.op} rejected ({type(exc).__name__})", file=sys.stderr)
    return 2
