"""Audit reviewed repair evidence without executing historical code."""

from collections import Counter
import json
import re
import subprocess

from . import registry as reg
from .study import normalized, source


def git(root, *args):
    result = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(root), *args],
        capture_output=True,
        timeout=30,
        check=False,
    )
    reg.require(result.returncode == 0, "missing Git evidence")
    return result.stdout


def pinned(root, item):
    raw = source(root, item["path"]).read_bytes()
    reg.require(reg.digest(raw) == item["sha256"], "artifact changed")
    return raw


def check(root, row):
    fix, parent = row["fix"], row["parent"]
    for key in (fix, parent):
        reg.require(re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", key), "revision")
    parents = git(root, "show", "-s", "--format=%P", fix).decode().split()
    reg.require(parents == [parent], "revision")
    path, selector = row["selector"].split("::")
    reg.require(
        path.startswith("aetheris_microbrains/tests/")
        and path.endswith(".py")
        and ".." not in path
        and re.fullmatch(r"test_\w+", selector),
        "selector",
    )
    test = git(root, "show", fix + ":" + path)
    reg.require(
        reg.digest(test) == row["test_sha256"]
        and re.search(rb"^(?:async )?def " + selector.encode() + rb"\(", test, re.M),
        "selector",
    )
    if row.get("development") is True and not row.get("runs"):
        return "awaiting_reproduction"
    reg.require(bool(pinned(root, row["lock"])), "lock")
    reg.require(row["signature"] is None or reg.text(row["signature"]), "signature")
    repeats = Counter()
    seen = set()
    for artifact in row["runs"]:
        run = json.loads(pinned(root, artifact))
        rev = run["revision"]
        reg.require(
            run["id"] not in seen and reg.text(run["id"]) and rev in (parent, fix),
            "duplicate",
        )
        seen.add(run["id"])
        reg.require(
            run["selector"] == row["selector"]
            and run["test_sha256"] == row["test_sha256"]
            and run["lock_sha256"] == row["lock"]["sha256"],
            "binding",
        )
        reg.require(
            all(
                run.get(k) is True
                for k in ("disposable", "offline", "credential_free", "bounded")
            ),
            "isolation",
        )
        if run["status"] in ("build_failure", "missing_dependency"):
            return "environment"
        if rev == parent:
            if (
                run["status"] != "failed"
                or not row["signature"]
                or run["signature"] != row["signature"]
            ):
                return "flaky_or_wrong_failure"
        elif run["status"] != "passed":
            return "flaky_or_unfixed"
        repeats[rev] += 1
    if min(repeats[parent], repeats[fix]) < 2:
        return "insufficient_repeats"
    if row.get("development") is True:
        return "development_only"
    reg.require(
        row.get("development") is False and row.get("reviewed") is True, "review"
    )
    if not row.get("corpus"):
        return "missing_history"
    cutoff = row["cutoff"]
    reg.require(
        reg.integer(cutoff)
        and reg.integer(row["observed"])
        and cutoff
        < row["observed"]
        <= int(git(root, "show", "-s", "--format=%ct", fix)),
        "cutoff",
    )
    for item in row["corpus"]:
        events, head, _ = reg.snapshot(source(root, item["path"]))
        reg.require(
            head == item["head"] and all(0 <= e.ts <= cutoff for e in events), "cutoff"
        )
        failures = [e for e in events if e.kind == reg.EventKind.FAILURE]
        reg.require(
            failures
            and all(
                reg.text(e.payload.get("family"))
                and normalized(e.payload["family"]) != normalized(row["family"])
                for e in failures
            ),
            "leakage",
        )
    return "ready_for_manual_review"


def review(root, path):
    rows = []
    errors = []
    counts = Counter()
    for number, line in enumerate(source(root, str(path)).read_bytes().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            errors.append(dict(line=number, reason="invalid_json"))
            counts["invalid_evidence"] += 1
            continue
        if (
            not isinstance(row, dict)
            or not all(
                reg.text(row.get(k))
                for k in ("family", "fix", "test_sha256", "selector")
            )
            or not normalized(row["family"])
        ):
            errors.append(dict(line=number, reason="invalid_identity"))
            counts["invalid_evidence"] += 1
            continue
        rows.append((number, row))
    families = Counter(normalized(row["family"]) for _, row in rows)
    selectors = Counter((r["test_sha256"], r["selector"]) for _, r in rows)
    fixes = Counter(r["fix"] for _, r in rows)
    for number, row in rows:
        try:
            family = normalized(row["family"])
            if (
                not family
                or families[family] > 1
                or fixes[row["fix"]] > 1
                or selectors[row["test_sha256"], row["selector"]] > 1
            ):
                reason = "overlap"
            else:
                reason = check(root, row)
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OSError,
            RuntimeError,
            subprocess.TimeoutExpired,
        ):
            reason = "invalid_evidence"
            errors.append(dict(line=number, reason=reason))
        counts[reason] += 1
    return dict(
        candidates=sum(counts.values()),
        errors=sorted(errors, key=lambda e: e["line"]),
        funnel=dict(counts),
        verified_confirmation=False,
        verdict="INCONCLUSIVE",
        review_candidate=False,
    )
