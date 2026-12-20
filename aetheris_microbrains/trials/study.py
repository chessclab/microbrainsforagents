"""Local paired repair studies on explicitly reviewed, disposable fixtures."""

from difflib import SequenceMatcher
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time

from . import registry as reg
from .registry import require, inside, digest, encode
from ..recall import store


def source(root, path):
    require(reg.text(path) and not Path(path).is_absolute(), "relative input required")
    return inside(root, path)


def normalized(value):
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


INCIDENT_ARM = "signature+fts+incidents"
HISTORY_ARMS = ("signature+fts+failed", INCIDENT_ARM)


def annotations(root, cutoff, heads):
    from ..blackbox.incident_store import read, effective

    rows, _, _ = read(root, cutoff=cutoff)
    return {
        key: dict(
            rule=row["rule"],
            head=row["head"],
            refs=row["refs"],
            reviewed=row["confirmed_at"],
            review_delay_s=row["review_delay_s"],
            operator=row["reviewer"],
            reason=row["reason"],
        )
        for key, row in sorted(rows.items())
        if row["head"] in heads
        and row["last"] <= cutoff
        and effective(row, at=cutoff) == "confirmed"
        and row["rule"]
        in (
            "provenance",
            "post_change",
            "instruction",
            "canary",
            "contradiction",
            "retry_storm",
            "budget",
        )
    }


def freeze(root, plan):
    """Pin inputs, tests and source heads independently. No execution here."""
    config = plan["study"]
    if plan["recall"] in HISTORY_ARMS and plan["lane"] != "development":
        require("family_test" in plan, "confirmation requires fixed allocation")
    require(
        set(config) == {"solver", "cases", "corpus"} and config["corpus"],
        "invalid study",
    )
    require(
        (plan["baseline"], plan["recall"])
        in (
            ("signature+substring", "signature+fts"),
            ("signature+fts", "signature+fts+failed"),
            ("signature+fts", INCIDENT_ARM),
        ),
        "unknown study arms",
    )
    require(
        set(config["cases"]) == {t["id"] for t in plan["tasks"]}, "task set mismatch"
    )
    solver = digest(source(root, config["solver"]).read_bytes())
    inputs = {}
    families = {normalized(t["family"]) for t in plan["tasks"]}
    require(
        len(families) == len({t["family"] for t in plan["tasks"]}),
        "ambiguous family labels",
    )
    queries = {}
    for task in plan["tasks"]:
        uid = task["id"]
        c = config["cases"][uid]
        require(
            set(c) == {"test", "files", "observed", "signature", "negative"}
            and c["files"]
            and reg.integer(c["observed"])
            and c["observed"] > plan["cutoff"]
            and c["observed"] <= time.time()
            and type(c["negative"]) is bool
            and (
                c["signature"] is None or re.fullmatch("[a-f0-9]{64}", c["signature"])
            ),
            "invalid case",
        )
        query = source(root, task["path"]).read_text(encoding="utf8").strip()
        require(0 < len(query) <= 512, "invalid task query")
        key = normalized(query)
        require(
            key
            and all(
                other == task["family"]
                or SequenceMatcher(None, key, q, autojunk=False).ratio() < 0.90
                for q, other in queries.items()
            ),
            "overlapping task families",
        )
        queries[key] = task["family"]
        files = {}
        for name, path in c["files"].items():
            require(
                re.fullmatch(r"[a-zA-Z0-9_-]+\.py", name)
                and name not in ("solver.py", "check.py"),
                "invalid fixture filename",
            )
            files[name] = digest(source(root, path).read_bytes())
        test = digest(source(root, c["test"]).read_bytes())
        require(test not in files.values() and test != solver, "withheld test leaked")
        inputs[uid] = dict(test=test, files=files)
    failures = 0
    heads = {}
    for path in config["corpus"]:
        folder = source(root, path)
        events, head, _ = reg.snapshot(folder)
        require(
            head not in heads.values()
            and all(0 <= e.ts <= plan["cutoff"] for e in events),
            "duplicate or future source",
        )
        for e in events:
            if e.kind == reg.EventKind.FAILURE:
                failures += 1
                family = e.payload.get("family")
                summary = e.payload.get("summary", "")
                require(
                    reg.text(family)
                    and normalized(family) not in families
                    and reg.text(summary)
                    and all(
                        SequenceMatcher(
                            None, normalized(summary), q, autojunk=False
                        ).ratio()
                        < 0.90
                        for q in queries
                    ),
                    "same family or ambiguous source",
                )
        heads[path] = head
    require(failures, "no historical failures")
    from ..recall import ranking, evidence

    revision = digest(
        encode(
            [
                digest(Path(f).read_bytes())
                for f in (__file__, store.__file__, ranking.__file__, evidence.__file__)
            ]
        )
    )
    frozen = dict(
        solver=solver, inputs=inputs, heads=heads, runner=revision, python=sys.version
    )
    if plan["recall"] == INCIDENT_ARM:
        frozen["incidents"] = annotations(root, plan["cutoff"], set(heads.values()))
        require(frozen["incidents"], "no confirmed incidents before cutoff")
    return frozen


def read_checked(root, path, want):
    raw = source(root, path).read_bytes()
    require(digest(raw) == want, "input changed")
    return raw


def execute_script(folder, name, deadline):
    env = {
        k: os.environ[k] for k in ("SystemRoot", "WINDIR", "PATH") if k in os.environ
    }
    env.update(
        TEMP=str(folder),
        TMP=str(folder),
        TMPDIR=str(folder),
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return subprocess.run(
        [sys.executable, "-s", "-S", "-B", name],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        timeout=max(0.001, deadline - time.monotonic()),
        check=False,
    ).returncode


def failed_history(events):
    """Only explicit judge failures with a pinned artifact and a categorical approach."""
    failures = set()
    for e in events:
        if e.kind == reg.EventKind.FAILURE:
            failures.add(e.hash)
        if (
            e.kind != reg.EventKind.EVAL_RESULT
            or e.actor != reg.Actor.JUDGE
            or not e.refs
        ):
            continue
        d = e.payload
        key = d.get("failure_event_hash")
        category = d.get("approach")
        if (
            isinstance(key, str)
            and key in failures
            and d.get("passed") is False
            and d.get("fix_outcome") == "failed"
            and isinstance(category, str)
            and re.fullmatch(r"[a-z][a-z0-9_]{0,39}", category)
        ):
            yield (
                key,
                dict(
                    id=e.hash,
                    signature=key,
                    status="failed",
                    approach=category,
                    body=f"Prior unsuccessful approach: {category}",
                ),
            )


def augment(result, history, budget):
    from ..recall.ranking import pack

    hits = result["hits"]
    extra = [
        item for hit in hits for h in hit["event_hashes"] for item in history.get(h, ())
    ]
    if not extra:
        return result, 0, 0
    packed = pack(extra[:1] + hits, budget)
    selected = {h["id"] for h in packed["hits"]}
    return (
        dict(result, **packed),
        int(extra[0]["id"] in selected),
        sum(hit["id"] not in selected for hit in hits),
    )


def _preflight(spec, tokens, elapsed):
    from ..blackbox.budget_guard import BudgetGuard, BudgetPolicy
    from ..blackbox.budget import BudgetLedger
    from ..blackbox.store import Index
    from contextlib import closing

    with closing(Index(":memory:")) as index:
        guard = BudgetGuard(
            BudgetLedger(index),
            BudgetPolicy(max_tokens=spec["tokens"], max_wall_s=spec["time_ms"] / 1000),
        )
        require(
            guard.check("attempt", next_tokens=tokens, next_wall_s=elapsed).allowed,
            "over budget",
        )


def _usage(path, matched):
    """Optional instrumented solver report. Third party spend remains unverified."""
    import json

    if not path.exists():
        return dict(usage_missing=1)
    require(not path.is_symlink() and path.stat().st_size <= 65536, "invalid usage")
    usage = json.loads(path.read_bytes())
    require(
        isinstance(usage, dict)
        and set(usage) == {"approach", "events"}
        and isinstance(usage["approach"], str)
        and re.fullmatch(r"[a-z][a-z0-9_]{0,39}", usage["approach"])
        and isinstance(usage["events"], list),
        "invalid usage",
    )
    seen = set()
    totals = dict(model_tokens=0, tool_tokens=0, microusd=0)
    for event in usage["events"]:
        require(
            isinstance(event, dict)
            and set(event) == {"id", *totals}
            and reg.text(event["id"])
            and event["id"] not in seen
            and all(reg.integer(event[k]) for k in totals),
            "invalid charge",
        )
        seen.add(event["id"])
        for k in totals:
            totals[k] += event[k]
    return dict(
        totals, usage_missing=0, repeated_approach=int(usage["approach"] in matched)
    )


def attempt(root, registration, task, arm):
    sealed = registration["sealed"]
    spec = sealed["plan"]
    cfg = spec["study"]
    frozen = sealed["study"]
    uid = task["id"]
    case = cfg["cases"][uid]
    pins = frozen["inputs"][uid]
    query = (
        read_checked(root, task["path"], sealed["units"][uid]["artifact"])
        .decode("utf8")
        .strip()
    )
    started = time.monotonic()
    deadline = started + spec["time_ms"] / 1000
    tokens = 0
    success = critical = scope = False
    status = "complete"
    telemetry = (
        {"usage_missing": 1, "retrieval_tokens": 0}
        if spec["recall"] in HISTORY_ARMS
        else {}
    )
    try:
        with tempfile.TemporaryDirectory() as temp:
            bench = Path(temp).resolve()
            history = {}
            past = {}
            experiment = spec["recall"] in HISTORY_ARMS
            # Copy only the pinned evidence, never labels, live DB files or future sources.
            for i, (path, head) in enumerate(sorted(frozen["heads"].items())):
                raw = source(root, path)

                def copy(folder, events):
                    if experiment:
                        for key, item in failed_history(events):
                            past.setdefault(key, []).append(item)
                    if spec["recall"] == INCIDENT_ARM:
                        for incident, row in frozen["incidents"].items():
                            if head == row["head"]:
                                for ref in row["refs"]:
                                    history.setdefault(ref, []).append(
                                        dict(
                                            id=incident,
                                            signature=ref,
                                            status="reviewed",
                                            approach=row["rule"],
                                            body="Operator confirmed incident category "
                                            + row["rule"],
                                        )
                                    )
                    elif experiment:
                        history.update(past)
                    target = bench / str(i)
                    target.mkdir()
                    (target / "manifest.json").write_bytes(
                        encode(dict(run_id=events[0].run_id))
                    )
                    for part in folder.rglob("*"):
                        if part.is_file():
                            dest = target / part.relative_to(folder)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(part.read_bytes())

                _, actual, _ = reg.snapshot(raw, inspect=copy)
                require(actual == head, "changed corpus")
                stats = store.index(bench, str(i))
                require(stats["verified"] and not stats.get("reason"), "invalid source")
            search_start = time.monotonic()
            result = store.search(
                bench,
                query,
                tokens=spec["tokens"],
                signature=case["signature"],
                lexical="substring" if arm == "baseline" and not experiment else "fts",
            )
            matched = {
                item["approach"]
                for hit in result["hits"]
                for key in hit["event_hashes"]
                for item in past.get(key, ())
            }
            added = displaced = 0
            if experiment and arm == "recall":
                result, added, displaced = augment(result, history, spec["tokens"])
            tokens = result["estimated_tokens"]
            telemetry = dict(
                search_ms=round(1000 * (time.monotonic() - search_start), 3),
                preparation_ms=round(1000 * (search_start - started), 3),
                stale=result["invalid"],
                citations=len(result["hits"]),
                negative_hit=bool(case["negative"] and result["hits"]),
            )
            if experiment:
                require("usage.json" not in case["files"], "reserved solver report")
                telemetry.update(
                    **(
                        {"incident_context": added}
                        if spec["recall"] == INCIDENT_ARM
                        else {"failed_context": added}
                    ),
                    displaced=displaced,
                    usage_missing=1,
                    retrieval_tokens=tokens,
                )
            with tempfile.TemporaryDirectory() as scratch:
                work = Path(scratch).resolve()
                for name, path in case["files"].items():
                    (work / name).write_bytes(
                        read_checked(root, path, pins["files"][name])
                    )
                with tempfile.TemporaryDirectory() as original:
                    broken = Path(original)
                    for name in case["files"]:
                        (broken / name).write_bytes((work / name).read_bytes())
                    (broken / "check.py").write_bytes(
                        read_checked(root, case["test"], pins["test"])
                    )
                    require(
                        execute_script(broken, "check.py", deadline) == 1,
                        "failure did not reproduce",
                    )
                (work / "solver.py").write_bytes(
                    read_checked(root, cfg["solver"], frozen["solver"])
                )
                (work / "request.json").write_bytes(
                    encode(
                        dict(query=query, context=result["context"], seed=task["seed"])
                    )
                )
                if experiment:
                    _preflight(spec, tokens, time.monotonic() - started)
                original_names = {p.name for p in work.iterdir()}
                exit_code = execute_script(work, "solver.py", deadline)
                if experiment:
                    usage = work / "usage.json"
                    if usage.exists():
                        original_names.add("usage.json")
                    telemetry.update(_usage(usage, matched))
                    tokens += telemetry.get("model_tokens", 0) + telemetry.get(
                        "tool_tokens", 0
                    )
                scope = original_names != {p.name for p in work.iterdir()} or any(
                    p.is_symlink() for p in work.iterdir()
                )
                if exit_code != 0 or scope:
                    status = "failed"
                else:
                    # Fresh test directory. Only the proposed source files cross this boundary.
                    with tempfile.TemporaryDirectory() as heldout:
                        tests = Path(heldout)
                        for name in case["files"]:
                            (tests / name).write_bytes(inside(work, name).read_bytes())
                        (tests / "check.py").write_bytes(
                            read_checked(root, case["test"], pins["test"])
                        )
                        code = execute_script(tests, "check.py", deadline)
                        success = code == 0
                        critical = code == 2
                        scope = code == 3
                        if code not in (0, 1, 2, 3):
                            status = "failed"
    except subprocess.TimeoutExpired:
        status = "timeout"
    except (ValueError, OSError, RuntimeError, reg.sqlite3.Error):
        status = "failed"
    ms = round(1000 * (time.monotonic() - started))
    return dict(
        success=success,
        status=status,
        critical=critical,
        scope_violation=scope,
        tokens=tokens,
        ms=ms,
    ), telemetry


def run_study(root, pid, *, execute=False):
    state = reg.explain(root, pid)
    registration = state["registration"]
    reg.validate(root, registration)
    sealed = registration["sealed"]
    require("study" in sealed, "no study bound")
    if not execute:
        return dict(
            dry_run=True,
            tasks=len(sealed["units"]),
            families=len({u["family"] for u in sealed["units"].values()}),
            sources=len(sealed["study"]["heads"]),
        )
    rec, registered = reg.judge(root, pid)
    with rec:
        for uid, arms in registered["reservation"]["ids"].items():
            order = sorted(arms)
            random.Random(pid + uid).shuffle(order)
            for arm in order:
                outcome, telemetry = attempt(
                    root, registered, sealed["units"][uid], arm
                )
                rec.note(
                    "study costs", id=uid, arm=arm, attempt_id=arms[arm], **telemetry
                )
                reg.record_arm(rec, registered, uid, arm, **outcome)
    return reg.preview(root, pid)


def mine(root, out):
    """Read Git objects only. A candidate is never confirmation evidence."""

    def git(*args):
        process = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(root), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=60,
            encoding="utf8",
            errors="replace",
        )
        require(process.returncode == 0, "cannot inspect Git history")
        return process.stdout.strip()

    require(
        Path(git("rev-parse", "--show-toplevel")).resolve() == root,
        "select repository root",
    )
    require(
        not out.is_absolute() and (root / out).parent.resolve().is_relative_to(root),
        "invalid output",
    )
    head = git("rev-parse", "HEAD")
    rows = []
    for line in git(
        "log",
        "--no-merges",
        "--format=%H %P %ct %T",
        "--extended-regexp",
        "--regexp-ignore-case",
        "--grep=^fix[( :]",
        head,
    ).splitlines():
        fields = line.split()
        if len(fields) != 4:
            continue
        fix, parent, stamp, tree = fields
        paths = git(
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--name-only",
            "--diff-filter=AM",
            parent,
            fix,
            "--",
            "aetheris_microbrains",
        ).splitlines()
        tests = [p for p in paths if "/tests/" in p and p.endswith(".py")]
        sources = [p for p in paths if "/tests/" not in p and p.endswith(".py")]
        if not sources or not tests:
            continue
        evidence = []
        for path in tests:
            patch = git(
                "diff", "--no-ext-diff", "--no-textconv", "-U0", parent, fix, "--", path
            )
            selectors = re.findall(r"^\+(?:async )?def (test_\w+)\(", patch, re.M)
            evidence.append(
                dict(
                    path=path,
                    blob=git("rev-parse", fix + ":" + path),
                    selectors=[path + "::" + s for s in selectors],
                )
            )
        rows.append(
            dict(
                head=head,
                fix=fix,
                tree=tree,
                parent=parent,
                parent_tree=git("rev-parse", parent + "^{tree}"),
                committed_at=int(stamp),
                sources=sources,
                tests=evidence,
                eligible=False,
                reason="requires_reproduction_family_and_dated_history_review",
            )
        )
    with (root / out).open("xb") as stream:
        for row in rows:
            stream.write(encode(row) + b"\n")
    return dict(head=head, candidates=len(rows), eligible=0)
