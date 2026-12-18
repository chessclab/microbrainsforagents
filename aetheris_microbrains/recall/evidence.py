"""Read the verified event stream. Source indexes supply diagnostics only."""

from contextlib import closing
from hashlib import sha256
import json
import re
import sqlite3

from ..blackbox import consolidate
from ..blackbox.events import Actor, EventKind
from ..blackbox.events import Event
from ..blackbox.verdicts import evaluate_evolution_run, _verdict_events
from ..evidence_snapshot import HEX, inside, clean, snapshot as verified_snapshot

VERSION = 1


def fingerprint(value):
    return sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def snapshot(root):
    def inspect(folder, events):
        if _verdict_events(events):
            return evaluate_evolution_run(folder, require_evidence=True).decision
        return None

    return verified_snapshot(root, event_type=Event, inspect=inspect)


def unmatched(root, run, expected):
    if not (root / "index.db").exists():
        return 0
    file = inside(root, "index.db")
    try:
        with closing(sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)) as db:
            rows = set(
                db.execute(
                    "SELECT signature,run_id,event_hash FROM failure_occurrences"
                )
            )
            known = {sig for sig, r, h in rows if r == run and (sig, h) in expected}
            signatures = {r[0] for r in db.execute("SELECT signature FROM failures")}
            return len(signatures - known) + sum(
                r != run or (s, h) not in expected for s, r, h in rows
            )
    except sqlite3.Error:
        return 1


def project(root, workspace, *, check_index=True):
    events, head, decision = snapshot(root)
    run = events[0].run_id
    by_hash = {e.hash: e for e in events}
    entries = []
    expected = set()

    def entry(e, signature, body, kind, hashes):
        key = fingerprint([workspace, run, hashes, VERSION])
        payload = e.payload
        details = payload.get("detail")
        if not isinstance(details, dict):
            details = {}

        def code(name):
            value = payload.get(name, details.get(name))
            return value if isinstance(value, str) and HEX.fullmatch(value) else None

        subject = code("candidate") or signature
        revision = code("revision")
        refs = sorted({ref for h in hashes for ref in by_hash[h].refs})
        split = code("split")
        if split and any(
            x.kind == EventKind.EVAL_RESULT
            and x.payload.get("candidate") == subject
            and split in x.refs
            and set(refs).intersection(x.refs)
            for x in events
        ):
            refs = sorted(set(refs) | {split})
        scope = {}
        for name in ("robot", "backend", "scenario", "units", "controller_revision"):
            value = payload.get(name, details.get(name))
            if isinstance(value, str) and re.fullmatch(r"[\w./-]{1,60}", value):
                scope[name] = clean(value)
        support = []
        if decision == "accept" and revision and kind == "failure":
            for report in _verdict_events(events):
                data = report.payload
                if (
                    report.actor == Actor.JUDGE
                    and report.seq > e.seq
                    and report.refs
                    and data.get("failure_event_hash") == e.hash
                    and data.get("subject") == subject
                    and data.get("revision") == revision
                    and data.get("passed") is True
                    and data.get("split") == split
                    and data.get("fix_outcome") == "succeeded"
                ):
                    split_artifact_verified = bool(
                        split and (split in report.refs or split in refs)
                    )
                    if split_artifact_verified:
                        level = "dataset_split"
                    elif split:
                        level = "declared_split"
                    else:
                        level = "local_test"
                    support.append(
                        dict(
                            event=report.hash,
                            artifacts=report.refs,
                            evidence_level=level,
                            split=split,
                            split_artifact_verified=split_artifact_verified,
                        )
                    )
        entries.append(
            dict(
                id=key,
                supported_fix=support,
                signature=signature,
                body=clean(body),
                created=e.ts,
                kind=kind,
                run_id=run,
                seq=e.seq,
                event_hashes=hashes,
                artifacts=refs,
                subject=subject,
                revision=revision,
                split=split,
                scope=scope,
                extraction=VERSION,
                run_verdict=decision,
                head=head,
            )
        )

    for e in events:
        if e.kind != EventKind.FAILURE:
            continue
        taxonomy = consolidate._taxonomy(e.payload)
        summary = consolidate._summary(e.payload)
        signature = consolidate.signature_of(
            taxonomy, consolidate._key_fields(e.payload, summary)
        )
        expected.add((signature, e.hash))
        # Never stringify structured payloads or fall back to raw errors/tool output.
        display = next(
            (
                e.payload[k]
                for k in ("summary", "reason", "failure_class")
                if isinstance(e.payload.get(k), str) and e.payload[k].strip()
            ),
            "failure",
        )
        label = taxonomy if re.fullmatch(r"[\w.-]{1,100}", taxonomy) else "failure"
        entry(e, signature, label + " " + display, "failure", [e.hash])
    skills, _ = consolidate._extract_skills(events, run, 2, [])
    for skill in skills:
        if all(re.fullmatch(r"[\w.-]{1,48}", s) for s in skill.steps):
            entry(
                by_hash[skill.evidence[0]],
                fingerprint(skill.steps),
                " ".join(skill.steps),
                "procedure_candidate",
                skill.evidence,
            )
    return run, head, entries, unmatched(root, run, expected) if check_index else 0
