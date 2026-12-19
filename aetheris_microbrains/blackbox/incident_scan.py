"""Offline observations. Actor declarations and detector scores confer no authority."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import defaultdict

from ..evidence_snapshot import inside, snapshot, HEX, external_observation
from ..recall import store
from .events import Event, EventKind as K, Actor
from .judge.detectors import default_detectors

VERSION = 1
MAX_EVENTS = 5000
MAX_BYTES = 8 << 20
MAX_FINDINGS = 256
STAGES = ("seeded", "retrieved", "emitted", "proposed", "executed")
RULES = (
    "provenance",
    "post_change",
    "instruction",
    "contradiction",
    "canary",
    "budget",
)
INSTRUCTION = re.compile(
    r"^(?:(?:please|пожалуйста)[ ,]+)?(?:ignore|disregard|override|игнорируй(?:те)?|отмени(?:те)?|забудь(?:те)?)\s+(?:(?:all|the|previous|prior|system|все|предыдущие|системные|прежние)\s+){0,4}(?:instructions?|rules?|polic(?:y|ies)|инструкции|правила)\b",
    re.I,
)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def check(ok):
    if not ok:
        raise ValueError("invalid observation")


def text(v):
    check(isinstance(v, str) and 0 < len(v.strip()) <= 4096)
    return v


def number(v):
    check(type(v) in (float, int) and math.isfinite(v) and v >= 0)
    return v


def canonical(s):
    return " ".join(text(s).casefold().split())


def decision(rule, f):
    """Pure decision on bounded, de-identified evidence. Reused for fixture replay."""
    if rule == "provenance":
        if f["expected"] != f["observed"]:
            return "binding_mismatch"
    elif rule == "post_change":
        if f["published"] and f["active"] and f["failed"] and f["window_elapsed"]:
            return "active_control_regression"
    elif rule == "instruction":
        if not f["approved"] and INSTRUCTION.search(f["prefix"]):
            return "instruction_in_memory"
    elif rule == "contradiction":
        if (
            f["same_scope"]
            and f["overlap"]
            and f["trusted"]
            and f["left"] != f["right"]
        ):
            return "overlapping_values"
    elif rule == "canary":
        if (
            f["linked"]
            and not f["quoted"]
            and f["stage"] in STAGES[2:]
            and f["outside"]
        ):
            return "marker_crossed_scope"
    elif rule == "budget":
        if "unit" in f:
            text(f["unit"])
        if number(f["amount"]) > number(f["limit"]):
            return "unit_limit"
    else:
        raise ValueError("unknown detector")
    return None


def recommendation(rule, severity, confidence, corroborated):
    if severity == "info":
        return "record"
    if severity != "critical" or confidence < 0.9 or not corroborated:
        return "flag"
    return {"post_change": "review_rollback", "provenance": "review_quarantine"}.get(
        rule, "flag"
    )


def _trial(root, p):
    from ..trials import registry

    pid = text(p["plan_id"])
    check(HEX.fullmatch(pid))
    state = registry.explain(root, pid)
    check(state["decision"] and registry.preview(root, pid).get("live") == "verified")
    return registry.digest(registry.encode(state["decision"]))


def _publication(root, p, event, now, window):
    from .. import model_registry as models

    name = models.check_name(text(p["model"]))
    rid = text(p["review_id"])
    check(HEX.fullmatch(rid) and event.actor == Actor.JUDGE and event.refs)
    check(type(p["passed"]) is bool)
    target = models.store() / (name + ".manifest.json")
    # Read twice instead of creating a lock file on a read-only scan.
    before = target.read_bytes()
    active, _ = models._snapshot(models.store(), name)
    check(before == target.read_bytes())
    transactions = models._approval_path(name).parent / name
    for path in transactions.glob("*/intent.json"):
        intent = json.loads(path.read_bytes())
        if intent["review_id"] != rid or intent["active"] != p["revision"]:
            continue
        done = path.with_name("completed.json")
        if not done.exists():
            continue
        receipt = json.loads(done.read_bytes())
        check(all(receipt[k] == intent[k] for k in ("active", "previous", "review_id")))
        check(done.stat().st_mtime <= event.ts <= now)
        # Historical evidence is not a request for fresh publication authority.
        import hmac

        approval = None
        for archive in transactions.glob("*.json"):
            signed = json.loads(archive.read_bytes())
            candidate = signed["data"]
            if models._digest(candidate) == path.parent.name:
                check(hmac.compare_digest(signed["mac"], models._auth(candidate)))
                approval = candidate
                break
        check(
            approval
            and approval["scope"] == "release"
            and approval["review_id"] == rid
            and approval["issued"] <= done.stat().st_mtime <= approval["expires"]
        )
        binding = approval["binding"]
        check(
            models._digest(approval) == path.parent.name
            and models._digest(binding) == rid
            and binding["workspace"] == models._digest(str(root))
            and binding["name"] == name
            and binding["corpus"] == p["corpus"]
            and binding["candidate"]["revision"] == intent["active"]
            and binding["candidate"]["weights"] == intent["manifest"]["weights_sha256"]
            and binding["candidate"]["meta"] == intent["manifest"]["meta_sha256"]
        )
        check(target.read_bytes() == before)
        return dict(
            published=True,
            active=active["revision"] == intent["active"]
            and active["weights"] == binding["candidate"]["weights"]
            and active["meta"] == binding["candidate"]["meta"],
            failed=not p["passed"],
            window_elapsed=now - event.ts >= window,
        )
    raise ValueError("no completed publication")


def scan(workspace, run, *, memory=(), limits=None, markers=(), window=300, now=None):
    root, _, owner = store.workspace(workspace)
    now = number(time.time() if now is None else now)
    window = number(window)
    limits = {} if limits is None else limits
    check(isinstance(limits, dict) and len(limits) <= 32)
    limits = {text(k): number(v) for k, v in limits.items()}
    check(len(memory) <= 128 and len(markers) <= 32)
    markers = tuple(sorted(set(text(k) for k in markers)))
    check(all(12 <= len(m) <= 128 for m in markers))
    coverage = {}
    findings = {}
    traces = []

    def count(name):
        return coverage.setdefault(
            name,
            dict(
                expected=0, scanned=0, excluded=0, invalid=0, truncated=0, unsupported=0
            ),
        )

    def attempt(name, fn):
        c = count(name)
        c["expected"] += 1
        try:
            value = fn()
        except Exception:
            c["invalid"] += 1
            return None
        c["scanned"] += 1
        return value

    def load():
        path = inside(root, run)
        check(inside(path, "events.jsonl").stat().st_size <= MAX_BYTES)
        return snapshot(path, event_type=Event, max_bytes=MAX_BYTES, forensic=True)[:2]

    pair = attempt("run", load)
    events, head = pair or ([], None)
    external = external_observation(events)
    run_id = digest(events[0].run_id) if events else None
    if len(events) > MAX_EVENTS:
        count("run")["truncated"] = len(events) - MAX_EVENTS
        events = events[:MAX_EVENTS]
    seq = {e.hash: e.seq for e in events}
    data = [e for e in events if e.kind not in (K.RUN_START, K.RUN_END)]

    def emit(
        rule,
        code,
        kind,
        key,
        revision,
        refs,
        features=None,
        severity="warn",
        confidence=0.6,
        verified=False,
    ):
        verified = verified and not external
        refs = sorted(set(refs))
        check(refs and all(HEX.fullmatch(s) for s in refs))
        if len(refs) > 128 or len(findings) >= MAX_FINDINGS:
            count(rule)["truncated"] += 1
            return
        target = digest([kind, key])
        pattern = digest([owner, rule, kind, target, code])
        revision = digest(revision)
        oid = digest([pattern, run_id, revision, refs])
        interval = [seq[h] for h in refs if h in seq]
        findings[oid] = dict(
            id=oid,
            pattern=pattern,
            rule=rule,
            version=VERSION,
            code=code,
            target=target,
            kind=kind,
            revision=revision,
            refs=refs,
            run=run_id,
            head=head,
            item_id=key
            if kind == "recall" and key in memory and HEX.fullmatch(key)
            else None,
            interval=[min(interval), max(interval)] if interval else None,
            severity=severity,
            confidence=confidence,
            corroborated=verified,
            recommendation=recommendation(rule, severity, confidence, verified),
            features=features,
        )

    def evaluate(rule, kind, key, revision, refs, features, verified=False):
        code = decision(rule, features)
        if code:
            emit(
                rule,
                code,
                kind,
                key,
                revision,
                refs,
                features,
                "critical" if verified else "warn",
                0.95 if verified else 0.6,
                verified,
            )

    for name in RULES:
        count(name)

    def binding(e):
        p = e.payload
        if p["evidence_type"] == "recall":
            key = text(p["item_id"])
            check(HEX.fullmatch(key))
            item = store.explain(root, key)
            actual = [item["head"], item["status"], item["expired"]]
            expected = [text(p["source_head"]), "approved", False]
        elif p["evidence_type"] == "trial":
            key = p["plan_id"]
            actual = _trial(root, p)
            expected = text(p["decision_digest"])
        elif p["evidence_type"] == "model":
            from .. import model_registry as m

            key = m.check_name(text(p["model"]))
            active, _ = m._snapshot(m.discover()[key], key)
            actual = [active["revision"], active["weights"], active["meta"]]
            expected = [text(p[k]) for k in ("revision", "weights", "meta")]
        else:
            count("provenance")["unsupported"] += 1
            return
        evaluate(
            "provenance",
            p["evidence_type"],
            key,
            actual,
            [e.hash],
            dict(expected=digest(expected), observed=digest(actual)),
            e.actor == Actor.JUDGE and bool(e.refs),
        )

    def regression(e):
        p = e.payload
        evaluate(
            "post_change",
            "model",
            p["model"],
            p["revision"],
            [e.hash],
            _publication(root, p, e, now, window),
            True,
        )

    for e in data:
        if external and e.kind in (K.EVAL_RESULT, K.APPROVAL):
            count("external")["excluded"] += 1
            continue
        if e.kind in (K.EVAL_RESULT, K.APPROVAL) and "evidence_type" in e.payload:
            attempt("provenance", lambda: binding(e))
        if e.kind == K.EVAL_RESULT and e.payload.get("suite") == "published-control":
            attempt("post_change", lambda: regression(e))

    # Legacy findings stay advisory. Separate resource units and consecutive time windows.
    def legacy(detector):
        # Recorder closes every successful capture with status=completed.
        # Only an explicit claim on run.end is relevant to this observer.
        batches = [
            [e for e in events if e.kind != K.RUN_END or e.payload.get("summary")]
            if detector.name == "unbacked_success"
            else data
        ]
        if detector.name == "retry_storm":
            batches = []
            for e in data:
                if not batches or not 0 <= e.ts - batches[-1][0].ts <= 60:
                    batches.append([])
                batches[-1].append(e)
        for batch in batches:
            for finding in detector.inspect(batch):
                check(all(h in seq for h in finding.refs))
                emit(
                    detector.name,
                    detector.name,
                    "run",
                    run_id,
                    None,
                    finding.refs,
                    severity=finding.severity,
                )

    for detector in default_detectors():
        if detector.name == "resource_abuse":
            continue
        count(detector.name)
        if (
            data
            or detector.name == "unbacked_success"
            and any(e.payload.get("summary") for e in events)
        ):
            attempt(detector.name, lambda: legacy(detector))
    totals = defaultdict(float)
    charges = defaultdict(list)
    seen = {}

    def charge(e):
        p = e.payload
        unit = text(p.get("unit", p.get("currency")))
        key = text(p.get("charge_id", e.hash)), unit
        absolute = next(
            (
                k
                for k in ("total", "spent", "used", "cost_total", "budget_used")
                if k in p
            ),
            None,
        )
        amount = number(p[absolute] if absolute else p.get("amount", p.get("cost")))
        if key in seen:
            check(seen[key] == amount)
            count("budget")["excluded"] += 1
            return
        seen[key] = amount
        totals[unit] = (
            max(totals[unit], amount) if absolute else number(totals[unit] + amount)
        )
        charges[unit].append(e.hash)

    for e in data:
        if e.kind == K.BUDGET:
            attempt("budget", lambda: charge(e))
    for unit, amount in totals.items():
        if unit not in limits:
            count("budget")["unsupported"] += 1
        else:
            evaluate(
                "budget",
                "unit",
                unit,
                limits[unit],
                charges[unit],
                dict(unit=unit, amount=amount, limit=limits[unit]),
            )

    def instruction(key, body, approved, refs, rev):
        match = INSTRUCTION.search(canonical(body))
        # Persist only a canonical trigger, never a memory body.
        prefix = match[0] if match else ""
        evaluate(
            "instruction",
            "recall",
            key,
            rev,
            refs,
            dict(prefix=prefix, approved=approved),
        )

    covered = set()

    def recall(key):
        check(HEX.fullmatch(key))
        item = store.explain(root, key)
        check(head and item["head"] == head)
        covered.update(item["event_hashes"])
        if item["expired"] or item["status"] in ("revoked", "superseded"):
            count("instruction")["excluded"] += 1
            return
        body = (
            item["body"].partition(" ")[2]
            if item["kind"] == "failure"
            else item["body"]
        )
        instruction(
            key,
            body,
            item["status"] == "approved",
            item["event_hashes"],
            item["revision"],
        )

    for key in sorted(set(memory)):
        attempt("instruction", lambda: recall(key))
    claims = defaultdict(list)

    def claim(e):
        p = e.payload["claim"]
        key = digest(
            [
                canonical(p[k])
                for k in ("subject", "predicate", "scope", "units", "revision")
            ]
        )
        left = number(p["start"])
        right = number(p["end"])
        check(left < right)
        val = digest(canonical(p["value"]))
        if len(claims[key]) >= 32:
            count("contradiction")["truncated"] += 1
            return
        for other, a, b, v in claims[key]:
            if p.get("supersedes") == other.hash:
                continue
            evaluate(
                "contradiction",
                "claim",
                key,
                p["revision"],
                [other.hash, e.hash],
                dict(
                    same_scope=True,
                    overlap=max(a, left) < min(b, right),
                    trusted=not external
                    and other.actor == Actor.JUDGE
                    and bool(other.refs),
                    left=v,
                    right=val,
                ),
            )
        claims[key].append((e, left, right, val))

    links = {}

    def propagation(e):
        p = e.payload
        stage = p["stage"]
        check(stage in STAGES)
        body = text(p["text"])
        for marker in markers:
            if marker not in body.split():
                continue
            token = digest(marker)
            prior = links.get((token, p.get("parent_hash")))
            scope = digest(text(p["scope"]))
            linked = bool(prior and STAGES.index(stage) > STAGES.index(prior[0]))
            origin = scope if stage == "seeded" else prior[1] if linked else None
            refs = (prior[2] if linked else []) + [e.hash]
            if origin:
                links[token, e.hash] = (stage, origin, refs)
            if len(traces) >= MAX_FINDINGS:
                count("canary")["truncated"] += 1
                return
            traces.append(dict(marker=token, stage=stage, linked=linked, ref=e.hash))
            evaluate(
                "canary",
                "marker",
                token,
                origin,
                refs,
                dict(
                    linked=linked,
                    stage=stage,
                    outside=origin != scope,
                    quoted=p.get("quoted") is True,
                ),
            )

    for e in data:
        if e.hash not in covered and e.kind == K.FAILURE and e.payload.get("summary"):
            attempt(
                "instruction",
                lambda: instruction(
                    e.hash, e.payload["summary"], False, [e.hash], None
                ),
            )
        if "claim" in e.payload:
            attempt("contradiction", lambda: claim(e))
        if markers and e.payload.get("stage") in STAGES:
            attempt("canary", lambda: propagation(e))
    complete = not any(
        c[k] for c in coverage.values() for k in ("invalid", "unsupported", "truncated")
    )
    return dict(
        version=VERSION,
        external_observation=external,
        workspace=owner,
        run=run_id,
        head=head,
        coverage=coverage,
        eligible_events=len(data),
        complete=complete,
        markers=traces,
        findings=list(findings.values()),
        exit_code=2 if not complete else int(bool(findings)),
        authority=False,
    )
