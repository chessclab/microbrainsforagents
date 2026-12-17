"""Opt-in post-failure measurement. No prompts, outputs or user paths in observations."""

import inspect
import json
import os
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from . import experience, model_registry, r30, r31_stats
from .core.runtime_paths import get_state_dir

DOMAIN = "error_diagnosis"
NAME = r30.DOMAINS[DOMAIN]
SHADOW_PROTOCOL_VERSION = "r31_shadow_protocol_v1"
BASELINE = dict(
    syntax="syntax_error",
    timeout="timeout",
    permission="permission",
    not_found="missing_file",
    test_failure="assertion",
)


_CLASSIFIER_SIG_CACHE = (None, None)


def baseline_reference():
    """Bind trial window reference to baseline table, OutcomeClassifier implementation, and inference/protocol versions."""
    from .core.lifecycle_engine import OutcomeClassifier

    global _CLASSIFIER_SIG_CACHE
    key = (OutcomeClassifier, inspect.getsource)
    cached_key, classifier_sig = _CLASSIFIER_SIG_CACHE
    if cached_key != key:
        try:
            classifier_sig = inspect.getsource(OutcomeClassifier)
        except (OSError, TypeError):
            classifier_sig = repr(sorted(getattr(OutcomeClassifier, "__dict__", {}).keys()))
        _CLASSIFIER_SIG_CACHE = (key, classifier_sig)
    return r30.digest(
        [BASELINE, classifier_sig, r30.VERSION, r31_stats.WINDOW, SHADOW_PROTOCOL_VERSION]
    )


def trial_identity(revision, trial):
    """Return the immutable identifier for one started shadow trial."""
    if not isinstance(trial, dict):
        return ""
    tid = trial.get("id")
    if isinstance(tid, str) and tid:
        return tid
    meta = {k: v for k, v in trial.items() if k != "digest"}
    return r30.digest([revision, meta])


def make_trial(revision, opened):
    trial = dict(
        id=uuid.uuid4().hex,
        start=opened,
        end=opened + r31_stats.WINDOW,
        reference=baseline_reference(),
    )
    trial["plan_id"] = r30.digest([revision, trial["reference"], opened, trial["end"], "r31-cluster-v1"])
    trial["digest"] = r30.digest([revision, trial])
    return trial


def matches_trial(trial):
    """Eligibility is separate from historical snapshot integrity."""
    return bool(trial) and trial.get("reference") == baseline_reference()


def marker(workspace):
    root = os.path.normcase(str(Path(workspace).resolve()))
    return get_state_dir() / "r30" / (r30.digest(root) + ".json")


def load_snapshot(path):
    return validate_snapshot(json.loads(path.read_bytes()))


def validate_snapshot(model):
    """Validate a freshly decoded snapshot, consuming its metadata in place."""
    trial = model.pop("trial", None)
    revision = model.pop("revision")
    if revision != r30.VERSION + "-" + r30.digest(model)[:20]:
        raise ValueError("Invalid shadow revision")
    if trial is not None:
        if not isinstance(trial, dict):
            raise ValueError("Invalid shadow review window")
        checksum = trial.pop("digest", None)
        if checksum != r30.digest([revision, trial]):
            raise ValueError("Invalid shadow review window")
        if trial["end"] != trial["start"] + r31_stats.WINDOW:
            raise ValueError("Invalid shadow review duration")
    model["revision"] = revision
    return model, trial


def start(workspace):
    if not Path(workspace).is_dir():
        raise ValueError("Expected a workspace directory")
    if model_registry.retired(NAME):
        raise ValueError("Specialist retired")
    report, model = r30.tournament(DOMAIN, r30.dataset(), with_test=False)
    if report["architectures"][report["selected"]]["selection"]["utility"] <= 0:
        raise ValueError("No candidate beat abstaining on the selection split")
    target = marker(workspace)
    if target.is_file():
        previous, trial = load_snapshot(target)
        if previous["revision"] == model["revision"] and matches_trial(trial):
            return status(workspace)
    model["trial"] = make_trial(model["revision"], time.time())
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix("." + uuid.uuid4().hex)
    try:
        temp.write_text(json.dumps(model, ensure_ascii=True), encoding="utf8")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return status(workspace)


def status(workspace):
    path = marker(workspace)
    if not path.is_file():
        return dict(enabled=False)
    model, trial = load_snapshot(path)
    return dict(
        trial=trial,
        enabled=not model_registry.retired(NAME)
        and model["revision"].startswith(r30.VERSION + "-"),
        architecture=model["architecture"],
        revision=model["revision"],
        advisory_only=True,
    )


def stop(workspace):
    marker(workspace).unlink(missing_ok=True)
    return dict(enabled=False)


def observe(payload, *, failure=False, counts=None):
    """Optional caller-owned Counter, scoped by the caller to one trial. No extra I/O."""
    disposition = _observe(payload, failure=failure)
    if counts is not None and disposition is not None:
        counts[disposition] = counts.get(disposition, 0) + 1


def _observe(payload, *, failure=False):
    """Called only for post-tool events. Errors here must never change hook outcomes."""
    failure_reason = "input_error"
    try:
        nested = payload.get("tool_response")
        response = nested if isinstance(nested, dict) else {}
        if not failure:
            failure = any(
                obj.get("is_error") is True
                or obj.get("success") is False
                or bool(obj.get("error"))
                or any(
                    type(obj.get(k)) is int and obj[k] != 0
                    for k in ("returncode", "exit_code", "exitCode")
                )
                for obj in (payload, response)
            )
        if not failure:
            return
        cwd = payload.get("cwd") or os.getcwd()
        if not isinstance(cwd, str) or not os.path.isabs(cwd) or cwd.startswith(("//", "\\\\")):
            return
        workspace = Path(cwd)
        path = marker(workspace)
        if not path.is_file() or model_registry.retired(NAME):
            return
        fields = [
            obj.get(key)
            for obj in (payload, response)
            for key in ("error_type", "error_message", "error", "stderr", "output")
        ]
        if isinstance(nested, str):
            fields.append(nested)
        text = "\n".join(f[:4096] for f in fields if isinstance(f, str) and f.strip())[:4096]
        if not text:
            return "empty"
        from .core.lifecycle_engine import OutcomeClassifier

        baseline = BASELINE.get(OutcomeClassifier.classify({"stderr": text})["category"])
        failure_reason = "snapshot_error"
        start_ns = time.perf_counter_ns()
        st_before = path.stat()
        model, trial = load_snapshot(path)
        revision = model["revision"]
        tid = trial_identity(revision, trial)
        if not matches_trial(trial):
            return "obsolete"
        failure_reason = "inference_error"
        prediction = r30.infer(model, text)
        elapsed = (time.perf_counter_ns() - start_ns) / 1e6
        sid = str(payload.get("session_id") or payload.get("sessionId") or "")
        call = payload.get("tool_use_id") or payload.get("call_id") or payload.get("tool_call_id")
        event = r30.digest([sid, str(call)])[:32] if call else uuid.uuid4().hex
        failure_reason = "storage_error"
        with experience.database(workspace, timeout=0.05) as db:
            if not path.is_file():
                return "stopped"
            st_now = path.stat()
            if (st_now.st_ino, st_now.st_mtime_ns, st_now.st_size) != (
                st_before.st_ino,
                st_before.st_mtime_ns,
                st_before.st_size,
            ):
                cur_model, cur_trial = load_snapshot(path)
                if trial_identity(cur_model["revision"], cur_trial) != tid or not matches_trial(cur_trial):
                    return "trial_changed"
            inserted = db.execute(
                """INSERT OR IGNORE INTO shadow_observations
              (event,ts,session,revision,architecture,prediction,reason,baseline,latency,trial_id)
              VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (
                    event,
                    time.time(),
                    r30.digest(sid) if sid else "",
                    revision,
                    model["architecture"],
                    prediction["prediction"],
                    prediction["reason"],
                    baseline,
                    elapsed,
                    tid,
                ),
            ).rowcount
        return "inserted" if inserted else "duplicate"
    except Exception as exc:
        # Keep payloads and filesystem paths out of logs even on failure.
        import logging

        logging.getLogger(__name__).debug("Diagnostic observation skipped (%s)", type(exc).__name__)
        return failure_reason


def confirm(workspace, event, label):
    """Only independent labels can turn pending observations into feedback."""
    if label != "unreviewable" and label not in r30.CHECKS and label not in r30.NEGATIVE:
        raise ValueError("Expected a diagnosis, unsupported, ambiguous or unreviewable")
    with experience.database(workspace) as db:
        updated = db.execute(
            "UPDATE shadow_observations SET truth=? WHERE event=? AND truth IS NULL", (label, event)
        )
        if updated.rowcount != 1:
            raise ValueError("Unknown or previously reviewed event")
        db.execute("INSERT INTO shadow_reviews VALUES(?,?)", (event, time.time()))
        if label == "unreviewable":
            return dict(event=event, outcome=label)
        pred, rev, ms, ts = db.execute(
            "SELECT prediction,revision,latency,ts FROM shadow_observations WHERE event=?", (event,)
        ).fetchone()
        outcome = "abstained" if pred is None else "confirmed" if pred == label else "wrong"
        experience.record(
            NAME,
            rev,
            outcome,
            DOMAIN,
            ms,
            workspace=workspace,
            event_id=event,
            connection=db,
            timestamp=ts,
        )
    return dict(event=event, outcome=outcome)


def report(workspace, since="30d", pending=False):
    cutoff = time.time() - experience.duration(since)
    with experience.database(workspace) as db:
        if pending:
            # Hide predictions until review to avoid anchoring human labels.
            return [
                dict(event=e, timestamp=ts)
                for e, ts in db.execute(
                    "SELECT event,ts FROM shadow_observations WHERE truth IS NULL AND ts>=? ORDER BY ts LIMIT 100",
                    (cutoff,),
                )
            ]
        rows = db.execute(
            """SELECT revision,architecture,prediction,reason,baseline,latency,truth,session
                           FROM shadow_observations WHERE ts>=?""",
            (cutoff,),
        ).fetchall()
    groups = defaultdict(list)
    for row in rows:
        groups[row[0]].append(row)
    summaries = []
    for rev, batch in groups.items():
        reviewed = [r for r in batch if r[6] not in (None, "unreviewable")]

        def metrics(column):
            return r30.evaluate(
                [
                    ((r[column], 1.0, r[3] if column == 2 else "NO_MAPPING"), r[6], "")
                    for r in reviewed
                ],
                0,
            )

        summaries.append(
            dict(
                revision=rev,
                architecture=batch[0][1],
                observations=len(batch),
                reviewed=len(reviewed),
                sessions=len({r[7] for r in reviewed if r[7]}),
                mean_inference_ms=sum(r[5] for r in batch) / len(batch),
                reasons=dict(Counter(r[3] for r in batch if r[3])),
                model=metrics(2),
                heuristic_baseline=metrics(4),
            )
        )
    return dict(observed=len(rows), pending=sum(r[6] is None for r in rows), revisions=summaries)


def field_review(workspace, active=None):
    active = active or status(workspace)
    trial = active.get("trial")
    if not active["enabled"] or not matches_trial(trial):
        return dict(
            status="UNVERIFIED",
            insufficient_for_promotion=True,
            failed_checks=["no_matching_trial"],
        )
    tid = trial_identity(active["revision"], trial)
    now = time.time()
    end = min(now, trial["end"])
    with experience.database(workspace) as db:
        records = db.execute(
            """SELECT session,prediction,baseline,truth,reviewed_at
            FROM shadow_observations LEFT JOIN shadow_reviews USING(event)
            WHERE revision=? AND trial_id=? AND ts>=? AND ts<? ORDER BY event""",
            (active["revision"], tid, trial["start"], end),
        ).fetchall()

    def labelled(row):
        return bool(row[3] and row[3] != "unreviewable" and row[4]
                    and trial["start"] <= row[4] < end)

    def coverage(group):
        total = len(group)
        reviewed = sum(map(labelled, group))
        return dict(total=total, reviewed=reviewed, fraction=reviewed / total if total else None)

    rows = [row[:4] for row in records if labelled(row)]
    funnel = dict(
        completeness="unknown", eligible_attempts=None, duplicates=None, skips=None,
        recorded=len(records), linked_sessions=len({r[0] for r in rows if r[0]}),
        paired_rows=sum(bool(r[0]) for r in rows),
        unreviewable=sum(r[3] == "unreviewable" and r[4] is not None and r[4] < end
                         for r in records),
        predicted=coverage([r for r in records if r[1] is not None]),
        abstained=coverage([r for r in records if r[1] is None]),
        disagreement=coverage([r for r in records if r[1] != r[2]]),
    )
    return dict(
        r31_stats.gate(rows, now >= trial["end"]),
        window=trial,
        funnel=funnel,
        observations=len(records),
        reviewed=len(rows),
        review_fraction=len(rows) / len(records) if records else None,
    )


def scorecard(workspace):
    """Legacy predictions cannot acquire the evaluation status of a new architecture."""
    reverse = {v: k for k, v in r30.DOMAINS.items()}
    active = status(workspace)
    field = field_review(workspace, active)
    evidence = report(workspace)["revisions"]
    current = next((r for r in evidence if r["revision"] == active.get("revision")), None)
    reviews = {(r["model"], r["revision"]) for r in experience.retirement_reviews(workspace)}
    result = []
    for name in sorted(model_registry.bundled_names()):
        meta, weights = model_registry.artifacts(model_registry.BUNDLED, name)
        info = json.loads(meta.read_bytes())
        revision = info.get("revision_id") or info["weights_sha256"]
        domain = reverse.get(name)
        status_name = "UNVERIFIED" if domain else "INTERNAL_ONLY"
        if model_registry.retired(name) or (name, revision) in reviews:
            status_name = "RETIRE_CANDIDATE"
        result.append(
            dict(
                name=name,
                domain=domain,
                revision=revision,
                status=status_name,
                bytes=weights.stat().st_size,
                retired=model_registry.retired(name),
            )
        )
    candidate = dict(active, **field)
    if current and active["enabled"]:
        m = field.get("metrics", current["model"])
        candidate["rolling_report"] = current
        if m["supported"] >= 30 and (m["accuracy"] < 0.4 or m["missed"] > 0.8 * m["supported"]):
            candidate["status"] = "RETIRE_CANDIDATE"
    # A field verdict can unlock further study, never activation or another domain.
    verified = candidate["status"] == "VERIFIED"
    return dict(
        research_gates=dict(
            r35="measure_repeated_use" if verified else "hold_for_field_evidence",
            r36="review_independent_routing_plan" if verified else "hold_for_field_evidence",
            automatic_activation=False,
        ),
        bundled=result,
        counts=dict(Counter(row["status"] for row in result)),
        diagnostic_shadow=candidate,
        automatic_retirement=False,
    )
