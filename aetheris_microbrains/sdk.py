"""Small, opt-in evaluation SDK. No prompts or labels are persisted."""

import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from typing import Protocol, Callable

from .core.runtime_paths import get_state_dir


def preflight(payload: dict, *, profile="strict", host="generic"):
    """Evaluate host tool calls with the same pre-execution path as MCP and the CLI."""
    from .hook import evaluate_hook_payload

    return evaluate_hook_payload(payload, profile=profile, host=host)


class MicroBrain(Protocol):
    name: str
    revision: str

    def predict(self, context: str) -> tuple[str | None, float]: ...

    def predict_with_revision(self, context: str) -> tuple[str | None, float, str]:
        label, confidence = self.predict(context)
        return label, confidence, self.revision

    def evaluate(self, examples, workspace=None):
        return evaluate(self, examples, workspace)

    def capabilities(self):
        score_type = getattr(self, "score_type", "probability")
        return dict(
            model=self.name,
            revision=self.revision,
            advisory_only=True,
            label_space=getattr(self, "label_space", None),
            score_type=score_type,
            calibrated=(score_type == "probability"),
        )

    def explain(self, context):
        label, confidence, used_revision = self.predict_with_revision(context)
        caps = self.capabilities()
        caps["revision"] = used_revision
        caps["configured_revision"] = self.revision
        caps.update(prediction=label, confidence=confidence, abstained=label is None)
        return caps


@dataclass
class Adapter(MicroBrain):
    """Wrap a local rule, associative memory or external predictor explicitly."""

    name: str
    revision: str
    predictor: Callable
    label_space: str
    score_type: str = "probability"

    def predict(self, context):
        return self.predictor(context)


@dataclass
class Specialist(MicroBrain):
    name: str
    revision: str = ""
    label_space: str = ""
    score_type: str = "probability"

    def __post_init__(self):
        from . import model_registry as registry

        name = registry.check_name(self.name)
        sources = registry.discover()
        if name not in sources and "neuro_" + name in sources:
            name = "neuro_" + name
        if name in sources:
            self.name = name
            data = json.loads(registry.artifacts(sources[name], name)[0].read_bytes())
            self.revision = data.get("revision_id") or data.get("weights_sha256") or ""
            self.label_space = self.label_space or data.get("label_space") or name

    def predict_with_revision(self, context):
        from .tools.microbrain import microbrain_consult

        result = microbrain_consult(text=context, domain=self.name)
        if not result.get("success"):
            raise ValueError(result.get("error") or "Consultation failed")
        used_revision = result.get("revision") or "unversioned"
        expert = result["expert_prediction"]
        return (
            None if result["abstained"] else expert["predicted_token"],
            expert["confidence"],
            used_revision,
        )

    def predict(self, context):
        label, confidence, _ = self.predict_with_revision(context)
        return label, confidence


def ledger(workspace=None, *, timeout=5.0):
    base = get_state_dir()
    if workspace:
        key = sha256(str(Path(workspace).resolve()).encode()).hexdigest()
        base = base / "workspaces" / key
    base.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(base / "performance.sqlite", timeout=timeout)
    db.execute("""CREATE TABLE IF NOT EXISTS runs (
        model TEXT, revision TEXT, dataset TEXT, metrics TEXT,
        created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return db


def runs(workspace=None):
    db = ledger(workspace)
    try:
        return [
            dict(json.loads(row[0]), created=row[1])
            for row in db.execute("SELECT metrics,created FROM runs ORDER BY rowid DESC LIMIT 500")
        ]
    finally:
        db.close()


def _predict_step(brain: MicroBrain, text: str) -> tuple[str | None, float, str]:
    fn = getattr(brain, "predict_with_revision", None)
    if callable(fn):
        return fn(text)
    label, confidence = brain.predict(text)
    return label, confidence, brain.revision


def _measure(brain: MicroBrain, examples):
    """Measure exact match, treating abstentions as missed examples."""
    if not examples:
        raise ValueError("Empty evaluation set")
    dataset = sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest()
    score_type = getattr(brain, "score_type", "probability")
    calibrated = score_type == "probability"
    correct = abstentions = 0
    elapsed = []
    errors = Counter()
    actual, predicted, hits = Counter(), Counter(), Counter()
    revision = None
    for index, row in enumerate(examples, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object at example {index}")
        text, label = row.get("text"), row.get("label")
        if not isinstance(text, str) or not isinstance(label, str):
            raise ValueError(f"Expected text and label strings at example {index}")
        start = perf_counter_ns()
        value, confidence, step_revision = _predict_step(brain, text)
        actual[label] += 1
        elapsed.append((perf_counter_ns() - start) / 1e6)
        if revision is not None and revision != step_revision:
            raise ValueError("Model changed during evaluation")
        revision = step_revision
        if not 0 <= confidence <= 1:
            raise ValueError("Invalid confidence")
        if value is None:
            abstentions += 1
            continue
        hit = value == label
        predicted[value] += 1
        hits[label] += int(hit)
        correct += hit
        bucket = min(9, int(confidence * 10))
        errors[bucket] += confidence - hit
    n = len(examples)
    report = dict(
        model=brain.name,
        revision=revision,
        dataset=dataset,
        samples=n,
        accuracy=correct / n,
        abstention=abstentions / n,
        baseline=Counter(r["label"] for r in examples).most_common(1)[0][1] / n,
        calibration_error=(sum(map(abs, errors.values())) / (n - abstentions))
        if (calibrated and n > abstentions)
        else None,
        score_type=score_type,
        calibrated=calibrated,
        p95_ms=sorted(elapsed)[math.ceil(0.95 * n) - 1],
    )
    # Wilson interval, including abstentions as misses. Hash class names in the ledger.
    z = 1.96
    p = correct / n
    center = p + z * z / (2 * n)
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    report["accuracy_95"] = [(center + sign * radius) / (1 + z * z / n) for sign in (-1, 1)]
    report["classes"] = {
        sha256(key.encode()).hexdigest(): dict(
            precision=hits[key] / max(1, predicted[key]),
            recall=hits[key] / max(1, actual[key]),
            support=actual[key],
        )
        for key in sorted(actual.keys() | predicted.keys())
    }
    return report


def _insert(db, *reports):
    db.executemany(
        "INSERT INTO runs(model,revision,dataset,metrics) VALUES(?,?,?,?)",
        [(r["model"], r["revision"], r["dataset"], json.dumps(r)) for r in reports],
    )


def _record(workspace, *reports):
    db = ledger(workspace)
    try:
        with db:
            _insert(db, *reports)
    finally:
        db.close()


def evaluate(brain: MicroBrain, examples, workspace=None):
    """Measure exact match and record one completed run."""
    report = _measure(brain, list(examples))
    _record(workspace, report)
    return report


def compare(champion, challenger, examples, workspace=None, *, record=True):
    examples = list(examples)
    a, b = [_measure(model, examples) for model in (champion, challenger)]
    eligible = (
        b["accuracy"] > max(a["accuracy"], b["baseline"])
        and b["abstention"] <= a["abstention"]
        and b["calibration_error"] is not None
        and (a["calibration_error"] is None or b["calibration_error"] <= a["calibration_error"])
        and b["p95_ms"] <= max(1, a["p95_ms"] * 1.1)
    )
    if record:
        _record(workspace, a, b)
    return dict(champion=a, challenger=b, eligible=eligible)


def council(
    brains,
    text,
    budget=3,
    workspace=None,
    threshold=0.8,
    *,
    task=None,
    latency_ms=None,
    shadow=False,
):
    """Use only specialists predicting the same label space. No policy decisions."""
    if budget < 1 or not 0 < threshold <= 1:
        raise ValueError("Invalid budget or threshold")
    from .experience import performance

    brains = list(brains)
    spaces = {getattr(b, "label_space", None) for b in brains}
    if len(spaces) > 1:
        raise ValueError("Council members must share a label space")
    if latency_ms is not None and not 0 < latency_ms < math.inf:
        raise ValueError("Expected a positive latency budget")
    history = runs(workspace)
    evidence = (
        {(r["model"], r["revision"]): r for r in performance(workspace, task)} if task else {}
    )

    def utility(b):
        row = evidence.get((b.name, b.revision))
        if not row:
            return 0.5
        return row["reliability"] / (1 + row["latency_ms"] / (latency_ms or 1000))

    ranked = sorted(brains, key=utility, reverse=True)
    if task and not shadow:
        brains = ranked
    start = perf_counter_ns()
    votes = Counter()
    used = []
    total = 0
    for brain in brains:
        if latency_ms is not None and (perf_counter_ns() - start) / 1e6 >= latency_ms:
            break
        if len(used) >= budget:
            break
        if brain.name in used:
            continue
        label, confidence, used_revision = _predict_step(brain, text)
        used.append(brain.name)
        if label is None or not 0 < confidence <= 1:
            continue
        prior = next(
            (r for r in history if r["model"] == brain.name and r["revision"] == used_revision),
            None,
        )
        reliability = (
            ((prior["accuracy"] * prior["samples"] + 1) / (prior["samples"] + 2)) if prior else 0.5
        )
        if not shadow:
            reliability = evidence.get((brain.name, used_revision), {}).get(
                "reliability", reliability
            )
        votes[label] += confidence * reliability
        total += reliability
        if confidence >= threshold and reliability >= threshold and len(votes) == 1:
            break
    best, weight = votes.most_common(1)[0] if votes else (None, 0)
    score = weight / total if total else 0
    return dict(
        prediction=best if score >= threshold and weight > sum(votes.values()) / 2 else None,
        score=score,
        consulted=used,
        ranked=[b.name for b in ranked],
        shadow=shadow,
        elapsed_ms=(perf_counter_ns() - start) / 1e6,
    )
