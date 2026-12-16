"""Small, opt-in evaluation SDK. No prompts or labels are persisted."""
import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from typing import Protocol

from .core.runtime_paths import get_state_dir


class MicroBrain(Protocol):
    name: str
    revision: str

    def predict(self, context: str) -> tuple[str | None, float]: ...


@dataclass
class Specialist:
    name: str
    revision: str = ""

    def predict(self, context):
        from .tools.microbrain import microbrain_consult
        result = microbrain_consult(text=context, domain=self.name)
        if not result.get("success"):
            raise ValueError(result.get("error") or "Consultation failed")
        self.revision = result.get("revision") or "unversioned"
        expert = result["expert_prediction"]
        return (None if result["abstained"] else expert["predicted_token"], expert["confidence"])


def ledger(workspace=None):
    base = get_state_dir()
    if workspace:
        key = sha256(str(Path(workspace).resolve()).encode()).hexdigest()
        base = base / "workspaces" / key
    base.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(base / "performance.sqlite")
    db.execute("""CREATE TABLE IF NOT EXISTS runs (
        model TEXT, revision TEXT, dataset TEXT, metrics TEXT,
        created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return db


def runs(workspace=None):
    db = ledger(workspace)
    try:
        return [dict(json.loads(row[0]), created=row[1]) for row in db.execute(
            "SELECT metrics,created FROM runs ORDER BY rowid DESC LIMIT 500")]
    finally:
        db.close()


def _measure(brain: MicroBrain, examples):
    """Measure exact match, treating abstentions as missed examples."""
    if not examples:
        raise ValueError("Empty evaluation set")
    dataset = sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest()
    correct = abstentions = 0
    elapsed = []
    errors = Counter()
    revision = None
    for index, row in enumerate(examples, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object at example {index}")
        text, label = row.get("text"), row.get("label")
        if not isinstance(text, str) or not isinstance(label, str):
            raise ValueError(f"Expected text and label strings at example {index}")
        start = perf_counter_ns()
        value, confidence = brain.predict(text)
        elapsed.append((perf_counter_ns() - start) / 1e6)
        if revision is not None and revision != brain.revision:
            raise ValueError("Model changed during evaluation")
        revision = brain.revision
        if not 0 <= confidence <= 1:
            raise ValueError("Invalid confidence")
        if value is None:
            abstentions += 1
            continue
        hit = value == label
        correct += hit
        bucket = min(9, int(confidence * 10))
        errors[bucket] += confidence - hit
    n = len(examples)
    report = dict(model=brain.name, revision=revision, dataset=dataset, samples=n,
                  accuracy=correct / n, abstention=abstentions / n,
                  baseline=Counter(r["label"] for r in examples).most_common(1)[0][1] / n,
                  calibration_error=sum(map(abs, errors.values())) / (n - abstentions)
                  if n > abstentions else None,
                  p95_ms=sorted(elapsed)[math.ceil(.95 * n) - 1])
    return report


def _record(workspace, *reports):
    db = ledger(workspace)
    try:
        with db:
            db.executemany("INSERT INTO runs(model,revision,dataset,metrics) VALUES(?,?,?,?)",
                           [(r["model"], r["revision"], r["dataset"], json.dumps(r))
                            for r in reports])
    finally:
        db.close()


def evaluate(brain: MicroBrain, examples, workspace=None):
    """Measure exact match and record one completed run."""
    report = _measure(brain, list(examples))
    _record(workspace, report)
    return report


def compare(champion, challenger, examples, workspace=None):
    examples = list(examples)
    a, b = [_measure(model, examples) for model in (champion, challenger)]
    eligible = (b["accuracy"] > max(a["accuracy"], b["baseline"])
                and b["abstention"] <= a["abstention"]
                and b["calibration_error"] is not None
                and (a["calibration_error"] is None or b["calibration_error"] <= a["calibration_error"])
                and b["p95_ms"] <= max(1, a["p95_ms"] * 1.1))
    _record(workspace, a, b)
    return dict(champion=a, challenger=b, eligible=eligible)


def council(brains, text, budget=3, workspace=None, threshold=.8):
    """Use only specialists predicting the same label space. No policy decisions."""
    if budget < 1 or not 0 < threshold <= 1:
        raise ValueError("Invalid budget or threshold")
    history = runs(workspace)
    votes = Counter()
    used = []
    total = 0
    for brain in brains:
        if len(used) >= budget:
            break
        if brain.name in used:
            continue
        label, confidence = brain.predict(text)
        used.append(brain.name)
        if label is None or not 0 < confidence <= 1:
            continue
        prior = next((r for r in history if r["model"] == brain.name
                      and r["revision"] == brain.revision), None)
        reliability = ((prior["accuracy"] * prior["samples"] + 1) /
                       (prior["samples"] + 2)) if prior else .5
        votes[label] += confidence * reliability
        total += reliability
        if confidence >= threshold and reliability >= threshold and len(votes) == 1:
            break
    best, weight = votes.most_common(1)[0] if votes else (None, 0)
    score = weight / total if total else 0
    return dict(prediction=best if score >= threshold and weight > sum(votes.values()) / 2 else None,
                score=score, consulted=used)
