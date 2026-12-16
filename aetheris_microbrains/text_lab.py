"""Opt-in free-text specialists and reproducible, offline comparisons."""

import hashlib
import json
import math
import re
import time
import unicodedata
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from . import sdk, model_registry
from .experience import database

DOMAINS = {
    "tool_routing": "neuro_tool_routing_v2",
    "error_classification": "neuro_tool_failure_classifier",
    "task_decomposer": "neuro_task_decomposer",
}
VERSION = "ngrams-v3"
_STOP = set(
    "a an and the for of me this are is with to in on up it how i my file files both "
    "и а в на из для по это с как мне файл файлы две оба".split()
)
DEFAULT = Path(__file__).with_name("text_examples.json")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def normalize(text):
    text = unicodedata.normalize("NFKC", text[:8192])
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))[:256]


def features(text):
    words = normalize(text)
    result = {}
    for i, word in enumerate(words):
        result["w:" + word] = 1.0
        for size in (2, 3):
            if i + size <= len(words):
                result["g:" + "_".join(words[i : i + size])] = 1.4
        if len(word) >= 4:
            for j in range(len(word) - 2):
                result["c:" + word[j : j + 3]] = 0.32
    # Structural evidence is deliberately independent of the output labels.
    for pattern, key in [
        (r"\b[\w.-]+\.(py|js|rs|md|ts|toml)\b", "file"),
        (r"\b(?:http[ /.\d]*|status\s*)429\b", "429"),
        (r"\b(?:errno|winerror)\s*\d+", "os_error"),
        (r"(?:\bthen\b|\bзатем\b|\bпосле этого\b|;|→)", "sequence"),
        (r"\b(?:in parallel|одновременно|параллельно)\b", "parallel"),
    ]:
        if re.search(pattern, text[:8192], re.I):
            result["s:" + key] = 1.6
    return result


_ACTIONS = {
    "inspect": "read open inspect view cat прочита откро просмотри изучи",
    "modify": "add edit update change create fix rename write amend replace insert "
    "добав измени исправ создай напиш отредактир переимен замени обнови",
    "lookup": "search find lookup look найди поищ",
    "display": "show display покаж вывед",
}


def _action(words):
    for word in words[:5]:
        for action, variants in _ACTIONS.items():
            if any(
                word == v or ("а" <= v[0] <= "я" and word.startswith(v)) for v in variants.split()
            ):
                return action
    return None


def specialist_features(domain, text):
    """Keep lexical evidence in its task context. No output classes are encoded here."""
    signals = features(text)
    words = normalize(text)
    if domain == "tool_routing":
        action = _action(words)
        if not action or {"не", "not", "never", "without"}.intersection(words[:5]):
            return {}
        web = any(w in {"web", "online", "интернете", "сети", "интернет"} for w in words)
        file_object = "s:file" in signals or any(
            w in {"file", "contents", "module", "source", "code", "config", "changelog"}
            or w.startswith(("файл", "содержим", "исходн", "конфиг"))
            for w in words
        )
        if action == "lookup" and not web:
            return {}
        if action == "display":
            if not file_object or {
                "list",
                "tree",
                "output",
                "список",
                "дерево",
                "вывод",
            }.intersection(words):
                return {}
            action = "inspect"
        if (
            action == "inspect"
            and not file_object
            and not any(
                w in {"source", "readme", "documentation", "settings", "logs", "log"}
                or w.startswith(("документац", "код", "журнал", "настройк"))
                for w in words
            )
        ):
            return {}
        signals["action:" + action] = 4.0
        if web:
            signals["scope:web"] = 2.0
    elif domain == "error_classification":
        for pattern, feature in (
            (r"\b(?:eacces|eperm|permission|denied)\b|доступе|нет прав", "access"),
            (r"\benoent\b|not found|no such file|не найден", "missing"),
            (r"\betimedout\b|timed out|time out|timeout|таймаут|время ожидания", "expiry"),
        ):
            if re.search(pattern, " ".join(words)):
                signals["diagnostic:" + feature] = 3.0
    return signals


def vector(values):
    norm = math.sqrt(sum(x * x for x in values.values())) or 1
    return {k: v / norm for k, v in values.items()}


def load_data(domain, path=None):
    if domain not in DOMAINS:
        raise ValueError("Unknown text domain")
    data = json.loads(Path(path or DEFAULT).read_text("utf8"))[domain]
    seen = set()
    for part in ("train", "calibration", "test"):
        if not data[part]:
            raise ValueError("Empty split: " + part)
        for row in data[part]:
            key = tuple(normalize(row["text"]))
            if not key or key in seen or not isinstance(row["label"], str):
                raise ValueError("Invalid or repeated example across splits")
            seen.add(key)
    return data


class TextBrain(sdk.MicroBrain):
    """Cosine nearest example with IDF weighting, margin rejection and split tuning."""

    score_type = "cosine_similarity"

    def __init__(self, domain, data):
        self.name = DOMAINS[domain]
        self.label_space = domain
        train = data["train"]
        self.revision = VERSION + "_" + digest([domain, train, data["calibration"]])[:20]
        counts = Counter(k for row in train for k in specialist_features(domain, row["text"]))
        self.idf = {k: 1 + math.log((1 + len(train)) / (1 + n)) for k, n in counts.items()}
        self.examples = [(self.encode(row["text"]), row["label"]) for row in train]
        self.labels = {label for _, label in self.examples}
        self.signals = {
            k
            for k in self.idf
            if k.startswith(("action:", "diagnostic:"))
            or (k.startswith("w:") and k[2:] not in _STOP)
        }
        calibration = [(self.rank(row["text"]), row["label"]) for row in data["calibration"]]

        def objective(threshold):
            return sum(
                1 if label == target else -2
                for (label, score), target in calibration
                if label and score >= threshold
            )

        self.threshold = max((0.12, 0.18, 0.24, 0.30, 0.40), key=objective)

    def encode(self, text):
        return vector(
            {
                k: w * self.idf.get(k, 1.0)
                for k, w in specialist_features(self.label_space, text).items()
            }
        )

    def rank(self, text):
        query = self.encode(text)
        # Function words, incidental character fragments and filenames alone are weak evidence.
        matched = self.signals.intersection(query)
        if not matched:
            return None, 0.0
        if (
            len(matched) == 1
            and len(normalize(text)) > 2
            and not any(k in self.idf and k.startswith("g:") for k in query)
        ):
            if next(iter(matched)) in {"w:parallel", "w:independent", "w:one", "w:новый"}:
                return None, 0.0
        scores = defaultdict(float)
        for example, label in self.examples:
            similarity = sum(w * query.get(k, 0.0) for k, w in example.items())
            scores[label] = max(scores[label], similarity)
        top = sorted(scores.items(), key=lambda p: -p[1])
        label, score = top[0]
        if len(top) > 1 and score - top[1][1] < 0.05:
            return None, 0.0
        return label, min(1.0, score)

    def predict(self, context):
        label, score = self.rank(context)
        return (label if score >= self.threshold else None), score

    def explain(self, context):
        return dict(
            **super().explain(context),
            threshold=self.threshold,
        )


class FeatureTransformer(sdk.MicroBrain):
    """Fit bounded, label-exclusive n-gram associations in a transient AMT revision."""

    score_type = "weighted_vote"

    def __init__(self, domain, data):
        from .core.analytical_micro_transformer import AnalyticalMicroTransformer

        self.name = DOMAINS[domain]
        self.label_space = domain
        self.revision = (
            "amt_" + VERSION + "_" + digest([domain, data["train"], data["calibration"]])[:20]
        )
        counts = defaultdict(Counter)
        for row in data["train"]:
            for key, weight in specialist_features(domain, row["text"]).items():
                if key.startswith("w:") and key[2:] in _STOP:
                    continue
                if key.startswith("c:"):
                    continue
                counts[key][row["label"]] += weight
        ranked = sorted(
            (k for k in counts if len(counts[k]) == 1), key=lambda k: (-sum(counts[k].values()), k)
        )
        self.keys = set(ranked[:96])
        self.model = AnalyticalMicroTransformer(name=self.name, d_model=128, n_heads=4, d_mlp=256)
        self.labels = {r["label"] for r in data["train"]}
        for key in ranked[:96]:
            self.model.compile_logic_association(key, next(iter(counts[key])))
        calibration = [(self.vote(r["text"]), r["label"]) for r in data["calibration"]]

        def score(t):
            return sum(
                1 if label == target else -2
                for (label, confidence), target in calibration
                if label and confidence >= t
            )

        self.threshold = max((0.55, 0.65, 0.75, 0.85), key=score)

    def vote(self, context):
        active = specialist_features(self.label_space, context)
        matched = sorted(self.keys.intersection(active), key=lambda k: (-active[k], k))[:8]
        if not matched or (
            len(matched) == 1 and matched[0] in {"w:parallel", "w:independent", "w:one", "w:новый"}
        ):
            return None, 0.0
        votes = Counter()
        for key in matched:
            probabilities = self.model.get_token_probabilities([key])
            label = max(probabilities, key=probabilities.get)
            if label in self.labels:
                votes[label] += active[key] * probabilities[label]
        if not votes:
            return None, 0.0
        winner, mass = votes.most_common(1)[0]
        return winner, mass / sum(active[k] for k in matched)

    def predict(self, context):
        label, confidence = self.vote(context)
        return (label if confidence >= self.threshold else None), confidence

    def explain(self, context):
        return dict(
            **super().explain(context),
            threshold=self.threshold,
            matched_features=len(
                self.keys.intersection(specialist_features(self.label_space, context))
            ),
        )


def transformer(domain, enhanced=False, folder=None):
    from .core.analytical_micro_transformer import AnalyticalMicroTransformer
    from .tools.microbrain import _expand_query_tokens, _tokenize

    name = DOMAINS[domain]
    brain = AnalyticalMicroTransformer.load(
        name, folder or model_registry.BUNDLED, strict_directory=True
    )
    if not brain:
        raise ValueError("Model unavailable: " + name)

    def predict(text):
        tokens = _tokenize(text)
        expanded, _ = _expand_query_tokens(tokens)
        if enhanced:
            inputs = [key[2:] for key in features(text) if key.startswith(("g:", "w:"))]
            # Project observations to input vocabulary only, never insert a target label.
            aliases = {
                "file_not_found": "exception_type_file_not_found",
                "no_such_file": "exception_type_file_not_found",
                "файл_не_найден": "exception_type_file_not_found",
                "timed_out": "suki_class_timeout",
                "timeout": "suki_class_timeout",
                "таймаут": "suki_class_timeout",
                "время_ожидания": "suki_class_timeout",
                "read": "intent_read",
                "прочитай": "intent_read",
                "edit": "intent_write",
                "измени": "intent_write",
                "write": "intent_write",
                "search": "intent_search",
                "найди": "intent_search",
                "поищи": "intent_search",
                "переименуй": "decompose_objective_atomic",
                "rename": "decompose_objective_atomic",
                "затем": "decompose_objective_compound",
                "then": "decompose_objective_compound",
            }
            expanded = [aliases[t] for t in inputs if t in aliases] + inputs + expanded
            expanded = list(dict.fromkeys(expanded))
        seq = [t for t in expanded if t in brain.vocab] or ["<unk>"] * len(tokens)
        result = brain.infer_conformal(seq[: brain.max_seq_len])
        return (
            None if result.get("abstained", True) else result["predicted_token"],
            round(float(result.get("confidence") or 0), 4),
        )

    return sdk.Adapter(
        name,
        ("expanded_" + VERSION + "_" if enhanced else "raw_") + brain.weights_sha256,
        predict,
        domain,
    )


def experiment(domain, path=None, workspace=None, expected=None):
    data = load_data(domain, path)
    text = TextBrain(domain, data)
    if model_registry.retired(text.name):
        raise ValueError("Model retired")
    fitted = FeatureTransformer(domain, data)
    models = [transformer(domain), transformer(domain, True), fitted, text]
    identity = dict(
        domain=domain,
        datasets={k: digest(data[k]) for k in ("train", "calibration", "test")},
        revisions=[m.revision for m in models],
        feature_version=VERSION,
    )
    if expected is not None and identity != expected:
        raise ValueError("Dataset, features or weights have changed")
    reports = [sdk._measure(m, data["test"]) for m in models]
    if [r["revision"] for r in reports] != identity["revisions"]:
        raise ValueError("Measured model revisions do not match experiment identity")
    report = dict(
        id=uuid.uuid4().hex,
        identity=identity,
        smoke=path is None,
        raw=reports[0],
        expanded=reports[1],
        fitted=reports[2],
        text=reports[3],
        threshold=text.threshold,
        promotion_allowed=False,
    )
    with database(workspace) as db:
        sdk._insert(db, *reports)
        db.execute(
            "INSERT INTO experiments VALUES(?,?,?)", (report["id"], time.time(), json.dumps(report))
        )
    return report


def lookup(run_id, workspace=None):
    with database(workspace) as db:
        row = db.execute("SELECT report FROM experiments WHERE id=?", (run_id,)).fetchone()
    if not row:
        raise ValueError("Unknown experiment")
    return json.loads(row[0])


def compare(left, right, workspace=None):
    a, b = [lookup(x, workspace) for x in (left, right)]
    if not all("identity" in run for run in (a, b)):
        raise ValueError("Compare requires two offline experiments")
    if (
        a["identity"]["domain"] != b["identity"]["domain"]
        or a["identity"]["datasets"]["test"] != b["identity"]["datasets"]["test"]
    ):
        raise ValueError("Different tasks or test splits")
    return {
        mode: {k: b[mode][k] - a[mode][k] for k in ("accuracy", "abstention", "p95_ms")}
        for mode in ("raw", "expanded", "fitted", "text")
    }


def field_check(domain, rows, workspace=None, path=None, mode="text"):
    """Prospective evaluation of a separate timestamped, labelled JSONL batch.

    Caller supplies real observations. Only summary statistics and fingerprints
    enter the ledger. Neither model nor threshold is fitted to this batch.
    """
    from .experience import record

    if mode not in ("fitted", "text"):
        raise ValueError(f"Unsupported mode: {mode!r}; expected 'fitted' or 'text'")
    data = load_data(domain, path)
    model = (FeatureTransformer if mode == "fitted" else TextBrain)(domain, data)
    if model_registry.retired(model.name):
        raise ValueError("Model retired")
    allowed_labels = {r["label"] for r in data["train"]}
    used = {
        tuple(normalize(r["text"]))
        for split in ("train", "calibration", "test")
        for r in data[split]
    }
    if not rows:
        raise ValueError("Empty field batch")
    previous = -1.0
    for row in rows:
        ts = float(row["timestamp"])
        if not math.isfinite(ts) or ts < previous or ts < 0:
            raise ValueError("Expected chronological Unix timestamps")
        previous = ts
        key = tuple(normalize(row["text"]))
        if not key or key in used:
            raise ValueError("Field batch contains repeated or previously seen text")
        used.add(key)
        if not row["label"] or not isinstance(row["label"], str):
            raise ValueError("Expected a text label")
        if row["label"] not in allowed_labels:
            raise ValueError(f"Unknown label for {domain!r}: {row['label']!r}")
    baseline = transformer(domain)
    records = []

    def observe(text):
        start = time.perf_counter_ns()
        label, confidence = model.predict(text)
        records.append((label, (time.perf_counter_ns() - start) / 1e6))
        return label, confidence

    measured = sdk.Adapter(
        model.name, model.revision, observe, domain, score_type=model.score_type
    )
    raw, text = [sdk._measure(m, rows) for m in (baseline, measured)]
    split = len(rows) // 2
    windows = []
    if split:
        for group in (rows[:split], rows[split:]):
            windows.append(
                {
                    key: value
                    for key, value in sdk._measure(model, group).items()
                    if key in ("accuracy", "abstention", "samples", "accuracy_95")
                }
            )
    report = dict(
        id=uuid.uuid4().hex,
        domain=domain,
        raw=raw,
        text=text,
        mode=mode,
        chronological_windows=windows,
        source="user_labelled",
        promotion_allowed=False,
    )
    with database(workspace) as db:
        for row, (label, ms) in zip(rows, records):
            outcome = (
                "abstained" if label is None else "confirmed" if label == row["label"] else "wrong"
            )
            key = digest([model.revision, normalize(row["text"])])[:32]
            record(
                model.name,
                model.revision,
                outcome,
                domain,
                ms,
                workspace=workspace,
                event_id=key,
                connection=db,
                timestamp=float(row["timestamp"]),
            )
        sdk._insert(db, raw, text)
        db.execute(
            "INSERT INTO experiments VALUES(?,?,?)", (report["id"], time.time(), json.dumps(report))
        )
    return report


def challenge(domain, rows, path=None):
    """Score a separate labelled corpus without writing anything to the ledger.

    A JSON null label explicitly requests abstention. Report false answers to
    unsupported tasks separately from accuracy on supported questions.
    """
    data = load_data(domain, path)
    name = DOMAINS[domain]
    if model_registry.retired(name):
        raise ValueError("Model retired")
    used = {
        tuple(normalize(r["text"]))
        for split in ("train", "calibration", "test")
        for r in data[split]
    }
    labels = {row["label"] for row in data["train"]}
    rows = list(rows)
    if not rows:
        raise ValueError("Empty challenge")
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str) or "label" not in row:
            raise ValueError(f"Expected text and label at row {number}")
        if row["label"] is not None and (
            not isinstance(row["label"], str) or row["label"] not in labels
        ):
            raise ValueError(f"Unknown label at row {number}. Use null for expected abstention.")
        key = tuple(normalize(row["text"]))
        if not key or key in used:
            raise ValueError(f"Empty or repeated challenge input at row {number}")
        used.add(key)
    report = dict(
        domain=domain,
        feature_version=VERSION,
        dataset=digest(rows),
        samples=len(rows),
        promotion_allowed=False,
        models={},
    )
    for mode, model in (
        ("raw", transformer(domain)),
        ("expanded", transformer(domain, True)),
        ("fitted", FeatureTransformer(domain, data)),
        ("text", TextBrain(domain, data)),
    ):
        counts = dict(correct=0, wrong=0, abstained=0, rejected=0, false_answers=0)
        for row in rows:
            expected = row["label"]
            actual, _ = model.predict(row["text"])
            if expected is None:
                key = "rejected" if actual is None else "false_answers"
            elif actual is None:
                key = "abstained"
            else:
                key = "correct" if actual == expected else "wrong"
            counts[key] += 1
        supported = counts["correct"] + counts["wrong"] + counts["abstained"]
        unsupported = len(rows) - supported
        report["models"][mode] = dict(
            **counts,
            revision=model.revision,
            accuracy=counts["correct"] / supported if supported else None,
            false_answer_rate=counts["false_answers"] / unsupported if unsupported else None,
        )
    return report
