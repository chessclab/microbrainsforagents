"""R30 offline benchmark. No production model or policy is changed."""

from collections import Counter, defaultdict
from pathlib import Path
import math
import json
import re
import hashlib
import unicodedata
from time import perf_counter_ns

DATA = Path(__file__).with_name("r30_examples.json")
ARCHITECTURES = ("amt", "tfidf", "nb", "linear", "centroid")
DOMAINS = {
    "error_diagnosis": "neuro_tool_failure_classifier",
    "tool_routing": "neuro_tool_routing_v2",
    "task_decomposer": "neuro_task_decomposer",
}
NEGATIVE = ("unsupported", "ambiguous")
SPLITS = ("train",) * 5 + ("tune", "select") + ("test",) * 3
LEVELS = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.01)
VERSION = "r30-subword-1"
CHECKS = dict(
    missing_file="verify_file_exists",
    invalid_path="inspect_path_components",
    missing_dependency="check_installed_dependencies",
    version_conflict="compare_version_constraints",
    syntax_error="inspect_parser_location",
    import_error="check_exports_and_cycles",
    permission="review_required_access",
    timeout="inspect_duration_and_deadline",
    network="check_service_availability",
    resource="inspect_resource_limits",
    invalid_argument="compare_call_to_signature",
    assertion="compare_expected_and_actual",
    encoding="inspect_character_encoding",
    file_lock="check_concurrent_file_use",
    working_directory="compare_cwd_to_project_root",
    environment="compare_interpreter_and_environment",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def words(text):
    text = unicodedata.normalize("NFKC", text[:4096])
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))[:192]


def features(text):
    tokens = words(text)
    result = {"w:" + w: 1.0 for w in tokens}
    for left, right in zip(tokens, tokens[1:]):
        result["b:" + left + " " + right] = 1.0
    for token in tokens:
        padded = "^" + token[:64] + "$"
        for n in (2, 3, 4):
            for i in range(len(padded) - n + 1):
                result["c:" + padded[i : i + n]] = 0.22
    if re.search(r"\.\w{1,6}\b", text[:4096]):
        result["s:extension"] = 0.5
    if "traceback" in tokens:
        result["s:traceback"] = 0.5
    if {"not", "never", "не", "нет"}.intersection(tokens):
        result["s:negation"] = 0.5
    return result


class SplitGuard:
    def __init__(self):
        self.seen = set()
        self.signatures = []

    def check(self, text, part, location):
        norm = tuple(re.sub(r"\d+", "#", w) for w in words(text))
        if not norm or norm in self.seen:
            raise ValueError(f"Empty or repeated input at {location}")
        self.seen.add(norm)
        line = " ".join(norm)
        grams = {line[j : j + 3] for j in range(len(line) - 2)}
        for previous, other in self.signatures:
            if previous == part or not grams:
                continue
            # Jaccard >= 0.8, with a cheap size bound.
            if 5 * min(len(grams), len(other)) < 4 * max(len(grams), len(other)):
                continue
            if 9 * len(grams & other) >= 4 * (len(grams) + len(other)):
                raise ValueError(f"Near duplicate across splits at {location}")
        self.signatures.append((part, grams))


def dataset(path=DATA):
    """Each position represents one bilingual family. Keep both sides together."""
    raw = json.loads(Path(path).read_text(encoding="utf8"))
    if not isinstance(raw, dict) or set(raw) != set(DOMAINS):
        raise ValueError("Expected the three R30 domains")
    result = {}
    guard = SplitGuard()
    for domain, groups in raw.items():
        if not isinstance(groups, dict) or not set(NEGATIVE) <= groups.keys() or len(groups) < 4:
            raise ValueError("Missing supported or rejection classes")
        if domain == "error_diagnosis" and set(groups) != set(CHECKS) | set(NEGATIVE):
            raise ValueError("Unexpected diagnosis taxonomy")
        parts = defaultdict(list)
        for label, pairs in sorted(groups.items()):
            if not isinstance(pairs, list) or len(pairs) != len(SPLITS):
                raise ValueError(f"{label} needs ten bilingual families")
            for i, (part, pair) in enumerate(zip(SPLITS, pairs)):
                if not isinstance(pair, str) or pair.count("|") != 1:
                    raise ValueError("Each family must contain English|Russian")
                for lang, text in zip(("en", "ru"), pair.split("|")):
                    guard.check(text, part, f"{domain}/{label}/{i}/{lang}")
                    parts[part].append((text, label, lang))
        result[domain] = dict(parts)
    return result


def statistics(data):
    return dict(
        fingerprint=digest(data),
        source="hand_authored",
        samples=sum(len(rows) for parts in data.values() for rows in parts.values()),
        domains={d: {k: len(v) for k, v in parts.items()} for d, parts in data.items()},
    )


def unit(x):
    norm = math.sqrt(sum(w * w for w in x.values())) or 1
    return {k: v / norm for k, v in x.items()}


def dot(a, b):
    if len(b) < len(a):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def fit(rows, arch):
    """Fit on training examples only. Serialize inference state as plain data."""
    if arch not in ARCHITECTURES:
        raise ValueError("Unknown architecture")
    vectors = [features(text) for text, _, _ in rows]
    targets = [label for _, label, _ in rows]
    labels = sorted(set(targets))
    df = Counter(k for x in vectors for k in x)
    idf = {k: 1 + math.log((1 + len(rows)) / (1 + n)) for k, n in sorted(df.items())}
    examples = [unit({k: v * idf[k] for k, v in x.items()}) for x in vectors]
    model = dict(architecture=arch, labels=labels, idf=idf, examples=examples, targets=targets)
    if arch == "centroid":
        means = defaultdict(Counter)
        for x, label in zip(examples, targets):
            means[label].update(x)
        model["weights"] = {label: unit(means[label]) for label in labels}
    elif arch == "nb":
        counts = defaultdict(Counter)
        for x, label in zip(vectors, targets):
            counts[label].update(x)
        # Sparse multinomial likelihood with additive smoothing.
        model["weights"] = {
            label: {k: math.log1p(v / 0.1) for k, v in counts[label].items()} for label in labels
        }
        model["default"] = {
            label: math.log(0.1 / (sum(counts[label].values()) + 0.1 * len(df))) for label in labels
        }
        model["prior"] = {label: math.log(targets.count(label) / len(rows)) for label in labels}
    elif arch == "linear":
        import numpy as np

        # Deterministic full-batch softmax regression in the training Gram basis.
        index = {k: i for i, k in enumerate(idf)}
        x = np.zeros((len(rows), len(index)))
        for i, vec in enumerate(examples):
            for k, v in vec.items():
                x[i, index[k]] = v
        y = np.eye(len(labels))[[labels.index(t) for t in targets]]
        gram = x @ x.T
        alpha = np.zeros_like(y)
        for _ in range(60):
            logits = gram @ alpha
            prob = np.exp(logits - logits.max(axis=1, keepdims=True))
            alpha = 0.98 * alpha + 0.35 * (y - prob / prob.sum(axis=1, keepdims=True))
        model["weights"] = {
            label: dict(zip(index, w.tolist())) for label, w in zip(labels, alpha.T @ x)
        }
    elif arch == "amt":
        from .core.analytical_micro_transformer import AnalyticalMicroTransformer

        counts = defaultdict(Counter)
        for vec, label in zip(vectors, targets):
            for k in vec:
                counts[k][label] += 1
        # Equal association budget per class. Materialize single-feature
        # Hopfield probabilities so the hook itself does not import NumPy.
        amt = AnalyticalMicroTransformer(name="r30_trial", d_model=128, n_heads=4, d_mlp=256)
        keys = []
        for label in labels:
            exclusive = [k for k in counts if len(counts[k]) == 1 and label in counts[k]]
            chosen = sorted(exclusive, key=lambda k: (-df[k], k.startswith("c:"), k))[
                : 96 // len(labels)
            ]
            for k in chosen:
                amt.compile_logic_association(k, label)
            keys.extend(chosen)
        model["weights"] = {}
        for k in keys:
            probs = amt.get_token_probabilities([k])
            model["weights"][k] = {label: float(probs.get(label, 0.0)) for label in labels}
    return model


def rank(model, text, *, diagnostics=None):
    return rank_features(model, features(text), diagnostics=diagnostics, text_length=len(text))


def rank_features(model, raw, *, text_length, diagnostics=None):
    """Score shared raw features using this model's vocabulary and weights."""
    idf = model["idf"]
    matched = {k: v for k, v in raw.items() if k in idf}
    if not any(k.startswith(("w:", "c:")) for k in matched):
        return None, 0.0, "UNKNOWN_VOCABULARY"
    vec = unit({k: v * idf.get(k, 1.0) for k, v in raw.items()})
    similarities = [dot(vec, x) for x in model["examples"]]
    support = max(similarities)
    scores = dict.fromkeys(model["labels"], 0.0)
    arch = model["architecture"]
    if arch == "tfidf":
        for label, sim in zip(model["targets"], similarities):
            scores[label] = max(scores[label], sim)
    elif arch == "amt":
        for key in matched:
            for label, p in model["weights"].get(key, {}).items():
                scores[label] += p * vec[key]
        if not any(scores.values()):
            return None, 0.0, "INSUFFICIENT_EVIDENCE"
    elif arch == "nb":
        mass = sum(matched.values())
        for label, w in model["weights"].items():
            scores[label] = model["prior"][label] + mass * model["default"][label] + dot(matched, w)
    else:
        for label, w in model["weights"].items():
            scores[label] = dot(vec, w)
    (label, top), (_, runner) = sorted(scores.items(), key=lambda x: -x[1])[:2]
    if top - runner < 1e-10:
        return None, 0.0, "AMBIGUOUS_ACTION"
    if label in NEGATIVE:
        return None, 0.0, ("UNSUPPORTED_INTENT" if label == "unsupported" else "AMBIGUOUS_ACTION")
    margin = (
        1 - math.exp(runner - top)
        if arch == "nb"
        else (top - runner) / (abs(top) + abs(runner) + 1e-12)
    )
    if diagnostics is not None:
        diagnostics.extend(
            (
                margin,
                len(matched) / len(raw),
                math.log1p(min(text_length, 4096)),
                float("s:traceback" in raw),
            )
        )
    return label, min(1.0, math.sqrt(support * margin)), None


def infer(model, text):
    return decide(rank(model, text), model["threshold"])


def decide(ranked, threshold):
    label, score, reason = ranked
    if label and score < threshold:
        label, reason = None, "INSUFFICIENT_EVIDENCE"
    return dict(
        prediction=label,
        score=score,
        reason=reason,
        abstained=label is None,
        suggested_check=CHECKS.get(label),
        calibrated=False,
        advisory_only=True,
    )


def evaluate(predictions, threshold):
    counts = Counter()
    reasons = Counter()
    for ranked, expected, lang in predictions:
        out = decide(ranked, threshold)
        label = out["prediction"]
        if label is None:
            reasons[out["reason"]] += 1
        if expected in NEGATIVE:
            counts[expected] += 1
            if label:
                counts["false_answers"] += 1
                counts[expected + "_answered"] += 1
        else:
            counts["supported"] += 1
            counts["correct" if label == expected else "wrong" if label else "missed"] += 1
    n = len(predictions)
    mistakes = counts["wrong"] + counts["false_answers"]
    answered = counts["correct"] + mistakes
    negative = n - counts["supported"]
    return dict(
        samples=n,
        supported=counts["supported"],
        correct=counts["correct"],
        wrong=counts["wrong"],
        missed=counts["missed"],
        false_answers=counts["false_answers"],
        unsupported_answers=counts["unsupported_answered"],
        ambiguous_answers=counts["ambiguous_answered"],
        accuracy=counts["correct"] / counts["supported"] if counts["supported"] else None,
        coverage=answered / n if n else None,
        risk=mistakes / answered if answered else None,
        false_answer_rate=counts["false_answers"] / negative if negative else None,
        utility=counts["correct"] - 2 * mistakes,
        reasons=dict(reasons),
    )


def scored(model, rows):
    return [(rank(model, text), target, lang) for text, target, lang in rows]


def objective(metrics):
    return metrics["utility"], -metrics["false_answers"], metrics["correct"]


def tuned_model(domain, parts, arch):
    model = fit(parts["train"], arch)
    tune = scored(model, parts["tune"])
    threshold = max(LEVELS, key=lambda t: objective(evaluate(tune, t)))
    model.update(threshold=threshold, domain=domain)
    model["revision"] = VERSION + "-" + digest(model)[:20]
    return model


def tournament(domain, data, *, with_test=True):
    parts = data[domain]
    models = {}
    results = {}
    for arch in ARCHITECTURES:
        model = tuned_model(domain, parts, arch)
        threshold = model["threshold"]
        models[arch] = model
        results[arch] = dict(
            threshold=threshold,
            revision=model["revision"],
            selection=evaluate(scored(model, parts["select"]), threshold),
        )
    winner = max(results, key=lambda a: objective(results[a]["selection"]))
    if with_test:
        for arch, model in models.items():
            samples = []
            predictions = []
            for row in parts["test"]:
                start = perf_counter_ns()
                predictions.extend(scored(model, [row]))
                samples.append((perf_counter_ns() - start) / 1e6)
            threshold = model["threshold"]
            results[arch].update(
                test=evaluate(predictions, threshold),
                p95_ms=sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
                languages={
                    lang: evaluate([p for p in predictions if p[2] == lang], threshold)
                    for lang in ("en", "ru")
                },
                risk_coverage=[
                    dict(
                        threshold=t,
                        **{
                            k: v
                            for k, v in evaluate(predictions, t).items()
                            if k in ("coverage", "risk")
                        },
                    )
                    for t in LEVELS
                ],
            )
    report = dict(
        domain=domain,
        selected=winner,
        architectures=results,
        version=VERSION,
        fingerprint=digest(parts),
        source="hand_authored",
        promotion_allowed=False,
    )
    return report, models[winner]
